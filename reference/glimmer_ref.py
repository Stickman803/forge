"""glimmer_ref.py: the exact CPU reference for Muse Glimmer 1.5 INT4 (torch, float32): INT4 g256 weights as stored, the QAT spec's
int8 per-token activations and INT4 g32 KV on the 13 global layers.  One full-sequence pass gives every position's logits.
  python glimmer_ref.py --ids 200000,19873,... | --text "..."  [--a16] [--nokvq] [--bf16w] [--out PREFIX] [--hid]
Writes PREFIX.logits.npy [T,V] float32 (after output multiplier and softcap), PREFIX.ids.npy, and with --hid PREFIX.hid.npy
[53,T,6656] (the residual entering each layer, then the final one before the last norm).
"""
import argparse, json, os, struct, time
import numpy as np, torch
M = os.environ.get('FORGE_MODELS_DIR', 'models') + '/muse-glimmer-1.5/int4'
ap = argparse.ArgumentParser(); ap.add_argument('--ids'); ap.add_argument('--text'); ap.add_argument('--a16', action='store_true')
ap.add_argument('--nokvq', action='store_true'); ap.add_argument('--bf16w', action='store_true'); ap.add_argument('--out', default='r')
ap.add_argument('--hid', action='store_true'); ap.add_argument('--dumpkv', type=int, default=-1); ap.add_argument('--halflast', action='store_true'); ap.add_argument('--layers', type=int, default=52); ap.add_argument('--threads', type=int, default=8)
A = ap.parse_args(); torch.set_num_threads(A.threads); torch.set_grad_enabled(False)
cfg = json.load(open(M + '/config.json'))['text_config']
L, H, NH, NKV, HD = cfg['num_hidden_layers'], cfg['hidden_size'], cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg['head_dim']

class ST:
    def __init__(s):
        s.t = {}
        for i in (1, 2, 3):
            p = f'{M}/model-0000{i}-of-00004.safetensors'
            with open(p, 'rb') as f:
                n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
            mm = np.memmap(p, mode='r', offset=8 + n)
            for k, v in h.items():
                if k != '__metadata__': s.t[k] = (mm, v)
    def get(s, k, rows=None):
        mm, v = s.t[k]; a, b = v['data_offsets']; dt = {'U8': np.uint8, 'F16': np.float16, 'BF16': np.uint16}[v['dtype']]
        sh = v['shape']
        if rows is not None:
            per = (b - a) // sh[0]; x = np.stack([np.frombuffer(mm[a + r * per:a + (r + 1) * per], dtype=dt) for r in rows])
        else:
            x = np.frombuffer(mm[a:b], dtype=dt).reshape(sh)
        if v['dtype'] == 'BF16': x = (x.astype(np.uint32) << 16).view(np.float32)
        return x
st = ST()
def dq(p, sc, of):   # packed [N,K/2] u8, scale/offset [N,K/256] -> float32 [N,K]
    p = torch.from_numpy(np.ascontiguousarray(p)); N = p.shape[0]
    q = torch.stack([p & 15, p >> 4], -1).reshape(N, -1, 256).float()
    w = ((q + torch.from_numpy(of.astype(np.float32))[..., None]) * torch.from_numpy(sc.astype(np.float32))[..., None]).reshape(N, -1)
    return w.bfloat16().float() if A.bf16w else w
def W(name, rows=None): return dq(st.get(name + '.weight_packed', rows), st.get(name + '.weight_scale', rows), st.get(name + '.weight_offset', rows))
STAT = {}
def aq(x, tag=None):
    s = torch.clamp(x.abs().amax(-1, keepdim=True) / 127.0, min=2.0 ** -24).half().float()
    q = torch.round(x / s).clamp(-127, 127)
    if tag: STAT.setdefault(tag, []).append([float((q == 0).float().mean()), float((q.abs() <= 1).float().mean()), float((q.abs() <= 7).float().mean()), float(q.abs().mean())])
    return q, s
def lin(name, x, pre=None):   # pre: an already-quantized (q, s) pair shared by several modules
    w = W(name)
    if A.a16: return x @ w.T
    q, s = pre if pre is not None else aq(x, name.split('.')[-1])
    return (q @ w.T) * s
def cnorm(x, name, eps): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + torch.from_numpy(st.get(name + '.weight').copy()))
def rms(x, eps): return x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)
def kvq(x):
    g = x.reshape(*x.shape[:-1], HD // 32, 32); hi = g.amax(-1, keepdim=True); lo = g.amin(-1, keepdim=True)
    span = torch.where(hi - lo > 0, hi - lo, hi.abs()); sc = torch.clamp(span / 15.0, min=2.0 ** -24).half().float(); of = (lo / sc).half().float()
    return ((torch.round(g / sc - of).clamp(0, 15) + of) * sc).reshape(x.shape)

if A.ids: ids = [int(x) for x in A.ids.split(',')]
else:
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file(M + '/tokenizer.json').encode(A.text).ids
T = len(ids); t0 = time.time(); print('tokens', T, flush=True)
h = rms(W('model.language_model.embed_tokens', ids), cfg['rms_norm_eps'])
pos = torch.arange(T).float(); inv = 1.0 / (cfg['rope_parameters']['rope_theta'] ** (torch.arange(0, HD, 2).float() / HD))
fr = pos[:, None] * inv[None]; emb = torch.cat([fr, fr], -1); cos, sin = emb.cos(), emb.sin()
def rope(x): return x * cos + torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1) * sin
ii = torch.arange(T)
causal = ii[None, :] <= ii[:, None]; local = causal & (ii[None, :] > ii[:, None] - cfg['sliding_window'])
hid = []
for l in range(A.layers):
    P = f'model.language_model.layers.{l}.'; is_local = cfg['layer_types'][l] == 'sliding_attention'
    if A.hid: hid.append(h.clone())
    x = cnorm(h, P + 'input_layernorm', cfg['rms_norm_eps']); pre = None if A.a16 else aq(x, 'attn_in')
    q = lin(P + 'self_attn.q_proj', x, pre).view(T, NH, HD).transpose(0, 1); k = lin(P + 'self_attn.k_proj', x, pre).view(T, NKV, HD).transpose(0, 1)
    v = lin(P + 'self_attn.v_proj', x, pre).view(T, NKV, HD).transpose(0, 1)
    q = rms(q, cfg['rms_norm_eps']) * cfg['qk_scale_factor']; k = rms(k, cfg['rms_norm_eps'])
    if cfg['layer_rope_theta'][l]: q, k = rope(q), rope(k)
    if not is_local and not A.nokvq: k, v = kvq(k), kvq(v)
    if l == A.dumpkv: np.save(A.out + '.kv.npy', torch.stack([k, v]).numpy())
    rep = NH // NKV; att = (q @ k.repeat_interleave(rep, 0).transpose(1, 2)) * HD ** -0.5
    att = att.masked_fill(~(local if is_local else causal)[None], float('-inf')).softmax(-1)
    o = (att @ v.repeat_interleave(rep, 0)).transpose(0, 1).reshape(T, NH * HD) * torch.sigmoid(lin(P + 'self_attn.gate_proj', x, pre))
    h = h + cnorm(lin(P + 'self_attn.o_proj', o), P + 'post_attention_layernorm', cfg['post_norm_eps'])
    if A.halflast and l == A.layers - 1: break
    x = cnorm(h, P + 'pre_feedforward_layernorm', cfg['rms_norm_eps']); pre = None if A.a16 else aq(x, 'ffn_in')
    a = torch.nn.functional.silu(lin(P + 'mlp.gate_proj', x, pre)) * lin(P + 'mlp.up_proj', x, pre)
    if l == A.layers - 1 and not A.a16:
        qa, sa = aq(a); dn = lin(P + 'mlp.down_proj', a)
        print('dbg last pos: ffn_in scale %.9g  down scale %.9g  amax halves %.9g %.9g  act[0..4]' % (float(pre[1][-1]), float(sa[-1]), float(a[-1, :9984].abs().max()), float(a[-1, 9984:].abs().max())), a[-1, :4].tolist(), 'act[9984..]', a[-1, 9984:9988].tolist(), 'down[0..4]', dn[-1, :4].tolist())
    h = h + cnorm(lin(P + 'mlp.down_proj', a), P + 'post_feedforward_layernorm', cfg['post_norm_eps'])
    print(f'layer {l} {time.time() - t0:.0f}s rms {h.pow(2).mean().sqrt():.4f}', flush=True)
if A.hid: hid.append(h.clone())
x = rms(h, cfg['rms_norm_eps']) * torch.from_numpy(st.get('model.language_model.norm.weight').copy())
if A.layers == L:
    y = lin('lm_head', x) * cfg['output_multiplier']; c = cfg['final_logit_softcapping']; y = torch.tanh(y / c) * c
    np.save(A.out + '.logits.npy', y.numpy()); print('greedy next ids', y.argmax(-1).tolist())
np.save(A.out + '.ids.npy', np.array(ids, dtype=np.int32))
if A.hid: np.save(A.out + '.hid.npy', torch.stack(hid).numpy())
for k, v in STAT.items():
    m = np.array(v); print(f'int8 input {k:10s}: zero {m[:,0].mean():.3f} (layers min {m[:,0].min():.3f} max {m[:,0].max():.3f})  |q|<=1 {m[:,1].mean():.3f}  |q|<=7 {m[:,2].mean():.3f}  mean|q| {m[:,3].mean():.2f}')
json.dump(STAT, open(A.out + '.stat.json', 'w'))
print('done', f'{time.time() - t0:.0f}s')
