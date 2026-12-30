import argparse
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from gguf import GGUFReader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import forge_paths

MAGIC, VERSION, PAGE = b"FORGEMO5", 1, 4096
HEAD = struct.Struct("<8s14I3Q")
ENTRY = struct.Struct("<4I2Q")
MODEL = 0xFFFF
F32, Q4K, Q6F = 0, 1, 2
KINDS = ("norm_mix", "norm_ffn", "mix_a", "mix_b", "mix_c", "mix_out", "taps", "dt", "rate", "gamma", "q_norm", "k_norm", "gates", "shared_up", "shared_down", "expert_up", "expert_down", "out_norm", "head", "embed")
SOURCE = forge_paths.MODELS / "minicpm-o-5.5-gguf" / "MiniCPM-o-5_5-Q4_K_M.gguf"
TARGET = forge_paths.MODELS / "forge" / "minicpmo55.pack"


def cells(raw, cols):
    n = raw.shape[0] // (cols // 256 * 210)
    blocks = raw.reshape(n * (cols // 256), 210)
    ql, qh = blocks[:, :128].reshape(-1, 2, 2, 32), blocks[:, 128:192].reshape(-1, 2, 1, 32)
    low = np.concatenate([ql & 15, ql >> 4], 2)
    high = (qh >> np.array([0, 2, 4, 6], np.uint8)[None, None, :, None] & 3) ^ 2
    low, high = low.reshape(-1, 4, 64), high.reshape(-1, 4, 64)
    nib = low[..., :32] | low[..., 32:] << 4
    h = high.reshape(-1, 4, 4, 4, 4)
    two = h[:, :, :, 0] | h[:, :, :, 1] << 2 | h[:, :, :, 2] << 4 | h[:, :, :, 3] << 6
    codes = np.concatenate([nib, two.reshape(-1, 4, 16)], 2).reshape(n, -1)
    return np.concatenate([codes, blocks[:, 192:208].reshape(n, -1), blocks[:, 208:].reshape(n, -1)], 1)


def uncells(rows, cols):
    nb = cols // 256
    c = rows[:, :192 * nb].reshape(-1, 4, 48)
    low = np.concatenate([c[..., :32] & 15, c[..., :32] >> 4], 2).reshape(-1, 2, 2, 2, 32)
    ql = low[:, :, 0] | low[:, :, 1] << 4
    two = c[..., 32:].reshape(-1, 4, 4, 1, 4) >> np.array([0, 2, 4, 6], np.uint8)[None, None, None, :, None] & 3 ^ 2
    high = two.reshape(-1, 2, 4, 32)
    qh = high[:, :, 0] | high[:, :, 1] << 2 | high[:, :, 2] << 4 | high[:, :, 3] << 6
    return np.concatenate([ql.reshape(-1, 128), qh.reshape(-1, 64), rows[:, 192 * nb:208 * nb].reshape(-1, 16), rows[:, 208 * nb:].reshape(-1, 2)], 1).ravel()


class Source:
    def __init__(self, path):
        self.reader = GGUFReader(path)
        self.t = {t.name: t for t in self.reader.tensors}
        self.used = set()

    def number(self, key):
        return self.reader.fields[key].contents()

    def raw(self, name):
        self.used.add(name)
        t = self.t[name]
        return t.tensor_type.name, int(t.shape[0]), t.data.reshape(-1).view(np.uint8)

    def rows(self, *names):
        parts = [self.raw(n) for n in names]
        if len({p[:2] for p in parts}) != 1:
            raise ValueError(f"{names} do not share one format")
        return parts[0][0], parts[0][1], [p[2] for p in parts]


def dense(src, *names):
    kind, cols, parts = src.rows(*names)
    raw = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return shape(kind, cols, raw)


def shape(kind, cols, raw):
    if kind == "F32":
        return F32, raw.size // (cols * 4), cols, [raw]
    if kind == "Q4_K":
        return Q4K, raw.size // (cols // 256 * 144), cols, [raw]
    if kind == "Q6_K":
        row = cols // 256 * 210
        count = raw.size // row
        step = max(1, (8 << 20) // row)
        return Q6F, count, cols, [(raw[i * row:(i + step) * row], cols) for i in range(0, count, step)]
    raise ValueError(f"no layout for {kind}")


def experts_up(src, l):
    kind, cols, (gate, up) = src.rows(f"blk.{l}.ffn_gate_exps.weight", f"blk.{l}.ffn_up_exps.weight")
    if kind != "Q4_K":
        raise ValueError("expert gate and up are expected in Q4_K")
    raw = np.stack([gate.reshape(256, -1), up.reshape(256, -1)], 1)
    return Q4K, 256 * 1024, cols, [raw.reshape(-1)]


def plan(src, layers):
    for l in range(layers):
        b = f"blk.{l}."
        full = l % 4 == 3
        yield l, "norm_mix", lambda b=b: dense(src, b + "attn_norm.weight")
        yield l, "norm_ffn", lambda b=b: dense(src, b + "post_attention_norm.weight")
        if full:
            for kind, name in (("mix_a", "attn_q.weight"), ("mix_b", "attn_k.weight"), ("mix_c", "attn_v.weight"), ("mix_out", "attn_output.weight"), ("q_norm", "attn_q_norm.weight"), ("k_norm", "attn_k_norm.weight")):
                yield l, kind, lambda n=b + name: dense(src, n)
        else:
            for kind, name in (("mix_a", "attn_qkv.weight"), ("mix_b", "attn_gate.weight"), ("mix_out", "ssm_out.weight"), ("taps", "ssm_conv1d.weight"), ("dt", "ssm_dt.bias"), ("rate", "ssm_a"), ("gamma", "ssm_norm.weight")):
                yield l, kind, lambda n=b + name: dense(src, n)
            yield l, "mix_c", lambda b=b: dense(src, b + "ssm_alpha.weight", b + "ssm_beta.weight")
        yield l, "gates", lambda b=b: gates(src, b)
        yield l, "shared_up", lambda b=b: dense(src, b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight")
        yield l, "shared_down", lambda b=b: dense(src, b + "ffn_down_shexp.weight")
        yield l, "expert_up", lambda l=l: experts_up(src, l)
        yield l, "expert_down", lambda b=b: dense(src, b + "ffn_down_exps.weight")
    yield MODEL, "out_norm", lambda: dense(src, "output_norm.weight")
    yield MODEL, "head", lambda: dense(src, "output.weight")
    yield MODEL, "embed", lambda: dense(src, "token_embd.weight")


def gates(src, b):
    router, shared = src.raw(b + "ffn_gate_inp.weight"), src.raw(b + "ffn_gate_inp_shexp.weight")
    if (router[0], shared[0], router[1], shared[1]) != ("F32", "F32", 2048, 2048):
        raise ValueError("router and shared gate are expected as F32 rows of 2048")
    return F32, 257, 2048, [np.concatenate([router[2], shared[2]])]


def pack(path, target):
    src = Source(path)
    a = "qwen35moe."
    layers = src.number(a + "block_count")
    layers -= src.reader.fields[a + "nextn_predict_layers"].contents() if a + "nextn_predict_layers" in src.reader.fields else 0
    numbers = [layers, src.number(a + "embedding_length"), src.number(a + "expert_count"), src.number(a + "expert_used_count"), src.number(a + "attention.head_count"), src.number(a + "attention.head_count_kv"), src.number(a + "attention.key_length")]
    if numbers != [40, 2048, 256, 8, 16, 2, 256]:
        raise ValueError(f"not the shape this engine is built for: {numbers}")
    todo = list(plan(src, layers))
    table_at = PAGE
    at = table_at + (len(todo) * ENTRY.size + PAGE - 1) // PAGE * PAGE
    part = target.with_suffix(".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    table, began = [], time.time()
    with open(part, "wb") as f, ThreadPoolExecutor(16) as pool:
        for layer, kind, make in todo:
            codec, rows, cols, pieces = make()
            f.seek(at)
            size = 0
            if codec == Q6F:
                def one(p):
                    out = cells(*p)
                    if not np.array_equal(uncells(out, p[1]), p[0]):
                        raise ValueError(f"layer {layer} {kind} does not come back byte for byte")
                    return out
                pieces = pool.map(one, pieces)
            for p in pieces:
                f.write(p.tobytes())
                size += p.size
            table.append(ENTRY.pack(layer << 16 | KINDS.index(kind), codec, rows, cols, at, size))
            at = (at + size + PAGE - 1) // PAGE * PAGE
            if kind == "expert_down":
                print(f"layer {layer}: {at / 2**30:.2f} GiB, {time.time() - began:.0f} s", flush=True)
        f.truncate(at)
        vocab = int(src.t["token_embd.weight"].shape[1])
        f.seek(0)
        f.write(HEAD.pack(MAGIC, VERSION, len(table), *numbers, 512, vocab, 4, 128, 0, table_at, at, 0))
        f.seek(table_at)
        f.write(b"".join(table))
    left = sorted(set(src.t) - src.used)
    if left:
        raise ValueError(f"{len(left)} tensors were not packed: {left[:8]}")
    part.replace(target)
    print(f"{target}: {len(table)} pieces, {at / 2**30:.2f} GiB, every GGUF tensor used, Q6_K rows proved byte for byte")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=TARGET)
    a = p.parse_args()
    pack(a.gguf, a.out)
