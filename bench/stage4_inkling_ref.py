import argparse
import json
import math
import pathlib
import struct
import subprocess
import sys

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize

F64 = np.float64
MAGIC = 0x5334494E


def _f16_scale(rng, count, lo, hi):
    return (rng.uniform(lo, hi, count)).astype("<f2")


def gen_q8_0(rng, rows, cols, scale=0.01):
    sb = cols // 32
    raw = rng.integers(0, 256, (rows * sb, 34), np.uint8)
    raw[:, 0:2] = _f16_scale(rng, rows * sb, 0.5 * scale, 1.5 * scale)[:, None].view(np.uint8)
    raw = raw.reshape(rows, sb * 34)
    w = dequantize(raw, T.Q8_0).astype(F64)
    return raw, w


def gen_q4_k(rng, rows, cols, d_scale=0.004, m_scale=0.002):
    sb = (cols + 255) // 256
    raw = rng.integers(0, 256, (rows * sb, 144), np.uint8)
    raw[:, 0:2] = _f16_scale(rng, rows * sb, 0.5 * d_scale, 1.5 * d_scale)[:, None].view(np.uint8)
    raw[:, 2:4] = _f16_scale(rng, rows * sb, 0.5 * m_scale, 1.5 * m_scale)[:, None].view(np.uint8)
    raw = raw.reshape(rows, sb * 144)
    w = dequantize(raw, T.Q4_K).astype(F64)[:, :cols]
    return raw, w


def gen_q6_k(rng, rows, cols, d_scale=0.002):
    sb = (cols + 255) // 256
    raw = rng.integers(0, 256, (rows * sb, 210), np.uint8)
    raw[:, 208:210] = _f16_scale(rng, rows * sb, 0.5 * d_scale, 1.5 * d_scale)[:, None].view(np.uint8)
    raw = raw.reshape(rows, sb * 210)
    w = dequantize(raw, T.Q6_K).astype(F64)[:, :cols]
    return raw, w


def gen_iq4_xs(rng, rows, cols, d_scale=0.00012):
    sb = (cols + 255) // 256
    nblk = rows * sb
    raw = rng.integers(0, 256, (nblk, 136), np.uint8)
    raw[:, 0:2] = _f16_scale(rng, nblk, 0.7 * d_scale, 1.3 * d_scale)[:, None].view(np.uint8)
    ls = rng.choice(np.array([-3, -2, -1, 1, 2, 3], dtype=np.int32), size=(nblk, 8)) + 32
    sh = np.zeros(nblk, dtype=np.uint16)
    sl = np.zeros((nblk, 4), dtype=np.uint8)
    for j in range(8):
        sh |= ((ls[:, j] >> 4).astype(np.uint16) & 3) << (2 * j)
        sl[:, j >> 1] |= (ls[:, j].astype(np.uint8) & 15) << (4 * (j & 1))
    raw[:, 2:4] = sh[:, None].view(np.uint8)
    raw[:, 4:8] = sl
    raw = raw.reshape(rows, sb * 136)
    w = dequantize(raw, T.IQ4_XS).astype(F64)[:, :cols]
    return raw, w


def rmsnorm(x):
    return x / np.sqrt(np.mean(x * x) + 1e-5)


def silu(x):
    return x / (1.0 + np.exp(-x))


def topk_weight_sum(logits, k):
    z = logits - np.max(logits)
    e = np.exp(z)
    p = e / np.sum(e)
    return float(np.sum(np.sort(p)[::-1][:k]) * 0.25)


def metrics(got, want):
    g = np.asarray(got, dtype=F64).ravel()
    w = np.asarray(want, dtype=F64).ravel()
    max_abs = float(np.max(np.abs(g - w)))
    denom_w = float(np.linalg.norm(w))
    denom_g = float(np.linalg.norm(g))
    rel_err = float(np.linalg.norm(g - w) / max(denom_w, 1e-30))
    cosine = float(np.dot(g, w) / max(denom_g * denom_w, 1e-30))
    return {"cosine": cosine, "rel_err": rel_err, "max_abs": max_abs, "n": int(g.size)}


def build_fixture(spec_path, seed, t_steps, probe_rows, b_rows):
    spec = json.loads(pathlib.Path(spec_path).read_text(encoding="utf-8"))
    tc = spec["config"]["text_config"]
    n_phys = int(tc["num_hidden_layers"])
    layer_visit = [int(i) for i in spec["layer_visit"]]
    n_visits = len(layer_visit)
    hidden = int(tc["hidden_size"])
    expert_hid = int(tc["moe_intermediate_size"])
    experts_per_layer = int(tc["n_routed_experts"])
    top_k = int(tc["num_experts_per_tok"])

    rng = np.random.default_rng(seed)
    parts = [struct.pack("<10I", MAGIC, n_phys, n_visits, hidden, expert_hid, experts_per_layer, b_rows, t_steps, probe_rows, top_k)]

    x_init = rng.normal(0.0, 1.0, (t_steps, hidden)).astype(np.float32)
    parts.append(x_init.tobytes())

    phys = []
    for _ in range(n_phys):
        rr, rw = gen_q8_0(rng, experts_per_layer, hidden, 0.0004)
        gr, gw = gen_iq4_xs(rng, expert_hid, hidden, 0.00012)
        ur, uw = gen_iq4_xs(rng, expert_hid, hidden, 0.00012)
        dr, dw = gen_iq4_xs(rng, hidden, expert_hid, 0.00035)
        parts.extend((rr.tobytes(), gr.tobytes(), ur.tobytes(), dr.tobytes()))
        phys.append((rw, gw, uw, dw))

    x_qkv = rng.normal(0.0, 1.0, (b_rows, hidden)).astype(np.float32)
    w_qkv_raw, w_qkv = gen_q4_k(rng, probe_rows, hidden)
    x_out = rng.normal(0.0, 1.0, (b_rows, 3072)).astype(np.float32)
    w_out_raw, w_out = gen_q4_k(rng, probe_rows, 3072)
    x_head = rng.normal(0.0, 1.0, (b_rows, hidden)).astype(np.float32)
    w_head_raw, w_head = gen_q6_k(rng, probe_rows, hidden)
    parts.extend((x_qkv.tobytes(), w_qkv_raw.tobytes(), x_out.tobytes(), w_out_raw.tobytes(), x_head.tobytes(), w_head_raw.tobytes()))

    meta = {
        "n_phys": n_phys,
        "n_visits": n_visits,
        "layer_visit": layer_visit,
        "hidden": hidden,
        "expert_hid": expert_hid,
        "experts_per_layer": experts_per_layer,
        "b_rows": b_rows,
        "t_steps": t_steps,
        "probe_rows": probe_rows,
        "top_k": top_k,
    }
    data = {
        "x_init": x_init.astype(F64),
        "phys": phys,
        "x_qkv": x_qkv.astype(F64),
        "w_qkv": w_qkv,
        "x_out": x_out.astype(F64),
        "w_out": w_out,
        "x_head": x_head.astype(F64),
        "w_head": w_head,
    }
    return b"".join(parts), meta, data


def reference_fp64(meta, data):
    n_visits = meta["n_visits"]
    layer_visit = meta["layer_visit"]
    hidden = meta["hidden"]
    t_steps = meta["t_steps"]
    top_k = meta["top_k"]

    kv_base = np.zeros((n_visits, t_steps, hidden), dtype=F64)
    x_final = np.zeros((t_steps, hidden), dtype=F64)
    weights_trace = np.zeros((t_steps, n_visits), dtype=F64)

    for t in range(t_steps):
        x_cur = rmsnorm(data["x_init"][t].copy())
        for v in range(n_visits):
            p = layer_visit[v]
            kv_base[v, t] = x_cur
            x_in = x_cur if t == 0 else (0.75 * x_cur + 0.25 * kv_base[v, t - 1])
            rw, gw, uw, dw = data["phys"][p]
            r_logits = rw @ x_in
            w_v = topk_weight_sum(r_logits, top_k)
            weights_trace[t, v] = w_v
            h = silu(gw @ x_in) * (uw @ x_in)
            partial = (dw @ h) * w_v
            x_cur = rmsnorm(x_cur + partial)
        x_final[t] = x_cur

    loop_sum = kv_base[6, 0] + kv_base[18, 0] + kv_base[30, 0]
    qkv_probe = data["x_qkv"] @ data["w_qkv"].T
    out_probe = data["x_out"] @ data["w_out"].T
    head_probe = data["x_head"] @ data["w_head"].T
    return {
        "kv_base": kv_base,
        "x_final": x_final,
        "weights_trace": weights_trace,
        "loop_sum": loop_sum,
        "qkv_probe": qkv_probe,
        "out_probe": out_probe,
        "head_probe": head_probe,
    }


def unpack_output(path, meta):
    raw = pathlib.Path(path).read_bytes()
    n_visits = meta["n_visits"]
    t_steps = meta["t_steps"]
    hidden = meta["hidden"]
    b_rows = meta["b_rows"]
    probe_rows = meta["probe_rows"]
    shapes = [
        ("kv_base", (n_visits, t_steps, hidden)),
        ("x_final", (t_steps, hidden)),
        ("weights_trace", (t_steps, n_visits)),
        ("loop_sum", (hidden,)),
        ("qkv_probe", (b_rows, probe_rows)),
        ("out_probe", (b_rows, probe_rows)),
        ("head_probe", (b_rows, probe_rows)),
    ]
    out = {}
    off = 0
    for name, shape in shapes:
        count = math.prod(shape)
        arr = np.frombuffer(raw, dtype=np.float32, count=count, offset=off).reshape(shape).copy()
        out[name] = arr
        off += count * 4
    if off != len(raw):
        raise ValueError(f"output size mismatch: got {len(raw)}, expected {off}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--t-steps", type=int, default=2)
    ap.add_argument("--probe-rows", type=int, default=8)
    ap.add_argument("--b-rows", type=int, default=4)
    ap.add_argument("--min-cosine", type=float, default=0.999999)
    a = ap.parse_args()

    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fix_bytes, meta, data = build_fixture(a.spec, a.seed, a.t_steps, a.probe_rows, a.b_rows)
    fix_path = out_dir / "stage4_inkling_fixture.bin"
    fix_path.write_bytes(fix_bytes)

    ref = reference_fp64(meta, data)

    clean_out = out_dir / "stage4_inkling_clean.bin"
    r_clean = subprocess.run([a.exe, str(fix_path), str(clean_out)], capture_output=True, text=True, check=True)
    print(r_clean.stdout.strip())
    got_clean = unpack_output(clean_out, meta)

    alias_out = out_dir / "stage4_inkling_alias.bin"
    r_alias = subprocess.run([a.exe, str(fix_path), str(alias_out), "--corrupt-kv-alias"], capture_output=True, text=True, check=True)
    print(r_alias.stdout.strip())
    got_alias = unpack_output(alias_out, meta)

    ok = True
    print("=== CLEAN vs FP64 ===")
    for k in ("kv_base", "x_final", "weights_trace", "loop_sum", "qkv_probe", "out_probe", "head_probe"):
        m = metrics(got_clean[k], ref[k])
        passed = math.isfinite(m["cosine"]) and m["cosine"] >= a.min_cosine
        ok = ok and passed
        print(f"{'PASS' if passed else 'FAIL'} {k:<14} cosine={m['cosine']:.9f} rel_err={m['rel_err']:.3e} max_abs={m['max_abs']:.3e} n={m['n']}")

    print("=== REPEATED VISIT KV DISTINCTNESS (phys=6 -> visits 6, 18, 30) ===")
    for phys_idx in (6, 11, 17):
        vs = [i for i, p in enumerate(meta["layer_visit"]) if p == phys_idx]
        d01 = float(np.linalg.norm(got_clean["kv_base"][vs[0], 0] - got_clean["kv_base"][vs[1], 0]))
        d12 = float(np.linalg.norm(got_clean["kv_base"][vs[1], 0] - got_clean["kv_base"][vs[2], 0]))
        d02 = float(np.linalg.norm(got_clean["kv_base"][vs[0], 0] - got_clean["kv_base"][vs[2], 0]))
        distinct = min(d01, d12, d02) > 1e-3
        ok = ok and distinct
        print(f"{'PASS' if distinct else 'FAIL'} phys={phys_idx:<2} visits={vs} l2(v0,v1)={d01:.4f} l2(v1,v2)={d12:.4f} l2(v0,v2)={d02:.4f}")

    print("=== NEGATIVE CONTROL: CORRUPTED KV ALIAS (kv=phys) vs FP64 ===")
    alias_failed_kv = False
    alias_failed_x = False
    for k in ("kv_base", "x_final"):
        m = metrics(got_alias[k], ref[k])
        failed = (not math.isfinite(m["cosine"])) or m["cosine"] < a.min_cosine
        if k == "kv_base":
            alias_failed_kv = failed
        if k == "x_final":
            alias_failed_x = failed
        print(f"{'CAUGHT' if failed else 'MISSED'} alias_{k:<8} cosine={m['cosine']:.9f} rel_err={m['rel_err']:.3e} max_abs={m['max_abs']:.3e}")
    ok = ok and alias_failed_kv and alias_failed_x

    fix_path.unlink(missing_ok=True)
    clean_out.unlink(missing_ok=True)
    alias_out.unlink(missing_ok=True)
    print(f"STAGE4_PARITY_VERDICT={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
