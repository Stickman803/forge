"""Pack real Qwen4 35B-A3B weights for dual-card PeerChannel runner, generate golden reference, and score outputs.

  real_qwen.py pack [--layers N] [--hub-experts 112] [--replicate-trunk]
  real_qwen.py prompt [--tokens "1,2,3,4"] [--out PATH]
  real_qwen.py ref [--layers N] [--tokens "1,2,3,4"]
  real_qwen.py lanes [--layers N] [--tokens "1,2,3,4"]
  real_qwen.py score --dir DIR [--layers N] [--tokens "1,2,3,4"]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from gguf import GGMLQuantizationType as GT
from gguf.quants import dequantize

HERE = Path(__file__).resolve().parent
FORGE_ROOT = HERE.parents[2]
sys.path[:0] = [str(FORGE_ROOT / "mem"), str(FORGE_ROOT / "bench"), str(FORGE_ROOT)]
import loader
import native
from forge_paths import HOME, MODELS

TRUNK = MODELS / "qwen4/trunk40-IQ4_XS.gguf"
PLE_GGUF = MODELS / "qwen4/Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf"
PACK_DIR = Path(os.environ.get("FORGE_QWEN_PACKS", MODELS / "forge/qwen4"))
OUT_DIR = Path(os.environ.get("FORGE_QWEN_OUT", HOME / "qwen"))
PART = 32 << 20

MAGIC = b"QWEN4F01"
HDR = struct.Struct("<8s16Q15Q")
H, F, NE, K, HC, HC_LR, V, LAYERS, B = 2048, 512, 256, 8, 4, 256, 248320, 40, 4
HC_DIM = HC * H
HEAD_HUB = 124160
HEAD_TWIN = V - HEAD_HUB
PLE_LAYER = 1
PLE_HEAD_DIM = 128
PLE_ROW_BYTES = 72
PLE_N_HEADS = 16
PLE_HIST = 9
A_BYTES = 917760
B_BYTES = 786432
IQ4_NL_BOOK = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
GGUF_TYPES = {"F32": GT.F32, "F16": GT.F16, "BF16": GT.BF16, "Q8_0": GT.Q8_0, "Q6_K": GT.Q6_K, "Q5_K": GT.Q5_K, "Q4_K": GT.Q4_K, "IQ4_XS": GT.IQ4_XS}


def read_span_fast(fd_cache, path, offset, nbytes):
    f = fd_cache.get(path)
    if f is None:
        f = open(path, "rb", buffering=PART)
        fd_cache[path] = f
    f.seek(offset)
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    done = 0
    while done < nbytes:
        chunk = min(PART, nbytes - done)
        got = f.readinto(mv[done:done + chunk])
        if not got:
            raise ValueError(f"short read on {path} at {offset + done}")
        done += got
    return np.frombuffer(buf, dtype=np.uint8)


def load_raw_tensor(fd_cache, table, name, want_type, want_shape):
    t = table[name]
    if t.type != want_type or t.shape != tuple(want_shape):
        raise ValueError(f"unexpected tensor {name}: got {t.type} {t.shape}, want {want_type} {want_shape}")
    return read_span_fast(fd_cache, t.file, t.at, t.bytes)


def dequant_tensor(fd_cache, table, name, want_type, want_shape):
    raw = load_raw_tensor(fd_cache, table, name, want_type, want_shape)
    if want_type == "F32":
        return raw.view("<f4").reshape(want_shape).astype(np.float32, copy=False)
    if want_type == "F16":
        return raw.view("<f2").reshape(want_shape).astype(np.float32)
    if want_type == "BF16":
        return (raw.view("<u2").astype("<u4") << 16).view("<f4").reshape(want_shape)
    return dequantize(raw, GGUF_TYPES[want_type]).reshape(want_shape).astype(np.float32)


def pack_one_expert(gate_raw, up_raw, down_raw):
    up_cat = np.concatenate([gate_raw, up_raw])
    lib = native.lib()
    w_up = 2 * F * H
    w_dn = H * F
    ua = np.empty(w_up // 4, np.uint8)
    ub = np.empty(w_up // 4, np.uint8)
    ux = np.empty(w_up // 256 * 8, np.uint8)
    ul = np.empty(4, np.int8)
    da = np.empty(w_dn // 4, np.uint8)
    db = np.empty(w_dn // 4, np.uint8)
    dx = np.empty(w_dn // 256 * 16, np.uint8)
    dl = np.empty(4, np.int8)
    lib.bp_split(3, native.ptr(up_cat), None, ctypes.c_size_t(w_up), native.ptr(ua), native.ptr(ub), native.ptr(ux), native.ptr(ul))
    lib.bp_split(2, native.ptr(down_raw), None, ctypes.c_size_t(w_dn), native.ptr(da), native.ptr(db), native.ptr(dx), native.ptr(dl))
    pad_u = -len(ux) % 256
    pad_d = -len(dx) % 256
    levels = np.zeros(256, np.uint8)
    levels[:4] = ul.view(np.uint8)
    levels[4:8] = dl.view(np.uint8)
    pa = np.concatenate([ua, da, ux, np.zeros(pad_u, np.uint8), dx, np.zeros(pad_d, np.uint8), levels])
    pb = np.concatenate([ub, db])
    assert pa.size == A_BYTES and pb.size == B_BYTES
    return pa, pb


GDN_ORDER = [h // 2 + 16 * (h % 2) for h in range(32)]


def gdn_heads_beside_their_key(suf, arr):
    if suf in ("attn_qkv.weight", "ssm_conv1d.weight"):
        rows = arr.reshape(8192, -1)
        v = rows[4096:].reshape(32, 128, -1)[GDN_ORDER].reshape(4096, -1)
        return np.ascontiguousarray(np.concatenate([rows[:4096], v], axis=0))
    if suf in ("attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_dt.bias", "ssm_a"):
        return np.ascontiguousarray(arr.reshape(32, -1)[GDN_ORDER])
    if suf == "ssm_out.weight":
        return np.ascontiguousarray(arr.reshape(H, 32, 4 * 34)[:, GDN_ORDER])
    return arr


def write_buffered(out, arr):
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    for off in range(0, len(mv), PART):
        out.write(mv[off:off + PART])


def write_card_pack(path, table, layers, hub, has_trunk, e_start, e_count, h_start, h_count, workers=8, tp_trunk=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    fd_cache = {}
    t0 = time.time()
    t_read = 0.0
    t_write = 0.0
    t_split = 0.0
    bytes_read = 0
    bytes_written = 0

    def timed_load(name, tp, sh):
        nonlocal t_read
        s0 = time.perf_counter()
        arr = load_raw_tensor(fd_cache, table, name, tp, sh)
        t_read += time.perf_counter() - s0
        return arr

    def timed_write(out_f, arr):
        nonlocal t_write
        s0 = time.perf_counter()
        write_buffered(out_f, arr)
        t_write += time.perf_counter() - s0

    try:
        with open(part, "wb", buffering=PART) as out:
            extra = [1 if tp_trunk else 0, 1] + [0] * 13
            hdr = HDR.pack(MAGIC, 1, layers, int(hub), int(has_trunk), e_start, e_count, h_start, h_count, H, F, NE, K, HC, HC_LR, V, 0, *extra)
            out.write(hdr)
            bytes_written += len(hdr)
            for l in range(layers):
                p = f"blk.{l}."
                if has_trunk:
                    if l == PLE_LAYER:
                        for suf, tp, sh in (
                            ("ple_key.weight", "BF16", (HC_DIM, H)),
                            ("ple_value.weight", "BF16", (H, H)),
                            ("ple_norm_key.weight", "F32", (HC_DIM,)),
                            ("ple_norm_query.weight", "F32", (HC_DIM,)),
                            ("ple_norm_conv.weight", "F32", (HC_DIM,)),
                            ("ple_conv1d.weight", "F16", (HC_DIM, 4)),
                        ):
                            arr = timed_load(p + suf, tp, sh)
                            timed_write(out, arr)
                            bytes_read += arr.nbytes
                            bytes_written += arr.nbytes
                    for suf, tp, sh in (
                        ("hc_attn_norm.weight", "F32", (HC_DIM,)),
                        ("hc_attn_down.weight", "Q8_0", (HC_LR, HC_DIM)),
                        ("hc_attn_up.weight", "Q6_K", (HC_DIM, HC_LR)),
                        ("hc_attn_inject.weight", "Q8_0", (HC, HC_DIM)),
                    ):
                        arr = timed_load(p + suf, tp, sh)
                        timed_write(out, arr)
                        bytes_read += arr.nbytes
                        bytes_written += arr.nbytes
                if has_trunk or tp_trunk:
                    hi = 0 if hub else 1
                    def slice_tp(suf, arr):
                        if not tp_trunk:
                            return arr
                        if suf == "attn_qkv.weight":
                            rows = arr.reshape(8192, -1)
                            q = rows[hi * 1024:(hi + 1) * 1024]
                            k = rows[2048 + hi * 1024:2048 + (hi + 1) * 1024]
                            v = rows[4096 + hi * 2048:4096 + (hi + 1) * 2048]
                            return np.ascontiguousarray(np.concatenate([q, k, v], axis=0))
                        if suf == "ssm_conv1d.weight":
                            rows = arr.reshape(8192, -1)
                            q = rows[hi * 1024:(hi + 1) * 1024]
                            k = rows[2048 + hi * 1024:2048 + (hi + 1) * 1024]
                            v = rows[4096 + hi * 2048:4096 + (hi + 1) * 2048]
                            return np.ascontiguousarray(np.concatenate([q, k, v], axis=0))
                        if suf in ("attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_dt.bias", "ssm_a", "attn_q.weight", "attn_k.weight", "attn_v.weight"):
                            arr.shape[0] // 2 if arr.ndim > 1 else len(arr) // 2
                            if suf in ("attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight"):
                                r_tot = {"attn_gate.weight": 4096, "ssm_alpha.weight": 32, "ssm_beta.weight": 32, "attn_q.weight": 8192, "attn_k.weight": 512, "attn_v.weight": 512}[suf]
                                rows = arr.reshape(r_tot, -1)
                                h2 = r_tot // 2
                                return np.ascontiguousarray(rows[hi * h2:(hi + 1) * h2])
                            else:
                                vals = arr.reshape(32, -1)
                                return np.ascontiguousarray(vals[hi * 16:(hi + 1) * 16])
                        if suf in ("ssm_out.weight", "attn_output.weight"):
                            rows = arr.reshape(H, 128 * 34)
                            return np.ascontiguousarray(rows[:, hi * 64 * 34:(hi + 1) * 64 * 34])
                        return arr
                    if l % 4 != 3:
                        specs = (
                            ("attn_qkv.weight", "Q5_K", (8192, H)),
                            ("attn_gate.weight", "Q5_K", (4096, H)),
                            ("ssm_alpha.weight", "Q8_0", (32, H)),
                            ("ssm_beta.weight", "Q8_0", (32, H)),
                            ("ssm_conv1d.weight", "F32", (8192, 4)),
                            ("ssm_dt.bias", "F32", (32,)),
                            ("ssm_a", "F32", (32,)),
                            ("ssm_norm.weight", "F32", (128,)),
                            ("ssm_out.weight", "Q8_0", (H, 4096)),
                        )
                    else:
                        specs = (
                            ("attn_q.weight", "Q8_0", (8192, H)),
                            ("attn_k.weight", "Q8_0", (512, H)),
                            ("attn_v.weight", "Q8_0", (512, H)),
                            ("attn_q_norm.weight", "F32", (256,)),
                            ("attn_k_norm.weight", "F32", (256,)),
                            ("attn_output.weight", "Q8_0", (H, 4096)),
                        )
                    for suf, tp, sh in specs:
                        arr = timed_load(p + suf, tp, sh)
                        bytes_read += arr.nbytes
                        arr = slice_tp(suf, gdn_heads_beside_their_key(suf, arr))
                        timed_write(out, arr)
                        bytes_written += arr.nbytes
                if has_trunk:
                    for suf, tp, sh in (
                        ("hc_ffn_norm.weight", "F32", (HC_DIM,)),
                        ("hc_ffn_down.weight", "Q8_0", (HC_LR, HC_DIM)),
                        ("hc_ffn_up.weight", "Q6_K", (HC_DIM, HC_LR)),
                        ("hc_ffn_inject.weight", "Q8_0", (HC, HC_DIM)),
                        ("ffn_gate_inp.weight", "F32", (NE, H)),
                        ("ffn_gate_inp_shexp.weight", "F32", (H,)),
                        ("ffn_gate_shexp.weight", "Q8_0", (F, H)),
                        ("ffn_up_shexp.weight", "Q8_0", (F, H)),
                        ("ffn_down_shexp.weight", "Q8_0", (H, F)),
                    ):
                        arr = timed_load(p + suf, tp, sh)
                        timed_write(out, arr)
                        bytes_read += arr.nbytes
                        bytes_written += arr.nbytes
                tg = table[p + "ffn_gate_exps.weight"]
                tu = table[p + "ffn_up_exps.weight"]
                td = table[p + "ffn_down_exps.weight"]
                g_step = tg.bytes // NE
                u_step = tu.bytes // NE
                d_step = td.bytes // NE
                s0 = time.perf_counter()
                g_all = read_span_fast(fd_cache, tg.file, tg.at + e_start * g_step, e_count * g_step)
                u_all = read_span_fast(fd_cache, tu.file, tu.at + e_start * u_step, e_count * u_step)
                d_all = read_span_fast(fd_cache, td.file, td.at + e_start * d_step, e_count * d_step)
                t_read += time.perf_counter() - s0
                bytes_read += g_all.nbytes + u_all.nbytes + d_all.nbytes
                def do_one(i):
                    return pack_one_expert(
                        g_all[i * g_step:(i + 1) * g_step],
                        u_all[i * u_step:(i + 1) * u_step],
                        d_all[i * d_step:(i + 1) * d_step],
                    )
                pa_buf = np.empty((e_count, A_BYTES), np.uint8)
                pb_buf = np.empty((e_count, B_BYTES), np.uint8)
                s1 = time.perf_counter()
                with ThreadPoolExecutor(workers) as pool:
                    for i, (pa, pb) in enumerate(pool.map(do_one, range(e_count))):
                        pa_buf[i] = pa
                        pb_buf[i] = pb
                t_split += time.perf_counter() - s1
                timed_write(out, pa_buf)
                timed_write(out, pb_buf)
                bytes_written += pa_buf.nbytes + pb_buf.nbytes
                if (l + 1) % 8 == 0 or l + 1 == layers:
                    dt = time.time() - t0
                    print(f"  [{'hub' if hub else 'twin'}] layer {l + 1}/{layers}: read {bytes_read / 1e9:.2f} GB ({bytes_read / 1e6 / max(t_read, 1e-6):.0f} MB/s io), wrote {bytes_written / 1e9:.2f} GB ({bytes_written / 1e6 / max(t_write, 1e-6):.0f} MB/s io), split {t_split:.1f}s, wall {dt:.1f}s", flush=True)
            if layers == LAYERS:
                if has_trunk:
                    for name, tp, sh in (
                        ("output_hc_norm.weight", "F32", (HC_DIM,)),
                        ("output_hc_down.weight", "Q8_0", (HC_LR, HC_DIM)),
                        ("output_hc_up.weight", "Q8_0", (HC_DIM, HC_LR)),
                    ):
                        arr = timed_load(name, tp, sh)
                        timed_write(out, arr)
                        bytes_read += arr.nbytes
                        bytes_written += arr.nbytes
                to = table["output.weight"]
                row_b = to.bytes // V
                s0 = time.perf_counter()
                head_arr = read_span_fast(fd_cache, to.file, to.at + h_start * row_b, h_count * row_b)
                t_read += time.perf_counter() - s0
                timed_write(out, head_arr)
                bytes_read += head_arr.nbytes
                bytes_written += head_arr.nbytes
    finally:
        for f in fd_cache.values():
            f.close()
    part.replace(path)
    dt = time.time() - t0
    print(f"PACKED {path}: {bytes_written / 1e9:.2f} GB in {dt:.1f} s (read {bytes_read / 1e6 / max(t_read, 1e-6):.0f} MB/s in {t_read:.1f}s, split {t_split:.1f}s, write {bytes_written / 1e6 / max(t_write, 1e-6):.0f} MB/s in {t_write:.1f}s)", flush=True)


def ngram_rows(tokens, mult, vocab, offset, eos_id=248044):
    n = len(tokens)
    out = np.empty((n, PLE_N_HEADS), dtype=np.uint32)
    for i in range(n):
        ctx = [int(tokens[i]), 0, 0]
        cut = False
        for s in (1, 2):
            t = -1 if cut or i - s < 0 else int(tokens[i - s])
            cut = cut or t < 0 or t == eos_id
            ctx[s] = eos_id if cut else t
        for ng in (2, 3):
            mixed = np.uint64(ctx[0]) * np.uint64(mult[0])
            for j in range(1, ng):
                mixed ^= np.uint64(ctx[j]) * np.uint64(mult[j])
            base = (ng - 2) * 8
            for g in range(8):
                h = base + g
                out[i, h] = np.uint32((int(mixed) % int(vocab[h])) + int(offset[h]))
    return out


def iq4nl_dequant_rows(ple_path, data_off, rows):
    n_tok, n_h = rows.shape
    out = np.empty((n_tok, n_h * PLE_HEAD_DIM), dtype=np.float32)
    with open(ple_path, "rb") as f:
        for i in range(n_tok):
            for h in range(n_h):
                r = int(rows[i, h])
                f.seek(data_off + r * PLE_ROW_BYTES)
                raw = np.frombuffer(f.read(PLE_ROW_BYTES), dtype=np.uint8).reshape(PLE_HEAD_DIM // 32, 18)
                d = raw[:, :2].copy().view("<f2").astype(np.float32)
                qs = raw[:, 2:]
                lo = IQ4_NL_BOOK[qs & 0x0F] * d
                hi = IQ4_NL_BOOK[qs >> 4] * d
                out[i, h * PLE_HEAD_DIM:(h + 1) * PLE_HEAD_DIM] = np.concatenate([lo, hi], axis=1).ravel()
    return out


def build_prompt_file(path, tokens_list):
    import model_ir
    h = loader.inspect(TRUNK)
    ple_facts, ple_tbl = model_ir.read_gguf(PLE_GGUF)
    _ = ple_facts
    ple_off = ple_tbl["per_layer_token_embd.weight"][2]
    mult = h.facts["qwen4exp.ple.layer_multipliers"]
    vocab = h.facts["qwen4exp.ple.head_vocab_sizes"]
    offset = h.facts["qwen4exp.ple.head_offsets"]
    eos_id = int(h.facts["qwen4exp.ple.eos_token_id"])
    t_emb = h.tensors["token_embd.weight"]
    row_b = t_emb.bytes // V
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(t_emb.file, "rb") as fe, open(path, "wb") as out:
        out.write(struct.pack("<i", len(tokens_list)))
        for ids in tokens_list:
            assert len(ids) % B == 0 and 0 < len(ids) <= 8192
            emb = np.empty((len(ids), H), dtype=np.float32)
            for i, tid in enumerate(ids):
                fe.seek(t_emb.at + int(tid) * row_b)
                raw = np.frombuffer(fe.read(row_b), dtype=np.uint8)
                emb[i] = dequantize(raw, GT.Q5_K).astype(np.float32)
            rows = ngram_rows(ids, mult, vocab, offset, eos_id)
            ple = iq4nl_dequant_rows(PLE_GGUF, ple_off, rows)
            out.write(struct.pack("<i", len(ids)))
            emb.tofile(out)
            ple.tofile(out)
    print(f"WROTE PROMPT {path} ({len(tokens_list)} prompts, sizes {[len(x) for x in tokens_list]})", flush=True)


def rms(x, w, eps=1e-6):
    x64 = np.asarray(x, np.float64)
    return (x64 / np.sqrt((x64 * x64).mean(-1, keepdims=True) + eps) * np.asarray(w, np.float64))


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def softmax(x):
    z = x - x.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def q8_act(x):
    x32 = np.asarray(x, np.float32)
    sc = np.maximum(np.abs(x32).max(-1, keepdims=True) / np.float32(127.0), np.float32(5.9604645e-8))
    return (np.clip(np.rint(x32 / sc), -127, 127) * sc).astype(np.float64)


def reference_forward(ids, layers, exact_quant=False):
    import model_ir
    h = loader.inspect(TRUNK)
    table = h.tensors
    _, ple_tbl = model_ir.read_gguf(PLE_GGUF)
    ple_off = ple_tbl["per_layer_token_embd.weight"][2]
    mult = h.facts["qwen4exp.ple.layer_multipliers"]
    vocab = h.facts["qwen4exp.ple.head_vocab_sizes"]
    offset = h.facts["qwen4exp.ple.head_offsets"]
    eos_id = int(h.facts["qwen4exp.ple.eos_token_id"])
    fd_cache = {}
    t_emb = table["token_embd.weight"]
    row_b = t_emb.bytes // V
    emb = np.empty((len(ids), H), dtype=np.float64)
    with open(t_emb.file, "rb") as fe:
        for i, tid in enumerate(ids):
            fe.seek(t_emb.at + int(tid) * row_b)
            emb[i] = dequantize(np.frombuffer(fe.read(row_b), dtype=np.uint8), GT.Q5_K).astype(np.float64)
    rows = ngram_rows(ids, mult, vocab, offset, eos_id)
    ple_emb = iq4nl_dequant_rows(PLE_GGUF, ple_off, rows).astype(np.float64)
    R = np.repeat(emb[:, None, :], HC, axis=1)
    hid = []
    T = len(ids)

    def aq(x):
        return q8_act(x) if exact_quant else x

    def hc_read_py(R_cur, p_prefix, up_type="Q6_K"):
        wn = dequant_tensor(fd_cache, table, p_prefix + "norm.weight", "F32", (HC_DIM,)).reshape(HC, H).astype(np.float64)
        wd = dequant_tensor(fd_cache, table, p_prefix + "down.weight", "Q8_0", (HC_LR, HC_DIM)).astype(np.float64)
        wu = dequant_tensor(fd_cache, table, p_prefix + "up.weight", up_type, (HC_DIM, HC_LR)).astype(np.float64)
        xn = rms(R_cur, wn)
        xf = aq(xn.reshape(T, HC_DIM))
        lo = aq(silu((xf @ wd.T) / HC))
        gate = sigmoid(lo @ wu.T).reshape(T, HC, H)
        mixed = (xn * gate).sum(1) / HC
        inj = None
        if up_type == "Q6_K":
            wi = dequant_tensor(fd_cache, table, p_prefix + "inject.weight", "Q8_0", (HC, HC_DIM)).astype(np.float64)
            inj = xf @ wi.T
        return mixed, inj

    try:
        for l in range(layers):
            p = f"blk.{l}."
            if l == PLE_LAYER:
                pk_w = dequant_tensor(fd_cache, table, p + "ple_key.weight", "BF16", (HC_DIM, H)).astype(np.float64)
                pv_w = dequant_tensor(fd_cache, table, p + "ple_value.weight", "BF16", (H, H)).astype(np.float64)
                nk = dequant_tensor(fd_cache, table, p + "ple_norm_key.weight", "F32", (HC_DIM,)).reshape(HC, H).astype(np.float64)
                nq = dequant_tensor(fd_cache, table, p + "ple_norm_query.weight", "F32", (HC_DIM,)).reshape(HC, H).astype(np.float64)
                nc = dequant_tensor(fd_cache, table, p + "ple_norm_conv.weight", "F32", (HC_DIM,)).reshape(HC, H).astype(np.float64)
                cw = dequant_tensor(fd_cache, table, p + "ple_conv1d.weight", "F16", (HC_DIM, 4)).astype(np.float64)
                key = rms((ple_emb @ pk_w.T).reshape(T, HC, H), nk)
                qry = rms(R, nq)
                val = ple_emb @ pv_w.T
                s = (key * qry).sum(-1) / math.sqrt(H)
                g = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
                gated = val[:, None, :] * g[:, :, None]
                ng = rms(gated, nc).reshape(T, HC_DIM)
                conv = np.zeros_like(ng)
                for t in range(T):
                    acc = np.zeros(HC_DIM, np.float64)
                    for k in range(4):
                        src_t = t - 9 + 3 * k
                        if src_t >= 0:
                            acc += ng[src_t] * cw[:, k]
                    conv[t] = silu(acc)
                R = R + gated + conv.reshape(T, HC, H)
            mixed, inj = hc_read_py(R, p + "hc_attn_")
            mq = aq(mixed)
            if l % 4 != 3:
                wqkv = dequant_tensor(fd_cache, table, p + "attn_qkv.weight", "Q5_K", (8192, H)).astype(np.float64)
                wz = dequant_tensor(fd_cache, table, p + "attn_gate.weight", "Q5_K", (4096, H)).astype(np.float64)
                wa = dequant_tensor(fd_cache, table, p + "ssm_alpha.weight", "Q8_0", (32, H)).astype(np.float64)
                wb = dequant_tensor(fd_cache, table, p + "ssm_beta.weight", "Q8_0", (32, H)).astype(np.float64)
                wt = dequant_tensor(fd_cache, table, p + "ssm_conv1d.weight", "F32", (8192, 4)).astype(np.float64)
                dt = dequant_tensor(fd_cache, table, p + "ssm_dt.bias", "F32", (32,)).astype(np.float64)
                ra = dequant_tensor(fd_cache, table, p + "ssm_a", "F32", (32,)).astype(np.float64)
                gn = dequant_tensor(fd_cache, table, p + "ssm_norm.weight", "F32", (128,)).astype(np.float64)
                wo = dequant_tensor(fd_cache, table, p + "ssm_out.weight", "Q8_0", (H, 4096)).astype(np.float64)
                raw = np.concatenate([np.zeros((3, 8192)), mq @ wqkv.T], axis=0)
                cv = silu(sum(raw[i:i + T] * wt[:, i] for i in range(4))).reshape(T, 64, 128)
                q = cv[:, :16] / np.sqrt((cv[:, :16] ** 2).sum(-1, keepdims=True) + 1e-6)
                k = cv[:, 16:32] / np.sqrt((cv[:, 16:32] ** 2).sum(-1, keepdims=True) + 1e-6)
                if exact_quant:
                    q = q.astype(np.float16).astype(np.float64)
                    k = k.astype(np.float16).astype(np.float64)
                v = cv[:, 32:]
                z = mq @ wz.T
                alpha = mq @ wa.T
                beta = sigmoid(mq @ wb.T)
                g_log = np.log1p(np.exp(np.clip(alpha + dt, -40, 20)))
                g_log = np.where(alpha + dt > 20, alpha + dt, g_log) * ra
                state = np.zeros((32, 128, 128), np.float64)
                yy = np.empty((T, 32, 128), np.float64)
                for t in range(T):
                    if exact_quant and t > 0 and t % B == 0:
                        state = state.astype(np.float16).astype(np.float64)
                    for hv in range(32):
                        hk = hv % 16
                        decay = math.exp(g_log[t, hv])
                        st = state[hv] * decay
                        kv = st @ k[t, hk]
                        delta = (v[t, hv] - kv) * beta[t, hv]
                        st = st + np.outer(delta, k[t, hk])
                        state[hv] = st
                        yy[t, hv] = (st @ q[t, hk]) / math.sqrt(128.0)
                yo = aq((rms(yy, gn).reshape(T, 4096)) * sigmoid(z))
                bo = yo @ wo.T
            else:
                wq = dequant_tensor(fd_cache, table, p + "attn_q.weight", "Q8_0", (8192, H)).astype(np.float64)
                wk = dequant_tensor(fd_cache, table, p + "attn_k.weight", "Q8_0", (512, H)).astype(np.float64)
                wv = dequant_tensor(fd_cache, table, p + "attn_v.weight", "Q8_0", (512, H)).astype(np.float64)
                qn = dequant_tensor(fd_cache, table, p + "attn_q_norm.weight", "F32", (256,)).astype(np.float64)
                kn = dequant_tensor(fd_cache, table, p + "attn_k_norm.weight", "F32", (256,)).astype(np.float64)
                wo = dequant_tensor(fd_cache, table, p + "attn_output.weight", "Q8_0", (H, 4096)).astype(np.float64)
                qf = (mq @ wq.T).reshape(T, 16, 512)
                qq = rms(qf[..., :256], qn)
                gg = qf[..., 256:]
                kk = rms((mq @ wk.T).reshape(T, 2, 256), kn)
                vv = (mq @ wv.T).reshape(T, 2, 256)
                inv = 10000000.0 ** (-2.0 * np.arange(32) / 64.0)
                ang = np.arange(T)[:, None] * inv[None, :]
                c_t, s_t = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
                for arr in (qq, kk):
                    a0, a1 = arr[..., :32].copy(), arr[..., 32:64].copy()
                    arr[..., :32] = a0 * c_t - a1 * s_t
                    arr[..., 32:64] = a0 * s_t + a1 * c_t
                att = np.empty((T, 16, 256), np.float64)
                if exact_quant:
                    qq = q8_act(qq)
                    kk = q8_act(kk)
                    v_max = np.abs(vv).max(-1, keepdims=True)
                    vv = q8_act(vv)
                    for t in range(T):
                        for qh in range(16):
                            kh = qh // 8
                            vm = v_max[:t + 1, kh].ravel()
                            sc = (kk[:t + 1, kh] @ qq[t, qh]) / math.sqrt(256.0) + np.log(vm)
                            e = np.rint(127.0 * np.exp(sc - sc.max())) / vm
                            att[t, qh] = (e @ vv[:t + 1, kh]) / e.sum()
                else:
                    for t in range(T):
                        for qh in range(16):
                            kh = qh // 8
                            sc = (kk[:t + 1, kh] @ qq[t, qh]) / math.sqrt(256.0)
                            wt_a = softmax(sc)
                            att[t, qh] = wt_a @ vv[:t + 1, kh]
                bo = aq((att * sigmoid(gg)).reshape(T, 4096)) @ wo.T
            R = R + bo[:, None, :] * (2.0 * sigmoid(inj / HC))[:, :, None]
            mixed, inj = hc_read_py(R, p + "hc_ffn_")
            mq = aq(mixed)
            wr = dequant_tensor(fd_cache, table, p + "ffn_gate_inp.weight", "F32", (NE, H)).astype(np.float64)
            logits_r = mixed @ wr.T
            probs = softmax(logits_r)
            order = np.argsort(-probs, axis=-1, kind="stable")[:, :K]
            wts = np.take_along_axis(probs, order, axis=-1)
            wts = wts / np.maximum(wts.sum(-1, keepdims=True), 2.0 ** -14)
            tg = table[p + "ffn_gate_exps.weight"]
            tu = table[p + "ffn_up_exps.weight"]
            td = table[p + "ffn_down_exps.weight"]
            g_step, u_step, d_step = tg.bytes // NE, tu.bytes // NE, td.bytes // NE
            part = np.zeros((T, H), np.float64)
            cache_e = {}
            for t in range(T):
                for j in range(K):
                    eid = int(order[t, j])
                    if eid not in cache_e:
                        eg = dequantize(read_span_fast(fd_cache, tg.file, tg.at + eid * g_step, g_step), GT.IQ4_XS).reshape(F, H).astype(np.float64)
                        eu = dequantize(read_span_fast(fd_cache, tu.file, tu.at + eid * u_step, u_step), GT.IQ4_XS).reshape(F, H).astype(np.float64)
                        ed = dequantize(read_span_fast(fd_cache, td.file, td.at + eid * d_step, d_step), GT.Q4_K).reshape(H, F).astype(np.float64)
                        cache_e[eid] = (eg, eu, ed)
                    eg, eu, ed = cache_e[eid]
                    part[t] += wts[t, j] * (aq(silu(mq[t] @ eg.T) * (mq[t] @ eu.T)) @ ed.T)
            sg_w = dequant_tensor(fd_cache, table, p + "ffn_gate_inp_shexp.weight", "F32", (H,)).astype(np.float64)
            su_g = dequant_tensor(fd_cache, table, p + "ffn_gate_shexp.weight", "Q8_0", (F, H)).astype(np.float64)
            su_u = dequant_tensor(fd_cache, table, p + "ffn_up_shexp.weight", "Q8_0", (F, H)).astype(np.float64)
            sd_w = dequant_tensor(fd_cache, table, p + "ffn_down_shexp.weight", "Q8_0", (H, F)).astype(np.float64)
            sg = sigmoid(mixed @ sg_w)
            sh = aq(silu(mq @ su_g.T) * (mq @ su_u.T)) @ sd_w.T
            R = R + (part + sg[:, None] * sh)[:, None, :] * (2.0 * sigmoid(inj / HC))[:, :, None]
            hid.append(R.reshape(T, HC_DIM).astype(np.float32))
            print(f"  ref{'(q8)' if exact_quant else ''} layer {l}: norm={np.linalg.norm(hid[-1]):.4f}", flush=True)
    finally:
        for f in fd_cache.values():
            f.close()
    return np.stack(hid, axis=0)


def pack_paths(layers):
    return PACK_DIR / f"qwen4-hub-{layers}.pack", PACK_DIR / f"qwen4-twin-{layers}.pack"


def compare_hid(name, want, got):
    errs = []
    for l in range(len(want)):
        a, b = want[l].astype(np.float64).ravel(), got[l].astype(np.float64).ravel()
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))
        errs.append((cos, rel))
        print(f"  {name} layer {l}: cosine={cos:.7f} rel_err={rel:.4e}", flush=True)
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("pack", "prompt", "ref", "lanes", "score"))
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--hub-experts", type=int, default=112)
    ap.add_argument("--replicate-trunk", action="store_true")
    ap.add_argument("--tp-trunk", action="store_true")
    ap.add_argument("--exact-quant", action="store_true")
    ap.add_argument("--tokens", default="198,791,4888,374,264,1296,13,358")
    ap.add_argument("--out", default="")
    ap.add_argument("--dir", default="")
    args = ap.parse_args()
    ids = [int(x) for x in args.tokens.split(",")]
    if args.what == "pack":
        h = loader.inspect(TRUNK)
        p_hub, p_twin = pack_paths(args.layers)
        write_card_pack(p_hub, h.tensors, args.layers, True, True, 0, args.hub_experts, 0, HEAD_HUB, tp_trunk=args.tp_trunk)
        write_card_pack(p_twin, h.tensors, args.layers, False, args.replicate_trunk, args.hub_experts, NE - args.hub_experts, HEAD_HUB, HEAD_TWIN, tp_trunk=args.tp_trunk)
    elif args.what == "prompt":
        build_prompt_file(Path(args.out) if args.out else PACK_DIR / f"prompt-{len(ids)}.in", [ids])
    elif args.what == "ref":
        ref = reference_forward(ids, args.layers, exact_quant=args.exact_quant)
        suf = "-q8" if args.exact_quant else ""
        out = Path(args.out) if args.out else PACK_DIR / f"ref-{args.layers}-{len(ids)}{suf}.npy"
        np.save(out, ref)
        print(f"SAVED {out} shape={ref.shape}", flush=True)
    elif args.what == "lanes":
        p_hub, p_twin = pack_paths(args.layers)
        if not (p_hub.exists() and p_twin.exists()):
            h = loader.inspect(TRUNK)
            write_card_pack(p_hub, h.tensors, args.layers, True, True, 0, args.hub_experts, 0, HEAD_HUB)
            write_card_pack(p_twin, h.tensors, args.layers, False, args.replicate_trunk, args.hub_experts, NE - args.hub_experts, HEAD_HUB, HEAD_TWIN)
        prompt = PACK_DIR / f"prompt-{len(ids)}.in"
        if not prompt.exists():
            build_prompt_file(prompt, [ids])
        ref_path = PACK_DIR / f"ref-{args.layers}-{len(ids)}.npy"
        if not ref_path.exists():
            np.save(ref_path, reference_forward(ids, args.layers, exact_quant=False))
        q8_path = PACK_DIR / f"ref-{args.layers}-{len(ids)}-q8.npy"
        if not q8_path.exists():
            np.save(q8_path, reference_forward(ids, args.layers, exact_quant=True))
        out_bin = OUT_DIR / f"lanes-{args.layers}.out"
        exe = OUT_DIR / "real_qwen_lanes.exe"
        subprocess.run([str(exe), str(p_hub), str(p_twin), str(prompt), str(out_bin), str(args.layers)], check=True)
        got = np.fromfile(out_bin, "<f4").reshape(len(ids) // B, args.layers, B, HC_DIM).transpose(1, 0, 2, 3).reshape(args.layers, len(ids), HC_DIM)
        want_q8 = np.load(q8_path)
        want_fp = np.load(ref_path)
        errs_q8 = compare_hid("lanes vs exact-quant fp64", want_q8, got)
        errs_fp = compare_hid("lanes vs pure fp64", want_fp, got)
        ok_q8 = all(c >= 0.999999 and r <= 1e-5 for c, r in errs_q8)
        ok_fp = all(c >= 0.99 for c, _ in errs_fp)
        ok = ok_q8 and ok_fp
        print(f"REAL_QWEN_LANES {'OK' if ok else 'FAILED'} (exact_quant={ok_q8}, pure_fp64={ok_fp})", flush=True)
        sys.exit(0 if ok else 1)
    elif args.what == "score":
        d = Path(args.dir)
        raw = np.fromfile(d / "result.bin", "<f4")
        chunks = len(ids) // B
        stride = (B * V + args.layers * B * HC_DIM) if args.layers == LAYERS else (args.layers * B * HC_DIM)
        need = chunks * stride
        if raw.size < need:
            raise ValueError(f"result.bin short: got {raw.size} floats, need >= {need}")
        block = raw[:need].reshape(chunks, stride)
        if args.layers == LAYERS:
            logits = block[:, :B * V].reshape(len(ids), V)
            finite = bool(np.isfinite(logits).all())
            print(f"  logits: shape={logits.shape} finite={finite} min={logits.min():.3f} max={logits.max():.3f} top_ids={logits.argmax(-1).tolist()}", flush=True)
            got_tr = block[:, B * V:].reshape(chunks, args.layers, B, HC_DIM)
        else:
            finite = True
            got_tr = block.reshape(chunks, args.layers, B, HC_DIM)
        got_tr = got_tr.transpose(1, 0, 2, 3).reshape(args.layers, len(ids), HC_DIM)
        ref_path = PACK_DIR / f"ref-{args.layers}-{len(ids)}.npy"
        q8_path = PACK_DIR / f"ref-{args.layers}-{len(ids)}-q8.npy"
        ok = finite
        if q8_path.exists():
            errs_q8 = compare_hid("gpu vs exact-quant fp64", np.load(q8_path), got_tr)
            ok = ok and all(c >= 0.999999 and r <= 1e-5 for c, r in errs_q8)
        if ref_path.exists():
            errs_fp = compare_hid("gpu vs pure fp64", np.load(ref_path), got_tr)
            ok = ok and all(c >= 0.99 for c, _ in errs_fp)
        print("REAL_QWEN_SCORE", "OK" if ok else "FAILED", flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

