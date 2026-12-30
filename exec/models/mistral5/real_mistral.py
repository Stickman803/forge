"""Fast Mistral 5 Nano 95B packer for Forge using 32 MB buffered sequential reads.

Reads consolidated-*.safetensors sequentially in 32 MiB chunks (never 4 KiB reads)
and writes:
  mistral.idx          manifest + block table + hottest-first expert ranking
  dense_hub.pack       blocks 0..N-1 hub dense share (GDP heads 0..11, attn, FFNs, router, latent, norms, head[0..131071])
  dense_twin.pack      blocks 0..N-1 twin dense share (GDP heads 12..23, head[131072..262143])
  embed.bin            BF16 token embeddings [262144, 3072] (when packing full model or --with-embed)
  experts_a.bin        MXFP4 2-bit high plane + E8M0 scales + 4-byte levels (1,769,728 B / expert)
  experts_b.bin        MXFP4 2-bit low plane (1,572,864 B / expert)

Usage:
  real_mistral.py pack [--src DIR] [--out DIR] [--layers N] [--max-experts E] [--profile PATH] [--with-embed] [--skip-experts]
  real_mistral.py bench-read [--src DIR] [--bytes MB]
"""
import argparse
import json
from pathlib import Path
import struct
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from forge_paths import MODELS

import numpy as np

import mistral_spec

BUF_BYTES = 32 << 20
DEFAULT_SRC = MODELS / "mistral5-nano"
DEFAULT_PROFILE = MODELS / "mistral5-nano-pack/m5_profile.bin"

PACK_MAGIC = b"FGM5N01\x00"
PACK_VERSION = 1

SHAPE, _, BLOCK_ROWS = mistral_spec.live()
DIM = SHAPE["kDim"]
STREAMS = SHAPE["kStreams"]
N_BLOCKS = SHAPE["kBlocks"]
N_MOE = SHAPE["kMoeBlocks"]
VOCAB = SHAPE["kVocab"]
HEAD_HUB = SHAPE["kHeadHub"]
HEAD_TWIN = VOCAB - HEAD_HUB
ATTN_HEADS = SHAPE["kAttnHeads"]
KV_HEADS = SHAPE["kKvHeads"]
HEAD_DIM = SHAPE["kHeadDim"]
FFN_HIDDEN = SHAPE["kFfnHidden"]
GDP_HEADS = SHAPE["kGdpHeads"]
GDP_HUB_HEADS = SHAPE["kGdpHubHeads"]
GDP_TWIN_HEADS = GDP_HEADS - GDP_HUB_HEADS
GDP_QK = SHAPE["kGdpQkDim"]
GDP_V = SHAPE["kGdpVDim"]
GDP_STEPS = SHAPE["kGdpSteps"]
GDP_ELEMS = GDP_QK + GDP_STEPS * (GDP_QK + GDP_V)
GDP_ROWS = GDP_ELEMS + GDP_V + GDP_STEPS + 1
EXPERTS = SHAPE["kExperts"]
TOPK = SHAPE["kTopK"]
LATENT = SHAPE["kLatent"]
EXP_HIDDEN = SHAPE["kExpHidden"]
IDX_HEADS = SHAPE["kIdxHeads"]
IDX_DIM = SHAPE["kIdxDim"]
IDX_TOPK = SHAPE["kIdxTopK"]

MXFP4_BOOK = np.array([0, 10, 20, 30, 40, 60, 80, 120, 0, -10, -20, -30, -40, -60, -80, -120], dtype=np.int8)
PLANE_UP_CODES = EXP_HIDDEN * LATENT // 4
PLANE_DOWN_CODES = LATENT * EXP_HIDDEN // 4
PLANE_UP_AUX = EXP_HIDDEN * LATENT // 32
PLANE_DOWN_AUX = LATENT * EXP_HIDDEN // 32
PLANE_AUX_AT = PLANE_UP_CODES + PLANE_DOWN_CODES
PLANE_LEVELS_AT = PLANE_AUX_AT + PLANE_UP_AUX + PLANE_DOWN_AUX
PLANE_A_BYTES = PLANE_LEVELS_AT + 256
PLANE_B_BYTES = PLANE_UP_CODES + PLANE_DOWN_CODES

_E4M3_POS = np.array(
    [
        (m * 0.001953125 if e == 0 else (8 + m) * (2.0 ** (e - 10)))
        for e in range(16)
        for m in range(8)
    ],
    dtype=np.float32,
)[:127]
_E4M3_MIDS = 0.5 * (_E4M3_POS[:-1] + _E4M3_POS[1:])


BLOCKS = [(n, *row) for n, row in enumerate(BLOCK_ROWS)]


def split_mxfp4(codes: np.ndarray, scales: np.ndarray):
    """Exact bit-for-bit NumPy equivalent of forge::bitplane::split<Mxfp4> + find_levels<Mxfp4>."""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    scales = np.ascontiguousarray(scales, dtype=np.uint8)
    weights = codes.size * 2
    assert weights % 128 == 0 and scales.size * 32 == weights
    stripes = weights // 128
    # codes is [stripes, 4 groups, 16 bytes]; low nibble = even col, high nibble = odd col
    raw = codes.reshape(stripes, 4, 16)
    c = np.empty((stripes, 4, 32), dtype=np.uint8)
    c[:, :, 0::2] = raw & 0x0F
    c[:, :, 1::2] = (raw >> 4) & 0x0F
    top = (c >> 2) & 0x03
    low = c & 0x03
    a = (top[:, 0] | (top[:, 1] << 2) | (top[:, 2] << 4) | (top[:, 3] << 6)).astype(np.uint8)
    b = (low[:, 0] | (low[:, 1] << 2) | (low[:, 2] << 4) | (low[:, 3] << 6)).astype(np.uint8)
    aux = scales.reshape(stripes, 4)
    sc_f32 = (aux.astype(np.uint32) << 23).view(np.float32).astype(np.float64)
    energy = (sc_f32 * sc_f32)[:, :, None]
    vals = MXFP4_BOOK[c].astype(np.float64)
    levels = np.zeros(4, dtype=np.int8)
    for bucket in range(4):
        hit = top == bucket
        mass = float(np.sum(energy * hit))
        if mass > 0.0:
            s = float(np.sum(energy * hit * vals))
            levels[bucket] = np.int8(round(s / mass))
        else:
            levels[bucket] = np.int8((int(MXFP4_BOOK[4 * bucket]) + int(MXFP4_BOOK[4 * bucket + 3])) // 2)
    return a.ravel(), b.ravel(), aux.ravel(), levels


def pack_mxfp4_expert(w1_codes: np.ndarray, w1_scales: np.ndarray, w2_codes: np.ndarray, w2_scales: np.ndarray):
    ua, ub, ux, ulev = split_mxfp4(w1_codes, w1_scales)
    da, db, dx, dlev = split_mxfp4(w2_codes, w2_scales)
    pa = np.zeros(PLANE_A_BYTES, dtype=np.uint8)
    pb = np.empty(PLANE_B_BYTES, dtype=np.uint8)
    pa[:PLANE_UP_CODES] = ua
    pa[PLANE_UP_CODES:PLANE_AUX_AT] = da
    pa[PLANE_AUX_AT:PLANE_AUX_AT + PLANE_UP_AUX] = ux
    pa[PLANE_AUX_AT + PLANE_UP_AUX:PLANE_LEVELS_AT] = dx
    pa[PLANE_LEVELS_AT:PLANE_LEVELS_AT + 4] = ulev.view(np.uint8)
    pa[PLANE_LEVELS_AT + 4:PLANE_LEVELS_AT + 8] = dlev.view(np.uint8)
    pb[:PLANE_UP_CODES] = ub
    pb[PLANE_UP_CODES:] = db
    return pa, pb


def bf16_bytes_to_f32(raw: np.ndarray) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32)


def bf16_to_fp8_e4m3_ue8m0(w_f32: np.ndarray, qscale_f32: np.ndarray):
    """Encode pre-quantized BF16 weight tensor + power-of-two qscale_weight [rows, cols/32] into exact (e4m3 u8, exp i8)."""
    rows, cols = w_f32.shape
    assert cols % 32 == 0 and qscale_f32.shape == (rows, cols // 32)
    qs = qscale_f32.astype(np.float32)
    # Exact power-of-two exponent: frexp gives m*2^e; for exact powers of 2, m == 0.5 so exp = e - 1.
    bits = qs.view(np.uint32)
    exp_i8 = (((bits >> 23) & 0xFF).astype(np.int32) - 127).astype(np.int8)
    scale = (1.0 / np.maximum(qs, 1e-30)).reshape(rows, cols // 32, 1)
    x = w_f32.reshape(rows, cols // 32, 32) * scale
    sign = (x < 0).astype(np.uint8) << 7
    ax = np.abs(x)
    idx = np.searchsorted(_E4M3_MIDS, ax, side="right").astype(np.int32)
    eq_mask = idx > 0
    if np.any(eq_mask):
        hi = np.minimum(idx, 126)
        lo = np.maximum(idx - 1, 0)
        mid = 0.5 * (_E4M3_POS[lo] + _E4M3_POS[hi])
        tie = eq_mask & (ax == mid) & ((idx & 1) == 1)
        idx = np.where(tie, idx - 1, idx)
    idx_u8 = idx.astype(np.uint8)
    fp8 = (sign | idx_u8).reshape(rows, cols)
    fp8 = np.where(idx_u8.reshape(rows, cols) == 0, np.uint8(0), fp8)
    return fp8, exp_i8


class BufferedReader32M:
    """Sequential reader backed by a single reusable 32 MiB buffer."""

    def __init__(self, path: Path, buf_bytes: int = BUF_BYTES):
        self.path = path
        self.buf_bytes = buf_bytes
        self.f = path.open("rb", buffering=0)
        self.buf = bytearray(buf_bytes)
        self.mv = memoryview(self.buf)
        self.pos = 0
        self.end = 0
        self.bytes_read = 0
        self.file_pos = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def seek(self, offset: int):
        if self.file_pos <= offset <= self.file_pos + self.end:
            self.pos = offset - self.file_pos
            return
        self.f.seek(offset)
        self.file_pos = offset
        self.pos = 0
        self.end = 0

    def _refill(self) -> int:
        self.file_pos += self.end
        self.pos = 0
        got = self.f.readinto(self.mv)
        self.end = got or 0
        self.bytes_read += self.end
        return self.end

    def read_exact(self, n: int) -> bytes:
        if n <= self.end - self.pos:
            s = self.pos
            self.pos += n
            return bytes(self.mv[s:s + n])
        out = bytearray(n)
        omv = memoryview(out)
        done = 0
        avail = self.end - self.pos
        if avail > 0:
            omv[:avail] = self.mv[self.pos:self.end]
            done = avail
            self.pos = self.end
        while done < n:
            if n - done >= self.buf_bytes:
                got = self.f.readinto(omv[done:])
                if not got:
                    raise EOFError(f"short read in {self.path}: wanted {n}, got {done}")
                done += got
                self.bytes_read += got
                self.file_pos += self.end + got
                self.pos = 0
                self.end = 0
            else:
                if self._refill() == 0:
                    raise EOFError(f"short read in {self.path}: wanted {n}, got {done}")
                take = min(self.end, n - done)
                omv[done:done + take] = self.mv[:take]
                self.pos = take
                done += take
        return bytes(out)


class ShardCatalog:
    def __init__(self, src: Path):
        self.src = src
        self.tensors = {}
        for sf in sorted(src.glob("consolidated-*.safetensors")):
            with sf.open("rb", buffering=0) as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            base = 8 + n
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                off0, off1 = info["data_offsets"]
                self.tensors[name] = (sf, base + off0, off1 - off0, info["dtype"], tuple(info["shape"]))

    def read_many(self, names):
        """Read requested tensors grouped by shard in strictly ascending offset order via 32 MiB buffered reads."""
        by_shard = {}
        for name in names:
            sf, off, nbytes, dtype, shape = self.tensors[name]
            by_shard.setdefault(sf, []).append((off, name, nbytes, dtype, shape))
        out = {}
        for sf, items in by_shard.items():
            items.sort(key=lambda x: x[0])
            with BufferedReader32M(sf, BUF_BYTES) as r:
                for off, name, nbytes, dtype, shape in items:
                    r.seek(off)
                    out[name] = (r.read_exact(nbytes), dtype, shape)
        return out


def load_profile(path: Path, n_moe: int = N_MOE, n_exp: int = EXPERTS):
    total = n_moe * n_exp
    if path and path.exists():
        raw = path.read_bytes()
        if len(raw) == 12 + 8 * total:
            magic, ver, cnt = struct.unpack_from("<III", raw, 0)
            if magic == 0x52503545 and ver == 1 and cnt == total:
                counts = np.frombuffer(raw, dtype="<u8", count=total, offset=12)
                order = np.argsort(-counts, kind="stable").astype(np.int32)
                return order, int(counts.sum())
    return np.arange(total, dtype=np.int32), 0


def read_f32(raw_map, name):
    buf, dtype, _ = raw_map[name]
    if dtype == "F32":
        return np.frombuffer(buf, dtype="<f4").copy()
    if dtype == "BF16":
        return bf16_bytes_to_f32(buf).copy()
    raise ValueError(f"unexpected dtype for {name}: {dtype}")


def read_bf16_u16(raw_map, name):
    buf, dtype, shape = raw_map[name]
    assert dtype == "BF16", f"{name} is {dtype}"
    return np.frombuffer(buf, dtype="<u2").reshape(shape)


def read_fp8_pair(raw_map, w_name, s_name, rows, cols):
    w_buf, w_dt, w_sh = raw_map[w_name]
    s_buf, s_dt, s_sh = raw_map[s_name]
    assert w_dt == "BF16" and tuple(w_sh) == (rows, cols), (w_name, w_dt, w_sh)
    assert s_dt == "F32" and tuple(s_sh) == (rows, cols // 32), (s_name, s_dt, s_sh)
    w_f32 = bf16_bytes_to_f32(w_buf).reshape(rows, cols)
    qs = np.frombuffer(s_buf, dtype="<f4").reshape(rows, cols // 32)
    return bf16_to_fp8_e4m3_ue8m0(w_f32, qs)


def write_f32(out, arr):
    np.asarray(arr, dtype="<f4").tofile(out)


def write_u16(out, arr):
    np.asarray(arr, dtype="<u2").tofile(out)


def write_u8(out, arr):
    np.asarray(arr, dtype=np.uint8).tofile(out)


def write_i8(out, arr):
    np.asarray(arr, dtype=np.int8).tofile(out)


def required_dense_names(layers: int, full_head: bool, with_embed: bool):
    names = []
    for bi, mx, ff, mid, fid, _ in BLOCKS[:layers]:
        p = f"layers.{mid}."
        names += [
            p + "attention_connection.reader.read_logit",
            p + "attention_connection.writer.write_logit",
            p + "attention_connection.writer.discount.retention_logit",
            p + "attention_norm.weight",
        ]
        if mx == "M":
            names += [
                p + "attention.wq.weight",
                p + "attention.wk.weight",
                p + "attention.wv.weight",
                p + "attention.wo_gate.weight",
                p + "attention.w_beta.weight",
                p + "attention.w_decay.weight",
                p + "attention.wo.weight",
                p + "attention.q_conv1d.weight",
                p + "attention.k_conv1d.weight",
                p + "attention.v_conv1d.weight",
                p + "attention.decay.A_log",
                p + "attention.decay.dt_bias",
                p + "attention.o_norm.weight",
            ]
        else:
            for nm in ("wq", "wk", "wv", "wo"):
                names += [p + f"attention.{nm}.weight", p + f"attention.{nm}.qscale_weight"]
            names += [
                p + "attention.indexer.q_input_norm.weight",
                p + "attention.indexer.q_input_norm.bias",
                p + "attention.indexer.wq_b.weight",
                p + "attention.indexer.wq_b.qscale_weight",
                p + "attention.indexer.wk.weight",
                p + "attention.indexer.k_norm.weight",
                p + "attention.indexer.k_norm.bias",
                p + "attention.indexer.weights_proj.weight",
            ]
        if ff != "0":
            fp = f"layers.{fid}."
            names += [
                fp + "ffn_connection.reader.read_logit",
                fp + "ffn_connection.writer.write_logit",
                fp + "ffn_connection.writer.discount.retention_logit",
                fp + "ffn_norm.weight",
            ]
            if ff == "-":
                for nm in ("w1", "w2"):
                    names += [fp + f"ffn.ffn.{nm}.weight", fp + f"ffn.ffn.{nm}.qscale_weight"]
            else:
                names += [
                    fp + "shortcut_moe_reader.read_logit",
                    fp + "shortcut_moe_pre_norm.weight",
                    fp + "gate.weight",
                    fp + "router_biases",
                    fp + "routed_expert_down_proj.weight",
                    fp + "routed_expert_norm.weight",
                    fp + "routed_expert_up_proj.weight",
                    fp + "shared_experts.w1.weight",
                    fp + "shared_experts.w1.qscale_weight",
                    fp + "shared_experts.w2.weight",
                    fp + "shared_experts.w2.qscale_weight",
                ]
    if full_head:
        names += ["wide_residual_readout.read_logit", "norm.weight", "output.weight"]
    if with_embed:
        names += ["tok_embeddings.weight"]
    return names


def sigmoid_f32(x):
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def pack(args):
    src = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = args.layers
    full_head = layers == N_BLOCKS
    with_embed = args.with_embed or full_head
    t0 = time.perf_counter()

    cat = ShardCatalog(src)
    print(f"Indexed {len(cat.tensors)} tensors across shards in {time.perf_counter() - t0:.2f} s", flush=True)

    dense_names = required_dense_names(layers, full_head, with_embed)
    t_rd = time.perf_counter()
    raw = cat.read_many(dense_names)
    bytes_rd = sum(len(v[0]) for v in raw.values())
    dt_rd = max(time.perf_counter() - t_rd, 1e-6)
    print(f"Read {bytes_rd / 1e6:.1f} MB dense weights with 32 MiB buffered reads in {dt_rd:.2f} s ({bytes_rd / 1e6 / dt_rd:.1f} MB/s)", flush=True)

    hub_path = out_dir / "dense_hub.pack"
    twin_path = out_dir / "dense_twin.pack"
    hub_meta = struct.pack(
        "<8s14I",
        PACK_MAGIC,
        PACK_VERSION,
        layers,
        sum(1 for b in BLOCKS[:layers] if b[2] == "E"),
        args.max_experts,
        GDP_HUB_HEADS,
        GDP_TWIN_HEADS,
        HEAD_HUB if full_head else 0,
        HEAD_TWIN if full_head else 0,
        DIM,
        LATENT,
        EXP_HIDDEN,
        FFN_HIDDEN,
        VOCAB,
        0,
    )

    with hub_path.open("wb", buffering=BUF_BYTES) as fh, twin_path.open("wb", buffering=BUF_BYTES) as ft:
        fh.write(hub_meta)
        ft.write(hub_meta)
        for bi, mx, ff, mid, fid, _ in BLOCKS[:layers]:
            p = f"layers.{mid}."
            mx_rd = sigmoid_f32(read_f32(raw, p + "attention_connection.reader.read_logit"))
            mx_wr = 2.0 * sigmoid_f32(read_f32(raw, p + "attention_connection.writer.write_logit"))
            mx_rt = 1.0 - 0.1 * sigmoid_f32(-read_f32(raw, p + "attention_connection.writer.discount.retention_logit"))
            write_f32(fh, mx_rd)
            write_f32(fh, mx_wr)
            write_f32(fh, mx_rt)
            write_f32(fh, read_f32(raw, p + "attention_norm.weight"))

            if mx == "M":
                parts = [
                    ("attention.wq.weight", 128),
                    ("attention.wk.weight", 384),
                    ("attention.wv.weight", 192),
                    ("attention.wo_gate.weight", 64),
                    ("attention.w_beta.weight", 3),
                    ("attention.w_decay.weight", 1),
                ]
                for out_f, h0, nh in ((fh, 0, GDP_HUB_HEADS), (ft, GDP_HUB_HEADS, GDP_TWIN_HEADS)):
                    for nm, per_h in parts:
                        mat = read_bf16_u16(raw, p + nm)
                        write_u16(out_f, mat[h0 * per_h:(h0 + nh) * per_h])
                    qc = read_f32(raw, p + "attention.q_conv1d.weight").reshape(GDP_HEADS, 128, 4)
                    kc = read_f32(raw, p + "attention.k_conv1d.weight").reshape(GDP_HEADS, 384, 4)
                    vc = read_f32(raw, p + "attention.v_conv1d.weight").reshape(GDP_HEADS, 192, 4)
                    cw = np.concatenate([qc[h0:h0 + nh], kc[h0:h0 + nh], vc[h0:h0 + nh]], axis=1)
                    write_f32(out_f, cw)
                    write_f32(out_f, read_f32(raw, p + "attention.decay.A_log")[h0:h0 + nh])
                    write_f32(out_f, read_f32(raw, p + "attention.decay.dt_bias")[h0:h0 + nh])
                    write_f32(out_f, read_f32(raw, p + "attention.o_norm.weight").reshape(GDP_HEADS, 64)[h0:h0 + nh])
                write_u16(fh, read_bf16_u16(raw, p + "attention.wo.weight"))
            else:
                for nm, rows in (("wq", 4096), ("wk", 256), ("wv", 256), ("wo", DIM)):
                    cols = 4096 if nm == "wo" else DIM
                    w8, s8 = read_fp8_pair(raw, p + f"attention.{nm}.weight", p + f"attention.{nm}.qscale_weight", rows, cols)
                    write_u8(fh, w8)
                    write_i8(fh, s8)
                write_f32(fh, read_f32(raw, p + "attention.indexer.q_input_norm.weight"))
                write_f32(fh, read_f32(raw, p + "attention.indexer.q_input_norm.bias"))
                iwq, isq = read_fp8_pair(raw, p + "attention.indexer.wq_b.weight", p + "attention.indexer.wq_b.qscale_weight", 512, DIM)
                write_u8(fh, iwq)
                write_i8(fh, isq)
                write_u16(fh, read_bf16_u16(raw, p + "attention.indexer.wk.weight"))
                write_f32(fh, read_f32(raw, p + "attention.indexer.k_norm.weight"))
                write_f32(fh, read_f32(raw, p + "attention.indexer.k_norm.bias"))
                write_u16(fh, read_bf16_u16(raw, p + "attention.indexer.weights_proj.weight"))

            if ff != "0":
                fp = f"layers.{fid}."
                ff_rd = sigmoid_f32(read_f32(raw, fp + "ffn_connection.reader.read_logit"))
                ff_wr = 2.0 * sigmoid_f32(read_f32(raw, fp + "ffn_connection.writer.write_logit"))
                ff_rt = 1.0 - 0.1 * sigmoid_f32(-read_f32(raw, fp + "ffn_connection.writer.discount.retention_logit"))
                write_f32(fh, ff_rd)
                write_f32(fh, ff_wr)
                write_f32(fh, ff_rt)
                write_f32(fh, read_f32(raw, fp + "ffn_norm.weight"))
                if ff == "-":
                    w1, s1 = read_fp8_pair(raw, fp + "ffn.ffn.w1.weight", fp + "ffn.ffn.w1.qscale_weight", FFN_HIDDEN, DIM)
                    w2, s2 = read_fp8_pair(raw, fp + "ffn.ffn.w2.weight", fp + "ffn.ffn.w2.qscale_weight", DIM, FFN_HIDDEN)
                    write_u8(fh, w1)
                    write_i8(fh, s1)
                    write_u8(fh, w2)
                    write_i8(fh, s2)
                else:
                    sc_rd = sigmoid_f32(read_f32(raw, fp + "shortcut_moe_reader.read_logit"))
                    write_f32(fh, sc_rd)
                    write_f32(fh, read_f32(raw, fp + "shortcut_moe_pre_norm.weight"))
                    write_u16(fh, read_bf16_u16(raw, fp + "gate.weight"))
                    write_f32(fh, read_f32(raw, fp + "router_biases"))
                    write_u16(fh, read_bf16_u16(raw, fp + "routed_expert_down_proj.weight"))
                    write_f32(fh, read_f32(raw, fp + "routed_expert_norm.weight"))
                    write_u16(fh, read_bf16_u16(raw, fp + "routed_expert_up_proj.weight"))
                    sw1, ss1 = read_fp8_pair(raw, fp + "shared_experts.w1.weight", fp + "shared_experts.w1.qscale_weight", EXP_HIDDEN, DIM)
                    sw2, ss2 = read_fp8_pair(raw, fp + "shared_experts.w2.weight", fp + "shared_experts.w2.qscale_weight", DIM, EXP_HIDDEN)
                    write_u8(fh, sw1)
                    write_i8(fh, ss1)
                    write_u8(fh, sw2)
                    write_i8(fh, ss2)

        if full_head:
            write_f32(fh, sigmoid_f32(read_f32(raw, "wide_residual_readout.read_logit")))
            write_f32(fh, read_f32(raw, "norm.weight"))
            head = read_bf16_u16(raw, "output.weight")
            write_u16(fh, head[:HEAD_HUB])
            write_u16(ft, head[HEAD_HUB:])

    if with_embed:
        with (out_dir / "embed.bin").open("wb", buffering=BUF_BYTES) as fe:
            write_u16(fe, read_bf16_u16(raw, "tok_embeddings.weight"))

    raw.clear()
    print(f"Wrote dense_hub.pack ({hub_path.stat().st_size / 1e6:.1f} MB) and dense_twin.pack ({twin_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    moe_blocks = [b for b in BLOCKS[:layers] if b[2] == "E"]
    if not args.skip_experts and moe_blocks:
        t_ex = time.perf_counter()
        n_exp = args.max_experts
        exp_a_path = out_dir / "experts_a.bin"
        exp_b_path = out_dir / "experts_b.bin"
        pending = {}
        # Group expert tensors by shard and stream sequentially using 32 MiB buffered reads
        by_shard = {}
        for _, _, _, mid, _, m_id in moe_blocks:
            for e in range(n_exp):
                for part in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                    name = f"layers.{mid}.experts.{e}.{part}"
                    sf, off, nbytes, dtype, shape = cat.tensors[name]
                    by_shard.setdefault(sf, []).append((off, m_id, e, part, nbytes))

        total_bytes_in = 0
        packed_count = 0
        with exp_a_path.open("wb", buffering=BUF_BYTES) as fa, exp_b_path.open("wb", buffering=BUF_BYTES) as fb:
            fa.truncate(len(moe_blocks) * n_exp * PLANE_A_BYTES)
            fb.truncate(len(moe_blocks) * n_exp * PLANE_B_BYTES)
            for sf in sorted(by_shard):
                items = sorted(by_shard[sf], key=lambda x: x[0])
                with BufferedReader32M(sf, BUF_BYTES) as r:
                    for off, m_id, e, part, nbytes in items:
                        r.seek(off)
                        buf = r.read_exact(nbytes)
                        total_bytes_in += nbytes
                        key = (m_id, e)
                        slot = pending.setdefault(key, {})
                        slot[part] = np.frombuffer(buf, dtype=np.uint8)
                        if len(slot) == 4:
                            pa, pb = pack_mxfp4_expert(
                                slot["w1.weight"], slot["w1.weight_scale"],
                                slot["w2.weight"], slot["w2.weight_scale"],
                            )
                            del pending[key]
                            g = m_id * n_exp + e
                            fa.seek(g * PLANE_A_BYTES)
                            fa.write(pa.tobytes())
                            fb.seek(g * PLANE_B_BYTES)
                            fb.write(pb.tobytes())
                            packed_count += 1
                            if packed_count % 256 == 0:
                                el = max(time.perf_counter() - t_ex, 1e-6)
                                print(f"  packed {packed_count}/{len(moe_blocks)*n_exp} experts ({total_bytes_in/1e6/el:.1f} MB/s read)", flush=True)
        dt_ex = max(time.perf_counter() - t_ex, 1e-6)
        print(f"Packed {packed_count} experts (2+2 bitplanes) in {dt_ex:.2f} s ({total_bytes_in / 1e6 / dt_ex:.1f} MB/s read)", flush=True)

    order, profile_picks = load_profile(Path(args.profile) if args.profile else None, N_MOE, EXPERTS)
    with (out_dir / "mistral.idx").open("w", encoding="utf-8") as fi:
        fi.write("fgm5n 1\n")
        fi.write(f"layers {layers}\n")
        fi.write(f"moe_blocks {len(moe_blocks)}\n")
        fi.write(f"experts_per_block {args.max_experts}\n")
        fi.write(f"plane_a_bytes {PLANE_A_BYTES}\n")
        fi.write(f"plane_b_bytes {PLANE_B_BYTES}\n")
        fi.write(f"profile_picks {profile_picks}\n")
        for bi, mx, ff, mid, fid, m_id in BLOCKS[:layers]:
            fi.write(f"block {bi} {mx} {ff} {mid} {fid} {m_id}\n")
        fi.write("end\n")
    if len(order) == N_MOE * EXPERTS:
        order.tofile(out_dir / "rank.bin")
    print(f"Done in {time.perf_counter() - t0:.2f} s -> {out_dir}", flush=True)


def bench_read(args):
    src = Path(args.src)
    shard = sorted(src.glob("consolidated-*.safetensors"))[0]
    total = args.mb << 20
    with shard.open("rb", buffering=0) as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        base = 8 + hdr_len

    def measure(label: str, chunk: int):
        buf = bytearray(chunk)
        mv = memoryview(buf)
        t0 = time.perf_counter()
        done = 0
        with shard.open("rb", buffering=0) as f:
            f.seek(base)
            while done < total:
                want = min(chunk, total - done)
                got = f.readinto(mv[:want])
                if not got:
                    break
                done += got
        dt = max(time.perf_counter() - t0, 1e-9)
        mbps = done / (1024.0 * 1024.0) / dt
        print(f"BENCH {label:22s}: {done / (1024 * 1024):.1f} MiB in {dt:.4f} s = {mbps:.1f} MiB/s", flush=True)
        return mbps

    # Small slice for 4 KiB baseline so it finishes quickly; full slice for 32 MiB
    b4k = min(total, 16 << 20)
    buf4 = bytearray(4096)
    mv4 = memoryview(buf4)
    t0 = time.perf_counter()
    done4 = 0
    with shard.open("rb", buffering=0) as f:
        f.seek(base)
        while done4 < b4k:
            got = f.readinto(mv4)
            if not got:
                break
            done4 += got
    dt4 = max(time.perf_counter() - t0, 1e-9)
    r4k = done4 / (1024.0 * 1024.0) / dt4
    print(f"BENCH {'4 KiB unbuffered':22s}: {done4 / (1024 * 1024):.1f} MiB in {dt4:.4f} s = {r4k:.1f} MiB/s", flush=True)
    r32m = measure("32 MiB buffered", BUF_BYTES)
    print(f"SPEEDUP 32 MiB / 4 KiB: {r32m / max(r4k, 1e-6):.2f}x", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("pack")
    pp.add_argument("--src", default=str(DEFAULT_SRC))
    pp.add_argument("--out", required=True)
    pp.add_argument("--layers", type=int, default=N_BLOCKS)
    pp.add_argument("--max-experts", type=int, default=EXPERTS)
    pp.add_argument("--profile", default=str(DEFAULT_PROFILE))
    pp.add_argument("--with-embed", action="store_true")
    pp.add_argument("--skip-experts", action="store_true")

    pb = sub.add_parser("bench-read")
    pb.add_argument("--src", default=str(DEFAULT_SRC))
    pb.add_argument("--mb", type=int, default=256)

    args = p.parse_args()
    if args.cmd == "pack":
        pack(args)
    else:
        bench_read(args)


if __name__ == "__main__":
    main()
