"""Rewrite Forge's dense Mistral 5 packs with lane-row weights: FP6 (E2M3 with a power of two for every 32 columns), GDP's
beta and decay rows left in BF16.

light_mistral.py [--src DIR] [--out DIR] [--model DIR] [--only trunk|drafter] [--w2 fp6|fp8]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from forge_paths import MODELS

import numpy as np

import real_mistral as rm

_E2M3 = np.array([m / 8.0 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 1) for e in range(4) for m in range(8)], dtype=np.float32)
_E2M3_MIDS = 0.5 * (_E2M3[:-1] + _E2M3[1:])
_E4M3 = np.concatenate([rm._E4M3_POS, [0.0]]).astype(np.float32)
WORKERS = 12
ROWS_AT_ONCE = 2048


def padded(raw):
    return raw + bytes(-len(raw) % 256)


def to_fp6(w):
    rows, cols = w.shape
    g = w.reshape(rows, cols // 32, 32)
    top = np.abs(g).max(axis=2)
    exp = np.where(top > 0, np.ceil(np.log2(np.maximum(top, 1e-30) / 7.75)), 0).astype(np.int32)
    exp = np.clip(exp, -100, 100)
    x = np.ldexp(np.abs(g), -exp[:, :, None])
    code = np.searchsorted(_E2M3_MIDS, x, side="right").astype(np.uint8)
    code |= ((g < 0) & (code > 0)).astype(np.uint8) << 5
    return code.reshape(rows, cols), exp.astype(np.int8)


def fp6_values(code, exp):
    rows, cols = code.shape
    v = _E2M3[code & 31] * np.where(code & 32, -1.0, 1.0).astype(np.float32)
    return np.ldexp(v.reshape(rows, cols // 32, 32), exp.astype(np.int32)[:, :, None]).reshape(rows, cols).astype(np.float32)


def fp8_values(code, exp):
    rows, cols = code.shape
    v = _E4M3[code & 127] * np.where(code & 128, -1.0, 1.0).astype(np.float32)
    return np.ldexp(v.reshape(rows, cols // 32, 32), exp.astype(np.int32)[:, :, None]).reshape(rows, cols).astype(np.float32)


def lane_bytes(grid, code, exp, tail=None):
    rows, cols = code.shape
    n, steps = (rows + 31) // 32 * 32, cols // 16
    if n != rows:
        code = np.concatenate([code, np.zeros((n - rows, cols), np.uint8)])
        exp = np.concatenate([exp, np.zeros((n - rows, cols // 32), np.int8)])
    c = code.reshape(n, steps, 16).transpose(1, 0, 2)
    if grid == "fp6":
        low = np.empty((steps, n, 8), np.uint8)
        low[:, :, :4] = (c[:, :, 0:4] & 15) | ((c[:, :, 4:8] & 15) << 4)
        low[:, :, 4:] = (c[:, :, 8:12] & 15) | ((c[:, :, 12:16] & 15) << 4)
        high = (c[:, :, 0:4] >> 4) | ((c[:, :, 4:8] >> 4) << 2) | ((c[:, :, 8:12] >> 4) << 4) | ((c[:, :, 12:16] >> 4) << 6)
        out = padded(low.tobytes()) + padded(high.tobytes())
    else:
        out = padded(np.ascontiguousarray(c).tobytes())
    out += padded(exp.reshape(n, steps // 8, 4).transpose(1, 0, 2).tobytes())
    return out + (padded(np.ascontiguousarray(tail).tobytes()) if tail is not None else b"")


def fp6_of(pool, w):
    parts = list(pool.map(lambda i: to_fp6(w(i, min(i + ROWS_AT_ONCE, w.rows))), range(0, w.rows, ROWS_AT_ONCE)))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


class Rows:
    def __init__(self, rows, part):
        self.rows, self.part = rows, part

    def __call__(self, a, b):
        return self.part(a, b)


def of_bf16(u):
    return Rows(u.shape[0], lambda a, b: rm.bf16_bytes_to_f32(np.ascontiguousarray(u[a:b]).tobytes()).reshape(b - a, -1))


def of_fp8(c, e):
    return Rows(c.shape[0], lambda a, b: fp8_values(c[a:b], e[a:b]))


class Repack:
    def __init__(self, src, dst, pool, w2):
        self.f, self.o, self.pool, self.w2 = src.open("rb", buffering=rm.BUF_BYTES), dst.open("wb", buffering=rm.BUF_BYTES), pool, w2
        self.err = {}

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"pack ended early, wanted {n}, got {len(b)}")
        return b

    def keep(self, floats):
        self.o.write(self.raw(floats * 4))

    def bf16(self, rows, cols):
        return np.frombuffer(self.raw(rows * cols * 2), "<u2").reshape(rows, cols)

    def fp8(self, rows, cols):
        c = np.frombuffer(self.raw(rows * cols), np.uint8).reshape(rows, cols)
        return c, np.frombuffer(self.raw(rows * cols // 32), np.int8).reshape(rows, cols // 32)

    def six(self, name, w, tail=None):
        code, exp = fp6_of(self.pool, w)
        a, b = w(0, min(256, w.rows)), fp6_values(code[:256], exp[:256])
        self.err.setdefault(name, []).append(float(np.sqrt(((a - b) ** 2).sum() / (a ** 2).sum())))
        self.o.write(lane_bytes("fp6", code, exp, tail))

    def second(self, name, rows, cols):
        c, e = self.fp8(rows, cols)
        if self.w2 == "fp6":
            self.six(name, of_fp8(c, e))
        else:
            self.o.write(lane_bytes("fp8", c, e))

    def run(self, hub):
        head = bytearray(self.raw(64))
        layers, head_rows = struct.unpack_from("<I", head, 12)[0], struct.unpack_from("<2I", head, 32)[0 if hub else 1]
        struct.pack_into("<I", head, 60, 3 if self.w2 == "fp6" else 1)
        self.o.write(head)
        nh = rm.GDP_HUB_HEADS if hub else rm.GDP_TWIN_HEADS
        for _, mixer, ffn, *_ in rm.BLOCKS[:layers]:
            if hub:
                self.keep(9 + rm.DIM)
            if mixer == "M":
                m = self.bf16(nh * rm.GDP_ROWS, rm.DIM)
                self.six("gdp", of_bf16(m[: nh * 768]), m[nh * 768:])
                self.keep(nh * (rm.GDP_ELEMS * 4 + 2 + rm.GDP_V))
                if hub:
                    self.six("gdp out", of_bf16(self.bf16(rm.DIM, rm.GDP_HEADS * rm.GDP_V)))
            elif hub:
                q, k, v = self.fp8(4096, rm.DIM), self.fp8(256, rm.DIM), self.fp8(256, rm.DIM)
                self.six("attention qkv", of_fp8(np.concatenate([q[0], k[0], v[0]]), np.concatenate([q[1], k[1], v[1]])))
                self.six("attention out", of_fp8(*self.fp8(rm.DIM, 4096)))
                self.keep(2 * rm.DIM)
                self.six("index q", of_fp8(*self.fp8(512, rm.DIM)))
                self.o.write(self.raw(128 * rm.DIM * 2 + 256 * 4 + 4 * rm.DIM * 2))
            if not hub or ffn == "0":
                continue
            self.keep(9 + rm.DIM)
            if ffn == "-":
                self.six("dense in", of_fp8(*self.fp8(rm.FFN_HIDDEN, rm.DIM)))
                self.second("dense out", rm.DIM, rm.FFN_HIDDEN)
                continue
            self.keep(3 + rm.DIM)
            gate, bias, down = self.bf16(rm.EXPERTS, rm.DIM), self.raw(rm.EXPERTS * 4), self.bf16(rm.LATENT, rm.DIM)
            self.six("gate and down", of_bf16(np.concatenate([gate, down])))
            self.o.write(bias)
            self.keep(rm.LATENT)
            self.six("up", of_bf16(self.bf16(rm.DIM, rm.LATENT)))
            self.six("shared in", of_fp8(*self.fp8(rm.EXP_HIDDEN, rm.DIM)))
            self.second("shared out", rm.DIM, rm.EXP_HIDDEN)
        if head_rows:
            if hub:
                self.keep(3 + rm.DIM)
            self.six("head", of_bf16(self.bf16(head_rows, rm.DIM)))
        if self.f.read(1):
            raise ValueError("pack is longer than expected")
        self.f.close()
        self.o.close()
        return {k: round(max(v), 4) for k, v in self.err.items()}


def drafter(src, dst, model, pool):
    r = Repack(src, dst, pool, "fp6")
    head = bytearray(r.raw(24))
    hot = struct.unpack_from("<I", head, 12)[0]
    struct.pack_into("<I", head, 20, 1)
    r.o.write(head)
    r.keep(6 * rm.DIM)
    r.six("in", of_fp8(*r.fp8(rm.DIM, 2 * rm.DIM)))
    q, k, v = r.fp8(4096, rm.DIM), r.fp8(256, rm.DIM), r.fp8(256, rm.DIM)
    r.six("attention qkv", of_fp8(np.concatenate([q[0], k[0], v[0]]), np.concatenate([q[1], k[1], v[1]])))
    r.six("attention out", of_fp8(*r.fp8(rm.DIM, 4096)))
    r.keep(2 * rm.DIM)
    r.six("index q", of_fp8(*r.fp8(512, rm.DIM)))
    r.o.write(r.raw(128 * rm.DIM * 2 + 256 * 4 + 4 * rm.DIM * 2))
    gate, bias, down = r.bf16(rm.EXPERTS, rm.DIM), r.raw(rm.EXPERTS * 4), r.bf16(rm.LATENT, rm.DIM)
    r.six("gate and down", of_bf16(np.concatenate([gate, down])))
    r.o.write(bias)
    r.keep(rm.LATENT)
    r.six("up", of_bf16(r.bf16(rm.DIM, rm.LATENT)))
    r.six("shared in", of_fp8(*r.fp8(rm.EXP_HIDDEN, rm.DIM)))
    r.second("shared out", rm.DIM, rm.EXP_HIDDEN)
    ids = r.raw(hot * 4)
    r.o.write(ids + r.raw(rm.EXPERTS * 4))
    r.raw(hot * (rm.DIM + 4))
    full = np.memmap(model / "head.bin", "<u2", "r", shape=(rm.VOCAB, rm.DIM))
    r.six("head", of_bf16(np.asarray(full[np.frombuffer(ids, "<u4")])))
    r.o.write(r.raw(hot * rm.DIM * 2))
    if r.f.read(1):
        raise ValueError("drafter pack is longer than expected")
    r.f.close()
    r.o.close()
    return {k: round(max(v), 4) for k, v in r.err.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(MODELS / "forge/mistral5"))
    ap.add_argument("--out", default="")
    ap.add_argument("--model", default=str(MODELS / "mistral5-nano-pack"))
    ap.add_argument("--only", choices=("trunk", "drafter"))
    ap.add_argument("--w2", choices=("fp6", "fp8"), default="fp8")
    a = ap.parse_args()
    src = Path(a.src)
    out = Path(a.out or a.src)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        if a.only != "trunk":
            dst = out / "light_mtp.pack"
            print("drafter", drafter(src / "mtp.pack", dst, Path(a.model), pool), f"{dst.stat().st_size / 1e9:.3f} GB", flush=True)
        for side in () if a.only == "drafter" else ("hub", "twin"):
            t = time.perf_counter()
            dst = out / f"light_{side}.pack"
            err = Repack(src / f"dense_{side}.pack", dst, pool, a.w2).run(side == "hub")
            print(side, f"{dst.stat().st_size / 1e9:.3f} GB", f"{time.perf_counter() - t:.0f} s", "largest relative error", err, flush=True)


if __name__ == "__main__":
    main()
