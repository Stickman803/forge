"""The split engine's serving DLL, checked call by call against reference/glimmer_ref.py on the cards:
  split_serve.py --dll build/ops/forge_hip_split.dll [--long]
"""
import argparse
import ctypes as C
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden
import real_pair as rp
import real_split as rs
from forge_paths import HIP_BIN

H, V, B, PAGE, WINDOW, RING, TAPPED = 6656, 202048, 16, 64, 2048, 2176, (1, 13, 25, 37, 49)
MODEL = str(rp.MODEL)
ints, words = C.POINTER(C.c_int32), C.POINTER(C.c_uint32)


class Config(C.Structure):
    _fields_ = [(n, C.c_char_p) for n in ("hub", "twin", "model")] + [(n, C.c_int32) for n in ("ctx", "window", "ring", "layers", "pool_pages", "fp16", "bus_hub", "bus_twin")]


class Batch(C.Structure):
    _fields_ = [("filled", C.c_int32), ("rows", C.c_int32), ("logits", C.c_int32), ("direct", C.c_int32), ("tokens", ints), ("pos", ints), ("kin", words),
                ("local", ints), ("far", ints), ("globals", C.c_int32), ("pages", C.c_int32), ("books", C.POINTER(words))]


class Commit(C.Structure):
    _fields_ = [("count", C.c_int32), ("rows", ints), ("local", ints), ("globals", C.c_int32), ("far", C.POINTER(ints))]


class Top(C.Structure):
    _fields_ = [("count", C.c_int32), ("overflow", C.c_int32), ("ids", C.c_int32 * 256), ("logits", C.c_float * 256)]


def i32(x):
    return np.ascontiguousarray(x, np.int32)


def at(a, kind=ints):
    return a.ctypes.data_as(kind)


class Engine:
    def __init__(self, dll, packs, ctx=8192):
        os.add_dll_directory(str(HIP_BIN))
        C.WinDLL(str(HIP_BIN / "amdhip64_7.dll"))
        self.lib, self.handle, self.err = C.CDLL(str(dll)), C.c_void_p(), C.create_string_buffer(512)
        pool = ctx // PAGE + 16
        self.book = np.random.default_rng(7).permutation(pool).astype(np.uint32)
        self.books = (words * 13)(*[at(self.book, words)] * 13)
        self.do("create", C.byref(Config(str(packs[0]).encode(), str(packs[1]).encode(), MODEL.encode(), ctx, WINDOW, RING, 52, pool, 1, 3, 6)), C.byref(self.handle), own=False)

    def do(self, name, *args, own=True):
        call = getattr(self.lib, "forge_hip_" + name)
        if call(*((self.handle,) if own else ()), *args, self.err, C.c_size_t(512)):
            raise RuntimeError(f"{name}: {self.err.value.decode()}")

    def far(self, pos):
        pos = np.asarray(pos)
        return i32(self.book[pos // PAGE].astype(np.int64) * PAGE + pos % PAGE)

    def batch(self, filled, tokens, pos, kin, direct):
        n = len(tokens)
        tokens, pos, kin = i32(tokens), i32(pos), np.ascontiguousarray(kin, np.uint32)
        local, far = (i32(pos % RING), self.far(pos)) if direct else (np.full(n, -1, np.int32),) * 2
        self.held = tokens, pos, kin, local, far
        return Batch(filled, n, 1, int(direct), at(tokens), at(pos), at(kin, words), at(local), at(far), 13, (filled + PAGE - 1) // PAGE, self.books)

    def queue_and_fire(self, filled, tokens, pos, kin, direct, top, wait):
        a, y = self.batch(filled, tokens, pos, kin, direct), (Top * len(tokens))()
        self.do("queue_ahead", *(C.c_int32(x) for x in (filled, len(tokens), 1, int(direct), 13, a.pages)), self.books, C.c_int32(top))
        time.sleep(wait)
        self.do("fire_topk", C.byref(a), y, C.c_int32(top))
        return y

    def go(self, filled, tokens, pos, kin, direct, top=0, taps=False):
        n = len(tokens)
        a = self.batch(filled, tokens, pos, kin, direct)
        t = np.empty((n, 5, H), np.float32) if taps else None
        tp = t.ctypes.data_as(C.c_void_p) if taps else None
        if top:
            y = (Top * n)()
            self.do("forward_topk", C.byref(a), y, C.c_int32(top), tp)
        else:
            y = np.empty((n, V), np.float32)
            self.do("forward_taps", C.byref(a), y.ctypes.data_as(C.c_void_p), tp)
        return (y, t) if taps else y

    def commit(self, rows, pos):
        rows, pos = i32(rows), np.asarray(pos)
        local, far = i32(pos % RING), self.far(pos)
        self.do("commit_kv", C.byref(Commit(len(rows), at(rows), at(local), 13, (ints * 13)(*[at(far)] * 13))))

    def read(self, ids, **more):
        out = [self.go(p, ids[p:p + B], np.arange(p, p + len(ids[p:p + B])), [(2 << b) - 1 for b in range(len(ids[p:p + B]))], True, **more) for p in range(0, len(ids), B)]
        return tuple(np.concatenate(x) for x in zip(*out)) if more.get("taps") else np.concatenate(out)

    def read_as_trees(self, ids):
        rng, out, p = np.random.default_rng(3), np.empty((len(ids), V), np.float32), 0
        while p < len(ids):
            real = min(int(rng.integers(1, 12)), len(ids) - p)
            order = np.sort(rng.permutation(B)[:real])
            order[0] = 0
            order = np.unique(order)
            real = len(order)
            tokens, pos, kin = rng.integers(1000, V, B), np.zeros(B, int), np.zeros(B, np.uint32)
            for b in range(B):
                on = b in order
                if on:
                    i = int(np.where(order == b)[0][0])
                    tokens[b], parent = ids[p + i], order[i - 1] if i else -1
                else:
                    parent = int(rng.integers(0, b))
                pos[b] = p if parent < 0 else pos[parent] + 1
                kin[b] = 1 << b | (0 if parent < 0 else int(kin[parent]))
            y = self.go(p, tokens, pos, kin, False)
            out[p:p + real] = y[order]
            self.commit(order, np.arange(p, p + real))
            p += real
        return out


def kl(name, a, b, limit):
    x = golden.compare_logits(a, b)
    good = x["kl_mean"] <= limit
    print("OK    " if good else "WRONG ", name, json.dumps({k: round(float(v), 5) for k, v in x.items() if np.isscalar(v)}), flush=True)
    return good


def taps_hold(taps):
    n = len(taps)
    want, exact = (np.load(p, mmap_mode="r") for p in (rs.REFS / "ex.hid.npy", rs.WORK / "ex64h.hid.npy"))

    def drift(got):
        return [float(np.median(np.linalg.norm(g - want[l + 1][:n], axis=1) / np.linalg.norm(want[l + 1][:n], axis=1))) for g, l in zip(got, TAPPED)]

    off, own = drift(np.swapaxes(taps, 0, 1)), drift([exact[l + 1][:n] for l in TAPPED])
    good = all(a <= max(0.06, 1.2 * b) for a, b in zip(off, own))
    print("OK    " if good else "WRONG ", "taps against ref.py, median row error by layer", [round(x, 4) for x in off], "and ref.py's own", [round(x, 4) for x in own], flush=True)
    return good


def check(dll, long):
    e = Engine(dll, rs.paths(rs.LAYERS))
    ids = rp.reference("klp")
    ref = np.load(rs.REFS / "klp.logits.npy", mmap_mode="r")[:len(ids)]
    noise = golden.compare_logits(ref, np.load(rs.WORK / "klp64.logits.npy", mmap_mode="r"))["kl_mean"]
    print("ref.py's own noise", round(float(noise), 4), flush=True)
    plain, trees = e.read(ids), e.read_as_trees(ids)
    good = kl("read 16 at a time", ref, plain, 1.5 * noise)
    good &= kl("read as trees with decoys, committed", ref, trees, 1.5 * noise)
    kl("the two readings", plain, trees, 1e9)
    e.read(ids[:224])
    ask = (224, ids[224:240], np.arange(224, 240), [(2 << b) - 1 for b in range(B)], True)
    full, one, many = e.go(*ask), e.go(*ask, top=1), e.go(*ask, top=64)
    same = all(one[b].ids[0] == full[b].argmax() and one[b].logits[0] == full[b].max() for b in range(B))
    print("OK    " if same else "WRONG ", "best token on the cards", flush=True)
    best = [np.lexsort((np.arange(V), -full[b]))[:64] for b in range(B)]
    rank = all(not many[b].overflow and list(many[b].ids[:64]) == list(best[b]) and np.array_equal(np.array(many[b].logits[:64], np.float32), full[b][best[b]]) for b in range(B))
    print("OK    " if rank else "WRONG ", "64 best on the cards", flush=True)
    fired = True
    for wait in (0, 1.3):
        f = e.queue_and_fire(*ask, top=64, wait=wait)
        fired &= all(list(f[b].ids[:64]) == list(many[b].ids[:64]) and list(f[b].logits[:64]) == list(many[b].logits[:64]) for b in range(B))
    print("OK    " if fired else "WRONG ", "queued ahead, fired at once and 1.3 s late", flush=True)
    good &= fired
    ex = rp.reference("ex")
    _, taps = e.read(ex, taps=True)
    tapped = taps_hold(taps)
    good &= same and rank and tapped
    if long:
        ids = np.load(rs.WORK / "long2304.ids.npy")
        ref = np.load(rs.WORK / "long2304.logits.npy", mmap_mode="r")
        y = e.read_as_trees(ids)
        good &= kl("2,304 tokens as trees, the last 256", ref[2048:], y[2048:], 3 * noise)
        good &= kl("2,304 tokens as trees, all", ref, y, 1.5 * noise)
    print("SPLIT_SERVE", "OK" if good else "FAILED", flush=True)
    return bool(good)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--long", action="store_true")
    a = parser.parse_args()
    return 0 if check(a.dll, a.long) else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
