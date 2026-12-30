import json
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import native

GROUP, STRIPE, PAGE = 32, 128, 4096
A, B, AB = 0, 1, 2
MAGIC = b"FORGE22\0"
HEAD = struct.Struct("<8s8Q")


def e8m0(aux):
    return (aux.astype(np.uint32) << 23).view(np.float32), None


def half(aux):
    return aux.reshape(-1, 2).copy().view("<f2").ravel().astype(np.float32), None


def sixes(aux, which):
    aux = aux.reshape(-1, 16)
    d = aux[:, 2 * which:2 * which + 2].copy().view("<f2").astype(np.float32)
    w = aux[:, 4:].reshape(-1, 3, 4)
    low = w[:, which] & 0x3F
    high = (w[:, 2] >> 4 * which & 0x0F) | (w[:, which] >> 6) << 4
    return (d * np.concatenate([low, high], 1).astype(np.float32)).ravel()


def q4_k(aux):
    return sixes(aux, 0), -sixes(aux, 1)


def iq4_xs(aux):
    aux = aux.reshape(-1, 8)
    d = aux[:, :2].copy().view("<f2").astype(np.float32)
    high = aux[:, 2:4].copy().view("<u2").astype(np.int32)
    i = np.arange(8)
    low = aux[:, 4 + i // 2] >> 4 * (i % 2) & 15
    return (d * (low + ((high >> 2 * i & 3) << 4) - 32).astype(np.float32)).ravel(), None


@dataclass(frozen=True)
class Format:
    id: int
    book: tuple
    unit: int
    block: int
    aux: int
    run: int
    inline: bool
    decode: object

    @property
    def values(self):
        return np.array(self.book, np.int16)

    def bytes(self, weights):
        return weights // 2, weights // self.block * self.aux


MX = (0, 10, 20, 30, 40, 60, 80, 120)
FORMATS = {
    "MXFP4": Format(0, MX + tuple(-v for v in MX), 20, 32, 1, 1, False, e8m0),
    "Q4_0": Format(1, tuple(range(-64, 64, 8)), 8, 32, 2, 16, True, half),
    "Q4_K": Format(2, tuple(range(0, 128, 8)), 8, 256, 16, 32, True, q4_k),
    "IQ4_XS": Format(3, (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113), 1, 256, 8, 16, True, iq4_xs),
}


@dataclass(frozen=True)
class Planes:
    fmt: Format
    a: np.ndarray
    b: np.ndarray
    aux: np.ndarray
    level: np.ndarray

    @property
    def weights(self):
        return self.a.size * 4


def unpack(fmt, data, aux=None):
    data = np.ascontiguousarray(data, np.uint8).ravel()
    if fmt.inline:
        rows = data.reshape(-1, fmt.aux + fmt.block // 2)
        aux, data = rows[:, :fmt.aux].ravel(), rows[:, fmt.aux:].ravel()
    elif aux is None:
        raise ValueError("this format keeps its scales in a second tensor")
    runs = data.reshape(-1, fmt.run)
    codes = np.stack([runs & 15, runs >> 4], 1).ravel()
    return codes, np.ascontiguousarray(aux, np.uint8).ravel()


def pack(fmt, codes, aux):
    runs = codes.reshape(-1, 2, fmt.run)
    data = (runs[:, 0] | runs[:, 1] << 4).ravel()
    if not fmt.inline:
        return data, aux
    return np.concatenate([aux.reshape(-1, fmt.aux), data.reshape(-1, fmt.block // 2)], 1).ravel(), None


def stripe(pairs):
    p = pairs.reshape(-1, 4, GROUP)
    return (p[:, 0] | p[:, 1] << 2 | p[:, 2] << 4 | p[:, 3] << 6).ravel()


def unstripe(plane):
    p = plane.reshape(-1, 1, GROUP) >> np.array([0, 2, 4, 6], np.uint8)[None, :, None]
    return (p & 3).ravel()


def find_levels(fmt, codes, aux):
    scale = fmt.decode(aux)[0].astype(np.float64)
    mass = np.bincount(codes, np.repeat(scale * scale, GROUP), 16).reshape(4, 4)
    book = fmt.values.reshape(4, 4)
    total = mass.sum(1)
    middle = np.trunc((book[:, 0] + book[:, 3]) / 2)
    return np.where(total > 0, np.rint((mass * book).sum(1) / np.where(total > 0, total, 1)), middle).astype(np.int8)


def split(fmt, data, aux=None, slow=False):
    fmt = FORMATS.get(fmt, fmt)
    if slow:
        codes, aux = unpack(fmt, data, aux)
        return Planes(fmt, stripe(codes >> 2), stripe(codes & 3), aux, find_levels(fmt, codes, aux))
    data = np.ascontiguousarray(data, np.uint8).ravel()
    aux = None if aux is None else np.ascontiguousarray(aux, np.uint8).ravel()
    weights = data.size // (fmt.aux + fmt.block // 2) * fmt.block if fmt.inline else data.size * 2
    if weights % max(STRIPE, fmt.block) or (fmt.inline and data.size % (fmt.aux + fmt.block // 2)) or (not fmt.inline and (aux is None or aux.size * fmt.block != weights * fmt.aux)):
        raise ValueError("the tensor is not whole stripes of 128 weights with their scales")
    p = Planes(fmt, np.empty(weights // 4, np.uint8), np.empty(weights // 4, np.uint8), np.empty(weights // fmt.block * fmt.aux, np.uint8), np.empty(4, np.int8))
    native.lib().bp_split(fmt.id, native.ptr(data), native.ptr(aux), native.size(weights), *map(native.ptr, (p.a, p.b, p.aux, p.level)))
    return p


def join(p, slow=False):
    if slow:
        return pack(p.fmt, unstripe(p.a) << 2 | unstripe(p.b), p.aux)
    codes, aux = p.fmt.bytes(p.weights)
    data = np.empty(codes + aux if p.fmt.inline else codes, np.uint8)
    out = None if p.fmt.inline else np.empty(aux, np.uint8)
    native.lib().bp_join(p.fmt.id, *map(native.ptr, (p.a, p.b, p.aux)), native.size(p.weights), native.ptr(data), native.ptr(out))
    return data, out


def steps(p, mode=AB):
    cell = unstripe(p.a)
    level = p.level.astype(np.int16)[cell]
    return level if mode == A else p.fmt.values[cell << 2 | unstripe(p.b)] - (level if mode == B else 0)


def dequant(p, mode=AB):
    scale, shift = p.fmt.decode(p.aux)
    v = steps(p, mode).reshape(-1, GROUP) * (scale.astype(np.float64)[:, None] / p.fmt.unit)
    return (v if shift is None or mode == B else v + shift.astype(np.float64)[:, None]).ravel()


def group_dots(p, x, mode=AB, slow=False):
    if slow:
        return (steps(p, mode).astype(np.int32).reshape(-1, STRIPE) * np.asarray(x, np.int32)).reshape(-1, GROUP).sum(1, dtype=np.int32)
    out = np.empty(p.weights // GROUP, np.int32)
    native.lib().bp_plane_dots(p.fmt.id, mode, *map(native.ptr, (p.a, p.b, p.level)), native.size(p.weights), native.ptr(np.ascontiguousarray(x, np.int8)), native.ptr(out))
    return out


def source_dots(fmt, data, x, aux=None):
    fmt = FORMATS.get(fmt, fmt)
    weights = data.size // (fmt.aux + fmt.block // 2) * fmt.block if fmt.inline else data.size * 2
    out = np.empty(weights // GROUP, np.int32)
    native.lib().bp_source_dots(fmt.id, native.ptr(data), native.ptr(aux), native.size(weights), native.ptr(np.ascontiguousarray(x, np.int8)), native.ptr(out))
    return out


def gemv(p, cols, x, gain=None, mode=AB, rows=None):
    x = np.ascontiguousarray(x, np.int8).reshape(-1, cols)
    gain = np.ones(len(x), np.float32) if gain is None else np.asarray(gain, np.float32)
    height = p.weights // cols
    y = np.zeros((len(x), height), np.float32)
    rows = None if rows is None else np.ascontiguousarray(rows, np.uint32)
    native.lib().bp_gemv(p.fmt.id, mode, *map(native.ptr, (p.a, p.b, p.aux, p.level)), native.size(cols), native.ptr(rows), native.size(0), native.size(height if rows is None else rows.size), len(x), native.ptr(x), native.ptr(gain), native.ptr(y), native.size(height))
    return y


def want_both(weight, cut=0.25, norm=1.0):
    w = np.abs(np.asarray(weight, np.float64) * norm)
    return w >= cut * w.max(-1, keepdims=True)


def routed_variance(weight, bits, norm=1.0):
    return ((np.asarray(weight, np.float64) * norm) ** 2 * 4.0 ** -np.asarray(bits, np.float64)).sum(-1)


def whole(n, unit=PAGE):
    return -(-n // unit) * unit


@dataclass(frozen=True)
class Part:
    name: str
    rows: int
    cols: int
    fmt: str


class Layout:
    def __init__(self, parts):
        self.parts = tuple(parts)
        self.at = []
        a = b = 0
        for p in self.parts:
            fmt, weights = FORMATS[p.fmt], p.rows * p.cols
            if p.cols % max(STRIPE, fmt.block):
                raise ValueError(f"{p.name}: rows of {p.cols} weights do not fill whole stripes")
            aux = weights // fmt.block * fmt.aux
            self.at.append((a, a + weights // 4, b))
            a, b = whole(a + weights // 4 + aux, 64), whole(b + weights // 4, 64)
        self.a_bytes, self.b_bytes = whole(a), whole(b)

    def store(self, planes, a, b):
        for (codes, aux, low), p in zip(self.at, planes):
            a[codes:codes + p.a.size], a[aux:aux + p.aux.size], b[low:low + p.b.size] = p.a, p.aux, p.b

    def planes(self, a, b, levels):
        out = []
        for (codes, aux, low), part, level in zip(self.at, self.parts, levels):
            fmt, n = FORMATS[part.fmt], part.rows * part.cols
            out.append(Planes(fmt, a[codes:codes + n // 4], b[low:low + n // 4], a[aux:aux + n // fmt.block * fmt.aux], level))
        return out


class Writer:
    def __init__(self, path, experts, parts, a_bytes, b_bytes, note):
        self.path, self.experts, self.parts = Path(path), experts, parts
        note = json.dumps(note).encode()
        self.a_bytes, self.b_bytes = a_bytes, b_bytes
        self.levels_at = whole(HEAD.size + len(note), 64)
        self.a_at = whole(self.levels_at + experts * parts * 4)
        self.b_at = self.a_at + experts * a_bytes
        self.part = self.path.with_suffix(self.path.suffix + ".part")
        self.file = open(self.part, "wb")
        self.file.truncate(self.b_at + experts * b_bytes)
        self.file.write(HEAD.pack(MAGIC, experts, parts, a_bytes, b_bytes, self.levels_at, self.a_at, self.b_at, len(note)) + note)

    def put(self, expert, a, b, levels):
        for at, data in ((self.levels_at + expert * self.parts * 4, levels), (self.a_at + expert * self.a_bytes, a), (self.b_at + expert * self.b_bytes, b)):
            self.file.seek(at)
            self.file.write(data.tobytes())

    def close(self):
        self.file.close()
        self.part.replace(self.path)


class PlaneFile:
    def __init__(self, path):
        self.map = np.memmap(path, np.uint8, "r")
        magic, self.experts, parts, self.a_bytes, self.b_bytes, levels, self.a_at, self.b_at, note = HEAD.unpack(bytes(self.map[:HEAD.size]))
        if magic != MAGIC:
            raise ValueError(f"{path} is not a bit-plane file")
        self.note = json.loads(bytes(self.map[HEAD.size:HEAD.size + note]))
        self.levels = self.map[levels:levels + self.experts * parts * 4].view(np.int8).reshape(self.experts, parts, 4)
        self.layout = Layout(Part(*p) for p in self.note["parts"])

    def a(self, e):
        return self.map[self.a_at + e * self.a_bytes:][:self.a_bytes]

    def b(self, e):
        return self.map[self.b_at + e * self.b_bytes:][:self.b_bytes]

    def planes(self, e):
        return self.layout.planes(self.a(e), self.b(e), self.levels[e])


def repack(store, path, experts=None, workers=8, note=None):
    layout = Layout(store.parts)
    experts = range(store.count) if experts is None else list(experts)

    def one(e):
        source = store.read(e)
        planes = [split(p.fmt, *raw) for p, raw in zip(layout.parts, source)]
        for p, raw in zip(planes, source):
            if any(x is not None and not np.array_equal(x, y) for x, y in zip(join(p), raw)):
                raise ValueError(f"expert {e} does not come back byte for byte")
        a, b = np.zeros(layout.a_bytes, np.uint8), np.zeros(layout.b_bytes, np.uint8)
        layout.store(planes, a, b)
        return a, b, np.stack([p.level for p in planes])

    out = Writer(path, len(experts), len(layout.parts), layout.a_bytes, layout.b_bytes, {"parts": [[p.name, p.rows, p.cols, p.fmt] for p in layout.parts], **(note or {})})
    with ThreadPoolExecutor(workers) as pool:
        for first in range(0, len(experts), 4 * workers):
            for i, done in enumerate(pool.map(one, experts[first:first + 4 * workers])):
                out.put(first + i, *done)
    out.close()
    return PlaneFile(path)
