import ctypes
import math
import time
from collections import OrderedDict

import numpy as np
import pytest

import bitplane as bp
import loader
import native
from chunk_stream import ChunkStream
from expert_pool import GIB, RAM, SSD, Card, ExpertPool, RamLock, Read, Swap, split_planes

ptr, size = native.ptr, ctypes.c_size_t
from forge_paths import MODELS
MISTRAL = MODELS / "mistral5-nano"
QWEN = MODELS / "qwen4/trunk40-IQ4_XS.gguf"
QWEN_EXPERTS = MODELS / "qwen4/experts-gptq.gguf"
QWEN_SPLIT = MODELS / "qwen4/Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf"
GLIMMER = MODELS / "muse-glimmer-1.5/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GLIMMER_SAFE = MODELS / "muse-glimmer-1.5/int4"
LFM = MODELS / "lfm3/qad/LFM3-1.7B-QAD-Q4_0.gguf"
NEMOTRON = MODELS / "nemotron-transcribe/gguf/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-AD-Q2_0_M.gguf"
FORMATS = sorted(bp.FORMATS)
SHAPES = ("random", "bell", "tails", "zero", "one code", "flat scales")


def needs(path):
    return pytest.mark.skipif(not path.exists(), reason=f"{path} is not here")


def tensor(fmt, weights, shape, seed=0):
    rng = np.random.default_rng([seed, SHAPES.index(shape), len(fmt)])
    f = bp.FORMATS[fmt]
    if shape in ("random", "flat scales"):
        codes = rng.integers(0, 16, weights)
    elif shape in ("zero", "one code"):
        codes = np.full(weights, 0 if shape == "zero" else int(rng.integers(1, 16)))
    else:
        x = rng.standard_normal(weights) if shape == "bell" else rng.standard_t(3, weights)
        book = f.values / f.unit
        span = np.abs(x.reshape(-1, 32)).max(1).repeat(32)
        if fmt == "Q4_K":
            codes = np.rint((x / span + 1) * 7.5)
        else:
            codes = np.abs(x[:, None] / span[:, None] * np.abs(book).max() - book[None]).argmin(1)
    aux = rng.integers(0, 256, (weights // f.block, f.aux), np.uint8)
    if fmt == "MXFP4":
        aux = rng.integers(105, 125, aux.shape, np.uint8)
    else:
        for at in (0, 2) if fmt == "Q4_K" else (0,):
            aux[:, at:at + 2] = rng.uniform(1e-4, 1e-2, len(aux)).astype("<f2").view(np.uint8).reshape(-1, 2)
    if shape == "flat scales":
        aux[:] = aux[:1]
    data, aux = bp.pack(f, codes.astype(np.uint8), aux.ravel())
    return data, aux


def same(p, q):
    return all(np.array_equal(getattr(p, k), getattr(q, k)) for k in ("a", "b", "aux", "level"))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_planes_give_back_every_byte(fmt, shape):
    for weights in (256, 768, 4096, 1 << 17):
        data, aux = tensor(fmt, weights, shape, weights)
        p = bp.split(fmt, data, aux)
        assert same(p, bp.split(fmt, data, aux, slow=True))
        assert p.a.size == p.b.size == weights // 4
        for slow in (False, True):
            back, scales = bp.join(p, slow)
            assert np.array_equal(back, data)
            assert aux is None or np.array_equal(scales, aux)


@pytest.mark.parametrize("fmt", FORMATS)
def test_every_byte_value_at_every_place_in_a_stripe(fmt):
    f = bp.FORMATS[fmt]
    per = max(bp.STRIPE, f.block) // 2
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 256, (per, 256, per), np.uint8)
    codes[np.arange(per)[:, None], np.arange(256)[None], np.arange(per)[:, None]] = np.arange(256)
    weights = codes.size * 2
    aux = np.full(weights // f.block * f.aux, 60, np.uint8)
    data = np.concatenate([aux.reshape(-1, f.aux), codes.reshape(-1, f.block // 2)], 1).ravel() if f.inline else codes.ravel()
    p = bp.split(fmt, data, None if f.inline else aux)
    assert np.array_equal(bp.join(p)[0], data)
    assert same(p, bp.split(fmt, data, None if f.inline else aux, slow=True))


def four_bit(fmt, data, aux):
    if fmt == "MXFP4":
        value = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float64)
        codes = np.stack([data & 15, data >> 4], 1).ravel()
        return np.where(codes > 7, -1, 1) * value[codes & 7] * 2.0 ** (aux.astype(np.int64).repeat(32) - 127)
    quants = pytest.importorskip("gguf.quants")
    kind = getattr(pytest.importorskip("gguf").GGMLQuantizationType, fmt)
    return quants.dequantize(data.reshape(1, -1), kind).ravel()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_plane_a_plus_plane_b_is_the_four_bit_weight(fmt, shape):
    data, aux = tensor(fmt, 1 << 16, shape)
    p = bp.split(fmt, data, aux)
    truth = four_bit(fmt, data, aux)
    a, b, ab = (bp.dequant(p, m) for m in (bp.A, bp.B, bp.AB))
    assert np.array_equal(ab.astype(truth.dtype), truth)
    assert np.array_equal(a + b, ab)
    assert len(np.unique(bp.steps(p, bp.A))) <= 4
    cells = np.abs(bp.steps(p, bp.B)).max()
    assert cells < np.abs(p.fmt.values).max() or shape in ("zero", "one code")


@pytest.mark.parametrize("fmt", FORMATS)
def test_dot_products_add_up_exactly(fmt):
    for seed, shape in enumerate(SHAPES):
        data, aux = tensor(fmt, 1 << 14, shape, seed)
        p = bp.split(fmt, data, aux)
        for x in (np.random.default_rng(seed).integers(-127, 128, 128, np.int8), np.full(128, 127, np.int8), np.full(128, -127, np.int8)):
            a, b, ab = (bp.group_dots(p, x, m) for m in (bp.A, bp.B, bp.AB))
            assert np.array_equal(a + b, ab)
            assert np.array_equal(ab, bp.source_dots(fmt, data, x, aux))
            for m, fast in ((bp.A, a), (bp.B, b), (bp.AB, ab)):
                assert np.array_equal(fast, bp.group_dots(p, x, m, slow=True))


@pytest.mark.parametrize("fmt", FORMATS)
def test_matrix_product_is_right_and_does_not_depend_on_the_batch(fmt):
    rng = np.random.default_rng(5)
    cols, rows = 768, 96
    data, aux = tensor(fmt, cols * rows, "bell")
    p = bp.split(fmt, data, aux)
    x = rng.integers(-127, 128, (7, cols), np.int8)
    x[1], x[2] = 127, np.abs(x[2])
    gain = rng.uniform(1e-3, 1e-2, 7).astype(np.float32)
    for mode in (bp.A, bp.AB):
        w = bp.dequant(p, mode).reshape(rows, cols)
        y = bp.gemv(p, cols, x, gain, mode)
        room = np.abs(x).astype(np.float64) @ np.abs(w.T) * gain[:, None]
        assert (np.abs(y - x.astype(np.float64) @ w.T * gain[:, None]) <= 1e-6 * room + 1e-30).all()
        for t in range(7):
            assert np.array_equal(bp.gemv(p, cols, x[t:t + 1], gain[t:t + 1], mode)[0], y[t])
        some = rng.permutation(rows)[:17]
        part = bp.gemv(p, cols, x, gain, mode, some)
        assert np.array_equal(part[:, some], y[:, some]) and not part[:, np.setdiff1d(np.arange(rows), some)].any()


def test_plain_avx2_build_gives_the_same_products():
    plain = native.build([f for f in native.FLAGS if f != "-mavxvnni"])
    rng = np.random.default_rng(9)
    for fmt in FORMATS:
        data, aux = tensor(fmt, 256 * 64, "random")
        p = bp.split(fmt, data, aux)
        x = rng.integers(-127, 128, (3, 256), np.int8)
        x[0] = 127
        want = bp.gemv(p, 256, x)
        got = np.zeros_like(want)
        plain.bp_gemv(p.fmt.id, bp.AB, *map(ptr, (p.a, p.b, p.aux, p.level)), size(256), None, size(0), size(64), 3, ptr(x), ptr(np.ones(3, np.float32)), ptr(got), size(64))
        assert np.array_equal(got, want)


@pytest.mark.parametrize("fmt", FORMATS)
def test_rounding_is_centred_and_beats_cutting_bits(fmt):
    data, aux = tensor(fmt, 1 << 18, "bell")
    p = bp.split(fmt, data, aux)
    scale = p.fmt.decode(p.aux)[0].astype(np.float64)[:, None] ** 2
    cell = bp.unstripe(p.a)
    residual = bp.steps(p, bp.B).astype(np.float64)
    weight = np.repeat(scale, 32)
    for c in range(4):
        assert abs(np.average(residual[cell == c], weights=weight[cell == c])) <= 0.5
    cut = p.fmt.values.reshape(4, 4)
    towards_zero = np.where(np.abs(cut[:, 0]) < np.abs(cut[:, 3]), cut[:, 0], cut[:, 3])
    exact = bp.steps(p, bp.AB).astype(np.float64)
    ours = (residual ** 2 * weight).sum()
    assert ours * 2 < ((exact - towards_zero[cell]) ** 2 * weight).sum()
    for c in range(4):
        for step in (-1, 1):
            other = p.level.astype(np.float64).copy()
            other[c] += step
            assert ours <= ((exact - other[cell]) ** 2 * weight).sum()


def test_each_bit_is_worth_six_decibels():
    x = np.random.default_rng(2).uniform(0, 16, 1 << 20)
    codes = np.floor(x).astype(np.uint8)
    f = bp.FORMATS["Q4_K"]
    aux = np.zeros((codes.size // 256, 16), np.uint8)
    aux[:, :2] = np.array([1.0], "<f2").view(np.uint8)
    aux[:, 4:8] = 1
    aux[:, 12:] = 1
    p = bp.split(f, *bp.pack(f, codes, aux.ravel()))
    noise = {bits: ((bp.dequant(p, mode) + 0.5 - x) ** 2).mean() for bits, mode in ((4, bp.AB), (2, bp.A))}
    assert noise[4] == pytest.approx(1 / 12, rel=0.01)
    assert noise[2] / noise[4] == pytest.approx(4.0 ** 2, rel=0.03)


def test_routed_error_follows_weight_squared_and_bits():
    rng = np.random.default_rng(3)
    cols, rows, k = 256, 256, 6
    x = rng.integers(-127, 128, (64, cols), np.int8)
    _exact, noise = [], {2: [], 4: []}
    for e in range(k):
        true = rng.uniform(0, 16, cols * rows)
        f = bp.FORMATS["Q4_K"]
        aux = np.zeros((true.size // 256, 16), np.uint8)
        aux[:, :2] = np.array([1.0], "<f2").view(np.uint8)
        aux[:, 4:8] = aux[:, 12:] = 1
        p = bp.split(f, *bp.pack(f, np.floor(true).astype(np.uint8), aux.ravel()))
        want = x.astype(np.float64) @ (true - 0.5).reshape(rows, cols).T
        for bits, mode in ((2, bp.A), (4, bp.AB)):
            noise[bits].append(bp.gemv(p, cols, x, mode=mode) - want)
    unit = np.mean([np.var(n) for n in noise[4]]) * 4.0 ** 4
    for w in (0.05, 0.1, 0.4, 1.0):
        for bits in (2, 4):
            assert np.var(w * noise[bits][0]) == pytest.approx(unit * bp.routed_variance([w], [bits]), rel=0.1)
    weights = np.array([1, 0.6, 0.3, 0.2, 0.1, 0.05])
    for cut in (0.0, 0.25, 0.5, 2.0):
        bits = np.where(bp.want_both(weights, cut), 4, 2)
        total = sum(w * noise[b][e] for e, (w, b) in enumerate(zip(weights, bits)))
        assert np.var(total) == pytest.approx(unit * bp.routed_variance(weights, bits), rel=0.1)
    tail = bp.routed_variance(weights, np.where(bp.want_both(weights), 4, 2))
    assert tail < 2 * bp.routed_variance(weights, np.full(k, 4)) < bp.routed_variance(weights, np.full(k, 2)) / 7


def test_both_languages_pick_the_same_second_planes():
    w = np.random.default_rng(4).exponential(1, (200, 10)).astype(np.float32)
    for row in w:
        for cut in (0.1, 0.25, 0.5):
            got = np.empty(10, np.uint8)
            native.lib().bp_want_both(ptr(row), size(10), ctypes.c_float(cut), ptr(got))
            assert np.array_equal(got.astype(bool), row >= np.float32(cut) * row.max())
            assert np.array_equal(got.astype(bool), bp.want_both(row, np.float32(cut)))


def test_plane_a_is_one_run_of_half_the_code_bytes(tmp_path):
    parts = [bp.Part("w1", 4096, 768, "MXFP4"), bp.Part("w2", 768, 4096, "MXFP4")]
    layout = bp.Layout(parts)
    codes = 4096 * 768 // 2 * 2
    assert layout.b_bytes == codes // 2 == 384 * bp.PAGE
    assert layout.a_bytes == codes // 2 + 4096 * 24 + 768 * 128 == 432 * bp.PAGE
    small = [bp.Part("up", 4, 256, "IQ4_XS"), bp.Part("down", 2, 512, "Q4_K")]

    class Two:
        count, parts = 2, small

        def read(self, e):
            return [tensor(p.fmt, p.rows * p.cols, "random", e) for p in small]

    f = bp.repack(Two(), tmp_path / "two.planes")
    assert f.a_at % bp.PAGE == f.b_at % bp.PAGE == f.a_bytes % bp.PAGE == f.b_bytes % bp.PAGE == 0
    assert f.b_at >= f.a_at + 2 * f.a_bytes
    for e in range(2):
        for p, (data, aux) in zip(f.planes(e), Two().read(e)):
            blank = bp.Planes(p.fmt, p.a, np.zeros_like(p.b), p.aux, p.level)
            x = np.arange(-64, 64, dtype=np.int8)
            assert np.array_equal(bp.join(p)[0], data)
            assert np.array_equal(bp.group_dots(blank, x, bp.A), bp.group_dots(p, x, bp.A))
    with pytest.raises(ValueError):
        (tmp_path / "junk").write_bytes(b"x" * 8192)
        bp.PlaneFile(tmp_path / "junk")
    with pytest.raises(ValueError):
        bp.split("Q4_K", np.zeros(143, np.uint8))
    with pytest.raises(ValueError):
        bp.Layout([bp.Part("odd", 4, 96, "MXFP4")])


@pytest.mark.parametrize("path", [pytest.param(MISTRAL, marks=needs(MISTRAL)), pytest.param(QWEN_EXPERTS, marks=needs(QWEN_EXPERTS))])
def test_real_experts_survive_the_repacker(path, tmp_path):
    experts = loader.inspect(path).experts
    some = [0, experts.count // 3, experts.count - 1]
    f = bp.repack(experts, tmp_path / "real.planes", some, workers=2)
    assert 0.5 < f.a_bytes / (f.a_bytes + f.b_bytes) < 0.54
    for i, e in enumerate(some):
        for p, part, (data, aux) in zip(f.planes(i), experts.parts, experts.read(e)):
            back, scales = bp.join(p, slow=True)
            assert np.array_equal(back, data) and (aux is None or np.array_equal(scales, aux))
            truth = four_bit(part.fmt, data, aux)
            assert np.array_equal(bp.dequant(p).astype(truth.dtype), truth)
            lost = bp.dequant(p, bp.B)
            snr = 10 * math.log10((truth.astype(np.float64) ** 2).sum() / (lost ** 2).sum())
            assert snr > 7


class Native:
    def __init__(self, order, cards, ram, spare=6, admit=2, halve=64):
        ints = lambda v: ptr(np.array(list(v) + [0], np.int32))
        self.lib, self.n, self.planes = native.lib(), len(order), len(ram)
        self.out, self.more, self.k = np.empty(1 << 16, np.int32), np.empty(1 << 16, np.int32), ctypes.c_int()
        self.pool = ctypes.c_void_p(self.lib.pool_new(self.n, ints(order), len(cards), ints(c.slots for c in cards), ints(c.swaps for c in cards), len(ram), ints(ram), spare, admit, halve))

    def __del__(self):
        self.lib.pool_free(self.pool)

    def reads(self, n):
        return [Read(*map(int, r)) for r in self.out[:3 * n].reshape(-1, 3)]

    def begin_step(self):
        n, q = self.lib.pool_begin(self.pool, ptr(self.out), ptr(self.more), ctypes.byref(self.k)), self.planes
        self.changed = self.more[:self.k.value].tolist()
        return [Swap(*map(int, r[:5]), tuple(map(int, r[5:5 + q])), tuple(map(int, r[7:7 + q])) if r[1] >= 0 else ()) for r in self.out[:9 * n].reshape(-1, 9)]

    def landed(self, i, down, up):
        self.lib.pool_landed(self.pool, i, int(down), int(up))

    def done(self, stage):
        self.lib.pool_done(self.pool, stage)

    def serve(self, experts, both, stage):
        n = self.lib.pool_serve(self.pool, ptr(np.array(experts, np.int32)), len(experts), ptr(np.array(both, np.uint8)), stage, ptr(self.out), ptr(self.more), ctypes.byref(self.k))
        return self.reads(n), self.more[:self.k.value].tolist()

    def resize_ram(self, slots, p):
        return self.out[:self.lib.pool_resize(self.pool, slots, p, ptr(self.out))].tolist()

    def fill(self, limit, p):
        return self.reads(self.lib.pool_fill(self.pool, limit, p, ptr(self.out)))

    def state(self):
        place, slot, ram, stamp = np.empty(self.n, np.int32), np.empty(self.n, np.int32), np.empty((2, self.n), np.int32), np.empty((2, self.n), np.int64)
        self.lib.pool_state(self.pool, ptr(place), ptr(slot), ptr(ram), ptr(stamp))
        return place, slot, ram[:self.planes], stamp[:self.planes]


@pytest.mark.parametrize("seed", range(60))
def test_no_expert_ever_has_two_homes_in_either_language(seed):
    rng = np.random.default_rng(seed)
    n, planes = int(rng.integers(20, 300)), 1 + seed % 2
    cards = [Card(str(i), int(rng.integers(0, n // 3 + 1)), int(rng.integers(0, 5))) for i in range(int(rng.integers(0, 4)))]
    ram = tuple(int(rng.integers(1, n)) for _ in range(planes))
    rules = dict(spare=int(rng.integers(0, 8)), admit=int(rng.integers(1, 4)), halve=8)
    order = rng.permutation(n)
    pool, twin, flying = ExpertPool(order, cards, ram, **rules), Native(order, cards, ram, **rules), []
    still = {e: (int(pool.place[e]), int(pool.card_slot[e])) for e in range(n) if pool.place[e] > RAM and not pool.cards[pool.place[e]].swaps}
    homes = lambda: np.where(pool.place > RAM, pool.place.astype(int) * 1000 + pool.card_slot, 0)
    shown = homes()
    for step in range(60):
        for s in flying:
            down, up = rng.random(2) < 0.5
            pool.landed(s.id, down, up)
            twin.landed(s.id, down, up)
        new = pool.begin_step()
        assert new == twin.begin_step() and pool.changed == twin.changed
        flying += new
        shown[pool.changed] = homes()[pool.changed]
        assert np.array_equal(shown, homes())
        for _ in range(4):
            picks = rng.zipf(1.3, int(rng.integers(1, 12))) % n
            both, stage = rng.random(len(picks)) < 0.6, int(rng.integers(0, 3))
            got = pool.serve(picks, both, stage)
            assert (got.reads, got.waits) == twin.serve(picks, both, stage)
            missed = {r.expert for r in got.reads if r.slot < 0}
            assert all(pool.place[e] > RAM or pool.ram[0][e] >= 0 or e in missed for e in picks)
            pool.check()
        if rng.random() < 0.3:
            pool.done(stage)
            twin.done(stage)
        if rng.random() < 0.3:
            slots, p = int(rng.integers(0, n)), int(rng.integers(0, planes))
            assert pool.resize_ram(slots, p) == twin.resize_ram(slots, p)
            assert pool.fill(5, p) == twin.fill(5, p)
        pool.check()
        for ours, theirs in zip((pool.place, pool.card_slot, pool.ram, pool.stamp), twin.state()):
            assert np.array_equal(ours, theirs)
    assert all((pool.place[e], pool.card_slot[e]) == home for e, home in still.items())


def skewed(rng, n, k, shift=0):
    return ((n * rng.random(k) ** 3).astype(np.int64) + shift) % n


def three_cards(n=2048, ram=None, hub_swaps=6, **rules):
    cards = [Card("twin", n // 4), Card("6600", n // 6), Card("hub", n // 12, hub_swaps)]
    return ExpertPool(np.arange(n), cards, n - sum(c.slots for c in cards) + 6 if ram is None else ram, **rules)


def test_only_the_hub_swaps_and_it_takes_up_what_is_hot():
    pool, rng = three_cards(), np.random.default_rng(6)
    helpers = pool.place.copy()
    hub, first = 3, set(np.flatnonzero(pool.place == 3).tolist())
    assert set(np.flatnonzero((helpers == 1) | (helpers == 2)).tolist()) == set(range(2048 // 4 + 2048 // 6))
    hot = np.arange(1500, 1500 + 60)
    for step in range(120):
        for s in pool.begin_step():
            assert s.card == hub
            pool.landed(s.id)
        pool.serve(np.concatenate([rng.choice(hot, 30, replace=False), skewed(rng, 2048, 10)]))
        pool.check()
    assert np.array_equal(pool.place == 1, helpers == 1) and np.array_equal(pool.place == 2, helpers == 2)
    assert (pool.place[hot] == hub).mean() > 0.95
    assert len(first - set(np.flatnonzero(pool.place == hub).tolist())) >= 57
    assert (pool.place >= RAM).all() and pool.count["reads_a"] == 0


def test_eviction_is_plain_least_recently_used():
    rng = np.random.default_rng(7)
    n, slots = 400, 90
    pool, oracle = ExpertPool(np.arange(n), [], slots), OrderedDict((e, None) for e in reversed(range(slots)))
    for _ in range(600):
        picks = skewed(rng, n, 12, 13).tolist()
        reads = [r.expert for r in pool.serve(picks).reads]
        for e in picks:
            if e in oracle:
                oracle.move_to_end(e)
        want = []
        for e in dict.fromkeys(picks):
            if e not in oracle:
                want.append(e)
                oracle.popitem(last=False)
                oracle[e] = None
        for e in picks:
            oracle.move_to_end(e)
        assert reads == want
        assert set(np.flatnonzero(pool.ram[0] >= 0).tolist()) == set(oracle)


class FirstTenants(ExpertPool):
    keep = 256

    def begin_step(self):
        if not self.steps:
            self.first = self.place > RAM
        return super().begin_step()

    def _coldest(self, owner, p, k, before):
        real = self.stamp[p]
        self.stamp[p] = np.where(self.first, real + self.keep * 40, real)
        try:
            slots = super()._coldest(owner, p, len(owner), 1 << 62)
        finally:
            self.stamp[p] = real
        return [s for s in slots if real[owner[s]] < before][:k]


def test_no_grace_for_the_first_tenants_ends_the_thrashing():
    cold = {}
    for kind in (ExpertPool, FirstTenants):
        rng, n = np.random.default_rng(8), 2048
        cards = [Card("hub", 400, 12)]
        pool = kind(np.arange(n), cards, n - 400 + 12, spare=12)
        for step in range(400):
            for s in pool.begin_step():
                pool.landed(s.id)
            if step == 100:
                pool.count["ram"] = 0
            pool.serve(skewed(rng, n, 40, 1000))
        pool.check()
        cold[kind] = pool.count["ram"]
    assert cold[FirstTenants] > 1.5 * cold[ExpertPool]


def test_exclusive_homes_hold_more_than_a_ram_copy_of_everything():
    n, card, ram = 2000, 400, 700
    reads = {}
    for name, slots in (("exclusive", ram), ("inclusive", ram - card)):
        rng = np.random.default_rng(10)
        pool = ExpertPool(np.arange(n), [Card("hub", card, 8)], slots, spare=8)
        assert (pool.place >= RAM).sum() == card + slots - 8
        for _ in range(400):
            for s in pool.begin_step():
                pool.landed(s.id)
            pool.serve(skewed(rng, n, 40))
        pool.check()
        reads[name] = pool.count["reads_a"]
    assert reads["inclusive"] > 1.5 * reads["exclusive"]


def test_router_weights_save_disk_bytes_by_leaving_plane_b():
    n, bytes_a, bytes_b, budget = 1500, 9, 8, 500 * 17
    rng = np.random.default_rng(11)
    trace = [(skewed(rng, n, 40), rng.random(40) < 0.5) for _ in range(500)]
    heat = np.zeros((2, n))
    for picks, both in trace[:200]:
        heat[0][np.unique(picks)] += 1
        heat[1][np.unique(picks[both])] += 1
    order = np.argsort(-heat[0], kind="stable")
    a, b = split_planes(np.sort(heat[0])[::-1], np.sort(heat[1])[::-1], bytes_a, bytes_b, budget)
    assert a > 500 > b and a * bytes_a + b * bytes_b <= budget
    whole, planes = ExpertPool(order, [], 500), ExpertPool(order, [], (a, b))
    for picks, both in trace[200:]:
        whole.serve(picks)
        planes.serve(picks, both)
    planes.check()
    assert planes.count["reads_a"] * bytes_a + planes.count["reads_b"] * bytes_b < 0.8 * whole.count["reads_a"] * 17


def test_what_a_stage_is_reading_stays_until_it_is_done():
    rng = np.random.default_rng(12)
    pool, held = ExpertPool(np.arange(300), [Card("hub", 60, 4)], (60, 60), spare=4), {}
    home = lambda e: np.concatenate([pool.place[None, e], pool.card_slot[None, e], pool.ram[:, e]])
    for _ in range(1500):
        stage = int(rng.integers(0, 3))
        if rng.random() < 0.3:
            for s in pool.begin_step():
                pool.landed(s.id)
        if rng.random() < 0.3:
            pool.done(stage)
            held.pop(stage, None)
            continue
        picks = rng.choice(300, 8, replace=False)
        pool.serve(picks, stage=stage)
        held[stage] = home(picks), picks
        if rng.random() < 0.3:
            pool.resize_ram(int(rng.integers(30, 80)), int(rng.integers(0, 2)))
        pool.check()
        for homes, picks in held.values():
            assert np.array_equal(home(picks), homes) and (homes[0] >= RAM).all()
    assert pool.swap_count > 100


def follow(lock, avail, have, starting=False):
    pad = lambda v, t: ptr(np.array((tuple(v) + (0, 0))[:2], t))
    out = np.zeros(2, np.int32)
    native.lib().lock_follow(len(lock.plane_bytes), pad(lock.plane_bytes, np.int64), pad(lock.most, np.int32), pad(lock.least, np.int32), pad(lock.mix, np.float64), ctypes.c_int64(lock.reserve), ctypes.c_int64(lock.slack), ctypes.c_int64(avail), pad(have, np.int32), int(starting), ptr(out))
    return tuple(out[:len(lock.plane_bytes)].tolist())


@pytest.mark.parametrize("seed", range(20))
def test_ram_lock_never_eats_into_the_reserve(seed):
    rng = np.random.default_rng(seed)
    planes = 1 + seed % 2
    lock = RamLock(((3207936,), (1769472, 1572864))[planes - 1], (12000,) * planes, mix=(1.0, float(rng.uniform(0.4, 1.0))))
    held = lambda have: sum(n * b for n, b in zip(have, lock.plane_bytes))
    others = int(rng.integers(8, 20)) * GIB
    total = 64 * GIB
    have = lock.start(total - others)
    assert have == follow(lock, total - others, (0,) * planes, True)
    assert total - others - held(have) >= 12 * GIB or not any(have)
    changes = 0
    for _ in range(3000):
        others = int(np.clip(others + rng.normal(0, 0.4) * GIB, 6 * GIB, 58 * GIB))
        avail = total - others - held(have)
        want = lock.follow(avail, have)
        assert want == follow(lock, avail, have)
        left = avail + held(have) - held(want)
        assert left >= 12 * GIB or not any(want)
        assert left <= 13 * GIB + sum(lock.plane_bytes) or want == lock.most
        changes += want != have
        have = want
    assert changes < 2900
    assert lock.follow(12 * GIB, (100,) * planes) == lock.follow(13 * GIB, (100,) * planes) == (100,) * planes


def test_live_free_ram_minus_twelve_gib_is_what_gets_locked():
    avail = native.lib().free_ram()
    assert 0 < avail < 64 * GIB
    lock = RamLock((3207936,), (1 << 30,))
    assert lock.start(avail)[0] == max(0, avail - 12 * GIB) // 3207936


def test_ram_slots_are_locked_pages_and_go_back_to_windows():
    seen = np.zeros(4, np.int64)
    slot, slots = 432 * 4096, 32
    assert native.lib().arena_probe(size(slot), slots, ptr(seen)) == slots
    assert seen[1] == slots * 432
    assert seen[2] == 1 and seen[3] == 0


def tagged(path, experts, a, b):
    out = bp.Writer(path, experts, 1, a, b, {"parts": []})
    for e in range(experts):
        planes = [np.arange(n // 4, dtype=np.uint32) + np.uint32((e * 1000003 + p * 500009) & 0xFFFFFFFF) for p, n in ((0, a), (1, b))]
        out.put(e, *planes, np.zeros((1, 4), np.int8))
    out.close()


def soak(path, experts, seed, steps=250, layers=8, picks=6, stages=1, swaps=(6, 0, 0), others=None, total=40 << 20, reserve=12 << 20, slow_upload=0):
    rng = np.random.default_rng(seed)
    per = experts // layers
    order = np.array([l * per + i for i in range(per) for l in range(layers)], np.int32)
    if others is None:
        others = np.clip(np.cumsum(rng.normal(0, 0.8, steps)) + 10, 2, 60) * (1 << 20)
        others[steps // 2:steps // 2 + 25] += 14 << 20
    seen, why = np.zeros(8, np.int64), ctypes.create_string_buffer(400)
    failed = native.lib().store_soak(str(path), ptr(order), experts, 3, ptr(np.array([64, 128, 96], np.int32)), ptr(np.array(swaps, np.int32)), steps, layers, picks, stages, seed, ctypes.c_int64(reserve), ctypes.c_int64(1 << 18), ctypes.c_int64(total), ptr(np.asarray(others, np.int64)), slow_upload, ptr(seen), why)
    return failed, why.value.decode(errors="replace"), seen.tolist()


@pytest.mark.parametrize("seed", range(6))
def test_live_store_serves_the_right_bytes_while_ram_comes_and_goes(seed, tmp_path):
    tagged(tmp_path / "tags", 1024, 16384, 12288)
    failed, why, (checked, slowest, most, fewest, *_) = soak(tmp_path / "tags", 1024, seed, stages=1 + seed % 3, swaps=((6, 0, 0), (4, 4, 2))[seed % 2])
    assert not failed, why
    assert checked > 10000
    assert slowest < 2e6
    assert most > fewest


@pytest.mark.parametrize("seed", range(6))
def test_live_store_serves_the_right_bytes_while_uploads_lag(seed, tmp_path):
    tagged(tmp_path / "tags", 384, 16384, 12288)
    failed, why, (checked, *_) = soak(tmp_path / "tags", 384, seed, steps=2000, layers=4, stages=1 + seed % 3, swaps=((6, 0, 0), (4, 4, 2))[seed % 2], slow_upload=300)
    assert not failed, why
    assert checked > 75000


def test_a_late_upload_does_not_call_a_reused_slot_full(tmp_path):
    tagged(tmp_path / "tags", 64, 16384, 12288)
    why = ctypes.create_string_buffer(400)
    failed = native.lib().store_late_upload(str(tmp_path / "tags"), 64, size(16384), size(12288), why)
    assert not failed, why.value.decode(errors="replace")


def test_live_store_reports_a_broken_disk(tmp_path):
    path = tmp_path / "tags"
    tagged(path, 1024, 16384, 12288)
    with open(path, "r+b") as f:
        f.truncate(path.stat().st_size - 200 * 12288)
    failed, why, _ = soak(path, 1024, 1)
    assert failed and "disk" in why


def test_ggufs_and_safetensors_made_here_read_back(tmp_path):
    gguf, save = pytest.importorskip("gguf"), pytest.importorskip("safetensors.numpy").save_file
    np.random.default_rng(13)
    path = tmp_path / "tiny.gguf"
    w = gguf.GGUFWriter(path, "llama")
    w.add_block_count(2)
    w.add_custom_alignment(4096)
    w.add_array("some.words", ["a", "bc", "déjà"] * 50)
    want = {}
    for l in range(2):
        for name, rows, cols, kind in (("gate", 512, 256, "IQ4_XS"), ("up", 512, 256, "IQ4_XS"), ("down", 256, 512, "Q4_K")):
            data = np.stack([tensor(kind, rows * cols, "random", 100 * l + e)[0] for e in range(4)]).reshape(4, rows, -1)
            want[f"blk.{l}.ffn_{name}_exps.weight"] = data
            w.add_tensor(f"blk.{l}.ffn_{name}_exps.weight", data, raw_dtype=getattr(gguf.GGMLQuantizationType, kind))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    h = loader.inspect(path)
    assert h.facts["some.words"][2] == "déjà" and h.experts.count == 8 and [p.name for p in h.experts.parts] == ["gate", "up", "down"]
    for e in range(8):
        for part, (data, _) in zip(h.experts.parts, h.experts.read(e)):
            assert np.array_equal(data, want[f"blk.{e // 4}.ffn_{part.name}_exps.weight"][e % 4].ravel())
    whole = path.read_bytes()
    (tmp_path / "cut.gguf").write_bytes(whole[:-5000])
    with pytest.raises(ValueError):
        loader.inspect(tmp_path / "cut.gguf")
    with pytest.raises(ValueError):
        (tmp_path / "not.gguf").write_bytes(b"nope" * 100)
        loader.inspect(tmp_path / "not.gguf")

    folder = tmp_path / "safe"
    folder.mkdir()
    files = [{}, {}]
    for l in (3, 5):
        for e in range(2):
            for name, rows, cols in (("w1", 256, 128), ("w2", 128, 256)):
                data, aux = tensor("MXFP4", rows * cols, "bell", l * 10 + e)
                files[e][f"layers.{l}.experts.{e}.{name}.weight"] = data.reshape(rows, cols // 2)
                files[1 - e][f"layers.{l}.experts.{e}.{name}.weight_scale"] = aux.reshape(rows, cols // 32)
    for i, f in enumerate(files):
        save(f, folder / f"m-{i}.safetensors")
    x = loader.inspect(folder).experts
    assert (x.count, x.layers, x.per_layer, [p.fmt for p in x.parts]) == (4, (3, 5), 2, ["MXFP4", "MXFP4"])
    data, aux = x.read(3)[1]
    assert np.array_equal(data, files[1]["layers.5.experts.1.w2.weight"].ravel()) and np.array_equal(aux, files[0]["layers.5.experts.1.w2.weight_scale"].ravel())
    f = bp.repack(x, tmp_path / "x.planes")
    assert all(np.array_equal(bp.join(p)[0], d) for e in range(4) for p, (d, _) in zip(f.planes(e), x.read(e)))
    del files[0]["layers.3.experts.0.w2.weight"]
    save(files[0], folder / "m-0.safetensors")
    with pytest.raises(ValueError):
        loader.inspect(folder).experts


@pytest.mark.parametrize("path", [pytest.param(p, marks=needs(p), id=p.name[:24]) for p in (QWEN, QWEN_EXPERTS, QWEN_SPLIT, GLIMMER, LFM)])
def test_real_gguf_headers_match_the_gguf_package(path):
    gguf = pytest.importorskip("gguf")
    began = time.perf_counter()
    h = loader.inspect(path)
    assert time.perf_counter() - began < 20
    seen = 0
    for file in h.files:
        for t in gguf.GGUFReader(file).tensors:
            ours = h.tensors[t.name]
            assert (ours.shape, ours.at, ours.bytes, ours.file) == (tuple(int(d) for d in reversed(t.shape)), int(t.data_offset), int(t.n_bytes), file)
            assert ours.type in (t.tensor_type.name, f"T{int(t.tensor_type)}")
            seen += 1
    assert seen == len(h.tensors)


@needs(QWEN)
def test_qwen_header_fills_in_the_model():
    h = loader.inspect(QWEN)
    assert (h.experts.count, h.experts.per_layer, h.experts.bytes) == (10240, 256, 1703936)
    assert (h.ir.expert_count, h.ir.experts.top_k, h.ir.experts.bytes) == (10240, 8, 1703936)
    assert h.ir.weights() == pytest.approx(35e9, rel=0.01)


@needs(QWEN_SPLIT)
def test_split_file_with_mixed_expert_formats():
    h = loader.inspect(QWEN_SPLIT)
    assert len(h.files) == 2 and [(s.count, len(s.layers)) for s in h.expert_sets] == [(10240, 40), (256, 1)]
    assert {p.fmt for p in h.expert_sets[1].parts} == {"Q5_K"}


@needs(NEMOTRON)
def test_unknown_tensor_types_get_their_size_from_the_file():
    h = loader.inspect(NEMOTRON)
    new = [t for t in h.tensors.values() if t.type == "T42"]
    assert new and all(0 <= t.bytes - math.prod(t.shape) * 2.25 / 8 < 64 for t in new)
    assert [s.per_layer for s in h.expert_sets] == [128, 128]


@needs(MISTRAL)
def test_mistral_headers_match_safetensors_and_fill_in_the_model():
    safe_open = pytest.importorskip("safetensors").safe_open
    before = subprocess_reads()
    h = loader.inspect(MISTRAL)
    x = h.experts
    assert subprocess_reads() - before < 64 << 20
    assert (x.count, len(x.layers), x.per_layer, x.bytes) == (14336, 28, 512, 3342336)
    assert [(p.rows, p.cols, p.fmt) for p in x.parts] == [(4096, 768, "MXFP4"), (768, 4096, "MXFP4")]
    assert h.ir.weights() == pytest.approx(95.2e9, rel=0.01) and h.ir.expert_layers == 28
    for file in h.files:
        with safe_open(file, "np") as f:
            names = [n for n in f.keys() if n in h.tensors]
            assert len(names) == sum(t.file == file for t in h.tensors.values())
            for n in names[::97]:
                assert tuple(f.get_slice(n).get_shape()) == h.tensors[n].shape
    e = 7 * 512 + 11
    with safe_open(x.spans[e][0][0][0], "np") as f:
        assert np.array_equal(f.get_tensor(f"layers.{x.layers[7]}.experts.11.w1.weight").ravel(), x.read(e)[0][0])


def subprocess_reads():
    counters = (ctypes.c_uint64 * 6)()
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessIoCounters(ctypes.c_void_p(kernel.GetCurrentProcess()), counters)
    return counters[3]


@needs(GLIMMER_SAFE)
def test_a_dense_model_has_no_experts():
    h = loader.inspect(GLIMMER_SAFE)
    assert h.experts is None and h.ir.weights() == pytest.approx(27.9e9, rel=0.01)


class StreamCheck:
    def __init__(self, place, size, start, slots):
        self.place, self.slots = place, slots
        self.x = np.arange(size, dtype=np.int64)
        self.out = np.full((size, 10), -1, dtype=np.int64)
        self.buffer = np.empty((2048, 10), dtype=np.int32)
        self.at, self.state = [start] * 3, [13] * 3
        self.loads, self.finished, self.ring = [], [], {}

    def route(self, layer, start, stop):
        assert self.at[layer] == start
        self.at[layer] = stop
        x = self.x[start:stop]
        x[0] ^= self.state[layer]
        np.bitwise_xor.accumulate(x, out=x)
        self.state[layer] = x[-1]
        if layer == 1:
            return None
        ids = self.buffer[:stop - start]
        ids[:] = (np.arange(start, stop)[:, None] + np.arange(10) * 37) % 512 + (layer // 2) * 512
        return ids

    def stage(self, expert, source, card, ring_slot):
        assert source == self.place[expert] <= RAM
        assert 0 <= ring_slot < self.slots[card - 1]
        assert (card, ring_slot) not in self.ring
        self.ring[card, ring_slot] = expert
        self.loads.append(expert)

    def run_wave(self, layer, start, work):
        for w in work:
            if w.ring_slot is None:
                assert self.place[w.expert] == w.card > RAM
            else:
                assert self.ring.pop((w.card, w.ring_slot)) == w.expert
            rows = start + w.rows
            expected = (rows + w.ranks * 37) % 512 + (layer // 2) * 512
            assert np.all(expected == w.expert)
            assert np.all(self.out[rows, w.ranks] == -1)
            self.out[rows, w.ranks] = (self.x[rows] + w.expert) * (1 + w.ranks)
        assert not self.ring

    def finish(self, layer, start, stop):
        if layer != 1:
            result = self.out[start:stop]
            assert (result >= 0).all()
            self.x[start:stop] = result.sum(axis=1)
            result.fill(-1)
        self.finished.append((layer, start, stop))


@pytest.mark.parametrize("batch", [8192, 16384, 32768])
def test_layer_major_reads_once_per_expert_and_preserves_causal_state(batch):
    slots = (204, 52)
    pool = ExpertPool(np.arange(1024), [Card("hub", 99), Card("twin", 53)], 800)
    start, count = 57, 2 * batch + 19
    ref, got = [StreamCheck(pool.place, start + count, start, slots) for _ in range(2)]
    ChunkStream(2048, slots=slots).run(range(3), start, count, pool.place, ref)
    ChunkStream(batch, slots=slots).run(iter(range(3)), start, count, pool.place, got)
    assert np.array_equal(got.x, ref.x) and got.state == ref.state
    assert got.finished == [(layer, at, min(at + batch, start + count))
                            for at in range(start, start + count, batch) for layer in range(3)]
    cold = np.flatnonzero(pool.place <= RAM)
    first = len(cold)
    assert sorted(got.loads[:first]) == sorted(got.loads[first:2 * first]) == cold.tolist()
    assert len(ref.loads) - len(got.loads) == (2 * batch // 2048 - 2) * first


def test_stream_repeated_picks_use_one_slot_and_keep_every_rank():
    events = []

    class Repeated:
        def route(self, layer, start, stop):
            return np.array([[1, 1, 0, 2]] * (stop - start))

        def stage(self, expert, source, card, ring_slot):
            events.append(("load", expert, source, card, ring_slot))

        def run_wave(self, layer, start, work):
            events.append(("run", [w.expert for w in work]))
            for w in work:
                if w.expert == 1:
                    assert w.rows.tolist() == [0, 0, 1, 1, 2, 2]
                    assert w.ranks.tolist() == [0, 1] * 3

        def finish(self, layer, start, stop):
            events.append(("end", layer, start, stop))

    stream = ChunkStream(8, 2, slots=(0, 1))
    stream.run([7], 100, 0, [1, RAM, SSD], Repeated())
    assert not events
    stream.run([7], 100, 3, [1, RAM, SSD], Repeated())
    assert events == [("load", 1, RAM, 2, 0), ("run", [0, 1]),
                      ("load", 2, SSD, 2, 0), ("run", [2]), ("end", 7, 100, 103)]


@pytest.mark.parametrize("bad", [dict(batch=0), dict(tile=-1), dict(slots=()), dict(slots=(0, 0)), dict(slots=(2, -1))])
def test_invalid_stream_size(bad):
    with pytest.raises(ValueError):
        ChunkStream(**bad)


@pytest.mark.parametrize("a,b", [(None, [[0]]), ([[0]], None), ([[0]], [[0, 1]]), ([[0]], [[-1]]),
                                 ([[1]], [[2]]), ([[0.5]], [[0]]), ([0], [0]), ([[0], [0]], [[0]])])
def test_stream_rejects_invalid_routes_before_staging(a, b):
    class Broken:
        def route(self, layer, start, stop):
            return (a, b)[start]

    with pytest.raises(ValueError):
        ChunkStream(tile=1).run([0], 0, 2, [RAM, 1], Broken())


def test_stream_preserves_resident_placement_across_repeated_layer_visits():
    runs = []

    class Hot:
        def route(self, layer, start, stop):
            return np.array([[1, 0]] * (stop - start))

        def run_wave(self, layer, start, work):
            runs.append((layer, start, [(w.expert, w.card, w.ring_slot) for w in work]))

        def finish(self, layer, start, stop):
            pass

    stream = ChunkStream(batch=3, tile=2)
    stream.run([5, 5], 8, 4, [2, 1], Hot())
    assert runs == [(5, at, [(0, 2, None), (1, 1, None)]) for at in (8, 8, 11, 11)]
    with pytest.raises(ValueError, match="location"):
        stream.run([5], 8, 4, [3, 1], Hot())
