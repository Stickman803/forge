import json
import math
import pathlib
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import golden
import roofline

STOCK = roofline.load_cards(clock="stock")
HUB, TWIN, SMALL = STOCK[3], STOCK[6], STOCK[12]
SLICE_LOG = """glimmer_hub on HIP device 0, bus 3 (gfx1031), 16 tokens, forge 960 waves at 80 VGPRs
C {"check": "chain", "xO_words_differ": 0, "xF_words_differ": 0, "xD_words_differ": 0, "oD_rel": 0.000e+00}
P {"arm": "forge", "us": {"gemv A": 48.10, "sumq A": 9.90, "gemv O": 45.20, "sumq O": 10.70, "gemv F": 240.10, "sumq F": 13.00, "gemv D": 118.20, "sumq D": 10.70}}
J {"slice": "glimmer_hub", "arm": "hand", "us_per_layer": 480.10}
J {"slice": "glimmer_hub", "arm": "forge", "us_per_layer": 495.90}
"""
QWEN_LOG = """qwen4_hub on HIP device 0, bus 3 (gfx1031), 4 tokens, forge 320 waves at 256 VGPRs, 9 routed experts
C {"check": "qwen4 forge whole against strata", "bo_rel": 1.000e-07, "acc_rel": 0.000e+00, "words_off": {"bo": 3, "acc": 0, "yq": 0, "hqs": 0, "hq": 0}, "ok": 1}
P {"slice": "qwen4_hub", "arm": "forge", "submissions": 1, "us": {"QZ": 23.60, "REC": 21.00, "OUT": 13.30, "GU": 35.20, "DN": 27.00}}
J {"slice": "qwen4_hub", "arm": "hand", "us_per_layer": 122.10}
J {"slice": "qwen4_hub", "arm": "forge", "us_per_layer": 120.30}
N {"slice": "qwen4_hub", "arm": "forge, one submission", "us_per_layer": 118.00, "spread": 0.10, "note": "x"}
"""
PROF_LOG = """rank 1 on hip 2 (AMD Radeon RX 6700 XT, PCI bus 6): ffn rows 9216, head rows 93312, loaded, 5.62 GB free of 12.87
rank 0 on hip 0 (AMD Radeon RX 6700 XT, PCI bus 3): ffn rows 10752, head rows 108736, loaded, 3.83 GB free of 12.87
load 6.6 s, 2 ranks, 52 layers, prompt rows a pass 16, writing kernel set 1, partial sums int8/64, touch 13, ilocal 1, g6 0, osplit 0
last prompt pass:
prof hub (ms, pass 30.97, layers 29.61): A gemv 2.79 | prep 0.44 | score+vsum 2.24 | wait att 0.54 | fin+quant 0.35 | o_proj 2.05 | resid 0.72 | F gemv 12.89 | wait amax 0.00 | quant 0.46 | D gemv 5.79 | wait D 0.23 | resid 1.11 | head+end 1.31
prof rank 1 (ms, pass 31.04, layers 29.07): wait XA 5.44 | copy 0.29 | A gemv 2.54 | prep 0.37 | score+vsum 1.36 | fin+up 0.55 | wait XF 3.44 | copy 0.39 | F gemv 8.42 | wait amax 0.00 | quant 0.36 | D gemv+up 5.91
"""


@pytest.fixture(autouse=True)
def only_python_starts(monkeypatch):
    real = subprocess.Popen

    class Watched(real):
        def __init__(self, args, *a, **k):
            exe = pathlib.PurePath(args[0]).name.lower()
            assert exe == pathlib.PurePath(sys.executable).name.lower() or exe == "taskkill", f"a test started {args}"
            super().__init__(args, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", Watched)


def nearest32(x):
    guess = np.float32(float(x))
    near = [np.nextafter(guess, np.float32(-np.inf)), guess, np.nextafter(guess, np.float32(np.inf))]
    return min(near, key=lambda f: (abs(Fraction(float(f)) - x), int(np.float32(f).view(np.int32)) & 1))


@pytest.mark.parametrize("row", golden.check_rows(), ids=lambda r: f"{r['primitive']} / {r['against']}")
def test_reference_agrees_with_its_second_form(row):
    assert row["ok"], row


def test_fma_rounds_once():
    rng = np.random.default_rng(0)
    a, b, c = (rng.normal(size=4000).astype(np.float32) * np.float32(2.0) ** rng.integers(-20, 20, 4000) for _ in range(3))
    c[::2] = -(a * b)[::2]
    got = golden.fma32(a, b, c)
    want = [nearest32(Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))) for x, y, z in zip(a, b, c)]
    assert (got == np.array(want, np.float32)).all()
    one = np.float32(1 + 2 ** -12)
    assert golden.fma32(one, one, np.float32(2.0 ** -80)) == np.float32(1 + 2 ** -11 + 2 ** -23)


def test_device_layout_is_the_kernels():
    rng = np.random.default_rng(1)
    rows, cols, b = 96, 512, 4
    w = golden.quantize_w4(rng.normal(size=(rows, cols)))
    q = rng.integers(-127, 128, (cols, b)).astype(np.int8)
    (words, so), (x, gs) = golden.pack_w4(w), golden.pack_x(q)
    flat, blocks = x.reshape(-1), rows // 32
    for r, c, t in zip(rng.integers(0, rows, 300), rng.integers(0, cols, 300), rng.integers(0, b, 300)):
        inner, at = c % 32, ((c // 32) * blocks + r // 32) * 32 + r % 32
        byte = inner // 2
        assert int(words[at][byte // 4]) >> (8 * (byte % 4) + 4 * (inner & 1)) & 15 == w.codes[r, c]
        word = int(flat[((c // 32) * 8 + (inner // 8) * 2 + (inner & 1)) * b + t])
        assert np.uint8(word >> (8 * ((inner % 8) // 2)) & 255).view(np.int8) == q[c, t]
        g = c // 256
        assert so[(r // 32) * (cols // 256) * 32 + g * 32 + r % 32].tolist() == [w.s[r, g], w.o[r, g]]
        assert gs[g, t] == q[g * 256:(g + 1) * 256, t].astype(int).sum()


@pytest.mark.parametrize("quantize", [golden.quantize_w4, golden.quantize_w8])
def test_gemm_is_its_gemvs_and_a_wrong_kernel_is_caught(quantize):
    rng = np.random.default_rng(2)
    w = quantize(rng.normal(size=(64, 1024)) * 0.02)
    q = rng.integers(-127, 128, (1024, 8)).astype(np.int8)
    whole = golden.gemv_f32(w, q, 2)
    assert (whole == np.concatenate([golden.gemv_f32(w, q[:, [t]], 2) for t in range(8)], 1)).all()
    exact, bound = golden.gemv_exact(w, q), golden.gemv_bound(w, q, 2)
    assert (np.abs(whole - exact) <= bound).all() and (np.abs(golden.gemv_f32(w, q, 2, contract=False) - exact) <= bound).all()
    codes = w.codes.copy()
    codes[5, 7] ^= 1
    off = np.abs(golden.gemv_f32(golden.Quant(codes, w.s, w.o, w.group, w.bits), q, 2) - exact)
    assert (off[5][q[7] != 0] > bound[5][q[7] != 0]).all() and (np.delete(off, 5, 0) <= np.delete(bound, 5, 0)).all()


def test_integer_sums_refuse_what_fp32_cannot_hold():
    with pytest.raises(ValueError, match="2\\^24"):
        golden.group_dots(np.full((1, 2048), 127, np.int8), np.full((2048, 1), 127, np.int8), 2048)


def test_q4_quantizer_keeps_flat_shifted_and_empty_groups():
    rng = np.random.default_rng(3)
    w = np.stack([np.zeros(256), np.full(256, -0.7), 5 + rng.normal(size=256) * 1e-3, rng.normal(size=256)])
    back = golden.quantize_w4(w)
    assert np.isfinite(back.dense()).all() and (back.dense()[0] == 0).all()
    assert np.abs(back.dense() - w).max(1) == pytest.approx([0, 0, 0, 0], abs=0.6 * float(back.s.max()))
    assert golden.snr_db(w[3], back.dense()[3]) > 15


def test_small_primitives_by_hand():
    q, s = golden.quantize_act(np.array([[127.0, -3.4], [-64.5, 1.0]]))
    assert s.tolist() == [1, np.float32(3.4) / np.float32(127)] and q.tolist() == [[127, -127], [-64, 37]]
    assert golden.swiglu(2.0, 3.0) == pytest.approx(6 / (1 + math.exp(-2)))
    gq, gk, beta, decay = golden.delta_inputs(np.array([[3.0, 4.0]]), np.array([[0.0, 2.0]]), np.array([0.3]), np.array([-0.7]), np.array([0.6]), 0.1)
    assert gq[0] == pytest.approx([0.6 / math.sqrt(2), 0.8 / math.sqrt(2)], rel=1e-6) and gk[0] == pytest.approx([0, 1], rel=1e-6)
    assert beta[0] == pytest.approx(1 / (1 + math.exp(0.7))) and decay[0] == pytest.approx(math.exp(-math.exp(0.6) * math.log(1 + math.exp(0.4))))
    order, share = golden.route(np.zeros((1, 256)), 8)
    assert order.tolist() == [list(range(8))] and share[0] == pytest.approx([1 / 8] * 8)
    half = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
    assert golden.BOOKS == {"q4_k": (8, tuple(8 * i for i in range(16))), "q4_0": (8, tuple(8 * (i - 8) for i in range(16))), "mxfp4": (20, tuple(20 * v for v in half) + tuple(-20 * v for v in half)),
                            "iq4_xs": (1, (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113))}


def test_bound_and_offsets_by_hand():
    rng = np.random.default_rng(19)
    w, q = golden.quantize_w4(rng.normal(size=(2, 1024))), rng.integers(-127, 128, (1024, 1)).astype(np.int8)
    parts = [slice(g * 256, g * 256 + 256) for g in range(4)]
    mass = [sum(float(w.s[r, g]) * (abs(int(w.codes[r, p].astype(int) @ q[p, 0].astype(int))) + abs(float(w.o[r, g]) * int(q[p, 0].astype(int).sum()))) for g, p in enumerate(parts)) for r in range(2)]
    for gp, roundings in ((1, 8), (2, 7), (4, 8)):
        assert golden.gemv_bound(w, q, gp)[:, 0] == pytest.approx([roundings * 2 ** -24 * m for m in mass], rel=1e-5)
    far = golden.quantize_w4(1e4 + np.linspace(0, 1e-3, 256).reshape(1, 256))
    assert np.isfinite(far.o).all() and np.abs(far.dense() - 1e4).max() < 5


def test_swiglu_needs_the_activation_scale():
    rng = np.random.default_rng(4)
    f, d = rng.normal(size=(1024, 256)) / 16, rng.normal(size=(256, 512)) / 16
    x = rng.normal(size=(256, 4)) * 3
    h = f @ x
    want = d @ golden.swiglu(h[:512], h[512:])
    fq, dq = golden.quantize_w4(f), golden.quantize_w4(d)
    assert golden.snr_db(want, golden.ffn(x, fq, dq)) > 12
    assert golden.snr_db(want, golden.ffn(x, fq, dq, scaled=False)) < 0


def test_exact_attention_by_hand():
    q, k, v = [[2.0, 0.0]], [[1.0, 5.0], [0.0, 1.0], [-1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    e = [math.exp(2 / math.sqrt(2)), 1.0, math.exp(-2 / math.sqrt(2))]
    got = golden.attention_exact(q, k, v)
    assert got["weight"][0] == pytest.approx([x / sum(e) for x in e])
    assert got["out"][0] == pytest.approx([(e[0] + 2 * e[2]) / sum(e), (e[1] + 2 * e[2]) / sum(e)])


@pytest.mark.parametrize("bits", [8, 4])
def test_integer_scores_stay_inside_their_rounding_bound(bits):
    q, k, v, _, _ = golden.make_attention(np.random.default_rng(5), 700)
    kq = golden.quantize_k(k, bits)
    dq, dk = np.abs(q).max(1) / 254, np.repeat(kq.s.astype(float), 32, 1) * (0.5 if bits == 8 else 0.53)
    bound = (np.abs(q) @ dk.T + dq[:, None] * np.abs(k).sum(1) + dq[:, None] * dk.sum(1)) / math.sqrt(128) * 1.001
    err = np.abs(golden.attention_int(q, k, v, bits)["score"] - golden.attention_exact(q, k, v)["score"])
    assert (err <= bound).all() and err.max() > 0


def test_seven_bit_attention_loses_little_and_fourteen_loses_less():
    rows = {(r["slots"], r["k_bits"], r["e_bits"]): r for r in golden.attention_sweep((256, 2048))}
    for n in (256, 2048):
        assert rows[n, 8, 14]["weight_kl"] < rows[n, 8, 7]["weight_kl"] < 0.05
        assert rows[n, 8, 14]["kl_mean"] < rows[n, 8, 7]["kl_mean"] < golden.GATE["kl"]
        assert rows[n, 8, 7]["score_err_mean"] < rows[n, 4, 7]["score_err_mean"] / 5
        assert rows[n, 8, 7]["logit_err_mean"] <= rows[n, 8, 7]["logit_err_max"]


def test_attention_weights_are_the_engines_seven_bit_levels():
    q, k, v, _, _ = golden.make_attention(np.random.default_rng(6), 64, queries=4)
    v = v / np.abs(v).max(1, keepdims=True)
    w = golden.attention_int(q, k, v)["weight"]
    levels = w / w.max(1, keepdims=True) * 127
    assert np.abs(levels - np.rint(levels)).max() < 1e-4 and w.sum(1) == pytest.approx(1)


def test_attention_past_the_range_of_exp_is_refused():
    k = np.full((4, 128), 10, np.float32)
    with pytest.raises(ValueError, match="past its range"):
        golden.attention_int(k[:1], k, k)


def test_delta_rule_replaces_what_a_key_held():
    rng = np.random.default_rng(7)
    k = rng.normal(size=(2, 16))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    state, v, one = rng.normal(size=(2, 16, 32)), rng.normal(size=(2, 32)), np.ones(2)
    after, out = golden.recurrence_step(state, k, k, v, one, one)
    assert out == pytest.approx(v) and golden.recurrence_step(state, k, k, v, one, one, "linear")[1] != pytest.approx(v)
    kept, _ = golden.recurrence_step(state, k, k, v, 0 * one, 0.5 * one)
    assert kept == pytest.approx(state / 2)


def test_recurrence_in_two_halves_is_the_whole():
    rng = np.random.default_rng(8)
    q, k, beta, decay = golden.delta_inputs(rng.normal(size=(20, 2, 16)), rng.normal(size=(20, 2, 16)), rng.normal(size=(20, 2)), rng.normal(size=(20, 2)), np.zeros(2), -2.0)
    v, s0 = rng.normal(size=(20, 2, 8)), rng.normal(size=(2, 16, 8))
    whole, out = golden.recurrence_scan(s0, q, k, v, beta, decay)
    half, first = golden.recurrence_scan(s0, q[:9], k[:9], v[:9], beta[:9], decay[:9])
    end, second = golden.recurrence_solve(half, q[9:], k[9:], v[9:], beta[9:], decay[9:])
    assert end == pytest.approx(whole) and np.concatenate([first, second]) == pytest.approx(out)


def test_router_breaks_ties_low_and_shares_one():
    order, w = golden.route([[1.0, 3.0, 3.0, 0.0, 3.0]], 3)
    assert order.tolist() == [[1, 2, 4]] and w[0] == pytest.approx([1 / 3] * 3)
    order, w = golden.route(np.random.default_rng(9).normal(size=(50, 256)) * 4, 8)
    assert w.sum(1) == pytest.approx(1) and (np.diff(w, axis=1) <= 0).all()


@pytest.mark.parametrize("name", list(golden.BOOKS))
def test_plane_levels_carry_no_bias_and_planes_add_up(name):
    rng = np.random.default_rng(10)
    book = np.array(golden.BOOKS[name][1])
    codes, scale = rng.integers(0, 16, (256, 256)), rng.lognormal(size=(256, 1))
    level = golden.plane_levels(codes, scale, book)
    first, rest, both = golden.plane_tables(book, level)
    assert (first + rest == both).all() and np.abs(rest).max() <= 127
    energy = np.broadcast_to(scale ** 2, codes.shape)
    for c in range(4):
        hit = codes >> 2 == c
        assert abs((energy * rest[codes])[hit].sum() / energy[hit].sum()) <= 0.5


def test_plane_a_alone_gives_up_two_bits():
    rng = np.random.default_rng(11)
    w = rng.uniform(-1, 1, (64, 1024))
    w4 = golden.quantize_w4(w)
    a, b = golden.split_planes(w4)
    assert (golden.join_planes(a, b) == w4.codes).all() and max(a.max(), b.max()) == 3
    gap = golden.snr_db(w, w4.dense()) - golden.snr_db(w, golden.dense_a(w4))
    inner, outer, rounding, edges = 8 * 1.25 / 15, 7 * 1.0625 / 15, 1 / 12, -2 * 2 * 0.25 * 1.75 / 30
    assert gap == pytest.approx(10 * math.log10((inner + outer + rounding + edges) / rounding), abs=0.15)


def test_plane_loss_follows_the_router():
    rows = golden.plane_sweep((0, 1, 4, 8), tokens=32, vocab=1024)
    assert all(r["snr_ab_db"] == math.inf and r["kl_ab"] == 0 for r in rows)
    assert [r["effective"] for r in rows] == sorted((r["effective"] for r in rows), reverse=True)
    assert rows[0]["kl_a"] < rows[2]["kl_a"] < rows[3]["kl_a"] and rows[0]["kl_a"] > golden.GATE["kl"]
    assert all(r["noise_over_law"] == pytest.approx(1, abs=0.05) for r in rows)
    assert rows[3]["b_needed"] < rows[0]["b_needed"] <= 8


def test_kl_by_hand_and_its_invariants():
    p, q = np.log([[0.5, 0.25, 0.25]]), np.log([[0.25, 0.5, 0.25]])
    assert golden.kl_rows(p, q)[0] == pytest.approx(0.25 * math.log(2))
    rng = np.random.default_rng(12)
    a = rng.normal(size=(70, 500)) * 3
    b = a + rng.normal(size=a.shape) * 0.1
    row = golden.compare_logits(a, b)
    assert golden.compare_logits(a, b + rng.normal(size=(70, 1)) * 50)["kl_mean"] == pytest.approx(row["kl_mean"])
    assert golden.compare_logits(a, b, step=7)["kl_mean"] == pytest.approx(row["kl_mean"], rel=1e-12)
    assert golden.compare_logits(a, a) | {"positions": 0} == dict.fromkeys(row, 0) | {"top1": 1}
    swapped = a.copy()
    swapped[0, a[0].argmax()] -= 100
    assert golden.compare_logits(a, swapped)["top1"] == 69 / 70
    rows = golden.kl_rows(a, b)
    assert [row[f"kl_{k}"] for k in ("mean", "median", "p90", "max")] == pytest.approx([rows.mean(), np.median(rows), np.percentile(rows, 90), rows.max()])


def test_glimmer_is_judged_under_its_own_cap():
    assert golden.GLIMMER_CAP == (0.19611613513818404, 20.0)
    rng = np.random.default_rng(18)
    a = rng.normal(size=(40, 64)) * 60
    b = a + rng.normal(size=a.shape) * 5
    capped = golden.compare_logits(a, b, golden.GLIMMER_CAP)
    assert capped == pytest.approx(golden.compare_logits(20 * np.tanh(a * 0.19611613513818404 / 20), 20 * np.tanh(b * 0.19611613513818404 / 20)))
    assert abs(golden.compare_logits(a, b)["kl_mean"] / capped["kl_mean"] - 1) > 0.5


def test_kl_refuses_broken_dumps(tmp_path):
    a = np.zeros((3, 8), np.float32)
    for bad in (np.nan, np.inf, -np.inf):
        for pair in ((a, np.where(np.eye(3, 8) > 0, bad, a)), (np.where(np.eye(3, 8) > 0, bad, a), a)):
            with pytest.raises(ValueError, match="not a number"):
                golden.compare_logits(*pair)
    with pytest.raises(ValueError, match="all equal"):
        golden.compare_logits(a, a)
    with pytest.raises(ValueError, match="against"):
        golden.compare_logits(a, a[:2])
    a.tofile(tmp_path / "x.bin")
    np.save(tmp_path / "x.npy", a)
    assert golden.load_logits(tmp_path / "x.bin", 8).shape == golden.load_logits(tmp_path / "x.npy", 8).shape == (3, 8)
    for name in ("x.bin", "x.npy"):
        with pytest.raises(ValueError):
            golden.load_logits(tmp_path / name, 7)


def test_top_k_kl_never_overstates():
    rng = np.random.default_rng(13)
    for _ in range(50):
        a = rng.normal(size=300) * 3
        p, q = golden.log_softmax(a), golden.log_softmax(a + rng.normal(size=300) * 0.5)
        top = lambda x, n: {int(i): float(x[i]) for i in np.argsort(-x)[:n]}
        exact = golden.kl_rows(p[None], q[None])[0]
        assert golden.kl_from_top(top(p, 40), top(q, 40)) <= exact + 1e-9
        assert golden.kl_from_top(top(p, 300), top(q, 300)) == pytest.approx(exact)


def test_paired_interval_sees_a_real_shift_and_no_false_one():
    rng = np.random.default_rng(14)
    old = rng.exponential(0.04, 400)
    assert golden.paired_interval(old, old + rng.normal(0.004, 0.01, 400))["low"] > 0
    same = golden.paired_interval(old, old + rng.normal(0, 0.01, 400))
    assert same["low"] < same["mean"] < same["high"]


def test_ceilings_are_the_ones_measured_on_this_pc():
    assert [c.stream for c in (HUB, TWIN, SMALL)] == [355, 355, 210]
    assert [c.int8 for c in (HUB, TWIN, SMALL)] == pytest.approx([17.3, 17.3, 11.7], rel=0.01)
    assert [c.slots for c in (HUB, TWIN, SMALL)] == [1280, 1280, 896]
    tuned = roofline.load_cards(clock="tuned")
    assert sorted(tuned[b].stream for b in (3, 6)) == pytest.approx([410, 415], rel=0.02) and tuned[12].stream == 240


@pytest.mark.parametrize("change", [lambda c: c.update(wave_slots=2560), lambda c: c.update(cu=44), lambda c: c["stream_gbs"].update(stock=390)])
def test_a_profile_cannot_loosen_the_silicon(tmp_path, change):
    p = json.loads(roofline.PROFILE.read_text(encoding="utf-8"))
    change(p["cards"]["3"])
    (tmp_path / "hw.json").write_text(json.dumps(p))
    with pytest.raises(ValueError, match="bus 3"):
        roofline.load_cards(tmp_path / "hw.json", "stock")


def test_a_kernel_at_the_ceiling_reads_100_percent():
    r = roofline.analyze([{"name": "stream", "card": 3, "us": 1000, "bytes": 355e6}, {"name": "alu", "card": "small", "us": 1000, "macs": 11.7e9}], STOCK)
    assert (r[0]["mem_pct"], r[0]["roof_pct"], r[0]["bound"]) == (pytest.approx(100), pytest.approx(100), "memory")
    assert (r[1]["int8_pct"], r[1]["roof_pct"], r[1]["bound"]) == (pytest.approx(100), pytest.approx(100), "int8")
    assert not r[0]["flags"] and r[1]["flags"] == [f for f in r[1]["flags"] if f.startswith("CARD OUT")]


@pytest.mark.parametrize("card,limit", [(3, 1280), (6, 1280), (12, 896)])
def test_waves_over_the_slots_are_always_flagged(card, limit):
    at, over = roofline.analyze([{"name": "k", "card": card, "us": 10, "waves": w} for w in (limit, limit + 1)], STOCK)
    assert not at["broken"] and at["occupancy"] == 100
    assert over["broken"] and over["flags"][0] == f"OVER SLOTS: {limit + 1} waves on {limit}"


def test_wave_room_by_registers():
    table = json.loads(roofline.PROFILE.read_text(encoding="utf-8"))["kernel"]["waves_by_vgprs"]
    assert [roofline.waves_per_simd(v) for v, _ in table] == [w for _, w in table]
    assert [80 * roofline.waves_per_simd(v) for v in (51, 64, 88, 96, 112)] == [1280, 1280, 800, 800, 720]
    assert all(roofline.waves_per_simd(v) == roofline.codegen().waves_per_simd(v) for v in range(1, 257))
    late, right = roofline.analyze([{"name": "k_ivsum2", "card": 3, "us": 20, "waves": w, "vgprs": 95} for w in (1024, 800)], STOCK)
    assert late["rounds"] == 2 and late["flags"] == ["SECOND ROUND: 1024 waves, 95 VGPRs leave 800 slots"] and right["rounds"] == 1 and not right["flags"]


def test_a_benchmark_that_fits_the_cache_cannot_pass_as_memory_speed():
    o_proj = {"card": 3, "rows": 6656, "cols": 4096, "tokens": 16}
    fed, declared, wrong = roofline.analyze([o_proj | {"us": 30}, o_proj | {"us": 30, "touch_us": 40}, o_proj | {"us": 5}], STOCK)
    assert fed["broken"] and fed["flags"][0].startswith("CACHE-FED") and fed["hit_proven"] > 20
    assert not declared["broken"] and declared["hit_ideal"] == 100 and declared["roof_pct"] < 100
    assert wrong["broken"] and wrong["flags"][0].startswith("IMPOSSIBLE")


def test_cache_working_set():
    again = {"card": 3, "bytes": 160 * roofline.MIB, "us": 180}
    fits, spills = roofline.analyze([again | {"working_set_mib": 40}, again | {"us": 460, "working_set_mib": 120}], STOCK)
    assert fits["hit_ideal"] == pytest.approx(75) and fits["cache_eff"] == pytest.approx(100 * 160 * roofline.MIB / 1331e3 / 180)
    assert spills["hit_ideal"] == pytest.approx(100 * (1 - 120 / 160) / 6) and spills["cache_eff"] == pytest.approx(spills["mem_pct"] * (1 - 25 / 6 / 100))
    assert [roofline.reuse(HUB, m) for m in (10, 80, 104, 128, 200)] == pytest.approx([1, 1, 0.5, 0, 0])


def test_a_declaration_covers_only_what_it_explains():
    o_proj = {"name": "o", "card": 3, "rows": 6656, "cols": 4096, "tokens": 16, "us": 30}
    whole = {"name": "w", "card": 3, "mib": 200, "us": 300}
    rows = roofline.analyze([o_proj | {"touch_us": 0.001}, whole | {"working_set_mib": 199}, o_proj | {"touch_us": 40, "touch_skip_bytes": 14.2e6}, o_proj | {"touch_us": 40, "touch_skip_bytes": 1e5}], STOCK)
    assert [r["broken"] for r in rows] == [True, True, True, False]
    assert all(r["flags"][0].startswith("CACHE-FED") for r in rows[:3])
    long_wait = roofline.analyze([{"name": "l", "card": 3, "mib": 160, "us": 500, "touch_us": 1e6}], STOCK)[0]
    assert long_wait["hit_ideal"] == pytest.approx(100 * HUB.survives_mib / 160)


def test_every_flag_can_fire():
    k = {"name": "k", "card": 3, "us": 100}
    rows = roofline.analyze([k | {"macs": 27e8}, k | {"macs": 18.5e8}, k | {"macs": 17.2e8}, k | {"waves": 208}, k | {"waves": 800, "jobs": 272}, k | {"waves": 320},
                             k | {"mib": 190, "us": 170, "warm": True}, k | {"mib": 100, "us": 60}], STOCK)
    first = [r["flags"][0].split(":")[0] if r["flags"] else "" for r in rows]
    assert first == ["IMPOSSIBLE", "NEW RECORD", "", "STARVED", "STARVED", "", "IMPOSSIBLE", "IMPOSSIBLE"]
    assert rows[4]["flags"] == ["STARVED: 272 working waves, 80 SIMDs want 320"]


def test_the_binding_roof_moves_from_memory_to_int8():
    k = {"card": 3, "rows": 21504, "cols": 6656, "us": 1000}
    r = roofline.analyze([k | {"tokens": t} for t in (1, 16, 64, 128)], STOCK)
    assert [x["bound"] for x in r] == ["memory", "memory", "int8", "int8"]
    assert r[2]["floor_us"] == pytest.approx(21504 * 6656 * 64 / 17.28e6)


def test_nothing_is_guessed():
    r = roofline.analyze([{"name": "bare", "card": 3, "us": 10}], STOCK)
    assert "roof_pct" not in r[0] and " - " in roofline.report(r)
    for bad in ({"name": "no time", "card": 3}, {"name": "no card", "us": 1}, {"name": "minus", "card": 3, "us": -1}, {"name": "nan", "card": 3, "us": math.nan}, {"name": "x", "card": 9, "us": 1}):
        with pytest.raises(ValueError):
            roofline.analyze([bad], STOCK)


def test_dense_work_counts_what_golden_stores():
    w = golden.quantize_w4(np.random.default_rng(15).normal(size=(64, 512)))
    x, gs = golden.pack_x(np.zeros((512, 16), np.int8))
    assert roofline.dense_work(64, 512, 16) == (w.nbytes() + x.nbytes + gs.nbytes, 64 * 512 * 16)


def test_slice_log():
    rows = {r["kernel"]: r for r in roofline.analyze(roofline.read_kernels(SLICE_LOG), STOCK)}
    assert len(rows) == 10 and not any(r["broken"] for r in rows.values())
    f = rows["gemv F"]
    assert f["gbs"] == pytest.approx((21504 * 6656 / 2 + 21504 * 26 * 4 + (6656 + 104) * 16) / 240.1 / 1e3) and f["occupancy"] == 75 and f["bound"] == "memory"
    assert rows["sumq A"]["bound"] == "cache" and rows["whole layer, forge"]["us"] == 495.9
    raws = {k["name"]: k for k in roofline.read_kernels(SLICE_LOG)}
    assert raws["sumq A"]["bytes"] == 16 * 4096 * (4 * 4 + 5) and raws["sumq F"]["bytes"] == 16 * 10752 * (4 * 2 + 5) and raws["sumq D"]["bytes"] == 16 * 6656 * (4 * 6 + 5)
    assert [raws[f"gemv {m}"]["jobs"] for m in "AOFD"] == [544, 832, 672, 624] and [r["kernel"] for r in rows.values() if r["flags"]] == ["sumq A", "sumq O", "sumq F", "sumq D"]


def test_qwen_slice_log():
    rows = roofline.analyze(roofline.read_kernels(QWEN_LOG), STOCK)
    assert [r["kernel"] for r in rows] == ["QZ", "REC", "OUT", "GU", "DN", "whole slice, hand", "whole slice, forge", "whole slice, forge, one submission"]
    assert rows[0]["waves"] == 320 and rows[0]["rounds"] == 1
    assert rows[0]["gbs"] == pytest.approx((12288 * 8 * 176 + 4 * 64 * 36) / 23600)
    assert "int8_pct" not in rows[1] and rows[1]["gbs"] == pytest.approx(1048576 / 21000)
    assert rows[3]["tmacs"] == pytest.approx(2 * 512 * 2048 * (4 + 32) / 35.2e6)
    assert rows[4]["gbs"] == pytest.approx((512 * 8 * (176 + 9 * 144) + 36 * 16 * 36) / 27000)
    assert rows[6]["mem_pct"] == pytest.approx(100 * sum(r["us"] * r["gbs"] for r in rows[:5]) / 120.3 / HUB.stream)
    assert rows[6]["int8_pct"] == pytest.approx(100 * 247463936 / 120.3e6 / HUB.int8)


def test_shares_use_distinct_experts_for_bytes_and_all_picks_for_math():
    def layer(text):
        return roofline.analyze(roofline.read_kernels(text), STOCK)[6]

    nine, sixteen = layer(QWEN_LOG), layer(QWEN_LOG.replace("9 routed", "16 routed"))
    assert sixteen["int8_pct"] == nine["int8_pct"]
    assert (sixteen["gbs"] - nine["gbs"]) * 120300 == pytest.approx(7 * (1114112 + 589824))
    assert "mem_pct" not in layer(QWEN_LOG.replace(", 9 routed experts", ""))
    with pytest.raises(ValueError, match="expert count"):
        layer(QWEN_LOG.replace("9 routed", "33 routed"))
    for fmt in ("md", "ascii"):
        text = roofline.report([sixteen], fmt)
        assert "memory %" in text and "compute %" in text and "INT8" in text


def test_live_profile_and_its_cache_warming():
    raws = roofline.read_kernels(PROF_LOG)
    rows = roofline.analyze(raws, STOCK)
    assert [(r["kernel"], r["card"]) for r in rows] == [("live A gemv", "hub"), ("live o_proj", "hub"), ("live F gemv", "hub"), ("live D gemv", "hub"), ("live A gemv", "twin"), ("live F gemv", "twin")]
    assert not any(r["broken"] for r in rows)
    by = {(k["name"], k["card"]): k for k in raws}
    twin_f, hub_f, hub_o = by["live F gemv", "twin"], by["live F gemv", "hub"], by["live o_proj", "hub"]
    assert roofline.analyze([twin_f | {"touch_us": 0}], STOCK)[0]["flags"][0].startswith("CACHE-FED: 391 GB/s")
    assert hub_f["touch_us"] == hub_o["touch_us"] == pytest.approx(540 / 52) and hub_f["touch_skip_bytes"] == roofline.dense_work(6656, 4096, 16)[0]
    assert rows[2]["hit_ideal"] == 0 and rows[1]["hit_ideal"] == pytest.approx(26, abs=0.5)
    untouched = roofline.analyze(roofline.read_kernels(PROF_LOG.replace("touch 13", "touch 0")), STOCK)
    assert [r["kernel"] for r in untouched if r["broken"]] == ["live F gemv"]


def test_live_profile_of_another_split():
    text = PROF_LOG.replace("ffn rows 9216", "ffn rows 9728").replace("ffn rows 10752", "ffn rows 10240") + "  rank 1 o_proj half + up: 2.46 ms\n"
    by = {(k["name"], k["card"]): k for k in roofline.read_kernels(text)}
    assert (by["live F gemv", "hub"]["rows"], by["live D gemv", "hub"]["cols"], by["live F gemv", "twin"]["rows"], by["live o_proj", "hub"]["cols"]) == (20480, 10240, 19456, 2048)
    bare = roofline.read_kernels(PROF_LOG[PROF_LOG.index("last prompt"):])
    assert "rows" not in next(k for k in bare if k["name"] == "live F gemv")


def test_roofline_command(tmp_path, capsys):
    good, bad = tmp_path / "good.json", tmp_path / "bad.jsonl"
    good.write_text(json.dumps({"kernels": [{"name": "fine", "card": "hub", "ms": 0.1, "mib": 30, "waves": 800, "vgprs": 96}]}))
    bad.write_text('{"name": "wide", "card": "small", "us": 100, "mb": 10, "waves": 897}\n')
    assert roofline.main([str(good), "--clock", "stock"]) == 0 and "| fine" in capsys.readouterr().out
    assert roofline.main([str(good), str(bad), "--clock", "stock", "--format", "ascii"]) == 1
    text = capsys.readouterr().out
    assert "OVER SLOTS: 897 waves on 896" in text and "[####" in text
    assert roofline.main([str(good), "--clock", "stock", "--format", "json"]) == 0 and json.loads(capsys.readouterr().out)[0]["kernel"] == "fine"
    assert roofline.main(["--cards", "--clock", "stock"]) == 0 and capsys.readouterr().out.count(" 1280 |") == 2
    assert "small" in roofline.card_table(STOCK, "ascii")


def test_the_gate_is_the_one_asked_for():
    assert golden.GATE == {"kl": 0.0015, "top1": 0.985}
    assert golden.passes({"kl_mean": 0.0015, "top1": 0.985}) and not golden.passes({"kl_mean": 0.00151, "top1": 1}) and not golden.passes({"kl_mean": 0, "top1": 0.9849})
    assert not golden.passes({"kl_mean": math.nan, "top1": 1})
