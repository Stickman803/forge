"""golden.py: CPU reference math for every forge primitive, and the yardsticks a kernel is judged by.

  golden.py check                          every reference against an independent second form of itself
  golden.py attention [--slots 256 4096]   7-bit integer attention against exact attention on fp32 inputs
  golden.py planes [--sharp 0 1 2 4]       plane A alone against A+B, by how the router spreads its weight
  golden.py kl REF NEW --vocab N [--cap]   exact KL, top-1 and logit error between two logits dumps
"""
import argparse
import dataclasses
import json
import math
import pathlib
import sys

import numpy as np

F16, F32, F64 = np.float16, np.float32, np.float64
TINY = F32(2.0 ** -24)
ULP = 2.0 ** -24
GATE = {"kl": 0.0015, "top1": 0.985}
GLIMMER_CAP = (0.19611613513818404, 20.0)
CHUNK = 64
ROUTER_FLOOR = 2.0 ** -14
BOOKS = {"q4_k": (8, tuple(range(0, 128, 8))), "q4_0": (8, tuple(range(-64, 64, 8))),
         "mxfp4": (20, (0, 10, 20, 30, 40, 60, 80, 120, 0, -10, -20, -30, -40, -60, -80, -120)),
         "iq4_xs": (1, (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113))}


def fma32(a, b, c):
    p = np.asarray(a, F64) * np.asarray(b, F64)
    c = np.asarray(c, F64)
    s = np.asarray(p + c)
    t = s - p
    e = np.asarray((p - (s - t)) + (c - t))
    bits = s.view(np.int64)
    inexact = np.isfinite(e) & (e != 0) & (bits & 1 == 0)
    bits = np.where(inexact, bits + np.where((e > 0) == (s > 0), 1, -1), bits)
    return np.asarray(bits).view(F64).astype(F32)


def dot4(a, b):
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    total = 0
    for k in range(4):
        x, y = (a >> (8 * k)) & 255, (b >> (8 * k)) & 255
        total = total + (x - 256 * (x > 127)) * (y - 256 * (y > 127))
    return total


def act_scale(amax):
    return np.maximum(np.asarray(amax, F32) / F32(127), TINY)


def quant8(v, s):
    return np.clip(np.rint(np.asarray(v, F32) / s), -127, 127).astype(np.int8)


def quantize_act(x):
    x = np.asarray(x, F32)
    s = act_scale(np.abs(x).max(0))
    return quant8(x, s), s


@dataclasses.dataclass(frozen=True)
class Quant:
    codes: np.ndarray
    s: np.ndarray
    o: np.ndarray
    group: int
    bits: int

    @property
    def shape(self):
        return self.codes.shape

    @property
    def groups(self):
        return self.codes.shape[1] // self.group

    def dense(self):
        s = np.repeat(self.s.astype(F64), self.group, 1)
        return (self.codes + np.repeat(self.o.astype(F64), self.group, 1)) * s

    def nbytes(self):
        return self.codes.size * self.bits // 8 + 4 * self.s.size


def _grouped(w, group):
    w = np.asarray(w, F64)
    if w.shape[1] % group:
        raise ValueError(f"{w.shape[1]} columns are not whole groups of {group}")
    return w.reshape(w.shape[0], -1, group)


def quantize_w4(w, group=256):
    g = _grouped(w, group)
    lo, hi = g.min(2), g.max(2)
    span = np.where(hi > lo, hi - lo, np.abs(hi))
    s = np.maximum(np.maximum(span / 15, np.abs(lo) / 60000), TINY).astype(F16)
    o = (lo / s.astype(F64)).astype(F16)
    codes = np.clip(np.rint(g / s.astype(F64)[:, :, None] - o.astype(F64)[:, :, None]), 0, 15)
    return Quant(codes.astype(np.uint8).reshape(np.shape(w)), s, o, group, 4)


def quantize_w8(w, group=256):
    g = _grouped(w, group)
    s = np.maximum(np.abs(g).max(2) / 127, TINY).astype(F32)
    codes = np.clip(np.rint(g / s.astype(F64)[:, :, None]), -127, 127)
    return Quant(codes.astype(np.int8).reshape(np.shape(w)), s, np.zeros_like(s), group, 8)


def group_sums(q, group):
    return np.asarray(q, np.int64).reshape(-1, group, q.shape[1]).sum(1)


def group_dots(codes, q, group):
    if group * int(np.abs(codes.astype(np.int64)).max(initial=0)) * 127 >= 2 ** 24:
        raise ValueError("a group sum could pass 2^24, where fp32 stops holding every integer")
    rows, cols = codes.shape
    if q.shape[0] != cols:
        raise ValueError(f"{cols} columns against {q.shape[0]} activations")
    out = np.empty((rows, cols // group, q.shape[1]), np.int64)
    for g in range(cols // group):
        at = slice(g * group, (g + 1) * group)
        out[:, g] = codes[:, at].astype(F32) @ q[at].astype(F32)
    return out


def gemv_exact(w, q):
    acc = group_dots(w.codes, q, w.group).astype(F64)
    gs = group_sums(q, w.group).astype(F64)
    return (w.s.astype(F64)[:, :, None] * (acc + w.o.astype(F64)[:, :, None] * gs)).sum(1)


def _accumulate(y, s, o, acc, gs, contract):
    acc, gs = acc.astype(F32), gs.astype(F32)
    if contract:
        return fma32(s, fma32(o, gs, acc), y)
    return y + s * (acc + o * gs)


def _sum_parts(parts):
    y = np.zeros_like(parts[0])
    for p in parts:
        y = y + p
    return y


def gemv_f32(w, q, gp=None, contract=True):
    gp = gp or w.groups
    if w.groups % gp:
        raise ValueError(f"{w.groups} groups do not split into parts of {gp}")
    acc, gs = group_dots(w.codes, q, w.group), group_sums(q, w.group)
    s, o = w.s.astype(F32), w.o.astype(F32)
    parts = []
    for p in range(w.groups // gp):
        y = np.zeros((w.shape[0], q.shape[1]), F32)
        for g in range(p * gp, (p + 1) * gp):
            y = _accumulate(y, s[:, g, None], o[:, g, None], acc[:, g], gs[g], contract)
        parts.append(y)
    return _sum_parts(parts)


def gemv_bound(w, q, gp=None):
    gp = gp or w.groups
    n = gp + w.groups // gp + 3
    acc, gs = np.abs(group_dots(w.codes, q, w.group)), np.abs(group_sums(q, w.group))
    mass = (np.abs(w.s.astype(F64))[:, :, None] * (acc + np.abs(w.o.astype(F64))[:, :, None] * gs)).sum(1)
    return n * ULP / (1 - n * ULP) * mass


def pack_w4(w):
    rows, cols = w.shape
    if rows % 32 or cols % 256 or w.group != 256:
        raise ValueError("the device layout wants rows in 32s, columns in 256s and groups of 256")
    c = w.codes.astype(np.uint32).reshape(rows // 32, 32, cols // 32, 4, 4, 2)
    shift = np.arange(4, dtype=np.uint32)[:, None] * 8 + np.arange(2, dtype=np.uint32)[None] * 4
    words = (c << shift).sum((4, 5), dtype=np.uint32).transpose(2, 0, 1, 3).reshape(-1, 4)
    so = np.stack([w.s, w.o], -1).reshape(rows // 32, 32, cols // 256, 2).transpose(0, 2, 1, 3).reshape(-1, 2)
    return words, so


def unpack_w4(words, so, rows, cols):
    w = words.reshape(cols // 32, rows // 32, 32, 4).transpose(1, 2, 0, 3)[..., None, None]
    shift = np.arange(4, dtype=np.uint32)[:, None] * 8 + np.arange(2, dtype=np.uint32)[None] * 4
    codes = ((w >> shift) & 15).astype(np.uint8).reshape(rows, cols)
    e = so.reshape(rows // 32, cols // 256, 32, 2).transpose(0, 2, 1, 3).reshape(rows, cols // 256, 2)
    return Quant(codes, e[..., 0], e[..., 1], 256, 4)


def pack_x(q):
    cols, b = q.shape
    u = (q.astype(np.int64) & 255).astype(np.uint32).reshape(cols // 32, 4, 4, 2, b)
    shift = np.arange(4, dtype=np.uint32)[:, None, None] * 8
    return (u << shift).sum(2, dtype=np.uint32).reshape(cols // 4, b), group_sums(q, 256).astype(F32)


def gemv_packed(words, so, x, gs, rows, cols, gp, contract=True):
    blocks, groups = rows // 32, cols // 256
    w = words.reshape(cols // 32, rows, 4)
    parts = []
    for p in range(groups // gp):
        y = np.zeros((rows, x.shape[1]), F32)
        for g in range(p * gp, (p + 1) * gp):
            acc = np.zeros((rows, x.shape[1]), np.int64)
            for st in range(g * 8, g * 8 + 8):
                for d in range(4):
                    acc += dot4((w[st, :, d] & 0x0F0F0F0F)[:, None], x[st * 8 + 2 * d][None])
                    acc += dot4(((w[st, :, d] >> 4) & 0x0F0F0F0F)[:, None], x[st * 8 + 2 * d + 1][None])
            e = so.reshape(blocks, groups, 32, 2)[:, g].reshape(rows, 2).astype(F32)
            y = _accumulate(y, e[:, :1], e[:, 1:], acc, gs[g], contract)
        parts.append(y)
    return _sum_parts(parts)


def silu(v):
    with np.errstate(over="ignore"):
        return v / (1 + np.exp(-v))


def swiglu(gate, up):
    return silu(gate) * up


def ffn(x, f, d, scaled=True):
    q, s = quantize_act(x)
    h = gemv_f32(f, q) * (s if scaled else F32(1))
    half = h.shape[0] // 2
    q2, s2 = quantize_act(swiglu(h[:half], h[half:]))
    return gemv_f32(d, q2) * s2


def softmax(x, axis=-1):
    x = np.asarray(x, F64)
    x = np.exp(x - x.max(axis, keepdims=True))
    return x / x.sum(axis, keepdims=True)


def fexp(x):
    x = np.asarray(x, F32)
    t = np.maximum(x, F32(-100)) * F32(1.44269504)
    fl = np.floor(t)
    f = t - fl
    p = np.full(x.shape, 1.8775767e-3, F32)
    for c in (8.9893397e-3, 5.5826318e-2, 2.4015361e-1, 6.9315308e-1, 9.9999994e-1):
        p = fma32(p, f, F32(c))
    return np.where(x < -87, F32(0), np.ldexp(p, np.minimum(fl, 127).astype(np.int32)))


def attention_exact(q, k, v):
    q, k, v = (np.asarray(a, F32).astype(F64) for a in (q, k, v))
    x = q @ k.T / math.sqrt(q.shape[1])
    w = softmax(x)
    return {"score": x, "weight": w, "out": w @ v}


def quantize_k(k, bits=8, sub=32):
    g = _grouped(k, sub)
    if bits == 8:
        s = (np.maximum(np.abs(g).max(2), 1e-20) / 127).astype(F32)
        return Quant(np.clip(np.rint(g / s[:, :, None]), -127, 127).astype(np.int8).reshape(np.shape(k)), s, np.zeros_like(s), sub, 8)
    return quantize_w4(k, sub)


def attention_int(q, k, v, kbits=8, ebits=7, chunk=CHUNK, exp=fexp):
    q, k, v = (np.asarray(a, F32) for a in (q, k, v))
    if kbits == 4:
        v = quantize_w4(v, 32).dense().astype(F32)
    n, dim = k.shape
    sq = np.maximum(np.abs(q).max(1), F32(1e-20)) / F32(127)
    q8 = quant8(q.T, sq)
    kq = quantize_k(k, kbits)
    acc, gs = group_dots(kq.codes, q8, kq.group), group_sums(q8, kq.group)
    s, o = kq.s.astype(F32), kq.o.astype(F32)
    t = np.zeros((n, q.shape[0]), F32)
    for g in range(kq.groups):
        t = fma32(s[:, g, None], fma32(o[:, g, None], gs[g].astype(F32), acc[:, g].astype(F32)), t)
    vm = np.maximum(np.abs(v).max(1), F32(1e-20))
    v8 = np.rint(v / vm[:, None] * F32(127)).astype(np.int64)
    cq = sq * F32(1 / math.sqrt(dim))
    x = fma32(cq, t, np.log(vm)[:, None])
    if float(x.max()) > 80:
        raise ValueError(f"a score of {float(x.max()):.0f} takes this kernel's fp32 exp past its range")
    levels = 2 ** ebits - 1
    unit = F32({7: 128 / (16383 * 127), 14: 1 / (16383 * 127)}[ebits])
    out = np.zeros((q.shape[0], dim), F32)
    z = np.zeros(q.shape[0], F32)
    weight = np.zeros((q.shape[0], n), F64)
    for c in range(0, n, chunk):
        at = slice(c, min(c + chunk, n))
        m = x[at].max(0)
        e = np.rint(exp(x[at] - m) * F32(levels)).astype(np.int64)
        mc = exp(m) * unit
        out = fma32(mc[:, None], (e.T @ v8[at]).astype(F32), out)
        z = fma32(mc, (e * (F32(127) / vm[at])[:, None]).sum(0).astype(F32), z)
        weight[:, at] = (e * (127 / vm[at].astype(F64))[:, None]).T * mc[:, None].astype(F64)
    return {"score": (cq * t).T.astype(F64), "weight": weight / weight.sum(1, keepdims=True), "out": (out / z[:, None]).astype(F64)}


def attention_report(q, k, v, head, resid, kbits=8, ebits=7):
    ref, new = attention_exact(q, k, v), attention_int(q, k, v, kbits, ebits)
    err = np.abs(new["score"] - ref["score"])
    live = new["weight"] > 0
    ratio = np.where(live, new["weight"] / np.where(live, ref["weight"], 1), 1)
    row = {"slots": len(k), "k_bits": kbits, "e_bits": ebits,
           "score_err_max": float(err.max()), "score_err_mean": float(err.mean()),
           "weight_kl": float((new["weight"] * np.log(ratio)).sum(1).mean()),
           "dropped": float(np.where(live, 0, ref["weight"]).sum(1).mean()),
           "out_rel": float(np.linalg.norm(new["out"] - ref["out"]) / np.linalg.norm(ref["out"]))}
    return row | compare_logits((resid + ref["out"]) @ head.T, (resid + new["out"]) @ head.T)


def make_attention(rng, slots, dim=128, queries=32, sharp=0.4, vocab=4096):
    k = rng.normal(size=(slots, dim))
    v = rng.normal(size=(slots, dim)) * rng.lognormal(0, 0.5, (slots, 1))
    q = rng.normal(size=(queries, dim)) + sharp * k[rng.integers(0, slots, queries)]
    head = rng.normal(size=(vocab, dim)) * (4 / math.sqrt(2 * dim))
    return tuple(a.astype(F32) for a in (q, k, v)) + (head, rng.normal(size=(queries, dim)))


def attention_sweep(slots=(256, 2048, 8192), kbits=(8, 4), ebits=(7, 14), seed=0):
    rows = []
    for n in slots:
        q, k, v, head, resid = make_attention(np.random.default_rng([seed, n]), n)
        rows += [attention_report(q, k, v, head, resid, kb, eb) for kb in kbits for eb in ebits]
    return rows


def delta_inputs(q, k, a, b, a_log, dt_bias):
    q, k = (np.asarray(x, F64) / np.sqrt((np.asarray(x, F64) ** 2).sum(-1, keepdims=True) + 1e-6) for x in (q, k))
    decay = np.exp(-np.exp(a_log) * np.logaddexp(0, np.asarray(a, F64) + dt_bias))
    return q / math.sqrt(q.shape[-1]), k, 1 / (1 + np.exp(-np.asarray(b, F64))), decay


def recurrence_step(state, q, k, v, beta, decay, rule="delta"):
    state = state * decay[:, None, None]
    d = v if rule == "linear" else v - np.einsum("hij,hi->hj", state, k)
    state = state + k[:, :, None] * (d * beta[:, None])[:, None, :]
    return state, np.einsum("hij,hi->hj", state, q)


def recurrence_scan(state, q, k, v, beta, decay, rule="delta", dtype=F64):
    state, q, k, v, beta, decay = (np.asarray(x, dtype) for x in (state, q, k, v, beta, decay))
    out = []
    for t in range(len(q)):
        state, o = recurrence_step(state, q[t], k[t], v[t], beta[t], decay[t], rule)
        out.append(o)
    return state, np.stack(out)


def recurrence_solve(state, q, k, v, beta, decay, rule="delta"):
    n, heads = decay.shape
    total = np.cumsum(np.log(decay), 0)
    final, out = np.empty_like(state, F64), np.empty((n, heads, v.shape[2]))
    for h in range(heads):
        fade = np.tril(np.exp(total[:, None, h] - total[None, :, h]))
        start = np.exp(total[:, h])[:, None]
        rhs = beta[:, h, None] * (v[:, h] - (0 if rule == "linear" else start * (k[:, h] @ state[h])))
        lower = np.eye(n) + (0 if rule == "linear" else beta[:, h, None] * np.tril(fade * (k[:, h] @ k[:, h].T), -1))
        d = np.linalg.solve(lower, rhs)
        out[:, h] = start * (q[:, h] @ state[h]) + (fade * (q[:, h] @ k[:, h].T)) @ d
        final[h] = start[-1] * state[h] + (fade[-1][:, None] * k[:, h]).T @ d
    return final, out


def recurrence_log(state, q, k, v, beta, decay, fold=24):
    state = np.array(state, F64)
    fade, ks, ds, ws, out = np.ones(state.shape[0]), [], [], [], []
    for t in range(len(q)):
        fade = fade * decay[t]
        ws = [w * decay[t] for w in ws]
        read = lambda x: fade[:, None] * np.einsum("hij,hi->hj", state, x) + sum(
            ((w * (x * kj).sum(1))[:, None] * dj for w, kj, dj in zip(ws, ks, ds)), np.zeros_like(v[t]))
        d = (v[t] - read(k[t])) * beta[t][:, None]
        ks.append(k[t])
        ds.append(d)
        ws.append(np.ones(state.shape[0]))
        out.append(read(q[t]))
        if len(ks) == fold or t == len(q) - 1:
            state = fade[:, None, None] * state + sum(w[:, None, None] * kj[:, :, None] * dj[:, None] for w, kj, dj in zip(ws, ks, ds))
            fade, ks, ds, ws = np.ones(state.shape[0]), [], [], []
    return state, np.stack(out)


def route(logits, k):
    logits = np.asarray(logits, F64)
    order = np.argsort(-logits, axis=-1, kind="stable")[..., :k]
    top = np.take_along_axis(softmax(logits), order, -1)
    return order, top / np.maximum(top.sum(-1, keepdims=True), ROUTER_FLOOR)


def route_by_scan(logits, k):
    picks, weights = [], []
    for row in np.asarray(logits, F64):
        left, got = list(range(len(row))), []
        for _ in range(k):
            best = left[0]
            for i in left:
                if row[i] > row[best]:
                    best = i
            left.remove(best)
            got.append(best)
        e = [math.exp(row[i] - row[got[0]]) for i in got]
        picks.append(got)
        weights.append([x / math.fsum(e) for x in e])
    return np.array(picks), np.array(weights)


def split_planes(w4):
    if w4.bits != 4:
        raise ValueError("the 2+2 split is of 4-bit codes")
    return w4.codes >> 2, w4.codes & 3


def join_planes(a, b):
    return (a << 2 | b).astype(np.uint8)


def plane_levels(codes, scale, book):
    codes, book = np.asarray(codes), np.asarray(book)
    energy = np.broadcast_to(np.asarray(scale, F64) ** 2, codes.shape)
    out = []
    for c in range(4):
        hit = energy * (codes >> 2 == c)
        out.append(int(np.rint((hit * book[codes]).sum() / hit.sum())) if hit.sum() > 0 else int((book[4 * c] + book[4 * c + 3]) / 2))
    return out


def plane_tables(book, level):
    both = np.asarray(book, np.int64)
    first = np.repeat(np.asarray(level, np.int64), 4)
    rest = both - first
    if np.abs(rest).max() > 127:
        raise ValueError("a residual does not fit a signed byte")
    return first, rest, both


def dense_a(w4):
    unit, book = BOOKS["q4_k"]
    s, o = (np.repeat(x.astype(F64), w4.group, 1) for x in (w4.s, w4.o))
    first, _, _ = plane_tables(book, plane_levels(w4.codes, s, book))
    return (first[w4.codes] / unit + o) * s


def snr_db(ref, new):
    noise = float(((np.asarray(new, F64) - ref) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((np.asarray(ref, F64) ** 2).sum()) / noise)


def make_moe(rng, experts=64, dim=256, hidden=256, group=128):
    out = {"float": [], "ab": [], "a": []}
    for _ in range(experts):
        mats = [rng.normal(size=s) / math.sqrt(dim) for s in ((2 * hidden, dim), (dim, hidden))]
        q4 = [quantize_w4(m, group) for m in mats]
        out["float"].append(mats)
        out["ab"].append([Quant(join_planes(*split_planes(q)), q.s, q.o, q.group, 4).dense() for q in q4])
        out["a"].append([dense_a(q) for q in q4])
    return out


def expert_outputs(moe, x):
    out = {}
    for name, experts in moe.items():
        rows = []
        for up, down in experts:
            h = up @ x
            rows.append(down @ swiglu(h[:len(h) // 2], h[len(h) // 2:]))
        out[name] = np.stack(rows)
    return out


def mix(order, weight, outs, b_top=0):
    take = np.arange(order.shape[1]) < b_top
    t = np.arange(order.shape[0])[:, None]
    y = np.where(take[None, :, None], outs["ab"].transpose(2, 0, 1)[t, order], outs["a"].transpose(2, 0, 1)[t, order])
    return (weight[:, :, None] * y).sum(1)


def plane_sweep(sharp=(0, 0.5, 1, 2, 4, 8), experts=64, k=8, tokens=48, vocab=2048, share=0.3, seed=0):
    rng = np.random.default_rng([seed, experts, k])
    moe = make_moe(rng, experts)
    dim = moe["float"][0][0].shape[1]
    x = rng.normal(size=(dim, tokens))
    outs = expert_outputs(moe, x)
    base = rng.normal(size=(tokens, experts))
    head = rng.normal(size=(vocab, dim))
    resid = rng.normal(size=(tokens, dim))
    noise = outs["a"] - outs["ab"]
    gain = share * np.linalg.norm(resid) / np.linalg.norm(mix(*route(base, k), outs, k))
    logits = lambda y: (resid + gain * y) @ head.T * (4 / math.sqrt(dim))
    rows = []
    for s in sharp:
        order, w = route(base * s, k)
        ab, a = mix(order, w, outs, k), mix(order, w, outs, 0)
        t = np.arange(tokens)[:, None]
        fl = (w[:, :, None] * outs["float"].transpose(2, 0, 1)[t, order]).sum(1)
        whole, ref = compare_logits(logits(ab), logits(a)), logits(ab)
        need = next((m for m in range(k + 1) if compare_logits(ref, logits(mix(order, w, outs, m)))["kl_mean"] <= GATE["kl"]), k)
        law = ((w ** 2)[:, :, None] * (noise.transpose(2, 0, 1)[t, order] ** 2)).sum()
        rows.append({"sharp": s, "top_weight": float(w[:, 0].mean()), "effective": float((1 / (w ** 2).sum(1)).mean()),
                     "snr_a_db": snr_db(ab, a), "snr_ab_db": snr_db(ab, mix(order, w, outs, k)), "snr_q4_db": snr_db(fl, ab),
                     "noise_over_law": float(((a - ab) ** 2).sum() / law), "kl_a": whole["kl_mean"], "kl_a_max": whole["kl_max"],
                     "top1_a": whole["top1"], "kl_ab": compare_logits(ref, logits(mix(order, w, outs, k)))["kl_mean"], "b_needed": need})
    return rows


def log_softmax(x):
    x = np.asarray(x, F64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def soft_cap(x, cap=GLIMMER_CAP):
    return np.tanh(np.asarray(x, F64) * cap[0] / cap[1]) * cap[1]


def kl_rows(ref, new):
    p, q = log_softmax(ref), log_softmax(new)
    return np.maximum((np.exp(p) * (p - q)).sum(-1), 0)


def compare_logits(ref, new, cap=None, step=32, rows=False):
    if ref.shape != new.shape or ref.ndim != 2 or not len(ref):
        raise ValueError(f"logits of shape {ref.shape} against {new.shape}")
    kl, same, worst, total = [], 0, 0.0, 0.0
    for i in range(0, len(ref), step):
        a, b = np.asarray(ref[i:i + step], F64), np.asarray(new[i:i + step], F64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"a logit that is not a number at positions {i} to {i + len(a) - 1}")
        if (np.ptp(a, 1) == 0).any() or (np.ptp(b, 1) == 0).any():
            raise ValueError(f"a position whose logits are all equal, between {i} and {i + len(a) - 1}")
        if cap:
            a, b = soft_cap(a, cap), soft_cap(b, cap)
        kl.append(kl_rows(a, b))
        same += int((a.argmax(-1) == b.argmax(-1)).sum())
        gap = np.abs(a - b)
        worst, total = max(worst, float(gap.max())), total + float(gap.sum())
    kl = np.concatenate(kl)
    out = {"positions": len(kl), "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)), "kl_p90": float(np.percentile(kl, 90)),
           "kl_max": float(kl.max()), "top1": same / len(kl), "logit_err_max": worst, "logit_err_mean": total / ref.size}
    return out | {"kl_rows": kl} if rows else out


def kl_from_top(ref, new):
    both = [t for t in ref if t in new]
    p, q = (np.exp(np.array([d[t] for t in both], F64)) for d in (ref, new))
    rest_p, rest_q = max(1 - p.sum(), 0.0), max(1 - q.sum(), 1e-12)
    tail = rest_p * math.log(rest_p / rest_q) if rest_p > 1e-12 else 0.0
    return max(float((p * np.log(p / q)).sum()) + tail, 0.0)


def paired_interval(old, new, draws=10000, seed=0):
    d = np.asarray(new, F64) - np.asarray(old, F64)
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(draws // 500)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi)}


def load_logits(path, vocab):
    path = pathlib.Path(path)
    if path.suffix == ".npy":
        a = np.load(path, mmap_mode="r")
    else:
        if path.stat().st_size % (4 * vocab):
            raise ValueError(f"{path.name} is not whole rows of {vocab} fp32 logits")
        a = np.memmap(path, F32, "r").reshape(-1, vocab)
    if a.ndim != 2 or a.shape[1] != vocab or not len(a):
        raise ValueError(f"{path.name} holds {a.shape}, not rows of {vocab}")
    return a


def passes(row, gate=GATE):
    return bool(row["kl_mean"] <= gate["kl"] and row["top1"] >= gate["top1"])


def _rel(a, b):
    return float(np.abs(np.asarray(a, F64) - b).max() / max(np.abs(b).max(), 1e-300))


def check_rows(seed=0):
    rng = np.random.default_rng(seed)
    rows = []

    def row(name, against, error, limit):
        rows.append({"primitive": name, "against": against, "error": float(error), "limit": float(limit), "ok": bool(error <= limit)})

    w, x = rng.normal(size=(64, 1024)) * 0.02, rng.normal(size=(1024, 16)).astype(F32)
    q, _ = quantize_act(x)
    w4, w8 = quantize_w4(w), quantize_w8(w)
    exact = gemv_exact(w4, q)
    row("Q4 GEMM, exact", "dequantized weights x activations", _rel(exact, w4.dense() @ q.astype(F64)), 1e-13)
    row("Q4 GEMM, fp32", "its rounding bound", (np.abs(gemv_f32(w4, q, 2) - exact) / gemv_bound(w4, q, 2)).max(), 1)
    row("Q4 GEMM, packed words", "the plain form, bit for bit", np.abs(gemv_packed(*pack_w4(w4), *pack_x(q), 64, 1024, 2) - gemv_f32(w4, q, 2)).max(), 0)
    row("Q4 layout", "unpack(pack(w))", int((unpack_w4(*pack_w4(w4), 64, 1024).codes != w4.codes).sum()), 0)
    row("int8 GEMM, exact", "dequantized weights x activations", _rel(gemv_exact(w8, q), w8.dense() @ q.astype(F64)), 1e-13)
    row("int8 GEMM, fp32", "its rounding bound", (np.abs(gemv_f32(w8, q) - gemv_exact(w8, q)) / gemv_bound(w8, q)).max(), 1)
    span = np.linspace(-86, 0, 20001, dtype=F32)
    off = np.abs(fexp(span) / np.exp(span.astype(F64)) - 1)
    row("engine exp", "exp in fp64, over its argument rounding", (off / (2.5e-7 + 7.5e-8 * np.abs(span))).max(), 1)
    a = make_attention(rng, 512)
    wide, narrow = (attention_report(*a, kbits=8, ebits=b) for b in (14, 7))
    row("integer attention, 14-bit", "exact attention, output", wide["out_rel"], 0.02)
    row("integer attention, 7-bit", "exact attention, output", narrow["out_rel"], 0.03)
    heads, hk, hv, n = 4, 16, 32, 40
    d = delta_inputs(rng.normal(size=(n, heads, hk)), rng.normal(size=(n, heads, hk)), rng.normal(size=(n, heads)), rng.normal(size=(n, heads)), rng.normal(size=heads) * 0.3, -2.0)
    v, s0 = rng.normal(size=(n, heads, hv)), rng.normal(size=(heads, hk, hv))
    args = (s0, d[0], d[1], v, d[2], d[3])
    state, out = recurrence_scan(*args)
    row("DeltaNet step", "triangular solve", max(_rel(state, recurrence_solve(*args)[0]), _rel(out, recurrence_solve(*args)[1])), 1e-11)
    row("DeltaNet step", "log of deltas, folded every 24", max(_rel(state, recurrence_log(*args)[0]), _rel(out, recurrence_log(*args)[1])), 1e-11)
    row("DeltaNet step, fp32", "the same in fp64", _rel(recurrence_scan(*args, dtype=F32)[1], out), 1e-5)
    lin = recurrence_scan(*args, rule="linear")
    row("linear recurrence step", "closed form", max(_rel(lin[i], recurrence_solve(*args, rule="linear")[i]) for i in (0, 1)), 1e-11)
    logits = np.round(rng.normal(size=(32, 256)) * 3, 1)
    (o1, w1), (o2, w2) = route(logits, 8), route_by_scan(logits, 8)
    row("top-8 router", "one-by-one scan with ties", int((o1 != o2).sum()) + np.abs(w1 - w2).max(), 1e-12)
    row("2+2 planes", "A+B rejoined against the 4-bit codes", int((join_planes(*split_planes(w4)) != w4.codes).sum()), 0)
    for name, (_, book) in BOOKS.items():
        codes = rng.integers(0, 16, (32, 128))
        first, rest, both = plane_tables(book, plane_levels(codes, 1.0, book))
        split = group_dots(first[codes], q[:128], 32) + group_dots(rest[codes], q[:128], 32)
        row(f"2+2 planes, {name}", "integer dot A + dot B against dot AB", np.abs(split - group_dots(both[codes], q[:128], 32)).max(), 0)
    ref = rng.normal(size=(64, 4096)) * 3
    nudge = rng.normal(size=ref.shape) * 1e-3
    p = softmax(ref)
    half = 0.5 * ((p * nudge ** 2).sum(1) - (p * nudge).sum(1) ** 2)
    row("KL", "half the variance of a small nudge", np.abs(kl_rows(ref, ref + nudge) / half - 1).max(), 0.01)
    return rows


def table(rows, cols=None):
    cols = cols or list(rows[0])
    show = lambda v: v if isinstance(v, str) else str(v) if isinstance(v, (bool, int)) else f"{v:.4g}"
    body = [[show(r[c]) for c in cols] for r in rows]
    wide = [max(len(c), *(len(b[i]) for b in body)) for i, c in enumerate(cols)]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, wide)) + " |"
    return "\n".join([line(cols), "|" + "|".join("-" * (w + 2) for w in wide) + "|"] + [line(b) for b in body])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("attention")
    p.add_argument("--slots", type=int, nargs="+", default=[256, 2048, 8192])
    p = sub.add_parser("planes")
    p.add_argument("--sharp", type=float, nargs="+", default=[0, 0.5, 1, 2, 4, 8])
    p.add_argument("--experts", type=int, default=64)
    p.add_argument("--top", type=int, default=8)
    p = sub.add_parser("kl")
    p.add_argument("ref")
    p.add_argument("new")
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--cap", action="store_true", help="apply Glimmer's tanh cap to raw logits first")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        rows = check_rows()
        print(table(rows))
        return 0 if all(r["ok"] for r in rows) else 1
    if a.cmd == "attention":
        print(table(attention_sweep(a.slots)))
        return 0
    if a.cmd == "planes":
        print(table(plane_sweep(a.sharp, a.experts, a.top)))
        return 0
    row = compare_logits(load_logits(a.ref, a.vocab), load_logits(a.new, a.vocab), GLIMMER_CAP if a.cap else None)
    print(json.dumps(row | {"gate": GATE, "passes": passes(row)}))
    return 0 if passes(row) else 1


if __name__ == "__main__":
    sys.exit(main())
