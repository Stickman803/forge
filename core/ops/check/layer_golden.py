import math
import pathlib
import subprocess
import sys

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "bench"))
import golden as G

F64 = np.float64
H = F = 256
B, NE, K = 4, 32, 3
QH, HD = 8, 128
A, QKV = QH * HD, (QH + 2) * HD
VH, KH, S = 4, 2, 64
ROW, DA = (2 * KH + VH) * S, VH * S
THETA, SHARP = 500000.0, 3.87
BLOCK = {T.Q5_K: (176, 256), T.Q8_0: (34, 32), T.IQ4_XS: (136, 256), T.Q4_K: (144, 256)}
HEAD = {T.IQ4_XS: (8, 16), T.Q4_K: (16, 32)}
STEP = {T.Q5_K: (1.5e-4, 2.5e-3), T.Q8_0: (1.6e-3,), T.IQ4_XS: (6e-5,), T.Q4_K: (3e-4, 2.5e-3)}
SEEDS = 5
SHARP_LIMIT = {"attn": 2e-6, "mixer": 1e-3, "weight": 2e-6, "state": 1e-3, "partial": 2e-6, "out": 2e-6, "pick": 0}
WIDE_LIMIT = {"attn": 0.08, "mixer": 0.03, "weight": 0.03, "state": 0.02, "partial": 0.06, "out": 0.05, "pick": 2}
ONE_STEP = 0.02
RESULT = 4 * (B * (A + H) + 2 * (B * DA + 2 * B * K + VH * S * S + 2 * B * H))


class Fixture:
    def __init__(self):
        self.parts, self.at, self.size = [], {}, 0

    def put(self, name, *arrays):
        for i, a in enumerate(arrays):
            data = np.ascontiguousarray(a).tobytes()
            self.at[name + ("" if i == 0 else " scales")] = (self.size, len(data))
            self.parts.append(data)
            self.size += len(data)
        return arrays[0]

    def bytes(self):
        return b"".join(self.parts)


def blocks(rng, kind, rows, cols):
    size, weights = BLOCK[kind]
    raw = rng.integers(0, 256, (rows * cols // weights, size), np.uint8)
    for i, step in enumerate(STEP[kind]):
        raw[:, 2 * i:2 * i + 2] = (step * rng.uniform(0.7, 1.3, len(raw))).astype("<f2")[:, None].view(np.uint8)
    raw = raw.reshape(rows, -1)
    return raw, dequantize(raw, kind).astype(F64)


def planes(raw, kind):
    head, run = HEAD[kind]
    raw = raw.reshape(-1, BLOCK[kind][0])
    pairs = raw[:, head:].reshape(-1, run)
    codes = np.stack([pairs & 15, pairs >> 4], 1).reshape(-1, 4, 32)
    fold = lambda p: (p[:, 0] | p[:, 1] << 2 | p[:, 2] << 4 | p[:, 3] << 6).ravel()
    return fold(codes >> 2), fold(codes & 3), raw[:, :head].ravel()


def expert(rng):
    up, wu = blocks(rng, T.IQ4_XS, 2 * F, H)
    down, wd = blocks(rng, T.Q4_K, H, F)
    (ua, ub, ux), (da, db, dx) = planes(up, T.IQ4_XS), planes(down, T.Q4_K)
    pad = lambda x: np.concatenate([x, np.zeros(-len(x) % 256, np.uint8)])
    return np.concatenate([ua, da, pad(ux), pad(dx), np.zeros(256, np.uint8)]), np.concatenate([ub, db]), wu, wd


def fixture(seed):
    rng = np.random.default_rng(seed)
    io, g, q = Fixture(), {}, {}
    gain = lambda n: rng.uniform(0.6, 1.4, n).astype(np.float32)
    for name, rows, cols in (("qkv", QKV, H), ("o", H, A), ("gate_up", 2 * F, H), ("down", H, F)):
        w = G.quantize_w4(rng.normal(size=(rows, cols)) / math.sqrt(cols))
        io.put("glimmer " + name, *G.pack_w4(w))
        g[name] = w.dense()
    for name, n in (("pre", H), ("gq", HD), ("gk", HD), ("ffn", H), ("post_attn", H), ("post_ffn", H)):
        g[name] = io.put("glimmer " + name, gain(n)).astype(F64)
    g["x"] = io.put("glimmer input", rng.normal(size=(B, H)).astype(np.float32)).astype(F64)
    taps = 0.3 * rng.normal(size=(ROW, 4)) + np.array([0, 0, 0, 1])
    for name, a in (("pre", gain(H)), ("ffn", gain(H)), ("ab", rng.normal(size=(2 * VH, H)) / 16), ("taps", taps), ("dt", rng.normal(size=VH)),
                    ("rate", -rng.uniform(0.02, 0.12, VH)), ("gamma", gain(S)), ("shared_gate", rng.normal(size=H) / 16)):
        q[name] = io.put("qwen " + name, a.astype(np.float32)).astype(F64)
    for name, kind, rows, cols in (("qkv", T.Q5_K, ROW, H), ("z", T.Q5_K, DA, H), ("o", T.Q5_K, H, DA), ("router", T.Q8_0, NE, H),
                                   ("shared_up", T.Q5_K, 2 * F, H), ("shared_down", T.Q5_K, H, F)):
        raw, q[name] = blocks(rng, kind, rows, cols)
        io.put("qwen " + name, raw)
    made = [expert(rng) for _ in range(NE)]
    io.put("qwen planes A", np.stack([m[0] for m in made]))
    io.put("qwen planes B", np.stack([m[1] for m in made]))
    q["experts"] = [m[2:] for m in made]
    q["x"] = [io.put(f"qwen input {i}", rng.normal(size=(B, H)).astype(np.float32)).astype(F64) for i in range(2)]
    return io, g, q


def int8(x):
    q, s = G.quantize_act(np.asarray(x).T)
    return q.T.astype(F64) * s[:, None].astype(F64)


def rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def swiglu(x, up, down, act):
    h = x @ up.T
    return act(silu(h[..., :F]) * h[..., F:]) @ down.T


def rope(x):
    turn = np.arange(B)[:, None] * THETA ** (-2 * np.arange(HD // 2) / HD)
    c, s = (f(turn).reshape((B,) + (1,) * (x.ndim - 2) + (-1,)) for f in (np.cos, np.sin))
    a, b = x[..., :HD // 2], x[..., HD // 2:]
    return np.concatenate([a * c - b * s, a * s + b * c], -1)


def attention(q, k, v, rounded):
    if not rounded:
        return np.stack([np.concatenate([G.attention_exact(q[b, h:h + 1] * SHARP, k[:b + 1], v[:b + 1])["out"][0] for h in range(QH)]) for b in range(B)])
    qi, ki, vi = int8(q.reshape(-1, HD)).reshape(q.shape), int8(k), int8(v)
    size = np.abs(v).max(1)
    out = np.empty((B, A))
    for b in range(B):
        for h in range(QH):
            x = ki[:b + 1] @ qi[b, h] * SHARP / math.sqrt(HD) + np.log(size[:b + 1])
            e = np.rint(127 * np.exp(x - x.max())) / size[:b + 1]
            out[b, h * HD:(h + 1) * HD] = e @ vi[:b + 1] / e.sum()
    return out


def glimmer(w, rounded=True):
    act = int8 if rounded else (lambda x: x)
    x = w["x"]
    raw = act(rms(x, 1e-5) * w["pre"]) @ w["qkv"].T
    q, k, v = raw[:, :A].reshape(B, QH, HD), raw[:, A:A + HD], raw[:, A + HD:]
    y = attention(rope(rms(q, 1e-5) * w["gq"]), rope(rms(k, 1e-5) * w["gk"]), v, rounded)
    x = x + rms(act(y) @ w["o"].T, 1e-8) * w["post_attn"]
    x = x + rms(swiglu(act(rms(x, 1e-5) * w["ffn"]), w["gate_up"], w["down"], act), 1e-8) * w["post_ffn"]
    return {"glimmer attn": y, "glimmer out": x}


def qwen(w, rounded=True, mixers=None):
    act = int8 if rounded else (lambda x: x)
    state, past, got = np.zeros((VH, S, S)), np.zeros((3, ROW)), {}
    heads = np.arange(VH) // (VH // KH)
    for step, x in enumerate(w["x"]):
        h = rms(x, 1e-6) * w["pre"]
        hq = act(h)
        raw = np.concatenate([past, hq @ w["qkv"].T])
        past = raw[-3:]
        c = silu(sum(raw[i:i + B] * w["taps"][:, i] for i in range(4))).reshape(B, -1, S)
        a, b = np.split(h @ w["ab"].T, 2, 1)
        q, k, beta, decay = G.delta_inputs(c[:, heads], c[:, KH + heads], a, b, np.log(-w["rate"]), w["dt"])
        state, y = G.recurrence_scan(state, q, k, c[:, 2 * KH:], beta, decay)
        y = (rms(y, 1e-6) * w["gamma"]).reshape(B, DA) * sigmoid(hq @ w["z"].T)
        x = x + act(y if mixers is None else mixers[step]) @ w["o"].T
        h = rms(x, 1e-6) * w["ffn"]
        hq = act(h)
        pick, weight = G.route(hq @ w["router"].T, K)
        part = np.stack([sum(weight[t, i] * swiglu(hq[t:t + 1], *w["experts"][pick[t, i]], act)[0] for i in range(K)) for t in range(B)])
        x = x + part + sigmoid(h @ w["shared_gate"])[:, None] * swiglu(hq, w["shared_up"], w["shared_down"], act)
        for name, value in (("mixer", y), ("pick", pick), ("weight", weight), ("state", state.transpose(0, 2, 1)), ("partial", part), ("out", x)):
            got[f"qwen {step} {name}"] = value
    return got


def run(exe, data):
    src, dst = exe.with_name("layer_fixture.bin"), exe.with_name("layer_result.bin")
    src.write_bytes(data)
    dst.unlink(missing_ok=True)
    done = subprocess.run([str(exe), str(src), str(dst)], capture_output=True, text=True, timeout=600)
    out = dst.read_bytes() if dst.exists() else b""
    src.unlink()
    dst.unlink(missing_ok=True)
    return done, out


def mixers(data):
    if len(data) != RESULT:
        return None
    step = 4 * (B * DA + 2 * B * K + VH * S * S + 2 * B * H)
    return [np.frombuffer(data, np.float32, B * DA, 4 * B * (A + H) + i * step).reshape(B, DA).astype(F64) for i in range(2)]


def errors(data, want):
    if len(data) != RESULT:
        return {name: math.inf for name in want}
    out, at = {}, 0
    for name, v in want.items():
        kind = name.split()[-1]
        got = np.frombuffer(data, np.uint32 if kind == "pick" else np.float32, v.size, at).reshape(v.shape)
        at += 4 * v.size
        err = float((got != v).sum() if kind == "pick" else np.abs(got - v).max() / np.abs(v).max())
        out[name] = err if math.isfinite(err) else math.inf
    return out


def limit(name, table):
    return table[name.split()[-1]]


def caught(data, g, q):
    got = errors(data, glimmer(g) | qwen(q, mixers=mixers(data)))
    return [name for name, err in got.items() if not err <= limit(name, SHARP_LIMIT)]


FLOATS = {"pre", "ffn", "gq", "gk", "post_attn", "post_ffn", "ab", "taps", "dt", "rate", "gamma", "shared_gate", "0", "1", "input"}


def spoil(data, at, size, name, picked):
    data = bytearray(data)
    if name.startswith("qwen planes"):
        at, size = at + picked * (size // NE), 2 * F * H // 4
    if name == "qwen router":
        at, size = at + picked * (size // NE), size // NE
    if name.split()[-1] in FLOATS:
        v = np.frombuffer(bytes(data[at:at + size]), np.float32)
        i = int(np.abs(v).argmax())
        data[at + 4 * i:at + 4 * i + 4] = np.float32(v[i] * 1.25).tobytes()
    elif name.endswith("scales"):
        data[at + size // 2 + 1] ^= 0x04
    else:
        for i in range(8):
            data[at + size * i // 8 + 60 % (size // 8)] ^= 0x88
    return bytes(data)


def judge(exe):
    sharp, wide, clean, bad = {}, {}, None, []
    for seed in range(SEEDS):
        io, g, q = fixture(seed)
        done, got = run(exe, io.bytes())
        if done.returncode:
            print(done.stdout, done.stderr)
            return None, [f"layer_check exit {done.returncode} on seed {seed}"]
        if not seed:
            print(done.stdout, end="")
        for rows, ref in ((sharp, glimmer(g) | qwen(q, mixers=mixers(got))), (wide, glimmer(g, False) | qwen(q, False))):
            for name, err in errors(got, ref).items():
                rows.setdefault(name, []).append(err)
        if clean is None and not caught(got, g, q):
            clean = io, g, q, got
    for title, rows, table in (("fp64, same integers", sharp, SHARP_LIMIT), ("fp64, no int8 activations", wide, WIDE_LIMIT)):
        for name, errs in rows.items():
            mid, top = float(np.median(errs)), max(errs)
            ok = mid <= limit(name, table) and (rows is wide or top <= ONE_STEP)
            bad += [] if ok else [f"{name} against {title}"]
            print(f"{'ok  ' if ok else 'FAIL'} {name:<15} against {title:<26} median {mid:.3g} (limit {limit(name, table):.3g}), worst of {SEEDS} {top:.3g}")
    return clean, bad if clean or bad else ["no seed without an activation on a rounding edge"]


def main():
    exe = pathlib.Path(sys.argv[1]).resolve()
    clean, bad = judge(exe)
    if bad:
        print("GOLDEN FAILED:", ", ".join(bad))
        return 1
    io, g, q, got = clean
    flipped = bytearray(got)
    flipped[4 * (B * A + 7) + 1] ^= 0x01
    missed = [] if caught(bytes(flipped), g, q) else ["one flipped bit in the result"]
    data, picked = io.bytes(), int(qwen(q)["qwen 0 pick"][0, 0])
    for name, (at, size) in io.at.items():
        hit = caught(run(exe, spoil(data, at, size, name, picked))[1], g, q)
        print(f"{'ok  ' if hit else 'FAIL'} spoiled {name:<22} {'fails first at ' + hit[0] if hit else 'was not noticed'}")
        missed += [] if hit else [name]
    print("GOLDEN FAILED: not noticed: " + ", ".join(missed) if missed else f"GOLDEN OK, {len(io.at) + 1} of {len(io.at) + 1} corruptions fail")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
