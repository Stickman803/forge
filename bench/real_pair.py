"""All 52 Glimmer layers with the real weights on the two 6700 XTs, scored against reference/glimmer_ref.py.

  real_pair.py pack [--layers N]   write each card's share of the weights and the run's inputs (no card needed)
  real_pair.py lanes [--layers N]  the first N layers on the processor, against ref.py's residuals
  real_pair.py floor               ref.py against itself with exact sums: the KL that rounding alone makes
  real_pair.py run                 the whole model on the cards
  real_pair.py score --dir DIR     what that run is worth
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "mem"), str(HERE.parent)]
import golden
import loader
from forge_paths import HOME, MODELS, REFS, hip_env
from forge_paths import ROOT as REPO
from real_weights import MODEL, OPS, ROOT, packed, tensor

WORK = HOME / "full"
PACKS = MODELS / "forge"
B, H, F, V, LAYERS, HEADS = 16, 6656, 19968, 202048, 52, 2048
F_HUB, HEAD_HUB = 10752, 134144
NORMS = ("input", "post_attention", "pre_feedforward", "post_feedforward")
NAMES = ("ex", "klp")
KINDS = (("packed", "U8", 2), ("scale", "F16", 256), ("offset", "F16", 256))


def model():
    header = loader.inspect(MODEL)
    cfg = header.facts["text_config"]
    want = {"num_hidden_layers": LAYERS, "hidden_size": H, "intermediate_size": F, "vocab_size": V, "num_attention_heads": 32, "num_key_value_heads": 2,
            "head_dim": 128, "qk_scale_factor": 3.87, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "sliding_window": 2048,
            "output_multiplier": golden.GLIMMER_CAP[0], "final_logit_softcapping": golden.GLIMMER_CAP[1]}
    wrong = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    if wrong or any((l % 4 == 3) != (kind == "full_attention") or bool(cfg["layer_rope_theta"][l]) != (l % 4 != 3) for l, kind in enumerate(cfg["layer_types"])):
        raise ValueError(f"not the model this engine is written for: {wrong}")
    return header.tensors


def pieces(table, name, shape, rows=slice(None), cols=slice(None)):
    out = []
    for tail, kind, per in KINDS:
        cut = slice(None if cols.start is None else cols.start // per, None if cols.stop is None else cols.stop // per)
        out.append(tensor(table, f"{name}.weight_{tail}", kind, (shape[0], shape[1] // per))[rows, cut])
    return tuple(out)


def share(table, hub, layers=LAYERS):
    kv = 0 if hub else 1
    mine = slice(0, F_HUB) if hub else slice(F_HUB, F)
    q, k = slice(kv * HEADS, (kv + 1) * HEADS), slice(kv * 128, (kv + 1) * 128)
    for l in range(layers):
        at = f"{ROOT}layers.{l}."
        yield from packed([pieces(table, at + "self_attn.q_proj", (4096, H), q), pieces(table, at + "self_attn.k_proj", (256, H), k),
                           pieces(table, at + "self_attn.v_proj", (256, H), k), pieces(table, at + "self_attn.gate_proj", (4096, H), q)])
        if hub:
            yield from packed([pieces(table, at + "self_attn.o_proj", (H, 4096))])
        yield from packed([pieces(table, at + "mlp.gate_proj", (F, H), mine), pieces(table, at + "mlp.up_proj", (F, H), mine)])
        yield from packed([pieces(table, at + "mlp.down_proj", (H, F), cols=mine)])
        if hub:
            for name in NORMS:
                yield 1 + tensor(table, f"{at}{name}_layernorm.weight", "BF16", (H,))
    if layers == LAYERS:
        if hub:
            yield tensor(table, ROOT + "norm.weight", "BF16", (H,))
        yield from packed([pieces(table, "lm_head", (V, H), slice(0, HEAD_HUB) if hub else slice(HEAD_HUB, V))])


def paths(layers):
    return [(PACKS if layers == LAYERS else WORK) / f"{name}-{layers}.pack" for name in ("hub", "twin")]


def pack(layers):
    WORK.mkdir(parents=True, exist_ok=True)
    table = model()
    for path, hub in zip(paths(layers), (True, False)):
        if path.exists():
            continue
        start, part = time.time(), path.with_suffix(".part")
        with part.open("wb") as out:
            for a in share(table, hub, layers):
                a.tofile(out)
        part.replace(path)
        print(f"{path} {path.stat().st_size / 1e9:.2f} GB in {time.time() - start:.0f} s", flush=True)


def embed(table, ids):
    codes, scale, offset = (a[ids] for a in pieces(table, ROOT + "embed_tokens", (V, H)))
    q = np.stack([codes & 15, codes >> 4], -1).reshape(len(ids), -1, 256).astype(np.float32)
    x = ((q + offset.astype(np.float32)[..., None]) * scale.astype(np.float32)[..., None]).reshape(len(ids), H)
    return x / np.sqrt((x * x).mean(-1, keepdims=True, dtype=np.float32) + np.float32(1e-5))


def write_prompts(path, prompts):
    table = model()
    with path.open("wb") as out:
        np.array(len(prompts), "<i4").tofile(out)
        for ids in prompts:
            np.array(len(ids), "<i4").tofile(out)
            embed(table, ids).astype("<f4").tofile(out)


def reference(name, limit=None):
    ids = np.load(REFS / f"{name}.ids.npy")
    n = min(len(ids), limit or len(ids)) // B * B
    return ids[:n]


def trail(got, want):
    out = []
    for l in range(got.shape[0]):
        a, b = np.asarray(want[l], np.float64).ravel(), np.asarray(got[l], np.float64).ravel()
        out.append((float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), float(np.linalg.norm(a - b) / np.linalg.norm(a))))
    return out


def write_replay(path, layers, rows):
    kept = np.load(REFS / "ex.hid.npy", mmap_mode="r")[1:layers + 1, :rows]
    np.asarray(kept, "<f4").reshape(layers, -1, B, H).transpose(1, 0, 2, 3).tofile(path)


def residuals(x, layers, rows):
    return x.reshape(-1, layers, B, H).transpose(1, 0, 2, 3).reshape(layers, rows, H)


def judge_replay(got, want):
    err = np.stack([np.linalg.norm(np.asarray(got[l], np.float64) - want[l], axis=1) / np.linalg.norm(np.asarray(want[l], np.float64), axis=1) for l in range(len(got))])
    print("R", json.dumps({"layers": len(got), "rows": err.shape[1], "row_error_median": float(np.median(err)), "row_error_max": float(err.max()), "worst_layer": int(err.max(1).argmax()),
                           "rows_under_1e-5": float((err < 1e-5).mean()), "worst_layer_median": float(np.median(err, 1).max())}), flush=True)
    return {"median": float(np.median(err)), "max": float(err.max()), "moved": float((err >= 1e-5).mean())}


def same_noise(forge, control):
    return forge["median"] < 1e-6 and forge["max"] <= 1.5 * control["max"] and forge["moved"] <= 1.5 * control["moved"]


def lanes(layers, rows):
    pack(layers)
    ids = reference("ex", rows)
    n = len(ids)
    inputs, outputs, given = WORK / "lanes.in", WORK / "lanes.out", WORK / "lanes.given"
    write_prompts(inputs, [ids])
    write_replay(given, layers, n)
    subprocess.run([OPS / "real_pair_lanes.exe", *paths(layers), inputs, outputs, str(layers), "0", given], check=True)
    free, replay = np.fromfile(outputs, "<f4").reshape(2, -1) if layers < LAYERS else (None, None)
    want = np.load(REFS / "ex.hid.npy", mmap_mode="r")[1:layers + 1, :n]
    for l, (cos, err) in enumerate(trail(residuals(free, layers, n), want)):
        print(f"layer {l}: cosine {cos:.9f}, relative error {err:.3e}", flush=True)
    return same_noise(judge_replay(residuals(replay, layers, n), want), {"max": 0.04, "moved": 0.08})


def loss(logits, ids):
    out = []
    for i in range(len(ids) - 1):
        x = np.asarray(logits[i], np.float64)
        top = x.max()
        out.append(top + np.log(np.exp(x - top).sum()) - x[ids[i + 1]])
    return np.array(out)


def compare(name, want, got, ids):
    out = {}
    for n in [k for k in (16, 64) if k < len(want)] + [len(want)]:
        m = golden.compare_logits(want[:n], got[:n])
        out[n] = m
        print("Q", json.dumps({"compared": name, "positions": n, "kl_mean": round(m["kl_mean"], 7), "kl_max": round(m["kl_max"], 6), "top1": round(m["top1"], 4)}), flush=True)
    a, b = loss(want, ids), loss(got, ids)
    print("N", json.dumps({"compared": name, "loss_first": round(a.mean(), 5), "loss_second": round(b.mean(), 5), "standard_error_of_difference": round(np.std(b - a, ddof=1) / len(a) ** 0.5, 5)}), flush=True)
    return m


def floor():
    text = (REPO / "reference/glimmer_ref.py").read_text(encoding="utf-8")
    old, new = "return (q @ w.T) * s", "return (q.double() @ w.double().T).float() * s"
    if text.count(old) != 1:
        raise ValueError("ref.py has changed: its product is not where it was")
    script, stepwise = WORK / "ref64.py", WORK / "ref64_replay.py"
    script.write_text(text.replace(old, new), encoding="utf-8")
    begin, end = "    if A.hid: hid.append(h.clone())\n    x = cnorm(h", "if A.hid: hid.append(h.clone())\nx = rms(h"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError("ref.py has changed: its layer loop is not where it was")
    norm, exact = "return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 +", "x = x.double(); return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)).float() * (1.0 +"
    if text.count(norm) != 1:
        raise ValueError("ref.py has changed: its norm is not where it was")
    kept = "    if l: hid.append(h.clone())\n    h = torch.from_numpy(GIVEN[l][:T].copy())\n    x = cnorm(h"
    stepwise.write_text(text.replace(old, new).replace(norm, exact).replace(begin, kept).replace("hid = []\n", f"hid = []; GIVEN = np.load({str(REFS / 'ex.hid.npy')!r}, mmap_mode='r')\n"), encoding="utf-8")
    ids = reference("ex")
    replay = WORK / "ex64_replay"
    if not replay.with_name("ex64_replay.hid.npy").exists():
        subprocess.run([sys.executable, "-B", stepwise, "--ids", ",".join(map(str, ids)), "--threads", "16", "--hid", "--out", replay], check=True, stdout=subprocess.DEVNULL)
    print("ref.py with fp64 sums and norms, replayed the same way:", flush=True)
    judge_replay(np.load(replay.with_name("ex64_replay.hid.npy"), mmap_mode="r"), np.load(REFS / "ex.hid.npy", mmap_mode="r")[1:, :len(ids)])
    for name in NAMES:
        ids = reference(name)
        if not (WORK / f"{name}64.logits.npy").exists():
            subprocess.run([sys.executable, "-B", script, "--ids", ",".join(map(str, ids)), "--threads", "16", "--out", WORK / f"{name}64"], check=True, stdout=subprocess.DEVNULL)
        compare(f"ref.py and ref.py with fp64 sums, {name}", np.load(REFS / f"{name}.logits.npy", mmap_mode="r")[:len(ids)], np.load(WORK / f"{name}64.logits.npy", mmap_mode="r"), ids)


def start(env, layers, inputs, result, name, limit, *more):
    print("==", name, flush=True)
    try:
        code = subprocess.run([OPS / "real_pair.exe", *paths(layers), inputs, result, str(layers), *map(str, more)], env=env, stdout=sys.stdout, stderr=subprocess.STDOUT, timeout=limit).returncode
    except subprocess.TimeoutExpired:
        code = f"none in {limit} s"
    print("==", name, "exit", code, flush=True)
    return code == 0


def near(result):
    x = np.fromfile(result, "<f4")
    rows = len(reference("ex"))
    marks = trail(residuals(x, 4, rows), np.load(REFS / "ex.hid.npy", mmap_mode="r")[1:5, :rows])
    print("first 4 layers against ref.py, cosine and relative error:", " ".join(f"{c:.7f}/{e:.1e}" for c, e in marks), flush=True)
    return all(c > 0.999 for c, _ in marks)


def run(seconds):
    out = WORK / time.strftime("run-%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    inputs, given = WORK / "run.in", WORK / "run.given"
    if not all(p.exists() for p in (*paths(LAYERS), *paths(4), inputs, given)):
        raise SystemExit("run `real_pair.py pack` first")
    linked = hip_env()
    for env, how in ((linked, "card to card"), (dict(os.environ), "through host memory")):
        if start(env, 4, inputs, out / "first4.bin", f"4 layers, {how}", 60) and near(out / "first4.bin") and start(env, LAYERS, inputs, out / "result.bin", f"{LAYERS} layers, {how}", 110, seconds, given):
            break
    else:
        print("REAL_PAIR FAILED")
        return False
    print("score it with: real_pair.py score --dir", out, flush=True)
    return True


def score(out):
    out = Path(out)
    prompts = {n: reference(n) for n in NAMES}
    x, at = np.memmap(out / "result.bin", "<f4", mode="r"), 0
    rows = len(prompts["ex"])

    def traced():
        nonlocal at
        part = x[at:at + rows // B * (B * V + LAYERS * B * H)].reshape(rows // B, -1)
        at += part.size
        return part[:, :B * V].reshape(-1, V), residuals(part[:, B * V:], LAYERS, rows)

    want = np.load(REFS / "ex.hid.npy", mmap_mode="r")[1:, :rows]
    _, hidden = traced()
    print("layers against ref.py, cosine:", " ".join(f"{l}:{c:.7f}" for l, (c, _) in enumerate(trail(hidden, want)) if l < 5 or l % 8 == 7 or l > 49), flush=True)
    got = {}
    for wire in ("float", "half"):
        for name, ids in prompts.items():
            got[wire, name] = x[at:at + len(ids) * V].reshape(-1, V)
            at += got[wire, name].size
    logits, hidden = traced()
    if at != len(x):
        raise ValueError(f"the result holds {len(x)} numbers, not {at}")
    print("replay, forge then ref.py with fp64 sums and norms:", flush=True)
    good = same_noise(judge_replay(hidden, want), judge_replay(np.load(WORK / "ex64_replay.hid.npy", mmap_mode="r"), want))
    refs = {n: np.load(REFS / f"{n}.logits.npy", mmap_mode="r")[:len(ids)] for n, ids in prompts.items()}
    head = compare("ref.py and forge replayed layer by layer, ex", refs["ex"], logits, prompts["ex"])
    good &= head["kl_mean"] < 0.005 and head["top1"] >= 0.95
    for (wire, name), y in got.items():
        noise = golden.compare_logits(refs[name], np.load(WORK / f"{name}64.logits.npy", mmap_mode="r"))["kl_mean"]
        m = compare(f"ref.py and forge, {name}, {wire} wire", refs[name], y, prompts[name])
        good &= m["kl_mean"] <= 1.5 * noise
    print("REAL_PAIR", "OK" if good else "FAILED", flush=True)
    return bool(good)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("pack", "lanes", "floor", "run", "score"))
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--dir")
    args = parser.parse_args()
    if args.what == "pack":
        pack(args.layers)
        if args.layers == LAYERS:
            pack(4)
            write_prompts(WORK / "run.in", [reference(n) for n in NAMES])
            write_replay(WORK / "run.given", LAYERS, len(reference("ex")))
        return 0
    if args.what == "lanes":
        return 0 if lanes(min(args.layers, LAYERS - 1), args.rows) else 1
    if args.what == "floor":
        floor()
        return 0
    if args.what == "score":
        return 0 if score(args.dir) else 1
    return 0 if run(args.seconds) else 1


if __name__ == "__main__":
    sys.exit(main())
