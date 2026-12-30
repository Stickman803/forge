"""Glimmer with every matrix cut by rows and the residual cut in half: each card reads its own columns while the other card's land.

  real_split.py pack [--layers N]        write each card's half
  real_split.py lanes [--layers N]       the first N layers on the processor, against ref.py with half scales
  real_split.py floor                    the references this engine is scored against
  real_split.py run [--old]              on the cards; --old runs the real_pair.exe kept as real_pair_old.exe before and after
  real_split.py run --few                four layers only, scored by few.bin
  real_split.py score --dir DIR
"""
import argparse
import contextlib
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import numpy as np
import psutil

import golden
import real_pair as rp
from real_pair import B, F, H, LAYERS, NAMES, NORMS, OPS, PACKS, REFS, REPO, ROOT, V, WORK, hip_env, packed, pieces, tensor


def share(table, hub, layers=LAYERS):
    i = 0 if hub else 1

    def half(n):
        return slice(i * n // 2, (i + 1) * n // 2)
    for l in range(layers):
        at = f"{ROOT}layers.{l}."
        yield from packed([pieces(table, at + "self_attn.q_proj", (4096, H), half(4096)), pieces(table, at + "self_attn.k_proj", (256, H), half(256)),
                           pieces(table, at + "self_attn.v_proj", (256, H), half(256)), pieces(table, at + "self_attn.gate_proj", (4096, H), half(4096))])
        yield from packed([pieces(table, at + "self_attn.o_proj", (H, 4096), half(H))])
        yield from packed([pieces(table, at + "mlp.gate_proj", (F, H), half(F)), pieces(table, at + "mlp.up_proj", (F, H), half(F))])
        yield from packed([pieces(table, at + "mlp.down_proj", (H, F), half(H))])
        for name in NORMS:
            yield 1 + tensor(table, f"{at}{name}_layernorm.weight", "BF16", (H,))[half(H)]
    if layers == LAYERS:
        yield tensor(table, ROOT + "norm.weight", "BF16", (H,))[half(H)]
        yield from packed([pieces(table, "lm_head", (V, H), half(V))])


def paths(layers):
    return [(PACKS if layers == LAYERS else WORK) / f"split-{name}-{layers}.pack" for name in ("hub", "twin")]


def pack(layers):
    rp.share, rp.paths = share, paths
    rp.pack(layers)


THIRD = 3072


def lanes(layers, rows, third=False):
    pack(layers)
    ids = rp.reference("ex", rows)
    n = len(ids)
    inputs, outputs, given = WORK / "split-lanes.in", WORK / "split-lanes.out", WORK / "split-lanes.given"
    rp.write_prompts(inputs, [ids])
    rp.write_replay(given, layers, n)
    subprocess.run([OPS / ("real_split3_lanes.exe" if third else "real_split_lanes.exe"), *paths(layers), inputs, outputs, str(layers), "0", given], check=True)
    return near(np.fromfile(outputs, "<f4").reshape(2, -1)[1], layers, n, third, None if third else 1e-5)


def near(replay, layers, rows, third=False, most=None):
    want = np.load(WORK / (f"exthird{THIRD}_8.hid.npy" if third else "exhalf8.hid.npy"), mmap_mode="r")[:layers, :rows]
    got = rp.judge_replay(rp.residuals(replay, layers, rows), want)
    control = rp.judge_replay(np.load(WORK / "exhalf16.hid.npy", mmap_mode="r")[-4:, :rows], np.load(WORK / "exhalf_replay.hid.npy", mmap_mode="r")[:4, :rows])
    return within(got, control) and (most is None or got["median"] <= most)


def within(got, control):
    return bool(got["median"] <= 1.5 * control["median"] and got["max"] <= 1.5 * control["max"])


def floor():
    rp.floor()
    stepwise = (WORK / "ref64_replay.py").read_text(encoding="utf-8")
    whole = "def aq(x, tag=None):\n"
    cut = whole + """    def cut(h):
        s = torch.clamp(h.abs().amax(-1, keepdim=True) / 127.0, min=2.0 ** -24); return torch.round(h / s) * s
    x = x.double()
"""
    rest = """    return torch.cat([cut(h) for h in x.chunk(2, -1)], -1), torch.ones(*x.shape[:-1], 1)
def aq_whole(x, tag=None):
"""
    halves, half, kept = cut + rest, F // 2, (F - THIRD) // 2
    thirds = cut + f"""    if x.shape[-1] == {F}:
        a, b, c, d = x[..., :{kept}], x[..., {kept}:{half}], x[..., {half}:{half + kept}], x[..., {half + kept}:]
        t = cut(torch.cat((b, d), -1)); return torch.cat((cut(a), t[..., :{THIRD // 2}], cut(c), t[..., {THIRD // 2}:]), -1), torch.ones(*x.shape[:-1], 1)
""" + rest
    att, soft = "    rep = NH // NKV; att = (q @ k.repeat_interleave(rep, 0).transpose(1, 2)) * HD ** -0.5\n", ".softmax(-1)\n"
    if any(stepwise.count(part) != 1 for part in (whole, att, soft)):
        raise ValueError("ref.py has changed: its rounding or attention is not where it was")
    exact = stepwise.replace(whole, halves)
    eight = """    def cut8(h):
        s = h.abs().amax(-1, keepdim=True).clamp(min=1e-20) / 127.0; return torch.round(h / s) * s
    q, k, v = cut8(q), cut8(k), cut8(v); rep = NH // NKV; size = v.abs().amax(-1).repeat_interleave(rep, 0)[:, None].log()
    att = (q @ k.repeat_interleave(rep, 0).transpose(1, 2)) * HD ** -0.5 + size
"""
    weights = f""".double(); top = att.amax(-1, keepdim=True)
    for i in range(0, T, {B}):
        page = att[..., i:i + {B}]; high = page.amax(-1, keepdim=True).clamp(min=-1e30)
        att[..., i:i + {B}] = torch.round(127 * (page - high).exp()) * (high - top - size[..., i:i + {B}]).exp()
    att = (att / att.sum(-1, keepdim=True)).float()
"""
    small = exact.replace(att, "    q = (q * HD ** -0.5).half().float(); k = k.half().float(); v = v.half().float()\n    rep = NH // NKV; att = q @ k.repeat_interleave(rep, 0).transpose(1, 2)\n").replace(soft, ".softmax(-1).half().float()\n")
    for name, text, more in (("exhalf_replay", exact, []), ("exhalf16", small, ["--layers", "4"]), ("exhalf8", exact.replace(att, eight).replace(soft, weights), ["--layers", "4"]), (f"exthird{THIRD}_8", stepwise.replace(whole, thirds).replace(att, eight).replace(soft, weights), ["--layers", "4"])):
        if not (WORK / f"{name}.hid.npy").exists():
            script = WORK / f"{name}.py"
            script.write_text(text, encoding="utf-8")
            subprocess.run([sys.executable, "-B", script, "--ids", ",".join(map(str, rp.reference("ex"))), "--threads", "16", "--hid", *more, "--out", WORK / name], check=True, stdout=subprocess.DEVNULL)
    if not (WORK / "ex64h.hid.npy").exists():
        subprocess.run([sys.executable, "-B", WORK / "ref64.py", "--ids", ",".join(map(str, rp.reference("ex"))), "--threads", "16", "--hid", "--out", WORK / "ex64h"], check=True, stdout=subprocess.DEVNULL)
    if not (WORK / "long2304.logits.npy").exists():
        ids = re.findall(r"\d+", (REFS / "long8000.ids").read_text())[:2304]
        subprocess.run([sys.executable, "-B", REPO / "reference/glimmer_ref.py", "--ids", ",".join(ids), "--threads", "16", "--out", WORK / "long2304"], check=True, stdout=subprocess.DEVNULL)


def keep(lines, path):
    with open(path, "ab") as log:
        for line in lines:
            log.write(time.strftime("%H:%M:%S ").encode() + line)
            log.flush()
            os.fsync(log.fileno())
            sys.stdout.write(line.decode(errors="replace"))
            sys.stdout.flush()


LIMIT = 600


def start(exe, env, files, result, name, limit, *more, layers=LAYERS, inputs=WORK / "run.in"):
    print("==", name, flush=True)
    began = time.time()
    job = psutil.Popen([str(x) for x in (OPS / exe, *files, inputs, result, layers, *more)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lasting = threading.Thread(target=keep, args=(job.stdout, result.parent / "progress.log"))
    lasting.start()
    while job.poll() is None and time.time() - began < limit:
        time.sleep(0.2)
        if int(time.time() - began) % 10 == 9:
            with contextlib.suppress(psutil.Error):
                print(f"   {time.time() - began:.0f} s: {job.cpu_times().user:.1f} s of processor, {job.io_counters().read_bytes / 1e9:.1f} GB read, {job.memory_info().rss / 1e9:.1f} GB held", flush=True)
            time.sleep(1)
    if job.poll() is None:
        job.kill()
    job.wait()
    lasting.join()
    print("==", name, "exit", job.returncode, f"{time.time() - began:.0f} s", flush=True)
    return job.returncode == 0


def run(old, seconds, exes, long, few):
    out = WORK / time.strftime("split-%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    env = hip_env()
    if few:
        return start("real_split.exe", env, paths(4), out / "few.bin", "4 layers", LIMIT, seconds, WORK / "split-lanes.given", layers=4, inputs=WORK / "split-lanes.in")
    legs = ["old", *exes, *exes[::-1], "old"] if old else exes
    kept, good = set(), True
    for i, exe in enumerate(legs):
        if exe == "old":
            good = start("real_pair_old.exe", env, [PACKS / "hub-52.pack", PACKS / "twin-52.pack"], out / "again.bin", f"leg {i}, old", LIMIT, seconds)
        else:
            given = [] if exe in kept else [WORK / "run.given"]
            result = out / (f"{Path(exe).stem}.bin" if exe not in kept else "again.bin")
            kept.add(exe)
            good = start(exe, env, paths(LAYERS), result, f"leg {i}, {exe}", LIMIT, seconds, *given)
        if not good:
            print("a leg failed: no more legs", flush=True)
            return False
    if long and not (good := start("real_split.exe", env, paths(LAYERS), out / "long.bin", "2,304 tokens", LIMIT, -1, inputs=long_prompt()[0])):
        return False
    (out / "again.bin").unlink(missing_ok=True)
    print("score it with: real_split.py score --dir", out, flush=True)
    return good


def long_prompt():
    ids = np.load(WORK / "long2304.ids.npy")
    path = WORK / "long.in"
    if not path.exists():
        rp.write_prompts(path, [ids])
    return path, ids


def score_long(path):
    _, ids = long_prompt()
    ref, got = np.load(WORK / "long2304.logits.npy", mmap_mode="r"), np.memmap(path, "<f4", mode="r").reshape(-1, V)
    if got.shape != ref.shape:
        print("LONG FAILED:", got.shape, "logits, not", ref.shape, flush=True)
        return False
    noise = golden.compare_logits(np.load(REFS / "klp.logits.npy", mmap_mode="r")[:len(rp.reference("klp"))], np.load(WORK / "klp64.logits.npy", mmap_mode="r"))["kl_mean"]
    found = [rp.compare(f"ref.py and split, 128 positions from {at}", ref[at:at + 128], got[at:at + 128], ids[at:at + 128])["kl_mean"] for at in (0, 256, 1024, 1920, 2048, 2176)]
    good = bool(np.mean(found) <= 1.5 * noise and max(found) <= 3 * noise)
    print("LONG", "OK" if good else "FAILED", f"KL {np.mean(found):.4f}, highest window {max(found):.4f}, ref.py's own noise {noise:.4f}", flush=True)
    return good


def score_few(path):
    good = near(np.fromfile(path, "<f4").reshape(2, -1)[1], 4, 32)
    print("FEW", "OK" if good else "FAILED", flush=True)
    return good


def score(path):
    prompts = {n: rp.reference(n) for n in NAMES}
    x, at = np.memmap(path, "<f4", mode="r"), 0
    rows = len(prompts["ex"])

    def traced():
        nonlocal at
        part = x[at:at + rows // B * (B * V + LAYERS * B * H)].reshape(rows // B, -1)
        at += part.size
        return part[:, :B * V].reshape(-1, V), rp.residuals(part[:, B * V:], LAYERS, rows)

    want = np.load(REFS / "ex.hid.npy", mmap_mode="r")[1:, :rows]
    traced()
    good = True
    for name, ids in prompts.items():
        y = x[at:at + len(ids) * V].reshape(-1, V)
        at += y.size
        ref = np.load(REFS / f"{name}.logits.npy", mmap_mode="r")[:len(ids)]
        noise = golden.compare_logits(ref, np.load(WORK / f"{name}64.logits.npy", mmap_mode="r"))["kl_mean"]
        good &= rp.compare(f"ref.py and split, {name}", ref, y, ids)["kl_mean"] <= 1.5 * noise
    logits, hidden = traced()
    rp.judge_replay(hidden, want)
    print("control, ref.py in fp64:")
    rp.judge_replay(np.load(WORK / "ex64_replay.hid.npy", mmap_mode="r"), want)
    rp.compare("ref.py and split replayed layer by layer, ex", np.load(REFS / "ex.logits.npy", mmap_mode="r")[:rows], logits, prompts["ex"])
    print("REAL_SPLIT", "OK" if good else "FAILED", flush=True)
    return bool(good)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("pack", "lanes", "floor", "run", "score"))
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--exe", action="append")
    parser.add_argument("--old", action="store_true")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--few", action="store_true")
    parser.add_argument("--third", action="store_true", help="lanes: the build with a share on the RX 6600")
    parser.add_argument("--dir")
    args = parser.parse_args()
    if args.what == "pack":
        pack(args.layers)
        return 0
    if args.what == "lanes":
        return 0 if lanes(min(args.layers, 4), args.rows, args.third) else 1
    if args.what == "floor":
        floor()
        return 0
    if args.what == "score":
        found = [judge(p) for name, judge in (("few.bin", score_few), ("long.bin", score_long), ("real_split*.bin", score)) for p in sorted(Path(args.dir).glob(name))]
        if not found:
            print("nothing to score in", args.dir, flush=True)
        return 0 if found and all(found) else 1
    return 0 if run(args.old, args.seconds, args.exe or ["real_split.exe"], args.long, args.few) else 1


if __name__ == "__main__":
    sys.exit(main())
