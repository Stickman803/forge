"""roofline.py: judges every kernel against the silicon of this PC, as measured in hw_profile.json.

  roofline.py BENCH [BENCH ...] [--clock stock|tuned] [--format md|ascii|json]
  roofline.py --cards

BENCH is JSON ({"kernels": [...]} or a bare list), JSON lines, a slice_bench log, or a log with the "prof" lines of a
GLIM_PROF=1 run. A kernel gives name, card (PCI bus or role), us, and what it knows of bytes, macs, waves, vgprs,
jobs, working_set_mib, warm (its bytes were just written) and touch_us (time an earlier wait spent reading them ahead);
or rows, cols, tokens and bits in place of bytes and macs. What it does not give is shown as -, never guessed. Exit 1 when
a kernel passes a slot limit or claims more than the silicon can do.
"""
import argparse
import dataclasses
import functools
import importlib.util
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROFILE = HERE.parent / "hw_profile.json"
SLOTS = {"gfx1031": 1280, "gfx1032": 896}
MIB = 2 ** 20
GLIMMER_LAYERS = 52
UNITS = {"us": (("us", 1), ("time_us", 1), ("us_per_layer", 1), ("ms", 1e3), ("time_ms", 1e3)),
         "bytes": (("bytes", 1), ("read_bytes", 1), ("mib", MIB), ("mb", 1e6), ("gb", 1e9)),
         "macs": (("macs", 1), ("gmacs", 1e9)),
         "working_set": (("working_set_bytes", 1), ("working_set_mib", MIB)),
         "touch": (("touch_us", 1),),
         "skip": (("touch_skip_bytes", 1),)}
SLICE_HEAD = re.compile(r"^(\w+) on HIP device \d+, bus (\d+) \([^)]*\), (\d+) tokens, forge (\d+) waves at (\d+) VGPRs", re.M)
GLIMMER_WAITS = {"hub": (("wait att", 1, "OF"),), "twin": (("wait XA", 4, "A"), ("wait XF", 8, "F"))}


@dataclasses.dataclass(frozen=True)
class Card:
    bus: int
    role: str
    name: str
    clock: str
    simds: int
    slots: int
    stream: float
    stream_top: float
    pins: float
    cache: float
    cache_mib: float
    survives_mib: float
    int8: float
    int8_peak: float
    busy_waves: int
    out: str


def load_cards(path=PROFILE, clock=None):
    p = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    clock = clock or p["clock"]["now"]
    cards = {}
    for bus, c in p["cards"].items():
        slots = c["cu"] * 2 * 16
        if not slots == c["wave_slots"] == SLOTS[c["chip"]]:
            raise ValueError(f"bus {bus}: the profile says {c['wave_slots']} wave slots, a {c['chip']} has {SLOTS[c['chip']]}")
        stream, pins = c["stream_gbs"][clock], c["spec_gbs"][clock]
        if stream > pins:
            raise ValueError(f"bus {bus}: a stream of {stream} GB/s is more than the {pins} GB/s of its pins")
        cache = c["infinity_cache"]
        cards[int(bus)] = Card(
            int(bus), c["role"], c["name"], clock, c["simd32"], slots, stream, min(max(stream, c["stream_range_gbs"][clock][1]), pins), pins,
            cache["warm_gbs"], cache["mib"], cache["survives_mib"], max(r for _, r in c["int8_tmacs"]["rows"]), c["int8_tmacs"]["peak"],
            p["kernel"]["gemv"]["saturating_waves_per_simd"] * c["simd32"], c.get("status", ""))
    return cards


def find_card(cards, key):
    for c in cards.values():
        if str(key) in (str(c.bus), c.role):
            return c
    raise ValueError(f"no card {key!r}: have " + ", ".join(f"{c.bus} ({c.role})" for c in cards.values()))


def waves_per_simd(vgprs):
    return min(16, 1024 // (max(1, math.ceil(vgprs / 16)) * 16))


def dense_work(rows, cols, tokens, bits=4, group=256):
    weights = rows * cols * bits // 8 + rows * (cols // group) * 4
    return weights + (cols + cols // group * 4) * tokens, rows * cols * tokens


def _number(raw, field):
    for key, unit in UNITS[field]:
        if raw.get(key) is not None:
            v = float(raw[key]) * unit
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{raw.get('name')}: {key} is {raw[key]}")
            return v
    return None


def kernel(raw, card=None):
    k = {f: _number(raw, f) for f in UNITS}
    if not k["us"]:
        raise ValueError(f"{raw.get('name')}: no time")
    if raw.get("rows") and raw.get("cols"):
        size, macs = dense_work(raw["rows"], raw["cols"], raw.get("tokens", 1), raw.get("bits", 4), raw.get("group", 256))
        k["bytes"] = size if k["bytes"] is None else k["bytes"]
        k["macs"] = macs if k["macs"] is None else k["macs"]
    where = next((raw[f] for f in ("card", "bus", "role") if raw.get(f) is not None), card)
    if where is None:
        raise ValueError(f"{raw.get('name')}: no card")
    return k | {"name": str(raw.get("name", "?")), "card": where, "waves": raw.get("waves"), "vgprs": raw.get("vgprs"), "jobs": raw.get("jobs"), "warm": bool(raw.get("warm"))}


def reuse(card, mib):
    return min(1.0, max(0.0, (card.cache_mib * 4 / 3 - mib) / (card.cache_mib / 2)))


def judge(k, card):
    us, size, macs = k["us"], k["bytes"], k["macs"]
    r = {"kernel": k["name"], "card": card.role, "us": us}
    hard, soft, floor = [], [], {}
    if size:
        held = min(k["working_set"] or size, size)
        ahead = min(max((k["touch"] or 0) * card.stream * 1e3 - (k["skip"] or 0), 0), card.survives_mib * MIB, held)
        ideal = max(reuse(card, held / MIB) * (1 if k["warm"] else 1 - held / size), ahead / size)
        most = min(1.0, card.cache_mib * MIB / held)
        gbs = size / us / 1e3
        floor["memory"] = size * (1 - ideal) / card.stream / 1e3
        floor["cache"] = size / card.cache / 1e3
        r |= {"gbs": gbs, "mem_pct": 100 * gbs / card.stream, "ws_mib": held / MIB, "hit_ideal": 100 * ideal,
              "hit_proven": 100 * max(0.0, 1 - card.stream / gbs), "cache_eff": 100 * max(floor["memory"], floor["cache"]) / us}
        if gbs > card.cache or gbs * (1 - most) > card.pins:
            hard.append(f"IMPOSSIBLE: {gbs:.0f} GB/s, bytes or time are miscounted")
        elif gbs * (1 - ideal) > card.stream_top:
            said = f"the reuse declared covers {100 * ideal:.0f}% of it" if ideal else "no reuse was declared"
            hard.append(f"CACHE-FED: {gbs:.0f} GB/s is over the {card.stream_top:.0f} GB/s stream and {said}")
    if macs:
        rate = macs / us / 1e6
        floor["int8"] = macs / card.int8 / 1e6
        r |= {"tmacs": rate, "int8_pct": 100 * rate / card.int8}
        if rate > card.int8_peak:
            hard.append(f"IMPOSSIBLE: {rate:.1f} TMAC/s, the units peak at {card.int8_peak:g}")
        elif rate > card.int8 * 1.02:
            soft.append(f"NEW RECORD: {rate:.1f} TMAC/s, raise int8_tmacs in hw_profile.json")
    if k["waves"]:
        waves, room = k["waves"], card.simds * waves_per_simd(k["vgprs"]) if k["vgprs"] else card.slots
        r |= {"waves": waves, "slots": room, "occupancy": 100 * waves / card.slots, "rounds": math.ceil(waves / room)}
        if waves > card.slots:
            hard.append(f"OVER SLOTS: {waves} waves on {card.slots}")
        elif waves > room:
            soft.append(f"SECOND ROUND: {waves} waves, {k['vgprs']} VGPRs leave {room} slots")
        busy = min(waves, k["jobs"] or waves)
        if busy < card.busy_waves:
            soft.append(f"STARVED: {busy} working waves, {card.simds} SIMDs want {card.busy_waves}")
    if floor:
        by = max(floor, key=floor.get)
        r |= {"floor_us": floor[by], "roof_pct": 100 * floor[by] / us, "bound": by, "lost_us": us - floor[by]}
    if card.out:
        soft.append("CARD OUT: " + card.out.split(": ")[0])
    return r | {"flags": hard + soft, "broken": bool(hard)}


@functools.cache
def codegen():
    spec = importlib.util.spec_from_file_location("forge_codegen", HERE.parent / "core/codegen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def qwen_work(spec, tokens, experts):
    block = {"Q5_K": 176, "IQ4_XS": 136, "Q4_K": 144, "Q8_0": 272}
    formats = spec["formats"]
    hidden, inner, width = spec["hidden"], spec["inner"], spec["expert"]
    proj = (spec["qkv"] + spec["gate"]) * hidden
    out = hidden * inner
    one = width * hidden
    picks = 8 * tokens
    if not 1 <= experts <= picks:
        raise ValueError(f"invalid routed expert count {experts} for {picks} picks")

    def weights(name, n):
        return n // 256 * block[formats[name]]

    def q81(n):
        return n // 32 * 36

    return {
        "QZ": (weights("mixer", proj) + q81(hidden * tokens), proj * tokens),
        "REC": (2 * spec["heads"] * (inner // spec["heads"]) ** 2, 0),
        "OUT": (weights("out", out) + q81(inner * tokens), out * tokens),
        "GU": (2 * (weights("shared", one) + experts * weights("expert_gate_up", one)) + q81(hidden * tokens), 2 * one * (tokens + picks)),
        "DN": (weights("shared_down", one) + experts * weights("expert_down", one) + q81(width * (tokens + picks)), one * (tokens + picks)),
    }


def slice_kernels(text):
    head = SLICE_HEAD.search(text)
    if not head:
        raise ValueError("a slice_bench log without its first line")
    name, bus, tokens, waves = head[1], int(head[2]), int(head[3]), int(head[4])
    spec = codegen().SPECS.get(name, {})
    shapes = spec.get("matrices", {})
    base = {"card": bus, "waves": waves, "vgprs": int(head[5])}
    order = list(shapes)
    plans = codegen().dense_plans(spec | {"waves": waves, "vgpr_budget": int(head[5])}) if shapes else {}
    work = [dense_work(rows, cols, tokens) for rows, cols in shapes.values()]
    routed = re.match(r", (\d+) routed experts", text[head.end():])
    moe = qwen_work(spec, tokens, int(routed[1])) if name == "qwen4_hub" and routed else {}
    work.extend(moe.values())
    whole = {"bytes": sum(w[0] for w in work), "macs": sum(w[1] for w in work)} if work else {}
    out, arms = [], {}
    for tag, body in re.findall(r"^([A-Z]) (\{.*\})\s*$", text, re.M):
        d = json.loads(body)
        if tag in ("J", "N"):
            arms.setdefault(d["arm"], []).append(d["us_per_layer"])
        if tag != "P":
            continue
        for phase, us in d["us"].items():
            what, _, m = phase.partition(" ")
            row = base | {"name": phase, "us": us}
            if phase in moe:
                row["bytes"], row["macs"] = moe[phase]
            elif m in shapes:
                rows, cols = shapes[m]
                if what == "gemv":
                    row |= {"rows": rows, "cols": cols, "tokens": tokens, "jobs": plans[m]["jobs"]}
                else:
                    after = shapes[order[(order.index(m) + 1) % len(order)]][1]
                    row |= {"bytes": tokens * after * (4 * plans[m]["sums"] * (2 if rows == 2 * after else 1) + 5), "warm": True, "jobs": 8 * tokens}
            out.append(row)
    for arm, runs in arms.items():
        unit = "slice" if spec.get("kind") == "moe" else "layer"
        out.append((base if arm.startswith("forge") else {"card": bus}) | whole | {"name": f"whole {unit}, {arm}", "us": sum(runs) / len(runs)})
    return out


def prof_kernels(text, tokens=16):
    fixed = codegen().SPECS["glimmer_hub"]["matrices"]
    ffn = {int(r): int(n) for r, n in re.findall(r"^rank (\d+) on hip .*?ffn rows (\d+)", text, re.M)}
    halves = re.search(r"o_proj half", text)
    touch = int((re.search(r"\btouch (\d+)", text) or (0, 0))[1])
    layer = 1e3 / GLIMMER_LAYERS
    out = []
    for who, body in re.findall(r"^prof (hub|rank 1) \(ms[^)]*\): (.*)$", text, re.M)[-2:]:
        role, n = ("hub", ffn.get(0)) if who == "hub" else ("twin", ffn.get(1))
        shapes = {"A": fixed["A"], "O": [fixed["O"][0], fixed["O"][1] // (2 if halves else 1)]} | ({"F": [2 * n, fixed["A"][1]], "D": [fixed["A"][1], n]} if n else {})
        ms = {k.strip(): float(v) for k, v in re.findall(r"([^|]+?) ([\d.]+)(?: \||$)", body)}
        ahead = {}
        for wait, bit, order in GLIMMER_WAITS[role]:
            skip = 0
            for m in order if touch & bit else "":
                ahead[m] = {"touch_us": ms.get(wait, 0) * layer, "touch_skip_bytes": skip}
                skip += dense_work(*shapes[m], tokens)[0] if m in shapes else 0
        for phase, m in (("A gemv", "A"), ("o_proj", "O"), ("F gemv", "F"), ("D gemv", "D")):
            if phase in ms:
                shape = {"rows": shapes[m][0], "cols": shapes[m][1], "tokens": tokens} | ahead.get(m, {}) if m in shapes else {}
                out.append({"name": f"live {phase}", "card": role, "us": ms[phase] * layer} | shape)
    return out


def read_kernels(text):
    try:
        d = json.loads(text)
    except ValueError:
        d = None
    if isinstance(d, dict):
        return next((d[k] for k in ("kernels", "rows", "results") if isinstance(d.get(k), list)), None) or [d]
    if isinstance(d, list):
        return d
    out = slice_kernels(text) if re.search(r"^[PJ] \{", text, re.M) else []
    out += prof_kernels(text)
    out += [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    if not out:
        raise ValueError("no kernels in it")
    return out


def analyze(raws, cards, card=None):
    rows = []
    for raw in raws:
        k = kernel(raw, card)
        rows.append(judge(k, find_card(cards, k["card"])))
    return rows


COLUMNS = (("kernel", "kernel", "s"), ("card", "card", "s"), ("us", "us", ".1f"), ("gbs", "GB/s", ".0f"), ("mem_pct", "memory %", ".1f"),
           ("tmacs", "TMAC/s", ".2f"), ("int8_pct", "compute %", ".1f"), ("waves", "waves", "d"), ("slots", "slots", "d"), ("occupancy", "% of card", ".1f"),
           ("ws_mib", "set MiB", ".1f"), ("hit_ideal", "% cache could", ".0f"), ("hit_proven", "% cache did", ".0f"), ("cache_eff", "% set speed", ".1f"),
           ("roof_pct", "% of roof", ".1f"), ("bound", "bound by", "s"), ("lost_us", "lost us", ".1f"))


def grid(head, body, md):
    wide = [max(len(str(c)) for c in col) for col in zip(head, *body)]
    number = [all(re.fullmatch(r"[-+]?[\d.]+%?|-", str(b[i])) for b in body) for i in range(len(head))]
    text = lambda cells: [str(c).rjust(w) if n else str(c).ljust(w) for c, w, n in zip(cells, wide, number)]
    if md:
        rule = "|" + "|".join("-" * (w + 1) + (":" if n else "-") for w, n in zip(wide, number)) + "|"
        return "\n".join(["| " + " | ".join(text(head)) + " |", rule] + ["| " + " | ".join(text(b)) + " |" for b in body])
    return "\n".join(["  ".join(text(head)), "  ".join("-" * w for w in wide)] + ["  ".join(text(b)) for b in body])


def report(rows, fmt="md"):
    if fmt == "json":
        return json.dumps(rows, indent=1)
    md = fmt == "md"
    columns = ((("leg", "leg", "s"),) if any("leg" in r for r in rows) else ()) + COLUMNS
    head = [c[1] for c in columns] + ([] if md else ["roof"])
    body = []
    for r in rows:
        cells = [format(r[k], f) if r.get(k) is not None else "-" for k, _, f in columns]
        filled = min(20, round(r.get("roof_pct", 0) / 5))
        body.append(cells + ([] if md else ["[" + "#" * filled + "." * (20 - filled) + "]"]))
    lines = [grid(head, body, md), "", "Memory and compute use the measured streaming and INT8 MAC ceilings. A dash means uncounted work."]
    if any(r["kernel"].startswith("whole slice") for r in rows):
        lines.append("Qwen counts packed matrices, Q8 inputs and the recurrence state. Compute covers only the quantized products.")
    for r in rows:
        lines += [("- " if md else "") + f"{r['kernel']} ({r['card']}): {f}" for f in r["flags"]]
    lost = sorted((r for r in rows if r.get("lost_us", 0) > 0 and not r["kernel"].startswith("whole")), key=lambda r: -r["lost_us"])[:3]
    if lost:
        lines.append("Most time under the roof: " + ", ".join(f"{r['kernel']} ({r['card']}) {r['lost_us']:.1f} us" for r in lost))
    return "\n".join(lines).rstrip() + "\n"


def card_table(cards, fmt="md"):
    head = ["card", "bus", "clock", "stream GB/s", "pins GB/s", "cache MiB", "cache GB/s", "int8 TMAC/s", "int8 peak", "wave slots"]
    body = [[c.role, c.bus, c.clock, c.stream, c.pins, c.cache_mib, c.cache, c.int8, c.int8_peak, c.slots] for c in cards.values()]
    return grid(head, body, fmt == "md") + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", nargs="*")
    ap.add_argument("--profile", default=PROFILE)
    ap.add_argument("--clock", choices=("stock", "tuned"))
    ap.add_argument("--card", help="the card of kernels that do not name one")
    ap.add_argument("--format", choices=("md", "ascii", "json"), default="md")
    ap.add_argument("--cards", action="store_true")
    a = ap.parse_args(argv)
    cards = load_cards(a.profile, a.clock)
    if a.cards:
        print(card_table(cards, a.format), end="")
        return 0
    if not a.bench:
        ap.error("name a bench file, or --cards")
    raws = [k for f in a.bench for k in read_kernels(pathlib.Path(f).read_text(encoding="utf-8", errors="replace"))]
    rows = analyze(raws, cards, a.card)
    print(report(rows, a.format), end="")
    return 1 if any(r["broken"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
