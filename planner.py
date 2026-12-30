from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import model_ir as M

HERE = Path(__file__).resolve().parent
MIB = 1 << 20
PLANES = tuple(p / sum(M.FORMATS["PLANES_2_2"].planes) for p in M.FORMATS["PLANES_2_2"].planes)
ROW_CLASSES = (1, 4, 8, 16, 24)


def interp(table, x):
    if x <= table[0][0]:
        return table[0][1]
    for (a, u), (b, v) in zip(table, table[1:]):
        if x <= b:
            return u + (v - u) * (x - a) / (b - a)
    return table[-1][1]


def expected_max(times):
    top, spread = max(m for m, _ in times), max(s for _, s in times)
    if spread < 1e-9:
        return top
    low, n = top - 4 * spread, 48
    step, total = (max(m + 4 * s for m, s in times) - low) / n, 0.0
    for i in range(n):
        t, inside = low + (i + 0.5) * step, 1.0
        for m, s in times:
            inside *= 0.5 * (1 + math.erf((t - m) / (s * math.sqrt(2)))) if s > 1e-9 else float(t >= m)
        total += (1 - inside) * step
    return low + total


@dataclass(frozen=True)
class Launch:
    rows: int
    cols: int
    blocks_per_wave: int
    groups_per_part: int
    waves: int
    slots: int
    launches: int
    rate: float


@dataclass(frozen=True)
class Work:
    what: str
    other: float = 0.0
    memory: float = 0.0
    compute: float = 0.0

    @property
    def us(self):
        return self.other + max(self.memory, self.compute)


class Card:
    def __init__(self, bus, spec, kernel, clock):
        self.bus, self.spec, self.kernel, self.clock = bus, spec, kernel, clock
        self.mem_mhz = spec["mem_mhz"][clock]
        self.simds = spec["simd32"]
        self.full = kernel["gemv"]["saturating_waves_per_simd"] * self.simds
        self.stream = spec["stream_gbs"][clock] * 1e3
        cache = spec["infinity_cache"]
        self.cache, self.cache_bytes = cache["warm_gbs"] * 1e3, cache["survives_mib"] * MIB
        self.link = spec["link"]["gbs"] * 1e3
        self.usable = spec["usable_mib"] * MIB
        self.pace = kernel["compute_by_clock"][clock]
        self.shapes = {}

    def slots(self, vgprs):
        return self.simds * next(w for v, w in self.kernel["waves_by_vgprs"] if vgprs <= v)

    def crowding(self, waves, slots):
        sweeps, left = divmod(waves, slots)
        return (sweeps * slots + (max(left, self.full) if left else 0)) / waves

    def launch(self, rows, cols, batch, resident):
        key = (rows, cols, batch > 16, resident)
        if key not in self.shapes:
            self.shapes[key] = self._launch(*key)
        return self.shapes[key]

    def _launch(self, rows, cols, double, resident):
        g = self.kernel["gemv"]
        groups, blocks = max(1, math.ceil(cols / g["group_cols"])), math.ceil(rows / g["block_rows"])
        best = None
        for r in (1, 2):
            registers = g["vgprs"]["32" if double else "16"][str(r)]
            if resident and registers > g["resident_vgprs"]:
                continue
            slots = self.slots(g["resident_vgprs"] if resident else registers)
            lines = math.ceil(blocks / r)
            for part in range(1, groups + 1):
                columns = groups // part
                if groups % part or columns > slots:
                    continue
                launches = math.ceil(lines / (slots // columns))
                waves = math.ceil(lines / launches) * columns
                rate = 1.0 if resident else 1 / (self.crowding(waves, slots) * (g["two_block_cost"] if r == 2 else 1.0))
                score = (-launches, waves, -part) if resident else (-launches, round(rate, 4), part)
                if best is None or score > best[0]:
                    best = score, Launch(int(rows), int(cols), r, part, waves, slots, launches, rate)
        return best[1]

    def touch(self, nbytes):
        return nbytes / (self.cache if nbytes <= self.cache_bytes else self.stream)

    def macs(self, batch, integer):
        return (interp(self.spec["int8_tmacs"]["rows"], batch) if integer else self.spec["float_tmacs"]) * self.pace * 1e6

    def product(self, rows, cols, quant, batch, resident):
        g = self.kernel["gemv"]
        wide = batch > g["widest_streaming_rows"]
        shape = None if wide else self.launch(rows, cols, batch, resident)
        rate, launches = (1.0, 1) if wide else (shape.rate, shape.launches)
        memory = quant.bytes(rows * cols) / (self.stream * interp(g["stream_share"], batch) * rate)
        compute = rows * cols * batch / (self.macs(batch, quant.integer) * rate)
        return Work("weights", self.touch(batch * (cols + 4 * rows)) + launches * self.kernel["gap_us"], memory, compute), shape


class Machine:
    def __init__(self, profile=None, clock=None, respect_overrides=True):
        self.hw = profile or json.loads((HERE / "hw_profile.json").read_text(encoding="utf-8"))
        self.clock = clock or self.hw["clock"]["now"]
        self.respect_overrides = respect_overrides
        self.cards = {
            int(b): Card(
                int(b),
                s,
                self.hw["kernel"],
                s.get("clock_override", self.clock) if (respect_overrides and self.clock == "tuned") else self.clock,
            )
            for b, s in self.hw["cards"].items()
        }
        self.p2p = self.hw["links"]["p2p"]["enabled"]

    def tier_cfg(self):
        return self.hw.get("tiers", {})

    def h2d_gbs(self, cards):
        t2 = self.tier_cfg().get("tier2", {}).get("h2d_priority_stream")
        if t2:
            per = t2.get("per_card_effective_gbs", {})
            total = sum(float(per.get(str(b), self.cards[b].link / 1e3 * 0.9)) for b in cards)
            return min(float(t2.get("host_ddr4_ceiling_gbs", total)), total)
        ram_cap = float(self.hw["ram"]["gbs"]) * 0.9
        return min(ram_cap, sum(self.cards[b].link / 1e3 * 0.9 for b in cards))

    def nvme_gbs(self, striped=False):
        t3 = self.tier_cfg().get("tier3", {})
        if striped:
            sa = t3.get("striped_array", {})
            c_gbs = float(sa.get("c_nvme_gbs", self.hw["ssd"]["C"]["gbs"]))
            a_gbs = float(sa.get("a_sata_physical_gbs", self.hw["ssd"]["A"].get("physical_sata_gbs", self.hw["ssd"]["A"]["gbs"])))
            ratio = sa.get("weighted_ratio_c_a")
            if ratio and len(ratio) == 2 and ratio[0] > 0 and ratio[1] > 0:
                return min(c_gbs / float(ratio[0]), a_gbs / float(ratio[1]))
            return float(sa.get("combined_gbs", c_gbs))
        return float(t3.get("nvme_iocp", {}).get("gbs_c", self.hw["ssd"]["C"]["gbs"]))

    def storage_policy(self):
        sa = self.tier_cfg().get("tier3", {}).get("striped_array", {})
        c_gbs = float(sa.get("c_nvme_gbs", self.hw["ssd"]["C"]["gbs"]))
        a_phys = float(sa.get("a_sata_physical_gbs", self.hw["ssd"]["A"].get("physical_sata_gbs", self.hw["ssd"]["A"]["gbs"])))
        a_leg = float(sa.get("a_sata_legacy_gbs", self.hw["ssd"]["A"]["gbs"]))
        ratio = sa.get("weighted_ratio_c_a", [round(c_gbs / (c_gbs + a_phys), 2), round(a_phys / (c_gbs + a_phys), 2)])
        eq_phys = round(2.0 * min(c_gbs, a_phys), 2)
        eq_leg = round(2.0 * min(c_gbs, a_leg), 2)
        weighted_phys = round(min(c_gbs / float(ratio[0]), a_phys / float(ratio[1])), 2)
        return {
            "urgent_drive": sa.get("urgent_drive", "C"),
            "overflow_drive": sa.get("overflow_drive", "A"),
            "c_nvme_gbs": c_gbs,
            "a_sata_physical_gbs": a_phys,
            "a_sata_legacy_gbs": a_leg,
            "equal_50_50_straggler_gbs": eq_phys,
            "equal_50_50_legacy_gbs": eq_leg,
            "weighted_ratio_c_a": [float(ratio[0]), float(ratio[1])],
            "weighted_bulk_gbs": weighted_phys,
            "equal_stripe_slower_than_c": eq_phys < c_gbs and eq_leg < c_gbs,
        }

    def wire12b_cfg(self):
        return self.tier_cfg().get("tier2", {}).get("wire12b", {"bytes_per_elem": 1.5, "fp16_bytes_per_elem": 2.0, "int8_bytes_per_elem": 1.03, "threshold_link_gbs": 7.0, "min_rows": 4, "pack_overhead_us": 2.5})

    def zero_skip_cfg(self):
        return self.tier_cfg().get("tier2", {}).get("cpu_zero_skip_avx_vnni", {"zero_skip_gain_default": 1.0, "zero_skip_gain_sparse": 1.65, "stream_gbs": self.hw["cpu"]["cold_expert_gbs"]})

    def latency(self, a, b, tapped):
        return self.hw["links"]["ram"]["latency_us"]["%d-%d" % (min(a, b), max(a, b))]["tapped" if tapped else "untapped"]

    def ram_hop(self, a, b, nbytes, tapped=True):
        return self.latency(a, b, tapped) + nbytes / self.cards[a].link + nbytes / self.cards[b].link

    def ram_swap_us(self, a, b, nbytes, tapped=True):
        edge = "%d-%d" % (min(a, b), max(a, b))
        swaps = self.hw["links"]["ram"].get("swap_us", {}).get(edge, {})
        table = swaps.get("tapped") if tapped else swaps.get("untapped")
        if table and 0 < nbytes <= table[-1][0]:
            return interp(table, nbytes)
        if not tapped:
            return self.latency(a, b, False) + 2 * nbytes / self.cards[a].link + 2 * nbytes / self.cards[b].link
        if table:
            slope = (table[-1][1] - table[-2][1]) / (table[-1][0] - table[-2][0])
            return table[-1][1] + (nbytes - table[-1][0]) * slope
        return self.latency(a, b, True) + 2 * nbytes / self.cards[a].link + 2 * nbytes / self.cards[b].link

    def p2p_swap_us(self, a, b, nbytes):
        p = self.hw["links"]["p2p"]
        if "%d-%d" % (min(a, b), max(a, b)) not in p["edges"]:
            return math.inf
        table = p.get("peer_channel", {}).get("swap_us_tapped") or p.get("swap_us_tapped")
        if table and nbytes <= table[-1][0]:
            return p["tapped_latency_us"] if nbytes <= 0 else interp(table, nbytes)
        return p["tapped_latency_us"] + 2 * nbytes / (p["gbs_bidir_total"] * 1e3)

    def p2p_hop(self, a, b, nbytes, duplex=False):
        p = self.hw["links"]["p2p"]
        if "%d-%d" % (min(a, b), max(a, b)) not in p["edges"]:
            return math.inf
        if duplex and nbytes > 0:
            return self.p2p_swap_us(a, b, nbytes)
        return p["tapped_latency_us"] + nbytes / (p["gbs_unidir"] * 1e3)

    def edge(self, a, b, nbytes, tapped=True, duplex=False):
        ram = self.ram_swap_us(a, b, nbytes, tapped) if duplex else self.ram_hop(a, b, nbytes, tapped)
        peer = self.p2p_hop(a, b, nbytes, duplex=duplex)
        out = {"from": a, "to": b, "bytes": int(nbytes), "path": "p2p" if self.p2p and peer < ram else "ram", "ram_us": round(ram, 1)}
        if duplex:
            out["duplex"] = True
        if peer < math.inf:
            out["p2p_us"] = round(peer, 1)
            out["p2p_duplex_us"] = round(self.p2p_swap_us(a, b, nbytes), 1)
            out["ddr4_immune"] = bool(self.hw["links"]["p2p"].get("ddr4_immune", False))
            out["faster_with_link"] = peer < ram
        return out


@dataclass(frozen=True)
class Placement:
    cards: tuple
    heads: dict = field(default_factory=dict)
    split_out: tuple = ()
    aside: dict = field(default_factory=dict)
    ffn: dict = field(default_factory=dict)
    head: dict = field(default_factory=dict)
    experts: dict = field(default_factory=dict)
    ram: tuple = (0,)
    ssd: int = 0
    planes: str = "exact"
    runtime: object = "resident"
    tapped: bool = True
    ahead: bool = True
    logits: str = "top"
    dense_stream: bool = False
    vram_layers: tuple = ()
    ram_layers: tuple = ()
    nvme_layers: tuple = ()
    kv_offloaded: bool = False
    keep_l0: bool = False

    @property
    def hub(self):
        return self.cards[0]

    def mode(self, bus):
        return self.runtime if isinstance(self.runtime, str) else self.runtime[bus]


class Step:
    def __init__(self, ir, machine, place, rows, ctx=2048, cold=None, locality=1.0, caution=1.0):
        self.ir, self.machine, self.place, self.rows, self.ctx = ir, machine, place, rows, ctx
        self.cold, self.locality, self.caution = cold, locality, caution
        self.kernel, self.cpu, self.cards = machine.hw["kernel"], machine.hw["cpu"], machine.cards
        self.wide = rows > self.kernel["gemv"]["widest_streaming_rows"]
        self.hub = place.hub
        self.vram_layer_set = set(place.vram_layers) if place.dense_stream else None
        self.ram_layer_set = set(place.ram_layers) if place.dense_stream else set()
        self.nvme_layer_set = set(place.nvme_layers) if place.dense_stream else set()
        self.launches, self.flows = {}, {}
        self.clear()

    def clear(self):
        self.at, self.idle = defaultdict(float), defaultdict(float)
        self.spent = defaultdict(lambda: defaultdict(float))
        self.ready = self.bell = 0.0
        self.part = ""

    def resident(self, bus):
        return self.place.mode(bus) == "resident"

    def run(self, who, work, after=0.0):
        wait = after - self.at[who]
        if wait > 0:
            self.spent[who]["wait for " + self.part] += wait
            self.at[who] = after
            self.idle[who] += wait
        us = work.us
        if work.memory and self.place.ahead:
            card = self.cards[who]
            early = min(self.idle[who], work.memory, card.cache_bytes / card.stream)
            us = work.other + max(work.memory - self.kernel["read_ahead"] * early * (1 - card.stream / card.cache), work.compute)
            self.idle[who] = max(0.0, self.idle[who] - work.memory)
        elif work.what != "cold" and self.resident(who):
            self.idle[who] += us
        self.at[who] += us
        self.spent[who][self.part] += us
        return self.at[who]

    def small(self, bus, n=1, floats=0, us=0.0, what="phases"):
        return Work(what, n * self.kernel["phase_us"][self.place.mode(bus)] + self.cards[bus].touch(4 * floats * self.rows) + us)

    def merge(self, bus):
        return Work("phases", self.kernel["gap_us"]) if self.resident(bus) else self.small(bus)

    def product(self, bus, name, rows, cols, quant):
        work, shape = self.cards[bus].product(rows, cols, quant, self.rows, self.resident(bus))
        if shape:
            self.launches[bus, name, shape.rows, shape.cols] = shape
        return work

    def stack(self, bus, mats):
        by_width = {}
        for name, rows, cols, quant in mats:
            if rows > 0 and cols > 0:
                by_width.setdefault(cols, []).append((name, rows, quant))
        works = []
        for cols, parts in by_width.items():
            rows = sum(r for _, r, _ in parts)
            quant = M.Quant("", sum(r * q.bits for _, r, q in parts) / rows, all(q.integer for _, _, q in parts))
            works.append(self.product(bus, "+".join(dict.fromkeys(n for n, _, _ in parts)), rows, cols, quant))
        return works

    def wire(self, quant, n):
        return (1.03 if quant.integer else 2.0) * n * self.rows

    def cross(self, a, b, nbytes, making=0.0):
        self.flows[a, b] = max(nbytes, self.flows.get((a, b), 0))
        m, hidden = self.machine, max(making, self.kernel["phase_us"][self.place.mode(a)])
        if m.p2p and m.p2p_hop(a, b, nbytes) < m.ram_hop(a, b, nbytes, self.place.tapped):
            return m.p2p_hop(a, b, 0) + max(0.0, nbytes / (m.hw["links"]["p2p"]["gbs_unidir"] * 1e3) - hidden)
        return m.latency(a, b, self.place.tapped) + max(0.0, nbytes / m.cards[a].link - hidden) + nbytes / m.cards[b].link

    def lane(self, bus, after, inbound, works, outbound):
        begin = after + self.cross(self.hub, bus, inbound)
        for work in works:
            self.run(bus, work, begin)
        return self.at[bus] + self.cross(bus, self.hub, outbound, works[-1].us if self.wide else 0.0)

    def join(self, arrivals):
        if arrivals:
            self.run(self.hub, Work("phases", self.caution * self.kernel["fork_us"][self.place.mode(self.hub)]), max(arrivals))

    def residual(self, op):
        for m in op.read + op.write:
            self.run(self.hub, self.product(self.hub, m.name, m.rows, m.cols, replace(m.quant, integer=False)))
        self.run(self.hub, self.small(self.hub, 1, self.ir.dim * (2 * op.streams + 1)))
        self.ready = self.at[self.hub]

    def mixer_works(self, op, bus, heads, with_out):
        share, card = heads / op.heads, self.cards[bus]
        mats = []
        for m in op.proj:
            if self.place.aside.get(m.name, bus) == bus:
                mats.append((m.name, m.rows * share_of(op, m, heads), m.cols, m.quant))
        works = self.stack(bus, mats)
        if isinstance(op, M.Attention):
            compute = self.rows * op.macs(self.ctx) * share / (card.spec["attention_tmacs"] * card.pace * 1e6)
            memory = (op.scored(self.ctx) * op.cell_bytes() * share + op.index_cells(self.ctx) * op.index_dim) / card.stream
            works.append(self.small(bus, 5 if op.index_heads else 4, op.q_heads * share * op.key_dim, max(compute, memory), "kv"))
        else:
            r = self.kernel["recurrence"]
            size = op.elements * share / r["state_elements"]
            rows = self.rows * op.steps * r["wide_row_us" if self.wide else "row_us"]
            works.append(self.small(bus, 1, 0, r["state_us"] * size + rows, "state"))
        if with_out:
            works.append(self.product(bus, op.out.name, op.out.rows, op.out.cols * share, op.out.quant))
        return works

    def mixer(self, op, name):
        hub, dim = self.hub, self.ir.dim
        heads = self.place.heads.get(name) or {hub: op.heads}
        halves = name in self.place.split_out and sum(1 for n in heads.values() if n) > 1
        inbound, arrivals = self.wire(op.proj[0].quant, dim), []
        for bus, n in heads.items():
            if bus != hub and n:
                outbound = self.wire(op.out.quant, dim) if halves else 2 * op.out.cols * n / op.heads * self.rows
                arrivals.append(self.lane(bus, self.ready, inbound, self.mixer_works(op, bus, n, halves), outbound))
        aside = [(self.place.aside[m.name], m) for m in op.proj if self.place.aside.get(m.name, hub) != hub]
        for bus, m in aside:
            arrivals.append(self.lane(bus, self.ready, inbound, [self.product(bus, m.name, m.rows, m.cols, m.quant)], 2 * m.rows * self.rows))
        for work in self.mixer_works(op, hub, heads[hub], halves):
            self.run(hub, work)
        if len(arrivals) > len(aside):
            self.join(arrivals)
        elif arrivals:
            self.run(hub, self.merge(hub), max(arrivals))
        if not halves:
            self.run(hub, self.product(hub, op.out.name, op.out.rows, op.out.cols, op.out.quant))

    def ffn_works(self, op, bus, rows):
        up, down = op.up[0], op.down
        return [] if not rows else [
            self.product(bus, up.name, rows * len(op.up), up.cols, up.quant),
            self.small(bus, 2 if up.quant.integer else 1, rows * (len(op.up) + 1)),
            self.product(bus, down.name, down.rows, rows, down.quant),
        ]

    def feed_forward(self, op, role):
        hub, dim = self.hub, self.ir.dim
        rows = self.place.ffn.get(role) or {hub: op.rows}
        inbound, outbound = self.wire(op.up[0].quant, dim), self.wire(op.down.quant, dim)
        arrivals = [self.lane(bus, self.ready, inbound, self.ffn_works(op, bus, n), outbound) for bus, n in rows.items() if bus != hub and n]
        for work in self.ffn_works(op, hub, rows[hub]):
            self.run(hub, work)
        self.join(arrivals)

    def route(self, op):
        hub, r = self.hub, self.kernel["router"]
        for work in self.stack(hub, [(m.name, m.rows, m.cols, m.quant) for m in (op.proj, op.reduce) if m]):
            self.run(hub, work)
        rank = self.machine.hw["kernel"]["router"].get("flat_us") or self.rows * op.experts / 256 * r["wide_row_us" if self.wide else "row_us"]
        self.run(hub, Work("phases", rank))
        self.bell = self.at[hub]

    def misses(self, op, held):
        t, share = self.ir.trace, held / self.ir.expert_count
        if self.wide:
            return 1 - share ** t.get("static_reach", 1.0)
        return min(1.0, interp(t.get("miss") or [[0, 1], [1, 0]], share) * t.get("cold_over_ideal", 1.0) * self.locality)

    def picks(self, op):
        layers, total = self.ir.expert_layers, self.ir.expert_count
        cards = sum(self.place.experts.values())
        outside = (total - cards) / layers
        wanted = op.top_k * self.rows
        if self.wide:
            touched = op.count * self.reach(wanted / op.count)
            miss = self.misses(op, cards) if outside else 0.0
            cold = outside * self.reach(wanted * miss / outside) if outside else 0.0
            return touched - cold, cold, wanted * miss
        distinct = min(op.count, op.top_k * self.rows ** self.ir.trace.get("distinct_exponent", 0.73))
        if not outside:
            return distinct, 0.0, 0.0
        pairs = self.cold / max(1, len(self.ir.expert_visits)) if self.cold is not None else min(1.0, self.misses(op, cards) * self.rows ** (self.ir.trace.get("cold_rows_exponent", 1.0) - 1)) * wanted
        cold = pairs * distinct / wanted
        return distinct - cold, cold, pairs

    def reach(self, load):
        k = self.kernel["router"]["tail_shape"]
        return 1 - (1 + load / k) ** -k

    def disk(self, op, cold):
        if not self.place.ssd:
            return 0.0
        cards, first = sum(self.place.experts.values()), 1e-9
        first += self.misses(op, cards)
        shares = PLANES if len(self.place.ram) > 1 else (1.0,)
        reads = zip(self.place.ram, shares[:1] if self.place.planes == "draft" else shares)
        return sum(cold * min(1.0, self.misses(op, cards + n) / first) * op.bytes * share for n, share in reads)

    def experts(self, op):
        hub = self.hub
        warm, cold, pairs = self.picks(op)
        inner, total = op.up[0].cols, sum(self.place.experts.values())
        wanted, rate = op.top_k * self.rows - pairs, interp(self.kernel["gemv"]["stream_share"], self.rows)
        shared = (self.place.ffn.get("shared") or {hub: op.shared.rows}) if op.shared else {}
        dim, depth, times = self.ir.dim, wanted / max(warm, 1e-9), []
        for bus, n in self.place.experts.items():
            p, card, rows = n / total, self.cards[bus], shared.get(bus, 0)
            each = op.bytes / (card.stream * rate)
            routed = Work("experts", 0.0, each * warm * p, wanted * p * op.weights / card.macs(depth, op.down.quant.integer))
            sigma = each * math.sqrt(warm * p * (1 - p)) * (routed.memory >= routed.compute)
            alone = [self.small(bus, 1, 0, 2 * self.kernel["gap_us"]), routed]
            if bus == hub:
                for work in self.ffn_works(op.shared, hub, rows) + [routed] if rows else alone:
                    self.run(hub, work)
                times.append((self.at[hub], sigma))
                continue
            tasks = []
            if n:
                tasks.append((self.bell, self.wire(op.up[0].quant, inner) + 8 * wanted, alone, 2 * inner * self.rows, sigma))
            if rows:
                tasks.append((self.ready, self.wire(op.shared.up[0].quant, dim), self.ffn_works(op.shared, bus, rows), self.wire(op.shared.down.quant, dim), 0.0))
            for after, inbound, works, outbound, spread in sorted(tasks, key=lambda t: t[0]):
                times.append((self.lane(bus, after, inbound, works, outbound), spread))
        if cold > 0:
            times.append(self.cold_lane(op, cold, pairs))
        if len(times) > 1:
            self.run(hub, self.merge(hub), expected_max([(self.at[hub], 0.0)] + times))
        if any(rows for bus, rows in shared.items() if bus != hub):
            self.join([self.at[hub]])
        if op.restore:
            m = op.restore
            self.run(hub, self.product(hub, m.name, m.rows, m.cols, m.quant))
            self.run(hub, self.small(hub))

    def cold_lane(self, op, cold, pairs):
        each = op.bytes * op.read_share * (PLANES[0] if self.place.planes == "draft" else 1.0) / (self.cpu["cold_expert_gbs"] * 1e3)
        compute = pairs * op.weights * op.read_share / (self.cpu["lane_tmacs"] * 1e6) if self.wide else 0.0
        disk = self.disk(op, cold) / (self.machine.hw["ssd"]["C"]["gbs"] * 1e3)
        wake = min(self.machine.latency(a, b, self.place.tapped) for a, b in itertools.combinations(sorted(self.cards), 2))
        work = Work("cold", self.cpu["cold_layer_us"] * (1 - math.exp(-cold)) + max(cold * each, compute) + disk)
        return self.run("cpu", work, self.bell + wake) + wake, (each + disk / cold) * math.sqrt(cold)

    def layer(self, layer):
        for op in layer.ops:
            self.part = op.kind if isinstance(op, (M.Attention, M.Recurrence)) else "ffn" if isinstance(op, M.FeedForward) else type(op).__name__.lower()
            if isinstance(op, M.Residual):
                self.residual(op)
            elif isinstance(op, (M.Attention, M.Recurrence)):
                self.mixer(op, layer.name)
            elif isinstance(op, M.FeedForward):
                self.feed_forward(op, "shared" if op.down.name.startswith("shared") else "ffn")
            elif isinstance(op, M.Router):
                self.route(op)
            elif isinstance(op, M.Experts):
                self.experts(op)
            elif isinstance(op, M.MatMul):
                self.run(self.hub, self.product(self.hub, op.name, op.rows, op.cols, op.quant))

    def steady(self, layer):
        self.clear()
        self.layer(layer)
        self.layer(layer)
        begin, before = self.at[self.hub], {w: dict(t) for w, t in self.spent.items()}
        self.layer(layer)
        spent = {w: {k: v - before.get(w, {}).get(k, 0.0) for k, v in t.items()} for w, t in self.spent.items()}
        return self.at[self.hub] - begin, spent

    def lm_head(self):
        self.clear()
        self.part = "head"
        m, screen = self.ir.head.proj, self.ir.head.screen
        ends = []
        for bus, n in (self.place.head or {self.hub: m.rows}).items():
            if not n:
                continue
            end = self.run(bus, self.product(bus, m.name, n, m.cols, screen or m.quant)) + self.small(bus, 2 if screen else 1).us
            if self.place.logits == "full":
                end += 2 * n * self.rows / self.cards[bus].link
            if bus != self.hub:
                end += self.machine.ram_hop(self.hub, bus, self.wire(m.quant, m.cols), self.place.tapped) + self.machine.latency(self.hub, bus, self.place.tapped)
            ends.append(end)
        return max(ends)

    def fixed(self):
        return self.kernel["launch_to_first_store_us"] + self.kernel["sync_return_us"] + (self.kernel["wide_moe_chunk_us"] if self.wide and self.ir.experts else 0.0)

    def stream_layer_us(self, layer_idx, layer, gpu_us):
        overlap = float(self.machine.tier_cfg().get("tier2", {}).get("h2d_priority_stream", {}).get("overlap_compute_factor", 0.85))
        h2d_gbs = max(1e-6, self.machine.h2d_gbs(self.place.cards))
        kv_us = 0.0
        if self.place.kv_offloaded:
            attn = layer.first(M.Attention)
            if attn:
                kv_us = attn.scored(self.ctx) * attn.cell_bytes() / (self.machine.hw["ram"]["gbs"] * 1e3)
        if layer_idx in self.ram_layer_set:
            h2d_us = layer.dense_bytes / (h2d_gbs * 1e3)
            wait = max(gpu_us, h2d_us) + (1.0 - overlap) * min(gpu_us, h2d_us) + kv_us
            return wait, "ram_stream"
        if layer_idx in self.nvme_layer_set:
            h2d_us = layer.dense_bytes / (h2d_gbs * 1e3)
            nvme_us = layer.dense_bytes / (max(1e-6, self.machine.nvme_gbs(False)) * 1e3)
            io_us = max(h2d_us, nvme_us)
            wait = max(gpu_us, io_us) + (1.0 - overlap) * min(gpu_us, io_us) + kv_us
            return wait, "nvme_stream"
        return gpu_us + kv_us, "vram_layers"

    def report(self, head=True):
        total, hub, busy = 0.0, defaultdict(float), defaultdict(float)
        if self.place.dense_stream:
            cache = {}
            for layer in self.ir.kinds:
                cache[layer.name] = self.steady(layer)
            for idx in self.ir.layer_visit:
                layer = self.ir.layers[idx]
                gpu_us, spent = cache[layer.name]
                us, bucket = self.stream_layer_us(idx, layer, gpu_us)
                total += us
                hub[bucket] += us / 1e3
                for who, tags in spent.items():
                    for what, v in tags.items():
                        if not what.startswith("wait"):
                            busy[who] += v
        else:
            for layer, n in self.ir.visit_kinds.items():
                us, spent = self.steady(layer)
                total += n * us
                for who, tags in spent.items():
                    for what, v in tags.items():
                        if who == self.hub:
                            hub[what] += n * v / 1e3
                        if not what.startswith("wait"):
                            busy[who] += n * v
        if head:
            us = self.lm_head()
            hub["head"] = us / 1e3
            total += us
        hub["launch"] = self.fixed() / 1e3
        total += self.fixed()
        return {"rows": self.rows, "ms": total / 1e3, "hub_ms": dict(hub), "busy": {w: v / total for w, v in busy.items()}}


def share_of(op, matrix, heads):
    if matrix.split == "heads":
        return heads / op.heads
    if matrix.split == "kv":
        return math.ceil(heads * op.kv_heads / op.heads) / op.kv_heads
    return 1.0


def holdings(ir, place, ctx):
    held = {b: defaultdict(float) for b in place.cards}
    hub = place.hub
    vram_set = set(place.vram_layers) if place.dense_stream else None
    link_map = {3: 26.5, 6: 6.8, 12: 3.4}
    for idx, layer in enumerate(ir.layers):
        n_visits = sum(1 for v in ir.layer_visit if v == idx)
        keep_dense = (vram_set is None) or (idx in vram_set)
        for op in layer.ops:
            if isinstance(op, (M.Attention, M.Recurrence)):
                for bus, h in (place.heads.get(layer.name) or {hub: op.heads}).items():
                    if h:
                        if keep_dense:
                            for m in op.proj:
                                held[place.aside.get(m.name, bus)]["dense"] += m.bytes * share_of(op, m, h)
                            held[bus if layer.name in place.split_out else hub]["dense"] += op.out.bytes * h / op.heads
                        if not place.kv_offloaded:
                            held[bus]["state"] += n_visits * op.store_bytes(ctx) * (share_of(op, M.MatMul("", 1, 1, op.out.quant, "kv"), h) if isinstance(op, M.Attention) else h / op.heads)
                        else:
                            held[bus]["state"] += n_visits * op.store_bytes(min(ctx, 2048)) * (share_of(op, M.MatMul("", 1, 1, op.out.quant, "kv"), h) if isinstance(op, M.Attention) else h / op.heads)
                continue
            wide = op if isinstance(op, M.FeedForward) else op.shared if isinstance(op, M.Experts) else None
            if keep_dense:
                if wide:
                    for bus, rows in (place.ffn.get("shared" if isinstance(op, M.Experts) else "ffn") or {hub: wide.rows}).items():
                        held[bus]["dense"] += sum(m.bytes for m in wide.up + (wide.down,)) * rows / wide.rows
                else:
                    held[hub]["dense"] += sum(m.bytes for m in M.matmuls(op))
                if isinstance(op, M.Experts) and op.restore:
                    held[hub]["dense"] += op.restore.bytes
    if place.dense_stream and (place.ram_layers or place.nvme_layers):
        max_layer = max(l.dense_bytes for l in ir.layers)
        ring_total = 2 * max_layer
        wsum = sum(link_map.get(b, 3.4) for b in place.cards)
        for b in place.cards:
            held[b]["stream_ring"] += ring_total * link_map.get(b, 3.4) / wsum
    m, screen = ir.head.proj, ir.head.screen
    for bus, rows in (place.head or {hub: m.rows}).items():
        held[bus]["head"] += (m.bytes + (screen.bytes(m.weights) if screen else 0)) * rows / m.rows
    return held


def bare(ir):
    layers = []
    for layer in ir.layers:
        ops = []
        for op in layer.ops:
            ops += [o for o in (op.shared, op.restore) if o] if isinstance(op, M.Experts) else [op]
        layers.append(M.Layer(layer.name, tuple(ops)))
    return replace(ir, layers=tuple(layers))


class Planner:
    SCRATCH = 512 * MIB
    LANE, SPLIT_OUT, CAUTION = 0.001, 0.02, 2.0
    CHUNKS = (128, 256, 512, 1024, 2048, 4096, 8192)

    def __init__(self, ir, machine, cards=None, rows=None, ctx=131072, near=2048, prompt=16384, planes="exact", tapped=True, locality=1.0, k=1, max_tier=None):
        self.ir, self.machine, self.ctx, self.near, self.prompt = ir.looped(k), machine, ctx, near, prompt
        self.k = k
        self.cards = tuple(cards or (b for b, c in machine.cards.items() if c.spec["in_use"]))
        self.rows = rows or ir.trace.get("rows", 1)
        self.planes, self.tapped, self.locality = planes, tapped, locality
        if max_tier is None:
            self.max_tier = 3 if (ir.experts or ir.trace.get("allow_offload")) else 1
        else:
            self.max_tier = int(max_tier)
        self.seen, self.pools = {}, {}

    def ram_budget(self):
        r = self.machine.hw["ram"]
        return (r["free_at_start_mib"] - r["reserve_mib"]) * MIB - self.SCRATCH - sum(t.bytes for t in self.ir.embeddings)

    def free(self, place):
        held = holdings(self.ir, place, self.ctx)
        return {b: self.machine.cards[b].usable - self.SCRATCH - sum(held[b].values()) for b in place.cards}

    def stock(self, place):
        free, e = self.free(place), self.ir.experts
        over = sum(max(0.0, -v) for v in free.values())
        if not e or over:
            return replace(place, experts={}, ram=(0,), ssd=0), over
        total = self.ir.expert_count
        room = {b: int(max(0, v) // e.bytes) for b, v in free.items()}
        if sum(room.values()) >= total:
            want = place.experts if sum(place.experts.values()) == total else {b: total * self.machine.cards[b].stream for b in room}
            scale = sum(want.values())
            put = {b: min(room[b], int(total * want.get(b, 0) / scale)) for b in room}
            for b in sorted(room, key=lambda b: put[b] - room[b]):
                put[b] += min(room[b] - put[b], total - sum(put.values()))
            return replace(place, experts=put, ram=(0,), ssd=0), 0.0
        room = {b: n - n % 4 for b, n in room.items()}
        held = sum(room.values())
        if held not in self.pools:
            self.pools[held] = self.behind(replace(place, experts=room), total - held)
        ram, ssd = self.pools[held]
        return replace(place, experts=room, ram=ram, ssd=ssd, planes=self.planes), 0.0

    def behind(self, place, rest):
        e, budget = self.ir.experts, self.ram_budget()
        whole = min(rest, int(budget // e.bytes))
        if whole == rest or self.planes == "none":
            return (whole,), rest - whole
        a, b = (e.bytes * share for share in PLANES)
        if self.planes == "draft":
            first = min(rest, int(budget // a))
            return (first, min(first, int((budget - first * a) // b))), rest - first
        step = Step(self.ir, self.machine, place, self.rows, self.near, None, self.locality)
        ways = [((whole,), rest - whole)]
        for k in range(33):
            both = int(whole * k / 32)
            first = min(rest, both + int((budget - both * e.bytes) // a))
            ways.append(((first, both), rest - first))

        def read(way):
            step.place = replace(place, ram=way[0], ssd=way[1])
            return step.disk(e, 1.0)

        return min(ways, key=read)

    def cost(self, place):
        place, over = self.stock(place)
        step, total = Step(self.ir, self.machine, place, self.rows, self.near, None, self.locality, self.CAUTION), 0.0
        shared = repr((place.cards, place.split_out, place.aside, place.experts, place.ram, place.ssd))
        for layer, n in self.ir.visit_kinds.items():
            key = (layer.name, shared, repr(place.heads.get(layer.name)), repr(place.ffn))
            if key not in self.seen:
                self.seen[key] = step.steady(layer)[0]
            total += n * self.seen[key]
        lanes = len(place.aside) + sum(1 for split in [*place.heads.values(), *place.ffn.values(), place.head] for b, n in split.items() if n and b != place.hub)
        halves = sum(n for layer, n in self.ir.visit_kinds.items() if layer.name in place.split_out) / len(self.ir.visits)
        return over, (total + step.lm_head()) * (1 + self.LANE * lanes + self.SPLIT_OUT * halves)

    def knobs(self):
        for layer in self.ir.kinds:
            for op in layer.ops:
                if isinstance(op, M.Attention):
                    yield "heads", layer.name, op.heads, op.q_heads // op.kv_heads if op.kv_heads > 1 else max(1, op.q_heads // 8)
                elif isinstance(op, M.Recurrence):
                    yield "heads", layer.name, op.heads, max(1, op.heads // 16)
                elif isinstance(op, M.FeedForward):
                    yield "ffn", "ffn", op.rows, self.machine.hw["kernel"]["gemv"]["ffn_unit_rows"]
                elif isinstance(op, M.Experts) and op.shared:
                    yield "ffn", "shared", op.shared.rows, self.machine.hw["kernel"]["gemv"]["ffn_unit_rows"]
        yield "head", None, self.ir.head.proj.rows, 256
        if self.ir.experts and not self.stock(Placement(self.cards))[0].ram[0]:
            yield "experts", None, self.ir.expert_count, 64

    def put(self, place, field_name, key, split):
        return replace(place, **{field_name: {**getattr(place, field_name), key: split} if key else split})

    def starts(self, hub, total, unit):
        units = total // unit
        others = [b for b in self.cards if b != hub]
        for n in range(len(others) + 1):
            for some in itertools.combinations(others, n):
                speed = {b: self.machine.cards[b].stream for b in (hub,) + some}
                split = {b: int(units * v / sum(speed.values())) for b, v in speed.items() if b != hub}
                yield {hub: total - unit * sum(split.values()), **{b: unit * split.get(b, 0) for b in others}}

    def descend(self, place, field_name, key, total, unit, fresh):
        best, low = place, self.cost(place)
        now = getattr(place, field_name)
        now = now.get(key) if key else now
        for split in ([dict(now)] if now else []) + (list(self.starts(place.hub, total, unit)) if fresh or not now else []):
            here = self.put(place, field_name, key, split)
            cost, step = self.cost(here), unit * max(1, 2 ** int(math.log2(max(1, total // unit // 4))))
            while step >= unit:
                moved = False
                for a, b in itertools.permutations(self.cards, 2):
                    if split[a] - step < (unit if a == place.hub and key != "shared" else 0):
                        continue
                    trial = {**split, a: split[a] - step, b: split[b] + step}
                    there = self.put(place, field_name, key, trial)
                    price = self.cost(there)
                    if price < cost:
                        split, here, cost, moved = trial, there, price, True
                if not moved:
                    step //= 2
            if cost < low:
                best, low = here, cost
        return best, low

    def settle(self, place, may_split):
        low, fresh = (math.inf, math.inf), True
        while True:
            before = low
            for field_name, key, total, unit in dict.fromkeys(self.knobs()):
                forms = [place]
                if field_name == "heads" and may_split:
                    others = tuple(k for k in place.split_out if k != key)
                    forms = [replace(place, split_out=others), replace(place, split_out=others + (key,))]
                place, low = min((self.descend(form, field_name, key, total, unit, fresh) for form in forms), key=lambda found: found[1])
            fresh = False
            if low[0] >= before[0] and low[1] >= before[1] * 0.9995:
                return low, place

    def _split_by_speed(self, order, total, unit):
        speeds = {b: self.machine.cards[b].stream for b in order}
        units = total // unit
        scale = sum(speeds.values())
        hub = order[0]
        split = {b: int(units * speeds[b] / scale) for b in order[1:]}
        return {hub: total - unit * sum(split.values()), **{b: unit * split[b] for b in order[1:]}}

    def _split_by_weight(self, order, weights_map, total, unit):
        units = total // unit
        scale = sum(max(0.0, weights_map.get(b, 0.0)) for b in order)
        if scale <= 0:
            return self._split_by_speed(order, total, unit)
        hub = order[0]
        split = {b: int(units * max(0.0, weights_map.get(b, 0.0)) / scale) for b in order[1:]}
        return {hub: total - unit * sum(split.values()), **{b: unit * split[b] for b in order[1:]}}

    def kv_ram_bytes(self, place):
        if not place.kv_offloaded:
            return 0
        total = 0.0
        for idx, layer in enumerate(self.ir.layers):
            n_visits = sum(1 for v in self.ir.layer_visit if v == idx)
            for op in layer.ops:
                if isinstance(op, (M.Attention, M.Recurrence)):
                    total += n_visits * max(0.0, op.store_bytes(self.ctx) - op.store_bytes(min(self.ctx, 2048)))
        return int(total)

    def solve_dense_stream(self, order):
        order[0]
        head_split = self._split_by_speed(order, self.ir.head.proj.rows, 256)
        heads_map = {}
        for layer in self.ir.kinds:
            op = layer.first(M.Attention, M.Recurrence)
            if op:
                unit = op.q_heads // op.kv_heads if isinstance(op, M.Attention) and op.kv_heads > 1 else max(1, op.heads // 8)
                heads_map[layer.name] = self._split_by_speed(order, op.heads, unit)
        ffn_op = next((o for l in self.ir.kinds for o in l.ops if isinstance(o, M.FeedForward)), None)
        ffn_map = {"ffn": self._split_by_speed(order, ffn_op.rows, self.machine.hw["kernel"]["gemv"]["ffn_unit_rows"])} if ffn_op else {}
        kv_offloaded = False
        base = Placement(order, heads=heads_map, ffn=ffn_map, head=head_split, tapped=self.tapped, dense_stream=True, vram_layers=(), ram_layers=tuple(range(len(self.ir.layers))))
        free_base = self.free(base)
        if any(v < 0 for v in free_base.values()):
            kv_offloaded = True
            base = replace(base, kv_offloaded=True)
            free_base = self.free(base)
        if any(v < 0 for v in free_base.values()):
            free_sum = sum(self.machine.cards[b].usable - self.SCRATCH for b in order)
            raise ValueError("%s does not fit on cards %s: %.1f GB too much even with streaming" % (self.ir.name, self.cards, -min(free_base.values()) / 1e9 if free_sum > 0 else 0.0))
        if ffn_op:
            ffn_map = {"ffn": self._split_by_weight(order, free_base, ffn_op.rows, self.machine.hw["kernel"]["gemv"]["ffn_unit_rows"])}
            base = replace(base, ffn=ffn_map)
        vram_layers, overflow = [], []
        keep_l0 = bool(self.machine.tier_cfg().get("tier2", {}).get("keep_l0_default", True))
        for idx in range(len(self.ir.layers)):
            if idx > 0 and overflow:
                overflow.append(idx)
                continue
            trial = replace(base, vram_layers=tuple(vram_layers + [idx]), ram_layers=tuple(overflow or [idx]))
            tf = self.free(trial)
            if all(v >= 0 for v in tf.values()):
                vram_layers.append(idx)
            else:
                overflow.append(idx)
        kv_ram = self.kv_ram_bytes(replace(base, kv_offloaded=kv_offloaded))
        ram_avail = max(0, self.ram_budget() - kv_ram)
        ram_layers, nvme_layers, ram_used = [], [], 0.0
        for idx in overflow:
            need = self.ir.layers[idx].dense_bytes
            if ram_used + need <= ram_avail:
                ram_layers.append(idx)
                ram_used += need
            else:
                nvme_layers.append(idx)
        if nvme_layers and self.max_tier < 3:
            raise ValueError("%s does not fit in tier %d: %.1f GB exceeds VRAM+RAM" % (self.ir.name, self.max_tier, sum(self.ir.layers[i].dense_bytes for i in nvme_layers) / 1e9))
        return replace(
            base,
            vram_layers=tuple(vram_layers),
            ram_layers=tuple(ram_layers),
            nvme_layers=tuple(nvme_layers),
            keep_l0=keep_l0 and (0 in vram_layers),
        )

    def solve(self):
        speeds = {b: self.machine.cards[b].stream for b in self.cards}
        gates = sorted({m.name for l in self.ir.kinds for o in l.ops if isinstance(o, M.Recurrence) for m in o.proj if m.name.endswith("gate")})
        found = []
        for hub in (b for b in self.cards if speeds[b] >= 0.9 * max(speeds.values())):
            order = (hub,) + tuple(b for b in self.cards if b != hub)
            for home in order:
                aside = {name: home for name in gates} if home != hub else {}
                if aside or home == hub:
                    found += [self.settle(Placement(order, aside=aside, tapped=self.tapped), may_split) for may_split in (False, True)]
        (over, _), place = min(found, key=lambda f: f[0])
        if over:
            if not self.ir.experts and self.max_tier >= 2:
                best_hub = max(self.cards, key=lambda b: speeds[b])
                order = (best_hub,) + tuple(b for b in self.cards if b != best_hub)
                return self.solve_dense_stream(order)
            raise ValueError("%s does not fit on cards %s: %.1f GB too much" % (self.ir.name, self.cards, over / 1e9))
        place = self.stock(place)[0]
        return replace(place, split_out=tuple(k for k in place.split_out if sum(1 for n in place.heads[k].values() if n) > 1))

    def predict(self, place, rows, tapped=None):
        if tapped is not None:
            place = replace(place, tapped=tapped)
        return Step(self.ir, self.machine, place, rows, self.near, None, self.locality).report()

    def whole(self, period, fill, chunk):
        return (fill + (math.ceil(self.prompt / chunk) - 1) * period) / 1e3

    def read_split(self, place, chunk):
        step = Step(self.ir, self.machine, place, chunk, self.prompt // 2, None, self.locality)
        ms = step.report(head=False)["ms"]
        flows = [self.machine.edge(a, b, n, self.tapped) for (a, b), n in step.flows.items()]
        return {"mode": "split", "chunk": chunk, "stages": [{"bus": place.hub, "layers": [0, len(self.ir.visits)], "expected_ms": ms}], "edges": flows, "rows_per_s": 1e3 * chunk / ms, "prompt_ms": self.whole(1e3 * ms, 1e3 * ms, chunk)}

    def alone(self, bus, chunk):
        ir = bare(self.ir)
        step = Step(ir, self.machine, Placement((bus,), tapped=self.tapped), chunk, self.prompt // 2)
        return {layer.name: step.steady(layer)[0] for layer in ir.kinds}

    def extra(self, place):
        ir, out = bare(self.ir), {}
        for b in place.cards:
            each = {}
            for layer in ir.kinds:
                one = replace(ir, layers=(layer,), layer_visit=(0,))
                mine = holdings(one, replace(place, experts={}), self.ctx)[b]
                full = holdings(one, Placement((b,)), self.ctx)[b]
                each[layer.name] = (max(0.0, full["dense"] - mine["dense"]), max(0.0, full["state"] - mine["state"]))
            out[b] = each
        return out

    def cut(self, order, times, extra, room, limit, partly=False):
        cuts, at, names = [], 0, [l.name for l in self.ir.visits]
        for b in order:
            start, us, held = at, 0.0, 0.0
            seen = set()
            while at < len(names) and us + times[b][names[at]] <= limit:
                layer = self.ir.layer_visit[at]
                dense, state = extra[b][names[at]]
                need = state + (0 if layer in seen else dense)
                if held + need > room[b]:
                    break
                seen.add(layer)
                us, held, at = us + times[b][names[at]], held + need, at + 1
            if at > start:
                cuts.append((b, start, at, us, held))
        return cuts if partly or at == len(names) else None

    def read_stages(self, place, chunk, extra, room):
        times = {b: self.alone(b, chunk) for b in place.cards}
        best = None
        for order in itertools.permutations(place.cards):
            low, high = 0.0, sum(max(times[b][l.name] for b in order) for l in self.ir.visits)
            if not self.cut(order, times, extra, room, high):
                continue
            for _ in range(30):
                mid = (low + high) / 2
                low, high = (low, mid) if self.cut(order, times, extra, room, mid) else (mid, high)
            cuts = self.cut(order, times, extra, room, high)
            hops = [self.machine.edge(a[0], b[0], 2 * self.ir.dim * chunk, self.tapped) for a, b in zip(cuts, cuts[1:])]
            period = max([us for _, _, _, us, _ in cuts] + [h[h["path"] + "_us"] for h in hops])
            fill = sum(us for _, _, _, us, _ in cuts) + sum(h[h["path"] + "_us"] for h in hops)
            total = self.whole(period, fill, chunk)
            if best is None or total < best["prompt_ms"]:
                best = {"mode": "stages", "chunk": chunk, "stages": [{"bus": b, "layers": [s, e], "expected_ms": us / 1e3, "extra_bytes": int(x)} for b, s, e, us, x in cuts], "edges": hops, "rows_per_s": 1e6 * chunk / period, "prompt_ms": total}
        return best

    def read_relay(self, place, chunk, extra, room):
        cards = [b for b in place.cards if self.machine.cards[b].stream >= 0.9 * self.machine.cards[place.hub].stream]
        if len(cards) < 2:
            return None
        e, n = self.ir.experts, len(cards)
        visits = len(self.ir.expert_visits)
        need = {b: sum(extra[b][self.ir.layers[i].name][0] for i in set(self.ir.layer_visit)) +
                   sum(extra[b][l.name][1] for l in self.ir.visits) for b in cards}
        lent = {b: max(0, math.ceil((need[b] - room[b]) / e.bytes)) for b in cards}
        if any(lent[b] > place.experts[b] / 2 for b in cards):
            return None
        refill = max(lent[b] * e.bytes / self.machine.cards[b].link for b in cards)
        experts = {b: k - lent.get(b, 0) for b, k in place.experts.items()}
        place = replace(place, experts=experts, ram=(place.ram[0] + sum(lent.values()),) + place.ram[1:])
        total = sum(experts.values())
        step = Step(self.ir, self.machine, place, chunk, self.prompt // 2, None, self.locality)
        warm, cold, pairs = step.picks(e)
        rounds = []
        for b in place.cards:
            card, p = self.machine.cards[b], place.experts[b] / total
            us = max(warm * p * e.bytes / card.stream, (e.top_k * chunk - pairs) * p * e.weights / card.macs((e.top_k * chunk - pairs) / max(warm, 1e-9), e.down.quant.integer)) * n * visits
            if b in cards:
                own = self.alone(b, chunk)
                us += sum(own[l.name] for l in self.ir.visits) + step.fixed()
            across = (n * p if b not in cards else (n - 1) * p + (1 - p)) * chunk * e.up[0].cols * 2 / card.link * visits
            rounds.append(max(us, across))
        if cold:
            rounds.append(n * visits * step.cold_lane(e, cold, pairs)[0])
        state = sum(l.first(M.Recurrence).store_bytes(0) for l in self.ir.visits if l.first(M.Recurrence)) / max(1, len(self.ir.visits))
        edges = [self.machine.edge(a, b, max(state, 2 * e.up[0].cols * chunk * place.experts[a] / total), self.tapped, duplex=True) for a, b in itertools.permutations(cards, 2)]
        duplex = max(sum(h[h["path"] + "_us"] for h in edges if h["from"] == b) for b in cards) * len(self.ir.visits)
        rounds.append(duplex)
        period = max(rounds) / n
        return {"mode": "relay", "chunk": chunk, "stages": [{"bus": b, "layers": [0, len(self.ir.visits)], "expected_ms": n * period / 1e3, "extra_bytes": int(need[b]), "experts_lent": lent[b]} for b in cards], "edges": edges, "rows_per_s": 1e6 * chunk / period, "prompt_ms": self.whole(period, n * period + refill, chunk), "refill_ms": refill / 1e3}

    def reading(self, place):
        if place.dense_stream:
            widest = max([self.ir.dim] + [o.rows for l in self.ir.kinds for o in l.ops if isinstance(o, M.FeedForward)])
            legal = [c for c in self.CHUNKS if 8 * c * (self.ir.dim + widest) <= self.SCRATCH]
            if not legal:
                legal = [self.CHUNKS[0]]
            tries = [self.read_split(place, c) for c in legal]
            quickest = min(t["prompt_ms"] for t in tries)
            best = next(t for t in tries if t["prompt_ms"] <= 1.02 * quickest)
            others = {"split": {"chunk": best["chunk"], "rows_per_s": best["rows_per_s"], "prompt_ms": best["prompt_ms"]}}
            return {**best, "alternatives": others}
        extra, room = self.extra(place), self.free(place)
        if self.ir.experts:
            room = {b: v - place.experts[b] * self.ir.experts.bytes for b, v in room.items()}
        widest = max([self.ir.dim] + [o.rows for l in self.ir.kinds for o in l.ops if isinstance(o, M.FeedForward)])
        ways = {}
        for chunk in self.CHUNKS:
            if 8 * chunk * (self.ir.dim + widest) > self.SCRATCH:
                continue
            tries = [self.read_split(place, chunk)]
            if len(place.cards) > 1:
                tries.append((self.read_relay if self.ir.experts else self.read_stages)(place, chunk, extra, room))
            for t in filter(None, tries):
                ways.setdefault(t["mode"], []).append(t)
        picked = {}
        for mode, tries in ways.items():
            quickest = min(t["prompt_ms"] for t in tries)
            picked[mode] = next(t for t in tries if t["prompt_ms"] <= 1.02 * quickest)
        best = picked["split"]
        for t in picked.values():
            if t["prompt_ms"] < 0.95 * best["prompt_ms"]:
                best = t
        others = {mode: {"chunk": t["chunk"], "rows_per_s": t["rows_per_s"], "prompt_ms": t["prompt_ms"]} for mode, t in picked.items()}
        if not self.ir.experts and "stages" not in ways and len(place.cards) > 1:
            free = {b: {l.name: 0.0 for l in self.ir.layers} for b in place.cards}
            fits = max(sum(e - s for _, s, e, _, _ in self.cut(order, free, extra, room, 0.0, True)) for order in itertools.permutations(place.cards))
            others["stages"] = {"layers_that_fit": fits, "of": len(self.ir.visits)}
        return {**best, "alternatives": others}

    def shapes(self, place, rows):
        step = Step(self.ir, self.machine, place, rows, self.near, None, self.locality)
        step.report()
        return [{"bus": bus, "matrix": name, "rows": s.rows, "cols": s.cols, "blocks_per_wave": s.blocks_per_wave, "groups_per_part": s.groups_per_part, "waves": s.waves, "slots": s.slots, "launches": s.launches}
                for (bus, name, _, _), s in step.launches.items()]

    def slices(self, place):
        op = next((o for l in self.ir.kinds for o in l.ops if isinstance(o, M.FeedForward)), None)
        mix = next((o for l in self.ir.kinds for o in l.ops if isinstance(o, M.Attention)), None)
        if self.ir.experts or not op or not mix:
            return {}
        out, name = {}, next(l.name for l in self.ir.kinds if l.first(M.Attention))
        for b in place.cards:
            h = place.heads.get(name, {place.hub: mix.heads}).get(b, 0)
            rows = place.ffn.get("ffn", {place.hub: op.rows}).get(b, 0)
            whole = name in place.split_out or b == place.hub
            if h and rows and whole:
                a = sum(round(m.rows * share_of(mix, m, h)) for m in mix.proj)
                o = mix.out.cols * h // mix.heads if name in place.split_out else mix.out.cols
                out["bus%d" % b] = {"kind": "dense", "bus": b, "tokens": 16, "layers": len(self.ir.visits),
                                    "matrices": {"A": [a, self.ir.dim], "O": [self.ir.dim, o], "F": [rows * len(op.up), self.ir.dim], "D": [self.ir.dim, rows]}}
        return out

    def pool(self, place, steps):
        e = self.ir.experts
        step = Step(self.ir, self.machine, place, self.rows, self.near, None, self.locality)
        _, cold, pairs = step.picks(e)
        layers, ms = len(self.ir.expert_visits), steps[self.rows]["ms"]
        planes = len(place.ram) > 1
        cards = []
        for b in place.cards:
            upload = e.bytes / self.machine.cards[b].link / 1e3
            cards.append({"bus": b, "name": self.machine.cards[b].spec["role"], "slots": place.experts[b], "swaps": min(math.ceil(cold * layers), max(1, int(0.1 * ms / upload))) if cold else 0, "upload_ms": round(upload, 3)})
        speed = {}
        for x in (1, 2, 4) if place.ssd else ():
            speed["x%d" % x] = round(1e3 / Step(self.ir, self.machine, place, 1, self.near, None, x).report()["ms"], 1)
        return {
            "expert_visits": list(self.ir.expert_visits),
            "experts": self.ir.expert_count, "expert_bytes": int(e.bytes), "plane_bytes": [int(e.bytes * p) for p in PLANES] if planes else [int(e.bytes)], "planes": self.planes if planes else "whole",
            "cards": cards, "ram_slots": list(place.ram), "ram_bytes": int(sum(n * e.bytes * p for n, p in zip(place.ram, PLANES if planes else (1.0,)))), "ssd": place.ssd,
            "per_step": {"rows": self.rows, "cold_picks": round(pairs * layers, 1), "cold_experts": round(cold * layers, 1), "ssd_bytes": int(step.disk(e, cold) * layers)}, "tok_s_one_row_by_cold_picks": speed,
        }

    def wire_edge_info(self, edge, rows):
        cfg = self.machine.wire12b_cfg()
        a, b = edge["from"], edge["to"]
        link_gbs = min(self.machine.cards[a].link, self.machine.cards[b].link) / 1e3
        fp16_bytes = float(edge["bytes"])
        w12_bytes = fp16_bytes * float(cfg["bytes_per_elem"]) / float(cfg["fp16_bytes_per_elem"])
        saved_us = (fp16_bytes - w12_bytes) / (link_gbs * 1e3)
        use_w12 = link_gbs <= float(cfg["threshold_link_gbs"]) and rows >= int(cfg["min_rows"]) and saved_us > float(cfg["pack_overhead_us"])
        return {
            **edge,
            "wire_format": "wire12b" if use_w12 else "fp16",
            "wire12b_bytes": int(w12_bytes),
            "wire12b_saved_us": round(saved_us - float(cfg["pack_overhead_us"]), 2) if use_w12 else 0.0,
        }

    def classify_tier(self, place, steps, reading, cards, edges):
        ir, m = self.ir, self.machine
        is_moe = bool(ir.experts)
        h2d_gbs = m.h2d_gbs(place.cards)
        nvme_c = m.nvme_gbs(False)
        nvme_s = m.nvme_gbs(True)
        stor = m.storage_policy()
        zskip = m.zero_skip_cfg()
        if is_moe:
            ram_slots = place.ram[0]
            ssd_slots = place.ssd
            if ssd_slots > 0:
                num, label, strategy = 3, "vram_ram_nvme", "moe_bitplane_nvme_mmap"
            elif ram_slots > 0:
                num, label, strategy = 2, "vram_plus_ram", "moe_hybrid_cpu_h2d"
            else:
                num, label, strategy = 1, "vram_only", "vram_resident"
            vram_layers, ram_layers, nvme_layers = len(ir.layers), 0, 0
        else:
            vram_layers = len(place.vram_layers) if place.dense_stream else len(ir.layers)
            ram_layers = len(place.ram_layers) if place.dense_stream else 0
            nvme_layers = len(place.nvme_layers) if place.dense_stream else 0
            if nvme_layers > 0:
                num, label, strategy = 3, "vram_ram_nvme", "dense_nvme_layer_stream"
            elif ram_layers > 0:
                num, label, strategy = 2, "vram_plus_ram", "dense_layer_ahead_h2d"
            else:
                num, label, strategy = 1, "vram_only", "vram_resident"
        b1_ms = steps[1]["ms"]
        bt_ms = steps[self.rows]["ms"]
        b1_tok_s = 1e3 / max(b1_ms, 1e-6)
        bt_tok_s = 1e3 * self.rows / max(bt_ms, 1e-6)
        if num == 1:
            bottleneck = "vram_bw"
            opt_tok_s = b1_tok_s * 1.15
            pre_opt = reading["rows_per_s"] * 1.10
        elif num == 2 and not is_moe:
            bottleneck = "pcie_h2d"
            stream_bytes = sum(ir.layers[i].dense_bytes for i in place.ram_layers)
            opt_ms = max(1e-3, stream_bytes / (min(h2d_gbs, 38.5) * 1e6))
            opt_tok_s = max(b1_tok_s, min(b1_tok_s * 1.2, 1e3 / opt_ms))
            pre_opt = reading["rows_per_s"] * 1.10
        elif num == 2 and is_moe:
            bottleneck = "ddr4_cpu"
            gain = float(zskip.get("zero_skip_gain_sparse", 1.65))
            opt_tok_s = b1_tok_s * (1.0 + 0.35 * (gain - 1.0))
            pre_opt = reading["rows_per_s"] * 1.20
        elif num == 3 and is_moe:
            bottleneck = "nvme_c"
            opt_tok_s = b1_tok_s * (nvme_s / max(nvme_c, 1e-6)) * 1.15
            pre_opt = reading["rows_per_s"] * (nvme_s / max(nvme_c, 1e-6))
        else:
            bottleneck = "nvme_c"
            nvme_bytes = sum(ir.layers[i].dense_bytes for i in place.nvme_layers)
            opt_tok_s = max(b1_tok_s, min(b1_tok_s * (nvme_s / max(nvme_c, 1e-6)) * 1.05, 1e3 / max(1e-3, nvme_bytes / (nvme_s * 1e6))))
            pre_opt = reading["rows_per_s"] * (nvme_s / max(nvme_c, 1e-6))
        keep_l0_on = num >= 2 and (place.keep_l0 or is_moe)
        keep_l0 = {
            "enabled": keep_l0_on,
            "layers": [0] if keep_l0_on else [],
            "reason": "pinned in VRAM to avoid step-start H2D stall and protect first-layer activations" if keep_l0_on else "all layers already resident in VRAM",
        }
        w12_edges = [e for e in edges if e["wire_format"] == "wire12b"]
        total_bytes = sum(e["bytes"] for e in edges)
        saved_bytes = sum(e["bytes"] - e["wire12b_bytes"] for e in w12_edges)
        wire12b = {
            "enabled": bool(w12_edges),
            "edge_count": len(w12_edges),
            "bytes_saved_pct": round(100.0 * saved_bytes / total_bytes, 1) if total_bytes else 0.0,
            "edges": [{"from": e["from"], "to": e["to"], "saved_us": e["wire12b_saved_us"]} for e in w12_edges],
        }
        headroom = {c["bus"]: c["vram_budget"] - c["vram_used"] for c in cards}
        need_gb = float(m.tier_cfg().get("tier2", {}).get("drafter_min_vram_gb", 1.5))
        drafter_bytes = int(min(max(0.5, 0.08 * (ir.weights() * 0.5 / 1e9)), 2.5) * 1e9) if num == 1 else int(need_gb * 1e9)
        if headroom.get(6, 0) >= drafter_bytes:
            d_place, d_card, d_why = "dedicated_twin", 6, "P2P-linked twin has headroom for peer-tap drafter"
        elif any(v >= drafter_bytes for v in headroom.values()):
            best_b = max((b for b, v in headroom.items() if v >= drafter_bytes), key=lambda b: m.cards[b].link)
            d_place, d_card, d_why = f"dedicated_bus{best_b}", best_b, "highest-link card with sufficient VRAM headroom"
        elif num == 1 and is_moe and 6 in headroom:
            d_place, d_card, d_why = "shared_bus6_evict_experts", 6, "evict cold expert slots on twin for standalone drafter"
        elif num == 1 and 12 in headroom:
            d_place, d_card, d_why = "shared_bus12_or_mtp", 12, "low headroom on twins; prefer inline MTP or RX 6600 helper"
        else:
            d_place, d_card, d_why = "cpu_suffix_or_none", None, "VRAM committed to target weights/ring; use CPU suffix or inline MTP"
        drafter = {
            "placement": d_place,
            "card": d_card,
            "vram_needed_bytes": drafter_bytes,
            "headroom_bytes": {str(b): int(v) for b, v in headroom.items()},
            "reason": d_why,
        }
        return {
            "number": num,
            "label": label,
            "archetype": "moe" if is_moe else "dense",
            "strategy": strategy,
            "vram_layers": vram_layers,
            "ram_layers": ram_layers,
            "nvme_layers": nvme_layers,
            "kv_offloaded": bool(place.kv_offloaded),
            "kv_ram_bytes": self.kv_ram_bytes(place),
            "decode_tok_s": {
                "batch1": round(b1_tok_s, 2),
                "batch_target": round(bt_tok_s, 2),
                "optimistic_ceiling": round(opt_tok_s, 2),
            },
            "prefill_tok_s": {
                "conservative": round(reading["rows_per_s"], 2),
                "optimistic_ceiling": round(pre_opt, 2),
            },
            "h2d_stream_gbs": round(h2d_gbs, 2),
            "nvme_gbs_c": round(nvme_c, 2),
            "nvme_gbs_striped": round(nvme_s, 2),
            "storage": stor,
            "cpu_zero_skip_gain_default": float(zskip.get("zero_skip_gain_default", 1.0)),
            "cpu_zero_skip_gain_sparse": float(zskip.get("zero_skip_gain_sparse", 1.65)),
            "barrier_us_per_bar": float(zskip.get("barrier", {}).get("us_per_bar", 0.0)),
            "large_pages_enabled": bool(m.hw["ram"].get("large_pages", {}).get("se_lock_memory_privilege", False)),
            "bottleneck": bottleneck,
            "keep_l0": keep_l0,
            "wire12b": wire12b,
            "drafter": drafter,
        }

    def notes(self, place, reading):
        out, _hw = [], self.machine.hw
        if place.tapped:
            out.append("tapped hand-offs are lab numbers: expected_ms_untapped is the same plan without them")
        if any(str(b) == "12" for b in place.cards):
            out.append("RX 6600: used at factory clocks; bandwidth and ALU rates measured, at most 28 cooperative groups; scaled compute curves remain estimates")
        if place.dense_stream:
            out.append("dense streaming: %d layers in VRAM, %d in RAM (layer-ahead H2D), %d on NVMe" % (len(place.vram_layers), len(place.ram_layers), len(place.nvme_layers)))
        if (place.dense_stream and place.nvme_layers) or place.ssd:
            sp = self.machine.storage_policy()
            out.append("storage asymmetry: urgent/hot misses stay on %s: (%.2f GB/s NVMe); %s: is SATA (%.2f GB/s physical / %.2f GB/s legacy), equal 50/50 striping straggles at %.2f GB/s (%.2f legacy), slower than %s: alone" % (
                sp["urgent_drive"], sp["c_nvme_gbs"], sp["overflow_drive"], sp["a_sata_physical_gbs"], sp["a_sata_legacy_gbs"], sp["equal_50_50_straggler_gbs"], sp["equal_50_50_legacy_gbs"], sp["urgent_drive"]))
        if place.kv_offloaded:
            out.append("KV cache exceeds VRAM budget; active 2048-token window kept in VRAM and older context offloaded to RAM")
        if len(place.ram) > 1:
            out.append("bit planes: exact needs plane B read from the SSD; planes 'draft' leaves it out and is unproven (a plane-A-only tail failed the KL bar on Mistral)")
        if self.ir.trace.get("miss_from"):
            out.append("cold-pick rates borrowed from " + self.ir.trace["miss_from"])
        if self.ir.name.startswith("Mistral"):
            out.append("today's Mistral engine takes 1.4 to 1.9 times what this model gives its own placement")
        if reading["mode"] == "stages":
            out.append("reading by stages: +19.1% in the lab on cards 3 and 6, still slower than the split inside the engine")
        elif reading["mode"] != "split":
            out.append("reading by " + reading["mode"] + " has never run in an engine here")
        return out

    def plan(self, place=None):
        place = place or self.solve()
        ir, hw, held = self.ir, self.machine.hw, holdings(self.ir, place, self.ctx)
        size = ir.experts.bytes if ir.experts else 0
        steps = {r: self.predict(place, r) for r in range(1, ROW_CLASSES[-1] + 1)}
        plain = {r: self.predict(place, r, False)["ms"] for r in ROW_CLASSES}
        step = Step(ir, self.machine, place, self.rows, self.near, None, self.locality)
        step.report()
        reading = self.reading(place)
        cards = []
        for b in place.cards:
            parts = {k: int(v) for k, v in held[b].items()}
            parts.update(experts=int(place.experts.get(b, 0) * size), scratch=self.SCRATCH)
            cards.append({"bus": b, "name": hw["cards"][str(b)]["name"], "vram_budget": self.machine.cards[b].usable, "vram_used": sum(parts.values()), "held": parts})
        cpu = hw["cpu"]
        fast = list(range(cpu["p_threads"][0], cpu["p_threads"][1] + 1))
        keep = 2 * cpu["free_p_cores"]
        tables = int(sum(t.bytes for t in ir.embeddings))
        pool = self.pool(place, steps) if ir.experts else None
        dense_stream_bytes = int(sum(ir.layers[i].dense_bytes for i in place.ram_layers)) if place.dense_stream else 0
        edges = [self.wire_edge_info(self.machine.edge(a, b, n, place.tapped), self.rows) for (a, b), n in step.flows.items()]
        tier = self.classify_tier(place, steps, reading, cards, edges)
        out = {
            "format": "forge-plan/1", "hw_as_of": hw["as_of"], "clock": self.machine.clock,
            "model": {"name": ir.name, "layers": len(ir.layers), "layer_visit": list(ir.layer_visit), "k": self.k, "hidden": ir.dim, "vocab": ir.head.proj.rows, "context": self.ctx},
            "tier": tier,
            "cards": cards,
            "ram": {"budget": int((hw["ram"]["free_at_start_mib"] - hw["ram"]["reserve_mib"]) * MIB), "reserve": hw["ram"]["reserve_mib"] * MIB, "tables": tables, "experts": pool["ram_bytes"] if pool else 0, "dense_stream": dense_stream_bytes, "kv_offload": tier["kv_ram_bytes"], "scratch": self.SCRATCH},
            "decode": {
                "cards": list(place.cards), "hub": place.hub, "row_classes": list(ROW_CLASSES), "rows": self.rows,
                "expected_ms": {str(r): round(s["ms"], 3) for r, s in steps.items()}, "expected_ms_untapped": {str(r): round(v, 3) for r, v in plain.items()},
                "hub_ms": {k: round(v, 3) for k, v in steps[self.rows]["hub_ms"].items()}, "busy": {str(k): round(v, 3) for k, v in steps[self.rows]["busy"].items()},
                "placement": {"heads": {k: named(v) for k, v in place.heads.items()}, "split_out": list(place.split_out), "aside": place.aside, "ffn": {k: named(v) for k, v in place.ffn.items()}, "head": named(place.head or {place.hub: ir.head.proj.rows})},
                "launches": {str(r): self.shapes(place, r) for r in (16, 24)}, "slices": self.slices(place),
                "edges": edges,
            },
            "prefill": {k: v for k, v in reading.items()},
            "cpu": {"threads": fast[:-keep:2] if (ir.experts or place.dense_stream) else [], "free": fast[-keep:]},
            "notes": self.notes(place, reading),
        }
        if pool:
            out["pool"] = pool
        return out


def named(split):
    return {str(b): n for b, n in split.items() if n}


def placement(d):
    def buses(x):
        return {int(k): v for k, v in x.items()}

    out = dict(d, cards=tuple(d["cards"]))
    for k in ("heads", "ffn"):
        out[k] = {name: buses(v) for name, v in d.get(k, {}).items()}
    for k in ("head", "experts"):
        out[k] = buses(d.get(k, {}))
    for k in ("ram", "split_out", "vram_layers", "ram_layers", "nvme_layers"):
        if k == "ram":
            out[k] = tuple(d.get(k, (0,)))
        else:
            out[k] = tuple(d.get(k, ()))
    if isinstance(d.get("runtime"), dict):
        out["runtime"] = buses(d["runtime"])
    return Placement(**out)


def validate(path=HERE / "measured.json"):
    out = []
    for case in json.loads(Path(path).read_text(encoding="utf-8"))["passes"]:
        ir, machine, place = M.load(case["model"]), Machine(clock=case["clock"]), placement(case["placement"])
        for i, (rows, ms) in enumerate(case["rows_ms"]):
            step = Step(ir, machine, place, rows, case.get("ctx", 2048), case["cold_picks"][i] if "cold_picks" in case else None)
            got = step.report(head=not step.wide)
            out.append({"engine": case["engine"], "name": case["name"], "rows": rows, "measured_ms": ms, "model_ms": got["ms"], "miss": got["ms"] / ms - 1, "hub_ms": got["hub_ms"]})
    return out


def show(plan):
    d, r = plan["decode"], plan["prefill"]
    lines = ["%s on cards %s, %s clocks" % (plan["model"]["name"], ", ".join(map(str, d["cards"])), plan["clock"])]
    model = plan["model"]
    if model.get("layer_visit") and model["layer_visit"] != list(range(model["layers"])):
        lines.append(f"  {len(model['layer_visit'])} visits to {model['layers']} layers (k={model['k']})")
    for c in plan["cards"]:
        lines.append("  bus %-2d %5.2f of %5.2f GB: %s" % (c["bus"], c["vram_used"] / 1e9, c["vram_budget"] / 1e9, ", ".join("%s %.2f" % (k, v / 1e9) for k, v in c["held"].items() if v)))
    p = d["placement"]
    lines.append("  heads %s%s%s" % (p["heads"] or "on the hub", ", output projection split in %s" % ", ".join(p["split_out"]) if p["split_out"] else "", ", aside %s" % p["aside"] if p["aside"] else ""))
    lines.append("  ffn %s, head %s" % (p["ffn"] or "on the hub", p["head"]))
    if "pool" in plan:
        q = plan["pool"]
        lines.append("  experts: %s on cards, %s in RAM (%.1f GB), %d on the SSD; %.1f cold a step at %d rows" % ({c["bus"]: c["slots"] for c in q["cards"]}, q["ram_slots"], q["ram_bytes"] / 1e9, q["ssd"], q["per_step"]["cold_experts"], q["per_step"]["rows"]))
        if q["tok_s_one_row_by_cold_picks"]:
            lines.append("  one row, tok/s by how many cold picks: %s" % q["tok_s_one_row_by_cold_picks"])
    lines.append("  writing, ms a pass: " + ", ".join("%d rows %.2f" % (n, d["expected_ms"][str(n)]) for n in d["row_classes"]))
    lines.append("  hub at %d rows: %s" % (d["rows"], ", ".join("%s %.2f" % kv for kv in sorted(d["hub_ms"].items(), key=lambda kv: -kv[1]))))
    lines.append("  reading: %s, %d-row chunks, %.0f rows/s: %s" % (r["mode"], r["chunk"], r["rows_per_s"], ", ".join("bus %d layers %d-%d %.1f ms" % (s["bus"], *s["layers"], s["expected_ms"]) for s in r["stages"])))
    for e in d["edges"]:
        lines.append("  %d to %d: %.1f KB by %s, %.1f us%s" % (e["from"], e["to"], e["bytes"] / 1e3, e["path"], e.get(e["path"] + "_us"), " (card to card would be faster)" if e.get("faster_with_link") and e["path"] != "p2p" else ""))
    if "tier" in plan:
        t = plan["tier"]
        lines.append("  tier %d (%s, %s): layers vram=%d ram=%d nvme=%d, decode b1=%.2f tok/s (opt %.2f), prefill %.1f tok/s, bottleneck=%s" % (
            t["number"], t["label"], t["strategy"], t["vram_layers"], t["ram_layers"], t["nvme_layers"],
            t["decode_tok_s"]["batch1"], t["decode_tok_s"]["optimistic_ceiling"], t["prefill_tok_s"]["conservative"], t["bottleneck"]))
        lines.append("  policies: keep_l0=%s, wire12b=%s (%.1f%% saved), drafter=%s" % (
            t["keep_l0"]["enabled"], t["wire12b"]["enabled"], t["wire12b"]["bytes_saved_pct"], t["drafter"]["placement"]))
    return "\n".join(lines + ["  note: " + n for n in plan["notes"]])


def main():
    ap = argparse.ArgumentParser(description="Place a model on this PC's cards and predict what it will run at.")
    ap.add_argument("model", nargs="*", help="a name in specs/, a config.json, a .gguf or a saved IR")
    ap.add_argument("--cards", help="buses, such as 3,6,12 (default: every card in use)")
    ap.add_argument("--clock", choices=("stock", "tuned"))
    ap.add_argument("--rows", type=int, help="rows a pass to optimise for")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--k", type=int, default=1, help="repeat the model's visit list this many times for this request")
    ap.add_argument("--max-tier", type=int, choices=(1, 2, 3), default=3)
    ap.add_argument("--planes", choices=("exact", "draft", "none"), default="exact")
    ap.add_argument("--p2p", action="store_true", help="as if the card-to-card link were on")
    ap.add_argument("--json", help="write the plan here")
    ap.add_argument("--validate", action="store_true", help="replay the measured passes instead")
    a = ap.parse_args()
    if a.validate:
        for r in validate():
            print("%-28s %5d rows  measured %8.2f  model %8.2f  %+6.1f%%" % (r["name"], r["rows"], r["measured_ms"], r["model_ms"], 100 * r["miss"]))
        return
    for name in a.model or sorted(p.stem for p in M.SPECS.glob("*.json")):
        machine = Machine(clock=a.clock)
        machine.p2p = machine.p2p or a.p2p
        cards = [int(b) for b in a.cards.split(",")] if a.cards else None
        plan = Planner(M.load(name), machine, cards, a.rows, a.ctx, planes=a.planes, k=a.k, max_tier=a.max_tier).plan()
        if a.json:
            Path(a.json).write_text(json.dumps(plan, indent=1), encoding="utf-8")
        print(show(plan))


if __name__ == "__main__":
    main()
