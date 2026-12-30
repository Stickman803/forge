import dataclasses
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "core")]
import codegen
import model_ir as M
import planner as P

NAMES = sorted(p.stem for p in M.SPECS.glob("*.json"))
WEIGHTS = {
    "dense-120b-q4": 121.4,
    "dense-70b-q4": 70.6,
    "glimmer-1.5-30b": 27.9,
    "inkling-2-mini": 25.8,
    "intellect-4-284b": 284.1,
    "mistral5-flash-422b-t2": 421.3,
    "mistral5-nano-95b": 95.2,
    "qwen4-35b-a3b": 35.0,
}
CARDS = ((3, 6), (3, 6, 12))
MACHINE = P.Machine(clock="stock")


@pytest.fixture(scope="module", params=[(n, c) for n in NAMES for c in CARDS], ids=lambda p: "%s on %s" % (p[0], "+".join(map(str, p[1]))))
def solved(request):
    name, cards = request.param
    ir = M.load(name)
    planner = P.Planner(ir, MACHINE, cards)
    place = planner.solve()
    return ir, planner, place, planner.plan(place)


def test_profile_agrees_with_itself():
    hw = MACHINE.hw
    for bus, c in hw["cards"].items():
        assert c["wave_slots"] == c["cu"] * 2 * c["waves_per_simd"] == c["simd32"] * 16, bus
        assert c["usable_mib"] <= c["wddm_budget_mib"] <= c["vram_mib"]
        for clock in ("stock", "tuned"):
            low, high = c["stream_range_gbs"][clock]
            assert low <= c["stream_gbs"][clock] <= high
            assert c["stream_gbs"][clock] < c["spec_gbs"][clock]
    for vgprs, waves in hw["kernel"]["waves_by_vgprs"]:
        assert waves == min(16, hw["kernel"]["vgprs_per_simd"] // (math.ceil(vgprs / 16) * 16))


def test_profile_holds_the_evening_of_december_25():
    hw = MACHINE.hw
    small = hw["cards"]["12"]
    assert small["cleared"]["right"] == small["cleared"]["of"] == 15
    assert small["mem_mhz"]["stock"] == 1750 and small["stream_gbs"]["stock"] == 210
    assert (small["cleared"]["edge_c_max"], small["cleared"]["watts_max"]) == (46, 79)
    igpu = hw["cpu"]["igpu_verdict"]
    assert igpu["decode"] == "dead" and igpu["together_gbs"] == 37.8 and igpu["together_gbs"] <= igpu["cpu_alone_gbs"]
    pipe = hw["kernel"]["whole_layer_pipeline"]
    assert pipe["stages_alone_gain"]["8192"] == 0.191 and sum(pipe["layers"]) == 52 and pipe["proven_in_engine"] is False


def test_cards_out_of_use_are_left_out():
    planner = P.Planner(M.load("qwen4-35b-a3b"), MACHINE)
    assert planner.cards == tuple(int(b) for b, c in MACHINE.hw["cards"].items() if c["in_use"])


@pytest.mark.parametrize("name", NAMES)
def test_specs_add_up_to_the_published_size(name):
    ir = M.load(name)
    assert ir.weights() / 1e9 == pytest.approx(WEIGHTS[name], abs=0.06)
    assert ir.expert_count == (ir.experts.count * ir.expert_layers if ir.experts else 0)


@pytest.mark.parametrize("name", NAMES)
def test_ir_survives_a_round_trip(name):
    ir = M.load(name)
    again = M.load(json.loads(json.dumps(M.dump(ir))))
    assert M.dump(again) == M.dump(ir)
    assert again.weights() == ir.weights() and again.dense_bytes == ir.dense_bytes


def test_arbitrary_visits_survive_specs_and_saved_ir():
    cfg = dict(num_hidden_layers=3, hidden_size=512, num_attention_heads=8, vocab_size=2048, intermediate_size=1024)
    spec = {"config": cfg, "layer_visit": [0, 1, 1, 2]}
    ir = M.load(spec)
    assert ir.layer_visit == (0, 1, 1, 2) and ir.visits[1] is ir.visits[2]
    assert M.load(json.loads(json.dumps(M.dump(ir)))) == ir
    old = M.dump(ir)
    del old["layer_visit"]
    assert M.load(old).layer_visit == (0, 1, 2)
    assert M.load(old).weights() == ir.weights()
    p = P.Planner(ir, MACHINE, (3,), ctx=1024)
    assert p.plan()["model"]["layer_visit"] == spec["layer_visit"]
    assert p.cut((3,), {3: {"global": 1}}, {3: {"global": (10, 1)}}, {3: 34}, 4) == [(3, 0, 4, 4, 34)]


@pytest.mark.parametrize("visits", [[], [True], [1.5], [-1], [52], "01"])
def test_invalid_visits_are_rejected(visits):
    with pytest.raises(ValueError, match="layer_visit"):
        dataclasses.replace(M.load("glimmer-1.5-30b"), layer_visit=visits)


@pytest.mark.parametrize("k", [False, 0, -1, 1.5])
def test_invalid_request_loops_are_rejected(k):
    with pytest.raises(ValueError, match="loop count"):
        P.Planner(M.load("glimmer-1.5-30b"), MACHINE, k=k)


@pytest.mark.parametrize("name", ["glimmer-1.5-30b", "qwen4-35b-a3b"])
def test_k2_reuses_weights_and_prices_work_and_saved_state_per_visit(name):
    ir = M.load(name)
    p = P.Planner(ir, MACHINE, (3, 6), ctx=2048, k=2)
    place = p.solve()
    assert ir.layer_visit == tuple(range(len(ir.layers)))
    assert p.ir.layer_visit == ir.layer_visit * 2
    assert p.ir.weights() == ir.weights() and p.ir.expert_count == ir.expert_count
    before, after = [P.holdings(model, place, 2048) for model in (ir, p.ir)]
    for bus in place.cards:
        assert before[bus]["dense"] == after[bus]["dense"]
        assert before[bus]["state"] * 2 == after[bus]["state"]
    single, double = [P.Step(model, MACHINE, place, p.rows).report()["hub_ms"] for model in (ir, p.ir)]
    assert double == pytest.approx({key: val * (1 if key in ("launch", "head") else 2) for key, val in single.items()})
    plan = p.plan(place)
    assert plan["model"]["layers"] == len(ir.layers) and plan["model"]["k"] == 2
    assert plan["model"]["layer_visit"] == list(p.ir.layer_visit)
    assert plan["prefill"]["stages"][-1]["layers"][1] == len(ir.layers) * 2
    if ir.experts:
        assert plan["pool"]["experts"] == ir.expert_count
        assert plan["pool"]["expert_visits"] == list(range(2 * ir.expert_layers))
    else:
        assert plan["decode"]["slices"]["bus3"]["layers"] == 2 * len(ir.layers)


def test_a_gguf_header_is_read(tmp_path):
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()

    facts = [("general.architecture", 8, text("toy")), ("toy.block_count", 4, struct.pack("<I", 2)), ("toy.embedding_length", 4, struct.pack("<I", 256))]
    tensors = [("token_embd.weight", (256, 512), 1, 0), ("blk.0.attn_q.weight", (256, 256), 12, 262144)]
    blob = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(facts))
    blob += b"".join(text(k) + struct.pack("<I", kind) + v for k, kind, v in facts)
    blob += b"".join(text(n) + struct.pack("<I", len(s)) + struct.pack("<%dQ" % len(s), *s) + struct.pack("<IQ", kind, at) for n, s, kind, at in tensors)
    path = tmp_path / "toy.gguf"
    path.write_bytes(blob)
    got, table = M.read_gguf(path)
    start = -(-len(blob) // 32) * 32
    assert got["toy.block_count"] == 2
    assert table["blk.0.attn_q.weight"] == ([256, 256], 12, start + 262144)
    path.write_bytes(b"nope" + blob)
    with pytest.raises(ValueError):
        M.read_gguf(path)


def test_interp_and_expected_max():
    table = [[1, 10], [3, 30]]
    assert [P.interp(table, x) for x in (0, 1, 2, 3, 9)] == [10, 10, 20, 30, 30]
    assert P.expected_max([(5.0, 0.0), (3.0, 0.0)]) == 5.0
    assert P.expected_max([(0.0, 1.0), (0.0, 1.0)]) == pytest.approx(1 / math.sqrt(math.pi), abs=0.01)


def test_launches_match_the_generated_program():
    specs = codegen.SPECS
    for name in ("glimmer_hub", "glimmer_twin"):
        spec = specs[name]
        plan = codegen.dense_plans(spec)
        for m, (rows, cols) in spec["matrices"].items():
            shape = MACHINE.cards[spec["bus"]].launch(rows, cols, spec["tokens"], True)
            assert shape.launches == 1 and shape.waves <= shape.slots == 800 and plan[m]["jobs"] <= spec["waves"]
    assert MACHINE.cards[3].launch(21504, 6656, 16, True).waves == codegen.dense_plans(specs["glimmer_hub"])["F"]["jobs"] == 672


def test_nothing_is_lost_and_everything_fits(solved):
    ir, planner, place, plan = solved
    for layer in ir.kinds:
        mixer = layer.first(M.Attention, M.Recurrence)
        if layer.name in place.heads:
            assert sum(place.heads[layer.name].values()) == mixer.heads
    ffn = next((o for l in ir.kinds for o in l.ops if isinstance(o, M.FeedForward)), None)
    if ffn and "ffn" in place.ffn:
        assert sum(place.ffn["ffn"].values()) == ffn.rows
    assert sum(place.head.values()) == ir.head.proj.rows
    assert all(n >= 0 for split in (*place.heads.values(), *place.ffn.values(), place.head, place.experts) for n in split.values())
    for card in plan["cards"]:
        assert card["vram_used"] <= card["vram_budget"], card
    assert plan["ram"]["tables"] + plan["ram"]["experts"] + plan["ram"]["dense_stream"] + plan["ram"]["kv_offload"] + plan["ram"]["scratch"] <= plan["ram"]["budget"]
    if ir.experts:
        held = sum(place.experts.values()) + place.ram[0] + place.ssd
        assert held == ir.expert_count
        assert len(place.ram) == 1 or place.ram[1] <= place.ram[0]
    assert plan["tier"]["number"] in (1, 2, 3)
    if place.dense_stream:
        assert len(place.vram_layers) + len(place.ram_layers) + len(place.nvme_layers) == len(ir.layers)


def test_the_plan_is_no_worse_than_the_hub_alone(solved):
    ir, planner, place, _ = solved
    alone = P.Placement(place.cards, tapped=planner.tapped)
    over, cost = planner.cost(alone)
    assert planner.cost(place)[0] == 0
    assert over > 0 or planner.cost(place)[1] <= cost * (1 + 1e-9)


def test_times_grow_with_rows_and_taps_never_hurt(solved):
    ir, _, place, plan = solved
    d = plan["decode"]
    ms = [d["expected_ms"][str(r)] for r in d["row_classes"]]
    assert all(0 < a <= b * 1.001 for a, b in zip(ms, ms[1:]))
    assert all(d["expected_ms"][str(r)] <= d["expected_ms_untapped"][str(r)] * 1.001 for r in d["row_classes"])


def test_launches_stay_inside_the_wave_slots(solved):
    *_, plan = solved
    for shapes in plan["decode"]["launches"].values():
        for s in shapes:
            assert s["waves"] <= s["slots"] <= MACHINE.hw["cards"][str(s["bus"])]["wave_slots"], s


def test_reading_covers_every_layer_once(solved):
    ir, _, _, plan = solved
    read, layers = plan["prefill"], len(ir.visits)
    if read["mode"] == "stages":
        at = 0
        for stage in read["stages"]:
            assert stage["layers"][0] == at
            at = stage["layers"][1]
        assert at == layers
    else:
        assert all(stage["layers"] == [0, layers] for stage in read["stages"])
    assert read["prompt_ms"] <= read["alternatives"]["split"]["prompt_ms"]


def test_windows_keeps_two_whole_fast_cores(solved):
    *_, plan = solved
    threads, free = plan["cpu"]["threads"], plan["cpu"]["free"]
    assert free == [12, 13, 14, 15] and not set(threads) & set(free)


def test_a_plan_is_plain_json(solved):
    *_, plan = solved
    assert json.loads(json.dumps(plan))["format"] == "forge-plan/1"
    assert P.show(plan).startswith(plan["model"]["name"])


def test_a_model_that_cannot_fit_is_refused():
    ir = M.load("glimmer-1.5-30b")
    with pytest.raises(ValueError, match="does not fit"):
        P.Planner(dataclasses.replace(ir, layers=ir.layers * 3), MACHINE, (3, 6)).solve()


def test_dense_slices_feed_the_code_generator(tmp_path):
    plan = P.Planner(M.load("glimmer-1.5-30b"), MACHINE, (3, 6)).plan()
    slices = plan["decode"]["slices"]
    assert set(slices) == {"bus3"} and plan["decode"]["placement"]["split_out"] == []
    spec = tmp_path / "slices.json"
    spec.write_text(json.dumps(slices), encoding="utf-8")
    done = subprocess.run([sys.executable, "-B", str(HERE / "core" / "codegen.py"), "--out", str(tmp_path), "--spec", str(spec), "--plan", *slices], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert not list(tmp_path.glob("*.cuh"))


def test_the_command_line_writes_a_plan(tmp_path):
    out = tmp_path / "plan.json"
    done = subprocess.run([sys.executable, "-B", str(HERE / "planner.py"), "qwen4-35b-a3b", "--cards", "3,6", "--json", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert [c["bus"] for c in json.loads(out.read_text(encoding="utf-8"))["cards"]] == [3, 6]


def test_rx6600_cleared_and_in_use_in_profile():
    small = MACHINE.hw["cards"]["12"]
    assert small["in_use"] is True
    assert small["cleared"]["soak_64k"]["rows_per_s"] == 930.5
    assert small["cleared"]["soak_64k"]["events"] == 0
    assert small["raw_stream_gbs"]["stock"] == 222.0
    assert small["int8_tmacs"]["peak"] == 17.9
    planner = P.Planner(M.load("qwen4-35b-a3b"), MACHINE)
    assert planner.cards == (3, 6, 12)


def test_peer_channel_duplex_matches_the_measurement():
    p2p = MACHINE.hw["links"]["p2p"]
    pc = p2p["peer_channel"]
    assert pc["wrong"] == 0 and pc["stuck"] == 0
    assert pc["stream_relay_ok"] is True and pc["recovery_ok"] is True
    assert 254.0 <= MACHINE.p2p_swap_us(3, 6, 1024 * 1024) <= 257.0
    e = MACHINE.edge(3, 6, 1024 * 1024, duplex=True)
    assert e["path"] == "p2p" and e["ddr4_immune"] is True
    assert 254.0 <= e["p2p_us"] <= 257.0
    assert e["p2p_duplex_us"] == e["p2p_us"]
    assert MACHINE.p2p_swap_us(3, 12, 1024 * 1024) == math.inf


def test_measured_json_validates_all_passes():
    rows = P.validate(HERE / "measured.json")
    assert len(rows) == 20
    by_name = {(r["name"], r["rows"]): r for r in rows}
    assert abs(by_name[("glimmer-2c-fp16", 16)]["miss"]) < 0.05
    assert abs(by_name[("glimmer-2c-baseline", 16)]["miss"]) < 0.05
    assert abs(by_name[("glimmer-3c-baseline", 16)]["miss"]) < 0.08
    assert abs(by_name[("glimmer-3c-64k", 128)]["miss"]) < 0.05
    assert abs(by_name[("qwen4-2c-verify", 8)]["miss"]) < 0.08


def test_stage4_inkling_loads_with_zero_model_specific_branches():
    ir = M.load("inkling-2-mini")
    assert M.dialect({"model_type": "inkling2_loop"}) is M.transformer
    assert len(ir.layers) == 24 and len(ir.visits) == 48
    assert ir.expert_count == 24 * 128
    plan = P.Planner(ir, MACHINE, (3, 6, 12)).plan()
    assert [c["bus"] for c in plan["cards"]] == [3, 6, 12]
    assert plan["pool"]["ram_slots"] == [0] and plan["pool"]["ssd"] == 0


def test_read_relay_includes_duplex_transfer_cost(monkeypatch):
    ir = M.load("qwen4-35b-a3b")
    machine = P.Machine(clock="stock")
    pl = P.Planner(ir, machine, (3, 6))
    place = pl.solve()
    extra, room = pl.extra(place), pl.free(place)
    room = {b: v - place.experts[b] * ir.experts.bytes for b, v in room.items()}

    base = pl.read_relay(place, 16, extra, room)
    assert base is not None
    assert all(e[e["path"] + "_us"] == pytest.approx(382.0) for e in base["edges"])

    real_edge = machine.edge

    def slow_edge(a, b, nbytes, tapped=True, duplex=False):
        out = real_edge(a, b, nbytes, tapped=tapped, duplex=duplex)
        if duplex:
            out["p2p_us"] = 1_000_000.0
            out["p2p_duplex_us"] = 1_000_000.0
            out["ram_us"] = 1_000_000.0
            out["path"] = "p2p"
        return out

    monkeypatch.setattr(machine, "edge", slow_edge)
    slow = pl.read_relay(place, 16, extra, room)
    assert slow is not None
    assert slow["rows_per_s"] == pytest.approx(1e6 * 16 / (len(ir.visits) * 1_000_000.0 / 2), rel=1e-6)
    assert slow["prompt_ms"] > base["prompt_ms"] * 1000
    assert slow["stages"][0]["expected_ms"] == pytest.approx(len(ir.visits) * 1000.0)


def test_read_relay_duplex_profiles_and_three_cards(monkeypatch):
    ir = M.load("qwen4-35b-a3b")
    machine = P.Machine(clock="stock")
    pl = P.Planner(ir, machine, (3, 6, 12))
    place = pl.solve()
    extra, room = pl.extra(place), pl.free(place)
    room = {b: v - place.experts[b] * ir.experts.bytes for b, v in room.items()}
    base = pl.read_relay(place, 16, extra, room)
    if base is None:
        return
    real_edge = machine.edge

    def slow_edge(a, b, nbytes, tapped=True, duplex=False):
        out = real_edge(a, b, nbytes, tapped=tapped, duplex=duplex)
        if duplex:
            out["p2p_us"] = 1_000_000.0
            out["p2p_duplex_us"] = 1_000_000.0
            out["ram_us"] = 1_000_000.0
            out["path"] = "p2p"
        return out

    monkeypatch.setattr(machine, "edge", slow_edge)
    slow = pl.read_relay(place, 16, extra, room)
    assert slow is not None and slow["prompt_ms"] > base["prompt_ms"] * 1000


def test_tuned_profile_keeps_rx6600_stock_and_records_coop_max():
    live = P.Machine()
    assert live.clock == "tuned"
    assert live.cards[3].clock == "tuned" and live.cards[3].mem_mhz == 2150 and live.cards[3].stream == 409000.0
    assert live.cards[6].clock == "tuned" and live.cards[6].mem_mhz == 2150 and live.cards[6].stream == 409000.0
    assert live.cards[12].clock == "stock" and live.cards[12].mem_mhz == 1750 and live.cards[12].stream == 210000.0
    assert live.hw["kernel"]["rx6600_coop_wg_max"] == 28
    assert live.hw["cards"]["12"]["rx6600_coop_wg_max"] == 28
    ab = live.hw["clock"]["vram_2150_ab"]
    assert ab["events"] == 0 and ab["qwen4_parity"] is True and ab["glimmer_parity"] is True
    assert ab["mistral_parity"] is False


def test_three_tier_classification_and_policies():
    live = P.Machine()
    expected = {
        "glimmer-1.5-30b": (1, "vram_resident"),
        "qwen4-35b-a3b": (1, "vram_resident"),
        "inkling-2-mini": (1, "vram_resident"),
        "dense-70b-q4": (2, "dense_layer_ahead_h2d"),
        "mistral5-nano-95b": (2, "moe_hybrid_cpu_h2d"),
        "intellect-4-284b": (3, "moe_bitplane_nvme_mmap"),
        "mistral5-flash-422b-t2": (3, "moe_bitplane_nvme_mmap"),
        "dense-120b-q4": (3, "dense_nvme_layer_stream"),
    }
    for name, (num, strat) in expected.items():
        plan = P.Planner(M.load(name), live, (3, 6, 12)).plan()
        t = plan["tier"]
        assert (t["number"], t["strategy"]) == (num, strat), (name, t)
        assert t["decode_tok_s"]["batch1"] > 0 and t["prefill_tok_s"]["conservative"] > 0
        if num >= 2:
            assert t["keep_l0"]["enabled"] is True and t["keep_l0"]["layers"] == [0]
        else:
            assert t["keep_l0"]["enabled"] is False
        assert "placement" in t["drafter"] and "bytes_saved_pct" in t["wire12b"]
    with pytest.raises(ValueError, match="does not fit"):
        P.Planner(M.load("dense-70b-q4"), live, (3, 6, 12), max_tier=1).solve()


def test_storage_asymmetry_and_rig_facts():
    live = P.Machine()
    sp = live.storage_policy()
    assert sp["urgent_drive"] == "C" and sp["overflow_drive"] == "A"
    assert sp["equal_50_50_straggler_gbs"] == 1.1
    assert sp["equal_50_50_legacy_gbs"] == 1.6
    assert sp["equal_stripe_slower_than_c"] is True
    assert sp["weighted_bulk_gbs"] > sp["c_nvme_gbs"]
    assert live.hw["ram"]["large_pages"]["se_lock_memory_privilege"] is True
    assert live.hw["ram"]["large_pages"]["page_kib"] == 2048
    barrier = live.hw["tiers"]["tier2"]["cpu_zero_skip_avx_vnni"]["barrier"]
    assert barrier["impl"] == "HeteroSpinPool" and barrier["us_per_bar"] == 0.373
    plan_i4 = P.Planner(M.load("intellect-4-284b"), live, (3, 6, 12)).plan()
    assert plan_i4["tier"]["storage"]["urgent_drive"] == "C"
    assert plan_i4["tier"]["large_pages_enabled"] is True
    assert plan_i4["tier"]["barrier_us_per_bar"] == 0.373
    assert any("straggles" in n for n in plan_i4["notes"])
