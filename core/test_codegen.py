import ast
import json
import pathlib
import re
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import codegen
import model_ir as M
import planner as P


def _p2p_machine():
    m = P.Machine(clock="stock")
    m.p2p = True
    return m


def test_dense_hip_arguments_cover_every_program_pointer():
    for name in ("glimmer_hub", "glimmer_twin"):
        source = codegen.emit_dense(name, codegen.SPECS[name])
        body = source.split("struct Args {")[1].split("};")[0]
        fields = re.findall(r"\*\s*(\w+)", body)
        assert fields == codegen.DENSE_BUFFERS
        assert "prog(Args, decltype(Args::head)" in source
        assert source.count(">>>(a, " + ", ".join("a." + k for k in fields) + ");") == 2


def test_qwen_hip_arguments_cover_control_results_and_recurrence(tmp_path):
    source = codegen.emit_moe("qwen4_hub", codegen.SPECS["qwen4_hub"])
    buffers = "q.args, q.seg, q.err, q.qkv, q.z, q.bo, q.acc, q.yq, q.hqs, q.hq, q.lg, q.lgc, q.hs, q.hl"
    assert source.count(">>>(a, a.ph, a.tab, a.rec, " + buffers + ");") == 6
    assert source.count("(Args, PhaseWord*, const Layer*, const void*, ") == 3
    side = "template <int FMT, int T, int R, int U = 4>\n__global__ void k() {}\n}  // namespace strata::kernels::side\n"
    prog = "void prog_kernel(Run) {}\ninline void launch(const Run& r, hipStream_t s) {\n}\n"
    (tmp_path / "rdna_side.cuh").write_text(side)
    (tmp_path / "rdna_prog2.cuh").write_text(prog)
    codegen.trim_strata(tmp_path, tmp_path)
    arm = (tmp_path / "strata/rdna_prog2_slice.cuh").read_text()
    assert "prog_kernel(Run, Ctl*, " in arm and ">>>(r, r.ctl, " + buffers + ");" in arm
    assert (tmp_path / "rdna_prog2.cuh").read_text() == prog


def test_dense_plan_keeps_live_rounding_and_fits_the_card():
    hub = codegen.dense_plans(codegen.SPECS["glimmer_hub"])
    twin = codegen.dense_plans(codegen.SPECS["glimmer_twin"])
    assert [(p["parts"], p["per"], p["sums"], p["jobs"]) for p in hub.values()] == [(4, 1, 4, 544), (4, 1, 4, 832), (2, 2, 1, 672), (6, 2, 6, 624)]
    assert [(p["parts"], p["per"], p["sums"], p["jobs"]) for p in twin.values()] == [(4, 1, 4, 544), (4, 1, 4, 832), (2, 2, 1, 576), (4, 1, 4, 832)]
    bare = {k: v for k, v in codegen.SPECS["glimmer_hub"].items() if k not in ("parts", "waves", "vgpr_budget")}
    assert codegen.filled(bare)["waves"] == 960 and all(p["jobs"] <= 960 for p in codegen.dense_plans(bare).values())
    with pytest.raises(SystemExit):
        codegen.check_dense(bare | {"waves": 1248})


def test_dense_program_shares_one_part_in_each_group():
    source = codegen.emit_dense("glimmer_hub", codegen.SPECS["glimmer_hub"])
    assert source.count("__attribute__((noinline, not_tail_called)) void") == 8
    assert source.count("<<<WAVES / 8, 256, 0, st>>>") == 2
    for i, k in enumerate("AOFD"):
        assert f"seat.takes<{codegen.dense_plans(codegen.SPECS['glimmer_hub'])[k]['jobs'] // 8}, CUS / 2>() ? team_claim<8>(ka, l * NPH + {2 * i}, sd)" in source
    assert source.count("team_claim<1>") == 4


def test_3card_glimmer_non_uniform_splits_and_slices():
    ir = M.load("glimmer-1.5-30b")
    plan = P.Planner(ir, _p2p_machine(), (3, 6, 12)).plan()
    ffn = plan["decode"]["placement"]["ffn"]["ffn"]
    head = plan["decode"]["placement"]["head"]
    assert [ffn[str(b)] for b in (3, 6, 12)] == [8448, 7680, 3840]
    assert [head[str(b)] for b in (3, 6, 12)] == [79936, 77568, 44544]

    slices = codegen.slices_from_plan(plan, ir)
    assert list(slices) == ["bus3", "bus6", "bus12"]
    assert slices["bus3"]["matrices"] == {"A": [4352, 6656], "O": [6656, 2048], "F": [16896, 6656], "D": [6656, 8448], "H": [79936, 6656]}
    assert slices["bus6"]["matrices"] == {"A": [4352, 6656], "O": [6656, 2048], "F": [15360, 6656], "D": [6656, 7680], "H": [77568, 6656]}
    assert slices["bus12"]["matrices"] == {"F": [7680, 6656], "D": [6656, 3840], "H": [44544, 6656]}
    assert slices["bus12"]["waves"] == 672

    bus12_src = codegen.emit_dense("g3_bus12", slices["bus12"])
    assert "NPH = 4" in bus12_src
    assert "head_gemv(" in bus12_src
    assert "parts_job<44544, 6656, 1, 1, 1, B, false>" in bus12_src
    assert bus12_src.index("head_gemv<<<") > bus12_src.index("prog<false><<<")

    plan_src = codegen.emit_plan(plan, ir, "glimmer_3card")
    assert "constexpr int CARDS[N_CARDS] = {3, 6, 12};" in plan_src
    assert "constexpr int FFN_ROWS[N_CARDS] = {8448, 7680, 3840};" in plan_src
    assert "constexpr int HEAD_ROWS[N_CARDS] = {79936, 77568, 44544};" in plan_src
    assert "constexpr int HEADS_BY_CARD[N_CARDS] = {16, 16, 0};" in plan_src
    assert "Path::kP2p, tp::kModeBulkPeer, false, true" in plan_src
    assert "Path::kRam, tp::kModeTagged, false, false" in plan_src
    assert "static_assert(check_edges());" in plan_src

    alt = json.loads(json.dumps(plan))
    alt["decode"]["placement"]["ffn"]["ffn"] = {"3": 9216, "6": 6912, "12": 3840}
    alt["decode"]["placement"]["head"] = {"3": 81920, "6": 73728, "12": 46400}
    alt["decode"]["slices"] = {}
    alt_src = codegen.emit_plan(alt, ir, "glimmer_custom")
    assert "constexpr int FFN_ROWS[N_CARDS] = {9216, 6912, 3840};" in alt_src
    assert "constexpr int HEAD_ROWS[N_CARDS] = {81920, 73728, 46400};" in alt_src


@pytest.mark.parametrize("cards", [(3, 6), (3, 6, 12)])
def test_qwen4_peer_channel_hops_match_planner_edges(cards):
    ir = M.load("qwen4-35b-a3b")
    plan = P.Planner(ir, _p2p_machine(), cards).plan()
    src = codegen.emit_plan(plan, ir, f"qwen4_{len(cards)}c")

    for e in plan["decode"]["edges"]:
        path = "Path::kP2p" if e["path"] == "p2p" else "Path::kRam"
        mode = "tp::kModeBulkPeer" if (e["path"] == "p2p" and e["bytes"] > codegen.TAGGED_LIMIT_BYTES) else "tp::kModeTagged"
        duplex = "true" if e.get("duplex") else "false"
        immune = "true" if e.get("ddr4_immune") else "false"
        assert f"{{{e['from']}, {e['to']}, {e['bytes']}u," in src
        assert f"{path}, {mode}, {duplex}, {immune}}}," in src

    for e in plan["prefill"]["edges"]:
        path = "Path::kP2p" if e["path"] == "p2p" else "Path::kRam"
        mode = "tp::kModeBulkPeer" if (e["path"] == "p2p" and e["bytes"] > codegen.TAGGED_LIMIT_BYTES) else "tp::kModeTagged"
        assert f"{{{e['from']}, {e['to']}, {e['bytes']}u," in src
        assert f"{path}, {mode}, true, true}}," in src

    assert "HAS_SHARED = true, HAS_RECURRENCE = true;" in src
    assert "constexpr int SHARED_ROWS[N_CARDS] = {512," in src
    assert "constexpr int ASIDE_BUS[N_ASIDE] = {6};" in src
    assert 'constexpr const char* ASIDE_NAME[N_ASIDE] = {"rec.gate"};' in src
    send_tagged = src.split("peer_send_tagged_impl(")[1].split("FORGE_FI u32 peer_recv_tagged_impl")[0]
    send_bulk = src.split("peer_send_bulk_impl(")[1].split("FORGE_FI u32 peer_recv_bulk_impl")[0]
    assert "ldv(" not in send_tagged and "ld4(" not in send_tagged
    assert "ldv(" not in send_bulk and "ld4(" not in send_bulk
    assert "tp::Tx(tx)" in src and "ep.tx.argument()" in src and "handoff_lo, u32 handoff_hi" in src


def test_stage4_inkling_looped_visit_moe_separates_phys_visit_kv():
    ir = M.load("inkling-2-mini")
    plan = P.Planner(ir, _p2p_machine(), (3, 6, 12)).plan()
    src = codegen.emit_plan(plan, ir, "inkling_3card")

    assert "constexpr int N_PHYS_LAYERS = 24, N_VISITS = 48, N_KV_SLOTS = 48, LOOP_K = 1;" in src
    assert "constexpr bool IS_LOOPED = true;" in src
    assert "constexpr bool HAS_FFN = false, HAS_HEAD = true, HAS_EXPERTS = true, HAS_SHARED = false, HAS_RECURRENCE = false;" in src
    assert "constexpr int LAYER_VISIT[N_VISITS] = {" + ", ".join(str(i) for i in ir.layer_visit) + "};" in src
    assert "constexpr int KV_SLOT[N_VISITS] = {" + ", ".join(str(i) for i in range(48)) + "};" in src
    assert "constexpr int VISIT_COUNT[N_PHYS_LAYERS] = {" + ", ".join(["1"] * 6 + ["3"] * 12 + ["1"] * 6) + "};" in src
    assert "constexpr int EXPERTS_PER_LAYER = 128, TOP_K = 8, EXPERT_HID = 1152, EXPERT_TOTAL_SLOTS = 3072;" in src
    assert "constexpr int EXPERT_SLOTS[N_CARDS] = {1152, 1344, 576};" in src
    assert "constexpr int HEAD_ROWS[N_CARDS] = {78400, 77312, 45312};" in src
    assert "const int phys = phys_of(visit), kv = kv_slot_of(visit);" in src
    assert "const PhysLayerWeights& W = phys_tab[phys];" in src
    assert "kv_slot_store<2304><<<1, 256, 0, st>>>(kv_base, x, kv, slot_elems, token_pos);" in src
    assert "static_assert(check_visit_map());" in src
    assert "blk[8 + (size_t) j * 16u + (lane & 15)]" in src
    assert "(qbyte >> (4 * (lane >> 4))) & 15u" in src
    assert "#ifndef FORGE_LANES" in src

    looped_spec = dict(codegen.SPECS["qwen4_hub"], layers=3, layer_visit=[0, 1, 1, 2], shared=False)
    moe_src = codegen.emit_moe("looped_moe_test", looped_spec)
    assert "N_PHYS_LAYERS = 3, N_VISITS = 4, N_KV_SLOTS = 4;" in moe_src
    assert "J_SHARED = 0;" in moe_src
    assert "phys = phys_of(l)" in moe_src and "ka->tab)[phys]" in moe_src
    assert "kv_slot_of(l_) * STRIDE + S_REC" in moe_src
    assert "shared_gate_up_job" not in moe_src


def test_codegen_has_zero_model_specific_branches():
    source = (HERE / "codegen.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned = ("glimmer", "inkling", "qwen", "mistral", "intellect", "deepseek")

    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SPECS" for t in node.targets):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                low = sub.value.lower()
                assert not any(tok in low for tok in banned), f"model-specific literal found in codegen.py: {sub.value!r}"

    synthetic = {
        "name": "Mystery Loop 1B",
        "config": {
            "model_type": "",
            "num_hidden_layers": 3,
            "hidden_size": 512,
            "intermediate_size": 384,
            "moe_intermediate_size": 384,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "n_shared_experts": 0,
            "vocab_size": 4096,
            "sliding_window": 256,
            "hidden_act": "silu",
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
        },
        "layer_visit": [0, 1, 2, 1, 2],
        "quant": {"default": "Q4_K", "experts": "IQ4_XS", "router": "Q8", "head": "Q6_K", "embed": "Q5_K"},
        "trace": {"rows": 4},
    }
    ir = M.load(synthetic)
    plan = P.Planner(ir, _p2p_machine(), (3, 6, 12)).plan()
    out = codegen.emit_plan(plan, ir)
    assert "namespace forge::gen::plan_mystery_loop_1b {" in out
    assert "N_PHYS_LAYERS = 3, N_VISITS = 5, N_KV_SLOTS = 5, LOOP_K = 1;" in out
    assert "LAYER_VISIT[N_VISITS] = {0, 1, 2, 1, 2};" in out
    assert "EXPERT_TOTAL_SLOTS = 48" in out
    assert "HAS_SHARED = false" in out


def test_plan_kernels_use_only_explicit_plain_pal_args():
    cases = [
        ("glimmer-1.5-30b", (3, 6, 12)),
        ("qwen4-35b-a3b", (3, 6)),
        ("qwen4-35b-a3b", (3, 6, 12)),
        ("inkling-2-mini", (3, 6, 12)),
    ]
    plain_ptrs = {"uint4*", "SO*", "u32*", "float*", "uint8_t*", "tp::V*"}
    plain_vals = {"u32", "int", "float"}
    for model_name, cards in cases:
        ir = M.load(model_name)
        plan = P.Planner(ir, _p2p_machine(), cards).plan()
        src = codegen.emit_plan(plan, ir, f"chk_{model_name}_{len(cards)}")
        sigs = re.findall(r"__global__\s+void\s+(?:__launch_bounds__\(\d+\)\s+)?(\w+)\(([^)]*)\)", src)
        assert sigs
        for fn, arglist in sigs:
            for raw in arglist.split(","):
                tok = raw.strip()
                if not tok:
                    continue
                if "*" in tok:
                    ty = tok.rsplit("*", 1)[0].replace("const ", "").strip() + "*"
                    assert ty in plain_ptrs, f"{model_name} {fn}: non-plain pointer arg {tok!r}"
                else:
                    ty = tok.split()[0]
                    assert ty in plain_vals, f"{model_name} {fn}: non-scalar by-value arg {tok!r}"


def test_cli_from_plan_and_emit_slices(tmp_path):
    ir = M.load("glimmer-1.5-30b")
    plan = P.Planner(ir, _p2p_machine(), (3, 6, 12)).plan()
    plan_path = tmp_path / "glimmer_3c.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    out_dir = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, "-B", str(HERE / "codegen.py"), "--out", str(out_dir), "--from-plan", str(plan_path), "--ir", str(ROOT / "specs" / "glimmer-1.5-30b.json"), "--emit-slices", "--name", "g3"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert (out_dir / "plan_g3.gen.cuh").exists()
    assert (out_dir / "slice_g3_bus3.gen.cuh").exists()
    assert (out_dir / "slice_g3_bus6.gen.cuh").exists()
    assert (out_dir / "slice_g3_bus12.gen.cuh").exists()


def test_invalid_dense_subsets_and_buses_are_rejected():
    with pytest.raises(SystemExit):
        codegen.check_dense({"kind": "dense", "bus": 99, "tokens": 16, "layers": 1, "matrices": {"F": [512, 256], "D": [256, 256]}})
    with pytest.raises(SystemExit):
        codegen.check_dense({"kind": "dense", "bus": 12, "tokens": 16, "layers": 1, "matrices": {"F": [512, 256], "D": [512, 256]}})
    with pytest.raises(SystemExit):
        codegen.check_dense({"kind": "dense", "bus": 12, "tokens": 15, "layers": 1, "matrices": {"F": [512, 256], "D": [256, 256]}})


@pytest.mark.parametrize("model_name,tier_num", [
    ("dense-70b-q4", 2),
    ("intellect-4-284b", 3),
    ("mistral5-flash-422b-t2", 3),
    ("dense-120b-q4", 3),
])
def test_tier2_and_tier3_models_codegen_cleanly(model_name, tier_num):
    ir = M.load(model_name)
    plan = P.Planner(ir, P.Machine(), (3, 6, 12)).plan()
    assert plan["tier"]["number"] == tier_num
    src = codegen.emit_plan(plan, ir, f"t{tier_num}_{codegen.c_ident(model_name)}")
    assert f"constexpr int TIER = {tier_num}," in src
    assert "static_assert(check_visit_map());" in src
    assert "static_assert(check_edges());" in src
    plain_ptrs = {"uint4*", "SO*", "u32*", "float*", "uint8_t*", "tp::V*"}
    plain_vals = {"u32", "int", "float"}
    sigs = re.findall(r"__global__\s+void\s+(?:__launch_bounds__\(\d+\)\s+)?(\w+)\(([^)]*)\)", src)
    assert sigs
    for fn, arglist in sigs:
        for raw in arglist.split(","):
            tok = raw.strip()
            if not tok:
                continue
            if "*" in tok:
                ty = tok.rsplit("*", 1)[0].replace("const ", "").strip() + "*"
                assert ty in plain_ptrs, f"{model_name} {fn}: non-plain pointer arg {tok!r}"
            else:
                ty = tok.split()[0]
                assert ty in plain_vals, f"{model_name} {fn}: non-scalar by-value arg {tok!r}"
