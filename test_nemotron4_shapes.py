import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MISTRAL = HERE / "exec/models/mistral5"
sys.path[:0] = [str(HERE), str(MISTRAL)]
import mistral_spec
import model_ir as M

QUANT = {"default": "Q4"}
KINDS = ["linear_attention", "mlp"] * 2 + ["linear_attention"] + (["shortcut_moe_attn"] + ["shortcut_moe_gdp"] * 2 + ["linear_attention"]) * 2
TINY = {
    "model_type": "nemotron_shortcut", "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "head_dim": 8, "num_attention_heads": 4, "num_key_value_heads": 1,
    "rms_norm_eps": 1e-5, "mlp_hidden_act": "relu2", "activation_clamp_value": 4.0, "layer_types": ["linear_attention", "mlp", "shortcut_moe_gdp"], "index_topk": None,
    "gdp_num_heads": 4, "gdp_num_groups": 4, "gdp_head_dim": 8, "gdp_key_head_dim": 16, "gdp_num_householder": 2, "gdp_conv_kernel": 4, "gdp_norm_eps": 1e-5,
    "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16, "moe_latent_size": 8, "moe_shared_expert_intermediate_size": 16, "routed_scaling_factor": 2.5,
    "moe_use_norm_before_up_proj": True, "moe_shortcut_post_norm": False, "wide_residual_num_streams": 2, "wide_residual_learned_retention": True, "wide_residual_retention_max_forget": 0.2}
LARGE = {
    **TINY, "vocab_size": 131072, "hidden_size": 4096, "intermediate_size": 16384, "head_dim": 256, "num_attention_heads": 16, "layer_types": KINDS, "num_hidden_layers": len(KINDS),
    "index_topk": 2048, "index_head_dim": 128, "gdp_num_heads": 32, "gdp_num_groups": 32, "gdp_head_dim": 64, "gdp_key_head_dim": 128, "gdp_num_householder": 3,
    "n_routed_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 4096, "moe_latent_size": 1024, "moe_shared_expert_intermediate_size": 4096, "wide_residual_num_streams": 3}


def nano():
    return json.loads((M.SPECS / "mistral5-nano-95b.json").read_text(encoding="utf-8"))["config"]


def test_header_is_the_spec():
    assert (MISTRAL / "mistral_spec.hpp").read_text(encoding="utf-8") == mistral_spec.header(nano())


def test_live_blocks_are_unchanged():
    ints, floats, rows = mistral_spec.live()
    assert rows[:5] == [("M", "-", 0, 1, -1), ("M", "-", 2, 3, -1), ("M", "0", 4, -1, -1), ("*", "E", 5, 5, 0), ("M", "E", 7, 7, 1)]
    assert rows[-2:] == [("M", "-", 68, 69, -1), ("M", "-", 70, 71, -1)] and (ints["kRawLayers"], len(rows), ints["kMoeBlocks"]) == (72, 40, 28)
    assert floats["kIdxWScale"] == pytest.approx(0.044194173824159216, rel=1e-12)


def test_mistral_names_pass_through():
    c = nano()
    assert M.nemotron4(c) is c


def test_nemotron_names_give_the_same_model():
    c = nano()
    names = {v: k for k, v in M.NEMOTRON4_LAYERS.items()}
    kinds, at, pattern = [], 0, c["hybrid_layer_pattern"]
    while at < len(pattern):
        step = 2 if pattern[at:at + 2] in names else 1
        kinds.append(names[pattern[at:at + step]])
        at += step
    g, m, wide = c["gdp"], c["moe"], c["residual"]["wide_residual"]
    n = {
        "model_type": "nemotron_shortcut", "vocab_size": c["vocab_size"], "hidden_size": c["dim"], "intermediate_size": c["hidden_dim"], "head_dim": c["head_dim"], "num_attention_heads": c["n_heads"],
        "num_key_value_heads": c["n_kv_heads"], "rms_norm_eps": c["norm_eps"], "mlp_hidden_act": "relu2", "activation_clamp_value": 16.0, "layer_types": kinds, "index_topk": 2048, "index_head_dim": 128,
        "gdp_num_heads": g["n_v_heads"], "gdp_num_groups": g["n_qk_heads"], "gdp_head_dim": g["v_head_dim"], "gdp_key_head_dim": g["qk_head_dim"], "gdp_num_householder": g["num_householder"],
        "gdp_conv_kernel": g["conv_kernel_size"], "gdp_norm_eps": 1e-5, "n_routed_experts": m["num_experts"], "num_experts_per_tok": m["num_experts_per_tok"], "moe_intermediate_size": m["expert_hidden_dim"],
        "moe_latent_size": m["expert_latent_dim"], "moe_shared_expert_intermediate_size": m["expert_hidden_dim"], "routed_scaling_factor": m["routed_scale"], "moe_use_norm_before_up_proj": True,
        "moe_shortcut_post_norm": False, "wide_residual_num_streams": wide["num_residuals"], "wide_residual_learned_retention": True, "wide_residual_retention_max_forget": 0.1, "expert_read_share": 0.58}
    a, b = mistral_spec.shape(c), mistral_spec.shape(n)
    apart = {k for k in a[0] if a[0][k] != b[0][k]}
    assert apart == {"kIdxHeads", "kRawLayers"} and b[0]["kIdxHeads"] == 1
    assert {k for k in a[1] if a[1][k] != b[1][k]} == {"kIdxWScale"}
    assert [r[:2] for r in a[2]] == [r[:2] for r in b[2]]
    left, right = M.build(c, QUANT), M.build(n, QUANT)
    assert left.expert_count == right.expert_count and left.experts == right.experts and len(left.layers) == len(right.layers)
    assert left.dense_weights - right.dense_weights == 8 * 3 * 128 * 3072


def test_vllm_tiny_config():
    ir = M.build(TINY, QUANT)
    rec, experts = ir.layers[0].first(M.Recurrence), ir.experts
    assert [l.name for l in ir.layers] == ["M-", "ME"] and ir.layers[0].first(M.Residual).streams == 2
    assert (rec.heads, rec.key_dim, rec.value_dim, rec.steps, rec.conv) == (4, 16, 8, 2, 4) and rec.proj[0].rows == 4 * 16 + 2 * 4 * (16 + 8)
    assert (experts.count, experts.top_k, experts.down.rows, experts.shared.rows) == (8, 2, 8, 16)
    with pytest.raises(ValueError, match="page index"):
        mistral_spec.header(TINY)


def test_large_config_gives_a_header():
    ints, floats, rows = mistral_spec.shape(LARGE)
    assert (ints["kDim"], ints["kGdpHeads"], ints["kLatent"], ints["kIdxHeads"], ints["kBlocks"], ints["kMoeBlocks"]) == (4096, 32, 1024, 1, 11, 6)
    assert rows[0] == ("M", "-", 0, 1, -1) and rows[3] == ("*", "E", 5, 5, 0) and rows[4] == ("M", "E", 6, 6, 1)
    assert floats["kMaxForget"] == 0.2 and floats["kRelu2Clamp"] == 4.0


@pytest.mark.parametrize("change,why", [
    ({"layer_types": ["linear_attention", "mamba"]}, "mamba"),
    ({"layer_types": ["mlp", "linear_attention"]}, "no mixer"),
    ({"num_hidden_layers": 4}, "disagrees"),
    ({"gdp_num_groups": 2}, "gdp_num_groups"),
    ({"mlp_hidden_act": "gelu"}, "gelu"),
])
def test_what_forge_cannot_read_is_refused(change, why):
    with pytest.raises(ValueError, match=why):
        M.build({**TINY, **change}, QUANT)


@pytest.mark.parametrize("change", [{"gdp_g_clamp_value": 3.0}, {"moe_shortcut_post_norm": True}, {"moe_use_norm_before_up_proj": False}, {"moe_shared_expert_intermediate_size": 8192}])
def test_what_the_kernels_cannot_run_is_refused(change):
    with pytest.raises(ValueError, match="kernels"):
        mistral_spec.header({**LARGE, **change})
