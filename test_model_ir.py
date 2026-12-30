import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_ir as M

QUANT = {"default": "Q4_K", "experts": "IQ4_XS"}
PLAIN = dict(num_hidden_layers=4, hidden_size=512, num_attention_heads=8, vocab_size=2048, intermediate_size=1024)
THREE_TO_ONE = ["linear_attention"] * 3 + ["full_attention"]
GDN = dict(linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=48, linear_value_head_dim=128)
QWEN4 = dict(GDN, hc_count=4, hc_lowrank=320, indexer_budget=2048, indexer_compress_ratio=4, indexer_head_dim=128, indexer_n_heads=4)
FLASH_NEXT = {
    "model_type": "qwen4_exp",
    "text_config": dict(
        QWEN4, model_type="qwen4_exp_text", hidden_size=2560, num_hidden_layers=48, num_attention_heads=24, num_key_value_heads=2, head_dim=256, layer_types=THREE_TO_ONE * 12, num_experts=512, num_experts_per_tok=10,
        moe_intermediate_size=640, shared_expert_intermediate_size=640, vocab_size=248320, heads_per_ngram=8, ngram_vocab_size_base=20000000, ple_embed_dim=2560, ple_layer_ids=[2], rope_parameters={"rope_theta": 10000000},
    ),
}
QWEN4_DENSE = {"model_type": "qwen4", "text_config": dict(QWEN4, model_type="qwen4_text", hidden_size=5120, num_hidden_layers=64, num_attention_heads=24, num_key_value_heads=2, head_dim=256, layer_types=THREE_TO_ONE * 16, intermediate_size=17408, vocab_size=248320)}
NEMOTRON4 = {
    "model_type": "nemotron4",
    "text_config": dict(
        model_type="nemotron4_text", vocab_size=128, hidden_size=32, intermediate_size=64, head_dim=8, num_attention_heads=4, num_key_value_heads=1, layer_types=["linear_attention", "mlp", "shortcut_moe_gdp"], num_hidden_layers=3, gdp_num_heads=4,
        gdp_num_householder=2, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=16, moe_latent_size=8, wide_residual_num_streams=2,
    ),
}
NEMOTRON3 = dict(PLAIN, model_type="nemotron_h", hybrid_override_pattern="MEM*", mamba_num_heads=64, ssm_state_size=128, n_routed_experts=128, num_experts_per_tok=6, moe_intermediate_size=1856)
KIMI = dict(PLAIN, model_type="kimi_linear", linear_attn_config={"kda_layers": [1, 2, 3], "full_attn_layers": [4]}, kv_lora_rank=512, num_experts=256, num_experts_per_token=8, moe_intermediate_size=1024)
LING = {"model_type": "bailing_moe_v3_vl", "text_config": dict(PLAIN, model_type="bailing_hybrid", kda_lower_bound=-5, short_conv_kernel_size=4, kv_lora_rank=512, num_experts=512, num_experts_per_tok=8, moe_intermediate_size=768)}
GLM_LITE = dict(PLAIN, model_type="glm4_moe_lite", q_lora_rank=768, kv_lora_rank=512, n_routed_experts=64, num_experts_per_tok=4, moe_intermediate_size=1536)
QWEN38 = {"model_type": "qwen3_5", "text_config": {**PLAIN, **GDN, "model_type": "qwen3_5_text", "layer_types": THREE_TO_ONE}}
INKLING = {"model_type": "inkling2_loop", "text_config": dict(PLAIN, model_type="inkling2_loop_text", sconv_kernel_size=4, local_layer_ids=[0, 1, 2], loop_config={"num_passes": 3}, n_routed_experts=128, num_experts_per_tok=8, moe_intermediate_size=1152)}
LFM3 = dict(PLAIN, model_type="lfm3", num_key_value_heads=4, layer_kv_heads=[0, 4, 0, 4], layer_types=["shortconv", "full_attention", "shortconv", "sliding_attention"], sliding_window=256, use_sandwich_norm=True, attn_head_gate=True)
STRANGERS = {"flash-next": FLASH_NEXT, "nemotron 3": NEMOTRON3, "kimi linear": KIMI, "ling": LING, "glm lite": GLM_LITE, "inkling as published": INKLING}
CUT_SHORT = {
    "qwen4 dense": (QWEN4_DENSE, "qwen4_text: no rope_parameters", {"rope_parameters": {"rope_theta": 10000000}}),
    "qwen 3.8": (QWEN38, "qwen3_5_text: no num_key_value_heads, head_dim, rope_parameters, hidden_act", {"num_key_value_heads": 2, "head_dim": 64, "rope_parameters": {"rope_theta": 10000000}, "hidden_act": "silu"}),
    "nemotron 4": (NEMOTRON4, "nemotron4_text: .* without rms_norm_eps, mlp_hidden_act, gdp_num_groups", {
        "rms_norm_eps": 1e-5, "mlp_hidden_act": "relu2", "gdp_num_groups": 4, "gdp_head_dim": 8, "gdp_key_head_dim": 16, "gdp_conv_kernel": 4, "gdp_norm_eps": 1e-5, "moe_shared_expert_intermediate_size": 16, "routed_scaling_factor": 2.5}),
}
BARE = {**STRANGERS, **{name: config for name, (config, _, _) in CUT_SHORT.items()}}


def refused(config, words=None):
    with pytest.raises(M.UnknownArchitecture, match=words):
        M.load({"config": config, "quant": QUANT})


@pytest.mark.parametrize("name", STRANGERS)
def test_a_model_without_a_builder_is_refused(name):
    refused(STRANGERS[name])


@pytest.mark.parametrize("name", CUT_SHORT)
def test_a_known_model_names_what_its_config_lacks_and_builds_once_it_is_there(name):
    config, words, rest = CUT_SHORT[name]
    refused(config, words)
    whole = {**config, "text_config": {**config["text_config"], **rest}}
    assert M.load({"config": whole, "quant": QUANT}).dim == config["text_config"]["hidden_size"]


@pytest.mark.parametrize("name", BARE)
def test_its_parts_give_it_away_without_a_model_type(name):
    c = BARE[name]
    bare = {**c, **c.get("text_config", {})}
    bare.pop("text_config", None)
    bare.pop("model_type")
    refused(bare, "layer types|parts a plain transformer lacks")


def test_the_error_names_the_model_and_the_parts():
    refused(NEMOTRON4, "nemotron4_text: .*gdp_num_heads.*moe_latent_size.*wide_residual_num_streams")
    refused(dict(PLAIN, layer_types=["full_attention", "mlp", "shortcut_moe_gdp", "full_attention"]), "layer types mlp, shortcut_moe_gdp")


@pytest.mark.parametrize("key", ["linear_num_key_heads", "gdp_num_heads", "kda_lower_bound", "mamba_num_heads", "ssm_state_size", "hybrid_override_pattern", "hc_count", "kv_lora_rank", "indexer_n_heads", "index_topk", "moe_latent_size", "ple_layer_ids", "sconv_kernel_size", "loop_config"])
def test_one_foreign_part_is_enough_and_an_empty_one_is_not(key):
    refused(dict(PLAIN, model_type="llama", **{key: 4}), key)
    assert M.load({"config": dict(PLAIN, model_type="llama", **{key: None}), "quant": QUANT}).kinds.total() == 4


@pytest.mark.parametrize("name,kind", [("qwen4-35b-a3b", "sliding_attention"), ("intellect-4-284b", "linear_attention"), ("glimmer-1.5-30b", "linear_attention")])
def test_a_known_model_with_a_new_layer_type_is_refused(name, kind):
    spec = M.json.loads((M.SPECS / (name + ".json")).read_text(encoding="utf-8"))
    c = spec["config"].get("text_config") or spec["config"]
    c["layer_types"][0] = kind
    with pytest.raises(M.UnknownArchitecture, match=kind):
        M.load(spec)


@pytest.mark.parametrize("pattern,words", [("M-MXME", "layers X"), ("M-M", "blocks in hybrid_layer_pattern")])
def test_a_hybrid_pattern_is_read_whole(pattern, words):
    spec = M.json.loads((M.SPECS / "mistral5-nano-95b.json").read_text(encoding="utf-8"))
    spec["config"]["hybrid_layer_pattern"] = pattern
    with pytest.raises(M.UnknownArchitecture, match=words):
        M.load(spec)


def test_layer_lists_must_cover_every_layer():
    refused(dict(PLAIN, layer_types=["full_attention"] * 3), "3 layer_types for 4 layers")
    refused(dict(PLAIN, layer_types=["sliding_attention"] * 4), "no sliding_window")


@pytest.mark.parametrize("name", sorted(p.stem for p in M.SPECS.glob("*.json")))
def test_every_shipped_spec_still_builds(name):
    assert M.load(name).layers


@pytest.mark.parametrize("kind", [None, "", "llama", "mistral", "qwen3", "qwen3_moe", "glm4_moe", "gpt_oss"])
def test_plain_transformers_still_build(kind):
    ir = M.load({"config": dict(PLAIN, model_type=kind), "quant": QUANT})
    assert {layer.name for layer in ir.layers} == {"global"}


def test_lfm3_builds_its_three_layer_kinds():
    ir = M.load({"config": LFM3, "quant": QUANT})
    assert [layer.name for layer in ir.layers] == ["shortconv", "global", "shortconv", "sliding"]
    refused(dict(LFM3, layer_types=["shortconv", "full_attention", "shortconv", "linear_attention"]), "linear_attention")
