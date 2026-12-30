import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_ir as M

QUANT = {"default": "Q4_K", "head": "Q6_K", "index": "BF16"}
DENSE = {
    "model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "hidden_act": "silu", "output_gate_type": "swish", "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 64,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16, "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}, "vocab_size": 248320}}
HF = {
    "model_type": "qwen4", "text_config": {
        "model_type": "qwen4_text", "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 12288, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 256, "rope_parameters": {"rope_theta": 10000000}, "vocab_size": 248320}}


def shape(name):
    text = (HERE / "exec/models/qwen4/qwen4_shape.hpp").read_text(encoding="utf-8")
    body = re.search(r"struct %s \{(.*?)\n\};" % name, text, re.S).group(1)
    return {**{k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+)", body)}, "gate": re.search(r"Gate::(\w+);", body).group(1).lower()}


def check(ir, name):
    s = shape(name)
    rec, full = next(l.first(M.Recurrence) for l in ir.layers if l.first(M.Recurrence)), next(l.first(M.Attention) for l in ir.layers if l.first(M.Attention))
    assert (ir.dim, len(ir.layers), ir.embeddings[0].rows) == (s["hidden"], s["layers"], s["vocab"])
    assert ir.layers[0].first(M.Residual).streams == s["streams"]
    assert (rec.heads, rec.key_dim, rec.gate) == (s["rec_values"], s["rec_dim"], s["gate"])
    assert rec.proj[0].rows == (2 * s["rec_keys"] + s["rec_values"]) * s["rec_dim"]
    assert (full.q_heads, full.kv_heads, full.key_dim) == (s["q_heads"], s["kv_heads"], s["head_dim"])
    assert (full.index_heads, full.index_dim, full.budget) == (s["index_heads"], s["index_dim"], s["index_budget"])
    experts, dense = ir.experts, ir.layers[0].first(M.FeedForward)
    assert (experts.count, experts.top_k) == (s["experts"], s["picked"]) if s["experts"] else experts is None and dense.rows == s["dense_ffn"]


def test_live_shape_matches_its_spec():
    check(M.load("qwen4-35b-a3b"), "Moe35")


def test_dense_shapes_match_their_configs():
    ir = M.build(DENSE, QUANT)
    check(ir, "Dense27")
    assert {l.name for l in ir.layers} == {"gdn", "global"} and len(ir.embeddings) == 1
    assert ir.layers[0].first(M.Residual) == M.Residual()
    assert 26.85e9 < ir.weights() < 26.9e9
    ir = M.build(HF, QUANT)
    check(ir, "DenseHf4")
    assert ir.layers[3].first(M.Attention).proj[-2].rows == 16 * 256 and [l.name for l in ir.layers[:4]] == ["gdn", "gdn", "gdn", "qsa"]


def test_gate_falls_back_to_the_hidden_act():
    c = json.loads(json.dumps(DENSE))
    del c["text_config"]["output_gate_type"]
    assert M.build(c, QUANT).layers[0].first(M.Recurrence).gate == "silu"
    c["text_config"]["output_gate_type"] = "relu"
    with pytest.raises(KeyError):
        M.build(c, QUANT)


def test_unknown_layer_type_is_refused():
    c = json.loads(json.dumps(DENSE))
    c["text_config"]["layer_types"][0] = "mamba"
    with pytest.raises(ValueError, match="mamba"):
        M.build(c, QUANT)
