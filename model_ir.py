from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

SPECS = Path(__file__).resolve().parent / "specs"


@dataclass(frozen=True)
class Quant:
    name: str
    bits: float
    integer: bool = True
    planes: tuple = ()

    def bytes(self, weights):
        return weights * self.bits / 8


FORMATS = {q.name: q for q in (
    Quant("F32", 32, False), Quant("F16", 16, False), Quant("BF16", 16, False),
    Quant("FP8", 8.25, False), Quant("FP6", 6, False), Quant("MXFP4", 4.25), Quant("MXFP4_S2", 4.0794),
    Quant("Q8", 8), Quant("Q6", 6), Quant("Q4", 4), Quant("Q2", 2),
    Quant("Q8_0", 8.5), Quant("Q6_K", 6.5625), Quant("Q5_K", 5.5), Quant("Q4_K", 4.5), Quant("IQ4_XS", 4.25), Quant("Q4_0", 4.5), Quant("Q2_K", 2.625),
    Quant("INT4_G256", 4.125), Quant("PLANES_2_2", 4.25, True, (2.25, 2.0)), Quant("T2_199", 1.99, True),
)}


@dataclass(frozen=True)
class MatMul:
    name: str
    rows: int
    cols: int
    quant: Quant
    split: str = "whole"

    @property
    def weights(self):
        return self.rows * self.cols

    @property
    def bytes(self):
        return self.quant.bytes(self.weights)


@dataclass(frozen=True)
class Rope:
    dim: int
    theta: float


@dataclass(frozen=True)
class Norm:
    dim: int
    count: int = 1


@dataclass(frozen=True)
class Residual:
    streams: int = 1
    read: tuple = ()
    write: tuple = ()


@dataclass(frozen=True)
class Attention:
    kind: str
    q_heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    proj: tuple
    out: MatMul
    window: int = 0
    ratio: int = 1
    budget: int = 0
    index_heads: int = 0
    index_dim: int = 0
    index_ratio: int = 1
    key_bits: float = 8
    value_bits: float = 8
    rope: Rope | None = None

    @property
    def heads(self):
        return self.q_heads

    def cells(self, ctx):
        return max(1, min(ctx, self.window or ctx) // self.ratio)

    def cell_bytes(self):
        return self.kv_heads * (self.key_dim * self.key_bits + self.value_dim * self.value_bits) / 8

    def index_cells(self, ctx):
        return ctx // self.index_ratio if self.index_heads else 0

    def store_bytes(self, ctx):
        return self.cells(ctx) * self.cell_bytes() + self.index_cells(ctx) * self.index_dim

    def scored(self, ctx):
        return min(self.cells(ctx), self.budget or self.cells(ctx))

    def macs(self, ctx):
        return self.q_heads * self.scored(ctx) * (self.key_dim + self.value_dim) + self.index_heads * self.index_cells(ctx) * self.index_dim


@dataclass(frozen=True)
class Recurrence:
    kind: str
    heads: int
    key_dim: int
    value_dim: int
    proj: tuple
    out: MatMul
    steps: int = 1
    conv: int = 0
    state_bits: float = 32
    gate: str = "sigmoid"

    @property
    def elements(self):
        return self.heads * self.key_dim * self.value_dim

    def store_bytes(self, ctx):
        return self.elements * self.state_bits / 8


@dataclass(frozen=True)
class FeedForward:
    act: str
    up: tuple
    down: MatMul

    @property
    def rows(self):
        return self.down.cols


@dataclass(frozen=True)
class Router:
    experts: int
    top_k: int
    proj: MatMul
    reduce: MatMul | None = None


@dataclass(frozen=True)
class Experts:
    count: int
    top_k: int
    up: tuple
    down: MatMul
    shared: FeedForward | None = None
    restore: MatMul | None = None
    read_share: float = 1.0

    @property
    def weights(self):
        return sum(m.weights for m in self.up) + self.down.weights

    @property
    def bytes(self):
        return sum(m.bytes for m in self.up) + self.down.bytes


@dataclass(frozen=True)
class Embedding:
    name: str
    rows: int
    dim: int
    quant: Quant
    home: str = "ram"

    @property
    def weights(self):
        return self.rows * self.dim

    @property
    def bytes(self):
        return self.quant.bytes(self.weights)


@dataclass(frozen=True)
class Head:
    proj: MatMul
    screen: Quant | None = None


PRIMITIVES = (Quant, MatMul, Rope, Norm, Residual, Attention, Recurrence, FeedForward, Router, Experts, Embedding, Head)


def matmuls(op):
    if isinstance(op, MatMul):
        yield op
    elif isinstance(op, tuple):
        for x in op:
            yield from matmuls(x)
    elif isinstance(op, PRIMITIVES) and not isinstance(op, (Quant, Experts)):
        for f in dataclasses.fields(op):
            yield from matmuls(getattr(op, f.name))
    elif isinstance(op, Experts):
        yield from matmuls(op.shared)
        yield from matmuls(op.restore)


@dataclass(frozen=True)
class Layer:
    name: str
    ops: tuple

    def first(self, *kinds):
        return next((o for o in self.ops if isinstance(o, kinds)), None)

    @property
    def dense_weights(self):
        return sum(m.weights for m in matmuls(self.ops))

    @property
    def dense_bytes(self):
        return sum(m.bytes for m in matmuls(self.ops))


@dataclass(frozen=True)
class ModelIR:
    name: str
    dim: int
    layers: tuple
    embeddings: tuple
    head: Head
    source: str = ""
    trace: dict = dataclasses.field(default_factory=dict)
    layer_visit: tuple[int, ...] | None = None

    def __post_init__(self):
        visits = self.layer_visit
        if visits is None:
            visits = range(len(self.layers))
        elif not isinstance(visits, (list, tuple)) or not visits:
            raise ValueError("layer_visit must be a nonempty list of layer indices")
        if any(type(i) is not int or not 0 <= i < len(self.layers) for i in visits):
            raise ValueError("layer_visit references an invalid layer index")
        object.__setattr__(self, "layer_visit", tuple(visits))

    def looped(self, k):
        if type(k) is not int or k < 1:
            raise ValueError("loop count k must be a positive integer")
        return self if k == 1 else dataclasses.replace(self, layer_visit=self.layer_visit * k)

    @cached_property
    def visits(self):
        return tuple(self.layers[i] for i in self.layer_visit)

    @cached_property
    def visit_kinds(self):
        return Counter(self.visits)

    @cached_property
    def expert_visits(self):
        return tuple(i for i, layer in enumerate(self.visits) if layer.first(Experts))

    @cached_property
    def kinds(self):
        return Counter(self.layers)

    @cached_property
    def experts(self):
        return next((o for l in self.layers for o in l.ops if isinstance(o, Experts)), None)

    @cached_property
    def expert_layers(self):
        return sum(1 for l in self.layers if l.first(Experts))

    @cached_property
    def expert_count(self):
        return sum(l.first(Experts).count for l in self.layers if l.first(Experts))

    @property
    def dense_weights(self):
        return sum(l.dense_weights for l in self.layers) + self.head.proj.weights

    @property
    def dense_bytes(self):
        return sum(l.dense_bytes for l in self.layers) + self.head.proj.bytes

    def weights(self, tables=False):
        e = self.experts
        return self.dense_weights + (self.expert_count * e.weights if e else 0) + sum(t.weights for t in self.embeddings if tables or t.name == "tokens")


class Recipe:
    def __init__(self, quant):
        self.quant = quant

    def __call__(self, role):
        found = self.quant.get(role) or self.quant.get(role.split(".")[0]) or self.quant["default"]
        return found if isinstance(found, Quant) else FORMATS[found]


def matrix(q, role, rows, cols, split="whole"):
    return MatMul(role, rows, cols, q(role), split)


def feed_forward(q, role, act, dim, hidden, gated=True):
    up = tuple(matrix(q, role + ".up", hidden, dim, "rows") for _ in range(2 if gated else 1))
    return FeedForward(act, up, matrix(q, role + ".down", dim, hidden, "cols"))


def moe(q, dim, count, top_k, hidden, shared_hidden=0, act="silu", latent=0, gated=True, read_share=1.0):
    inner = latent or dim
    up = tuple(matrix(q, "experts.up", hidden, inner) for _ in range(2 if gated else 1))
    router = Router(count, top_k, matrix(q, "router", count, dim), matrix(q, "latent.down", latent, dim) if latent else None)
    shared = feed_forward(q, "shared", act, dim, shared_hidden, gated) if shared_hidden else None
    experts = Experts(count, top_k, up, matrix(q, "experts.down", inner, hidden), shared, matrix(q, "latent.up", dim, latent) if latent else None, read_share)
    return router, experts


def attention(q, kind, dim, heads, kv_heads, head_dim, gate=False, theta=0.0, **more):
    proj = [matrix(q, "attn.q", heads * head_dim, dim, "heads")]
    if gate:
        proj.append(matrix(q, "attn.gate", heads * head_dim, dim, "heads"))
    proj += [matrix(q, "attn.k", kv_heads * head_dim, dim, "kv"), matrix(q, "attn.v", kv_heads * head_dim, dim, "kv")]
    return Attention(kind, heads, kv_heads, head_dim, head_dim, tuple(proj), matrix(q, "attn.out", dim, heads * head_dim, "heads"), rope=Rope(head_dim, theta) if theta else None, **more)


def transformer(c, q):
    dim, heads, n = c["hidden_size"], c["num_attention_heads"], c["num_hidden_layers"]
    kv_heads = c.get("num_key_value_heads") or heads
    head_dim = c.get("head_dim") or dim // heads
    muse = (c.get("model_type") or "").startswith("muse_glimmer")
    kinds = c.get("layer_types") or ["full_attention"] * n
    thetas = c.get("layer_rope_theta") or [(c.get("rope_parameters") or {}).get("rope_theta") or c.get("rope_theta") or 10000.0] * n
    count = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts") or 0
    dense_first = c.get("first_k_dense_replace", 0)
    act = c.get("hidden_activation") or c.get("hidden_act") or "silu"
    ends = (Norm(dim),) if muse else ()
    layers = []
    for i in range(n):
        sliding = kinds[i] == "sliding_attention"
        mixer = attention(q, "sliding" if sliding else "global", dim, heads, kv_heads, head_dim, muse, thetas[i], window=c.get("sliding_window") or 0 if sliding else 0, key_bits=c.get("kv_key_bits", 8), value_bits=c.get("kv_value_bits", 8))
        if count and i >= dense_first:
            shared = c.get("shared_expert_intermediate_size") or c.get("n_shared_experts", 0) * c.get("moe_intermediate_size", 0)
            channel = moe(q, dim, count, c["num_experts_per_tok"], c.get("moe_intermediate_size") or c["intermediate_size"], shared, act)
        else:
            channel = (feed_forward(q, "ffn", act, dim, c["intermediate_size"]),)
        name = ("sliding" if sliding else "global") + (".moe" if count and i >= dense_first else "")
        layers.append(Layer(name, (Residual(), Norm(dim), mixer) + ends + (Residual(), Norm(dim)) + channel + ends))
    return dim, layers, c["vocab_size"], ()


QWEN4_DENSE = {
    "hidden_act": "silu", "hc_count": 4, "hc_lowrank": 320, "indexer_n_heads": 16, "indexer_kv_heads": 1, "indexer_head_dim": 256, "indexer_budget": 2048, "indexer_compress_ratio": 4,
    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
}
GATES = {"sigmoid": "sigmoid", "silu": "silu", "swish": "silu"}


def qwen4(c, q):
    if c["model_type"] in ("qwen4", "qwen4_text"):
        c = {**QWEN4_DENSE, **c}
    dim, streams = c["hidden_size"], c.get("hc_count") or 1
    wide = streams * dim
    residual = Residual(streams, (matrix(q, "residual.down", c["hc_lowrank"], wide), matrix(q, "residual.up", wide, c["hc_lowrank"]))) if streams > 1 else Residual()
    gate = GATES[c.get("output_gate_type") or c["hidden_act"]]
    keys, values, kd, vd = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
    inner = values * vd
    gdn = Recurrence("gdn", values, kd, vd, (matrix(q, "rec.in", 2 * keys * kd + inner, dim, "heads"), matrix(q, "rec.gate", inner, dim, "heads")), matrix(q, "rec.out", dim, inner, "heads"), conv=c["linear_conv_kernel_dim"], gate=gate)
    indexed = bool(c.get("indexer_n_heads"))
    more = {"budget": c["indexer_budget"], "index_heads": c["indexer_n_heads"], "index_dim": c["indexer_head_dim"], "index_ratio": c["indexer_compress_ratio"]} if indexed else {}
    full = attention(q, "sparse" if indexed else "global", dim, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], True, c["rope_parameters"]["rope_theta"], key_bits=8.5, value_bits=8.5, **more)
    if indexed:
        full = dataclasses.replace(full, proj=full.proj + (matrix(q, "index.q", c["indexer_n_heads"] * c["indexer_head_dim"], dim), matrix(q, "index.k", c["indexer_head_dim"], dim)))
    if c.get("num_experts"):
        channel = moe(q, dim, c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"], c.get("shared_expert_intermediate_size") or 0)
    else:
        channel = (feed_forward(q, "ffn", c.get("hidden_act", "silu"), dim, c["intermediate_size"]),)
    ngram = c.get("ple_layer_ids") or ()
    every = c.get("full_attention_interval") or 4
    kinds = c.get("layer_types") or ["linear_attention" if (i + 1) % every else "full_attention" for i in range(c["num_hidden_layers"])]
    layers = []
    for i, kind in enumerate(kinds):
        mixer, name = (gdn, "gdn") if kind == "linear_attention" else (full, "qsa" if indexed else "global")
        extra = ()
        if i + 1 in ngram:
            extra, name = (Norm(wide, 3), matrix(q, "ngram.key", wide, c["ple_embed_dim"]), matrix(q, "ngram.value", dim, c["ple_embed_dim"])), name + "+ngram"
        layers.append(Layer(name, extra + (residual, Norm(dim), mixer, residual, Norm(dim)) + channel))
    tables = 2 * c["heads_per_ngram"] if ngram else 0
    return dim, layers, c["vocab_size"], (Embedding("ngram", tables * c["ngram_vocab_size_base"], c["ple_embed_dim"] // tables, q("table")),) if ngram else ()


def mistral5(c, q):
    dim, g, m, dsa = c["dim"], c["gdp"], c["moe"], c["dsa"]
    qk, v, steps = g["n_qk_heads"] * g["qk_head_dim"], g["n_v_heads"] * g["v_head_dim"], g["num_householder"]
    residual = Residual(c["residual"]["wide_residual"]["num_residuals"])
    act = c["ffn_type"]
    gdp = Recurrence("gdp", g["n_v_heads"], g["qk_head_dim"], g["v_head_dim"], (matrix(q, "rec.in", qk + steps * (qk + v), dim, "heads"), matrix(q, "rec.gate", v, dim, "heads")), matrix(q, "rec.out", dim, v, "heads"), steps, g["conv_kernel_size"])
    msa = attention(q, "sparse" if dsa["topk"] else "global", dim, c["n_heads"], c["n_kv_heads"], c["head_dim"], budget=dsa["topk"], index_heads=dsa["n_heads"], index_dim=dsa["head_dim"])
    if dsa["topk"]:
        msa = dataclasses.replace(msa, proj=msa.proj + (matrix(q, "index.q", dsa["n_heads"] * dsa["head_dim"], dim), matrix(q, "index.k", dsa["head_dim"], dim)))
    router, experts = moe(q, dim, m["num_experts"], m["num_experts_per_tok"], m["expert_hidden_dim"], m.get("shared_hidden_dim") or m["num_shared_experts"] * m["expert_hidden_dim"], act, m["expert_latent_dim"], False, c.get("expert_read_share", 1.0))
    ffn = feed_forward(q, "ffn", act, dim, c["hidden_dim"], False)
    layers = []
    for mixer, channel in re.findall(r"([M*])([E-]?)", c["hybrid_layer_pattern"]):
        first = (router,) if channel == "E" and m["shortcut_moe_pos1"] else ()
        ops = (residual, Norm(dim)) + first + (gdp if mixer == "M" else msa,)
        if channel == "E":
            ops += (residual, Norm(dim)) + (() if first else (router,)) + (experts,)
        elif channel == "-":
            ops += (residual, Norm(dim), ffn)
        layers.append(Layer(mixer + channel, ops))
    return dim, layers, c["vocab_size"], ()


NEMOTRON4_LAYERS = {"linear_attention": "M", "full_attention": "*", "mlp": "-", "shortcut_moe_gdp": "ME", "shortcut_moe_attn": "*E"}


NEMOTRON4_NEEDS = (
    "vocab_size", "hidden_size", "intermediate_size", "head_dim", "num_attention_heads", "num_key_value_heads", "rms_norm_eps", "mlp_hidden_act", "layer_types", "gdp_num_groups", "gdp_head_dim", "gdp_key_head_dim", "gdp_num_householder", "gdp_conv_kernel",
    "gdp_norm_eps", "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size", "moe_latent_size", "moe_shared_expert_intermediate_size", "routed_scaling_factor", "wide_residual_num_streams",
)


def lacking(c, keys):
    return [k for k in keys if c.get(k) is None]


def nemotron4(c):
    if "gdp_num_heads" not in c or lacking(c, NEMOTRON4_NEEDS):
        return c
    unknown = sorted(set(c["layer_types"]) - set(NEMOTRON4_LAYERS))
    if unknown:
        raise ValueError("unknown layer types: " + ", ".join(unknown))
    pattern = "".join(NEMOTRON4_LAYERS[k] for k in c["layer_types"])
    if not re.fullmatch(r"(?:[M*][E-]?)+", pattern):
        raise ValueError("a feed-forward layer has no mixer before it: " + pattern)
    if c.get("num_hidden_layers", len(c["layer_types"])) != len(c["layer_types"]):
        raise ValueError("num_hidden_layers disagrees with layer_types")
    if c["gdp_num_groups"] != c["gdp_num_heads"]:
        raise ValueError("gdp_num_groups must equal gdp_num_heads")
    if c["mlp_hidden_act"] != "relu2":
        raise ValueError("unknown activation: " + c["mlp_hidden_act"])
    forget = c.get("wide_residual_retention_max_forget")
    return {
        **c, "dim": c["hidden_size"], "n_layers": len(c["layer_types"]), "hidden_dim": c["intermediate_size"], "n_heads": c["num_attention_heads"], "n_kv_heads": c["num_key_value_heads"],
        "norm_eps": c["rms_norm_eps"], "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": c.get("activation_clamp_value"), "hybrid_layer_pattern": pattern, "layer_naming_convention": "layer_types",
        "dsa": {"topk": c.get("index_topk") or 0, "n_heads": 1 if c.get("index_topk") else 0, "head_dim": c.get("index_head_dim") or 0, "norm_eps": c.get("index_norm_eps", 1e-6)},
        "gdp": {"n_qk_heads": c["gdp_num_groups"], "n_v_heads": c["gdp_num_heads"], "qk_head_dim": c["gdp_key_head_dim"], "v_head_dim": c["gdp_head_dim"], "conv_kernel_size": c["gdp_conv_kernel"],
                "num_householder": c["gdp_num_householder"], "norm_eps": c["gdp_norm_eps"], "g_clamp": c.get("gdp_g_clamp_value")},
        "moe": {"num_experts": c["n_routed_experts"], "num_experts_per_tok": c["num_experts_per_tok"], "routed_scale": c["routed_scaling_factor"], "expert_hidden_dim": c["moe_intermediate_size"],
                "num_shared_experts": 1, "shared_hidden_dim": c["moe_shared_expert_intermediate_size"], "expert_latent_dim": c["moe_latent_size"], "expert_latent_rms_norm": c.get("moe_use_norm_before_up_proj"),
                "shortcut_moe_pos1": True, "shortcut_post_norm": c.get("moe_shortcut_post_norm")},
        "residual": {"wide_residual": {"num_residuals": c["wide_residual_num_streams"], "retention": {"max_forget": forget} if c.get("wide_residual_learned_retention") else None}},
    }


def deepseek4(c, q):
    dim, heads, hd, groups = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["o_groups"]
    kv = c["num_key_value_heads"] * hd
    channel = moe(q, dim, c["n_routed_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"], c["n_shared_experts"] * c["moe_intermediate_size"])
    residual = Residual(c["hc_mult"])
    out = matrix(q, "attn.out", dim, groups * c["o_lora_rank"], "heads")
    layers = []
    for kind, ratio in zip(c["layer_types"], c["compress_ratios"]):
        proj = [matrix(q, "attn.q_down", c["q_lora_rank"], dim), matrix(q, "attn.q", heads * hd, c["q_lora_rank"], "heads"), matrix(q, "attn.k", kv, dim, "kv"), matrix(q, "attn.v", kv, dim, "kv"), matrix(q, "attn.out_down", groups * c["o_lora_rank"], heads * hd // groups, "heads")]
        more = {"window": c["sliding_window"]}
        name = "sliding"
        if kind == "compressed_sparse_attention":
            proj += [matrix(q, "index.q", c["index_n_heads"] * c["index_head_dim"], c["q_lora_rank"]), matrix(q, "index.k", c["index_head_dim"], dim)]
            more = {"ratio": ratio, "budget": c["index_topk"], "index_heads": c["index_n_heads"], "index_dim": c["index_head_dim"], "index_ratio": ratio}
            name = "csa"
        elif kind == "heavily_compressed_attention":
            more, name = {"ratio": ratio}, "hca"
        mixer = Attention(name, heads, c["num_key_value_heads"], hd, hd, tuple(proj), out, rope=Rope(c["qk_rope_head_dim"], c["rope_theta"]), **more)
        layers.append(Layer(name, (residual, Norm(dim), mixer, residual, Norm(dim)) + channel))
    return dim, layers, c["vocab_size"], ()


def lfm(c, q):
    dim = c["hidden_size"]
    heads = c["num_attention_heads"]
    head_dim = c.get("head_dim") or dim // heads
    n = c["num_hidden_layers"]
    kv_default = c.get("num_key_value_heads") or heads
    kv_list = c.get("layer_kv_heads") or [kv_default] * n
    kinds = c.get("layer_types") or ["full_attention"] * n
    l_cache = int(c.get("shortconv_l_cache") or 7)
    theta_full = float(c.get("rope_theta") or 1000000.0)
    theta_swa = float(c.get("rope_theta_swa") or 10000.0)
    win = int(c.get("sliding_window") or 0)
    sandwich = bool(c.get("use_sandwich_norm", False))
    head_gate = bool(c.get("attn_head_gate", False))
    count = c.get("num_experts") or 0
    act = c.get("hidden_act") or "silu"
    layers = []
    for i in range(n):
        ends = (Norm(dim),) if sandwich else ()
        kind = kinds[i]
        if kind == "shortconv" or kv_list[i] == 0:
            mixer = Recurrence("shortconv", heads, max(1, l_cache - 1), head_dim, (matrix(q, "rec.in", 3 * dim, dim, "heads"),), matrix(q, "rec.out", dim, dim, "heads"), conv=l_cache, gate="linear")
            mname = "shortconv"
        else:
            sliding = kind == "sliding_attention"
            mixer = attention(q, "sliding" if sliding else "global", dim, heads, kv_list[i] or kv_default, head_dim, False, theta_swa if sliding else theta_full, window=win if sliding else 0, key_bits=16, value_bits=16)
            if head_gate:
                mixer = dataclasses.replace(mixer, proj=(mixer.proj[0], matrix(q, "attn.gate", heads, dim, "heads")) + mixer.proj[1:])
            mname = "sliding" if sliding else "global"
        channel = moe(q, dim, count, c["num_experts_per_tok"], c.get("moe_intermediate_size") or c["intermediate_size"], c.get("shared_expert_intermediate_size") or 0, act) if count else (feed_forward(q, "ffn", act, dim, c["intermediate_size"]),)
        if count:
            mname += ".moe"
        layers.append(Layer(mname, (Residual(), Norm(dim), mixer) + ends + (Residual(), Norm(dim)) + channel + ends))
    return dim, layers, c["vocab_size"], ()


class UnknownArchitecture(ValueError):
    pass


PLAIN = {"", "llama", "mistral", "qwen2", "qwen3", "qwen3_moe", "qwen3moe", "glm4_moe", "gpt_oss", "seed_oss", "muse_glimmer", "inkling2_loop"}
QWEN4 = {"qwen4", "qwen4_moe", "qwen3_5"}
QWEN4_NEEDS = ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters", "vocab_size")
LFM = {"lfm2", "lfm2moe", "lfm3"}
BUILDERS = {**dict.fromkeys(PLAIN, transformer), **dict.fromkeys(QWEN4, qwen4), **dict.fromkeys(LFM, lfm), "deepseek_v4": deepseek4}
MIXERS = {
    transformer: {"full_attention", "sliding_attention"},
    qwen4: {"full_attention", "linear_attention", "indexed_attention"},
    deepseek4: {"sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"},
    lfm: {"shortconv", "full_attention", "sliding_attention"},
}
FOREIGN = re.compile(r"linear_|gdp|gdn|kda_|mamba|ssm|time_step|recurrent|hybrid_|layers_block_type|local_layer_ids|hc_|wide_residual|[a-z]*_?lora_rank|index_|indexer_|compress|moe_latent|latent_moe|use_latent|ple_|ngram|engram|short_conv|sconv|conv_|loop_")


def foreign(c):
    return sorted(k for k, v in c.items() if FOREIGN.match(k) and v not in (None, False, 0, "", [], {}))


def dialect(c):
    said = c.get("model_type") or ""
    name = said or ", ".join(c.get("architectures") or ()) or "a config with no model_type"

    def some(keys):
        return ", ".join(keys[:6]) + (f" and {len(keys) - 6} more" if len(keys) > 6 else "")

    def refuse(why):
        raise UnknownArchitecture(f"{name}: {why}, and model_ir.py has no builder for that")

    if "hybrid_layer_pattern" in c:
        missing = [k for k in ("gdp", "dsa", "moe", "residual") if not c.get(k)]
        if missing:
            refuse(f"hybrid_layer_pattern without {', '.join(missing)}")
        pattern, n = c["hybrid_layer_pattern"], c.get("n_layers")
        if not re.fullmatch(r"([M*][E-]?)+", pattern):
            refuse(f"layers {''.join(sorted(set(pattern) - set('M*E-'))) or 'in an unknown order'} in hybrid_layer_pattern")
        blocks = len(pattern) - (pattern.count("E") if c.get("layer_naming_convention") == "layer_types" else 0)
        if n is not None and blocks != n:
            refuse(f"{blocks} blocks in hybrid_layer_pattern for {n} layers")
        return mistral5
    family = said.removesuffix("_text")
    builder = BUILDERS.get(family)
    if builder is None:
        why = ["an unknown model_type"] + [f"it also sets {some(foreign(c))}"] * bool(foreign(c))
        if "gdp_num_heads" in c:
            why = [f"Nemotron 4 parts ({some(foreign(c))}) without {', '.join(lacking(c, NEMOTRON4_NEEDS))}"]
        refuse("; ".join(why))
    if builder is deepseek4 and not c.get("layer_types"):
        refuse("no layer_types")
    strange = sorted(set(map(str, c.get("layer_types") or ())) - MIXERS[builder])
    if strange:
        refuse(f"layer types {', '.join(strange)}")
    for key in ("layer_types", "layer_rope_theta", "compress_ratios"):
        if c.get(key) and len(c[key]) < c.get("num_hidden_layers", 0):
            refuse(f"{len(c[key])} {key} for {c['num_hidden_layers']} layers")
    if builder is qwen4:
        whole = {**(QWEN4_DENSE if family == "qwen4" else {}), **c}
        missing = lacking(whole, QWEN4_NEEDS) + ["hidden_act"] * (not (whole.get("output_gate_type") or whole.get("hidden_act")))
        if missing:
            refuse(f"no {', '.join(missing)}")
    if builder is transformer:
        extra = [k for k in foreign(c) if k != "loop_config" or not c.get("layer_visit")]
        if extra:
            refuse(f"parts a plain transformer lacks ({some(extra)})")
        if "sliding_attention" in (c.get("layer_types") or ()) and not c.get("sliding_window"):
            refuse("sliding layers with no sliding_window")
    return builder


def build(config, quant, name="", source="", trace=None):
    c = nemotron4({**config, **config.get("text_config", {})})
    q = Recipe(quant)
    dim, layers, vocab, tables = dialect(c)(c, q)
    screen = q("head_screen") if quant.get("head_screen") else None
    head = Head(matrix(q, "head", vocab, dim, "rows"), screen)
    return ModelIR(name or c.get("model_type") or "model", dim, tuple(layers), (Embedding("tokens", vocab, dim, q("embed")),) + tables, head, source, trace or {}, c.get("layer_visit"))


GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 10: "Q2_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 23: "IQ4_XS", 30: "BF16"}
GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGUF_ROLES = {
    "attn_q": "attn.q", "attn_k": "attn.k", "attn_v": "attn.v", "attn_gate": "attn.gate", "attn_output": "attn.out", "attn_qkv": "rec.in", "ssm_out": "rec.out", "shortconv.in_proj": "rec.in", "shortconv.out_proj": "rec.out",
    "ffn_gate": "ffn.up", "ffn_up": "ffn.up", "ffn_down": "ffn.down", "ffn_gate_shexp": "shared.up", "ffn_up_shexp": "shared.up", "ffn_down_shexp": "shared.down",
    "ffn_gate_exps": "experts.up", "ffn_up_exps": "experts.up", "ffn_down_exps": "experts.down", "ffn_gate_inp": "router",
    "hc_attn_down": "residual.down", "hc_ffn_down": "residual.down", "hc_attn_up": "residual.up", "hc_ffn_up": "residual.up", "ple_key": "ngram.key", "ple_value": "ngram.value",
    "indexer.q_proj": "index.q", "indexer.k_proj": "index.k", "token_embd": "embed", "output": "head",
}


def read_gguf(path):
    with open(path, "rb") as f:
        def scalar(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def text():
            return f.read(scalar("Q")).decode("utf-8", "replace")

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                kind, n = scalar("I"), scalar("Q")
                if kind in GGUF_SCALARS:
                    fmt = "<" + str(n) + GGUF_SCALARS[kind]
                    return list(struct.unpack(fmt, f.read(struct.calcsize(fmt))))
                return [value(kind) for _ in range(n)]
            return scalar(GGUF_SCALARS[kind])

        if f.read(4) != b"GGUF":
            raise ValueError(str(path) + " is not a GGUF file")
        scalar("I")
        tensors, pairs = scalar("Q"), scalar("Q")
        facts = {}
        for _ in range(pairs):
            key = text()
            facts[key] = value(scalar("I"))
        table = {}
        for _ in range(tensors):
            name = text()
            shape = [scalar("Q") for _ in range(scalar("I"))]
            table[name] = (shape, scalar("I"), scalar("Q"))
        align = facts.get("general.alignment", 32)
        start = -(-f.tell() // align) * align
    return facts, {name: (shape, kind, start + offset) for name, (shape, kind, offset) in table.items()}


def gguf_config(facts):
    arch = facts["general.architecture"]
    g = {k[len(arch) + 1:]: v for k, v in facts.items() if k.startswith(arch + ".")}
    n = g["block_count"]
    c = {
        "model_type": arch.replace("-", "_"), "num_hidden_layers": n, "hidden_size": g["embedding_length"], "intermediate_size": g.get("feed_forward_length"),
        "num_attention_heads": g["attention.head_count"], "num_key_value_heads": g.get("attention.head_count_kv"), "head_dim": g.get("attention.key_length"),
        "rope_theta": g.get("rope.freq_base", 10000.0), "num_experts": g.get("expert_count", 0), "num_experts_per_tok": g.get("expert_used_count"),
        "moe_intermediate_size": g.get("expert_feed_forward_length"), "shared_expert_intermediate_size": g.get("expert_shared_feed_forward_length"), "vocab_size": g.get("vocab_size"),
    }
    if g.get("attention.sliding_window"):
        c["sliding_window"] = g["attention.sliding_window"]
        c["layer_types"] = ["sliding_attention" if s else "full_attention" for s in g["attention.sliding_window_pattern"]]
    if arch in ("lfm2", "lfm2moe", "lfm3"):
        kv = g.get("attention.head_count_kv")
        sw_pat = g.get("attention.sliding_window_pattern") or [False] * n
        if isinstance(kv, list):
            c["layer_kv_heads"] = [int(x) for x in kv[:n]]
            nz = [int(x) for x in kv[:n] if int(x) > 0]
            c["num_key_value_heads"] = nz[0] if nz else c["num_attention_heads"]
            c["layer_types"] = ["shortconv" if int(kv[i]) == 0 else ("sliding_attention" if i < len(sw_pat) and sw_pat[i] else "full_attention") for i in range(n)]
        c["shortconv_l_cache"] = int(g.get("shortconv.l_cache") or 7)
        c["rope_theta_swa"] = float(g.get("rope.freq_base_swa") or c.get("rope_theta") or 10000.0)
        c["use_sandwich_norm"] = arch == "lfm3"
        c["attn_head_gate"] = arch == "lfm3"
    if arch == "qwen4exp":
        keys, inner = g["ssm.group_count"], g["ssm.inner_size"]
        c.update(model_type="qwen4_moe", output_gate_type="sigmoid", hc_count=g["hyper_connection.count"], hc_lowrank=g["hyper_connection.low_rank"], linear_num_key_heads=keys, linear_num_value_heads=g["ssm.time_step_rank"], linear_key_head_dim=g["ssm.state_size"], linear_value_head_dim=inner // g["ssm.time_step_rank"], linear_conv_kernel_dim=g["ssm.conv_kernel"],
                 rope_parameters={"rope_theta": g["rope.freq_base"]}, indexer_budget=g["attention.indexer.top_k"], indexer_n_heads=g["attention.indexer.head_count"], indexer_head_dim=g["attention.indexer.key_length"], indexer_compress_ratio=max(g["attention.compress_ratios"]),
                 heads_per_ngram=g["ple.heads_per_ngram"], ple_embed_dim=(g["ple.ngram_size"] - 1) * g["ple.heads_per_ngram"] * g["embedding_length_per_layer_input"], ngram_vocab_size_base=min(g["ple.head_vocab_sizes"]), ple_layer_ids=[i + 1 for i in g["ple.layers"]],
                 layer_types=["linear_attention" if r else "full_attention" for r in g["attention.recurrent_layers"]])
    return c


def from_tables(facts, table, source=""):
    config = gguf_config(facts)
    offsets = sorted(at for _, _, at in table.values())
    after = dict(zip(offsets, offsets[1:]))
    seen, foreign = {}, {}
    for name, (shape, kind, at) in table.items():
        m = re.match(r"(?:blk\.\d+\.)?(.+)\.weight$", name)
        role = GGUF_ROLES.get(m.group(1)) if m else None
        if role == "attn.gate" and config["model_type"] == "qwen4_moe":
            role = "rec.gate"
        if role:
            size = math.prod(shape)
            seen.setdefault(role, Counter())[kind] += size
            if kind not in GGML_TYPES and at in after:
                foreign[kind] = min(foreign.get(kind, math.inf), 8 * (after[at] - at) / size)
    config["vocab_size"] = config["vocab_size"] or table["token_embd.weight"][0][1]
    kinds = {role: sizes.most_common(1)[0][0] for role, sizes in seen.items()}
    quant = {role: FORMATS[GGML_TYPES[kind]] if kind in GGML_TYPES else Quant("T%d" % kind, foreign[kind]) for role, kind in kinds.items()}
    quant.setdefault("head", quant["embed"])
    quant.setdefault("default", FORMATS["Q4_K"])
    return build(config, quant, facts.get("general.name") or Path(source).stem, source)


def from_gguf(path):
    return from_tables(*read_gguf(path), str(path))


def to_dict(x):
    if isinstance(x, Quant):
        return x.name if FORMATS.get(x.name) == x else {"op": "Quant", **dataclasses.asdict(x)}
    if isinstance(x, PRIMITIVES):
        body = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
        return {"op": type(x).__name__, **{k: to_dict(v) for k, v in body.items() if v not in (None, ())}}
    if isinstance(x, (tuple, list)):
        return [to_dict(i) for i in x]
    return x


def from_dict(x, key=""):
    if isinstance(x, dict) and "op" in x:
        cls = next(p for p in PRIMITIVES if p.__name__ == x["op"])
        return cls(**{k: from_dict(v, k) for k, v in x.items() if k != "op"})
    if isinstance(x, list):
        return tuple(from_dict(i) for i in x)
    return FORMATS[x] if key in ("quant", "screen") and isinstance(x, str) else x


def dump(ir):
    return {
        "forge": 1, "name": ir.name, "dim": ir.dim, "source": ir.source, "trace": ir.trace, "kinds": {l.name: to_dict(l.ops) for l in ir.kinds},
        "order": [l.name for l in ir.layers], "layer_visit": list(ir.layer_visit), "embeddings": to_dict(ir.embeddings), "head": to_dict(ir.head),
    }


def parse(d):
    kinds = {name: Layer(name, from_dict(ops)) for name, ops in d["kinds"].items()}
    return ModelIR(d["name"], d["dim"], tuple(kinds[n] for n in d["order"]), from_dict(d["embeddings"]), from_dict(d["head"]), d.get("source", ""), d.get("trace", {}), d.get("layer_visit"))


def native_quant(c):
    q = c.get("quantization_config") or c.get("quantization") or {}
    if q.get("quant_method") == "fractional_q4":
        return {"default": "INT4_G256"}
    if "MXFP8" in str(q.get("quant_algo", "")) or "fp8" in str(q.get("qformat_weight", "")):
        return {"default": "FP8", "experts": "MXFP4"}
    return {"default": "BF16"}


def load(spec, quant=None):
    if isinstance(spec, dict):
        d, source = spec, ""
    else:
        path = Path(spec)
        if not path.exists():
            path = SPECS / (str(spec) + ".json")
        if path.suffix == ".gguf":
            return from_gguf(path)
        d, source = json.loads(path.read_text(encoding="utf-8")), str(path)
    if "kinds" in d:
        return parse(d)
    config = d.get("config", d)
    if "layer_visit" in d:
        config = dict(config, layer_visit=d["layer_visit"])
    recipe = {**(d.get("quant") or native_quant(config)), **(quant or {})}
    return build(config, recipe, d.get("name", ""), d.get("source", source), d.get("trace"))


def describe(ir):
    lines = [f"{ir.name}: {ir.weights() / 1e9:.1f} B weights, {ir.dense_bytes / 1e9:.2f} GB dense, {len(ir.layers)} layers, {len(ir.visits)} visits"]
    for layer, n in ir.kinds.items():
        lines.append(f"  {n:3d} x {layer.name}: {layer.dense_weights / 1e6:.1f} M dense weights, {layer.dense_bytes / 1e6:.1f} MB")
    if ir.experts:
        e = ir.experts
        lines.append(f"  {ir.expert_count} experts of {e.bytes / 1e6:.2f} MB, {ir.expert_count * e.bytes / 1e9:.1f} GB, {e.top_k} a token in {ir.expert_layers} layers")
    return "\n".join(lines)


if __name__ == "__main__":
    for arg in sys.argv[1:] or sorted(p.stem for p in SPECS.glob("*.json")):
        print(describe(load(arg)))
