import json
import math
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORGE = HERE.parents[2]
sys.path.insert(0, str(FORGE))
import model_ir

LIVE = "mistral5-nano-95b"


def single(x):
    x = struct.unpack("<f", struct.pack("<f", x))[0]
    text = "%.9g" % x
    return (text if "." in text or "e" in text else text + ".0") + "f"


def blocks(pattern, naming):
    rows, moe, at = [], 0, 0
    for n, (mixer, ffn) in enumerate(re.findall(r"([M*])([E-]?)", pattern)):
        routed = ffn == "E"
        rows.append((mixer, ffn or "0", at, at if routed else at + 1 if ffn else -1, moe if routed else -1))
        moe += routed
        at += 1 + (bool(ffn) if naming == "megatron" else ffn == "-")
    return rows, at


def shape(config):
    c = model_ir.nemotron4(config)
    g, m, dsa, wide = c["gdp"], c["moe"], c["dsa"], c["residual"]["wide_residual"]
    if g["n_qk_heads"] != g["n_v_heads"] or g.get("g_clamp") is not None:
        raise ValueError("the product-state kernels take one key head a value head and no clamp on g")
    if m.get("shortcut_post_norm") or not m["expert_latent_rms_norm"] or not m["shortcut_moe_pos1"]:
        raise ValueError("the expert kernels route before the mixer, norm the latent sum and add it back with no norm after")
    if (m.get("shared_hidden_dim") or m["num_shared_experts"] * m["expert_hidden_dim"]) != m["expert_hidden_dim"]:
        raise ValueError("the shared expert is as wide as a routed one in the kernels")
    if not dsa["topk"]:
        raise ValueError("the attention kernels read a page index, and this model has none")
    rows, raw = blocks(c["hybrid_layer_pattern"], c["layer_naming_convention"])
    ints = {
        "kDim": c["dim"], "kStreams": wide["num_residuals"], "kRawLayers": raw, "kBlocks": len(rows), "kMoeBlocks": sum(r[1] == "E" for r in rows),
        "kVocab": c["vocab_size"], "kHeadHub": c["vocab_size"] // 2, "kAttnHeads": c["n_heads"], "kKvHeads": c["n_kv_heads"], "kHeadDim": c["head_dim"], "kFfnHidden": c["hidden_dim"],
        "kGdpHeads": g["n_v_heads"], "kGdpHubHeads": g["n_v_heads"] // 2, "kGdpQkDim": g["qk_head_dim"], "kGdpVDim": g["v_head_dim"], "kGdpConvK": g["conv_kernel_size"], "kGdpSteps": g["num_householder"],
        "kExperts": m["num_experts"], "kTopK": m["num_experts_per_tok"], "kLatent": m["expert_latent_dim"], "kExpHidden": m["expert_hidden_dim"],
        "kIdxHeads": dsa["n_heads"], "kIdxDim": dsa["head_dim"], "kIdxTopK": dsa["topk"],
    }
    floats = {
        "kNormEps": c["norm_eps"], "kIdxEps": dsa["norm_eps"], "kRoutedScale": m["routed_scale"], "kRelu2Clamp": c["squared_relu_tanh_clamp_scale"] or 0,
        "kMaxForget": (wide.get("retention") or {}).get("max_forget", 0), "kAttnScale": 1 / math.sqrt(c["head_dim"]), "kGdpQScale": 1 / math.sqrt(g["qk_head_dim"]),
        "kIdxWScale": 1 / math.sqrt(dsa["n_heads"] * dsa["head_dim"]),
    }
    return ints, floats, rows


def live():
    return shape(json.loads((model_ir.SPECS / (LIVE + ".json")).read_text(encoding="utf-8"))["config"])


def header(config):
    ints, floats, rows = shape(config)
    mixers, ffns = {"M": "Gdp", "*": "Attn"}, {"0": "None", "-": "Dense", "E": "Moe"}
    lines = ["#pragma once", "", "namespace forge::mistral {", ""]
    lines += ["constexpr int %s = %d;" % x for x in ints.items()] + [""]
    lines += ["constexpr float %s = %s;" % (k, single(v)) for k, v in floats.items()] + [""]
    lines += ["constexpr std::array<BlockSpec, kBlocks> kBlockSpecs = {{"]
    lines += ["    {Mixer::%s, Ffn::%s, %d, %d, %d}," % (mixers[a], ffns[b], mid, fid, moe) for a, b, mid, fid, moe in rows]
    return "\n".join(lines + ["}};", "", "}", ""])


def main(config=None, out=None):
    path = Path(config) if config else model_ir.SPECS / (LIVE + ".json")
    c = json.loads(path.read_text(encoding="utf-8"))
    Path(out or HERE / "mistral_spec.hpp").write_text(header(c.get("config", c)), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
