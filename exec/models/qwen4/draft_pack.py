import struct
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from forge_paths import MODELS

import numpy as np

import real_qwen as rq

SOURCE = MODELS / "qwen4/drafter.pack"
WORDS = MODELS / "forge/qwen4/draft_words.bin"
MAGIC = b"QWEN4D01"
LAYERS = 5


def read_source(path):
    raw = np.memmap(path, np.uint8, "r")
    assert bytes(raw[:4]) == b"DF2P"
    size = struct.unpack("<I", bytes(raw[8:12]))[0]
    cfg, at = {}, {}
    for line in bytes(raw[12:12 + size]).decode().splitlines():
        f = line.split()
        if f and f[0] == "cfg":
            cfg[f[1]] = f[2]
        elif f and f[0] == "t":
            at[f[1]] = (f[2], int(f[3]), int(f[4]), raw[12 + size + int(f[5]):12 + size + int(f[5]) + int(f[6])])
    return cfg, at


def tiled(blocks, rows, cols):
    nb = cols // 32
    b = np.asarray(blocks).reshape(rows // 8, 8, nb // 16, 16, 18)
    scale = b[..., :2].transpose(0, 2, 1, 3, 4)
    q = b[..., 2:].reshape(rows // 8, 8, nb // 16, 16, 2, 2, 4)
    first, second = q[..., 0, :], q[..., 1, :]
    low = (first & 15) | ((second & 15) << 4)
    high = (first >> 4) | ((second >> 4) << 4)
    plane = np.stack([low, high], axis=4).transpose(0, 2, 1, 3, 4, 5, 6)
    return np.concatenate([np.ascontiguousarray(plane).ravel(), np.ascontiguousarray(scale).ravel()])


def rows_of(blocks, rows, cols):
    b = np.asarray(blocks).reshape(rows, cols // 32, 18)
    d = b[..., :2].copy().view("<f2").astype(np.float32)
    q = b[..., 2:]
    v = np.concatenate([q & 15, q >> 4], axis=-1).astype(np.float32) - 8
    return (v * d).reshape(rows, cols)


def main(out):
    cfg, at = read_source(SOURCE)
    want = {"hidden": "2048", "layers": "5", "heads": "16", "kv_heads": "2", "inter": "6144", "window": "2048", "block": "8", "conv_group": "16", "rank": "256", "taps": "19,23,27,31,35", "vocab": str(rq.V)}
    assert all(cfg[k] == v for k, v in want.items()), cfg
    parts = []

    def add(name, arr):
        parts.append((name, np.ascontiguousarray(arr).view(np.uint8).ravel()))

    def matrix(name, source):
        kind, rows, cols, raw = at[source]
        assert kind == "q4_0"
        add(name, tiled(raw, rows, cols))

    def vector(name, source):
        assert at[source][0] == "f32"
        add(name, at[source][3])

    matrix("fc", "fc.weight")
    vector("hidden_norm", "hidden_norm.weight")
    vector("norm", "norm.weight")
    for l in range(LAYERS):
        p = f"layers.{l}."
        for name, source in (("bend0", "attention_conv.kernel_projection"), ("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj"),
                             ("bend1", "mlp_conv.kernel_projection"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"), ("down", "mlp.down_proj")):
            matrix(f"{l}.{name}", p + source + ".weight")
        for name, source in (("base0", "attention_conv.base_kernel"), ("base1", "mlp_conv.base_kernel"), ("pre", "input_layernorm.weight"), ("post", "post_attention_layernorm.weight"),
                             ("qn", "self_attn.q_norm.weight"), ("kn", "self_attn.k_norm.weight")):
            vector(f"{l}.{name}", p + source)
    table = rq.loader.inspect(rq.TRUNK).tensors
    ids = np.fromfile(WORDS, "<i4")
    ids = ids[:len(ids) // 8 * 8]
    head = table["output.weight"]
    step = head.bytes // rq.V
    assert step == 1680 and ids.min() >= 0 and ids.max() < rq.V
    add("head", np.memmap(head.file, np.uint8, "r", head.at, head.bytes).reshape(rq.V, step)[ids])
    emb = table["token_embd.weight"]
    step = emb.bytes // rq.V
    mask = np.memmap(emb.file, np.uint8, "r", emb.at, emb.bytes).reshape(rq.V, step)[int(cfg["mask_token"])]
    add("mask", rq.dequantize(np.array(mask), rq.GT.Q5_K).astype("<f4"))
    add("host", np.zeros(0, np.uint8))
    add("words", ids.astype("<i4"))
    kind, rows, cols, raw = at["candidate_selector.hidden_projection.weight"]
    add("look", rows_of(raw, rows, cols).astype("<f4"))
    add("before", at["candidate_selector.predecessor_codebook"][3])
    add("after", at["candidate_selector.successor_codebook"][3])
    pos, index = 0, []
    for name, arr in parts:
        index.append(f"{name} {pos} {arr.size}")
        pos += (arr.size + 4095) // 4096 * 4096
    text = "\n".join(index).encode() + b"\n"
    start = (16 + len(text) + 4095) // 4096 * 4096
    out = Path(out)
    with open(out.with_suffix(".part"), "wb") as f:
        f.write(MAGIC + struct.pack("<II", len(text), start) + text)
        for (name, arr), line in zip(parts, index):
            f.seek(start + int(line.split()[1]))
            f.write(arr.tobytes())
        f.truncate(start + pos)
    out.with_suffix(".part").replace(out)
    print("WROTE", out, pos, "bytes,", len(ids), "words in the head")


if __name__ == "__main__":
    main(sys.argv[1])
