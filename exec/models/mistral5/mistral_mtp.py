import argparse, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from forge_paths import MODELS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_mistral as rm

MAGIC = b"FGM5MT1\0"
ROOT = "mtp_layers.0."


def unit(values):
    top = np.abs(values).max(axis=1, keepdims=True)
    scale = np.maximum(top, 1e-30) / 127.0
    return np.clip(np.rint(values / scale), -127, 127).astype(np.int8), scale[:, 0].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(MODELS / "mistral5-nano"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--hot", required=True)
    ap.add_argument("--uses", required=True)
    ap.add_argument("--ids", type=int, default=32768)
    args = ap.parse_args()
    out = Path(args.out)
    began = time.perf_counter()
    cat = rm.ShardCatalog(Path(args.src))
    names = [n for n in cat.tensors if n.startswith("mtp_") and ".experts." not in n]
    raw = cat.read_many(names + ["output.weight", "tok_embeddings.weight"])
    a, m = ROOT + "attention.", ROOT
    hot = np.fromfile(args.hot, np.uint32)
    hot = hot[np.sort(np.unique(hot, return_index=True)[1])][: args.ids]
    hot = hot[hot < rm.VOCAB]
    uses = np.fromfile(args.uses, np.uint64)
    order = np.argsort(-uses.astype(np.int64), kind="stable").astype(np.uint32)

    with (out / "mtp.pack").open("wb", buffering=rm.BUF_BYTES) as f:
        f.write(struct.pack("<8s4I", MAGIC, 1, len(hot), rm.EXPERTS, 0))

        def f32(name):
            rm.write_f32(f, rm.read_f32(raw, name))

        def u16(name):
            rm.write_u16(f, rm.read_bf16_u16(raw, name))

        def fp8(name, rows, cols):
            w, s = rm.read_fp8_pair(raw, name + ".weight", name + ".qscale_weight", rows, cols)
            rm.write_u8(f, w)
            rm.write_i8(f, s)

        for n in ("mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", m + "attention_norm.weight", m + "ffn_norm.weight", m + "shortcut_moe_pre_norm.weight"):
            f32(n)
        fp8("mtp_linear", rm.DIM, 2 * rm.DIM)
        fp8(a + "wq", 4096, rm.DIM)
        fp8(a + "wk", 256, rm.DIM)
        fp8(a + "wv", 256, rm.DIM)
        fp8(a + "wo", rm.DIM, 4096)
        f32(a + "indexer.q_input_norm.weight")
        f32(a + "indexer.q_input_norm.bias")
        fp8(a + "indexer.wq_b", 512, rm.DIM)
        u16(a + "indexer.wk.weight")
        f32(a + "indexer.k_norm.weight")
        f32(a + "indexer.k_norm.bias")
        u16(a + "indexer.weights_proj.weight")
        u16(m + "gate.weight")
        f32(m + "router_biases")
        u16(m + "routed_expert_down_proj.weight")
        f32(m + "routed_expert_norm.weight")
        u16(m + "routed_expert_up_proj.weight")
        fp8(m + "shared_experts.w1", rm.EXP_HIDDEN, rm.DIM)
        fp8(m + "shared_experts.w2", rm.DIM, rm.EXP_HIDDEN)
        hot.astype("<u4").tofile(f)
        order.astype("<u4").tofile(f)
        head = rm.read_bf16_u16(raw, "output.weight")[hot]
        codes, scale = unit(rm.bf16_bytes_to_f32(head.tobytes()).reshape(len(hot), rm.DIM))
        codes.tofile(f)
        scale.astype("<f4").tofile(f)
        rm.write_u16(f, rm.read_bf16_u16(raw, "tok_embeddings.weight")[hot])
    raw.clear()

    parts = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
    tensors = cat.read_many([f"{ROOT}experts.{e}.{p}" for e in range(rm.EXPERTS) for p in parts])
    with ThreadPoolExecutor(8) as pool, (out / "mtp_a.bin").open("wb", buffering=rm.BUF_BYTES) as fa, (out / "mtp_b.bin").open("wb", buffering=rm.BUF_BYTES) as fb:
        for pa, pb in pool.map(lambda e: rm.pack_mxfp4_expert(*(np.frombuffer(tensors[f"{ROOT}experts.{e}.{p}"][0], np.uint8) for p in parts)), order):
            fa.write(pa.tobytes())
            fb.write(pb.tobytes())
    print("mtp packed: %d hot ids, %d experts, %.1f s" % (len(hot), len(order), time.perf_counter() - began))


if __name__ == "__main__":
    main()
