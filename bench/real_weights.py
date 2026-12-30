"""Replay Glimmer's last global block and full head on bus 3 from ref.py --hid outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "mem"), str(HERE.parent)]
import golden
import loader
from forge_paths import MODELS, OPS, REFS, hip_env

MODEL = MODELS / "muse-glimmer-1.5/int4"
REFERENCE = REFS / "ex"
B, H, A, F, V = 16, 6656, 4096, 19968, 202048
ROOT = "model.language_model."
BLOCK = ROOT + "layers.51."


def tensor(table, name, kind, shape):
    t = table[name]
    if t.type != kind or t.shape != tuple(shape):
        raise ValueError(f"unexpected tensor {name}: {t.type} {t.shape}")
    dt = {"F16": "<f2", "BF16": "<u2", "U8": "u1"}[kind]
    x = np.memmap(t.file, dt, mode="r", offset=t.at, shape=shape)
    return (x.astype("<u4") << 16).view("<f4") if kind == "BF16" else x


def packed(parts):
    rows = sum(len(p) for p, _, _ in parts)
    cols = parts[0][0].shape[1] * 2
    if any(len(p) % 32 or p.shape[1] * 2 != cols or s.shape != (len(p), cols // 256) or o.shape != s.shape
           for p, s, o in parts) or cols % 256:
        raise ValueError("misaligned Glimmer matrix")
    codes = np.empty((cols // 32, rows, 16), dtype=np.uint8)
    scales = np.empty((rows // 32, cols // 256, 32, 2), dtype="<f2")
    at = 0
    for p, s, o in parts:
        end = at + len(p)
        codes[:, at:end] = p.reshape(len(p), -1, 16).transpose(1, 0, 2)
        for i, a in enumerate((s, o)):
            scales[at // 32:end // 32, :, :, i] = a.reshape(-1, 32, cols // 256).transpose(0, 2, 1)
        at = end
    return codes, scales


def prepare(path, hidden, model=MODEL):
    header = loader.inspect(model)
    cfg = header.facts["text_config"]
    if (cfg["layer_rope_theta"][51] or cfg["layer_types"][51] != "full_attention" or
            (cfg["qk_scale_factor"], cfg["rms_norm_eps"], cfg["post_norm_eps"]) != (3.87, 1e-5, 1e-8) or
            (cfg["output_multiplier"], cfg["final_logit_softcapping"]) != golden.GLIMMER_CAP):
        raise ValueError("unexpected layer 51 or output transform")
    if hidden.shape != (B, H) or not np.isfinite(hidden).all():
        raise ValueError("expected 16 layer 51 inputs")
    table = header.tensors

    def matrix(cols, *spec):
        parts = []
        for stem, rows in spec:
            name = (stem if stem == "lm_head" else BLOCK + stem) + ".weight_"
            parts.append(tuple(tensor(table, name + tail, dtype, (rows, cols // divisor)) for tail, dtype, divisor in
                               (("packed", "U8", 2), ("scale", "F16", 256), ("offset", "F16", 256))))
        for a in packed(parts):
            a.tofile(out)

    with path.open("wb") as out:
        hidden.astype("<f4", copy=False).tofile(out)
        matrix(H, ("self_attn.q_proj", A), ("self_attn.k_proj", 256), ("self_attn.v_proj", 256))
        matrix(A, ("self_attn.o_proj", H))
        matrix(H, ("mlp.gate_proj", F), ("mlp.up_proj", F))
        matrix(F, ("mlp.down_proj", H))
        for name in ("input", "pre_feedforward", "post_attention", "post_feedforward"):
            (1 + tensor(table, BLOCK + name + "_layernorm.weight", "BF16", (H,))).tofile(out)
        matrix(H, ("self_attn.gate_proj", A))
        tensor(table, ROOT + "norm.weight", "BF16", (H,)).tofile(out)
        matrix(H, ("lm_head", V))


def score(expected, got, reference, logits):
    if expected.shape != got.shape or not np.isfinite(got).all() or not np.isfinite(expected).all():
        raise ValueError("bad residuals")
    a, b = (np.asarray(v, np.float64).ravel() for v in (expected, got))
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if not scale:
        raise ValueError("zero residual")
    return {"hidden_max_abs_err": float(np.max(np.abs(a - b))), "hidden_cosine": float(a @ b / scale),
            **golden.compare_logits(reference, logits)}


def passed(metrics):
    return (metrics["hidden_cosine"] >= 0.999 and metrics["kl_mean"] <= golden.GATE["kl"]
            and metrics["top1"] >= golden.GATE["top1"])


def run(env, ref=REFERENCE):
    residual = np.load(f"{ref}.hid.npy", mmap_mode="r")
    logits = np.load(f"{ref}.logits.npy", mmap_mode="r")
    ids = np.load(f"{ref}.ids.npy")
    if residual.shape != (53, len(ids), H) or logits.shape != (len(ids), V) or len(ids) < B:
        raise ValueError("incomplete ref.py pass")
    print(f"reference {ref}, positions 0..{B-1}, inputs from residual 51, {MODEL}", flush=True)
    with tempfile.TemporaryDirectory(dir=OPS) as tmp:
        inputs, outputs = Path(tmp) / "weights.bin", Path(tmp) / "result.bin"
        prepare(inputs, residual[51, :B])
        subprocess.run([OPS / "real_layer.exe", inputs, outputs], check=True, env=env,
                       stdout=sys.stdout, stderr=subprocess.STDOUT, timeout=45)
        values = np.fromfile(outputs, dtype="<f4")
        got = values[:B * H].reshape(B, H)
        scores = values[B * H:].reshape(B, V)
        metrics = score(residual[52, :B], got, logits[:B], scores)
        print(json.dumps(metrics, sort_keys=True, allow_nan=False), flush=True)
        print("REAL_LAYER", "OK" if passed(metrics) else "FAILED", flush=True)
        return passed(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay", action="store_true", help="also check direct peer transfers with eight RAM copy threads")
    args = parser.parse_args()
    env = hip_env()
    peer_ok = True
    if args.relay:
        from peer_check import loaded
        peer_ok = loaded(OPS / "relay_check.exe", env)
    return 0 if run(env) and peer_ok else 1


if __name__ == "__main__":
    sys.exit(main())
