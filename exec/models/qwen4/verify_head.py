"""Run out/test_head.exe on real packed tail weights from qwen4-{hub,twin}-40.pack and verify against gguf fp64."""
from pathlib import Path
import subprocess
import os
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FORGE_ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(FORGE_ROOT / "mem"), str(FORGE_ROOT)]
import loader
import real_qwen as rq

SLICE = 512


def main():
    p_hub, p_twin = rq.pack_paths(rq.LAYERS)
    out_dir = rq.OUT_DIR
    res_in = out_dir / "head_res.bin"
    head_out = out_dir / "head_out.bin"

    # Use real layer-3 residuals (tokens 0..3) from lanes-4.out
    lanes_bin = Path(os.environ.get("FORGE_QWEN_LANES_OUT", str(rq.OUT_DIR / "lanes-4.out")))
    got4 = np.fromfile(lanes_bin, "<f4").reshape(2, 4, 4, rq.HC_DIM)
    R_flat = got4[0, 3].astype(np.float32)
    R_flat.tofile(res_in)

    exe_name = "test_qwen_head.exe" if (out_dir / "test_qwen_head.exe").exists() else "test_head.exe"
    subprocess.run([str(out_dir / exe_name), str(p_hub), str(p_twin), str(res_in), str(head_out)], check=True)

    raw = np.fromfile(head_out, "<f4")
    need = rq.B * rq.H + 2 * rq.B * SLICE
    assert raw.size == need, f"got {raw.size}, want {need}"
    mixed_got = raw[:rq.B * rq.H].reshape(rq.B, rq.H).astype(np.float64)
    hub_got = raw[rq.B * rq.H:rq.B * rq.H + rq.B * SLICE].reshape(rq.B, SLICE).astype(np.float64)
    twin_got = raw[rq.B * rq.H + rq.B * SLICE:].reshape(rq.B, SLICE).astype(np.float64)

    h = loader.inspect(rq.TRUNK)
    table = h.tensors
    fd = {}
    try:
        wn = rq.dequant_tensor(fd, table, "output_hc_norm.weight", "F32", (rq.HC_DIM,)).reshape(rq.HC, rq.H).astype(np.float64)
        wd = rq.dequant_tensor(fd, table, "output_hc_down.weight", "Q8_0", (rq.HC_LR, rq.HC_DIM)).astype(np.float64)
        wu = rq.dequant_tensor(fd, table, "output_hc_up.weight", "Q8_0", (rq.HC_DIM, rq.HC_LR)).astype(np.float64)
        to = table["output.weight"]
        row_b = to.bytes // rq.V
        wh_raw = rq.read_span_fast(fd, to.file, to.at, SLICE * row_b)
        wt_raw = rq.read_span_fast(fd, to.file, to.at + rq.HEAD_HUB * row_b, SLICE * row_b)
    finally:
        for f in fd.values():
            f.close()

    from gguf import GGMLQuantizationType as GT
    from gguf.quants import dequantize

    wh = dequantize(wh_raw, GT.Q6_K).reshape(SLICE, rq.H).astype(np.float64)
    wt = dequantize(wt_raw, GT.Q6_K).reshape(SLICE, rq.H).astype(np.float64)

    R = R_flat.reshape(rq.B, rq.HC, rq.H).astype(np.float64)
    xn = rq.rms(R, wn)
    xf = rq.q8_act(xn.reshape(rq.B, rq.HC_DIM))
    lo = rq.q8_act(rq.silu((xf @ wd.T) / rq.HC))
    gate = rq.sigmoid(lo @ wu.T).reshape(rq.B, rq.HC, rq.H)
    mixed_ref = (xn * gate).sum(1) / rq.HC
    mq = rq.q8_act(mixed_ref)
    hub_ref = mq @ wh.T
    twin_ref = mq @ wt.T

    ok = True
    for name, ref, got in (("output_hc mixed", mixed_ref, mixed_got), ("hub head[0:512]", hub_ref, hub_got), ("twin head[124160:124672]", twin_ref, twin_got)):
        cos = float(ref.ravel() @ got.ravel() / (np.linalg.norm(ref) * np.linalg.norm(got)))
        rel = float(np.linalg.norm(ref - got) / np.linalg.norm(ref))
        mx = float(np.abs(ref - got).max())
        print(f"  {name:<26}: cosine={cos:.9f} rel_err={rel:.3e} max_abs={mx:.3e}", flush=True)
        ok = ok and cos >= 0.999999 and rel <= 1e-5
    print("VERIFY_HEAD", "OK" if ok else "FAILED", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
