"""Verify real_mistral.py packing parity against forge::bitplane::Mxfp4 and real Mistral 5 Nano weights,
and benchmark 32 MiB buffered reads vs 4 KiB unbuffered reads on shard 1."""
from pathlib import Path
import subprocess
import sys
import tempfile

import os
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from forge_paths import HOME, MODELS
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_mistral as rm

OUT = Path(os.environ.get("FORGE_MISTRAL_OUT", HOME / "mistral"))
EXE = OUT / "test_mistral.exe"
SRC = MODELS / "mistral5-nano"
M5_PACK = MODELS / "mistral5-nano-pack"
real = pytest.mark.skipif(not (SRC.exists() and M5_PACK.exists()), reason="Mistral 5 Nano's weights are not here")


def _ensure_built():
    if not (EXE.exists() and (OUT / "real_mistral_lanes.exe").exists()):
        subprocess.run(["cmd", "/c", str(HERE / "build_mistral.bat"), str(OUT)], check=True)


def test_mxfp4_bitplane_parity():
    _ensure_built()
    rng = np.random.default_rng(12345)
    w1c = rng.integers(0, 256, (rm.EXP_HIDDEN, rm.LATENT // 2), dtype=np.uint8)
    w1s = rng.integers(118, 124, (rm.EXP_HIDDEN, rm.LATENT // 32), dtype=np.uint8)
    w2c = rng.integers(0, 256, (rm.LATENT, rm.EXP_HIDDEN // 2), dtype=np.uint8)
    w2s = rng.integers(118, 124, (rm.LATENT, rm.EXP_HIDDEN // 32), dtype=np.uint8)
    pa, pb = rm.pack_mxfp4_expert(w1c, w1s, w2c, w2s)
    with tempfile.TemporaryDirectory() as tmp:
        fx = Path(tmp) / "mxfp4.bin"
        with fx.open("wb") as f:
            for arr in (w1c, w1s, w2c, w2s, pa, pb):
                arr.tofile(f)
        res = subprocess.run([str(EXE), "--check-pack", str(fx)], capture_output=True, text=True, check=False)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="")
        assert res.returncode == 0, "real_mistral.py split_mxfp4 did not match bitplane.hpp"


@real
def test_fp8_against_real_shard():
    cat = rm.ShardCatalog(SRC)
    raw = cat.read_many(["layers.1.ffn.ffn.w1.weight", "layers.1.ffn.ffn.w1.qscale_weight"])
    w8, s8 = rm.read_fp8_pair(raw, "layers.1.ffn.ffn.w1.weight", "layers.1.ffn.ffn.w1.qscale_weight", rm.FFN_HIDDEN, rm.DIM)
    w_orig = rm.bf16_bytes_to_f32(raw["layers.1.ffn.ffn.w1.weight"][0]).reshape(rm.FFN_HIDDEN, rm.DIM)
    e4m3_tbl = np.zeros(256, dtype=np.float32)
    e4m3_tbl[:127] = rm._E4M3_POS
    e4m3_tbl[128:255] = -rm._E4M3_POS
    w_dec = e4m3_tbl[w8] * np.ldexp(1.0, s8.astype(np.int32)).repeat(32, axis=1).astype(np.float32)
    rel_orig = float(np.linalg.norm(w_dec - w_orig) / np.linalg.norm(w_orig))

    m5_w = np.fromfile(M5_PACK / "fq.bin", dtype=np.uint8, count=rm.FFN_HIDDEN * rm.DIM, offset=0).reshape(rm.FFN_HIDDEN, rm.DIM)
    m5_s = np.fromfile(M5_PACK / "dense.bin", dtype=np.int8, count=rm.FFN_HIDDEN * (rm.DIM // 32), offset=161336000).reshape(rm.FFN_HIDDEN, rm.DIM // 32)
    m5_dec = e4m3_tbl[m5_w] * np.ldexp(1.0, m5_s.astype(np.int32)).repeat(32, axis=1).astype(np.float32)
    rel_m5 = float(np.linalg.norm(m5_dec - w_orig) / np.linalg.norm(w_orig))
    same_s = float((s8 == m5_s).mean())
    same_w = float((w8 == m5_w).mean())
    print(f"ok   real shard layers.1.ffn.w1 FP8 vs BF16: rel_err={rel_orig:.5f} (vs m5 e23 pack rel_err={rel_m5:.5f}, exp_match={same_s:.6f}, code_match={same_w:.6f})")
    assert same_s == 1.0, f"exponent mismatch: {same_s}"
    assert rel_orig <= rel_m5, f"real_mistral FP8 worse than m5 e23: {rel_orig} > {rel_m5}"
    assert rel_orig < 0.03, f"FP8 roundtrip error too high: {rel_orig}"


@real
def test_pack_slice_and_bench_read():
    _ensure_built()
    # Benchmark 32 MiB buffered reads vs 4 KiB unbuffered reads
    rm.bench_read(type("Args", (), {"src": str(SRC), "mb": 256})())
    # Pack a 4-block slice (includes M-, M-, M0, *E) with 4 experts (fast, ~15 MB!)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "pack4"
        args = type(
            "Args", (),
            {
                "src": str(SRC),
                "out": str(out),
                "layers": 4,
                "max_experts": 4,
                "profile": str(M5_PACK / "m5_profile.bin"),
                "with_embed": False,
                "skip_experts": False,
            },
        )()
        rm.pack(args)
        assert (out / "mistral.idx").exists()
        assert (out / "dense_hub.pack").stat().st_size > 64
        assert (out / "dense_twin.pack").stat().st_size > 64
        assert (out / "experts_a.bin").stat().st_size == 4 * rm.PLANE_A_BYTES
        assert (out / "experts_b.bin").stat().st_size == 4 * rm.PLANE_B_BYTES
        assert (out / "rank.bin").stat().st_size == rm.N_MOE * rm.EXPERTS * 4
        # Verify real_mistral_lanes.exe accepts the pack in --check-only mode
        lanes_exe = OUT / "real_mistral_lanes.exe"
        res = subprocess.run([str(lanes_exe), "--pack", str(out), "--layers", "4", "--check-only"], capture_output=True, text=True, check=True)
        print(res.stdout, end="")
    print("TEST_MISTRAL_PY OK")


if __name__ == "__main__":
    test_mxfp4_bitplane_parity()
    test_fp8_against_real_shard()
    test_pack_slice_and_bench_read()
