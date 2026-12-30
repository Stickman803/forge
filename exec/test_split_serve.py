import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import OPS

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench")]
import split_serve
from test_real_pair import build

CALLS = ("create", "destroy", "forward", "forward_taps", "forward_topk", "queue_ahead", "fire_topk", "push_taps", "read_taps", "get_streams", "stats", "embed_raw", "commit_kv", "info")
DRAFTER = ("create", "destroy", "reset", "rewind", "bind_runtime", "ctx_put", "ctx_put_peer", "submit", "collect", "draft", "pair", "head_add", "stats", "info")


@pytest.mark.parametrize("more", ("", "3"))
def test_the_dll_compiles_and_exports_every_call(more):
    text = build("serve" + more)
    assert text.count(f"split_serve{more} code OK") == 2 and text.count("wrong: 0 - launched but not compiled or the reverse: 0") == 2
    held = (OPS / f"forge_hip_split{more}.dll").read_bytes()
    assert not [c for c in (*(f"forge_hip_{c}" for c in CALLS), *(f"forge_drafter_{c}" for c in DRAFTER)) if c.encode() + b"\0" not in held]


@pytest.mark.skipif(not (split_serve.rs.WORK / "ex64h.hid.npy").exists(), reason="needs `real_split.py floor`")
def test_a_misplaced_tap_is_seen():
    exact = np.load(split_serve.rs.WORK / "ex64h.hid.npy", mmap_mode="r")
    taps = np.stack([exact[l + 1] for l in split_serve.TAPPED], 1)
    assert split_serve.taps_hold(taps)
    assert not split_serve.taps_hold(taps[:, [0, 2, 1, 3, 4]])
    assert not split_serve.taps_hold(np.roll(taps, 1, 0))
    taps[:, 4, 3328:] = taps[:, 3, 3328:]
    assert not split_serve.taps_hold(taps)
