import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench")]
import real_split
from test_real_pair import build


@pytest.mark.parametrize("part", ("split", "split3"))
def test_compiles_for_both_cards(part):
    text = build(part)
    assert text.count(f"real_{part} code OK") == 2 and text.count("wrong: 0 - launched but not compiled or the reverse: 0") == 2


@pytest.mark.skipif(not (real_split.rp.MODEL.exists() and (real_split.WORK / "exhalf8.hid.npy").exists()), reason="needs the real weights and `real_split.py floor`")
def test_four_real_layers_match_the_reference():
    build("split_lanes")
    assert real_split.lanes(4, 32)


@pytest.mark.skipif(not (real_split.rp.MODEL.exists() and (real_split.WORK / f"exthird{real_split.THIRD}_8.hid.npy").exists()), reason="needs the real weights and `real_split.py floor`")
def test_four_real_layers_match_the_reference_with_a_third_card():
    build("split3_lanes")
    assert real_split.lanes(4, 32, third=True)


def test_a_wrong_layer_is_seen():
    rng = np.random.default_rng(1)
    want = rng.normal(size=(3, 32, 64)).astype(np.float32)
    control = {"median": 0.008, "max": 0.018}
    noise = rng.normal(size=want.shape).astype(np.float32)
    assert real_split.within(real_split.rp.judge_replay(want + 0.008 * noise, want), control)
    bad = want + 0.008 * noise
    bad[1] *= 1.05
    assert not real_split.within(real_split.rp.judge_replay(bad, want), control)


def test_an_empty_folder_is_no_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["real_split.py", "score", "--dir", str(tmp_path)])
    assert real_split.main() == 1
