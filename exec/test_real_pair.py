import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "bench")]
import real_pair


def build(part):
    done = subprocess.run(["cmd", "/c", str(HERE / "relay_check.bat"), part], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_compiles_for_both_cards():
    text = build("pair")
    assert text.count("real_pair code OK") == 2 and text.count("wrong: 0 - launched but not compiled or the reverse: 0") == 2


@pytest.mark.skipif(not (real_pair.MODEL.exists() and (real_pair.REFS / "ex.hid.npy").exists()), reason="needs the real weights and ref.py's residuals")
def test_four_real_layers_match_the_reference():
    build("lanes")
    assert real_pair.lanes(4, 32)


def test_a_wrong_layer_is_seen():
    rng = np.random.default_rng(1)
    want = rng.normal(size=(3, 32, 64)).astype(np.float32)
    control = {"max": 0.04, "moved": 0.08}
    assert real_pair.same_noise(real_pair.judge_replay(want * np.float32(1 + 1e-7), want), control)
    bad = want.copy()
    bad[1] *= 1.001
    assert not real_pair.same_noise(real_pair.judge_replay(bad, want), control)


def test_loss_is_the_negative_log_of_the_next_token():
    logits = np.log(np.array([[.5, .25, .25], [.1, .8, .1], [1., 1., 1.]], np.float32))
    assert np.allclose(real_pair.loss(logits, [0, 1, 2]), -np.log([.25, .1]))
