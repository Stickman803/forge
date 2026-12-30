import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from forge_paths import cxx

CLANG = cxx()


@pytest.mark.parametrize("cols", [512, 2048, 4096])
def test_q6_rows_come_back_byte_for_byte(cols):
    pytest.importorskip("gguf")
    sys.path.insert(0, str(HERE))
    import pack_minicpmo55 as pack

    raw = np.random.default_rng(cols).integers(0, 256, 5 * (cols // 256) * 210, np.uint8)
    rows = pack.cells(raw, cols)
    assert rows.shape == (5, cols // 256 * 210) and not np.array_equal(rows.ravel(), raw)
    assert np.array_equal(pack.uncells(rows, cols), raw)


@pytest.mark.skipif(not CLANG, reason="needs a C++ compiler")
def test_the_cache_keeps_every_key_at_the_angle_of_its_position(tmp_path):
    exe = tmp_path / "cells.exe"
    done = subprocess.run([CLANG, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2", HERE / "test_minicpmo55_cells.cpp", "-o", exe], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    done = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.startswith("cells: 300 games"), done.stdout
