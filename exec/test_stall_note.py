from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import cxx

import pytest

HERE = Path(__file__).resolve().parent
CLANG = cxx()
CODE = r"""
#include "stall_note.hpp"
int main() {
    forge::StallNote n;
    n.out = stdout;
    const uint32_t none[4] = {9, 9, 9, 9}, hub[4] = {9, 5, 5, 5}, twin[4] = {9, 9, 5, 5}, third[4] = {9, 9, 9, 5};
    for (const uint32_t* f : {none, hub, twin, third}) std::printf("%d ", n.holder(f, 3));
    std::printf("\n");
    n.step("quick", forge::StallNote::now(), 1, none);
    n.step("queueing on the twin", forge::StallNote::now() - 20.06, 73728, third);
    const uint32_t two[7] = {7, 7, 7, 0, 0, 0, 0};
    n.say("waiting for the cards", 1.0, 165, two, 6);
}
"""


@pytest.mark.skipif(CLANG is None, reason="needs a C++ compiler")
def test_a_stall_names_the_card_that_is_behind(tmp_path):
    (tmp_path / "t.cpp").write_text(CODE)
    built = subprocess.run([CLANG, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-D_CRT_SECURE_NO_WARNINGS", "-I", HERE, tmp_path / "t.cpp", "-o", tmp_path / "t.exe"], capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr
    said = subprocess.run([tmp_path / "t.exe"], capture_output=True, text=True, timeout=20).stdout.splitlines()
    assert said[0].split() == ["-1", "0", "1", "2"]
    assert len(said) == 3
    assert "queueing on the twin, 20.1 s, token 73728; chunks given 9, done by hub 9, twin 9, third card 5; behind: third card" in said[1]
    assert "chunks given 7, done by hub 1 7, hub 2 7, twin 1 0, twin 2 0, third card 1 0, third card 2 0; behind: twin 1" in said[2]
