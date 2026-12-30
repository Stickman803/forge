from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import cxx

import pytest

HERE = Path(__file__).resolve().parent
CLANG = cxx()
CODE = r"""
#include "stage_line.hpp"
#include <deque>
using forge::StageLine;
struct Cards {
    uint32_t flags[4] = {};
    double now = 0, work[3] = {.045, .045, .040}, left[3] = {}, stop = 1e9;
    int still = -1, early = 0, together = 0;
    std::deque<int> queue[3];
    void launch(int i, int chunk) {
        if ((int) flags[i] < chunk + 1) ++early;
        if (queue[i].empty()) left[i] = work[i];
        queue[i].push_back(chunk);
    }
    void pass(double dt) {
        now += dt;
        int busy = 0;
        for (int i = 0; i < 3; ++i) {
            if (queue[i].empty() || (i == still && now >= stop)) continue;
            ++busy;
            if ((left[i] -= dt) > 1e-9) continue;
            flags[i + 1] = (uint32_t) queue[i].front() + 1;
            queue[i].pop_front();
            left[i] = work[i];
        }
        together = std::max(together, busy);
    }
};
int read(Cards& c, StageLine& line, int chunks) {
    int given = 0;
    while ((int) c.flags[3] < chunks) {
        if (given < chunks && given < (int) c.flags[3] + 4) c.flags[0] = (uint32_t) ++given;
        while (line.feed([&](int i, int chunk) { c.launch(i, chunk); })) {}
        c.pass(.0005);
        if (const int k = line.stuck(c.now); k >= 0) return k;
    }
    return -1;
}
int main() {
    Cards well;
    StageLine a(well.flags, 0);
    const int fine = read(well, a, 100);
    std::printf("%d %d %d %.2f\n", fine, well.early, well.together, well.now);
    for (int i = 0; i < 3; ++i) {
        Cards c;
        c.still = i;
        c.stop = .5;
        StageLine line(c.flags, 0);
        const int k = read(c, line, 100);
        std::printf("%d %.1f %d\n", k, c.now, c.early);
        const int left = StageLine::drain([&](int s) { return !c.queue[s].empty(); }, [&] { c.pass(.001); return c.now; });
        c.still = -1;
        const int after = StageLine::drain([&](int s) { return !c.queue[s].empty(); }, [&] { c.pass(.001); return c.now; });
        std::printf("%d %d\n", left, after);
    }
    Cards slept;
    StageLine line(slept.flags, 0);
    slept.flags[0] = 1;
    line.feed([&](int i, int chunk) { slept.launch(i, chunk); });
    std::printf("%d\n", line.stuck(900));
}
"""


@pytest.mark.skipif(CLANG is None, reason="needs a C++ compiler")
def test_a_stage_starts_when_the_one_before_it_is_done_and_a_still_card_is_named(tmp_path):
    (tmp_path / "t.cpp").write_text(CODE)
    built = subprocess.run([CLANG, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-D_CRT_SECURE_NO_WARNINGS", "-I", HERE, tmp_path / "t.cpp", "-o", tmp_path / "t.exe"], capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr
    said = [x.split() for x in subprocess.run([tmp_path / "t.exe"], capture_output=True, text=True, timeout=20).stdout.splitlines()]
    fine, early, together, seconds = said[0]
    assert (fine, early, together) == ("-1", "0", "3")
    assert float(seconds) < 100 * .045 * 1.05
    for i in range(3):
        k, seconds, early = said[1 + 2 * i]
        assert (k, early) == (str(i), "0")
        assert 4 < float(seconds) < 5
        assert said[2 + 2 * i] == [str(i), "-1"]
    assert said[7] == ["-1"]
