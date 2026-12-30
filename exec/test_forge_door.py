import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import cxx

HERE = Path(__file__).resolve().parent
CLANG = cxx()
pytestmark = pytest.mark.skipif(os.name != "nt" or not CLANG, reason="needs Windows and a C++ compiler")

ENGINE = r"""
import sys
from pathlib import Path

print('R {"ctx":4096,"backend":"stand-in","drafter":"none","rows":4,"pictures":true}', flush=True)
log = open(sys.argv[1], "w", encoding="utf-8")
for line in sys.stdin:
    head, *rest = line.split()
    if head == "Q":
        break
    if head.startswith("M@"):
        path = line.rstrip("\n").split(" ", 2)[2]
        log.write(f"{rest[0]} {path} {Path(path).stat().st_size}\n")
        log.flush()
    if head.startswith("G@"):
        at = head[2:]
        print(f"T@{at} 5 2", flush=True)
        print(f'E@{at} {{"cached_n":0,"accepted":0,"drafted":0,"prompt_ms":1.0,"predicted_ms":1.0}}', flush=True)
"""


@pytest.fixture(scope="module")
def door(tmp_path_factory):
    exe = tmp_path_factory.mktemp("door") / "forge_door.exe"
    done = subprocess.run([CLANG, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DNOMINMAX", "-D_CRT_SECURE_NO_WARNINGS", HERE / "forge_door.cpp", "-o", exe], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return exe


def asked(door, folder, sent):
    (folder / "engine.py").write_text(ENGINE, encoding="utf-8")
    run = subprocess.Popen([door, "--serve", "--forge", sys.executable, folder / "engine.py", folder / "seen.txt", "--forge-end"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    said = [run.stdout.readline().strip(), run.stdout.readline().strip()]
    run.stdin.write(f"GENI 8 {sent} 1,2,3\n")
    run.stdin.flush()
    while not said[-1].startswith(("DONE", "ERR")):
        said.append(run.stdout.readline().strip())
    run.communicate("QUIT\n", timeout=20)
    return said, (folder / "seen.txt").read_text(encoding="utf-8").splitlines()


def picture(rows, width, value):
    return struct.pack("<5i", 0x31455653, rows, 0, 0, width) + struct.pack("<f", value) * (rows * width)


def test_a_list_of_pictures_reaches_the_engine_without_a_copy(door, tmp_path):
    folder = tmp_path / "with a space"
    folder.mkdir()
    files = []
    for i in range(3):
        files.append(folder / f"picture {i}.sve")
        files[-1].write_bytes(picture(i + 1, 4, i))
    (folder / "list").write_text("SVEL1\n" + "".join(f"{i + 1} {p}\n" for i, p in enumerate(files)), encoding="utf-8", newline="\n")
    before = set(folder.iterdir())
    said, seen = asked(door, folder, folder / "list")
    assert "picture_list=1" in said[0] and said[1] == "READY 4096 stop"
    assert said[2:4] == ["T 5", "T 2"] and said[-1].startswith("DONE 2 3 ")
    assert seen == [f"{i + 1} {p} {p.stat().st_size}" for i, p in enumerate(files)]
    assert set(folder.iterdir()) - before == {folder / "engine.py", folder / "seen.txt"}


def test_the_older_file_of_embeddings_is_still_cut_up(door, tmp_path):
    (tmp_path / "all").write_bytes(picture(2, 4, 1.0) + picture(3, 4, 2.0))
    said, seen = asked(door, tmp_path, tmp_path / "all")
    assert said[-1].startswith("DONE 2 3 ")
    assert [line.split()[0] for line in seen] == ["2", "3"]
    assert [int(line.split()[-1]) for line in seen] == [20 + 2 * 4 * 4, 20 + 3 * 4 * 4]
    assert {p.name for p in tmp_path.iterdir()} == {"all", "engine.py", "seen.txt"}


@pytest.mark.parametrize("text", ["SVEL1\n", "SVEL1\n0 a\n", "SVEL1\n4\n", "SVEL1\nx y\n", "other"])
def test_a_broken_list_is_refused(door, tmp_path, text):
    (tmp_path / "list").write_text(text, encoding="utf-8", newline="\n")
    said, seen = asked(door, tmp_path, tmp_path / "list")
    assert said[-1] == "ERR the pictures' file could not be read" and not seen
