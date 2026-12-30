import base64
import io
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import picture_reader
import server
import test_serve_e2e as e2e
import test_two_chats as two
import test_unified_serve as mock

QWEN, MISTRAL = ["--vocab", "248320"], ["--vocab", "262144"]
START, PAD, STOP = 248053, 248056, 248054

SIGHT_CPP = r"""
#include <string>
static void said(void* handle, const std::string& line) { static_cast<MockEngine*>(handle)->trace(line.c_str()); }
#ifdef MOCK_GRID
extern "C" FORGE_HIP_API int forge_hip_show_at(void* handle, int32_t count, const int32_t* ids, const float* const* rows, const int32_t* places, char*, size_t) {
    std::string line = "{\"op\":\"show_at\",\"rows\":[";
    for (int i = 0; i < count; ++i)
        line += (i ? ",[" : "[") + std::to_string(ids[i]) + "," + std::to_string(rows[i][0]) + "," + std::to_string(places[i * 3]) + "," + std::to_string(places[i * 3 + 1]) + "," + std::to_string(places[i * 3 + 2]) + "]";
    said(handle, line + "]}");
    return 0;
}
#endif
#ifdef MOCK_LENDS
extern "C" FORGE_HIP_API int forge_hip_show(void* handle, int32_t count, const int32_t*, const float* const* rows, char*, size_t) {
    said(handle, "{\"op\":\"show\",\"count\":" + std::to_string(count) + ",\"last\":" + std::to_string(count ? rows[count - 1][3071] : 0.f) + "}");
    return 0;
}
extern "C" FORGE_HIP_API int forge_hip_open_reader(void* handle, char*, size_t) { said(handle, "{\"op\":\"open\"}"); return 0; }
extern "C" FORGE_HIP_API int forge_hip_close_reader(void* handle, char*, size_t) { said(handle, "{\"op\":\"close\"}"); return 0; }
extern "C" FORGE_HIP_API int forge_hip_quiet(void* handle, char*, size_t) { said(handle, "{\"op\":\"quiet\"}"); return 0; }
#endif
"""


def rows_of(n, width, seed=1):
    return np.random.default_rng(seed).normal(size=(n, width)).astype(np.float32)


def sve(path, rows, nx, ny):
    path.write_bytes(struct.pack("<5i", 0x31455653, len(rows), nx, ny, rows.shape[1]) + rows.tobytes())
    return path.as_posix()


def bf16(path, rows):
    (rows.view(np.uint32) >> 16).astype(np.uint16).tofile(path)
    return path.as_posix()


def mistral_ids(nx, ny):
    return [i for row in range(ny) for i in (*[10] * nx, 13 if row == ny - 1 else 12)]


def engine_sources():
    here = Path(__file__).resolve().parent
    found, todo = set(), [here / "forge_engine.cpp"]
    while todo:
        path = todo.pop()
        if path not in found:
            found.add(path)
            for name in re.findall(r'^#include "([^"]+)"', path.read_text(encoding="utf-8"), re.M):
                places = [(folder / name).resolve() for folder in (path.parent, here, here.parent / "sched")]
                todo.append(next(place for place in places if place.is_file()))
    return found


@pytest.fixture(scope="module")
def engine():
    exe = e2e.ENGINE_EXE
    build = f'run "{Path(__file__).resolve().parent / "build_serve.bat"}" "{exe.parent}", or name a newer engine in FORGE_ENGINE_EXE'
    if not exe.is_file():
        pytest.fail(f"there is no engine at {exe}: {build}", pytrace=False)
    newer = sorted(path.name for path in engine_sources() if path.stat().st_mtime > exe.stat().st_mtime)
    if newer:
        pytest.fail(f"{exe} is stale, older than {', '.join(newer)}: {build}", pytrace=False)
    return exe


@pytest.fixture
def pipes(engine):
    made = []

    def make(*more):
        made.append(two.Pipe(*more))
        return made[-1]
    yield make
    for pipe in made:
        if pipe.job.poll() is None:
            pipe.close()


@pytest.fixture(scope="module")
def dlls(tmp_path_factory):
    base = tmp_path_factory.mktemp("sight")
    for name in ("hub.pack", "twin.pack"):
        (base / name).write_bytes(b"x")
    for name, vocab, flags in (("grid", 248320, ["-DMOCK_GRID"]), ("lends", 262144, ["-DMOCK_LENDS"]), ("before", 202048, [])):
        (base / f"{name}.cpp").write_text(mock.MOCK_DLL_CPP.replace("constexpr int kVocab = 256;", f"constexpr int kVocab = {vocab};") + SIGHT_CPP, encoding="utf-8")
        done = subprocess.run([str(mock.CLANGXX), "-O2", "-std=c++20", "-shared", f"-I{mock.EXEC_DIR}", *flags, str(base / f"{name}.cpp"), "-o", str(base / f"{name}.dll")], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
    return base


@pytest.fixture
def carded(dlls, pipes, tmp_path, monkeypatch):
    def make(name):
        monkeypatch.setenv("MOCK_HIP_TRACE", str(tmp_path / "trace"))
        pipe = pipes("--backend", "hip", "--hip-dll", str(dlls / f"{name}.dll"), "--hub-pack", str(dlls / "hub.pack"), "--twin-pack", str(dlls / "twin.pack"), "--slots", "1", *(["--vocab", str({"grid": 248320, "lends": 262144, "before": 202048}[name])]))
        return pipe, lambda: mock._read_trace(tmp_path / "trace")
    return make


def test_a_qwen_picture_is_known_again(pipes, tmp_path):
    pipe = pipes(*QWEN)
    a, b = (sve(tmp_path / name, rows_of(200, 2048, seed), 20, 10) for name, seed in (("a", 1), ("b", 2)))
    ids = [*two.words(1, 80), START, *[PAD] * 200, STOP, *two.words(2, 40)]
    for number, path in enumerate((a, a, b), 1):
        pipe.say(f"M@{number} 200 {path}")
        pipe.ask(number, ids, 1)
        pipe.end(number)
    assert pipe.ends[2]["cached_n"] >= 280 and pipe.ends[3]["cached_n"] <= 81
    pipe.say(f"M@4 200 {sve(tmp_path / 'bad', rows_of(200, 2048), 20, 11)}")
    pipe.ask(4, ids, 1)
    assert pipe.end(4)[0]["error"] == "request"


def test_a_mistral_picture_keeps_its_row_breaks(pipes, tmp_path):
    pipe = pipes(*MISTRAL)
    path = bf16(tmp_path / "a", rows_of(12 * 9, 3072))
    ids = [*range(100, 180), *mistral_ids(12, 9), *range(200, 240)]
    for number in (1, 2):
        pipe.say(f"M@{number} 108 {path}")
        pipe.ask(number, ids, 1)
        assert "error" not in pipe.end(number)[0]
    assert pipe.ends[2]["cached_n"] >= 190


def test_the_card_is_told_where_each_row_stands(carded, tmp_path):
    pipe, trace = carded("grid")
    assert pipe.up["pictures"] is True
    rows = rows_of(6, 2048)
    ids = [*two.words(1, 20), START, *[PAD] * 6, STOP, *two.words(2, 9)]
    pipe.say(f"M@1 6 {sve(tmp_path / 'a', rows, 3, 2)}")
    pipe.ask(1, ids, 4)
    assert len(pipe.end(1)[1]) == 4
    shown = [line["rows"] for line in trace() if line["op"] == "show_at"]
    assert [row[2:] for row in shown[0]] == [[y, x, 3] for y in range(2) for x in range(3)]
    assert all(row[0] < 0 for row in shown[0]) and np.allclose([row[1] for row in shown[0]], rows[:, 0], atol=1e-5)
    assert shown[-1] == []
    rows.tofile(tmp_path / "plain")
    pipe.say(f"M@2 6 {(tmp_path / 'plain').as_posix()}")
    pipe.ask(2, ids, 4)
    assert "grid" in pipe.end(2)[0]["message"]


def test_a_reader_without_taps_is_lent_and_comes_back(carded, tmp_path):
    pipe, trace = carded("lends")
    did = lambda: [line["op"] for line in trace() if line["op"] in ("open", "close", "quiet", "show")]
    assert did() == ["open"]
    pipe.say("H 1 1")
    pipe.say("V 1 2")
    pipe.wait(lambda: len(pipe.rooms) == 2)
    assert pipe.rooms[0]["held"] is True and pipe.rooms[1]["stages"] is False and did() == ["open", "quiet", "close"]
    pipe.ask(1, two.words(1, 300), 8)
    time.sleep(0.3)
    assert 1 not in pipe.ends
    pipe.say("H 0 3")
    assert len(pipe.end(1)[1]) == 8
    rows = rows_of(12, 3072)
    pipe.say(f"M@2 12 {bf16(tmp_path / 'a', rows)}")
    pipe.ask(2, [*range(100, 120), *mistral_ids(4, 3), *range(200, 209)], 4)
    assert len(pipe.end(2)[1]) == 4
    shown = [line for line in trace() if line["op"] == "show"]
    assert [line["count"] for line in shown] == [12, 0] and abs(shown[0]["last"] - rows[-1, -1]) < 0.01
    pipe.say("V 0 4")
    until = time.monotonic() + 5
    while did()[-1] != "open" and time.monotonic() < until:
        time.sleep(0.05)
    assert did() == ["open", "quiet", "close", "show", "show", "open"]


def test_a_reader_apart_gets_its_card_and_the_text_goes_on():
    engine = server.Engine.__new__(server.Engine)
    asked = []
    engine.room = lambda what, on: asked.append((what, on))
    for what, on in (("H", True), ("V", True), ("H", False), ("V", False)):
        engine.spare(what, on)
    assert asked == [("V", True), ("V", False)]


def test_a_dll_from_before_still_serves(carded, tmp_path):
    pipe, _ = carded("before")
    assert pipe.up["pictures"] is False
    pipe.say("H 1 1")
    pipe.say("V 1 2")
    pipe.say("V 0 3")
    pipe.say("H 0 4")
    pipe.wait(lambda: len(pipe.rooms) == 4)
    pipe.ask(1, two.words(1, 300), 8)
    assert len(pipe.end(1)[1]) == 8
    rows_of(4, 6656).tofile(tmp_path / "a")
    pipe.say(f"M@2 4 {(tmp_path / 'a').as_posix()}")
    pipe.ask(2, [5, *[two.PATCH] * 4, 6], 4)
    assert pipe.end(2)[0]["error"] == "request"


QWEN_EYES = """import struct, sys
import numpy as np
print("READY 2048 own", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    _, picture, rows = line.split()
    n = open(picture, "rb").read()[0]
    with open(rows, "wb") as f:
        f.write(struct.pack("<5i", 0x31455653, n, n // 2, 2, 2048) + np.ones((n, 2048), np.float32).tobytes())
    print(f"OK {n} {n // 2} 2 600", flush=True)
"""

MISTRAL_EYES = """import os, sys
import numpy as np
print("READY 3072 0c:00 0.1 fake", flush=True)
for line in sys.stdin:
    if line.strip() == "Q":
        break
    _, nx, ny, files = line.split(" ", 3)
    picture, rows = files.strip().split("|")
    nx, ny = int(nx), int(ny)
    assert os.path.getsize(picture) == nx * ny * 4 * 3 * 14 * 14 * 2
    np.ones((nx * ny, 3072), np.uint16).tofile(rows)
    print(f"OK {nx * ny} {nx} {ny} 3500", flush=True)
"""


def png(size, mode="RGB", seed=3):
    out = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size[1], size[0], len(mode)), np.uint8), mode).save(out, "PNG")
    return out.getvalue()


def test_a_qwen_picture_goes_through_the_whole_front(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(e2e, "TEMPLATE", e2e.TEMPLATE.replace("{{ m.content }}", "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}"))
    (tmp_path / "eyes.py").write_text(QWEN_EYES)
    site = e2e.LiveSite(tmp_path, [*two.ARGS, *QWEN])
    try:
        rooms = []
        site.front.pictures = picture_reader.READERS["qwen"]([sys.executable, str(tmp_path / "eyes.py")], tmp_path / "pictures", lambda what, on: rooms.append((what, on)), idle_s=0.5)
        content = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(bytes([150]) * 40).decode()}}]
        plain = site.ask(messages=[{"role": "user", "content": content[:1]}], max_tokens=4, temperature=0)[1]["usage"]["prompt_tokens"]
        status, got = site.ask(messages=[{"role": "user", "content": content}], max_tokens=4, temperature=0)
        assert status == 200, got
        assert got["usage"]["prompt_tokens"] == plain + 152
        until = time.monotonic() + 8
        while ("V", False) not in rooms and time.monotonic() < until:
            time.sleep(0.1)
        assert rooms == [("H", True), ("V", True), ("H", False), ("V", False)]
    finally:
        site.close()


def test_the_mistral_reader_gets_patches_and_gives_breaks(tmp_path):
    (tmp_path / "eyes.py").write_text(MISTRAL_EYES)
    read = picture_reader.READERS["mistral"]([sys.executable, str(tmp_path / "eyes.py")], tmp_path / "pictures", lambda what, on: None)
    try:
        found = read(png((90, 50)))
        assert found["rows"] == 8 and found["ids"] == mistral_ids(4, 2)
        assert Path(found["path"]).stat().st_size == 8 * 3072 * 2
        assert read(png((90, 50))) == found
        with pytest.raises(picture_reader.PictureError):
            read(b"not a picture")
    finally:
        read.stop()
