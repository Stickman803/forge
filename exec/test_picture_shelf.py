import base64
import ctypes
import hashlib
import http.server
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import picture_reader
import test_serve_e2e as e2e
import test_two_chats as two
import test_unified_serve as mock

WIDTH, PATCH, ROWS = 6656, 200092, 40
FLAGS = ["-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DNOMINMAX", "-D_CRT_SECURE_NO_WARNINGS"]

SEEN_CPP = r"""
#include <string>
#include <unordered_map>
static std::unordered_map<int32_t, const float*> g_rows;
static bool strange(const int32_t* ids, int n, char* err, size_t cap) {
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 && !g_rows.count(ids[i])) {
            std::snprintf(err, cap, "no such picture row");
            return true;
        }
    return false;
}
extern "C" FORGE_HIP_API int forge_hip_show(void* handle, int32_t count, const int32_t* ids, const float* const* rows, char*, size_t) {
    g_rows.clear();
    std::string line = "{\"op\":\"show\",\"rows\":[";
    for (int i = 0; i < count; ++i) {
        g_rows[ids[i]] = rows[i];
        line += (i ? ",[" : "[") + std::to_string(ids[i]) + "," + std::to_string(rows[i][0]) + "," + std::to_string(rows[i][6655]) + "]";
    }
    static_cast<MockEngine*>(handle)->trace((line + "]}").c_str());
    return 0;
}
"""


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    base = tmp_path_factory.mktemp("shelf")
    code = mock.MOCK_DLL_CPP.replace("constexpr int kVocab = 256;", "constexpr int kVocab = 202048;")
    code = code.replace('extern "C" FORGE_HIP_API int forge_hip_create(', SEEN_CPP + '\nextern "C" FORGE_HIP_API int forge_hip_create(', 1)
    asked = "    if (!handle || !batch) return 1;\n"
    assert code.count(asked) == 2
    code = code.replace(asked, asked + "    if (strange(batch->row_tokens, batch->active_rows, err_buf, err_cap)) return 2;\n")
    read = "        const int take = std::min(128, req->count - done);\n"
    assert code.count(read) == 1
    code = code.replace(read, read + "        if (strange(req->tokens + done, take, err_buf, err_cap)) return 2;\n")
    (base / "card.cpp").write_text(code, encoding="utf-8")
    done = subprocess.run([str(mock.CLANGXX), "-O2", "-std=c++20", "-shared", f"-I{mock.EXEC_DIR}", str(base / "card.cpp"), "-o", str(base / "card.dll")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for name in ("hub.pack", "twin.pack"):
        (base / name).write_bytes(b"x")
    return base


@pytest.fixture
def glimmer(card, tmp_path, monkeypatch):
    made = []

    def make(*more, slow=0):
        monkeypatch.setenv("MOCK_HIP_TRACE", str(tmp_path / "trace"))
        monkeypatch.setenv("MOCK_PREFILL_CHUNK_MS", str(slow))
        pipe = object.__new__(two.Pipe)
        monkeypatch.setattr(two, "ARGS", ["--ctx", "16384", "--backend", "hip", "--hip-dll", str(card / "card.dll"), "--hub-pack", str(card / "hub.pack"), "--twin-pack", str(card / "twin.pack"), "--no-spec"])
        pipe.__init__(*more)
        made.append(pipe)
        return pipe
    yield make
    for pipe in made:
        if pipe.job.poll() is None:
            pipe.close()


class Album:
    def __init__(self, folder):
        self.folder = folder

    def __call__(self, seed, rows=ROWS):
        path = self.folder / f"p{seed}.f32"
        if not path.exists():
            np.random.default_rng(seed).normal(size=(rows, WIDTH)).astype(np.float32).tofile(path)
        return path


@pytest.fixture
def album(tmp_path):
    return Album(tmp_path)


def ids_of(path, rows=ROWS):
    most = (1 << 64) - 1
    mul = 1099511628211
    raw = path.read_bytes()
    n = len(raw) // 4
    m = [
        1469598103934665603,
        0x9E3779B97F4A7C15 ^ n,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
        0xA0761D6478BD642F,
        0xE7037ED1A0B428DB,
        0x8EBC6AF09C88C6E3,
    ]
    bulk = (n // 16) * 64
    for words in struct.iter_unpack("<8Q", raw[:bulk]):
        for k in range(8):
            v = ((m[k] ^ words[k]) * mul) & most
            m[k] = v ^ (v >> 32)
    mark = 1469598103934665603
    for v in m:
        mark = ((mark ^ v) * mul) & most
        mark ^= mark >> 32
    tail = raw[bulk : (n // 2) * 8]
    for (two_floats,) in struct.iter_unpack("<Q", tail):
        mark = ((mark ^ two_floats) * mul) & most
        mark ^= mark >> 32
    return [-1 - (((((mark ^ ((row + 0x9E3779B9) & 0xFFFFFFFF)) * 0x100000001B3 + 0x51ED27) & most)) & 0x3FFFFFFF) for row in range(rows)]


def ask(pipe, number, parts, most=2):
    ids = []
    for part in parts:
        if isinstance(part, Path):
            pipe.say(f"M@{number} {ROWS} {part.as_posix()}")
            ids += [PATCH] * ROWS
        else:
            ids += part
    pipe.ask(number, ids, most)


def shown(tmp_path):
    return [line["rows"] for line in mock._read_trace(tmp_path / "trace") if line["op"] == "show"]


class Counters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("reads", "writes", "others", "read_bytes", "written", "other")]


def read_bytes(pipe):
    got = Counters()
    assert ctypes.windll.kernel32.GetProcessIoCounters(ctypes.c_void_p(int(pipe.job._handle)), ctypes.byref(got))
    return got.read_bytes


def test_only_the_new_picture_is_read_and_ids_are_those_of_before(glimmer, album, tmp_path):
    pipe = glimmer()
    a, b, c, d = map(album, range(1, 5))
    old = [two.words(1, 90), a, two.words(2, 20), b, two.words(3, 20), c, two.words(4, 30)]
    ask(pipe, 1, old)
    end, said = pipe.end(1)
    assert "error" not in end and end["cached_n"] == 0
    assert [row[0] for row in shown(tmp_path)[0]] == ids_of(a) + ids_of(b) + ids_of(c)
    rows = np.concatenate([np.fromfile(p, np.float32).reshape(ROWS, WIDTH) for p in (a, b, c)])
    assert np.allclose([row[1:] for row in shown(tmp_path)[0]], rows[:, [0, -1]], atol=1e-5) and shown(tmp_path)[1:] == [[]]
    size = a.stat().st_size

    before = read_bytes(pipe)
    ask(pipe, 2, [*old, said, two.words(5, 30)])
    end = pipe.end(2)[0]
    assert "error" not in end and end["cached_n"] >= 280
    assert len(shown(tmp_path)) == 2 and read_bytes(pipe) - before < 100_000

    before = read_bytes(pipe)
    ask(pipe, 3, [*old, said, two.words(5, 30), d, two.words(6, 9)])
    assert "error" not in pipe.end(3)[0]
    assert [row[0] for row in shown(tmp_path)[2]] == ids_of(d)
    assert size <= read_bytes(pipe) - before < size + 100_000


def test_a_chat_from_the_start_gets_all_its_pictures(glimmer, album, tmp_path):
    pipe = glimmer()
    pictures = [album(seed) for seed in range(1, 6)]
    parts = [part for i, p in enumerate(pictures) for part in (two.words(10 + i, 25), p)]
    ends = []
    for number, chat in enumerate(([*parts, two.words(3, 40)], [two.words(77, 60), *parts, two.words(3, 40)], [two.words(77, 60), *parts[:3], two.words(78, 40), *parts[3:], two.words(3, 40)]), 1):
        ask(pipe, number, chat)
        ends.append(pipe.end(number)[0])
    assert not any("error" in end for end in ends) and [end["cached_n"] for end in ends] == [0, 0, 150]
    counts = [len(rows) for rows in shown(tmp_path)]
    assert counts == [200, 0, 200, 0, 160, 0]


def test_a_picture_cut_in_half_is_brought_whole(glimmer, album, tmp_path):
    pipe = glimmer()
    a, words = album(1), two.words(1, 70)
    pipe.say(f"M@1 {ROWS} {a.as_posix()}")
    pipe.ask(1, [*words, *[PATCH] * ROWS], 1)
    assert "error" not in pipe.end(1)[0]
    pipe.say(f"M@2 {ROWS} {a.as_posix()}")
    pipe.ask(2, [*words, *[PATCH] * ROWS], 1)
    end = pipe.end(2)[0]
    assert "error" not in end and end["cached_n"] == 70 + ROWS - 1
    assert [len(rows) for rows in shown(tmp_path)] == [ROWS, 0, ROWS, 0]


def test_a_missing_picture_is_refused_and_the_chat_goes_on(glimmer, album, tmp_path):
    pipe = glimmer()
    a, b = album(1), album(2)
    ask(pipe, 1, [two.words(1, 90), a, two.words(2, 30)])
    pipe.end(1)
    a.rename(tmp_path / "away")
    ask(pipe, 2, [two.words(1, 90), a, two.words(2, 30), b, two.words(3, 9)])
    assert pipe.end(2)[0] == {"error": "request", "message": "a picture's file could not be read"}
    (tmp_path / "away").rename(a)
    b.write_bytes(b.read_bytes()[:-1])
    ask(pipe, 3, [two.words(1, 90), a, two.words(2, 30), b, two.words(3, 9)])
    assert pipe.end(3)[0] == {"error": "request", "message": "a picture's file could not be read"}
    ask(pipe, 4, [two.words(1, 90), a, two.words(2, 30), a, two.words(3, 9)])
    end = pipe.end(4)[0]
    assert "error" not in end and end["cached_n"] >= 160


def test_a_chat_pushed_out_while_it_reads_gets_its_first_pictures_back(glimmer, album, tmp_path):
    pipe = glimmer("--prefill-max-chunks", "2", slow=30)
    a, b = album(1), album(2)
    head = [two.words(1, 90), a, two.words(2, 100)]
    ask(pipe, 1, head)
    said = pipe.end(1)[1]
    ask(pipe, 2, [*head, said, two.words(3, 1500), b, two.words(4, 9)])
    time.sleep(0.12)
    pipe.ask(3, two.words(9, 40), 2)
    assert "error" not in pipe.end(3)[0] and 2 not in pipe.ends
    end = pipe.end(2)[0]
    assert "error" not in end and end["cached_n"] >= 200
    counts = [len(rows) for rows in shown(tmp_path)]
    assert counts == [ROWS, 0, ROWS, 2 * ROWS, 0]


def test_two_chats_with_pictures_take_turns(glimmer, album, tmp_path):
    pipe = glimmer("--slots", "2", "--prefill-max-chunks", "1", slow=5)
    chats = [[two.words(seed, 300), album(seed), two.words(seed + 10, 900), album(seed + 1), two.words(seed + 20, 40)] for seed in (1, 5)]
    number = 0
    for turn in range(3):
        for chat in chats:
            number += 1
            ask(pipe, number, chat, 12)
        for back, chat in zip((1, 0), chats):
            end, said = pipe.end(number - back)
            assert "error" not in end and len(said) == 12, end
            chat += [said, album(20 + turn), two.words(turn + 40, 200)]
    assert shown(tmp_path)[-1] == [] and 0 < max(map(len, shown(tmp_path))) <= 4 * ROWS


def test_the_g_line_is_read_as_before(glimmer):
    pipe = glimmer("--slots", "1")
    for number, rest in enumerate(("2 0  1 0 0 3   5 6\t7  ", "2 0 1 0 0 3 5 6 7 8", "2 0 1 0 0 3 5 6", "2 0 1 0 0 3 5 x 7", "2 0 1", "2 0 1 0 -1 3 +5 6 7"), 1):
        pipe.say(f"G@{number}  {rest}")
    pipe.say("S@7 3 5 -6 7")
    pipe.ask(7, two.words(1, 12000), 1)
    ends = [pipe.end(number)[0] for number in range(1, 8)]
    assert [end.get("message") for end in ends] == [None, *["G prompt token count mismatch"] * 3, "malformed G command", None, None]


def test_the_shelf_and_the_number_reader(tmp_path):
    exe = tmp_path / "shelf.exe"
    built = subprocess.run([str(mock.CLANGXX), *FLAGS, f"-I{mock.EXEC_DIR}", str(mock.EXEC_DIR / "test_picture_shelf.cpp"), "-o", str(exe)], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    done = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "ALL OK" in done.stdout, done.stdout


EYES = """import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.strip() == "Q":
        break
    _, picture, rows = line.split()
    open(rows, "wb").write(b"x" * 100)
    print("OK 4 0 0 5.0 pre=1,2 post=3,4", flush=True)
"""


@pytest.fixture
def reader(tmp_path):
    (tmp_path / "eyes.py").write_text(EYES)
    made = picture_reader.PictureReader([sys.executable, str(tmp_path / "eyes.py")], tmp_path / "pictures", lambda what, on: None)
    yield made
    made.stop()


@pytest.fixture
def web():
    class Web(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.server.links += 1

        def do_GET(self):
            self.server.asked.append(self.path)
            data = self.server.files.get(self.path)
            self.send_response(200 if data else 404)
            self.send_header("Content-Length", str(len(data or b"")))
            self.end_headers()
            self.wfile.write(data or b"")
            self.close_connection = self.server.hangs_up

        def log_message(self, *_):
            pass
    made = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Web)
    made.files, made.asked, made.links, made.hangs_up = {}, [], 0, False
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield made
    made.shutdown()
    made.server_close()


def named(web, data, secret="s"):
    path = f"/{secret}/{hashlib.sha256(data).hexdigest()}.png"
    web.files[path] = data
    return {"type": "image_url", "image_url": {"url": f"http://127.0.0.1:{web.server_port}{path}"}}


def test_a_named_picture_is_fetched_once(reader, web):
    parts = [named(web, f"picture {i}".encode()) for i in range(43)]
    first = [reader.see(part) for part in parts]
    assert len(web.asked) == 43 and web.links == 1 and len({found["path"] for found in first}) == 43
    assert [reader.see(part) for part in parts] == first and len(web.asked) == 43
    assert reader.see(named(web, b"picture 7", "again")) == first[7] and len(web.asked) == 43
    Path(first[3]["path"]).unlink()
    assert reader.see(parts[3]) == first[3] and len(web.asked) == 44 and Path(first[3]["path"]).exists()


def test_a_link_that_was_hung_up_is_opened_again(web):
    web.hangs_up = True
    for i in range(3):
        assert picture_reader.picture_bytes(named(web, b"%d" % i)) == b"%d" % i
    with pytest.raises(picture_reader.PictureError, match="404"):
        picture_reader.picture_bytes({"image_url": f"http://127.0.0.1:{web.server_port}/gone.png"})


def test_only_a_name_that_is_its_content_is_remembered(reader, web):
    part = {"image_url": f"http://127.0.0.1:{web.server_port}/screen.png"}
    web.files["/screen.png"] = b"one"
    one = reader.see(part)
    web.files["/screen.png"] = b"two"
    assert reader.see(part)["path"] != one["path"] and not reader.known
    assert picture_reader.picture_key(f"https://example.com/{'a' * 64}.png") is None
    data = {"image_url": "data:image/png;base64," + base64.b64encode(b"one").decode()}
    assert reader.see(data) == one and len(reader.known) == 1 and reader.see(data) is reader.see(data)


def test_a_picture_in_use_outlives_the_limit(reader, web, monkeypatch):
    part, other = named(web, b"kept"), named(web, b"left")
    kept, left = reader.see(part), reader.see(other)
    for found in (kept, left):
        os.utime(found["path"], (1, 1))
    reader.known[picture_reader.picture_key(other["image_url"]["url"])][1] = 1
    reader.see(part)
    monkeypatch.setattr(reader, "KEEP_BYTES", 150)
    reader._prune()
    assert Path(kept["path"]).exists() and not Path(left["path"]).exists()
    assert picture_reader.PictureReader.KEEP_BYTES == 8 << 30
    monkeypatch.setattr(reader, "KNOWN", 1)
    reader.see(other)
    assert len(reader.known) == 1


def test_a_whole_front_asks_for_a_picture_once(tmp_path, reader, web, monkeypatch):
    monkeypatch.setattr(e2e, "TEMPLATE", e2e.TEMPLATE.replace("{{ m.content }}", "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}"))
    site = e2e.LiveSite(tmp_path, two.ARGS)
    try:
        site.front.pictures = reader
        site.front.tok.id = lambda name: PATCH
        content = [{"type": "text", "text": "look"}, named(web, b"whole")]
        for _ in range(3):
            site.ask(messages=[{"role": "user", "content": content}], max_tokens=2, temperature=0)
        assert len(web.asked) == 1
    finally:
        site.close()
