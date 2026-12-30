import base64
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_serve_e2e as e2e
from picture_reader import PictureReader

ARGS = ["--ctx", "8192", "--rows", "16", "--window", "2048", "--ring", "2176", "--vocab", "512", "--slots", "2"]
PATCH = 200092


class Pipe:
    def __init__(self, *more):
        self.job = subprocess.Popen([str(e2e.ENGINE_EXE), *ARGS, *more], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.seen, self.tokens, self.ends, self.rooms, self.up, self.order = threading.Condition(), {}, {}, [], None, []
        threading.Thread(target=self.listen, daemon=True).start()
        self.wait(lambda: self.up)

    def listen(self):
        for line in self.job.stdout:
            kind, _, rest = line.strip().partition(" ")
            with self.seen:
                if kind.startswith("T@"):
                    self.tokens.setdefault(int(kind[2:]), []).extend(map(int, rest.split()))
                    self.order.append(int(kind[2:]))
                elif kind.startswith("E@"):
                    self.ends[int(kind[2:])] = json.loads(rest)
                elif kind == "V":
                    self.rooms.append(json.loads(rest))
                elif kind == "R":
                    self.up = json.loads(rest)
                self.seen.notify_all()

    def wait(self, true, limit=20):
        with self.seen:
            assert self.seen.wait_for(true, limit), "no answer in time"

    def say(self, line):
        self.job.stdin.write(line + "\n")
        self.job.stdin.flush()

    def ask(self, number, ids, most=64, seed=0):
        self.say(f"G@{number} {most} 0 1 0 {seed} {len(ids)} {' '.join(map(str, ids))}")

    def end(self, number):
        self.wait(lambda: number in self.ends)
        return self.ends[number], self.tokens.get(number, [])

    def close(self):
        self.say("Q")
        self.job.stdin.close()
        assert self.job.wait(10) == 0


@pytest.fixture
def pipe():
    made = Pipe()
    yield made
    if made.job.poll() is None:
        made.close()


def words(seed, n):
    return np.random.default_rng(seed).integers(1, 500, n).tolist()


def test_two_chats_write_what_each_writes_alone(pipe):
    texts = [words(i, 900 + 300 * i) for i in range(3)]
    alone = []
    for i, ids in enumerate(texts):
        pipe.ask(i, ids, 300)
        alone.append(pipe.end(i)[1])
    for i, ids in enumerate(texts):
        pipe.ask(10 + i, ids, 300)
    for i in range(3):
        assert pipe.end(10 + i)[1] == alone[i]
    first = [n for n in pipe.order if n in (10, 11)]
    assert sum(a != b for a, b in zip(first, first[1:])) > 4


def test_each_chat_keeps_its_own_prompt(pipe):
    a, b = words(1, 1200), words(2, 1500)
    pipe.ask(1, a, 40)
    said_a = pipe.end(1)[1]
    pipe.ask(2, b, 40)
    pipe.end(2)
    pipe.ask(3, [*a, *said_a, *words(3, 20)], 40)
    pipe.ask(4, [*b, *words(4, 20)], 40)
    assert pipe.end(3)[0]["cached_n"] >= 1200 and pipe.end(4)[0]["cached_n"] >= 1400


def test_the_memory_is_lent_and_comes_back(pipe):
    pipe.say("V 1 7")
    pipe.wait(lambda: pipe.rooms)
    assert pipe.rooms[-1]["n"] == 7 and pipe.rooms[-1]["stages"] is False
    pipe.ask(1, words(1, 300), 40)
    assert len(pipe.end(1)[1]) == 40
    pipe.say("V 0 8")
    time.sleep(0.5)
    pipe.say("H 0 9")
    pipe.wait(lambda: pipe.rooms[-1]["n"] == 9)
    assert pipe.rooms[-1]["stages"] is True


def test_a_long_prompt_takes_the_reader_back_while_another_chat_writes(pipe):
    pipe.ask(1, words(1, 300), 6000)
    pipe.wait(lambda: len(pipe.tokens.get(1, [])) > 50)
    pipe.say("V 1 7")
    pipe.say("V 0 8")
    pipe.ask(2, words(2, 300), 40)
    pipe.end(2)
    pipe.say("H 0 9")
    pipe.wait(lambda: pipe.rooms and pipe.rooms[-1]["n"] == 9)
    assert pipe.rooms[-1]["stages"] is False and 1 not in pipe.ends
    pipe.ask(3, words(3, 3000), 40)
    pipe.end(3)
    pipe.say("H 0 10")
    pipe.wait(lambda: pipe.rooms[-1]["n"] == 10)
    assert pipe.rooms[-1]["stages"] is True and 1 not in pipe.ends


def test_a_hold_stops_a_reply_in_the_middle(pipe):
    pipe.ask(1, words(1, 300), 3000)
    pipe.wait(lambda: len(pipe.tokens.get(1, [])) > 50)
    pipe.say("H 1 1")
    pipe.wait(lambda: pipe.rooms)
    had = len(pipe.tokens[1])
    time.sleep(0.4)
    assert len(pipe.tokens[1]) == had and 1 not in pipe.ends
    pipe.say("H 0 2")
    assert len(pipe.end(1)[1]) == 3000


def test_a_cancelled_chat_leaves_the_other(pipe):
    pipe.ask(1, words(1, 300), 6000)
    pipe.ask(2, words(2, 300), 900)
    pipe.wait(lambda: 1 in pipe.tokens and 2 in pipe.tokens)
    pipe.say("X@1")
    assert len(pipe.end(1)[1]) < 6000 and len(pipe.end(2)[1]) == 900


def test_leaving_ends_a_reply_at_once():
    pipe = Pipe()
    pipe.ask(1, words(1, 300), 6000)
    pipe.wait(lambda: len(pipe.tokens.get(1, [])) > 50)
    began = time.monotonic()
    pipe.close()
    assert time.monotonic() - began < 2 and len(pipe.tokens[1]) < 6000


def test_picture_rows_are_known_by_their_picture(pipe, tmp_path):
    for name, seed in (("a", 1), ("b", 2)):
        np.random.default_rng(seed).normal(size=(200, 6656)).astype(np.float32).tofile(tmp_path / name)
    ids = [*words(1, 80), *[PATCH] * 200, *words(2, 40)]
    for number, name in enumerate("aab", 1):
        pipe.say(f"M@{number} 200 {(tmp_path / name).as_posix()}")
        pipe.ask(number, ids, 1)
        pipe.end(number)
    assert pipe.ends[2]["cached_n"] >= 280 and pipe.ends[3]["cached_n"] <= 80
    pipe.say(f"M@4 100 {(tmp_path / 'a').as_posix()}")
    pipe.ask(4, ids, 1)
    pipe.say("M@5 200 nowhere.f32")
    pipe.ask(5, ids, 1)
    assert pipe.end(4)[0]["error"] == "request"
    assert pipe.end(5)[0]["error"] == "request"


EYES = """import sys
import numpy as np
print("READY fake", flush=True)
for line in sys.stdin:
    if line.startswith("Q"):
        break
    _, picture, rows = line.split()
    n = open(picture, "rb").read()[0]
    np.ones((n, 6656), np.float32).tofile(rows)
    print(f"OK {n} 1 1 2.5 pre=9,72,73 post=74,9", flush=True)
"""


def test_a_picture_goes_through_the_whole_front(tmp_path, monkeypatch):
    monkeypatch.setattr(e2e, "TEMPLATE", e2e.TEMPLATE.replace("{{ m.content }}", "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}"))
    (tmp_path / "eyes.py").write_text(EYES)
    site = e2e.LiveSite(tmp_path, [*ARGS, "--vocab", "210000"])
    try:
        site.front.tok.id = lambda text, was=site.front.tok.id: PATCH if text == "<|patch|>" else was(text)
        rooms, room = [], site.front.engine.room
        site.front.pictures = PictureReader([sys.executable, str(tmp_path / "eyes.py")], tmp_path / "pictures", lambda what, on: (room(what, on), rooms.append((what, on))), idle_s=0.5)
        picture = "data:image/png;base64," + base64.b64encode(bytes([150]) * 40).decode()
        content = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": picture}}, {"type": "text", "text": "what is it"}]
        plain = site.ask(max_tokens=4, temperature=0)[1]["usage"]["prompt_tokens"]
        status, got = site.ask(messages=[{"role": "user", "content": content}], max_tokens=4, temperature=0)
        assert status == 200, got
        assert got["usage"]["prompt_tokens"] > plain + 140
        assert rooms[:3] == [("H", True), ("V", True), ("H", False)]
        until = time.monotonic() + 8
        while ("V", False) not in rooms and time.monotonic() < until:
            time.sleep(0.1)
        assert rooms[-1] == ("V", False)
        assert site.ask(messages=[{"role": "user", "content": content}], max_tokens=4, temperature=0)[0] == 200
        assert len(rooms) == 4
    finally:
        site.close()


def test_no_vector_refills_itself_from_its_own_entry():
    own = re.compile(r"\b(\w+)\.(?:assign|resize)\([^;]*\b\1\s*(?:\[|\.front\b|\.back\b)")
    sources = [p for p in Path(__file__).resolve().parent.parent.rglob("*") if p.suffix in (".cu", ".cuh", ".hpp", ".cpp", ".h")]
    assert len(sources) > 40
    found = [f"{p.name}: {line.strip()}" for p in sources for line in p.read_text(encoding="utf-8", errors="replace").splitlines() if own.search(line)]
    assert not found
