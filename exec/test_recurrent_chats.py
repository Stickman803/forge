import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import HOME

import numpy as np
import pytest

OUT = Path(os.environ.get("FORGE_ENGINE_EXE", HOME / "serve/forge_engine.exe"))
MOCK = OUT.with_name("mock_recurrent.dll")
STOP = 3
pytestmark = pytest.mark.skipif(not MOCK.exists(), reason="build_serve.bat makes the stand-in engine")


@pytest.fixture(autouse=True, params=[None, "8"], ids=["qwen", "mistral"])
def kind(request, monkeypatch):
    if request.param:
        monkeypatch.setenv("MOCK_GLOBAL_LAYERS", request.param)
    return request.param


class Pipe:
    def __init__(self, folder=None, *more):
        cmd = [str(OUT), "--backend", "hip", "--hip-dll", str(MOCK), "--hub-pack", str(MOCK), "--twin-pack", str(MOCK), "--model-dir", str(MOCK.parent), "--ctx", "16384", "--slots", "1"]
        if folder:
            cmd += ["--openings", str(folder), "--openings-after", "150"]
        cmd += more
        self.job = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        self.seen, self.tokens, self.ends, self.up, self.notes, self.number = threading.Condition(), {}, {}, None, [], 0
        for work in (self.listen, self.hear):
            threading.Thread(target=work, daemon=True).start()
        self.wait(lambda: self.up)

    def hear(self):
        for line in self.job.stderr:
            with self.seen:
                self.notes.append(line.strip())
                self.seen.notify_all()

    def listen(self):
        for line in self.job.stdout:
            kind, _, rest = line.strip().partition(" ")
            with self.seen:
                if kind.startswith("T@"):
                    self.tokens.setdefault(int(kind[2:]), []).extend(map(int, rest.split()))
                elif kind.startswith("E@") and kind[2:].isdigit():
                    self.ends[int(kind[2:])] = json.loads(rest)
                elif kind == "R":
                    self.up = json.loads(rest)
                self.seen.notify_all()

    def wait(self, true, limit=20):
        with self.seen:
            assert self.seen.wait_for(true, limit), "\n".join(self.notes[-20:])

    def told(self, what, times=1):
        self.wait(lambda: sum(what in n for n in self.notes) >= times)

    def send(self, ids, most=40, heat=0):
        self.number += 1
        self.job.stdin.write(f"G@{self.number} {most} {heat} 1 {40 if heat else 0} 0 {len(ids)} {' '.join(map(str, ids))}\n")
        self.job.stdin.flush()
        return self.number

    def ask(self, ids, most=40, heat=0):
        n = self.send(ids, most, heat)
        self.wait(lambda: n in self.ends)
        assert "error" not in self.ends[n], (self.ends[n], self.notes[-20:])
        return self.ends[n]["cached_n"], self.tokens[n]

    def close(self):
        self.job.stdin.write("Q\n")
        self.job.stdin.close()
        assert self.job.wait(15) == 0


@pytest.fixture
def pipes():
    made = []

    def make(*a):
        made.append(Pipe(*a))
        return made[-1]

    yield make
    for p in made:
        if p.job.poll() is None:
            p.job.kill()


def words(seed, n):
    return np.random.default_rng(seed).integers(5, 500, n).tolist()


def alone(pipes, *prompts):
    p = pipes()
    said = [p.ask(ids)[1] for ids in prompts]
    p.close()
    return said


def test_a_chat_comes_back_from_memory(pipes):
    a, b, more = words(1, 3000), words(2, 900), words(3, 50)
    first, = alone(pipes, a)
    after, = alone(pipes, [*a, *first, *more])
    p = pipes(None, "--chats", "4")
    assert p.ask(a) == (0, first)
    p.ask(b)
    kept, said = p.ask([*a, *first, *more])
    assert kept == 3039 and said == after
    kept, said = p.ask([*a, *more])
    assert kept == 3000 and said == alone(pipes, [*a, *more])[0]
    p.close()


def test_one_chat_alone_forgets_the_other(pipes):
    p = pipes()
    p.ask(words(1, 3000))
    p.ask(words(2, 900))
    assert p.ask([*words(1, 3000), 7])[0] == 0
    p.close()


def test_the_oldest_chat_gives_way(pipes):
    p = pipes(None, "--chats", "8", "--chat-tokens", "20480")
    texts = [words(i, 5000) for i in range(5)]
    for t in texts:
        p.ask(t)
    p.told("mock: dropped")
    assert p.ask([*texts[4], 9])[0] == 5000
    assert p.ask([*texts[0], 9])[0] == 0
    p.close()


def test_a_chat_comes_back_after_a_restart(pipes, tmp_path):
    a, more = words(1, 5000), words(3, 50)
    p = pipes(tmp_path, "--chats", "4")
    first = p.ask(a)[1]
    p.told("forge chat kept")
    p.close()
    p = pipes(tmp_path, "--chats", "4")
    kept, said = p.ask([*a, *first, *more])
    assert kept == 5039 and said == alone(pipes, [*a, *first, *more])[0]
    p.close()
    p = pipes(tmp_path, "--chats", "4")
    kept, said = p.ask([*a, *more])
    assert kept == 5000 and said == alone(pipes, [*a, *more])[0]
    p.close()


def test_leaving_keeps_what_was_not_kept_yet(pipes, tmp_path):
    texts = [words(i, 2500 + i) for i in range(3)]
    p = pipes(tmp_path, "--chats", "4", "--openings-after", "60000")
    for t in texts:
        p.ask(t)
    p.close()
    p = pipes(tmp_path, "--chats", "4")
    for t in texts:
        assert p.ask([*t, 9])[0] == len(t)
    p.close()


def test_a_chat_that_took_another_way_is_kept_as_it_stands(pipes, tmp_path, kind):
    a = words(1, 4000)
    p = pipes(tmp_path, "--chats", "2")
    first = p.ask(a)[1]
    p.told("forge chat kept")
    b = [*a, *first[:10], *words(5, 1500)]
    assert p.ask(b)[0] == (4010 if kind else 4000)
    p.told("forge chat kept", 2)
    p.close()
    p = pipes(tmp_path, "--chats", "2")
    kept, said = p.ask([*b, 8])
    assert kept == len(b) and said == alone(pipes, [*b, 8])[0]
    p.close()


def test_a_shared_opening_is_read_once(pipes, tmp_path, kind):
    system = words(9, 4000)
    p = pipes(tmp_path, "--chats", "8")
    p.ask([*system, *words(1, 700)])
    p.told("forge chat kept")
    assert p.ask([*system, *words(2, 700)])[0] == (4000 if kind else 0)
    p.told("forge chat kept", 2)
    third = [*system, *words(3, 700)]
    kept, said = p.ask(third)
    assert 3900 <= kept <= 4000 and said == alone(pipes, third)[0]
    p.told("forge chat kept", 3)
    assert p.ask([*system, *words(2, 700), 9])[0] == 4700
    assert p.ask([*system, *words(1, 700), 9])[0] == 4700
    p.close()


def test_the_disk_is_kept_within_its_bound(pipes, tmp_path):
    (tmp_path / "chat-0000000000000001.hub").write_bytes(b"x")
    os.utime(tmp_path / "chat-0000000000000001.hub", (1, 1))
    (tmp_path / "other.txt").write_text("mine")
    p = pipes(tmp_path, "--chats", "2")
    assert not (tmp_path / "chat-0000000000000001.hub").exists() and (tmp_path / "other.txt").exists()
    p.ask(words(1, 3000))
    p.told("forge chat kept")
    (tmp_path / next(f.name for f in tmp_path.glob("chat-*.hub"))).unlink()
    p.close()
    p = pipes(tmp_path, "--chats", "2")
    assert p.ask([*words(1, 3000), 9])[0] == 0
    p.close()


def test_many_turns_across_chats_and_restarts(pipes, tmp_path):
    dice = np.random.default_rng(4)
    chats = [words(20 + i, 1500 + 400 * i) for i in range(5)]
    truth = pipes()
    p = pipes(tmp_path, "--chats", "3", "--chat-tokens", "20480")
    for turn in range(40):
        i = int(dice.integers(5))
        if turn % 13 == 12:
            p.close()
            p = pipes(tmp_path, "--chats", "3", "--chat-tokens", "20480")
        got = p.ask(chats[i], 30)[1]
        assert got == truth.ask(chats[i], 30)[1]
        keep = got if dice.random() < 0.5 else got[int(dice.integers(1, 20)):]
        chats[i] = [*chats[i], *keep, *words(100 + turn, int(dice.integers(5, 300)))]
        if dice.random() < 0.3:
            time.sleep(0.3)
    p.close()
    truth.close()


@pytest.mark.parametrize("chats", ["1", "4"])
def test_the_same_prompt_and_a_changed_end_are_not_read_again(pipes, kind, chats):
    a, other = words(1, 6000), words(2, 3000)
    changed = [*a[:5800], *words(3, 300)]
    first, second = alone(pipes, a, changed)
    p = pipes(None, "--chats", chats)
    assert p.ask(a) == (0, first)
    kept, said = p.ask(a)
    assert said == first and (kept == 5999 or not kind)
    kept, said = p.ask(changed)
    assert said == second and (kept == 5800 or not kind)
    p.ask(other)
    assert p.ask(changed)[1] == second
    p.ask(other)
    assert p.ask([*changed[:3000], *words(4, 900)])[1] == alone(pipes, [*changed[:3000], *words(4, 900)])[0]
    p.close()


def test_two_that_take_turns_each_keep_their_own_noise(pipes):
    a, b = words(1, 1500), words(2, 1500)
    truth = pipes()
    alone_a, alone_b = truth.ask(a, 3000, 1)[1], truth.ask(b, 3000, 0.2)[1]
    p = pipes(None, "--slots", "2")
    one, two = p.send(a, 3000, 1), p.send(b, 3000, 0.2)
    p.wait(lambda: one in p.ends and two in p.ends)
    assert p.tokens[one] == alone_a and p.tokens[two] == alone_b
    p.close()


def test_a_shortage_of_memory_leaves_the_files(pipes, tmp_path, monkeypatch):
    a, short = words(1, 3000), tmp_path / "short"
    monkeypatch.setenv("MOCK_SHORT", str(short))
    p = pipes(tmp_path / "chats")
    p.ask(a)
    p.told("forge chat kept")
    p.close()
    p = pipes(tmp_path / "chats")
    short.write_text("")
    p.ask([*a, 9])
    p.told("forge chat not read")
    short.unlink()
    p.job.kill()
    p = pipes(tmp_path / "chats")
    assert p.ask([*a, 9])[0] == 3000
    p.close()


def test_a_refused_picture_is_the_requests_own_fault(pipes, tmp_path):
    a = words(1, 3000)
    p = pipes()
    said = p.ask(a)[1]
    for _ in range(2):
        p.job.stdin.write(f"M@{p.number + 1} 4 {tmp_path / 'gone'}\n")
        n = p.send([*a, *said, 9])
        p.wait(lambda: n in p.ends)
        assert p.ends[n]["error"] == "request"
    assert p.ask([*a, *said, 9])[0] == 3039
    p.close()


def test_a_full_folder_is_not_written_over_and_over(pipes, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_PAD", str(300 << 20))
    p = pipes(tmp_path, "--chats", "4", "--openings-gb", "1")
    for i in range(3):
        p.ask(words(i, 3000))
    p.told("forge chat kept", 3)
    time.sleep(1.5)
    assert sum("forge chat kept" in n for n in p.notes) == 3
    p.close()


def test_the_chat_that_is_wanted_is_not_the_one_to_go(pipes, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_PAD", str(300 << 20))
    p = pipes(tmp_path, "--openings-gb", "1", "--openings-after", "60000")
    for i in range(3):
        p.ask(words(i, 3000))
    assert p.ask([*words(0, 3000), 9])[0] == 3000
    p.close()


def test_a_retry_that_is_stopped_before_it_starts_spoils_nothing(pipes, tmp_path, monkeypatch, kind):
    a, b, slow = words(1, 3000), words(2, 3000), tmp_path / "slow"
    right = alone(pipes, a)[0]
    monkeypatch.setenv("MOCK_SLOW", str(slow))
    p = pipes(tmp_path / "chats", "--chats", "2")
    slow.write_text("")
    p.ask(a, 1500)
    n = p.send(a)
    time.sleep(0.1)
    p.job.stdin.write(f"X@{n}\n")
    p.job.stdin.flush()
    p.wait(lambda: n in p.ends)
    assert n not in p.tokens or not kind
    slow.unlink()
    time.sleep(0.5)
    p.ask(a, 20)
    p.ask(b, 20)
    assert p.ask(a)[1] == right
    p.close()


def test_a_reader_that_does_not_come_leaves_the_reply_going(pipes, tmp_path, monkeypatch):
    (tmp_path / "loud").write_text("")
    monkeypatch.setenv("MOCK_NOT_QUIET", str(tmp_path / "loud"))
    p = pipes()
    n = p.send(words(1, 1500), 8000)
    p.wait(lambda: n in p.tokens)
    p.job.stdin.write("H 1 1\n")
    p.job.stdin.flush()
    p.told("the mock is not quiet")
    p.wait(lambda: n in p.ends, 10)
    assert len(p.tokens[n]) == 8000
    p.close()


def leave(p):
    start = time.monotonic()
    p.close()
    return time.monotonic() - start


def alone_on_disk(folder):
    return {f.stem for f in folder.iterdir()} - {f.stem for f in folder.glob("*.ids")}


def test_closing_keeps_what_the_disk_can_take_in_time(pipes, tmp_path):
    big, small = words(1, 50000), words(2, 3000)
    how = "--chats", "4", "--ctx", "65536", "--openings-after", "60000"
    p = pipes(tmp_path, *how)
    p.ask(small)
    p.ask(big)
    assert leave(p) < 4 and any("not every chat is kept" in n for n in p.notes)
    assert not alone_on_disk(tmp_path)
    p = pipes(tmp_path, *how)
    assert p.ask([*small, 9])[0] == 3000 and p.ask([*big, 9])[0] == 0
    p.close()


def test_closing_does_not_wait_for_a_slow_disk(pipes, tmp_path, monkeypatch):
    folder, slow = tmp_path / "chats", tmp_path / "slow"
    monkeypatch.setenv("MOCK_SLOW", str(slow))
    how = "--chats", "4", "--openings-after", "60000"
    p = pipes(folder, *how)
    for i in range(4):
        p.ask(words(i, 3000))
    slow.write_text("")
    assert leave(p) < 4
    slow.unlink()
    assert not alone_on_disk(folder) and 1 <= len(list(folder.glob("*.ids"))) < 4
    p = pipes(folder, *how)
    assert p.ask([*words(3, 3000), 9])[0] == 3000
    p.close()


def test_a_save_that_closing_cuts_short_leaves_nothing(pipes, tmp_path, monkeypatch):
    folder, slow = tmp_path / "chats", tmp_path / "slow"
    monkeypatch.setenv("MOCK_SLOW", str(slow))
    slow.write_text("")
    p = pipes(folder, "--chats", "4", "--ctx", "65536")
    p.ask(words(1, 50000))
    until = time.monotonic() + 20
    while not any(folder.glob("*.hub")) and time.monotonic() < until:
        time.sleep(0.01)
    assert not any("chat kept" in n for n in p.notes)
    assert leave(p) < 4 and not list(folder.iterdir())


def kept(p):
    return [int(n.split()[3]) for n in p.notes if n.startswith("forge chat kept")]


def test_a_new_chat_takes_a_seat_that_needs_no_saving(pipes, tmp_path):
    p = pipes(tmp_path, "--chats", "4", "--openings-after", "60000")
    p.ask(words(1, 9000))
    for i in range(2, 7):
        p.ask(words(i, 900))
    assert not kept(p) and p.ask([*words(1, 9000), 9])[0] == 9000
    p.close()


def test_a_new_chat_takes_the_seat_that_is_saved_soonest(pipes, tmp_path):
    p = pipes(tmp_path, "--chats", "3", "--chat-tokens", "32768", "--openings-after", "60000")
    for i, n in enumerate((9000, 6000, 3000)):
        p.ask(words(i, n))
    p.ask(words(4, 900))
    assert kept(p) == [3039]
    p.close()


def test_a_slow_save_lets_a_request_in(pipes, tmp_path, monkeypatch):
    folder = tmp_path / "chats"
    monkeypatch.setenv("MOCK_DISK", "8192")
    p = pipes(folder, "--chats", "4", "--ctx", "65536")
    p.ask(words(1, 50000))
    until = time.monotonic() + 20
    while not any(folder.glob("*.hub")) and time.monotonic() < until:
        time.sleep(0.01)
    time.sleep(0.3)
    start = time.monotonic()
    p.ask(words(2, 900), 4)
    assert time.monotonic() - start < 0.8 and not kept(p)
    p.told("forge chat kept")
    assert kept(p) == [50039]
    p.close()
