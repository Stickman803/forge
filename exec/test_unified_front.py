import base64
import concurrent.futures
import http.client
import importlib
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import HOME, MODELS

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

HERE = Path(__file__).resolve().parent
EXEC = Path(os.environ.get("FORGE_FRONT_EXEC", HERE))
ENGINE = Path(os.environ.get("FORGE_CHATS_ENGINE") or os.environ.get("FORGE_ENGINE_EXE") or HOME / "serve/forge_engine.exe")
MOCK = ENGINE.with_name("mock_recurrent.dll")
sys.path[:0] = [str(EXEC), str(EXEC.parent / "sched")]
picture_reader = importlib.import_module("picture_reader")
server = importlib.import_module("server")

SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
           "<|start|>", "<|message|>", "<|eom|>", "<|eot|>")
START, END, SEES, PAD, SEEN = 256, 257, 263, 264, 265
TEMPLATE = """{%- for m in messages %}<|im_start|>{{ m.role }}
{% if m.content is string %}{{ m.content }}{% elif m.content %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}{% for c in m.tool_calls or [] %}<tool_call>{{ c.function | tojson }}</tool_call>{% endfor %}<|im_end|>
{% endfor %}<|im_start|>assistant
{# <think> <tool_call> #}"""
MARKS = {
    0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]",
    9: "[TOOL_CALLS]", 10: "[IMG]", 12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 33: "[CALL_ID]",
    34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
FAKE = r"""import json, os, sys, threading, time
at = json.load(open(sys.argv[1], encoding='utf-8'))
lock, gone, options, turn = threading.Lock(), set(), {}, [0]
with open(at['lives'], 'a') as f:
    f.write('x')
life = os.path.getsize(at['lives'])
if at.get('dies') and life > 1 or at.get('refuse'):
    sys.exit(at.get('refuse') or 5)
time.sleep(at.get('load', 0))
def put(data):
    with lock:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
def say(line):
    put(line.encode() + b'\n')
say('R ' + json.dumps({'ctx': 4096, 'rows': 8, 'slots': 4, 'options': True, 'pictures': True, 'forms': ['plain'], **at.get('info', {})}))
def answer(number, words, plan):
    most, ids, branches = int(words[0]), [int(i) for i in words[6:]], options.get(number, {}).get('branches', 1)
    assert int(words[5]) == len(ids)
    time.sleep(plan.get('wait', 0))
    if plan.get('echo'):
        end = len(ids) - 1 - ids[::-1].index(257)
        start = max(i for i in range(end) if ids[i] == 256)
        reply = [*ids[start + 6:end], 257]
    else:
        reply = plan['reply']
    done = next(n for n in range(len(reply), -1, -1) if ids[len(ids) - n:] == reply[:n])
    sent = 0
    for token in reply[done:]:
        if number in gone or most and sent >= most:
            break
        if life == 1 and at.get('crash') == sent:
            put(f'T@{number} {token} 1{token}'.encode()[:-1] if at.get('torn') else b'')
            os._exit(9)
        for b in range(branches):
            say(f'T@{number}.{b} {token}' if branches > 1 else f'T@{number} {token}')
        sent += 1
        time.sleep(plan.get('pace', 0))
    if 'end' in plan:
        return put(f'E@{number} '.encode() + bytes(plan['end']) + b'\n')
    for b in range(branches):
        say((f'E@{number}.{b} ' if branches > 1 else f'E@{number} ') + json.dumps({'cached_n': 2, 'prompt_ms': 5.0, 'predicted_ms': 7.0, 'predicted_n': sent}))
for raw in sys.stdin.buffer:
    line = raw.decode()
    with open(at['heard'], 'a', encoding='utf-8') as out:
        out.write(line)
    kind, _, rest = line.strip().partition(' ')
    what, _, number = kind.partition('@')
    if what == 'Q':
        break
    if what in ('V', 'H'):
        say('V ' + json.dumps({'n': int(rest.split()[1]), 'held': what == 'H', 'stages': False}))
    if what == 'X':
        gone.add(number)
    if what == 'O':
        options[number] = json.loads(rest)
    if what == 'G':
        plan = at['plans'][min(turn[0], len(at['plans']) - 1)]
        turn[0] += 1
        threading.Thread(target=answer, args=(number, rest.split(), plan), daemon=True).start()
"""
EYES = {
    "qwen": """import sys
print("READY 2048 own", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    _, picture, rows = line.split()
    n = open(picture, "rb").read()[0]
    open(rows, "wb").write(b"x" * n)
    print(f"OK {n} {n // 2} 2 600", flush=True)
""",
    "mistral": """import sys
print("READY 3072 0c:00 0.1 fake", flush=True)
for line in sys.stdin:
    if line.strip() == "Q":
        break
    _, nx, ny, files = line.split(" ", 3)
    picture, rows = files.strip().split("|")
    nx, ny = int(nx), int(ny)
    open(rows, "wb").write(bytes(nx * ny))
    print(f"OK {nx * ny} {nx} {ny} 3500", flush=True)
"""}
DEAF = """import os, time
os.close(0)
print("READY 2048 own", flush=True)
time.sleep(60)
"""


def byte_model(folder):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIAL])
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    (folder / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    return lambda text: tok.encode(text, add_special_tokens=False).ids


def tekken_model(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tekken.json").write_text(json.dumps({
        "config": {"pattern": r"[\s\S]", "default_vocab_size": 296, "default_num_special_tokens": 40, "version": "v15"},
        "special_tokens": [{"rank": i, "token_str": MARKS.get(i, f"<SPECIAL_{i}>")} for i in range(40)],
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode()} for i in range(256)]}), encoding="utf-8")
    ids = {name: i for i, name in MARKS.items()}
    cut = re.compile("(" + "|".join(map(re.escape, ids)) + ")")
    return lambda text: [i for piece in cut.split(text) for i in ([ids[piece]] if piece in ids else [b + 40 for b in piece.encode()])]


TINY = {"qwen": byte_model, "mistral": tekken_model}


def user(text):
    return {"role": "user", "content": text}


def url(data, kind="png"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def image(data):
    return {"type": "image_url", "image_url": {"url": url(data)}}


class Site:
    def __init__(self, folder, command, model="qwen"):
        self.coded = TINY[model](folder / "model")
        self.front = server.Front(folder / "model", command, "toy", folder / "log")
        self.web = server.Server(("127.0.0.1", 0), self.front)
        self.port, self.folder = self.web.server_port, folder
        threading.Thread(target=self.web.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def line(self, timeout=20):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def send(self, how, path, body=None, headers=None):
        line = self.line()
        try:
            line.request(how, path, body if body is None or isinstance(body, bytes) else json.dumps(body), headers or {})
            got = line.getresponse()
            return got.status, got.read().decode()
        finally:
            line.close()

    def ask(self, text="hello", headers=None, **body):
        status, said = self.send("POST", "/v1/chat/completions", {"messages": [user(text)], **body}, headers)
        return status, events(said) if body.get("stream") and status == 200 else json.loads(said)

    def raw(self, data, close=False):
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as line:
            line.sendall(data)
            if close:
                return b""
            out = b""
            while chunk := line.recv(65536):
                out += chunk
            return out

    def open_stream(self, stream=True, **body):
        line = self.line()
        line.request("POST", "/v1/chat/completions", json.dumps({"messages": [user("hello")], "stream": stream, **body}))
        return line

    def heard(self, kind):
        path = self.folder / "heard.txt"
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(kind)] if path.exists() else []

    def notes(self):
        path = self.folder / "log" / "requests.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def free(self):
        return not self.front.engine.open and not self.front.running

    def close(self):
        self.web.shutdown()
        self.web.server_close()
        self.front.engine.stop()
        if self.front.pictures:
            self.front.pictures.stop()


def soon(true, limit=10):
    until = time.monotonic() + limit
    while not (found := true()) and time.monotonic() < until:
        time.sleep(0.02)
    return found


def events(text):
    frames = [frame for frame in text.split("\n\n") if frame]
    assert all(frame.startswith(("data: ", ": ")) for frame in frames)
    return [frame[6:] if frame == "data: [DONE]" else json.loads(frame[6:]) for frame in frames if frame.startswith("data: ")]


def told(parts, index=0):
    deltas = [c["delta"] for part in parts if isinstance(part, dict) for c in part.get("choices", ()) if c["index"] == index]
    return server.Front._message(deltas)


@pytest.fixture
def sites():
    made = []

    def keep(one):
        made.append(one)
        return one

    yield keep
    for one in made:
        one.close()


@pytest.fixture
def fake(tmp_path, sites):
    def make(reply="Hi, café \U0001f600!<|im_end|>", model="qwen", ready=True, plans=None, **how):
        folder = tmp_path / f"fake{len(list(tmp_path.glob('fake*')))}"
        coded = TINY[model](folder / "model")
        plans = [{"reply": coded(reply), **plan} for plan in plans or [{}]]
        for name, value in {"fake.py": FAKE, "fake.json": json.dumps({"plans": plans, "heard": str(folder / "heard.txt"), "lives": str(folder / "lives"), **how})}.items():
            (folder / name).write_text(value, encoding="utf-8")
        one = sites(Site(folder, [sys.executable, "-B", str(folder / "fake.py"), str(folder / "fake.json")], model))
        assert not ready or one.front.engine.up.wait(20)
        return one

    return make


def looking(one, kind, script=None):
    path = one.folder / "eyes.py"
    path.write_text(script or EYES[kind], encoding="utf-8")
    reader = picture_reader.READERS[kind]
    if kind == "qwen":
        reader = type("Reader", (reader,), {"START": SEES, "PATCH": PAD, "STOP": SEEN})
    one.front.pictures = reader([sys.executable, "-B", str(path)], one.folder / "pictures", one.front.engine.room)
    return one


def test_a_stream_says_what_a_whole_answer_says(fake):
    one = fake()
    status, whole = one.ask()
    line = one.open_stream(stream_options={"include_usage": True})
    got = line.getresponse()
    parts = events(got.read().decode())
    line.close()
    assert status == got.status == 200 and got.getheader("Content-Type") == "text/event-stream" and got.getheader("Transfer-Encoding") == "chunked"
    assert parts[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""} and parts[-1] == "[DONE]" and parts.count("[DONE]") == 1
    assert told(parts) == whole["choices"][0]["message"] == {"role": "assistant", "content": "Hi, café \U0001f600!"}
    assert parts[-2]["choices"] == [] and parts[-2]["usage"] == whole["usage"] and whole["usage"]["prompt_tokens_details"] == {"cached_tokens": 2}
    assert len({part["id"] for part in parts[:-1]}) == 1 and all("\ufffd" not in json.dumps(part, ensure_ascii=False) for part in parts[:-1])


def test_a_stream_without_usage_ends_with_its_reason(fake):
    parts = fake().ask(stream=True)[1]
    assert parts[-2]["choices"][0]["finish_reason"] == "stop" and "timings" in parts[-2] and all("usage" not in part for part in parts[:-1])


def test_a_quiet_stream_is_kept_open(fake, monkeypatch):
    monkeypatch.setattr(server, "SILENCE_S", 0.2)
    line = fake(plans=[{"wait": 1.5}]).open_stream()
    text = line.getresponse().read().decode()
    line.close()
    assert text.count("\n\n: ") >= 2 and told(events(text))["content"].startswith("Hi")


def test_several_answers_in_one_stream(fake):
    parts = fake().ask(stream=True, n=3, temperature=1)[1]
    assert [told(parts, i)["content"] for i in range(3)] == ["Hi, café \U0001f600!"] * 3
    assert sorted(c["index"] for part in parts[:-1] for c in part["choices"] if c["finish_reason"]) == [0, 1, 2]


def test_a_stop_text_ends_the_engine_s_work(fake):
    one = fake("one two three four<|im_end|>", plans=[{"pace": 0.02}])
    parts = one.ask(stream=True, stop=["three"])[1]
    assert told(parts)["content"] == "one two " and soon(lambda: one.heard("X@")) and soon(one.free)


@pytest.mark.parametrize("stream", (True, False))
def test_a_reader_who_leaves_frees_the_engine(fake, stream):
    one = fake("word " * 400 + "<|im_end|>", plans=[{"pace": 0.01}])
    line = one.open_stream(stream)
    if stream:
        got = line.getresponse()
        while b'"w"' not in got.readline():
            assert got.fp
        got.close()
    else:
        assert soon(lambda: one.heard("G@"))
    line.close()
    assert soon(lambda: one.heard("X@")) and soon(one.free) and soon(one.notes)[0]["reasons"] == ["left"]
    assert one.heard("X@")[0] == "X@" + one.heard("G@")[0][2:].split()[0] and one.ask(max_tokens=3)[0] == 200


def test_a_reader_who_leaves_before_the_first_word_frees_the_engine(fake):
    one = fake(plans=[{"wait": 3}, {}])
    line = one.open_stream()
    assert soon(lambda: one.heard("G@"))
    line.close()
    assert soon(lambda: one.heard("X@"), 2.5) and soon(one.free) and one.ask()[0] == 200


def test_many_who_leave_at_once_leave_nothing_open(fake):
    one = fake("word " * 400 + "<|im_end|>", plans=[{"pace": 0.01}])
    lines = [one.open_stream(i % 2 == 0) for i in range(12)]
    assert soon(lambda: len(one.heard("G@")) == 12)
    for line in lines:
        line.close()
    assert soon(lambda: len(one.heard("X@")) == 12) and soon(one.free) and soon(lambda: len(one.notes()) == 12)


def test_an_upload_that_breaks_off_reaches_no_engine(fake):
    one = fake()
    body = json.dumps({"messages": [user("hello")]}).encode()
    one.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % (len(body) + 50) + body, close=True)
    time.sleep(0.3)
    assert not one.heard("G@") and one.ask()[0] == 200


PICTURE = bytes([6]) * 30


@pytest.mark.parametrize("part", (
    image(PICTURE), {"type": "image_url", "image_url": url(PICTURE)}, {"type": "input_image", "image_url": url(PICTURE, "jpeg")}, {"type": "image", "image": base64.b64encode(PICTURE).decode()},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(PICTURE).decode()}}), ids=("object", "text", "input_image", "bare", "source"))
def test_every_way_to_send_a_picture(fake, part):
    one = looking(fake(), "qwen")
    status, got = one.ask([{"type": "text", "text": "look "}, part, {"type": "text", "text": " here"}])
    ids = [int(i) for i in one.heard("G@")[0].split()[7:]]
    at = ids.index(SEES)
    assert status == 200 and ids[at:at + 8] == [SEES, *[PAD] * 6, SEEN] and bytes(ids[at + 8:at + 9]) != b"" and got["usage"]["prompt_tokens"] == len(ids)
    _, rows, path = one.heard("M@")[0].split(" ", 2)
    assert rows == "6" and Path(path).read_bytes() == b"x" * 6


def test_several_pictures_keep_their_order_and_are_read_once(fake):
    one = looking(fake(), "qwen")
    talk = [user([image(bytes([4]) * 9), {"type": "text", "text": "and"}, image(bytes([2]) * 9)]), {"role": "assistant", "content": "Yes."}, user([image(bytes([4]) * 9)])]
    status, _ = one.ask(messages=talk)
    ids = [int(i) for i in one.heard("G@")[0].split()[7:]]
    assert status == 200 and [line.split()[1] for line in one.heard("M@")] == ["4", "2", "4"] and ids.count(PAD) == 10
    first, _, third = (line.split(" ", 2)[2] for line in one.heard("M@"))
    assert first == third and len(one.heard("H 1")) == 2 and one.notes()[-1]["pictures"] == 3


def test_a_picture_for_mistral_becomes_patches(fake):
    pytest.importorskip("cv2")
    pillow = pytest.importorskip("PIL.Image")
    out = io.BytesIO()
    pillow.new("RGB", (60, 40), (9, 9, 9)).save(out, "PNG")
    one = looking(fake("Seen.</s>", "mistral"), "mistral")
    parts = one.ask([{"type": "text", "text": "look"}, image(out.getvalue())], stream=True)[1]
    ids = [int(i) for i in one.heard("G@")[0].split()[7:]]
    assert told(parts)["content"] == "Seen." and ids[-9:] == [10, 10, 10, 12, 10, 10, 10, 13, 4] and one.heard("M@")[0].split()[1] == "6"


@pytest.mark.parametrize("part", (
    {"type": "image_url"}, {"type": "image_url", "image_url": {}}, {"type": "image_url", "image_url": 5}, {"type": "image_url", "image_url": {"url": "data:image/png"}},
    {"type": "image_url", "image_url": {"url": "not base64!"}}, {"type": "image", "source": 7}), ids=range(6))
def test_a_picture_that_cannot_be_read_is_refused(fake, part):
    one = looking(fake(), "qwen")
    status, got = one.ask([part])
    assert status == 400 and got["error"]["type"] == "invalid_request_error" and "picture" in got["error"]["message"] and not one.heard("G@") and one.ask()[0] == 200


def test_a_reader_that_stopped_listening_is_an_answer_and_starts_again(fake):
    one = looking(fake(), "qwen", DEAF)
    status, got = one.ask([image(PICTURE)])
    assert status >= 400 and "picture reader failed" in got["error"]["message"] and not one.front.pictures.running() and one.notes()[-1]["reasons"] != ["left"]
    (one.folder / "eyes.py").write_text(EYES["qwen"], encoding="utf-8")
    assert one.ask([image(PICTURE)])[0] == 200


def test_a_reader_that_is_not_there_is_an_answer(fake):
    one = looking(fake(), "qwen")
    one.front.pictures.command = [str(one.folder / "no-such-program.exe")]
    status, got = one.ask([image(PICTURE)])
    assert status == 500 and got["error"]["type"] == "server_error" and one.heard("H 0") and one.heard("V 0") and one.ask()[0] == 200


def test_pictures_need_a_reader_and_an_engine_that_sees(fake):
    blind = looking(fake(info={"pictures": False}), "qwen")
    for one in (fake(), blind):
        status, got = one.ask([image(PICTURE)])
        assert status == 400 and "text only" in got["error"]["message"]


ENDS = {
    "a windows path": (br'{"error":"engine","message":"cannot write C:\Local\new\x"}', "engine", r"cannot write C:\Local\new\x"),
    "a quote": (b'{"error":"engine","message":"the "far" card"}', "engine", 'the "far" card'),
    "a line break": (b'{"error":"engine","message":"first\nsecond"}', "engine", "first"),
    "another code page": (b'{"error":"engine","message":"caf\xe9"}', "engine", "caf\ufffd")}


@pytest.mark.parametrize("stream", (True, False))
@pytest.mark.parametrize("name", ENDS)
def test_an_error_that_is_not_json_still_ends_the_request(fake, name, stream):
    line, _, says = ENDS[name]
    one = fake(plans=[{"reply": [], "end": [*line]}, {}])
    status, got = one.ask(stream=stream)
    assert status == 500 and got["error"]["message"] == says and got["error"]["type"] == "server_error" and one.ask()[0] == 200 and soon(one.free)


def test_numbers_that_are_not_json_still_end_the_request(fake):
    one = fake(plans=[{"end": [*b'{"cached_n":3,"prompt_ms":-nan(ind),"predicted_n":4}']}])
    status, got = one.ask()
    assert status == 200 and got["choices"][0]["message"]["content"].startswith("Hi") and soon(one.free)


def test_an_error_in_the_middle_of_a_stream_is_told_in_it(fake):
    one = fake(plans=[{"end": [*b'{"error":"cards","message":"the cards failed"}'], "reply": [72, 105]}])
    line = one.open_stream()
    text = line.getresponse().read().decode()
    line.close()
    parts = events(text)
    assert told(parts)["content"] and parts[-1]["error"]["message"] == "the cards failed" and "[DONE]" not in parts and soon(one.free)


@pytest.mark.parametrize("torn", (True, False))
@pytest.mark.parametrize("stream", (True, False))
def test_a_crash_goes_on_where_it_stopped(fake, stream, torn):
    one = fake("one two three four<|im_end|>", crash=6, torn=torn)
    status, got = one.ask(stream=stream)
    message = told(got) if stream else got["choices"][0]["message"]
    first, second = (line.split()[7:] for line in one.heard("G@"))
    assert status == 200 and message["content"] == "one two three four" and second[:len(first)] == first and one.front.engine.restarts == 1


def test_a_crash_with_many_at_once_loses_nobody(fake):
    one = fake(plans=[{"echo": True, "pace": 0.002}], crash=20)
    texts = [f"client {i} says " + chr(97 + i) * 30 for i in range(8)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda text: one.ask(text), texts))
    assert [answer["choices"][0]["message"]["content"] for _, answer in got] == texts and one.front.engine.restarts == 1 and soon(one.free)


def test_an_engine_that_does_not_come_back_is_an_answer(fake):
    one = fake("one two three<|im_end|>", crash=4, dies=True)
    status, got = one.ask()
    assert status == 500 and got["error"]["type"] == "server_error" and one.front.engine.over.wait(5) and one.send("GET", "/health")[0] == 503


def test_an_engine_whose_program_is_gone_is_an_answer(fake):
    one = fake("one two three<|im_end|>", crash=4, plans=[{"pace": 0.05}])
    one.front.engine.command = [str(one.folder / "no-such-engine.exe")]
    status, got = one.ask()
    assert status == 500 and "did not come back" in got["error"]["message"] and one.front.engine.over.wait(5) and one.front.engine.code == 3


def test_a_request_lost_while_it_was_sent_is_sent_once():
    class Lost:
        AGAIN, state, stops, info, ids = 3, "ready", [257], {"options": True}, iter(range(1, 99))
        up, lock, open, said = threading.Event(), threading.Lock(), {}, []

        def say(self, lines, entries=None):
            if not entries:
                return True
            self.said.append(lines)
            if len(self.said) == 1:
                for heard, _ in entries.values():
                    heard.put(None)
                return False
            self.open.update(entries)
            return True

    engine = Lost()
    engine.up.set()
    run = server.Run(engine, server.Job(server.Prompt(2, "1 2", [], ""), 9, 0.0, 1.0, 0, 1))
    seen = []
    for event in run:
        if event is None and len(engine.said) > 1 and engine.open:
            for number, (heard, _) in list(engine.open.items()):
                heard.put((0, [70 + number], {}))
        elif event:
            seen.append(event)
    assert len(engine.said) == 2 and len(seen) == 1


CALLS = {
    "a comma too many": '{"path": "a",}', "never closed": '{"path": "a"', "a line break inside": '{"path": "a\nb"}', "closed twice": '{"path": "a"}}', "no value": '{"path":', "not an object": "just words"}


@pytest.mark.parametrize("name", CALLS)
def test_a_call_with_broken_json_arrives_as_json(fake, name):
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    one = fake("[TOOL_CALLS]read[ARGS]" + CALLS[name] + "</s>", "mistral")
    whole = one.ask(tools=tools)[1]["choices"][0]
    parts = one.ask(tools=tools, stream=True)[1]
    for call in (whole["message"]["tool_calls"][0], told(parts)["tool_calls"][0]):
        assert call["function"]["name"] == "read" and isinstance(json.loads(call["function"]["arguments"]), dict)
    assert whole["finish_reason"] == "tool_calls"


def test_a_qwen_call_with_broken_json_is_shown_as_text(fake):
    got = fake('<tool_call>\n{"name": "read", "arguments": {\n</tool_call><|im_end|>').ask()[1]["choices"][0]
    assert got["finish_reason"] == "stop" and '"read"' in got["message"]["content"]


REFUSED = {
    "no messages": {"messages": []}, "messages as text": {"messages": "x"}, "a message as text": {"messages": ["x"]}, "no role": {"messages": [{"content": "x"}]},
    "a part as text": {"messages": [user(["x"])]}, "a sound": {"messages": [user([{"type": "input_audio"}])]}, "hot": {"temperature": 9}, "no number": {"temperature": "warm"}, "nan": {"temperature": float("nan")},
    "too many answers": {"n": 1000}, "logprobs": {"logprobs": True}, "template options as text": {"chat_template_kwargs": "x"}, "stream options as text": {"stream_options": "x"},
    "tools as text": {"tools": "x"}, "a tool as text": {"tools": ["x"]}, "a tool without fields": {"tools": [{"type": "function", "function": "x"}]},
    "a tool's fields as text": {"tools": [{"type": "function", "function": {"name": "a", "parameters": "x"}}]}, "stop as a number": {"stop": 5}, "effort as a list": {"reasoning_effort": ["high"]},
    "a call without a function": {"messages": [user("x"), {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}, user("y")]},
    "calls as text": {"messages": [user("x"), {"role": "assistant", "content": None, "tool_calls": "x"}, user("y")]}}


@pytest.mark.parametrize("name", REFUSED)
def test_a_request_of_the_wrong_shape_is_refused(fake, name):
    one = fake()
    status, got = one.ask(**REFUSED[name])
    assert status == 400 and got["error"]["type"] == "invalid_request_error" and got["error"]["message"] and not one.heard("G@")


def test_a_request_too_long_has_its_own_code(fake):
    status, got = fake().ask("x" * 5000)
    assert status == 400 and got["error"]["code"] == "context_length_exceeded"


def test_codes_of_what_is_not_a_chat(fake):
    one = fake()
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
    assert one.send("POST", "/v1/chat/completions", b"{nope")[0] == 400 and one.send("POST", "/v1/chat/completions", b"[1]")[0] == 400 and one.send("POST", "/v1/chat/completions", b"\xff\xfe{")[0] == 400
    assert one.send("POST", "/v1/chat/completions", b"[" * 200000)[0] == 400 and one.send("POST", "/v1/none", {})[0] == 404 and one.send("GET", "/none")[0] == 404
    assert one.raw(head + b"Content-Length: 999999999999\r\n\r\n").startswith(b"HTTP/1.1 413")
    for length in (b"Content-Length: -1", b"Content-Length: many", b"Transfer-Encoding: chunked"):
        assert one.raw(head + length + b"\r\n\r\n5\r\nhello\r\n0\r\n\r\n").startswith(b"HTTP/1.1 411")
    assert one.send("GET", "/health")[0] == one.send("GET", "/v1/models")[0] == one.send("GET", "/metrics")[0] == 200


class Started:
    def __init__(self, seen, command, stops=(), log=None):
        self.seen, self.stops = seen, stops
        seen.append("engine")

    def stop(self):
        self.seen.append("stopped")


def test_the_engine_loads_while_the_tokenizer_is_read(monkeypatch, tmp_path):
    seen, whole = [], server.opened
    byte_model(tmp_path)
    monkeypatch.setattr(server, "Engine", lambda *a, **k: Started(seen, *a, **k))
    monkeypatch.setattr(server, "opened", lambda folder: seen.append("tokenizer") or whole(folder))
    front = server.Front(tmp_path, ["none"])
    assert seen == ["engine", "tokenizer"]
    assert front.engine.stops == sorted(i for i, name in front.marks.items() if name == "end") != []


def test_a_tokenizer_that_cannot_be_read_ends_the_engine(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(server, "Engine", lambda *a, **k: Started(seen, *a, **k))
    with pytest.raises(Exception):
        server.Front(tmp_path / "nothing", ["none"])
    assert seen == ["engine", "stopped"]


def test_a_model_that_is_loading_says_so(fake):
    one = fake(load=1.5, ready=False)
    status, got = one.ask()
    assert status == 503 and got["error"]["type"] == "unavailable_error" and one.send("GET", "/health")[0] == 503 and one.front.engine.up.wait(20) and one.ask()[0] == 200


@pytest.mark.parametrize("message, status, code", (
    ("no room for this chat beside the other", 503, 503), ("prompt is longer than the context", 400, "context_length_exceeded")))
def test_a_full_card_is_not_a_chat_that_is_too_long(fake, message, status, code):
    one = fake(plans=[{"reply": [], "end": [*json.dumps({"error": "context", "message": message}).encode()]}])
    got = one.ask()
    assert got[0] == status and got[1]["error"]["code"] == code and got[1]["error"]["message"] == message


def test_odd_requests_are_answered_or_refused_and_never_break_the_server(fake):
    one, dice = fake(), random.Random(5)
    odd = [None, True, 0, -1, 1.5, "", "x", [], ["x"], {}, {"a": 1}, [[]], [{}], "\ud800", "\u2063picture-7\u2063"]
    base = {
        "messages": [{"role": "system", "content": "s"}, user([{"type": "text", "text": "a"}]), {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": "1", "content": "r"}, user("b")],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}],
        "stop": ["z"], "temperature": 1, "top_p": 1, "top_k": 1, "min_p": 0, "seed": 1, "n": 1, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": True}, "response_format": {"type": "text"},
        "tool_choice": "auto", "max_tokens": 4, "prompt_cache_key": "k", "reasoning_effort": "low", "parallel_tool_calls": True}

    def places(value, path=()):
        yield path
        for key, inner in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
            yield from places(inner, (*path, key))

    spots, broke = [path for path in places(base) if path], []
    for _ in range(400):
        body = json.loads(json.dumps(base))
        path, value = dice.choice(spots), dice.choice(odd)
        at = body
        for key in path[:-1]:
            at = at[key]
        at[path[-1]] = value
        status, text = one.send("POST", "/v1/chat/completions", body)
        if status not in (200, 400) or status == 200 and "choices" not in json.loads(text):
            broke.append((path, value, status, text[:120]))
    assert not broke and soon(one.free) and one.front.engine.restarts == 0


def test_many_at_once_get_their_own_answers(fake):
    one = fake(plans=[{"echo": True, "pace": 0.001}])

    def client(i):
        text = f"client {i}: " + "".join(random.Random(i).choices("abcdefghij é\U0001f600", k=40)).strip()
        status, got = one.ask(text, stream=i % 2 == 0)
        return status == 200 and (told(got) if i % 2 == 0 else got["choices"][0]["message"])["content"] == text

    with concurrent.futures.ThreadPoolExecutor(24) as pool:
        assert all(pool.map(client, range(72)))
    assert soon(one.free) and one.front.totals["requests", "stop"] == 72 and len(one.notes()) == 72


def test_the_first_requests_share_one_set_of_prompts(fake):
    one, made = fake("Hi.</s>", "mistral"), []
    reads = one.front.reads

    def slow(*given):
        time.sleep(0.1)
        made.append(reads(*given))
        return made[-1]

    one.front.reads = slow
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        assert {status for status, _ in pool.map(lambda _: one.ask(), range(8))} == {200} and len(made) == 1


@pytest.mark.parametrize("stream", (True, False))
def test_half_an_emoji_is_no_reason_to_fail(fake, stream):
    one = fake()
    status, got = one.ask("cut \ud83d", stream=stream, model="m\ud83d")
    assert status == 200 and (told(got) if stream else got["choices"][0]["message"])["content"].startswith("Hi")


def test_a_session_s_name_cannot_disturb_the_engine_s_options(fake):
    one = fake()
    name = 'a"\n],"stops":[1],"min_p":0.9 \u2028 é'
    assert one.ask(prompt_cache_key=name)[0] == 200 and one.ask(headers={"x-session-id": "s-7"})[0] == 200
    first, second = (json.loads(line.partition(" ")[2]) for line in one.heard("O@"))
    assert first["chat"] == name and END in first["stops"] and second["chat"] == "s-7" and len(one.heard("")) == 4


chats = pytest.mark.skipif(not (ENGINE.exists() and MOCK.exists()), reason="the multi-chat engine and its mock card are not here")


@pytest.fixture(params=("qwen", "mistral"))
def kind(request, monkeypatch):
    if request.param == "mistral":
        monkeypatch.setenv("MOCK_GLOBAL_LAYERS", "8")
    return request.param


def engine(*more):
    return [str(ENGINE), "--backend", "hip", "--hip-dll", str(MOCK), "--hub-pack", str(MOCK), "--twin-pack", str(MOCK), "--model-dir", str(MOCK.parent), "--ctx", "16384", *map(str, more)]


@pytest.fixture
def live(tmp_path, sites, kind):
    def make(*more, wait=True):
        folder = tmp_path / f"live{len(list(tmp_path.glob('live*')))}"
        one = sites(Site(folder, engine(*more), kind))
        assert not wait or one.front.engine.up.wait(20)
        return one

    return make


def story(seed, count=2500):
    return "".join(random.Random(seed).choices("abcdefgh ", k=count)) + "."


def say(one, talk, **more):
    status, got = one.ask(messages=talk, temperature=0, **{"max_tokens": 24, **more})
    assert status == 200, got
    return got["usage"]["prompt_tokens_details"]["cached_tokens"], got["usage"]["prompt_tokens"], got["choices"][0]["message"]


@chats
def test_a_chat_is_taken_up_again_after_another(live):
    one = live(*server.chat_flags([], chats=4, marks=12))
    a, b = [user(story(1))], [user(story(2))]
    cold, count, answer = say(one, a)
    assert cold == 0 and say(one, b)[0] < 64
    kept, longer, _ = say(one, [*a, {"role": "assistant", "content": answer["content"] or "x"}, user("and then?")])
    assert count - 40 <= kept < longer and say(one, [*b, {"role": "assistant", "content": "x"}, user("more")])[0] >= 2400


@chats
def test_one_seat_alone_keeps_one_chat(live):
    one = live("--slots", 1)
    a = [user(story(1))]
    say(one, a)
    say(one, [user(story(2))])
    assert say(one, [*a, {"role": "assistant", "content": "x"}, user("y")])[0] < 64


@chats
def test_the_chats_flag_alone_would_keep_nothing(live):
    a, more = [user(story(1))], [{"role": "assistant", "content": "x"}, user("y")]
    kept = []
    for flags in (["--chats", 4], server.chat_flags([], chats=4)):
        one = live(*flags)
        say(one, a)
        say(one, [user(story(2))])
        kept.append(say(one, [*a, *more])[0])
    assert kept[0] < 64 and kept[1] >= 2400


@chats
def test_a_shared_opening_serves_every_chat(live, tmp_path):
    one = live(*server.chat_flags([], chats=6, openings=tmp_path / "kept", openings_gb=2))
    system = {"role": "system", "content": story(9, 4000)}
    kept = [say(one, [system, user(story(i, 300))])[0] for i in range(4)]
    assert kept[0] == 0 and min(kept[1:]) > 3500


@chats
def test_a_chat_comes_back_after_a_restart_of_the_server(live, tmp_path):
    flags = server.chat_flags([], chats=4, openings=tmp_path / "kept", openings_gb=2)
    a = [user(story(1, 3000))]
    first = live(*flags)
    _, count, answer = say(first, a)
    first.front.engine.stop()
    assert first.front.engine.over.wait(5) and first.front.engine.code == 0 and list((tmp_path / "kept").glob("chat-*.ids"))
    talk = [*a, {"role": "assistant", "content": "x"}, user("and then?")]
    kept, _, said = say(live(*flags), talk)
    assert kept >= count - 40 and said == say(live("--slots", 1), talk)[2]


@chats
def test_a_chat_survives_a_crash_of_the_engine(live, tmp_path):
    one = live(*server.chat_flags([], chats=4, openings=tmp_path / "kept"), "--openings-after", 100)
    a = [user(story(1, 3000))]
    say(one, a)
    assert soon(lambda: list((tmp_path / "kept").glob("chat-*.ids")))
    one.front.engine.child.kill()
    assert soon(lambda: one.front.engine.restarts == 1 and one.front.engine.state == "ready")
    assert say(one, [*a, {"role": "assistant", "content": "x"}, user("y")])[0] >= 2900


@chats
def test_a_reader_who_leaves_does_not_spoil_the_chat(live):
    one = live(*server.chat_flags([], chats=3))
    a = [user(story(1))]
    line = one.open_stream(messages=a, temperature=0, max_tokens=4000)
    got = line.getresponse()
    got.readline()
    got.close()
    line.close()
    assert soon(one.free)
    talk = [*a, {"role": "assistant", "content": "x"}, user("y")]
    say(one, [user(story(2))])
    kept, _, said = say(one, talk)
    assert kept >= 2400 and said == say(live("--slots", 1), talk)[2]


@chats
def test_many_clients_and_few_seats_get_the_right_words(live, tmp_path):
    one, truth = live(*server.chat_flags([], chats=3, openings=tmp_path / "kept", openings_gb=8)), live("--slots", 1)

    def client(i):
        talk, out = [user(story(20 + i, 2600 + 200 * i))], []
        for turn in range(4):
            status, got = one.ask(messages=talk, temperature=0, max_tokens=24, prompt_cache_key=f"client {i}")
            assert status == 200
            said, counted = got["choices"][0]["message"], "kv_bytes" in got["timings"]
            out.append(([*talk], said, got["timings"]["cache_n"] if turn and counted else None))
            talk += [{"role": "assistant", "content": said["content"] or "x"}, user(f"turn {turn} of {i}")]
        return out

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        turns = [turn for turns in pool.map(client, range(5)) for turn in turns]
    kept = [n for *_, n in turns if n is not None]
    assert all(say(truth, talk)[2] == said for talk, said, _ in turns) and len(kept) >= 10 and min(kept) >= 2600 and soon(one.free)


@chats
def test_mistral_s_own_words_go_back_id_for_id(live, kind):
    if kind != "mistral":
        pytest.skip("Qwen's template writes its answers from text")
    one = live(*server.chat_flags([], chats=4))
    best = 0
    for seed in range(12):
        a = [user(story(seed))]
        _, count, answer = say(one, a, max_tokens=600)
        if answer.get("tool_calls") or not (answer["content"] or "").strip():
            continue
        say(one, [user(story(100 + seed))])
        kept, _, _ = say(one, [*a, {"role": "assistant", "content": answer["content"]}, user("y")])
        best = max(best, kept - count)
    assert best > 0


@chats
def test_the_whole_program_takes_the_chat_flags(tmp_path, kind):
    byte = TINY[kind](tmp_path / "model")
    assert byte("x")
    a = [user(story(1, 3000))]
    kept = []
    for life in range(2):
        stop = tmp_path / f"stop{life}"
        job = subprocess.Popen(
            [sys.executable, "-B", str(EXEC / "server.py"), "--model-dir", str(tmp_path / "model"), "--engine", " ".join(f'"{word}"' for word in engine()), "--port", "0", "--log", str(tmp_path / "log"),
             "--chats", "4", "--marks", "12", "--openings", str(tmp_path / "kept chats"), "--openings-gb", "2"], stdout=subprocess.PIPE, text=True, env={**os.environ, "FORGE_STOP_FILE": str(stop)})
        try:
            port = int(re.search(r":(\d+)$", job.stdout.readline().strip())[1])
            one = Site.__new__(Site)
            one.port = port
            assert soon(lambda: one.send("GET", "/health")[0] == 200, 20)
            kept.append(say(one, a if not life else [*a, {"role": "assistant", "content": "x"}, user("y")])[0])
            stop.write_text("x")
            assert job.wait(30) == 0
        finally:
            job.kill()
            job.stdout.close()
    assert kept[0] == 0 and kept[1] >= 2900 and list((tmp_path / "kept chats").glob("chat-*.ids"))


SVE = """import struct, sys
print("READY 2048 own", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    _, picture, rows = line.split()
    n, shade = open(picture, "rb").read()[:2]
    open(rows, "wb").write(struct.pack("<5i", 0x31455653, n, n // 2, 2, 2048) + struct.pack("<f", shade) * (n * 2048))
    print(f"OK {n} {n // 2} 2 600", flush=True)
"""


@chats
def test_a_chat_with_a_picture_is_taken_up_again_and_not_mixed_up(tmp_path, sites):
    one = sites(Site(tmp_path / "seeing", [str(ENGINE), "--ctx", "8192", "--rows", "16", "--window", "2048", "--ring", "2176", "--vocab", "248320", *server.chat_flags([], chats=4)]))
    assert one.front.engine.up.wait(20)
    (tmp_path / "eyes.py").write_text(SVE, encoding="utf-8")
    one.front.pictures = picture_reader.READERS["qwen"]([sys.executable, "-B", str(tmp_path / "eyes.py")], tmp_path / "pictures", one.front.engine.room)

    def talk(shade, *more):
        return [user([{"type": "text", "text": story(1, 300)}, image(bytes([60, shade])), {"type": "text", "text": story(2, 300)}]), *more]

    cold, count, _ = say(one, talk(1), max_tokens=4)
    assert cold == 0 and count > 660 and say(one, [user(story(3, 700))], max_tokens=4)[0] < 64
    assert say(one, talk(1, {"role": "assistant", "content": "x"}, user("y")), max_tokens=4)[0] >= count - 40
    assert say(one, talk(2), max_tokens=4)[0] < 330


@pytest.mark.parametrize("command, asked, flags", (
    ([], {}, []), ([], {"chats": 4}, ["--slots", "1", "--chats", "4"]), (["e", "--slots", "2"], {"chats": 4}, ["--chats", "4"]), ([], {"slots": 3, "chats": 8}, ["--slots", "3", "--chats", "8"]),
    ([], {"marks": 0}, ["--marks", "0"]), ([], {"openings": "D:/a b", "openings_gb": 32}, ["--slots", "1", "--openings", "D:/a b", "--openings-gb", "32"])))
def test_the_chat_flags(command, asked, flags):
    assert server.chat_flags(command, **asked) == flags


def tool(name, **fields):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {k: v if isinstance(v, dict) else {"type": v} for k, v in fields.items()}}}}


TOOLS = [tool("read", path="string", offset="integer"), tool("write", path="string", content="string"), tool("edit", path="string"), tool("now"), tool("cua-driver_computer", view="number"),
         tool("find", limit="integer", exact="boolean", words="array", where="string")]
CUTS = pytest.mark.parametrize("cut", (None, 1, 2, 7))


@pytest.fixture(scope="module")
def heads(tmp_path_factory):
    out = {}
    for name in TINY:
        folder = tmp_path_factory.mktemp(name)
        coded = TINY[name](folder)
        out[name] = server.opened(folder)[0], coded
    return out


def heard_as(heads, kind, text, tools=TOOLS, cut=None, **more):
    tok, coded = heads["mistral" if kind is server.MistralReply else "qwen"]
    reply, ids, deltas, dice = kind(tok, kind.marks(tok), tools, **more), coded(text), [], random.Random(cut)
    while ids and not reply.why:
        n = len(ids) if cut is None else dice.randint(1, cut)
        deltas, ids = deltas + reply.feed(ids[:n]), ids[n:]
    last, why = reply.finish()
    message = server.Front._message(deltas + last)
    return message["content"] or "", [(c["function"]["name"], c["function"]["arguments"]) for c in message.get("tool_calls", ())], why, reply


def mistral(heads, text, **more):
    return heard_as(heads, server.MistralReply, text, **more)


def qwen(heads, text, **more):
    content, calls, why, _ = heard_as(heads, server.TagReply, text, **more)
    return content, [(name, json.loads(given)) for name, given in calls], why


READ = '[TOOL_CALLS]read[ARGS]{"path": "a"}'


def recalled(heads, reply, change, before="q", again="q"):
    tok, coded = heads["mistral"]
    prompts = server.ListedPrompts(importlib.import_module("mistral_chat").MistralTemplate(tok), tok)
    first, ids = prompts([user(before)], TOOLS, {}), coded(reply + "</s>")
    parsed = server.MistralReply(tok, server.MistralReply.marks(tok), TOOLS)
    message = server.Front._message(parsed.feed(ids) + parsed.finish()[0])
    assert parsed.whole
    prompts.remember(first, ids, message)
    message = json.loads(json.dumps(message))
    change(message)
    after = [{"role": "tool", "tool_call_id": call["id"], "content": "x"} for call in message.get("tool_calls", ())] or [user("r")]
    line = prompts([user(again), message, *after], TOOLS, {}).line
    fresh = server.ListedPrompts(prompts.template, tok)([user(again), message, *after], TOOLS, {}).line
    kept = " ".join(map(str, ids)) in line
    assert kept or line == fresh
    return kept


def without_thought(message):
    message.pop("reasoning_content", None)


def with_call(**change):
    def make(message):
        without_thought(message)
        message["tool_calls"][0]["function"].update(change)
    return make


@pytest.mark.parametrize("change, kept", (
    (without_thought, True), (lambda message: None, True), (with_call(arguments='{"offset":3,"path":"a"}'), True), (with_call(arguments={"path": "a", "offset": 3}), True),
    (with_call(arguments='{"path": "b", "offset": 3}'), False), (with_call(arguments='{"path": "a", "offset": "3"}'), False), (with_call(arguments='{"path": '), False), (with_call(name="edit"), False),
    (lambda message: message.update(reasoning_content="changed"), False), (lambda message: message.update(content="changed"), False), (lambda message: message["tool_calls"][0].update(id="other"), False),
    (lambda message: message["tool_calls"].reverse(), False), (lambda message: message["tool_calls"].pop(), False)),
    ids=("no thought", "as it was", "other spaces and order", "an object", "other arguments", "another type", "broken arguments", "another name", "another thought", "other words", "another id", "another order", "one call less"))
def test_a_kept_call_goes_back_only_as_it_was(heads, change, kept):
    assert recalled(heads, '[THINK]original[/THINK]I look.[TOOL_CALLS]read[ARGS]{"path":"a",  "offset":3}[TOOL_CALLS]now[ARGS]{ }', change) == kept


@pytest.mark.parametrize("reply", ('[TOOL_CALLS]read[ARGS]{"path":"a"}', "[THINK]original[/THINK]" + READ, "[THINK]original[/THINK]Done."))
def test_a_kept_reply_belongs_to_the_chat_before_it(heads, reply):
    assert recalled(heads, reply, without_thought) and not recalled(heads, reply, without_thought, again="other")


@pytest.mark.parametrize("change, kept", (
    (without_thought, True), (lambda message: message.update(reasoning_content="original"), True), (lambda message: message.update(reasoning_content="changed"), False),
    (lambda message: message.update(content=[{"type": "thinking", "thinking": "changed"}, {"type": "text", "text": "Done."}]) or without_thought(message), False)))
def test_an_edited_thought_is_not_replaced_by_the_old_one(heads, change, kept):
    assert recalled(heads, "[THINK]original[/THINK]Done.", change) == kept


def test_an_edited_call_reaches_the_engine_as_edited(fake):
    one = fake("[THINK]secret[/THINK]" + READ + "</s>", "mistral")
    message = one.ask(tools=TOOLS)[1]["choices"][0]["message"]
    del message["reasoning_content"]
    call, given = message["tool_calls"][0], []
    for text, path in (("hello", "a"), ("hello", "b"), ("other", "a")):
        call["function"]["arguments"] = json.dumps({"path": path})
        one.ask(messages=[user(text), message, {"role": "tool", "tool_call_id": call["id"], "content": "x"}], tools=TOOLS)
        given.append(bytes(int(i) - 40 for i in one.heard("G@")[-1].split()[7:] if int(i) >= 40).decode())
    assert [("secret" in text, '{"path": "b"}' in text) for text in given] == [(True, False), (False, True), (False, False)]


BAD = ('{"offset":1e', '{"offset":1e}', '{"offset":tru', '{"offset":tru}', '{"offset":}', '{"offset":-}', '{"offset":01}', '{"offset":NaN}', '{"offset":-Infinity', '{"offset":1 2}', '{"offset":True}', '{path: "a"}',
       '{"path" "a"}', '{"path": "a" "b"}', '{"path": "a"; "offset": 3}', '{"a": [1, nul]}', '{"offset":1e, "path": "a"}')


@CUTS
@pytest.mark.parametrize("given", BAD)
@pytest.mark.parametrize("mark", ("[ARGS]", ""))
def test_arguments_that_are_not_json_are_a_failure(heads, given, cut, mark):
    _, _, why, reply = mistral(heads, f"[TOOL_CALLS]read{mark}{given}</s>", cut=cut)
    assert why == "error" and "not JSON" in reply.fault and not reply.whole and not reply.idle


@CUTS
def test_a_broken_call_before_another_is_a_failure(heads, cut):
    assert mistral(heads, '[TOOL_CALLS]read[ARGS]{"offset":1e' + READ + "</s>", cut=cut)[2] == "error"
    assert mistral(heads, READ + '[TOOL_CALLS]read[ARGS]{"offset":}</s>', cut=cut)[2] == "error"


@CUTS
@pytest.mark.parametrize("given, meant", (
    ('{"offset":123}', {"offset": 123}), ('{"offset":123', {"offset": 123}), ('{"offset":-1.5e+3 }', {"offset": -1500.0}), ('{"exact":false}', {"exact": False}), ('{"exact":true', {"exact": True}),
    ('{"offset":null,}', {"offset": None}), ('{"words":[1,2,', {"words": [1, 2]}), ('{"offset":', {"offset": None}), ('{"path":"ok"}', {"path": "ok"}), ("NaN", {"input": "NaN"}), ("[1, NaN]", {"input": "[1, NaN]"})))
def test_good_and_mendable_arguments_still_pass(heads, given, meant, cut):
    _, calls, why, reply = mistral(heads, f"[TOOL_CALLS]read[ARGS]{given}</s>", cut=cut)
    assert [(name, json.loads(text)) for name, text in calls] == [("read", meant)] and why == "tool_calls" and reply.whole and not reply.fault


def test_whatever_the_arguments_a_finished_call_is_json(heads):
    dice, seen = random.Random(3), set()
    for _ in range(1500):
        text = list('{"path": "a\\n", "offset": -12.5e3, "words": [true, null, {"a": 1}]}')
        for _ in range(dice.randrange(4)):
            at = dice.randrange(len(text))
            text[at:at + dice.randrange(3)] = dice.choice(['', '"', '}', ']', '{', ',', ':', 'e', '1', ' ', '\\', 'NaN'])
        given = "".join(text)
        _, calls, why, reply = mistral(heads, f"[TOOL_CALLS]read[ARGS]{given}</s>", cut=dice.choice((None, 3)))
        seen.add(why)
        assert why == "error" and reply.fault and not reply.whole or why == "tool_calls" and server.strictly(calls[0][1]) and isinstance(json.loads(calls[0][1]), dict), given
    assert seen == {"error", "tool_calls"}


@CUTS
@pytest.mark.parametrize("given", ('{"offset":1e', '{"offset":tru', '{"offset": 1, 2', '{"path": "a'))
def test_arguments_cut_by_the_token_limit_stay_as_they_are(heads, given, cut):
    assert mistral(heads, f"[TOOL_CALLS]read[ARGS]{given}", cut=cut)[1:3] == ([("read", given)], "length")


@pytest.mark.parametrize("stream", (True, False))
@pytest.mark.parametrize("given", ('{"offset":1e', '{"offset":}'))
def test_a_broken_call_is_an_error_to_the_client(fake, stream, given):
    one = fake(f"[TOOL_CALLS]read[ARGS]{given}</s>", "mistral")
    status, got = one.ask(tools=TOOLS, stream=stream)
    error = got[-1]["error"] if stream else got["error"]
    assert status == (200 if stream else 500) and error["code"] == "invalid_tool_call" and error["type"] == "server_error"
    assert not stream or "[DONE]" not in got and not [c for part in got[:-1] for c in part["choices"] if c["finish_reason"]]
    assert not one.front.prompts.said and one.notes()[-1]["reasons"] == ["error"] and soon(one.free)


@CUTS
@pytest.mark.parametrize("text, stops, content", (
    ("a\n\n" + READ, ("\n\n",), "a"), ("a\n\nb" + READ, ("\n\n",), "a"), ("a\n\n", ("\n\n",), "a"), ("a \n" + READ, ("\n",), "a "), ("a\n\n[THINK]t[/THINK]b" + READ, ("\n\n",), "a"),
    ("a\n[THINK]t[/THINK]\nb" + READ, ("\n\n",), "a"), ("[THINK]t\n\nt[/THINK]a  " + READ, ("\n\n", "  "), "a")))
def test_a_stop_of_blanks_before_a_mark_stops(heads, text, stops, content, cut):
    assert mistral(heads, text + "</s>", stops=stops, cut=cut)[:3] == (content, [], "stop")


@CUTS
@pytest.mark.parametrize("text, stops, content", (("a\n" + READ, ("\n\n",), "a"), ("all of i" + READ, (" it",), "all of i"), ("  a b \n" + READ, ("\nb",), "a b"), ("a" + READ, (" [TOOL",), "a")))
def test_a_stop_that_is_not_there_changes_nothing(heads, text, stops, content, cut):
    assert mistral(heads, text + "</s>", stops=stops, cut=cut)[:3] == mistral(heads, text + "</s>", cut=cut)[:3] == (content, [("read", '{"path": "a"}')], "tool_calls")


@CUTS
@pytest.mark.parametrize("text", ("Hi.\n</s>", " Hi. \n", "\n\nHi.[THINK]t[/THINK]\n you \n</s>"))
def test_blanks_are_trimmed_with_and_without_stops(heads, text, cut):
    assert mistral(heads, text, stops=("not there",), cut=cut)[:3] == mistral(heads, text, cut=cut)[:3]


def test_a_blank_before_a_thought_does_not_end_the_turn(heads):
    assert mistral(heads, "\n[THINK]Hm.</s>", stops=("\n\n",))[3].idle


@pytest.mark.parametrize("stream", (True, False))
def test_a_stop_of_blanks_makes_no_call(fake, stream):
    status, got = fake("a\n\n" + READ + "</s>", "mistral").ask(tools=TOOLS, stop=["\n\n"], stream=stream)
    message = told(got) if stream else got["choices"][0]["message"]
    assert status == 200 and message == {"role": "assistant", "content": "a"} and (got[-2] if stream else got)["choices"][0]["finish_reason"] == "stop"


@CUTS
@pytest.mark.parametrize("content", ("Example <function=read> in text", "<function=read>\n<parameter=path>\nx\n</parameter>\n</function>"))
def test_marks_inside_json_are_text(heads, content, cut):
    given = {"path": "file", "content": content}
    assert qwen(heads, "<tool_call>\n" + json.dumps({"name": "write", "arguments": given}) + "\n</tool_call><|im_end|>", cut=cut) == ("", [("write", given)], "tool_calls")
    broken = '{"name": "write", "arguments": {"content": "<function=read>"'
    assert qwen(heads, f"<tool_call>{broken}</tool_call><|im_end|>", cut=cut) == (broken, [], "stop")


def written(name, *fields, end="\n</function>"):
    return f"<tool_call>\n<function={name}>" + "".join(f"\n<parameter={k}>\n{v}\n</parameter>" for k, v in fields) + end + "\n</tool_call><|im_end|>"


EXAMPLE = "Like so:\n<function=write>\n<parameter=path>\nx\n</parameter>\n<parameter=content>\ny\n</parameter>\n</function>\nand on"
LITERALS = (
    "Intro\n<parameter=path>\nexample", "Intro\n<parameter=path>\nexample\n</parameter>", EXAMPLE, EXAMPLE + "\n" + EXAMPLE, "<parameter=path>\nx\n</parameter>\n<parameter=content>\ny\n</parameter>",
    "Intro\n<parameter=path>\na\n<parameter=path>\nb", "Intro\n<parameter=offset>\n3", "a </parameter> b", "a\n</parameter>\nb", "say <parameter=path> once", "x\n</function>\ny", "\n x \n", "")


@CUTS
@pytest.mark.parametrize("content", LITERALS)
def test_a_value_that_shows_the_format_stays_one_value(heads, content, cut):
    for fields in ({"content": content}, {"path": "a", "content": content}, {"content": content, "path": "a"}):
        assert qwen(heads, written("write", *fields.items()), cut=cut) == ("", [("write", fields)], "tool_calls")


@pytest.mark.skipif(not (MODELS / "qwen4/tokenizer").exists(), reason="Qwen 4's tokenizer and template are not here")
@pytest.mark.parametrize("cut", (None, 1))
@pytest.mark.parametrize("content", LITERALS)
def test_a_value_comes_back_from_qwen_s_own_template(content, cut):
    tok, template, _ = server.opened(MODELS / "qwen4/tokenizer")
    call = {"id": "1", "type": "function", "function": {"name": "write", "arguments": {"content": content}}}
    text = template.render([user("q"), {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [call]}], TOOLS, {})
    ids = tok.encode(text[text.rindex("<tool_call>"):].partition("<|im_end|>")[0] + "<|im_end|>")
    reply, deltas = server.TagReply(tok, server.TagReply.marks(tok), TOOLS), []
    while ids and not reply.why:
        deltas, ids = deltas + reply.feed(ids[:cut]), ids[cut or len(ids):]
    (made,) = server.Front._message(deltas + reply.finish()[0])["tool_calls"]
    assert made["function"]["name"] == "write" and json.loads(made["function"]["arguments"]) == {"content": content}


@CUTS
@pytest.mark.parametrize("name, body, given", (
    ("read", "<parameter=path>\nb\n<parameter=offset>\n3\n</parameter>", {"path": "b", "offset": 3}),
    ("read", "<parameter=offset>\n3\n<parameter=path>\na\n</parameter>", {"offset": 3, "path": "a"}),
    ("find", "<parameter=limit>\n3\n<parameter=exact>\nTrue\n<parameter=words>\n[1]\n<parameter=where>\nhere", {"limit": 3, "exact": True, "words": [1], "where": "here"}),
    ("read", "<parameter=path>\nb\n<parameter=offset>\nthree\n</parameter>", {"path": "b\n<parameter=offset>\nthree"}),
    ("write", "<parameter=path>\na\n</parameter>\n<parameter=content>\nx", {"path": "a", "content": "x"}),
    ("write", "<parameter=content>\nIntro\n<parameter=path>\nexample", {"content": "Intro\n<parameter=path>\nexample"}),
    ("write", "<parameter=path>\na\n</parameter>\n<parameter=content>\nx\n<parameter=path>\ny\n</parameter> is it", {"path": "a", "content": "x\n<parameter=path>\ny\n</parameter> is it"}),
    ("write", "<parameter=content>\nx </parameter> y", {"content": "x </parameter> y"}),
    ("write", "<parameter=content>say <parameter=path></parameter><parameter=path>x</parameter>y</parameter>", {"content": "say <parameter=path>", "path": "x</parameter>y"}),
    ("write", "<parameter=path>\na\n</parameter> so\n<parameter=content>\nx", {"path": "a", "content": "x"})))
def test_a_missing_end_is_mended_and_nothing_is_made_up(heads, name, body, given, cut):
    assert qwen(heads, f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call><|im_end|>", cut=cut) == ("", [(name, given)], "tool_calls")


@CUTS
def test_a_field_with_two_values_is_no_call(heads, cut):
    body = "<function=write>\n<parameter=path>\na\n</parameter>\n<parameter=content>\n" + EXAMPLE + "\n</function>"
    assert qwen(heads, f"<tool_call>\n{body}\n</tool_call><|im_end|>", cut=cut) == (body, [], "stop")


@CUTS
def test_tools_switched_off_make_no_calls(heads, cut):
    call = '<atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="path">a</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
    for tools in (None, []):
        assert qwen(heads, written("read", ("path", "a")), tools=tools, cut=cut)[1:] == ([], "stop")
        assert qwen(heads, '<tool_call>{"name": "read", "arguments": {}}</tool_call><|im_end|>', tools=tools, cut=cut)[1:] == ([], "stop")
        assert heard_as(heads, server.GlimmerReply, " to=read<|message|>" + call + "<|eot|>", tools=tools, cut=cut)[1:3] == ([], "stop")
        assert mistral(heads, "Hi." + READ + "</s>", tools=tools, cut=cut)[:3] == ("Hi.", [], "stop")
    assert heard_as(heads, server.GlimmerReply, " to=read<|message|>" + call + "<|eot|>", cut=cut)[1:3] == ([("read", '{"path": "a"}')], "tool_calls")


@pytest.mark.parametrize("model, reply", (("qwen", written("read", ("path", "a"))), ("mistral", READ + "</s>")))
@pytest.mark.parametrize("stream", (True, False))
def test_tool_choice_none_makes_no_call(fake, model, reply, stream):
    status, got = fake(reply, model).ask(tools=TOOLS, tool_choice="none", stream=stream)
    message = told(got) if stream else got["choices"][0]["message"]
    assert status == 200 and "tool_calls" not in message and (got[-2] if stream else got)["choices"][0]["finish_reason"] == "stop"


@CUTS
@pytest.mark.parametrize("name", ("other", "", " ", "[CALL_ID]abc"))
@pytest.mark.parametrize("given", ("[ARGS]{}", "{}", "[ARGS]", ""))
def test_mistral_calls_only_what_is_offered(heads, name, given, cut):
    content, calls, why, reply = mistral(heads, f"Hi.[TOOL_CALLS]{name}{given}</s>", cut=cut)
    assert (content, calls, why) == ("Hi.", [], "stop") and not reply.fault


@CUTS
@pytest.mark.parametrize("bad", ("other[ARGS]{}", "other{}", "other", "[ARGS]{}", "{}"))
def test_a_call_that_may_not_be_made_ends_the_reply_after_the_good_one(heads, bad, cut):
    _, calls, why, reply = mistral(heads, f"{READ}[TOOL_CALLS]{bad}{READ}</s>", cut=cut)
    assert (calls, why, reply.whole) == ([("read", '{"path": "a"}')], "tool_calls", False)


@CUTS
@pytest.mark.parametrize("name, meant", (("functions.read", "read"), ("Read", "read"), ("cua_driver_computer", "cua-driver_computer")))
def test_a_near_name_is_still_found(heads, name, meant, cut):
    for mark in ("[ARGS]", ""):
        assert mistral(heads, f"[TOOL_CALLS]{name}{mark}{{}}</s>", cut=cut)[1:3] == ([(meant, "{}")], "tool_calls")


def test_the_code_carries_no_comments():
    tokenize = importlib.import_module("tokenize")
    for name in ("server.py", "mistral_chat.py", "picture_reader.py"):
        with open(EXEC / name, "rb") as code:
            assert not [t for t in tokenize.tokenize(code.readline) if t.type == tokenize.COMMENT], name


def test_pin_date_ignores_old_date_for_fresh_multi_message_opening():
    front = server.Front.__new__(server.Front)
    front.dates = importlib.import_module("collections").OrderedDict()
    opening = [{"role": "system", "content": "You are helpful."}, user("Hello")]
    opts = {}
    assert front._pin_date(opening, None, opts, today="2026-12-28") == "2026-12-28"
    assert opts["current_date"] == "2026-12-28"
    fresh = {}
    assert front._pin_date([*opening, user("extra")], None, fresh, today="2026-12-29") == "2026-12-29"
    assert fresh["current_date"] == "2026-12-29"
    front.dates[("open", server.Front._opening_key(opening))] = "2026-12-28"
    continued = {}
    assert front._pin_date([*opening, {"role": "assistant", "content": "Hi"}, user("follow-up")], None, continued, today="2026-12-29") == "2026-12-28"
    assert continued["current_date"] == "2026-12-28"


def test_lfm3_tokenizer_template_and_dialect():
    model = MODELS / "forge/lfm3-1.7b-qad"
    if not (model / "token_type.json").exists():
        pytest.skip("LFM3 tokenizer assets are not installed")
    tok, template, prompts_cls = server.opened(model)
    assert server.dialect(template.text) is server.TagReply
    ref = json.loads((EXEC / "models" / "lfm3" / "ref_answers.json").read_text(encoding="utf-8"))["prompts"]
    for item in ref:
        assert tok.encode(item["prompt"]) == item["prompt_ids"]
        assert tok.decode(item["gen_ids"]) == item["gen_text"]
    marks = server.TagReply.marks(tok)
    assert marks[tok.id("<|im_end|>")] == "end"
    assert marks[tok.id("<|endoftext|>")] == "end"
    assert marks[tok.id("<think>")] == "think"
    assert marks[tok.id("</think>")] == "thought"
    prompts = prompts_cls(template, tok)
    with_sys = prompts([{"role": "system", "content": "Be brief."}, user("Hi")], None, {"enable_thinking": False})
    assert with_sys.opening.endswith("<think></think>")
    assert with_sys.prefix > 0
    reply = server.TagReply(tok, marks, TOOLS, opening="<|im_start|>assistant\n<think>")
    deltas = reply.feed(tok.encode('plan</think>ok<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call><|im_end|>'))
    last, why = reply.finish()
    msg = server.Front._message(deltas + last)
    assert msg["reasoning_content"] == "plan"
    assert msg["content"] == "ok"
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]] == [("read", {"path": "a"})]
    assert why == "tool_calls"


def test_enable_thinking_follows_effort_when_template_has_only_enable_thinking():
    model = MODELS / "forge/lfm3-1.7b-qad"
    if not (model / "token_type.json").exists():
        pytest.skip("LFM3 tokenizer assets are not installed")
    front = server.Front.__new__(server.Front)
    front.lock = importlib.import_module("threading").Lock()
    front.dates = importlib.import_module("collections").OrderedDict()
    front.tok, front.template, front.reads = server.opened(model)
    front.prompts = front.reads(front.template, front.tok)
    front.sampling = {"temperature": 0.1, "top_p": 0.95, "top_k": 50, "min_p": 0.0}
    front.effort = "off"
    front.pictures = None
    front.name = "lfm3"
    front.engine = type("E", (), {"state": "ready", "info": {"ctx": 4096, "rows": 8, "pictures": False}})()
    ask_off = front.ask({"messages": [user("Hi")]}, {}, {})
    assert ask_off.job.prompt.opening.endswith("<think></think>")
    ask_on = front.ask({"messages": [user("Hi")], "reasoning_effort": "high"}, {}, {})
    assert ask_on.job.prompt.opening.endswith("<think>")
    ask_explicit = front.ask({"messages": [user("Hi")], "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}}, {}, {})
    assert ask_explicit.job.prompt.opening.endswith("<think></think>")

