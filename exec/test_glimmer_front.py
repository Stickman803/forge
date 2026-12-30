import base64
import functools
import http.client
import json
import random
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import MODELS

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sched")]
import picture_reader
import server

MODEL = MODELS / "muse-glimmer-1.5/int4"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="Glimmer's tokenizer and template are not here")

M, EOM, EOT, START = "<|message|>", "<|eom|>", "<|eot|>", "<|start|>assistant"
END = "</atem:invoke>\n</atem:function_calls>"


def tool(name, **fields):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in fields.items()}}}}


TOOLS = [tool("read", path="string", offset="integer"), tool("edit", path="string", oldString="string", newString="string", replaceAll="boolean"),
         tool("cua-driver_computer", view="number", actions="array"), tool("computer")]


def field(name, value, end="</atem:parameter>\n"):
    return f'<atem:parameter name="{name}">{value}{end}'


def block(name, *fields, end=END):
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{"".join(fields)}{end}'


@functools.lru_cache
def tok():
    return server.Tok(MODEL)


@functools.lru_cache
def template():
    return server.Template(MODEL)


def read(text, tools=TOOLS, stops=(), cut=None):
    ids = tok().encode(text)
    reply = server.GlimmerReply(tok(), server.GlimmerReply.marks(tok()), tools, stops=stops)
    deltas, rng = [], random.Random(cut)
    while ids:
        n = len(ids) if cut is None else rng.randint(1, cut)
        deltas += reply.feed(ids[:n])
        ids = ids[n:]
        if reply.why:
            break
    last, why = reply.finish()
    message = server.Front._message(deltas + last)
    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message.get("tool_calls", ())]
    return message["content"] or "", message.get("reasoning_content", ""), calls, why


A, B = ("read", {"path": "a"}), ("read", {"path": "b"})
ONE, TWO = block("read", field("path", "a")), block("read", field("path", "b"))
CASES = {
    "good": (" to=read" + M + block("read", field("path", "a.txt"), field("offset", 3)) + EOT, "", "", [("read", {"path": "a.txt", "offset": 3})]),
    "two calls": (" to=self" + M + "think" + EOM + START + " to=read" + M + ONE + EOM + START + " to=read" + M + TWO + EOT, "", "think", [A, B]),
    "invoke not closed": (" to=read" + M + block("read", field("path", "a"), end="</atem:function_calls>") + EOT, "", "", [A]),
    "invoke not closed before the next": (" to=read" + M + block("read", field("path", "a"), end="") + '<atem:invoke name="read">\n' + field("path", "b") + END + EOT, "", "", [A, B]),
    "nothing closed": (" to=read" + M + block("read", field("path", "a"), end="") + EOT, "", "", [A]),
    "last field not closed": (" to=read" + M + block("read", field("path", "a", "\n")) + EOT, "", "", [A]),
    "first field not closed": (" to=read" + M + block("read", field("path", "a", "\n"), field("offset", 3)) + EOT, "", "", [("read", {"path": "a", "offset": 3})]),
    "field open to the end": (" to=read" + M + block("read", field("path", "a", ""), end="") + EOT, "", "", [A]),
    "field open to the block's end": (" to=read" + M + block("read", field("path", "a", "\n"), end="</atem:function_calls>") + EOT, "", "", [A]),
    "field open, then another call": (" to=read" + M + block("read", field("path", "a", "\n"), end="") + '<atem:invoke name="read">\n' + field("path", "b") + END + EOT, "", "", [A, B]),
    "no eom before start": (" to=read" + M + ONE + START + " to=read" + M + TWO + EOT, "", "", [A, B]),
    "no eom and no start": (" to=read" + M + ONE + " to=read" + M + TWO + EOT, "", "", [A, B]),
    "no eom, assistant left": (" to=read" + M + ONE + "\nassistant to=read" + M + TWO + EOT, "", "", [A, B]),
    "thought runs into a call": (" to=self" + M + "Look at it. to=read" + M + ONE + EOT, "", "Look at it.", [A]),
    "thought cut by start": (" to=self" + M + "Look at it." + START + " to=read" + M + ONE + EOT, "", "Look at it.", [A]),
    "commentary runs into a call": (" to=commentary" + M + "Going to look. to=read" + M + ONE + EOT, "Going to look.", "", [A]),
    "call in commentary runs into a call": (" to=commentary" + M + ONE + " to=read" + M + TWO + EOT, "", "", [A, B]),
    "empty call, json": (" to=computer" + M + "{}" + EOT, "", "", [("computer", {})]),
    "empty call runs on": (" to=computer" + M + "{} to=read" + M + ONE + EOT, "", "", [("computer", {}), A]),
    "blank call runs on": (" to=computer" + M + " to=read" + M + ONE + EOT, "", "", [("computer", {}), A]),
    "blank call cut by start": (" to=computer" + M + START + " to=computer" + M + block("computer") + EOT, "", "", [("computer", {}), ("computer", {})]),
    "json body": (" to=read" + M + '{"path": "a", "offset": 3}' + EOT, "", "", [("read", {"path": "a", "offset": 3})]),
    "json in invoke": (" to=read" + M + block("read", '{"path": "a"}\n') + EOT, "", "", [A]),
    "json in block": (" to=read" + M + '<atem:function_calls>\n{"path": "a"}\n</atem:function_calls>' + EOT, "", "", [A]),
    "spaces in tags": (" to=read" + M + '<atem:function_calls>\n<atem:invoke  name = "read" >\n<atem:parameter  name="path" >a</atem:parameter>\n</atem:invoke>\n</atem:function_calls>' + EOT, "", "", [A]),
    "call in commentary": (" to=commentary" + M + ONE + EOT, "", "", [A]),
    "call in user": (" to=user" + M + "I will read it.\n" + ONE + EOT, "I will read it.\n", "", [A]),
    "call in user, words after": (" to=user" + M + "First." + ONE + "\nThen more." + EOT, "First.Then more.", "", [A]),
    "unknown call in user": (" to=user" + M + block("other", field("path", "a")) + EOT, block("other", field("path", "a")), "", []),
    "broken call in user": (" to=user" + M + block("read", field("path", "a"), end="") + EOT, block("read", field("path", "a"), end=""), "", []),
    "quoted call in user": (" to=user" + M + "Like so:\n```\n" + ONE + "\n```\ndone" + EOT, "Like so:\n```\n" + ONE + "\n```\ndone", "", []),
    "True": (" to=edit" + M + block("edit", field("path", "True"), field("replaceAll", "True")) + EOT, "", "", [("edit", {"path": "True", "replaceAll": True})]),
    "False": (" to=edit" + M + block("edit", field("replaceAll", "False")) + EOT, "", "", [("edit", {"replaceAll": False})]),
    "two thoughts": (" to=self" + M + "One." + EOM + START + " to=self" + M + "Two." + EOM + START + " to=user" + M + "Hi." + EOT, "Hi.", "One.\n\nTwo.", []),
    "commentary, then answer": (" to=commentary" + M + "One." + EOM + START + " to=user" + M + "Two." + EOT, "One.\n\nTwo.", "", []),
    "name in other case": (" to=Read" + M + block("Read", field("path", "a")) + EOT, "", "", [A]),
    "name with other dashes": (" to=cua_driver_computer" + M + block("cua_driver_computer", field("view", 1)) + EOT, "", "", [("cua-driver_computer", {"view": 1})]),
    "name with a namespace": (" to=functions.read" + M + block("functions.read", field("path", "a")) + EOT, "", "", [A]),
    "angle brackets": (" to=user" + M + "a < b <atem and to" + EOT, "a < b <atem and to", "", []),
    "words like a header": (" to=user" + M + "go to assistant to=x now, to= " + EOT, "go to assistant to=x now, to= ", "", []),
}


@pytest.mark.parametrize("cut", (None, 1, 2, 7))
@pytest.mark.parametrize("name", CASES)
def test_a_reply_is_read(name, cut):
    text, content, thought, calls = CASES[name]
    assert read(text, cut=cut) == (content, thought, calls, "tool_calls" if calls else "stop")


def test_a_near_name_needs_one_match():
    tools = [tool("read_file", path="string"), tool("readFile", path="string")]
    assert read(" to=ReadFile" + M + block("ReadFile", field("path", "a")) + EOT, tools)[2] == [("ReadFile", {"path": "a"})]


def test_a_cut_off_call_is_not_made():
    assert read(" to=read" + M + block("read", field("path", "a"), end=""))[2:] == ([], "length")
    assert read(" to=user" + M + "Hello to")[::3] == ("Hello to", "length")


@pytest.mark.parametrize("cut", (None, 1, 5))
def test_stop_strings_still_stop(cut):
    assert read(" to=user" + M + "one two to three" + EOT, stops=("to",), cut=cut)[::3] == ("one two ", "stop")


HARD = (ONE, ONE + "\n" + TWO, '<atem:parameter name="foo">', "</atem:parameter> x", '<atem:invoke name="read">', "</atem:invoke>", "a\n", "\n a", "x to=read", '{"a": 1}',
        field("oldString", "x"), "&lt;&amp;", "</atem:function_calls>\n", "```")


@pytest.mark.parametrize("cut", (None, 3))
def test_values_come_back_as_the_template_writes_them(cut):
    for value in HARD:
        given = {"path": "p", "oldString": "q", "newString": value, "replaceAll": True}
        messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "edit", "arguments": given}}]}]
        text = template().render(messages, TOOLS, {}).rpartition("<|start|>user<|message|>q<|eot|><|start|>assistant")[2].removesuffix(START)
        assert read(text, cut=cut)[2] == [("edit", given)], value


@pytest.mark.parametrize("said", ("Reasoning effort: low is Mistral's.", "reasoning strength: 5", "REASONING EFFORT: x", "plain"))
def test_the_effort_line_is_always_there(said):
    for effort, strength in (("low", 8), ("xhigh", 512), ("max", 512)):
        text = template().render([{"role": "system", "content": said}, {"role": "user", "content": "q"}], None, {"reasoning_effort": template().effort(effort)})
        assert text.count(f"\n\nReasoning strength: {strength}.\n\n") == 1


def test_other_prompts_are_unchanged():
    env = server.Template(MODEL)
    env.body = env.body.environment.from_string(env.text)
    for messages in ([{"role": "user", "content": "q"}], [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]):
        assert env.render(messages, TOOLS, {"reasoning_effort": "high"}) == template().render(messages, TOOLS, {"reasoning_effort": "high"})


FAKE = """import json, os, sys, time
at = json.load(open(sys.argv[1], encoding='utf-8'))
def say(line):
    sys.stdout.write(line + '\\n')
    sys.stdout.flush()
say('R ' + json.dumps({'ctx': 4096, 'rows': 8, 'options': True, 'pictures': True, 'forms': ['plain']}))
turn, branches = 0, {}
for line in sys.stdin:
    open(at['log'], 'a', encoding='utf-8').write(line)
    kind, _, rest = line.partition(' ')
    what, _, number = kind.strip().partition('@')
    if what == 'O':
        branches[number] = json.loads(rest)['branches']
    if what != 'G':
        continue
    n = branches.get(number, 1)
    for b in range(n):
        tag = f'{number}.{b}' if n > 1 else number
        reply = at['replies'][min(turn, len(at['replies']) - 1)]
        turn += 1
        for token in reply:
            say(f'T@{tag} {token}')
            time.sleep(at['pace'])
        say(f'E@{tag} ' + json.dumps({'error': 'cards', 'message': 'the cards failed'} if at['fail'] else {'cached_n': turn, 'prompt_ms': 5.0, 'predicted_ms': 7.0, 'predicted_n': len(reply)}))
"""


class Site:
    def __init__(self, folder, *replies, pace=0, fail=False):
        self.folder, self.heard = folder, folder / "heard.txt"
        (folder / "fake.py").write_text(FAKE, encoding="utf-8")
        (folder / "fake.json").write_text(json.dumps({"replies": [tok().encode(r) for r in replies], "log": str(self.heard), "pace": pace, "fail": fail}), encoding="utf-8")
        self.front = server.Front(MODEL, [sys.executable, "-B", str(folder / "fake.py"), str(folder / "fake.json")], "glimmer", folder / "log", "xhigh")
        self.server = server.Server(("127.0.0.1", 0), self.front)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        assert self.front.engine.up.wait(20)

    def ask(self, raw=None, **body):
        line = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        try:
            line.request("POST", "/v1/chat/completions", raw or json.dumps({"messages": [{"role": "user", "content": "q"}], "tools": TOOLS, **body}))
            got = line.getresponse()
            text = got.read().decode()
            return got.status, text if body.get("stream") else json.loads(text)
        finally:
            line.close()

    def lines(self, kind):
        return [line for line in self.heard.read_text(encoding="utf-8").splitlines() if line.startswith(kind + "@")] if self.heard.exists() else []

    def notes(self):
        path = self.folder / "log" / "requests.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.fixture
def site(tmp_path):
    made = []

    def make(*replies, **how):
        made.append(Site(tmp_path, *replies, **how))
        return made[-1]

    yield make
    for one in made:
        one.server.shutdown()
        one.server.server_close()
        one.front.engine.stop()


THOUGHT, ANSWER = " to=self" + M + "I should call read." + EOT, " to=user" + M + "Done." + EOT


@pytest.mark.parametrize("stream", (False, True))
def test_a_turn_that_ends_on_a_thought_goes_on(site, stream):
    one = site(THOUGHT, " to=read" + M + ONE + EOT)
    status, got = one.ask(stream=stream)
    if stream:
        chunks = [json.loads(line[6:]) for line in got.split("\n\n") if line.startswith("data: {")]
        assert [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]] == ["tool_calls"]
    else:
        assert got["choices"][0]["finish_reason"] == "tool_calls" and got["choices"][0]["message"]["reasoning_content"] == "I should call read."
        assert got["timings"]["cache_n"] == 1 and got["timings"]["predicted_ms"] == 14.0
    first, second = ([int(i) for i in line.split()[7:]] for line in one.lines("G"))
    assert status == 200 and second == first + tok().encode(THOUGHT.removesuffix(EOT) + EOM + START)
    assert one.notes()[-1]["continued"] == 1 and not one.front.engine.open


def test_a_commentary_goes_on_to_the_answer(site):
    status, got = site(" to=commentary" + M + "Next I check." + EOT, ANSWER).ask()
    assert status == 200 and got["choices"][0]["message"]["content"] == "Next I check.\n\nDone."


def test_it_goes_on_twice_at_most(site):
    one = site(THOUGHT)
    status, got = one.ask()
    assert status == 200 and got["choices"][0]["finish_reason"] == "stop" and len(one.lines("G")) == 3 and one.notes()[-1]["continued"] == 2


def test_an_answer_or_the_last_token_does_not_go_on(site):
    one = site(ANSWER)
    one.ask()
    assert len(one.lines("G")) == 1 and one.notes()[-1]["continued"] == 0


def test_no_room_to_go_on(site):
    one = site(THOUGHT)
    status, got = one.ask(max_tokens=len(tok().encode(THOUGHT)))
    assert status == 200 and len(one.lines("G")) == 1


def test_one_of_two_answers_goes_on_alone(site):
    one = site(THOUGHT, ANSWER, ANSWER)
    status, got = one.ask(n=2, temperature=1)
    assert status == 200 and [c["message"]["content"] for c in got["choices"]] == ["Done.", "Done."]
    assert len(one.lines("G")) == 2 and not one.front.engine.open


def test_every_request_is_noted(site):
    one = site(ANSWER)
    one.front.pictures = lambda data: {"rows": 6, "path": "x.f32", "before": [], "after": []}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"x").decode()}}
    assert one.ask(messages=[{"role": "user", "content": [image, image]}], reasoning_effort="low")[0] == 200
    note = one.notes()[-1]
    assert note["effort"] == "low" and note["pictures"] == 2 and note["picture_rows"] == 12 and note["eyes_ms"] >= 0 and note["error"] is None and note["reasons"] == ["stop"]

    def broken(data):
        raise picture_reader.PictureError("no room")

    one.front.pictures = broken
    assert one.ask(messages=[{"role": "user", "content": [image]}])[0] == 400
    note = one.notes()[-1]
    assert note["reasons"] == ["refused"] and note["status"] == 400 and "no room" in note["error"] and note["pictures"] == 1 and note["effort"] == "xhigh"
    assert one.ask(raw=b"{")[0] == 400 and "not JSON" in one.notes()[-1]["error"]
    assert one.ask(messages=[{"role": "user", "content": "x " * 5000}])[0] == 400 and "exceeds" in one.notes()[-1]["error"]
    assert len(one.notes()) == 4


def test_a_failed_and_a_dropped_request_are_noted(site):
    one = site(ANSWER, fail=True)
    assert one.ask()[0] == 500 and len(one.notes()) == 1
    assert one.notes()[0]["reasons"] == ["error"] and one.notes()[0]["error"] == "the cards failed" and one.notes()[0]["prompt_n"] > 0


def test_a_reader_who_leaves_is_noted(site):
    one = site(" to=user" + M + "word " * 200 + EOT, pace=0.02)
    line = http.client.HTTPConnection("127.0.0.1", one.server.server_port, timeout=30)
    line.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "q"}], "stream": True}))
    got = line.getresponse()
    while b"word" not in got.readline():
        pass
    got.close()
    line.close()
    until = time.monotonic() + 10
    while not one.notes() and time.monotonic() < until:
        time.sleep(0.05)
    assert [note["reasons"] for note in one.notes()] == [["left"]] and one.notes()[0]["predicted_n"] > 0


def test_a_call_id_used_again_leaves_the_earlier_result_as_it_was():
    def used(name):
        return [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "seen"}]
    prompts, seen = server.Prompts(template(), tok()), []
    prompts.segments = lambda text: seen.append(text) or [text]
    first = [{"role": "user", "content": "q"}, *used("read")]
    prompts(first, TOOLS, {})
    prompts([*first, {"role": "user", "content": "r"}, *used("edit")], TOOLS, {})
    assert seen[0].endswith(START) and seen[1].startswith(seen[0].removesuffix(START))
    assert "<|start|>tool read" in seen[0] and "<|start|>tool edit" in seen[1]


IMAGE = {"type": "image_url", "image_url": {"url": "data:,x"}}


@pytest.mark.parametrize("content, folds", (
    ([IMAGE], True), ([IMAGE, IMAGE], True), ([{"type": "text", "text": "Attached media from tool result:"}, IMAGE], True), ([{"type": "text", "text": ""}, IMAGE], True),
    ([{"type": "text", "text": "what is this"}, IMAGE], False), ([{"type": "text", "text": ""}], False), ("words", False)))
def test_a_tool_s_pictures_go_back_into_its_result(content, folds):
    start = [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "computer", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "1", "content": "seen"}]
    out = server.Front._with_their_tools([*start, {"role": "user", "content": content}])
    assert [m["role"] for m in out] == ["user", "assistant", "tool"] + ([] if folds else ["user"])
    if folds:
        assert out[-1]["content"] == [{"type": "text", "text": "seen"}, *(p for p in content if p["type"] == "image_url")] and out[-1]["tool_call_id"] == "1"
        assert start[-1]["content"] == "seen"


def test_a_picture_of_the_person_stays_theirs():
    messages = [{"role": "assistant", "content": "hi"}, {"role": "user", "content": [IMAGE]}]
    assert server.Front._with_their_tools(messages) == messages


EYES = """import pathlib, sys
print('READY', flush=True)
for line in sys.stdin:
    words = line.split()
    if words[0] == 'Q':
        break
    assert pathlib.Path(words[1]).read_bytes() == b'raw'
    if sys.argv[1] == 'bad':
        print('ERR', flush=True)
        continue
    pathlib.Path(words[2]).write_bytes(b'rows')
    print('OK 4 2 2 1.5 pre=1,2 post=3,4', flush=True)
"""


def eyes(folder, room, how="good", **more):
    program = folder / "eyes.py"
    program.write_text(EYES, encoding="utf-8")
    return picture_reader.PictureReader([sys.executable, "-B", str(program), how], folder / "pictures", room, **more)


@pytest.mark.parametrize("beside", [False, True])
def test_the_prompt_reader_closes_only_when_the_pictures_need_its_place(tmp_path, beside):
    asked = []
    reader = eyes(tmp_path, lambda what, on: asked.append((what, on)), beside=beside)
    reader(b"raw")
    reader.stop()
    assert asked == ([("H", True), ("H", False)] if beside else [("H", True), ("V", True), ("H", False), ("V", False)])


def test_a_reader_that_does_not_start_beside_the_prompt_reader_leaves_it_alone(tmp_path):
    asked = []
    reader = picture_reader.PictureReader([sys.executable, "-c", "print('no')"], tmp_path / "pictures", lambda what, on: asked.append((what, on)), beside=True)
    with pytest.raises(picture_reader.PictureError):
        reader(b"raw")
    assert asked == [("H", True), ("H", False)] and not reader.lock.locked()


def test_the_picture_reader_beside_the_prompt_reader_starts_early_and_stays(tmp_path):
    asked = []
    reader = eyes(tmp_path, lambda what, on: asked.append((what, on)), beside=True, idle_s=0)
    reader.warm()
    child = reader.child
    time.sleep(2.5)
    try:
        assert reader.running() and asked == []
        reader(b"raw")
        assert reader.child is child
    finally:
        reader.stop()


def test_no_raw_picture_stays(tmp_path):
    (tmp_path / "pictures").mkdir()
    (tmp_path / "pictures" / "old.img").write_bytes(b"left by a crash")
    asked = []
    reader = eyes(tmp_path, lambda what, on: asked.append((what, on)))
    left = lambda: [*reader.folder.glob("*.img")]
    assert not left()
    try:
        found = reader(b"raw")
        assert found["rows"] == 4 and found["before"] == [2] and found["after"] == [3] and not left() and asked[-1] == ("H", False)
        assert reader(b"raw") == found
        (reader.folder / "stray.img").write_bytes(b"x")
        reader._prune()
        assert not left()
    finally:
        reader.stop()


def test_a_refused_pause_leaves_no_raw_picture(tmp_path):
    def room(what, on):
        if on:
            raise picture_reader.PictureError("no room")

    reader = eyes(tmp_path, room)
    with pytest.raises(picture_reader.PictureError):
        reader(b"raw")
    assert not [*reader.folder.iterdir()] and not reader.lock.locked()


def test_a_failed_reader_leaves_no_raw_picture(tmp_path):
    reader = eyes(tmp_path, lambda what, on: None, "bad")
    try:
        with pytest.raises(picture_reader.PictureError):
            reader(b"raw")
        assert not [*reader.folder.iterdir()]
    finally:
        reader.stop()


def test_two_chats_with_one_picture(tmp_path):
    reader, found = eyes(tmp_path, lambda what, on: time.sleep(0.05)), []
    try:
        threads = [threading.Thread(target=lambda: found.append(reader(b"raw"))) for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(found) == 3 and all(f == found[0] for f in found)
    finally:
        reader.stop()
