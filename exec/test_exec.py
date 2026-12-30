import hashlib
import http.client
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE)]
import model_ir
import planner
import server
from forge_paths import HOME

MODELS = ("glimmer-1.5-30b", "qwen4-35b-a3b", "mistral5-nano-95b", "intellect-4-284b")


@pytest.fixture(scope="session")
def mock():
    key = hashlib.sha256(b"".join((HERE / s).read_bytes() for s in ("mock_engine.cpp", "sim_cards.hpp", "graph_exec.hpp", "build_exec.bat"))).hexdigest()[:16]
    exe = HOME / "exec" / f"mock-{key}.exe"
    if not exe.exists():
        done = subprocess.run(["cmd", "/c", str(HERE / "build_exec.bat"), "mock", str(exe)], capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        for old in exe.parent.glob("mock-*.exe"):
            if old != exe:
                old.unlink()
    return exe


def call(mock, what, *args):
    return subprocess.run([str(mock), what, *map(str, args)], capture_output=True, text=True)


def toy(folder, cards, mode, layers=40, change=None):
    buses = [3, 6, 12][:cards]
    cut = [layers * i // cards for i in range(cards + 1)]
    plan = {
        "format": "forge-plan/1", "model": {"name": "toy", "layers": layers, "hidden": 64, "vocab": 256, "context": 4096},
        "cards": [{"bus": b, "name": "c%d" % b} for b in buses],
        "decode": {"cards": buses, "row_classes": [1, 4, 8, 16, 24], "expected_ms": {"1": 10, "16": 20}, "edges": []},
        "prefill": {"mode": mode, "chunk": 128, "stages": [{"bus": b, "layers": [cut[i], cut[i + 1]] if mode == "stages" else [0, layers], "expected_ms": 100} for i, b in enumerate(buses)]}}
    if change:
        change(plan)
    path = folder / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def sim(mock, plan, **args):
    done = call(mock, "sim", "--plan", plan, *(x for k, v in args.items() for x in ("--" + k.strip("_").replace("_", "-"), v)))
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("cards", (1, 2, 3))
def test_stages_overlap_like_a_pipeline(mock, tmp_path, cards):
    run = sim(mock, toy(tmp_path, cards, "stages"), stage_us=",".join(["100000"] * cards), chunks=40)
    assert run["finished"] and run["in_order"] and run["landed"] == 40 and not run["overwritten"]
    assert (40 + cards - 1) * 1e5 <= run["us"] <= (40 + cards - 1) * 1.01e5


@pytest.mark.parametrize("cards", (2, 3))
def test_relay_shares_the_chunks(mock, tmp_path, cards):
    run = sim(mock, toy(tmp_path, cards, "relay"), stage_us=",".join(["100000"] * cards), chunks=40)
    assert run["finished"] and run["in_order"] and not run["overwritten"]
    assert 40e5 / cards <= run["us"] <= 1.1 * 40e5 / cards


@pytest.mark.parametrize("mode", ("stages", "relay"))
@pytest.mark.parametrize("cards", (1, 2, 3))
def test_a_card_that_fails_once_costs_time_and_no_work(mock, tmp_path, cards, mode):
    plan, load = toy(tmp_path, cards, mode), {"stage_us": ",".join(["100000"] * cards), "chunks": 12}
    clean, broken = sim(mock, plan, **load), sim(mock, plan, **load, _break=cards - 1, after=3)
    assert broken["failures"] == 1 and broken["finished"] and broken["in_order"] and broken["landed"] == 12 and not broken["overwritten"]
    assert broken["us"] > clean["us"]


@pytest.mark.parametrize("mode", ("stages", "relay"))
@pytest.mark.parametrize("cards", (1, 2, 3))
def test_a_wedged_card_ends_the_run(mock, tmp_path, cards, mode):
    run = sim(mock, toy(tmp_path, cards, mode), stage_us=",".join(["100000"] * cards), chunks=12, _break=cards - 1, after=3, wedge=1)
    assert run["wedged"] and not run["finished"] and run["in_order"] and run["landed"] < 12 and not run["overwritten"]


def test_random_loads_finish_in_order(mock, tmp_path):
    rng = random.Random(1)
    for seed in range(60):
        cards, mode = rng.choice((2, 3)), rng.choice(("stages", "relay"))
        base = rng.uniform(200, 200000)
        load = {"stage_us": ",".join("%.1f" % (base * rng.uniform(0.1, 1)) for _ in range(cards)), "jitter": rng.uniform(0, 0.9), "wire_us": rng.uniform(1, 3000),
                "launch_us": rng.uniform(1, 2000), "chunks": rng.randrange(1, 60), "slots": rng.choice((1, 1, 2)), "seed": seed}
        run = sim(mock, toy(tmp_path, cards, mode, rng.choice((3, 7, 40))), **load)
        assert run["finished"] and run["in_order"] and run["landed"] == load["chunks"] and not run["overwritten"] and not run["failures"], (cards, mode, load)


def leave_a_gap(plan):
    plan["prefill"]["stages"][1]["layers"][0] += 1


@pytest.mark.parametrize("change, says", (
    (leave_a_gap, "without a gap"),
    (lambda p: p.update(format="other/9"), "forge-plan/1"),
    (lambda p: p.update(cards=[]), "not among the plan's cards"),
))
def test_a_bad_plan_is_refused(mock, tmp_path, change, says):
    done = call(mock, "plan", "--plan", toy(tmp_path, 2, "stages", change=change))
    assert done.returncode == 2 and says in done.stderr


@pytest.mark.parametrize("mode", ["stages", "relay", "split"])
def test_looped_stages_cover_visits_and_reuse_layer_indices(mock, tmp_path, mode):
    def loop(plan):
        plan["model"].update(layers=3, layer_visit=[0, 1, 2, 0, 1, 2])

    path = toy(tmp_path, 2, mode, layers=6, change=loop)
    run = sim(mock, path, stage_us="10000,10000", chunks=8)
    assert run["finished"] and run["landed"] == 8 and not run["overwritten"]
    bad = json.loads(path.read_text())
    bad["model"]["layer_visit"][-1] = 3
    path.write_text(json.dumps(bad))
    done = call(mock, "plan", "--plan", path)
    assert done.returncode == 2 and "layer_visit" in done.stderr


def test_a_missing_plan_is_refused(mock, tmp_path):
    done = call(mock, "plan", "--plan", tmp_path / "none.json")
    assert done.returncode == 2 and "cannot open the plan" in done.stderr


@pytest.mark.parametrize("name", MODELS)
def test_the_planner_writes_what_the_executor_reads(mock, tmp_path, name):
    plan = planner.Planner(model_ir.load(name), planner.Machine(), (3, 6)).plan()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    done = call(mock, "plan", "--plan", path)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    assert seen["cards"] == 2 and seen["mode"] == plan["prefill"]["mode"] and seen["largest"] == max(plan["decode"]["row_classes"])
    assert seen["pool"] and seen["quiet"] and not set(seen["pool"]) & set(seen["quiet"])
    stages = ",".join(str(1000 * s["expected_ms"]) for s in plan["prefill"]["stages"])
    run = sim(mock, path, stage_us=stages, chunks=16)
    assert run["finished"] and run["in_order"] and run["landed"] == 16 and not run["overwritten"]


SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>")
TEMPLATE = """{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}<|im_start|>assistant
{# <think> <tool_call> #}"""
FAKE = """import json, os, sys, time
at = json.load(open(sys.argv[1], encoding='utf-8'))
def say(line):
    sys.stdout.write(line + '\\n')
    sys.stdout.flush()
def note(line):
    with open(at['log'], 'a', encoding='utf-8') as out:
        out.write(line)
first = not os.path.exists(at['mark'])
open(at['mark'], 'a').close()
if at.get('refuse'):
    sys.exit(at['refuse'])
time.sleep(at.get('load', 0))
say('R ' + json.dumps({'ctx': at.get('ctx', 4096), 'rows': 8, 'options': True, 'forms': ['plain']}))
branches = {}
for line in sys.stdin:
    note(line)
    kind, _, rest = line.partition(' ')
    what, _, number = kind.strip().partition('@')
    if what == 'O':
        branches[number] = json.loads(rest)['branches']
    if what != 'G':
        continue
    words = rest.split()
    most, count, ids = int(words[0]), int(words[5]), [int(i) for i in words[6:]]
    assert count == len(ids)
    reply = at['reply']
    done = next(n for n in range(len(reply), -1, -1) if ids[len(ids) - n:] == reply[:n])
    sent = 0
    for token in reply[done:]:
        if most and sent >= most:
            break
        if first and at.get('crash') == sent:
            os._exit(9)
        for b in range(branches.get(number, 1)):
            say(f'T@{number}.{b} {token}' if branches.get(number, 1) > 1 else f'T@{number} {token}')
        sent += 1
        time.sleep(at.get('pace', 0))
    for b in range(branches.get(number, 1)):
        say((f'E@{number}.{b} ' if branches.get(number, 1) > 1 else f'E@{number} ') + json.dumps({'cached_n': 2, 'prompt_ms': 5.0, 'predicted_n': sent}))
"""


class Site:
    def __init__(self, folder, reply, wait=True, **how):
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIAL])
        tok.save(str(folder / "tokenizer.json"))
        (folder / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
        (folder / "fake.py").write_text(FAKE, encoding="utf-8")
        self.tok, self.log = tok, folder / "heard.txt"
        about = {"reply": tok.encode(reply, add_special_tokens=False).ids, "log": str(self.log), "mark": str(folder / "started"), **how}
        (folder / "fake.json").write_text(json.dumps(about), encoding="utf-8")
        self.front = server.Front(folder, [sys.executable, "-B", str(folder / "fake.py"), str(folder / "fake.json")], "toy", folder / "log")
        self.server = server.Server(("127.0.0.1", 0), self.front)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        if wait:
            assert self.front.engine.up.wait(20)

    def get(self, path):
        return self.send("GET", path)

    def send(self, how, path, body=None):
        line = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        try:
            line.request(how, path, body if body is None or isinstance(body, bytes) else json.dumps(body))
            got = line.getresponse()
            return got.status, got.read().decode()
        finally:
            line.close()

    def ask(self, **body):
        status, text = self.send("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}], **body})
        return status, text if body.get("stream") and status == 200 else json.loads(text)

    def heard(self, kind):
        return [line for line in self.log.read_text(encoding="utf-8").splitlines() if line.startswith(kind + "@")] if self.log.exists() else []

    def wait_for(self, kind):
        until = time.monotonic() + 10
        while not self.heard(kind) and time.monotonic() < until:
            time.sleep(0.02)
        return self.heard(kind)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.front.engine.stop()


@pytest.fixture
def site(tmp_path):
    made = []

    def make(reply="Hi, caf\u00e9 \U0001f600!<|im_end|>", **how):
        made.append(Site(tmp_path, reply, **how))
        return made[-1]

    yield make
    for one in made:
        one.close()


def test_an_answer_arrives_whole(site):
    status, got = site().ask()
    choice = got["choices"][0]
    assert status == 200 and choice["message"] == {"role": "assistant", "content": "Hi, caf\u00e9 \U0001f600!"} and choice["finish_reason"] == "stop"
    assert got["usage"]["prompt_tokens_details"]["cached_tokens"] == 2 and got["usage"]["total_tokens"] == got["usage"]["prompt_tokens"] + got["usage"]["completion_tokens"]


def test_a_stream_carries_the_same_text(site):
    status, text = site().ask(stream=True, stream_options={"include_usage": True})
    lines = [line[6:] for line in text.split("\n\n") if line.startswith("data: ")]
    assert status == 200 and lines[-1] == "[DONE]"
    parts = [json.loads(line) for line in lines[:-1]]
    choices = [c for p in parts for c in p["choices"]]
    assert "".join(c["delta"].get("content") or "" for c in choices) == "Hi, caf\u00e9 \U0001f600!"
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["stop"] and parts[-1]["usage"]["completion_tokens"] > 0


def test_thinking_and_a_tool_call_are_kept_apart(site):
    one = site("<think>which town</think><tool_call>\n<function=weather>\n<parameter=town>\nOslo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>")
    tool = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"town": {"type": "string"}, "days": {"type": "integer"}}}}}
    status, got = one.ask(tools=[tool])
    message = got["choices"][0]["message"]
    assert status == 200 and got["choices"][0]["finish_reason"] == "tool_calls" and message["reasoning_content"] == "which town" and message["content"] is None
    assert message["tool_calls"][0]["function"]["name"] == "weather" and json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"town": "Oslo", "days": 3}


def test_a_stop_string_ends_the_engine_s_work(site):
    one = site("one two three four<|im_end|>", pace=0.02)
    _, got = one.ask(stop="three")
    assert got["choices"][0]["message"]["content"] == "one two " and got["choices"][0]["finish_reason"] == "stop"
    assert one.wait_for("X")


def test_max_tokens_reaches_the_engine(site):
    one = site("abcdefgh<|im_end|>")
    _, got = one.ask(max_tokens=3)
    assert got["choices"][0]["message"]["content"] == "abc" and got["choices"][0]["finish_reason"] == "length" and one.heard("G")[0].split()[1] == "3"


def test_sampling_reaches_the_engine(site):
    one = site()
    one.ask(temperature=0.7, top_p=0.8, top_k=20, seed=11)
    assert one.heard("G")[0].split()[2:6] == ["0.7", "0.8", "20", "11"]
    ends = json.loads(one.heard("O")[0].partition(" ")[2])["stops"]
    assert one.tok.token_to_id("<|im_end|>") in ends


def test_several_answers_share_one_request(site):
    one = site()
    _, got = one.ask(n=3, temperature=1)
    assert [c["index"] for c in got["choices"]] == [0, 1, 2] and {c["message"]["content"] for c in got["choices"]} == {"Hi, caf\u00e9 \U0001f600!"}
    assert len(one.heard("G")) == 1 and json.loads(one.heard("O")[0].partition(" ")[2])["branches"] == 3


def test_a_crash_goes_on_where_it_stopped(site):
    one = site("abcdefgh<|im_end|>", crash=3)
    status, got = one.ask()
    assert status == 200 and got["choices"][0]["message"]["content"] == "abcdefgh" and one.front.engine.restarts == 1
    first, second = one.heard("G")
    assert int(second.split()[6]) == int(first.split()[6]) + 3
    assert "forge_engine_restarts_total 1" in one.get("/metrics")[1]


def test_an_engine_that_cannot_start_is_reported(site):
    one = site(wait=False, refuse=6)
    assert one.front.engine.over.wait(20) and one.front.engine.state == "dead" and one.front.engine.code == 6
    assert one.get("/health")[0] == 503 and one.ask()[0] == 500


def test_health_says_when_the_model_is_there(site):
    one = site(wait=False, load=1.0)
    assert one.get("/health")[0] == 503 and one.ask()[0] == 503
    assert one.front.engine.up.wait(20)
    assert one.get("/health") == (200, '{"status": "ok"}') and json.loads(one.get("/v1/models")[1])["data"][0]["context_length"] == 4096


@pytest.mark.parametrize("body, says", (
    ({"messages": []}, "messages must be a list"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "reads text only"),
    ({"temperature": 9}, "temperature must be between"),
    ({"n": "x"}, "n must be a number"),
    ({"logprobs": True}, "logprobs"),
    ({"messages": [{"role": "user", "content": "x" * 5000}]}, "exceeds the available context"),
))
def test_a_bad_request_is_refused(site, body, says):
    one = site()
    status, got = one.ask(**body)
    assert status == 400 and says in got["error"]["message"] and not one.heard("G")


def test_what_is_not_json_or_not_here_is_refused(site):
    one = site()
    assert one.send("POST", "/v1/chat/completions", b"{")[0] == 400 and one.send("POST", "/v1/other", {})[0] == 404 and one.get("/other")[0] == 404


def test_a_reader_who_leaves_frees_the_engine(site):
    one = site("a" * 100 + "<|im_end|>", pace=0.02)
    line = http.client.HTTPConnection("127.0.0.1", one.server.server_port, timeout=30)
    line.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hello"}], "stream": True}))
    got = line.getresponse()
    got.read(40)
    got.close()
    line.close()
    assert one.wait_for("X")
