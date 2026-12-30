import functools
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import MODELS

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sched")]
import picture_reader
import server
import test_exec

site = test_exec.site

MODEL = MODELS / "qwen4/tokenizer"
real = pytest.mark.skipif(not MODEL.exists(), reason="Qwen 4's tokenizer and template are not here")


def tool(name, **fields):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in fields.items()}}}}


TOOLS = [tool("read", path="string", offset="integer"), tool("write", path="string", content="string"), tool("now")]


@functools.lru_cache
def tok():
    return server.Tok(MODEL)


@functools.lru_cache
def template():
    return server.Template(MODEL)


def xml(name, end="\n</function>\n</tool_call>", **fields):
    return f"<tool_call>\n<function={name}>" + "".join(f"\n<parameter={k}>\n{v}\n</parameter>" for k, v in fields.items()) + end


def read(text, cut=None, **more):
    ids, rng = tok().encode(text), random.Random(cut)
    reply, deltas = server.TagReply(tok(), server.TagReply.marks(tok()), TOOLS, opening="<|im_start|>assistant\n<think>", **more), []
    while ids and not reply.why:
        n = len(ids) if cut is None else rng.randint(1, cut)
        deltas, ids = deltas + reply.feed(ids[:n]), ids[n:]
    last, why = reply.finish()
    message = server.Front._message(deltas + last)
    return message["content"] or "", message.get("reasoning_content", ""), [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message.get("tool_calls", ())], why


A, B = ("read", {"path": "a"}), ("read", {"path": "b", "offset": 3})
ONE, TWO = xml("read", path="a"), xml("read", path="b", offset=3)
FILE = "The format:\n<parameter=path>\nx\n</parameter> is a field.\n<function=read>"
CASES = {
    "an answer": ("Hm.</think>Hi, café \U0001f600!", "Hi, café \U0001f600!", "Hm.", []),
    "a thought alone": ("Hm.</think>", "", "Hm.", []),
    "a thought not closed": ("Hm.", "", "Hm.", []),
    "two calls": ("Hm.</think>I look." + ONE + TWO, "I look.", "Hm.", [A, B]),
    "a call inside a thought": ("Hm." + ONE, "", "Hm.", [A]),
    "a call not closed": ("</think>" + xml("read", end="", path="a"), "", "", [A]),
    "a call not closed before the next": ("</think>" + xml("read", end="\n</function>\n", path="a") + TWO, "", "", [A, B]),
    "a field not closed": ("</think><tool_call>\n<function=read>\n<parameter=path>\nb\n<parameter=offset>\n3\n</parameter>\n</function>\n</tool_call>", "", "", [B]),
    "a field's mark inside a value": ("</think>" + xml("write", path="a", content="x\n<parameter=other>\ny"), "", "", [("write", {"path": "a", "content": "x\n<parameter=other>\ny"})]),
    "the last field not closed": ("</think><tool_call>\n<function=read>\n<parameter=path>\na\n</function>\n</tool_call>", "", "", [A]),
    "a call without fields": ("</think>" + xml("now"), "", "", [("now", {})]),
    "the format inside a value": ("</think>" + xml("write", path="a", content=FILE), "", "", [("write", {"path": "a", "content": FILE})]),
    "a stray end of a call": ("Hm.</tool_call> More.</think>Hi.", "Hi.", "Hm. More.", []),
    "json": ('</think><tool_call>\n{"name": "read", "arguments": {"path": "b", "offset": 3}}\n</tool_call>', "", "", [B]),
    "json with text for arguments": ('</think><tool_call>\n{"name": "read", "arguments": "{\\"path\\": \\"a\\"}"}\n</tool_call>', "", "", [A]),
    "json with a line break in a value": ('</think><tool_call>\n{"name": "read", "arguments": {"path": "a\nb"}}\n</tool_call>', "", "", [("read", {"path": "a\nb"})]),
    "broken json": ('</think><tool_call>\n{"name": "read", "arguments": {\n</tool_call>', '{"name": "read", "arguments": {', "", []),
}


@real
@pytest.mark.parametrize("cut", (None, 1, 2, 7))
@pytest.mark.parametrize("name", CASES)
def test_a_reply_is_read(name, cut):
    text, content, thought, calls = CASES[name]
    assert read(text + "<|im_end|>", cut) == (content, thought, calls, "tool_calls" if calls else "stop")


@real
def test_a_cut_off_call_is_not_made():
    assert read("</think>" + xml("read", end="", path="a")) == ("", "", [], "length")


@real
def test_one_call_at_a_time_when_asked():
    assert read("</think>" + ONE + TWO + "<|im_end|>", several=False)[2:] == ([A], "tool_calls")


@real
@pytest.mark.parametrize("fields", (dict(path="a", content=FILE), dict(path="", content="\n x \n"), dict(path="C:\\new", content='{"a": 1}')))
def test_values_come_back_as_the_template_writes_them(fields):
    talk = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "write", "arguments": fields}}]}]
    text = template().render(talk, TOOLS, {}).rpartition("<|im_start|>assistant\n<think></think>")[2].partition("<|im_start|>")[0]
    assert read("</think>" + text)[2] == [("write", fields)]


@real
@pytest.mark.parametrize("asked, level", (("none", "off"), ("minimal", "low"), ("medium", "high"), ("xhigh", "xhigh"), ("max", "xhigh")))
def test_every_effort_has_a_level(asked, level):
    assert template().effort(asked) == level and f"Reasoning effort is set to {level}." in template().render([{"role": "user", "content": "q"}], None, {"reasoning_effort": template().effort(asked)})


@real
def test_a_tool_s_screenshot_stands_in_its_result():
    found = {"rows": 4, "path": "x.sve", "ids": [248053, *[248056] * 4, 248054]}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    talk = [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "now", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "seen"}, {"role": "user", "content": [image]}]
    front = server.Front.__new__(server.Front)
    front.template, front.pictures = template(), lambda data: found
    shown, pictures = front._look(talk, {"picture_rows": 0, "eyes_ms": 0.0})
    made = server.Prompts(template(), tok())(shown, TOOLS, {}, pictures)
    text = tok().decode([int(i) for i in made.line.split()])
    assert "<|im_start|>tool\nseen<|vision_start|>" + "<|image_pad|>" * 4 + "<|vision_end|>\n<|im_end|>\n" in text and made.pictures == ((4, "x.sve"),)


def test_a_qwen_reader_s_answer_has_its_marks():
    said = picture_reader.QwenReader._said(picture_reader.QwenReader, "OK 4 2 2 600")
    assert said == {"rows": 4, "ids": [248053, *[248056] * 4, 248054], "ms": 600.0}


def test_a_thought_that_ends_the_turn_is_closed_twice_at_most(site):
    one = site("<think>Hm.<|im_end|>")
    one.ask()
    first, second, third = (one.tok.decode([int(i) for i in line.split()[7:]], skip_special_tokens=False) for line in one.heard("G"))
    assert second == first + "<think>Hm.</think>" and third == second + "<think>Hm.</think>"


def test_thinking_switched_off_wins_over_the_server_s_effort(site):
    one = site()
    one.front.effort = "high"
    asked = []
    one.front.template.effort = lambda effort: asked.append(effort) or effort
    one.ask(chat_template_kwargs={"enable_thinking": False})
    one.ask()
    assert asked == ["off", "high"]
