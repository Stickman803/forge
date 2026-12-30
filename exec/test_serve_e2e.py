import http.client
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

import os
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import HOME

ROOT = Path(__file__).resolve().parents[1]
ENGINE_EXE = Path(os.environ.get("FORGE_ENGINE_EXE", HOME / "serve/forge_engine.exe"))
sys.path[:0] = [str(ROOT / "exec"), str(ROOT / "sched")]
import server

SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>")
TEMPLATE = """{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}<|im_start|>assistant
{# <think> <tool_call> #}"""


def make_tokenizer(folder: Path):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIAL])
    tok.save(str(folder / "tokenizer.json"))
    (folder / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    return tok


class LiveSite:
    def __init__(self, folder: Path, extra_args=(), wait=True):
        self.tok = make_tokenizer(folder)
        cmd = [str(ENGINE_EXE), *extra_args]
        self.front = server.Front(folder, cmd, "forge-glimmer-cpu", folder / "log")
        self.server = server.Server(("127.0.0.1", 0), self.front)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        if wait:
            assert self.front.engine.up.wait(15), "engine failed to become ready"

    def send(self, method: str, path: str, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        try:
            payload = body if body is None or isinstance(body, bytes) else json.dumps(body)
            conn.request(method, path, payload)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()

    def ask(self, **body):
        payload = {"messages": [{"role": "user", "content": "hello world"}], **body}
        status, text = self.send("POST", "/v1/chat/completions", payload)
        return status, text if body.get("stream") and status == 200 else json.loads(text)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.front.engine.stop()


@pytest.fixture
def make_site(tmp_path):
    created = []

    def _make(reply_text=None, extra_args=(), wait=True):
        sub = tmp_path / f"site_{len(created)}"
        sub.mkdir(parents=True, exist_ok=True)
        tok = make_tokenizer(sub)
        args = list(extra_args)
        if reply_text is not None:
            ids = tok.encode(reply_text, add_special_tokens=False).ids
            args += ["--script", ",".join(map(str, ids))]
        site = LiveSite(sub, args, wait=wait)
        created.append(site)
        return site

    yield _make
    for s in created:
        s.close()


def test_engine_health_models_and_capabilities(make_site):
    site = make_site(extra_args=["--ctx", "65536", "--rows", "16", "--window", "2048", "--ring", "2176", "--vocab", "512"])
    status, body = site.send("GET", "/health")
    assert status == 200 and json.loads(body) == {"status": "ok"}
    status, models_raw = site.send("GET", "/v1/models")
    assert status == 200
    data = json.loads(models_raw)["data"][0]
    assert data["context_length"] == 65536
    caps = data["capabilities"]
    assert caps["rows"] == 16 and caps["window"] == 2048 and caps["ring"] == 2176
    assert caps["paged_kv"] is True and caps["spec_draft"] is True and caps["backend"] == "deterministic"


def test_openai_streaming_and_non_streaming_match(make_site):
    expected = "Hello from forge stage 3!"
    site = make_site(reply_text=expected + "<|im_end|>", extra_args=["--vocab", "512", "--ctx", "65536", "--rows", "16"])
    st1, got = site.ask(temperature=0.0, max_tokens=64)
    assert st1 == 200
    assert got["choices"][0]["message"]["content"] == expected
    assert got["choices"][0]["finish_reason"] == "stop"
    assert got["timings"]["kv_bytes"] > 0

    st2, raw = site.ask(temperature=0.0, max_tokens=64, stream=True, stream_options={"include_usage": True})
    assert st2 == 200
    lines = [ln[6:] for ln in raw.split("\n\n") if ln.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(ln) for ln in lines[:-1]]
    streamed = "".join(c["delta"].get("content") or "" for ch in chunks for c in ch["choices"])
    assert streamed == expected
    assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    assert chunks[-1]["timings"]["cache_n"] > 0


def test_prefix_cache_hit_miss_via_real_cpp_engine(make_site):
    site = make_site(reply_text="OK!<|im_end|>", extra_args=["--vocab", "512", "--ctx", "65536", "--rows", "16"])
    prompt_a = "The quick brown fox jumps over the lazy dog. " * 20
    st1, r1 = site.ask(messages=[{"role": "user", "content": prompt_a}], temperature=0.0, max_tokens=10)
    assert st1 == 200 and r1["timings"]["cache_n"] == 0

    st2, r2 = site.ask(messages=[{"role": "user", "content": prompt_a + "And again!"}], temperature=0.0, max_tokens=10)
    assert st2 == 200 and r2["timings"]["cache_n"] > 200

    st3, r3 = site.ask(messages=[{"role": "user", "content": "Completely different prompt."}], temperature=0.0, max_tokens=10)
    assert st3 == 200 and r3["timings"]["cache_n"] < 20


def test_speculative_decode_matches_plain_over_real_ipc(tmp_path):
    make_tokenizer(tmp_path)
    p1 = tmp_path / "spec"
    p2 = tmp_path / "plain"
    p1.mkdir()
    p2.mkdir()
    spec_site = LiveSite(p1, ["--ctx", "4096", "--rows", "16", "--window", "32", "--ring", "64", "--slack", "0", "--vocab", "128"])
    plain_site = LiveSite(p2, ["--ctx", "4096", "--rows", "16", "--window", "32", "--ring", "64", "--slack", "0", "--vocab", "128", "--no-spec"])
    try:
        prompt = "a" * 34
        st1, r1 = spec_site.ask(messages=[{"role": "user", "content": prompt}], temperature=0.7, top_p=0.9, top_k=8, seed=4242, max_tokens=80)
        st2, r2 = plain_site.ask(messages=[{"role": "user", "content": prompt}], temperature=0.7, top_p=0.9, top_k=8, seed=4242, max_tokens=80)
        assert st1 == 200 and st2 == 200
        assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"]
        assert r1["timings"]["drafted"] > 0
        assert r1["timings"]["accepted"] > 0
        assert r1["timings"]["wrapped_rollbacks"] > 0
        assert r2["timings"]["drafted"] == 0
    finally:
        spec_site.close()
        plain_site.close()


def test_mid_stream_crash_recovery_over_real_ipc(make_site, tmp_path):
    mark = tmp_path / "crashed_once"
    site = make_site(reply_text="ABCDEFGHIJKLMNOPQRST<|im_end|>", extra_args=["--vocab", "512", "--fail-after", "5", "--fail-mark", str(mark)])
    st, got = site.ask(temperature=0.0, max_tokens=30)
    assert st == 200
    assert got["choices"][0]["message"]["content"] == "ABCDEFGHIJKLMNOPQRST"
    assert site.front.engine.restarts == 1
    st_m, metrics = site.send("GET", "/metrics")
    assert st_m == 200 and "forge_engine_restarts_total 1" in metrics


def test_context_exceeded_refused_at_64k_boundary(make_site):
    site = make_site(extra_args=["--ctx", "512", "--rows", "16", "--vocab", "512"])
    st, got = site.ask(messages=[{"role": "user", "content": "x" * 600}])
    assert st == 400 and got["error"]["code"] == "context_length_exceeded"


def test_parse_engine_command_helpers():
    cmd = server.parse_engine_command(None, engine_bin=str(ENGINE_EXE), ctx=65536, rows=16, window=2048, ring=2176, backend="deterministic")
    assert cmd == [str(ENGINE_EXE), "--ctx", "65536", "--rows", "16", "--window", "2048", "--ring", "2176", "--backend", "deterministic"]


def _run_ipc(args, lines, timeout=15):
    proc = subprocess.Popen(
        [str(ENGINE_EXE), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = proc.stdout.readline().strip()
        assert ready.startswith("R "), ready
        for ln in lines:
            proc.stdin.write(ln + "\n")
        proc.stdin.write("Q\n")
        proc.stdin.flush()
        rest, err = proc.communicate(timeout=timeout)
        assert proc.returncode == 0, err
        return [ready, *(x for x in rest.splitlines() if x)]
    finally:
        if proc.poll() is None:
            proc.kill()


def _parse_tokens(lines, prefix):
    out = []
    for ln in lines:
        if ln.startswith(prefix + " "):
            out.extend(int(t) for t in ln.split()[1:])
    return out


def _parse_end(lines, prefix):
    hits = [json.loads(ln.split(" ", 1)[1]) for ln in lines if ln.startswith(prefix + " ")]
    assert len(hits) == 1, (prefix, lines)
    return hits[0]


def test_astra_probe2_no_false_wrapped_rollbacks_on_empty_ring_slots():
    out = _run_ipc(["--ring", "2176"], ["G@1 32 0 1 0 42 1 7"])
    end = _parse_end(out, "E@1")
    assert end["predicted_n"] == 32
    assert end["wrapped_rollbacks"] == 0


def test_astra_probe3_cancel_interrupts_active_generation_and_preserves_branch_suffix():
    proc = subprocess.Popen(
        [str(ENGINE_EXE), "--no-spec", "--layers", "32", "--head-dim", "128", "--vocab", "1024"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().startswith("R ")
        proc.stdin.write("G@1 2048 0 1 0 42 1 7\n")
        proc.stdin.flush()
        first_tok = None
        while first_tok is None:
            ln = proc.stdout.readline()
            assert ln, "engine exited before first token"
            if ln.startswith("T@1 "):
                first_tok = ln.strip()
        proc.stdin.write("X@1\nQ\n")
        proc.stdin.flush()
        rest, err = proc.communicate(timeout=15)
        assert proc.returncode == 0, err
        end = _parse_end([ln for ln in rest.splitlines() if ln], "E@1")
        assert 1 <= end["predicted_n"] < 2048
    finally:
        if proc.poll() is None:
            proc.kill()

    out_b1 = _run_ipc(["--no-spec"], ['O@1 {"branches":2}', "X@1.1", "G@1 16 1 1 0 42 1 7"])
    assert _parse_end(out_b1, "E@1.0")["predicted_n"] == 16
    assert _parse_end(out_b1, "E@1.1")["predicted_n"] == 0

    out_b0 = _run_ipc(["--no-spec"], ['O@1 {"branches":2}', "X@1.0", "G@1 16 1 1 0 42 1 7"])
    assert _parse_end(out_b0, "E@1.0")["predicted_n"] == 0
    assert _parse_end(out_b0, "E@1.1")["predicted_n"] == 16

    out_bad = _run_ipc(["--no-spec"], ['O@1 {"branches":2}', "X@1.bogus", "G@1 8 1 1 0 42 1 7"])
    assert _parse_end(out_bad, "E@1.0")["predicted_n"] == 8
    assert _parse_end(out_bad, "E@1.1")["predicted_n"] == 8


def test_astra_probe4_copy_drafting_aligned_after_anchor():
    out = _run_ipc(
        ["--script", "7,8,9,10,11,12,13,14"],
        ["S@1 14 1 2 3 4 5 6 7 8 9 10 11 12 13 14", "G@1 8 0 1 0 42 6 1 2 3 4 5 6"],
    )
    assert _parse_tokens(out, "T@1") == [7, 8, 9, 10, 11, 12, 13, 14]
    end = _parse_end(out, "E@1")
    assert end["predicted_n"] == 8
    assert end["drafted"] == 6
    assert end["accepted"] == 6
    assert end["rollbacks"] == 0


@pytest.mark.parametrize("extra_args", [[], ["--no-spec"]])
def test_astra_probe5_seeded_branch_matches_across_restarts(extra_args):
    from scheduler import lane_seed

    out_full = _run_ipc(extra_args, ['O@1 {"branches":2}', "G@1 8 1 1 0 42 1 7"])
    b0 = _parse_tokens(out_full, "T@1.0")
    b1 = _parse_tokens(out_full, "T@1.1")
    assert len(b0) == 8 and len(b1) == 8 and b0 != b1

    ls1 = lane_seed(42, 1)
    for cut in (0, 1, 3, 5):
        prefix = b1[:cut]
        prompt = " ".join(str(t) for t in [7, *prefix])
        out_retry = _run_ipc(
            extra_args,
            ['O@1 {"branches":1}', f"G@1 {8 - cut} 1 1 0 {ls1} {1 + cut} {prompt}"],
        )
        assert prefix + _parse_tokens(out_retry, "T@1") == b1


def test_server_restart_after_branch_drop_preserves_lane_seed(tmp_path):
    make_tokenizer(tmp_path)
    prompt = server.Prompt(1, "7", [], "")
    job = server.Job(prompt, 8, 1.0, 1.0, 0, 42, branches=2)
    sent = []

    class StubEngine:
        info = {"options": True}
        stops = []
        state = "ready"
        ids = iter(range(1, 10))
        up = threading.Event()
        open = {}
        lock = threading.Lock()

        def say(self, lines, entries=None):
            sent.append(lines)
            return True

    eng = StubEngine()
    eng.up.set()
    run = server.Run(eng, job)
    run.left.discard(0)
    assert run._send()
    from scheduler import lane_seed
    g_line = [ln for ln in sent[0].splitlines() if ln.startswith("G@")][0]
    assert int(g_line.split()[5]) == lane_seed(42, 1)
