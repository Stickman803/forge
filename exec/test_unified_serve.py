import json
import os
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import HOME, cxx

import pytest

EXEC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXEC_DIR))
import pack_glimmer_3card as packer

ENGINE_EXE = Path(os.environ.get("FORGE_ENGINE_EXE", HOME / "serve/forge_engine.exe"))
CLANGXX = cxx()

MOCK_DLL_CPP = r"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#define FORGE_HIP_BUILD_DLL 1
#include "forge_engine_hip_abi.h"

namespace {

constexpr int kLayers = 4;
constexpr int kVocab = 256;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kRows = 16;
constexpr int kPage = 64;
constexpr int kFeat = 5 * 6656;

struct MockEngine {
    int ring = 2176;
    int window = 2048;
    int pool_pages = 1040;
    int sleep_ms = 0;
    std::string trace_path;
    ForgeHipStats stats{};
    std::vector<int32_t> ring_tok;
    std::vector<int32_t> ring_pos;
    std::vector<int32_t> page_tok;
    std::vector<int32_t> page_pos;
    std::vector<int32_t> stage_tok;
    std::vector<int32_t> stage_pos;

    void trace(const char* line) {
        if (trace_path.empty()) return;
        FILE* f = std::fopen(trace_path.c_str(), "ab");
        if (!f) return;
        std::fputs(line, f);
        std::fputc('\n', f);
        std::fclose(f);
    }

    int32_t next_tok(int32_t last_tok, int32_t pos) const {
        return int32_t((uint32_t(last_tok) * 7u + uint32_t(pos) * 3u + 11u) % uint32_t(kVocab));
    }

    void write_logits(float* dst, int32_t last_tok, int32_t pos) const {
        std::fill_n(dst, kVocab, -2.0f);
        dst[next_tok(last_tok, pos)] = 20.0f;
    }

    bool verify_kv(int committed_len, int num_global_pages, const uint32_t* const* pts, char* err, size_t cap) const {
        if (committed_len <= 0) return true;
        const int need_pages = (committed_len + kPage - 1) / kPage;
        if (num_global_pages < need_pages || !pts || !pts[0]) {
            std::snprintf(err, cap, "missing page table committed=%d pages=%d", committed_len, num_global_pages);
            return false;
        }
        for (int p = 0; p < committed_len; ++p) {
            const uint32_t phys = pts[0][p / kPage];
            const size_t idx = size_t(phys) * kPage + size_t(p % kPage);
            if (idx >= page_pos.size() || page_pos[idx] != p) {
                std::snprintf(err, cap, "paged KV mismatch pos=%d phys=%u got=%d", p, phys, idx < page_pos.size() ? page_pos[idx] : -999);
                return false;
            }
        }
        const int lo = std::max(0, committed_len - window);
        for (int p = lo; p < committed_len; ++p) {
            const int s = p % ring;
            if (ring_pos[size_t(s)] != p) {
                std::snprintf(err, cap, "ring KV mismatch pos=%d slot=%d got=%d", p, s, ring_pos[size_t(s)]);
                return false;
            }
        }
        return true;
    }
};

}

extern "C" FORGE_HIP_API int forge_hip_create(const ForgeHipConfig* cfg, void** out_handle, char* err_buf, size_t err_cap) {
    if (!cfg || !out_handle) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "null create args");
        return 1;
    }
    auto* e = new MockEngine();
    e->ring = cfg->ring > 0 ? cfg->ring : 2176;
    e->window = cfg->window > 0 ? cfg->window : 2048;
    e->pool_pages = cfg->pool_pages > 0 ? cfg->pool_pages : 1040;
    if (const char* p = std::getenv("MOCK_HIP_TRACE")) e->trace_path = p;
    if (const char* s = std::getenv("MOCK_PREFILL_CHUNK_MS")) e->sleep_ms = std::atoi(s);
    e->ring_tok.assign(size_t(e->ring), -1);
    e->ring_pos.assign(size_t(e->ring), -1);
    e->page_tok.assign(size_t(e->pool_pages) * kPage, -1);
    e->page_pos.assign(size_t(e->pool_pages) * kPage, -1);
    e->stage_tok.assign(kRows, -1);
    e->stage_pos.assign(kRows, -1);
    *out_handle = e;
    return 0;
}

extern "C" FORGE_HIP_API void forge_hip_destroy(void* handle) {
    delete static_cast<MockEngine*>(handle);
}

extern "C" FORGE_HIP_API int forge_hip_forward(void* handle, const ForgeHipBatch* batch, float* out_logits, char* err_buf, size_t err_cap) {
    if (!handle || !batch) return 1;
    auto* e = static_cast<MockEngine*>(handle);
    if (!e->verify_kv(batch->committed_len, batch->num_global_pages, batch->global_page_tables, err_buf, err_cap)) {
        return 2;
    }
    char line[256];
    std::snprintf(line, sizeof(line),
        "{\"op\":\"forward\",\"committed\":%d,\"rows\":%d,\"direct\":%d,\"pages\":%d,\"pos0\":%d}",
        batch->committed_len, batch->active_rows, batch->commit_direct, batch->num_global_pages,
        batch->active_rows > 0 ? batch->row_pos[0] : -1);
    e->trace(line);
    for (int r = 0; r < batch->active_rows; ++r) {
        const int32_t tok = batch->row_tokens[r];
        const int32_t pos = batch->row_pos[r];
        e->stage_tok[size_t(r)] = tok;
        e->stage_pos[size_t(r)] = pos;
        if (batch->commit_direct) {
            const int wl = batch->write_slots_local[r];
            const int wg = batch->write_slots_global[r];
            e->ring_tok[size_t(wl)] = tok;
            e->ring_pos[size_t(wl)] = pos;
            e->page_tok[size_t(wg)] = tok;
            e->page_pos[size_t(wg)] = pos;
        }
        if (batch->need_logits && out_logits) {
            e->write_logits(out_logits + size_t(r) * kVocab, tok, pos);
        }
    }
    ++e->stats.forwards;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_forward_taps(void* handle, const ForgeHipBatch* batch, float* out_logits, float* out_taps, char* err_buf, size_t err_cap) {
    const int rc = forge_hip_forward(handle, batch, out_logits, err_buf, err_cap);
    if (rc == 0 && out_taps && batch) std::fill_n(out_taps, size_t(batch->active_rows) * kFeat, 0.0f);
    return rc;
}

extern "C" FORGE_HIP_API int forge_hip_forward_topk(void* handle, const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk, int32_t max_k, float* out_taps, char* err_buf, size_t err_cap) {
    if (!handle || !batch) return 1;
    auto* e = static_cast<MockEngine*>(handle);
    if (!e->verify_kv(batch->committed_len, batch->num_global_pages, batch->global_page_tables, err_buf, err_cap)) {
        return 2;
    }
    char line[256];
    std::snprintf(line, sizeof(line),
        "{\"op\":\"forward_topk\",\"committed\":%d,\"rows\":%d,\"direct\":%d,\"pages\":%d,\"pos0\":%d}",
        batch->committed_len, batch->active_rows, batch->commit_direct, batch->num_global_pages,
        batch->active_rows > 0 ? batch->row_pos[0] : -1);
    e->trace(line);
    const int want = std::clamp(int(max_k), 1, 256);
    for (int r = 0; r < batch->active_rows; ++r) {
        const int32_t tok = batch->row_tokens[r];
        const int32_t pos = batch->row_pos[r];
        e->stage_tok[size_t(r)] = tok;
        e->stage_pos[size_t(r)] = pos;
        if (batch->commit_direct) {
            const int wl = batch->write_slots_local[r];
            const int wg = batch->write_slots_global[r];
            e->ring_tok[size_t(wl)] = tok;
            e->ring_pos[size_t(wl)] = pos;
            e->page_tok[size_t(wg)] = tok;
            e->page_pos[size_t(wg)] = pos;
        }
        if (batch->need_logits && out_topk) {
            out_topk[r].count = want;
            out_topk[r].overflow = 0;
            const int32_t best = e->next_tok(tok, pos);
            out_topk[r].ids[0] = best;
            out_topk[r].logits[0] = 20.0f;
            int idx = 1;
            for (int32_t id = 0; idx < want && id < kVocab; ++id) {
                if (id == best) continue;
                out_topk[r].ids[idx] = id;
                out_topk[r].logits[idx] = -2.0f;
                ++idx;
            }
        }
    }
    if (out_taps) std::fill_n(out_taps, size_t(batch->active_rows) * kFeat, 0.0f);
    ++e->stats.forwards;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_queue_ahead(void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, const uint32_t* const*, int32_t, char*, size_t) {
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_fire_topk(void* handle, const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk, int32_t max_k, char* err_buf, size_t err_cap) {
    return forge_hip_forward_topk(handle, batch, out_topk, max_k, nullptr, err_buf, err_cap);
}

extern "C" FORGE_HIP_API int forge_hip_read_taps(void*, const int32_t*, int32_t count, float* out_taps, char*, size_t) {
    if (out_taps && count > 0) std::fill_n(out_taps, size_t(count) * kFeat, 0.0f);
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_push_taps(void*, const int32_t*, int32_t, float*, uint32_t*, uint32_t, char*, size_t) {
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_get_streams(void*, void** hs, void** ts, int32_t* p2p) {
    if (hs) *hs = nullptr;
    if (ts) *ts = nullptr;
    if (p2p) *p2p = 0;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_embed_raw(void*, int32_t, float* out_hidden, char*, size_t) {
    if (out_hidden) std::fill_n(out_hidden, 6656, 0.0f);
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_commit_kv(void* handle, const ForgeHipCommit* c, char*, size_t) {
    if (!handle || !c) return 1;
    auto* e = static_cast<MockEngine*>(handle);
    for (int i = 0; i < c->count; ++i) {
        const int sr = c->src_rows[i];
        const int wl = c->dst_slots_local[i];
        const int wg = c->dst_slots_global[0][i];
        e->ring_tok[size_t(wl)] = e->stage_tok[size_t(sr)];
        e->ring_pos[size_t(wl)] = e->stage_pos[size_t(sr)];
        e->page_tok[size_t(wg)] = e->stage_tok[size_t(sr)];
        e->page_pos[size_t(wg)] = e->stage_pos[size_t(sr)];
    }
    ++e->stats.commits;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_info(void*, ForgeHipInfo* info) {
    if (!info) return 1;
    *info = {};
    info->layers = kLayers;
    info->vocab = kVocab;
    info->kv_heads = kKvHeads;
    info->head_dim = kHeadDim;
    info->rows = kRows;
    info->direct_p2p = 0;
    info->fp16_wire = 1;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_stats(void* handle, ForgeHipStats* stats) {
    if (!handle || !stats) return 1;
    *stats = static_cast<MockEngine*>(handle)->stats;
    return 0;
}

#ifndef MOCK_LEGACY_14
extern "C" FORGE_HIP_API int forge_hip_prefill(void* handle, const ForgeHipPrefillReq* req, float* out_last_logits, ForgeHipPrefillStats* out_stats, char* err_buf, size_t err_cap) {
    if (!handle || !req) return 1;
    auto* e = static_cast<MockEngine*>(handle);
    const int cover = req->start_pos + req->count;
    const int need_pages = (cover + kPage - 1) / kPage;
    if (req->num_global_pages < need_pages || !req->global_page_tables || !req->global_page_tables[0]) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "bad page table in prefill");
        return 2;
    }
    if (!e->verify_kv(req->start_pos, req->num_global_pages, req->global_page_tables, err_buf, err_cap)) return 2;
    const char* const fail_from = std::getenv("MOCK_FAIL_FROM");
    const char* const fail_mark = std::getenv("MOCK_FAIL_MARK");
    bool fails = fail_from && fail_mark && req->start_pos >= std::atoi(fail_from);
    if (fails) {
        if (FILE* f = std::fopen(fail_mark, "rb")) {
            fails = false;
            std::fclose(f);
        } else if (FILE* made = std::fopen(fail_mark, "wb")) std::fclose(made);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int done = 0;
    int chunks = 0;
    int yielded = 0;
    const int max_chunks = req->max_chunks > 0 ? req->max_chunks : (1 << 30);
    while (done < req->count) {
        if (chunks >= max_chunks || (req->cancel_flag && *req->cancel_flag != 0)) {
            yielded = 1;
            break;
        }
        const int take = std::min(128, req->count - done);
        if (e->sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(e->sleep_ms));
        for (int i = 0; i < take; ++i) {
            const int p = req->start_pos + done + i;
            const int32_t tok = req->tokens[done + i];
            const uint32_t phys = req->global_page_tables[0][p / kPage];
            const size_t idx = size_t(phys) * kPage + size_t(p % kPage);
            e->page_tok[idx] = tok;
            e->page_pos[idx] = p;
            e->ring_tok[size_t(p % e->ring)] = tok;
            e->ring_pos[size_t(p % e->ring)] = p;
        }
        done += take;
        ++chunks;
        if (fails && (done + 128 >= req->count || chunks + 1 >= max_chunks)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", std::getenv("MOCK_FAIL_TEXT"));
            return 2;
        }
        if (req->want_logits && done == req->count && out_last_logits) {
            e->write_logits(out_last_logits, req->tokens[req->count - 1], req->start_pos + req->count - 1);
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    char line[256];
    std::snprintf(line, sizeof(line),
        "{\"op\":\"prefill\",\"start_pos\":%d,\"count\":%d,\"want_logits\":%d,\"max_chunks\":%d,\"done\":%d,\"chunks\":%d,\"yielded\":%d,\"pages\":%d}",
        req->start_pos, req->count, req->want_logits, req->max_chunks, done, chunks, yielded, req->num_global_pages);
    e->trace(line);
    if (out_stats) {
        out_stats->tokens_done = done;
        out_stats->chunks_done = chunks;
        out_stats->yielded = yielded;
        out_stats->total_ms = ms;
        out_stats->tok_per_s = ms > 0.0 ? (done / (ms * 1e-3)) : 0.0;
        out_stats->embed_ms = 0.0;
        out_stats->gpu_wait_ms = ms;
        out_stats->logits_ms = 0.0;
    }
    return yielded ? 3 : 0;
}
#endif
"""


def _build_mock_dll(tmp_path, name, legacy=False):
    src = tmp_path / f"{name}.cpp"
    dll = tmp_path / f"{name}.dll"
    src.write_text(MOCK_DLL_CPP, encoding="utf-8")
    cmd = [
        str(CLANGXX),
        "-O2",
        "-std=c++20",
        "-shared",
        f"-I{EXEC_DIR}",
        *(["-DMOCK_LEGACY_14"] if legacy else []),
        str(src),
        "-o",
        str(dll),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return dll


@pytest.fixture(scope="module")
def mock_env(tmp_path_factory):
    base = tmp_path_factory.mktemp("unified_mock")
    hub = base / "hub.pack"
    twin = base / "twin.pack"
    hub.write_bytes(b"h")
    twin.write_bytes(b"t")
    dll15 = _build_mock_dll(base, "mock_unified_15", legacy=False)
    dll14 = _build_mock_dll(base, "mock_legacy_14", legacy=True)
    return {"hub": hub, "twin": twin, "dll15": dll15, "dll14": dll14}


def _read_trace(path):
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _run_engine(dll, mock_env, trace_path, lines, extra_args=(), env_extra=None, timeout=20):
    env = dict(os.environ, MOCK_HIP_TRACE=str(trace_path))
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(
        [
            str(ENGINE_EXE),
            "--backend", "hip",
            "--hip-dll", str(dll),
            "--hub-pack", str(mock_env["hub"]),
            "--twin-pack", str(mock_env["twin"]),
            *extra_args,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        ready = json.loads(proc.stdout.readline()[2:])
        for ln in lines:
            proc.stdin.write(ln + "\n")
        proc.stdin.write("Q\n")
        proc.stdin.flush()
        out, err = proc.communicate(timeout=timeout)
        assert proc.returncode == 0, err
        return ready, [ln for ln in out.splitlines() if ln]
    finally:
        if proc.poll() is None:
            proc.kill()


def _parse_end(lines, prefix):
    hits = [json.loads(ln.split(" ", 1)[1]) for ln in lines if ln.startswith(prefix + " ")]
    assert len(hits) == 1, (prefix, lines)
    return hits[0]


def _parse_toks(lines, prefix):
    out = []
    for ln in lines:
        if ln.startswith(prefix + " "):
            out.extend(int(x) for x in ln.split()[1:])
    return out


def _expected_decode(prompt, n):
    out = []
    tok = prompt[-1]
    pos = len(prompt) - 1
    for _ in range(n):
        tok = (tok * 7 + pos * 3 + 11) % 256
        out.append(tok)
        pos += 1
    return out


def test_prefill_dispatch_ge_128_and_below_128(mock_env, tmp_path):
    t1 = tmp_path / "t1.jsonl"
    p127 = [((i * 5 + 3) % 250) + 1 for i in range(127)]
    ready, out = _run_engine(
        mock_env["dll15"], mock_env, t1,
        [f"G@1 4 0 1 0 42 127 {' '.join(map(str, p127))}"],
    )
    assert ready["prefill_128"] is True
    end = _parse_end(out, "E@1")
    assert end["prefill_tokens"] == 0
    assert end["predicted_n"] == 4
    assert all(r["op"] != "prefill" for r in _read_trace(t1))

    t2 = tmp_path / "t2.jsonl"
    p256 = [((i * 5 + 3) % 250) + 1 for i in range(256)]
    _, out2 = _run_engine(
        mock_env["dll15"], mock_env, t2,
        [f"G@1 4 0 1 0 42 256 {' '.join(map(str, p256))}"],
    )
    end2 = _parse_end(out2, "E@1")
    assert end2["prefill_tokens"] == 256
    assert end2["prefill_chunks"] == 2
    assert end2["prefill_yielded"] is False
    assert end2["predicted_n"] == 4
    pf = [r for r in _read_trace(t2) if r["op"] == "prefill"]
    assert len(pf) == 1 and pf[0]["start_pos"] == 0 and pf[0]["count"] == 256 and pf[0]["want_logits"] == 1


def test_model_kv_cache_sync_to_b16_decode_continuity(mock_env, tmp_path):
    t = tmp_path / "kv.jsonl"
    p320 = [((i * 7 + 1) % 250) + 1 for i in range(320)]
    p320_ext = p320 + [19, 23]
    env = dict(os.environ, MOCK_HIP_TRACE=str(t))
    proc = subprocess.Popen(
        [
            str(ENGINE_EXE),
            "--backend", "hip",
            "--hip-dll", str(mock_env["dll15"]),
            "--hub-pack", str(mock_env["hub"]),
            "--twin-pack", str(mock_env["twin"]),
            "--window", "128",
            "--ring", "256",
            "--slack", "0",
            "--no-spec",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout.readline().startswith("R ")
        proc.stdin.write(f"G@1 12 0 1 0 42 320 {' '.join(map(str, p320))}\n")
        proc.stdin.flush()
        out1 = []
        while True:
            ln = proc.stdout.readline()
            assert ln
            out1.append(ln.strip())
            if ln.startswith("E@1 "):
                break
        proc.stdin.write(f"G@2 6 0 1 0 42 322 {' '.join(map(str, p320_ext))}\nQ\n")
        proc.stdin.flush()
        rest, err = proc.communicate(timeout=20)
        assert proc.returncode == 0, err
        out2 = [ln for ln in rest.splitlines() if ln]
    finally:
        if proc.poll() is None:
            proc.kill()
    e1 = _parse_end(out1, "E@1")
    e2 = _parse_end(out2, "E@2")
    assert "error" not in e1 and "error" not in e2
    assert e1["prefill_tokens"] == 320
    assert _parse_toks(out1, "T@1") == _expected_decode(p320, 12)
    assert e2["cached_n"] == 320
    assert _parse_toks(out2, "T@2") == _expected_decode(p320_ext, 6)
    fwds = [r for r in _read_trace(t) if r["op"] in ("forward", "forward_topk")]
    assert any(r["committed"] == 320 for r in fwds)


def test_cooperative_yield_max_chunks_resume(mock_env, tmp_path):
    t = tmp_path / "mc.jsonl"
    p384 = [((i * 11 + 2) % 250) + 1 for i in range(384)]
    _, out = _run_engine(
        mock_env["dll15"], mock_env, t,
        [f"G@1 4 0 1 0 42 384 {' '.join(map(str, p384))}"],
        extra_args=["--prefill-max-chunks", "1", "--no-spec"],
    )
    end = _parse_end(out, "E@1")
    assert end["prefill_tokens"] == 384
    assert end["prefill_chunks"] == 3
    assert end["prefill_yielded"] is True
    assert _parse_toks(out, "T@1") == _expected_decode(p384, 4)
    pf = [r for r in _read_trace(t) if r["op"] == "prefill"]
    assert [(r["start_pos"], r["count"], r["max_chunks"], r["done"], r["yielded"]) for r in pf] == [
        (0, 384, 1, 128, 1),
        (128, 256, 1, 128, 1),
        (256, 128, 1, 128, 0),
    ]


def test_cooperative_yield_on_cancel_flag_and_resume(mock_env, tmp_path):
    t = tmp_path / "cancel.jsonl"
    p512 = [((i * 13 + 7) % 250) + 1 for i in range(512)]
    env = dict(os.environ, MOCK_HIP_TRACE=str(t), MOCK_PREFILL_CHUNK_MS="40")
    proc = subprocess.Popen(
        [
            str(ENGINE_EXE),
            "--backend", "hip",
            "--hip-dll", str(mock_env["dll15"]),
            "--hub-pack", str(mock_env["hub"]),
            "--twin-pack", str(mock_env["twin"]),
            "--prefill-max-chunks", "16",
            "--no-spec",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        ready = json.loads(proc.stdout.readline()[2:])
        assert ready["prefill_128"] is True
        proc.stdin.write(f"G@1 4 0 1 0 42 512 {' '.join(map(str, p512))}\n")
        proc.stdin.flush()
        time.sleep(0.06)
        proc.stdin.write("X@1\n")
        proc.stdin.flush()
        lines = []
        while True:
            ln = proc.stdout.readline()
            assert ln
            lines.append(ln.strip())
            if ln.startswith("E@1 "):
                break
        e1 = _parse_end(lines, "E@1")
        assert e1["prefill_yielded"] is True
        assert 128 <= e1["prefill_tokens"] < 512
        assert e1["predicted_n"] == 0
        done1 = e1["prefill_tokens"]

        proc.stdin.write(f"G@2 4 0 1 0 42 512 {' '.join(map(str, p512))}\nQ\n")
        proc.stdin.flush()
        rest, err = proc.communicate(timeout=20)
        assert proc.returncode == 0, err
        lines2 = [ln for ln in rest.splitlines() if ln]
        e2 = _parse_end(lines2, "E@2")
        assert e2["cached_n"] == done1
        assert e2["prefill_tokens"] == 512 - done1
        assert _parse_toks(lines2, "T@2") == _expected_decode(p512, 4)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_second_chat_preempts_active_prefill(mock_env, tmp_path):
    t = tmp_path / "preempt.jsonl"
    p1024 = [((i * 3 + 9) % 250) + 1 for i in range(1024)]
    p8 = [10, 11, 12, 13, 14, 15, 16, 17]
    env = dict(os.environ, MOCK_HIP_TRACE=str(t), MOCK_PREFILL_CHUNK_MS="40")
    proc = subprocess.Popen(
        [
            str(ENGINE_EXE),
            "--backend", "hip",
            "--hip-dll", str(mock_env["dll15"]),
            "--hub-pack", str(mock_env["hub"]),
            "--twin-pack", str(mock_env["twin"]),
            "--prefill-max-chunks", "32",
            "--no-spec",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout.readline().startswith("R ")
        proc.stdin.write(f"G@1 2 0 1 0 42 1024 {' '.join(map(str, p1024))}\n")
        proc.stdin.flush()
        time.sleep(0.06)
        t_send2 = time.monotonic()
        proc.stdin.write(f"G@2 2 0 1 0 42 8 {' '.join(map(str, p8))}\nQ\n")
        proc.stdin.flush()
        order = []
        lat2_ms = None
        all_lines = []
        for ln in proc.stdout:
            s = ln.strip()
            all_lines.append(s)
            if s.startswith("E@"):
                key = s.split(" ", 1)[0]
                order.append(key)
                if key == "E@2":
                    lat2_ms = (time.monotonic() - t_send2) * 1000.0
        assert proc.wait(timeout=20) == 0
        assert order == ["E@2", "E@1"]
        assert lat2_ms is not None and lat2_ms < 260.0
        e1 = _parse_end(all_lines, "E@1")
        e2 = _parse_end(all_lines, "E@2")
        assert e1["prefill_yielded"] is True and e1["predicted_n"] == 2
        assert e2["predicted_n"] == 2
        assert _parse_toks(all_lines, "T@2") == _expected_decode(p8, 2)
        assert _parse_toks(all_lines, "T@1") == _expected_decode(p1024, 2)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_legacy_14_export_dll_fallback(mock_env, tmp_path):
    t = tmp_path / "legacy.jsonl"
    p256 = [((i * 5 + 1) % 250) + 1 for i in range(256)]
    ready, out = _run_engine(
        mock_env["dll14"], mock_env, t,
        [f"G@1 4 0 1 0 42 256 {' '.join(map(str, p256))}"],
        extra_args=["--no-spec"],
    )
    assert ready["prefill_128"] is False
    end = _parse_end(out, "E@1")
    assert "error" not in end
    assert end["prefill_tokens"] == 0
    assert end["predicted_n"] == 4
    assert _parse_toks(out, "T@1") == _expected_decode(p256, 4)
    assert all(r["op"] != "prefill" for r in _read_trace(t))


def test_pack_glimmer_3card_split_opt_math(tmp_path):
    f_def, h_def = packer.resolve_splits(False, None, None)
    assert f_def == (8192, 7680, 4096) and sum(f_def) == 19968
    assert h_def == (92288, 69440, 40320) and sum(h_def) == 202048

    f_opt, h_opt = packer.resolve_splits(True, None, None)
    assert f_opt == (7168, 7168, 5632) and sum(f_opt) == 19968
    assert all(x % 256 == 0 for x in f_opt)
    assert h_opt == (78080, 71680, 52288) and sum(h_opt) == 202048
    assert all(x % 64 == 0 for x in h_opt)

    f_pos = 0
    h_pos = 0
    for role in ("hub", "twin", "third"):
        f_sl, h_sl, _, _, _ = packer.role_slices(role, f_opt, h_opt)
        assert f_sl.start == f_pos and h_sl.start == h_pos
        f_pos, h_pos = f_sl.stop, h_sl.stop
    assert f_pos == 19968 and h_pos == 202048

    with pytest.raises(ValueError):
        packer.resolve_splits(False, "7168,7168,5120", None)
    with pytest.raises(ValueError):
        packer.resolve_splits(False, "7100,7168,5700", None)
    with pytest.raises(ValueError):
        packer.resolve_splits(False, None, "78080,71680,50000")
    with pytest.raises(ValueError):
        packer.resolve_splits(False, None, "78048,71712,52288")

    res = subprocess.run(
        [sys.executable, str(EXEC_DIR / "pack_glimmer_3card.py"), "--out-dir", str(tmp_path), "--split-opt", "--print-plan"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    plan = json.loads(res.stdout)
    assert plan["prefix"] == "split3-opt"
    assert plan["f_split"] == [7168, 7168, 5632] and plan["f_total"] == 19968
    assert plan["head_split"] == [78080, 71680, 52288] and plan["head_total"] == 202048


def _long(n):
    return [((i * 7 + 3) % 250) + 1 for i in range(n)]


@pytest.mark.parametrize("more", [120, 400, 2400])
def test_a_failed_read_never_leaves_a_broken_near_window_in_use(mock_env, tmp_path, more):
    first, second = _long(3000), _long(3000 + more + 24)
    env = {**os.environ, "MOCK_HIP_TRACE": str(tmp_path / "t.jsonl"), "MOCK_FAIL_FROM": "2900", "MOCK_FAIL_MARK": str(tmp_path / "failed"), "MOCK_FAIL_TEXT": "hipErrorOutOfMemory"}
    engine = subprocess.Popen(
        [str(ENGINE_EXE), "--backend", "hip", "--hip-dll", str(mock_env["dll15"]), "--hub-pack", str(mock_env["hub"]), "--twin-pack", str(mock_env["twin"]), "--no-spec"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    try:
        engine.stdout.readline()
        out = []
        for number, prompt in ((1, first), (2, second), (3, second)):
            engine.stdin.write(f"G@{number} 4 0 1 0 42 {len(prompt)} {' '.join(map(str, prompt))}" + chr(10))
            engine.stdin.flush()
            while not out or not out[-1].startswith(f"E@{number} "):
                out.append(engine.stdout.readline().strip())
                assert out[-1]
    finally:
        engine.kill()
        engine.wait()
    assert _parse_end(out, "E@2") == {"error": "engine", "message": "hipErrorOutOfMemory"}
    assert _parse_end(out, "E@3").get("error") is None, _parse_end(out, "E@3")
    assert _parse_toks(out, "T@3") == _expected_decode(second, 4)


@pytest.mark.parametrize("why", ["the reader is stuck: the hub did not end a chunk in 4 s", "hipErrorLaunchFailure"])
def test_a_stuck_card_is_told_once_and_the_engine_comes_back(mock_env, tmp_path, monkeypatch, why):
    import queue

    import server

    for name, value in {"MOCK_HIP_TRACE": str(tmp_path / "t.jsonl"), "MOCK_FAIL_FROM": "0", "MOCK_FAIL_MARK": str(tmp_path / "failed"), "MOCK_FAIL_TEXT": why}.items():
        monkeypatch.setenv(name, value)
    codes, gone = [], server.Engine._gone
    monkeypatch.setattr(server.Engine, "_gone", lambda self, code: (codes.append(code), gone(self, code)))
    engine = server.Engine([str(ENGINE_EXE), "--backend", "hip", "--hip-dll", str(mock_env["dll15"]), "--hub-pack", str(mock_env["hub"]), "--twin-pack", str(mock_env["twin"]), "--no-spec"], log=tmp_path / "engine.log")
    try:
        prompt = _long(600)
        for number in (1, 2):
            assert engine.up.wait(20)
            lines = queue.SimpleQueue()
            assert engine.say(f"G@{number} 4 0 1 0 42 600 {' '.join(map(str, prompt))}\n", {number: (lines, {0: 0})})
            got, ended = [], None
            while ended is None:
                _, ids, ended = lines.get(timeout=20)
                got += ids
            if number == 1:
                assert ended == {"error": "engine", "message": why}
                assert lines.get(timeout=20) is None
                assert codes == [77]
            else:
                assert "error" not in ended and got == _expected_decode(prompt, 4)
        assert engine.restarts == 1 and lines.empty()
        assert (tmp_path / "engine.log").read_text().count("forge ends itself, code 77") == 1
    finally:
        engine.stop()
