import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import cxx

import pytest

HERE = Path(__file__).resolve().parent
CLANG = cxx()
WARN = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-D_CRT_SECURE_NO_WARNINGS", "-DNOMINMAX"]
CORE = HERE.parent / "core"
LANES = [*WARN, "-Wno-unused-function", "-O3", "-march=native", "-DFORGE_LANES=1", "-DFORGE_THIRD=3584", "-DFORGE_THIRD_HEAD=36864", "-DFORGE_FAST_BEND=1", "-I", CORE / "ops/check/lanes", "-I", HERE, "-I", CORE]
pytestmark = pytest.mark.skipif(not CLANG, reason="needs a C++ compiler")

PAPER = r"""
#include "split_engine.hpp"
#include <cassert>
#include <set>
void forge::split::quit(const char* what, int) { throw std::runtime_error(what); }
namespace fixture {
namespace bus { using Card = int; }
struct Memory : forge::split::Memory { int card = -1; };
%s
}
int main() {
    fixture::MarkPaper pool;
    pool.prepare(3, 6, 128);
    pool.ready();
    std::set<uint8_t*> seen;
    for (int i = 0; i < 2; ++i) {
        assert(pool.paper[i].card == (i + 1) * 3);
        for (size_t j = 1; j <= 5; ++j) {
            uint8_t* const p = pool.take(i, 128);
            assert(seen.insert(p).second && pool.paper[i].kept.size() == std::max<size_t>(4, j));
            for (int k = 0; k < 128; ++k) assert(!p[k]);
            p[0] = 1;
        }
    }
    std::puts("OK");
}
"""

CARDS = r"""
struct CPU : DeterministicBackend {
    using DeterministicBackend::DeterministicBackend;
    bool is_batched_gpu() const override { return true; }
    bool supports_fast_path() const override { return true; }
    bool supports_queue_ahead() const override { return true; }
    bool supports_peer_taps() const override { return true; }
    bool marks() const override { return true; }
    void mark(int place) override { std::fprintf(stderr,"MARK %d\n",place); }
    void get_streams(void** a,void** b,int32_t* c) const override { *a=*b=(void*)this; *c=1; }
    int q=0,base=0;
    ForgeHipTopKRow tk[16]{};
    void queue_ahead(int p,int n,bool,bool direct,const ModelKVCache&,int) override {
        if (q || direct || n<2 || n>16) std::abort();
        q=n; base=p;
    }
    const ForgeHipTopKRow* forward_batch_topk(int p,const Tokens& t,const std::vector<int>& pos,const std::vector<int>& parents,const ModelKVCache&,bool direct,bool,int,bool fired,std::vector<float>*) override {
        if (fired!=(q!=0) || (q && (p!=base || (int)t.size()!=q || direct))) std::abort();
        if (p && (!parents.empty() || t.size()==1)) std::fprintf(stderr,"FIRE %d %d %zu %d\n",p,q,t.size(),direct);
        q=0;
        for (size_t i=0;i<t.size();++i) {
            tk[i].count=1; tk[i].ids[0]=100+pos[i]%11; tk[i].logits[0]=10;
        }
        return tk;
    }
    void sync_commit(const std::vector<int>& rows,const std::vector<int>& pos,const ModelKVCache&) override {
        if (rows.size()!=1 || rows.front()!=0 || pos.size()!=1) std::abort();
    }
};
struct Guess : NeuralDrafter {
    const char* name() const override {return "cpu";}
    int context_end() const override {return 0;}
    int window_min() const override {return 0;}
    void reset() override {}
    void rewind(int) override {}
    void ctx_put(int,int,const float*) override {}
    bool supports_peer_runtime() const override {return true;}
    bool marks() const override {return true;}
    float a=0;
    uint32_t b=0;
    void bind_runtime(void*,void*,int,float** f,uint32_t** g) override {*f=&a;*g=&b;}
    void ctx_put_peer(int,int,uint32_t,bool) override {}
    bool draft_block(int,int,DrafterOut& o) override {return collect_block(o);}
    bool submit_block(int,int) override {return true;}
    bool collect_block(DrafterOut& o) override {
        o.top_k=1;
        for (int i=0;i<kDrafterBlock;++i) {
            o.cand[i][0]=5+i; o.unary[i][0]=i>2 ? -1e30f : 1;
        }
        return true;
    }
    void pair_scores(int,const int*,const float*,float*) const override {}
};
"""


def built(tmp_path, source, flags, name):
    exe = tmp_path / (name + ".exe")
    done = subprocess.run([CLANG, *flags, source, "-o", exe], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return exe


def test_short_tails_merges_and_the_note_of_every_card(tmp_path):
    exe = built(tmp_path, HERE / "test_split_tail.cpp", LANES, "tail")
    done = subprocess.run([exe], capture_output=True, text=True, timeout=300)
    assert done.stdout.strip().endswith("OK"), done.stdout + done.stderr


def test_the_first_four_marks_have_their_memory_already(tmp_path):
    text = (HERE / "hip_split_read.cu").read_text(encoding="utf-8")
    paper = text[text.index("constexpr int kMarksAChat"):text.index("constexpr size_t FOLD")] + text[text.index("struct MarkPaper"):text.index('#include "hip_split_backend.cu"')].rsplit("}", 1)[0]
    (tmp_path / "paper.cpp").write_text(PAPER % paper)
    exe = built(tmp_path, tmp_path / "paper.cpp", LANES, "paper")
    done = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "OK", done.stdout + done.stderr


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("queue")
    text = (HERE / "forge_engine.cpp").read_text(encoding="utf-8")
    for old, new in (("class DeterministicBackend final", "class DeterministicBackend"), ("class HipGlimmerBackend final", CARDS + "\nclass HipGlimmerBackend final"), ("return std::make_unique<DeterministicBackend>", "return std::make_unique<CPU>"), ('if (c.backend != "hip") return nullptr;', 'if (c.backend != "hip") return std::make_unique<Guess>();')):
        assert old in text
        text = text.replace(old, new)
    (tmp_path / "queue.cpp").write_text(text, encoding="utf-8")
    return built(tmp_path, tmp_path / "queue.cpp", ["-O2", *WARN, "-I", HERE.parent / "sched", "-I", HERE], "queue")


def written(engine, n, cap, vocab):
    run = subprocess.Popen([engine, "--drafter", "--no-copy", "--slots", "1", "--layers", "4", "--ctx", "128", "--vocab", str(vocab)], env=dict(os.environ, HIP_VISIBLE_DEVICES="-1"), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert run.stdout.readline().startswith("R ")
    run.stdin.write(f"G@1 {cap} 0 1 0 0 {n}" + " 7" * n + "\n")
    run.stdin.flush()
    tokens = []
    for line in run.stdout:
        if line.startswith("T@1 "):
            tokens.extend(map(int, line.split()[1:]))
        if line.startswith("E@1 "):
            answer = json.loads(line.split(" ", 1)[1])
            break
    _, said = run.communicate("Q\n", timeout=10)
    assert run.returncode == 0 and answer["predicted_n"] == len(tokens) == cap and not answer["accepted"], said
    return tokens, [tuple(map(int, x.split()[1:])) for x in said.splitlines() if x.startswith("FIRE ") and int(x.split()[1]) >= n]


@pytest.mark.parametrize("n", [63, 64, 65, 112])
def test_the_last_passes_of_an_answer_are_queued_with_the_rows_they_can_use(engine, n):
    for cap in sorted({2, 3, 4, 8, 9, 16, 17, 32, 128 - n}):
        cap = min(cap, 128 - n)
        glimmer, fires = written(engine, n, cap, 202048)
        other, plain = written(engine, n, cap, 512)
        assert glimmer == other
        for vocab, seen in ((202048, fires), (512, plain)):
            assert len(seen) == cap - 1
            for i, one in enumerate(seen):
                left = cap - i - 1
                queued = min(16, left) if left >= 16 or (left > 1 and vocab == 202048) else 0
                assert one == (n + i, queued, queued or min(3, left), int(left == 1 and (n + i) % 64 != 0))
