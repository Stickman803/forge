#include "host_check.hpp"
#include "../../full_layer_glimmer.cuh"
#include "../../full_layer_qwen.cuh"

#include <fstream>
#include <memory>

using namespace forge;
using namespace forge::layer;
using namespace check;

namespace {
constexpr int H = 256, F = 256, B = 4, NE = 32, K = 3;
using S = AttnShape<8, 1, 128>;
using G = Glimmer<B, H, F, S>;
using D = DeltaShape<4, 2, 64, 24>;
using Q = Qwen<B, H, F, NE, K, D>;
using E = Q::E;

struct Fixture {
    std::ifstream in;
    std::ofstream out;
    std::vector<std::vector<uint8_t>> memory;
    Fixture(const char* path, const char* result) : in(path, std::ios::binary), out(result, std::ios::binary) {
        in.exceptions(std::ios::badbit | std::ios::failbit);
        out.exceptions(std::ios::badbit | std::ios::failbit);
    }
    template <class T = float> T* get(size_t n) {
        memory.emplace_back();
        auto* p = aligned<T>(memory.back(), n);
        in.read((char*) p, n * sizeof(T));
        return p;
    }
    template <class T> void send(const T* p, size_t n) { out.write((const char*) p, n * sizeof(T)); }
    Int4 int4(size_t rows, size_t cols) { return {get<uint4>(rows * cols / 32), get<SO>(rows * cols / 256)}; }
    const uint8_t* q5(size_t rows, size_t cols) { return get<uint8_t>(rows * cols / 256 * 176); }
};

void glimmer(Fixture& io) {
    Launch run;
    GlimmerWeights w{io.int4(G::QKV, H), io.int4(H, G::A), io.int4(2 * F, H), io.int4(H, F), io.get(H),
                     io.get(S::HD), io.get(S::HD), io.get(H), io.get(H), io.get(H)};
    auto s = std::make_unique<G::Scratch>();
    float* res = io.get(B * H);
    Buf<float> second(B * H);
    memcpy(second.p, res, sizeof(float) * B * H);
    Buf<u32> k(S::key_words(1)), v(S::value_words(1));
    Buf<float> meta(S::meta_words(1));
    u64 inc[S::HD / 2];
    rope_table(inc, S::HD, 500000);
    u32 pos[B] = {0, 1, 2, 3}, list[] = {0, 1}, anc[B] = {};
    int lo[B] = {}, hi[B] = {0, 1, 2, 3};
    alignas(16) PageRef ref{0, 0, (1u << B) - 1, B};
    Pages p{inc, pos, pos, list, anc, lo, hi, &ref, k, v, meta, 1};
    G::forward<1>(run, w, p, *s, res);
    io.send(s->attn, B * G::A);
    io.send(res, B * H);
    G::forward<2>(run, w, p, *s, second);
    expect("Glimmer FFN R=1 and R=2, bit for bit", memcmp(res, second.p, sizeof(float) * B * H) == 0);
}

void qwen(Fixture& io) {
    Launch run;
    QwenWeights w{io.get(H), io.get(H), io.get(2 * D::VH * H), io.get(D::ROW * kTaps), io.get(D::VH),
                  io.get(D::VH), io.get(D::S), io.get(H), io.q5(D::ROW, H), io.q5(Q::A, H), io.q5(H, Q::A),
                  io.get<uint8_t>(NE * H / 32 * 34), io.q5(2 * F, H), io.q5(H, F)};
    Buf<u32> where(NE * 2);
    for (int i = 0; i < NE * 2; ++i) where[i] = i / 2;
    Experts e{where, io.get<u32>(NE * E::A_BYTES / 4), io.get<u32>(NE * E::B_BYTES / 4)};
    const Chain<B> chain;
    auto s = std::make_unique<Q::Scratch>();
    Buf<float> state(D::state_words()), past(D::past_words()), second(B * H);
    Buf<u32> half(D::half_words());
    State st{state, past, half};
    auto peer = std::make_unique<Q::Shard>();
    for (int step = 0; step < 2; ++step) {
        float* res = io.get(B * H);
        Q::mixer(run, w, st, &chain, *s, res);
        io.send(s->mixer, B * Q::A);
        io.send(s->input.pick, Q::N);
        io.send(s->input.weight, Q::N);
        io.send(state.p, state.n);
        memcpy(second.p, res, sizeof(float) * B * H);
        Q::experts(run, e, s->input, s->local);
        Q::shared(run, w, *s);
        Q::finish(run, *s, res, nullptr);
        io.send(s->local.partial, B * H);
        io.send(res, B * H);
        Buf<u32> home(NE * 2, 0xff), away(NE * 2, 0xff);
        int found = 0;
        for (u32 x : s->input.pick)
            if (home[x * 2] == kNotHeld && away[x * 2] == kNotHeld) {
                auto& side = found++ % 2 ? away : home;
                side[x * 2] = side[x * 2 + 1] = x;
            }
        Q::experts(run, {home, e.a, e.b}, s->input, s->local);
        Q::experts(run, {away, e.a, e.b}, s->input, *peer);
        expect("Qwen resident experts cover every token/pick once", s->local.head.pairs && peer->head.pairs &&
               s->local.head.pairs + peer->head.pairs == Q::N);
        Q::finish(run, *s, second, peer->partial);
        Worst split;
        for (size_t i = 0; i < second.n; ++i) split.see(second[i], res[i]);
        report("Qwen peer partials against all-local", split, 1e-5);
    }
}
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Fixture io(argv[1], argv[2]);
    glimmer(io);
    qwen(io);
    return bad ? 1 : 0;
}
