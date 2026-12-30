#pragma once
#include "../core/split_glimmer.cuh"
#include "../mem/card_memory.hpp"
#include "pack_file.hpp"
#include <future>
#ifndef FORGE_LANES
#include "../core/bus_select.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::split {

[[noreturn]] void quit(const char* what, int code = 2);

#ifndef FORGE_THIRD
#define FORGE_THIRD 0
#endif
#ifndef FORGE_THIRD_HEAD
#define FORGE_THIRD_HEAD 0
#endif
constexpr int F = 19968, F3 = FORGE_THIRD, F1 = (F - F3) / 2, FH = F / 2;
static_assert(F3 % 512 == 0 && F3 < F && FORGE_THIRD_HEAD % 64 == 0 && (F3 || !FORGE_THIRD_HEAD));
constexpr int V_ALL = 202048, LAYERS = 52, MOST_CHUNKS = 16, RUN_PAGES = 16, RUNS_SHORT = 12, VH = V_ALL / 2, V3 = FORGE_THIRD_HEAD, V1 = VH - V3 / 2, TAPS = 5, TAPPED[TAPS] = {1, 13, 25, 37, 49};
constexpr u32 area(int row) { return (u32) (B * (row + row / 64) + B * kFlag); }
constexpr u32 AT_XA = 0, AT_XO = AT_XA + area(Half<H>::ROW), AT_XF = AT_XO + area(Half<2 * HALF_A>::ROW), AT_XD = AT_XF + area(Half<H>::ROW),
              WIRE_WORDS = AT_XD + area(Part<F1>::ROW), AT_S1 = 0, AT_S2 = AT_S1 + area(0), NORM_WORDS = AT_S2 + area(0);
constexpr u32 FAR_X[2] = {0, area(Half<H>::ROW)}, FAR_D = 2 * FAR_X[1], FAR_STOP = FAR_D + 2 * SUM_AREA, FAR_WORDS = FAR_STOP + 64;

#ifndef FORGE_LANES
void ok(hipError_t e) {
    if (e != hipSuccess) quit(hipGetErrorName(e));
}
[[maybe_unused]] static const bool packed = (arena::habit = {(size_t) 8 << 20, 4096}, true);
#endif
using Memory = CardMemory<MemoryRules{SIZE_MAX}>;
#ifdef FORGE_LANES
struct Hoist {
    std::vector<uint8_t> all;
    uint8_t* room;
    explicit Hoist(size_t most) : all(most), room(all.data()) {}
    void send(const Memory&, int, void* to, const void* from, size_t n) { std::memcpy(to, from, n); }
    void land() {}
};
#else
struct Hoist {
    hipStream_t lane[3] = {};
    int dev[3] = {};
    uint8_t* room = nullptr;
    explicit Hoist(size_t most) { ok(hipHostMalloc((void**) &room, most, hipHostMallocPortable)); }
    Hoist(const Hoist&) = delete;
    ~Hoist() {
        for (int i = 0; i < 3; ++i)
            if (lane[i]) {
                (void) hipSetDevice(dev[i]);
                (void) hipStreamSynchronize(lane[i]);
                (void) hipStreamDestroy(lane[i]);
            }
        (void) hipHostFree(room);
    }
    void send(const Memory& m, int card, void* to, const void* from, size_t n) {
        m.here();
        if (!lane[card]) {
            dev[card] = m.card.dev;
            ok(hipStreamCreate(&lane[card]));
        }
        ok(hipMemcpyAsync(to, from, n, hipMemcpyHostToDevice, lane[card]));
    }
    void land() {
        for (int i = 0; i < 3; ++i)
            if (lane[i]) {
                ok(hipSetDevice(dev[i]));
                ok(hipStreamSynchronize(lane[i]));
            }
    }
};
#endif

struct Weights {
    Int4 a, o, f, d;
    const float *pre, *post_attn, *ffn, *post_ffn;
    u32 *keys, *values, *pages;
    float* meta;
    int fresh_page;
};
struct Side {
    Memory mem;
    Launch run;
    std::vector<Weights> layer;
    std::vector<float> norms;
    Int4 head;
    const float* last_norm = nullptr;
    u32 *xa, *xf, *xo, *xd;
    u32 *q, *weights;
    float *tops, *sums, *part, *total, *q_scale;
    float2* totals;
    ops::PageRef* refs;
    u32* ref_list;
    int *lowest, *highest;
    float *raw, *oo, *of, *od, *res, *trace = nullptr, *given = nullptr, *logits = nullptr, *taps = nullptr;
    float *best = nullptr, *cut, *team_tops, *ranked_values, *dev_ranked_values = nullptr;
    u32 *ask, *told, *rank_count, *ranked, *ranked_ids, *dev_ranked_ids = nullptr;
    u64* inc;
    V *rx, *tx, *rx_stop, *tx_stop;
    V *norm_rx = nullptr, *norm_tx = nullptr;
    u32 *ledger, *ready;
    u32 *stamps = nullptr, *clock = nullptr, *order = nullptr;
    std::vector<const char*> marks;
    u32 taken = 0, summed = 0;
    int own = 0, ring = 0;
    bool relay_far = false;
    V *away = nullptr, *far_rx_stop = nullptr, *far_tx_stop = nullptr;

    template <class... A> void go_here(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        run(blocks, threads, kernel, args...);
    }
    template <class... A> void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
#ifndef FORGE_LANES
        mem.here();
#endif
        run(blocks, threads, kernel, args...);
    }
    void mark_here(const char* name) {
#ifndef FORGE_LANES
        if (!stamps) return;
        go_here(1, 32, stamp, stamps + 2 * marks.size());
        marks.push_back(name);
#else
        (void) name;
#endif
    }
    void mark(const char* name) {
#ifndef FORGE_LANES
        if (!stamps) return;
        mem.here();
        mark_here(name);
#else
        (void) name;
#endif
    }
};

struct Sheet {
    static constexpr size_t CODE = 32 * 16, SCALE = 32 * 4;
    uint8_t *codes, *scales;
    int rows, cols;

    static constexpr size_t code_bytes(size_t rows, size_t cols) { return rows * cols / 2; }
    static constexpr size_t scale_bytes(size_t rows, size_t cols) { return rows * cols / 64; }
    static constexpr size_t bytes(size_t rows, size_t cols) { return code_bytes(rows, cols) + scale_bytes(rows, cols); }
    static Sheet at(uint8_t* p, int rows, int cols) { return {p, p + code_bytes(rows, cols), rows, cols}; }
    size_t steps() const { return (size_t) cols / 32; }
    size_t groups() const { return (size_t) cols / 256; }
    void take_rows(int to, const Sheet& p, int from, int count) const {
        for (size_t s = 0; s < steps(); ++s) std::memcpy(codes + (s * rows + to) * 16, p.codes + (s * p.rows + from) * 16, (size_t) count * 16);
        std::memcpy(scales + to / 32 * groups() * SCALE, p.scales + from / 32 * groups() * SCALE, count / 32 * groups() * SCALE);
    }
    void take_block(int row, int col, const Sheet& p, int from_col, int count) const {
        for (int s = 0; s < count / 32; ++s) std::memcpy(codes + ((size_t) (col / 32 + s) * rows + row) * 16, p.codes + (size_t) (from_col / 32 + s) * p.rows * 16, (size_t) p.rows * 16);
        for (int r = 0; r < p.rows / 32; ++r) std::memcpy(scales + ((row / 32 + r) * groups() + col / 256) * SCALE, p.scales + (r * p.groups() + from_col / 256) * SCALE, (size_t) count / 256 * SCALE);
    }
};

struct Plain {
    int rows, cols;
    std::vector<uint8_t> codes, scales;
    size_t steps() const { return (size_t) cols / 32; }
    size_t groups() const { return (size_t) cols / 256; }
    Plain(int rows_, int cols_) : rows(rows_), cols(cols_), codes(Sheet::code_bytes(rows, cols)), scales(Sheet::scale_bytes(rows, cols)) {}
};
inline int token_of(int own, int row) { return own < 2 ? own * VH + row : row < V3 / 2 ? V1 + row : VH + V1 + row - V3 / 2; }
inline int vocabulary(int own) { return own < 2 ? V1 : V3; }

void room_for_answers(Side& s) {
    Memory& m = s.mem;
    s.logits = m.get<float>((size_t) B * vocabulary(s.own));
    s.cut = m.get<float>(B);
    s.rank_count = m.get<u32>(B);
    s.team_tops = m.get<float>(B * TEAMS);
    s.dev_ranked_ids = m.get<u32>(B * RANKED);
    s.dev_ranked_values = m.get<float>(B * RANKED);
    s.best = m.shared<float>(2 * B);
    s.ranked = m.shared<u32>(B);
    s.ranked_ids = m.shared<u32>(B * RANKED);
    s.ranked_values = m.shared<float>(B * RANKED);
}
void room_for_passes(Side& s, int layers, int ring, int pool, bool study) {
    Memory& m = s.mem;
    s.xa = m.get<u32>(2 * Half<H>::WORDS);
    s.xf = m.get<u32>(2 * Half<H>::WORDS);
    s.xo = m.get<u32>(2 * Half<2 * HALF_A>::WORDS);
    s.xd = m.get<u32>(2 * Part<F1>::WORDS);
    s.raw = m.get<float>((size_t) PARTS_A * B * ROWS_A);
    s.q = m.get<u32>(B * HALF_A / 2);
    const size_t blocks = ring / BLOCK + 1, entries = refs_of(pool), runs = std::max<size_t>(MOST_CHUNKS, entries / RUN_PAGES + 1);
    s.weights = m.get<u32>(blocks * QH * 16 * B);
    s.tops = m.get<float>(blocks * QH * B);
    s.sums = m.get<float>(blocks * QH * B);
    s.part = m.get<float>(runs * QH * B * HD);
    s.totals = m.get<float2>(runs * QH * B);
    s.q_scale = m.get<float>(QH * B);
    s.refs = m.get<ops::PageRef>(2 * entries);
    s.ref_list = m.get<u32>(8);
    s.lowest = m.get<int>(B);
    s.highest = m.get<int>(B);
    const std::vector<int> all(B, EVERY);
    m.put(s.highest, all.data(), B * 4);
    s.total = m.get<float>((size_t) MOST_CHUNKS * QH * B);
    s.oo = m.get<float>((size_t) PARTS_O * B * HH);
    s.of = m.get<float>((size_t) B * 2 * F1);
    s.od = m.get<float>((size_t) (PARTS_D + (F3 > 0)) * B * HH);
    s.res = m.get<float>(B * HH);
    s.ledger = m.get<u32>(4);
    s.ready = m.get<u32>(64);
    s.ask = m.get<u32>(ASK_WORDS);
    s.order = m.get<u32>(ORDER_WORDS);
    s.told = m.shared<u32>(32);
    if (study) {
        s.trace = m.get<float>((size_t) layers * B * HH);
        s.given = m.get<float>((size_t) layers * B * HH);
    } else s.taps = m.get<float>((size_t) B * TAPS * HH);
    u64 inc[HD / 2];
    rope_table(inc, HD, 500000);
    s.inc = m.get<u64>(HD / 2);
    m.put(s.inc, inc, sizeof inc);
}
inline Int4 blank(Memory& m, size_t rows, size_t cols) {
    const uint4* const codes = m.get<uint4>(rows * cols / 32);
    return {codes, m.get<SO>(rows * cols / 256)};
}
void rooms(Side& s, int layers, int ring, int pool, bool study) {
    Memory& m = s.mem;
    s.ring = ring;
    s.norms.resize((size_t) layers * 4 * HH);
    for (int l = 0; l < layers; ++l) {
        Weights w{};
        w.a = blank(m, ROWS_A, H);
        w.o = blank(m, HH, 2 * HALF_A);
        w.f = blank(m, 2 * F1, H);
        w.d = blank(m, HH, 2 * F1);
        for (const float** p : {&w.pre, &w.post_attn, &w.ffn, &w.post_ffn}) *p = m.get<float>(HH);
        const bool local = l % 4 != 3;
        w.fresh_page = (local ? ring : pool) / PAGE;
        const size_t kw = Whole::key_words(w.fresh_page + 1), vw = Whole::value_words(w.fresh_page + 1), mw = Whole::meta_words(w.fresh_page + 1);
        w.keys = local ? m.apart<u32>(kw) : m.get<u32>(kw);
        w.values = local ? m.apart<u32>(vw) : m.get<u32>(vw);
        w.meta = local ? m.apart<float>(mw) : m.get<float>(mw);
        w.pages = local ? nullptr : m.apart<u32>(w.fresh_page);
        s.layer.push_back(w);
    }
    if (layers == LAYERS) {
        s.last_norm = m.get<float>(HH);
        s.head = blank(m, V1, H);
        room_for_answers(s);
    }
    room_for_passes(s, layers, ring, pool, study);
    m.settle();
}
void third_rooms(Side& s, int layers) {
    Memory& m = s.mem;
    for (int l = 0; l < layers; ++l) {
        Weights w{};
        w.f = blank(m, 2 * F3, H);
        w.d = blank(m, H, F3);
        s.layer.push_back(w);
    }
    if (layers == LAYERS && V3) {
        s.head = blank(m, V3, H);
        room_for_answers(s);
    }
    s.xf = m.get<u32>(2 * Half<H>::WORDS);
    s.xd = m.get<u32>(Part<F3 ? F3 : 256>::WORDS);
    s.of = m.get<float>((size_t) B * 2 * F3);
    s.od = m.get<float>((size_t) PARTS_FAR * B * H);
    s.ledger = m.get<u32>(4);
    s.ready = m.get<u32>(64);
    s.told = m.shared<u32>(32);
    m.settle();
}

struct Copies {
    virtual ~Copies() = default;
    virtual void* on(int card, const void* original) const = 0;
};
using MakeCopies = std::function<std::shared_ptr<Copies>()>;

struct Loader {
    static constexpr size_t A = Sheet::bytes(ROWS_A, H), O = Sheet::bytes(HH, 2 * HALF_A), UP = Sheet::bytes(2 * FH, H), DOWN = Sheet::bytes(HH, F), NORM = HH * 4,
                            LAYER = A + O + UP + DOWN + 4 * NORM, HEAD = Sheet::bytes(VH, H);
    static constexpr int SLICES = 8, STEPS = H / 32 / SLICES;
    static_assert(H / 32 % SLICES == 0);
    static constexpr size_t SLICE = (size_t) STEPS * VH * 16, MOST = 2 * std::max({A + O + 4 * NORM, UP, DOWN, SLICE, Sheet::scale_bytes(VH, H) + NORM});
    enum Kind { ATTENTION, FEED_UP, FEED_DOWN, HEAD_CODES, HEAD_SCALES };
    struct Job {
        Kind kind;
        int at;
    };
    Side* card[3];
    const PacedFile files[2];
    int layers;
    std::shared_ptr<Copies> copies;
    std::shared_future<void> open;
    std::vector<Job> jobs;
    std::atomic<size_t> next{0};

    struct Hand {
        Loader& to;
        std::vector<uint8_t> in = std::vector<uint8_t>(MOST);
        Hoist out{MOST};
        explicit Hand(Loader& to_) : to(to_) {}

        uint8_t* read(int own, uint64_t at, uint8_t* p, size_t n) {
            to.files[own].read(at, p, n);
            return p;
        }
        void send(int own, const void* place, const void* from, size_t n) {
            if (!n) return;
            out.send(to.card[own]->mem, own, (void*) place, from, n);
            if (!to.copies) return;
            for (int c = 0; c < 3; ++c)
                if (void* const also = to.copies->on(c, place)) out.send(to.card[c]->mem, c, also, from, n);
        }
        void send(int own, const Int4& place, const Sheet& from) {
            send(own, place.codes, from.codes, Sheet::code_bytes(from.rows, from.cols));
            send(own, place.scales, from.scales, Sheet::scale_bytes(from.rows, from.cols));
        }
        void attention(int l) {
            uint8_t* p = out.room;
            uint8_t* at[2][2];
            for (int own = 0; own < 2; ++own) {
                at[own][0] = read(own, l * LAYER, p, A + O);
                at[own][1] = read(own, l * LAYER + A + O + UP + DOWN, p + A + O, 4 * NORM);
                p += A + O + 4 * NORM;
            }
            to.open.get();
            for (int own = 0; own < 2; ++own) {
                const Weights& w = to.card[own]->layer[l];
                send(own, w.a, Sheet::at(at[own][0], ROWS_A, H));
                send(own, w.o, Sheet::at(at[own][0] + A, HH, 2 * HALF_A));
                std::memcpy(&to.card[own]->norms[(size_t) l * 4 * HH], at[own][1], 4 * NORM);
                int k = 0;
                for (const float* n : {w.pre, w.post_attn, w.ffn, w.post_ffn}) send(own, n, at[own][1] + NORM * k++, NORM);
            }
        }
        void feed_up(int l) {
            const Sheet kept[2] = {Sheet::at(out.room, 2 * F1, H), Sheet::at(out.room + Sheet::bytes(2 * F1, H), 2 * F1, H)}, spare = Sheet::at(out.room + 2 * Sheet::bytes(2 * F1, H), 2 * F3, H);
            for (int own = 0; own < 2; ++own) {
                const Sheet all = Sheet::at(read(own, l * LAYER + A + O, in.data() + own * UP, UP), 2 * FH, H);
                for (int part = 0; part < 2; ++part) {
                    kept[own].take_rows(part * F1, all, part * FH, F1);
                    if (F3) spare.take_rows(part * F3 + own * (F3 / 2), all, part * FH + F1, F3 / 2);
                }
            }
            to.open.get();
            for (int own = 0; own < 2; ++own) send(own, to.card[own]->layer[l].f, kept[own]);
            if (F3) send(2, to.card[2]->layer[l].f, spare);
        }
        void feed_down(int l) {
            const Sheet kept[2] = {Sheet::at(out.room, HH, 2 * F1), Sheet::at(out.room + Sheet::bytes(HH, 2 * F1), HH, 2 * F1)}, spare = Sheet::at(out.room + 2 * Sheet::bytes(HH, 2 * F1), H, F3);
            for (int own = 0; own < 2; ++own) {
                const Sheet all = Sheet::at(read(own, l * LAYER + A + O + UP, in.data() + own * DOWN, DOWN), HH, F);
                for (int half = 0; half < 2; ++half) {
                    kept[own].take_block(0, half * F1, all, half * FH, F1);
                    if (F3) spare.take_block(own * HH, half * (F3 / 2), all, half * FH + F1, F3 / 2);
                }
            }
            to.open.get();
            for (int own = 0; own < 2; ++own) send(own, to.card[own]->layer[l].d, kept[own]);
            if (F3) send(2, to.card[2]->layer[l].d, spare);
        }
        void head_codes(int slice) {
            constexpr size_t KEPT = (size_t) STEPS * V1 * 16, SPARE = (size_t) STEPS * V3 * 16;
            uint8_t *const kept[2] = {out.room, out.room + KEPT}, *const spare = out.room + 2 * KEPT;
            for (int own = 0; own < 2; ++own) {
                const uint8_t* const all = read(own, to.layers * LAYER + NORM + slice * SLICE, in.data() + own * SLICE, SLICE);
                for (size_t s = 0; s < STEPS; ++s) {
                    std::memcpy(kept[own] + s * V1 * 16, all + s * VH * 16, (size_t) V1 * 16);
                    std::memcpy(spare + (s * V3 + own * (V3 / 2)) * 16, all + (s * VH + V1) * 16, (size_t) V3 / 2 * 16);
                }
            }
            to.open.get();
            for (int own = 0; own < 2; ++own) send(own, (const uint8_t*) to.card[own]->head.codes + slice * KEPT, kept[own], KEPT);
            if (V3) send(2, (const uint8_t*) to.card[2]->head.codes + slice * SPARE, spare, SPARE);
        }
        void head_scales() {
            constexpr size_t ALL = Sheet::scale_bytes(VH, H), KEPT = Sheet::scale_bytes(V1, H), SPARE = Sheet::scale_bytes(V3 / 2, H);
            uint8_t* at[2];
            for (int own = 0; own < 2; ++own) {
                at[own] = out.room + own * (ALL + NORM);
                read(own, to.layers * LAYER, at[own], NORM);
                read(own, to.layers * LAYER + NORM + Sheet::code_bytes(VH, H), at[own] + NORM, ALL);
            }
            to.open.get();
            for (int own = 0; own < 2; ++own) {
                send(own, to.card[own]->last_norm, at[own], NORM);
                send(own, to.card[own]->head.scales, at[own] + NORM, KEPT);
                if (V3) send(2, (const uint8_t*) to.card[2]->head.scales + own * SPARE, at[own] + NORM + KEPT, SPARE);
            }
        }
        void work() {
            for (size_t i; (i = to.next.fetch_add(1)) < to.jobs.size();) {
                const Job j = to.jobs[i];
                if (j.kind == ATTENTION) attention(j.at);
                else if (j.kind == FEED_UP) feed_up(j.at);
                else if (j.kind == FEED_DOWN) feed_down(j.at);
                else if (j.kind == HEAD_CODES) head_codes(j.at);
                else head_scales();
                out.land();
            }
        }
    };

    Loader(Side& hub, const std::string& one, Side& twin, const std::string& two, Side* small, int layers_) : card{&hub, &twin, small}, files{PacedFile(one), PacedFile(two)}, layers(layers_) {
        for (const PacedFile& f : files)
            if (layers == LAYERS ? f.size() != layers * LAYER + NORM + HEAD : f.size() < layers * LAYER) quit("the weight file has another length than the model");
        for (int l = 0; l < layers; ++l)
            for (Kind k : {ATTENTION, FEED_UP, FEED_DOWN}) jobs.push_back({k, l});
        if (layers < LAYERS) return;
        for (int i = 0; i < SLICES; ++i) jobs.push_back({HEAD_CODES, i});
        jobs.push_back({HEAD_SCALES, 0});
    }
    void run(int ring, int pool, bool study, const MakeCopies& make, int hands = 5) {
        open = std::async(std::launch::async, [&] {
            std::vector<std::future<void>> cards;
            for (int own = 0; own < 2; ++own) cards.push_back(std::async(std::launch::async, [&, own] { rooms(*card[own], layers, ring, pool, study); }));
            if (F3) third_rooms(*card[2], layers);
            for (std::future<void>& c : cards) c.get();
            if (make) copies = make();
        }).share();
        std::vector<std::future<void>> crew;
        for (int h = 0; h < hands; ++h)
            crew.push_back(std::async(std::launch::async, [this] {
                try {
                    Hand(*this).work();
                } catch (...) {
                    next = jobs.size();
                    throw;
                }
            }));
        for (std::future<void>& c : crew) c.wait();
        open.wait();
        for (std::future<void>& c : crew) c.get();
        open.get();
    }
};
void load_split(Side& hub, const std::string& one, Side& twin, const std::string& two, Side* small, int layers, int ring, int pool, bool study, const MakeCopies& make = {}) {
    if (F3 && !small) quit("this build wants the third card");
    Loader(hub, one, twin, two, small, layers).run(ring, pool, study, make);
}
void join_norms(Side* const (&side)[2], V* wire) {
    side[0]->norm_rx = side[1]->norm_tx = wire;
    side[1]->norm_rx = side[0]->norm_tx = wire + NORM_WORDS;
}
void join_third(Side& third, Side* const (&side)[2], V* wire) {
    third.away = wire;
    third.far_rx_stop = wire + FAR_STOP;
    third.far_tx_stop = wire + FAR_STOP + 32;
    for (Side* s : side) {
        s->away = wire;
        s->far_rx_stop = third.far_tx_stop;
        s->far_tx_stop = third.far_rx_stop;
    }
}

void take_rows(Side& s, int count, float* to) {
    const size_t rows = vocabulary(s.own);
    std::vector<float> part(count * rows);
    s.mem.take(part.data(), s.logits, part.size() * 4);
    const size_t run = s.own < 2 ? rows : rows / 2;
    for (int b = 0; b < count; ++b)
        for (size_t r = 0; r < rows; r += run) std::memcpy(to + (size_t) b * V_ALL + token_of(s.own, (int) r), part.data() + b * rows + r, run * 4);
}

inline bool stopped(const volatile u32* note, u32 first, u32 epoch) { return note[0] - first <= epoch - first; }
inline std::string stops(const std::vector<Side*>& all, u32 first, u32 epoch) {
    static constexpr const char* WHO[3] = {"hub", "twin", "third card"};
    std::string said;
    for (const Side* s : all) {
        const volatile u32* const note = s->told;
        said += (said.empty() ? "" : "; ") + std::string(WHO[s->own]);
        if (note[16] != epoch) {
            said += " did not end";
            continue;
        }
        if (stopped(note, first, epoch)) said += " reason " + std::to_string(note[1]) + ", layer " + std::to_string((int) (note[2] - epoch)) + ", site " + std::to_string(note[3]);
        else said += " no stop";
        if (note[4 + LATE]) said += ", a product waited in vain for its other half";
    }
    return said;
}
inline void all_went_on(const std::vector<Side*>& all, u32 first, u32 epoch, const char* what) {
    if (std::none_of(all.begin(), all.end(), [&](const Side* s) { return stopped(s->told, first, epoch) || s->told[4 + LATE]; })) return;
    const std::string said = what + (": " + stops(all, first, epoch));
    std::fprintf(stderr, "forge %s\n", said.c_str());
    std::fflush(stderr);
    throw std::runtime_error(said);
}

#ifndef FORGE_LANES
hipStream_t stream_on(const Memory& m) {
    hipStream_t s = nullptr;
    m.here();
    ok(hipStreamCreate(&s));
    return s;
}
void until_done(const std::vector<Side*>& all, u32 first, u32 epoch) {
    const auto from = std::chrono::steady_clock::now();
    for (Side* s : all) {
        s->mem.here();
        for (u32 i = 1; *(const volatile u32*) (s->told + 16) != epoch; ++i) {
            if (i % 65536 == 0) {
                const hipError_t e = hipStreamQuery(s->run.stream);
                if (e == hipSuccess) break;
                if (e != hipErrorNotReady) ok(e);
                if (std::chrono::steady_clock::now() - from > std::chrono::seconds(20)) quit(("a pass did not end in 20 s: " + stops(all, first, epoch)).c_str(), 3);
            }
            _mm_pause();
        }
    }
}
#endif

#ifndef FORGE_LANES
struct Ahead {
    enum Stage { IDLE, WAITING, READING, FLYING };
    std::vector<Side*> cards;
    hipStream_t lane[3] = {};
    V* gates = nullptr;
    u32 *say = nullptr, key = 0;
    Stage stage = IDLE;
    std::chrono::steady_clock::time_point since;

    void furnish(const std::vector<Side*>& all) {
        cards = all;
        say = cards[0]->mem.shared<u32>(ORDER_WORDS);
        gates = (V*) cards[0]->mem.shared<u32>(32);
        for (Side* s : cards) lane[s->own] = stream_on(s->mem);
    }
    void shut(Side& s, int which) { s.go(1, 32, gate, gates + 16 * which, key); }
    void swap() {
        for (Side* s : cards) std::swap(s->run.stream, lane[s->own]);
    }
    void open(int which) {
        _mm_sfence();
        gates[16 * which] = key;
        _mm_sfence();
    }
    void stand_down() {
        if (stage == IDLE) return;
        open(0);
        open(1);
        for (Side* s : cards) {
            s->mem.here();
            ok(hipStreamSynchronize(lane[s->own]));
        }
        stage = IDLE;
    }
    bool ready(Stage most) {
        if (stage != IDLE && stage <= most && std::chrono::steady_clock::now() - since < std::chrono::milliseconds(500)) return true;
        stand_down();
        return false;
    }
};
#endif

struct Ask {
    int filled, reach, want, ring_at = 0, book_at = 0, filled_two = 0, ring_at_two = 0, book_at_two = 0, cut = 0, active_rows = B;
};
struct Runs {
    int entries, span, runs;
    Runs(int filled, int reach) : entries(refs_of(filled, refs_from(filled, reach))), span(std::clamp((entries + RUNS_SHORT - 1) / RUNS_SHORT, 1, RUN_PAGES)), runs((entries + span - 1) / span) {}
};
constexpr int NO_HEAD = 0, BEST = 1, ALL_LOGITS = -1;

struct Pass {
    Side* side[2];
    int layers;
    u32 epoch;
    bool replay;
    Side* third = nullptr;

    template <int M, int C, int P, bool NORM, bool HEAD = false, int WHO = NOBODY>
    void multiply_one(Side& s, const char* name, const Int4& w, u32* Side::*x, float* out, u32 at, u32 tag) {
#ifdef FORGE_LANES
        V *const tx = nullptr, *const away = WHO == SUMMED ? s.away + FAR_D + s.own * SUM_AREA : nullptr, *const away_peer = nullptr;
#else
        V* const tx = s.tx + at;
        V* const away = WHO == NOBODY ? nullptr : WHO == SUMMED ? s.away + FAR_D + s.own * SUM_AREA : (s.relay_far && s.own == 1 ? nullptr : s.away + FAR_X[s.own]);
        V* const away_peer = (WHO == OUTWARD && s.relay_far && s.own == 0) ? s.away + FAR_X[1] : nullptr;
#endif
        const int msg = messengers_for<WHO>(away);
        s.taken += TAKERS;
        s.go_here(msg + (M / 32 * P + 7) / 8, 256, product<M, C, P, NORM, HEAD, WHO>, w.codes, w.scales, s.*x, out, tx, s.rx + at, s.rx_stop, s.tx_stop, s.ledger, s.ready, s.taken, epoch, tag, s.own, away, away_peer, s.far_rx_stop, s.far_tx_stop);
        s.mark_here(name);
    }
    template <int M, int C, int P, bool NORM, bool HEAD = false, int WHO = NOBODY> void multiply(const char* name, auto weights, u32* Side::*x, auto out, u32 at, u32 tag) {
#ifdef FORGE_LANES
        for (Side* s : side) {
            s->go(TAKERS, 256, give<C>, s->*x, s->tx + at, tag, s->own);
            if (WHO == OUTWARD) s->go(TAKERS, 256, give_tiles<C>, s->*x, s->away + FAR_X[s->own], tag, s->own);
        }
#endif
        for (Side* s : side) {
#ifndef FORGE_LANES
            s->mem.here();
#endif
            multiply_one<M, C, P, NORM, HEAD, WHO>(*s, name, weights(*s), x, out(*s), at, tag);
        }
    }
    template <int P, int STAGE> void settle_here(Side& s, const float* part, const float* post, const float* pre, u32* x, u32 at, u32 tag) {
        s.go_here(B, 256, resid<P, STAGE>, s.res, part, post, pre, x + s.own * Half<H>::WORDS, s.norm_tx + at, s.norm_rx + at, s.rx_stop, s.tx_stop, s.ledger, epoch, tag, s.own);
    }
    template <int P> void norm(const char* name, float* Side::*part, const float* Weights::*post, auto pre, u32* Side::*x, u32 at, int l) {
#ifdef FORGE_LANES
        for (Side* s : side) settle_here<P, FIRST>(*s, s->*part, s->layer[l].*post, pre(*s), s->*x, at, epoch + l);
        for (Side* s : side) settle_here<P, SECOND>(*s, s->*part, s->layer[l].*post, pre(*s), s->*x, at, epoch + l);
        for (Side* s : side) s->mark(name);
#else
        for (Side* s : side) {
            s->mem.here();
            settle_here<P, WHOLE>(*s, s->*part, s->layer[l].*post, pre(*s), s->*x, at, epoch + l);
            s->mark_here(name);
        }
#endif
    }
    template <bool NORM = true> void feed_here(Side& s, const Weights& w, u32 tag) {
#ifndef FORGE_LANES
        constexpr int LINES = 2 * F3 * H / 256;
        s.go_here((LINES + 255) / 256, 256, read_lines, w.f.codes, LINES);
#endif
        s.taken += TAKERS;
        s.go_here(2 * TAKERS + (2 * F3 / 32 + 7) / 8, 256, far_product<2 * F3, H, false, NORM>, w.f.codes, w.f.scales, s.xf, s.of, s.away + FAR_X[0], s.away + FAR_X[1], s.far_rx_stop, s.far_tx_stop, s.ledger, s.ready, s.taken, epoch, tag);
        s.mark_here("F");
        s.go_here(B, 512, swiglu<F3>, s.of, s.xd);
        s.mark_here("swiglu");
        s.go_here(SENDERS + DOWN_GROUPS<H, PARTS_FAR>, 256, far_down<H, F3, PARTS_FAR>, w.d.codes, w.d.scales, s.xd, s.od, s.away + FAR_D, s.ready, ++s.summed, tag);
        s.mark_here("D, send");
    }
    template <bool NORM = true> void feed(auto weights, u32 tag) {
        if constexpr (F3 > 0) {
            Side& s = *third;
#ifndef FORGE_LANES
            s.mem.here();
#endif
            feed_here<NORM>(s, weights(s), tag);
        }
    }
    const float* first(const Side& s, int l) const { return l < layers ? s.layer[l].pre : s.last_norm ? s.last_norm : s.layer[0].pre; }
    void open(int l) {
        for (Side* s : side) {
#ifndef FORGE_LANES
            s->mem.here();
#endif
            settle_here<0, WHOLE>(*s, nullptr, nullptr, first(*s, l), s->xa, AT_S2, 0);
        }
    }
    void attend_here(Side& s, int l, const Ask& a) {
        const Weights& w = s.layer[l];
        const bool local = l % 4 != 3;
        const int reach = local ? a.reach : EVERY;
        const Runs one(a.filled, reach), two(a.filled_two, reach);
        const bool both = a.cut > 0, global = !both && !local;
        const int active = global ? a.active_rows : B, pairs = (active + 1) / 2;
        const int entries = one.entries + (both ? two.entries : 0), span = one.span, runs = both ? std::max(one.runs, two.runs) : one.runs;
        s.go_here(HEAD_GROUPS + (entries + 255) / 256, 256, local ? (both ? heads<true, PARTS_A, true> : heads<true, PARTS_A, false>) : both ? heads<false, PARTS_A, true> : heads<false, PARTS_A, false>, s.raw, s.inc, s.q, s.q_scale, w.keys, w.values, w.meta, s.refs, s.ref_list, s.lowest, s.ask, w.pages, a.filled, reach, w.fresh_page, s.ring / PAGE, a.ring_at, a.book_at, a.filled_two, a.ring_at_two, a.book_at_two, a.cut, span, two.span);
        s.mark_here("heads");
        if (pairs < B / 2)
            s.go_here(pairs * runs, Whole::WV * 32, k_attn_pairs<Whole, B>, w.keys, w.values, s.q, w.meta, s.q_scale, s.refs, s.ref_list, s.ask + AT_KIN, s.lowest, s.highest, s.part, s.totals, span, pairs);
        else s.go_here(Whole::jobs(B, runs), Whole::WV * 32, both ? k_attn<Shared, B, false> : k_attn<Whole, B, false>, w.keys, w.values, s.q, w.meta, s.q_scale, s.refs, nullptr, s.ref_list, s.ask + AT_KIN, s.lowest, s.highest, s.part, s.totals, span, 2, 0.f);
        s.mark_here(local ? "local" : "global");
        s.go_here(B, 512, gather<PARTS_A>, s.part, s.totals, s.raw, s.xo + s.own * Half<2 * HALF_A>::WORDS, runs, active, global);
        s.mark_here("finish");
    }
    void tap_here(Side& s, int l) {
        if (!s.taps) return;
        const int* const at = std::find(TAPPED, TAPPED + TAPS, l);
        const int i = (int) (at - TAPPED);
        if (i < TAPS) s.go_here(16, 256, copy_rows, s.res, s.taps + (size_t) i * HH, B, HH, TAPS * HH);
    }
    void tap(int l) {
        const int* const at = std::find(TAPPED, TAPPED + TAPS, l);
        const int i = (int) (at - TAPPED);
        if (i == TAPS) return;
        for (Side* s : side)
            if (s->taps) s->go(16, 256, copy_rows, s->res, s->taps + (size_t) i * HH, B, HH, TAPS * HH);
    }
    void rank_here(Side& s, int rows, int want, int keep_n) {
        const int teams = (rows + 511) / 512, groups = (teams + 7) / 8;
        s.go_here(B * groups, 256, rank_tops, s.logits, s.team_tops, s.rank_count, rows, teams, groups);
        s.go_here(B, 256, rank_cut, s.team_tops, s.cut, teams, want);
        s.go_here(B * groups, 256, rank_list, s.logits, s.cut, s.rank_count, s.dev_ranked_ids, s.dev_ranked_values, rows, teams, groups, 0);
        s.go_here(B, 256, rank_sort, s.rank_count, s.dev_ranked_ids, s.dev_ranked_values, s.ranked, s.ranked_ids, s.ranked_values, keep_n);
    }
    void rank(Side& s, int rows, int want, int keep_n) {
#ifndef FORGE_LANES
        s.mem.here();
#endif
        rank_here(s, rows, want, keep_n);
    }
    void sign_off_here(Side& s) {
        s.go_here(1, 64, finish_pass, s.ledger, s.ready, s.told, epoch);
    }
    void sign_off(Side& s) {
#ifndef FORGE_LANES
        s.mem.here();
#endif
        sign_off_here(s);
    }
    void pick_or_rank_here(Side& s, int want) {
        const int rows = vocabulary(s.own);
        if (want == BEST) s.go_here(B, 256, pick, s.logits, s.best, rows, 0);
        else if (want > BEST) rank_here(s, rows, want, want);
        s.mark_here("pick");
    }
    void tell(int want) {
        std::vector<Side*> with_head(side, side + 2);
        if (V3 && third) with_head.push_back(third);
        if (want != NO_HEAD) multiply<V1, H, 1, true, true, V3 ? OUTWARD : NOBODY>("head", [](Side& s) -> const Int4& { return s.head; }, &Side::xa, [](Side& s) { return s.logits; }, AT_XA, epoch + layers);
        if constexpr (V3 > 0)
            if (want != NO_HEAD && third) {
                Side& s = *third;
#ifndef FORGE_LANES
                s.mem.here();
#endif
                s.taken += TAKERS;
                s.go_here(2 * TAKERS + (V3 / 32 + 7) / 8, 256, far_product<V3, H, true>, s.head.codes, s.head.scales, s.xf, s.logits, s.away + FAR_X[0], s.away + FAR_X[1], s.far_rx_stop, s.far_tx_stop, s.ledger, s.ready, s.taken, epoch, epoch + layers);
                s.mark_here("head");
            }
        for (Side* s : with_head) {
#ifndef FORGE_LANES
            s->mem.here();
#endif
            pick_or_rank_here(*s, want);
        }
    }
    void queue(const Ask& a, const u32* ask, const float* embeddings, bool traced) {
#ifdef FORGE_LANES
        for (Side* s : side) {
            s->go(1, 64, bring, ask, s->ask, ASK_WORDS);
            s->go(16, 256, copy_rows, embeddings + s->own * HH, s->res, B, H, HH);
        }
        open(0);
        for (Side* s : side) s->mark("open");
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + l;
            const auto part = [](float* Side::*p) { return [p](Side& s) { return s.*p; }; };
            const auto of = [l](Int4 Weights::*w) { return [l, w](Side& s) -> const Int4& { return s.layer[l].*w; }; };
            multiply<ROWS_A, H, PARTS_A, true>("A", of(&Weights::a), &Side::xa, part(&Side::raw), AT_XA, tag);
            for (Side* s : side) attend_here(*s, l, a);
            multiply<HH, 2 * HALF_A, PARTS_O, false>("O", of(&Weights::o), &Side::xo, part(&Side::oo), AT_XO, tag);
            norm<PARTS_O>("resid O", &Side::oo, &Weights::post_attn, [&](Side& s) { return s.layer[l].ffn; }, &Side::xf, AT_S1, l);
            multiply<2 * F1, H, 1, true, false, F3 ? OUTWARD : NOBODY>("F", of(&Weights::f), &Side::xf, part(&Side::of), AT_XF, tag);
            feed([l](Side& s) -> const Weights& { return s.layer[l]; }, tag);
            for (Side* s : side) {
                s->go(B, 512, swiglu<F1>, s->of, s->xd + s->own * Part<F1>::WORDS);
                s->mark("swiglu");
            }
            multiply<HH, 2 * F1, PARTS_D, false, false, F3 ? SUMMED : NOBODY>("D", of(&Weights::d), &Side::xd, part(&Side::od), AT_XD, tag);
            norm<PARTS_D + (F3 > 0)>("resid D", &Side::od, &Weights::post_ffn, [&](Side& s) { return first(s, l + 1); }, &Side::xa, AT_S2, l);
            tap(l);
            if (traced)
                for (Side* s : side) s->go(16, 256, copy_rows, s->res, s->trace + (size_t) l * B * HH, B, HH, HH);
            if (replay) {
                for (Side* s : side) s->go(16, 256, copy_rows, s->given + (size_t) l * B * HH, s->res, B, HH, HH);
                open(l + 1);
            }
        }
        tell(a.want);
        if (third) sign_off(*third);
        for (Side* s : side) sign_off(*s);
#else
        for (Side* sp : side) {
            Side& s = *sp;
            s.mem.here();
            s.go_here(1, 64, bring, ask, s.ask, ASK_WORDS);
            s.go_here(16, 256, copy_rows, embeddings + s.own * HH, s.res, B, H, HH);
            settle_here<0, WHOLE>(s, nullptr, nullptr, first(s, 0), s.xa, AT_S2, 0);
            s.mark_here("open");
            for (int l = 0; l < layers; ++l) {
                const u32 tag = epoch + l;
                const Weights& w = s.layer[l];
                multiply_one<ROWS_A, H, PARTS_A, true>(s, "A", w.a, &Side::xa, s.raw, AT_XA, tag);
                attend_here(s, l, a);
                multiply_one<HH, 2 * HALF_A, PARTS_O, false>(s, "O", w.o, &Side::xo, s.oo, AT_XO, tag);
                settle_here<PARTS_O, WHOLE>(s, s.oo, w.post_attn, w.ffn, s.xf, AT_S1, tag);
                s.mark_here("resid O");
                multiply_one<2 * F1, H, 1, true, false, F3 ? OUTWARD : NOBODY>(s, "F", w.f, &Side::xf, s.of, AT_XF, tag);
                s.go_here(B, 512, swiglu<F1>, s.of, s.xd + s.own * Part<F1>::WORDS);
                s.mark_here("swiglu");
                multiply_one<HH, 2 * F1, PARTS_D, false, false, F3 ? SUMMED : NOBODY>(s, "D", w.d, &Side::xd, s.od, AT_XD, tag);
                settle_here<PARTS_D + (F3 > 0), WHOLE>(s, s.od, w.post_ffn, first(s, l + 1), s.xa, AT_S2, tag);
                s.mark_here("resid D");
                tap_here(s, l);
                if (traced) s.go_here(16, 256, copy_rows, s.res, s.trace + (size_t) l * B * HH, B, HH, HH);
                if (replay) {
                    s.go_here(16, 256, copy_rows, s.given + (size_t) l * B * HH, s.res, B, HH, HH);
                    settle_here<0, WHOLE>(s, nullptr, nullptr, first(s, l + 1), s.xa, AT_S2, 0);
                }
            }
            if (a.want != NO_HEAD) multiply_one<V1, H, 1, true, true, V3 ? OUTWARD : NOBODY>(s, "head", s.head, &Side::xa, s.logits, AT_XA, epoch + layers);
            pick_or_rank_here(s, a.want);
            sign_off_here(s);
        }
        if (third) {
            Side& s = *third;
            s.mem.here();
            if constexpr (F3 > 0) for (int l = 0; l < layers; ++l) feed_here(s, s.layer[l], epoch + l);
            if constexpr (V3 > 0) {
                if (a.want != NO_HEAD) {
                    s.taken += TAKERS;
                    s.go_here(2 * TAKERS + (V3 / 32 + 7) / 8, 256, far_product<V3, H, true>, s.head.codes, s.head.scales, s.xf, s.logits, s.away + FAR_X[0], s.away + FAR_X[1], s.far_rx_stop, s.far_tx_stop, s.ledger, s.ready, s.taken, epoch, epoch + layers);
                    s.mark_here("head");
                }
                pick_or_rank_here(s, a.want);
            }
            sign_off_here(s);
        }
#endif
    }
};

}
