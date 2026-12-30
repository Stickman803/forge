#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "forge_minicpmo55_abi.h"
#include "minicpmo55_cells.hpp"
#include "minicpmo55_kernels.cuh"
#ifdef FORGE_LANES
#include "minicpmo55_lanes.hpp"
#else
#include "minicpmo55_card.hpp"
#endif

namespace forge::minicpmo55 {

#ifdef FORGE_LANES
using Card = LaneCard;
#else
using Card = HipCard;
#endif

struct Full : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Lost : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline double clock_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class PackFileView {
    HANDLE file_ = INVALID_HANDLE_VALUE, map_ = nullptr;

public:
    const uint8_t* base = nullptr;
    PackMap map;
    explicit PackFileView(const std::string& path) {
        file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER n{};
        if (file_ == INVALID_HANDLE_VALUE || !GetFileSizeEx(file_, &n)) throw std::runtime_error("cannot open the pack " + path);
        map_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        base = map_ ? (const uint8_t*) MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0) : nullptr;
        if (!base) throw std::runtime_error("cannot map the pack " + path);
        map.take(std::vector<char>(base, base + std::min<int64_t>(n.QuadPart, 1 << 20)));
        if ((uint64_t) n.QuadPart != map.head.bytes) throw std::runtime_error("the pack is cut short");
    }
    PackFileView(const PackFileView&) = delete;
    ~PackFileView() {
        if (base) UnmapViewOfFile(base);
        if (map_) CloseHandle(map_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }
};

struct Matrix {
    const uint8_t* w = nullptr;
    int codec = 0;
};
struct Layer {
    const float *norm_mix = nullptr, *norm_ffn = nullptr, *taps = nullptr, *dt = nullptr, *rate = nullptr, *gamma = nullptr, *q_norm = nullptr, *k_norm = nullptr, *gates = nullptr;
    Matrix a, b, c, out, shared_up, shared_down, expert_up, expert_down;
    float *state = nullptr, *past = nullptr, *meta = nullptr, *kept_scale = nullptr;
    u32 *half = nullptr, *k = nullptr, *v = nullptr, *kept = nullptr;
    bool full = false;
};

constexpr int NOTE_POS = 0, NOTE_SLOT = 32, NOTE_LO = 40, NOTE_HI = 48, NOTE_ANC = 56, NOTE_LIST = 64, NOTE_REFS = 68;
constexpr int STAY_MS = 100;
constexpr u32 FOLLOW_TICKS = 100000000u, NAPS = 32u;
constexpr int RING = 4, ATTN_TEAMS = 20, LIST_MOST = 4096;
constexpr size_t LOGIT_ROWS = WIDE;

struct Ticket {
    u32 *notes = nullptr, *stamp = nullptr;
    float *x = nullptr, *hidden = nullptr, *logits = nullptr;
};

struct Side {
    Card card;
    int first = 0, last = 0, slots = 0;
    bool opens = false, closes = false;
    std::vector<Layer> layers;
    Matrix head;
    const float* out_norm = nullptr;
    int vocab = 0;
    float *res = nullptr, *xf = nullptr, *ones = nullptr, *raw = nullptr, *z = nullptr, *ab = nullptr, *mixer = nullptr, *y = nullptr;
    float *logd = nullptr, *logc = nullptr, *logits = nullptr, *sgate = nullptr, *glu = nullptr, *shared = nullptr, *weight = nullptr, *gain = nullptr;
    float *hid = nullptr, *moe = nullptr, *qf = nullptr, *part = nullptr, *vocab_out = nullptr;
    float2* zr = nullptr;
    float *XM = nullptr, *AM = nullptr, *FM = nullptr, *HM = nullptr;
    u32 *X = nullptr, *AX = nullptr, *FX = nullptr, *HX = nullptr, *logk = nullptr, *pick = nullptr, *cold = nullptr, *Q = nullptr, *notes = nullptr, *list = nullptr;
    const u32 *where = nullptr, *prev = nullptr, *seen = nullptr, *anc = nullptr, *slot = nullptr;
    const u64* inc = nullptr;
    PlanHead* plan = nullptr;
    PlaneCall* calls = nullptr;
    Ticket host[RING], dev[RING];
    std::vector<std::vector<uint8_t*>> saved;
    u32 *late = nullptr, *door = nullptr;
    u32 knock = 0, stay_ticks = STAY_MS * 100000u;

    template <class T> const T* constant(const std::vector<T>& v) {
        T* const p = card.get<T>(v.size());
        card.put(p, v.data(), v.size() * sizeof(T));
        return p;
    }
    const uint8_t* load(const PackFileView& pack, const Entry& e) {
#ifdef FORGE_LANES
        return pack.base + e.at;
#else
        (void) pack;
        uint8_t* const to = card.get<uint8_t>(e.bytes);
        waiting.push_back({to, e.at, e.bytes});
        return to;
#endif
    }
#ifndef FORGE_LANES
    struct Load {
        uint8_t* to;
        uint64_t at, bytes;
    };
    std::vector<Load> waiting;
    void stream(const std::string& path) {
        constexpr size_t PART = 32 << 20;
        const PacedFile file(path);
        std::vector<char> room[2] = {std::vector<char>(PART), std::vector<char>(PART)};
        std::thread writer;
        std::exception_ptr bad;
        int turn = 0;
        for (const Load& l : waiting)
            for (uint64_t done = 0; done < l.bytes; turn ^= 1) {
                const size_t n = (size_t) std::min<uint64_t>(PART, l.bytes - done);
                const bool whole = file.read_some(l.at + done, room[turn].data(), n) == n;
                if (writer.joinable()) writer.join();
                if (!whole) throw std::runtime_error("the pack is cut short");
                if (bad) std::rethrow_exception(bad);
                writer = std::thread([this, &bad, to = l.to + done, from = room[turn].data(), n] {
                    try {
                        card.put(to, from, n);
                    } catch (...) {
                        bad = std::current_exception();
                    }
                });
                done += n;
            }
        if (writer.joinable()) writer.join();
        if (bad) std::rethrow_exception(bad);
        waiting.clear();
    }
#endif
    const float* reals_of(const PackFileView& pack, int l, int kind, int rows, int cols) {
        const Entry& e = pack.map.find(l, kind, rows, cols);
        if (e.codec != kF32) throw std::runtime_error("a float piece is stored in another codec");
        return (const float*) load(pack, e);
    }
    Matrix rows_of(const PackFileView& pack, int l, int kind, int rows, int cols) {
        const Entry& e = pack.map.find(l, kind, rows, cols);
        if (e.codec != kQ4K && e.codec != kQ6F) throw std::runtime_error("a quantised piece is stored in another codec");
        return {load(pack, e), (int) e.codec};
    }

    void furnish(const PackFileView& pack, int bus, int from, int upto, int cells) {
        first = from;
        last = upto;
        opens = from == 0;
        closes = upto == LAYERS;
        slots = cells;
        vocab = (int) pack.map.head.vocab;
        card.open(bus);
        for (int l = from; l < upto; ++l) {
            Layer w;
            w.full = attends(l);
            w.norm_mix = reals_of(pack, l, NORM_MIX, 1, H);
            w.norm_ffn = reals_of(pack, l, NORM_FFN, 1, H);
            w.a = rows_of(pack, l, MIX_A, w.full ? QROWS : RAW, H);
            w.b = rows_of(pack, l, MIX_B, w.full ? KROWS : A, H);
            w.c = rows_of(pack, l, MIX_C, w.full ? KROWS : AB, H);
            w.out = rows_of(pack, l, MIX_OUT, H, A);
            w.gates = reals_of(pack, l, GATES, NE + 1, H);
            w.shared_up = rows_of(pack, l, SHARED_UP, UP, H);
            w.shared_down = rows_of(pack, l, SHARED_DOWN, H, F);
            w.expert_up = rows_of(pack, l, EXPERT_UP, NE * UP, H);
            w.expert_down = rows_of(pack, l, EXPERT_DOWN, NE * H, F);
            if (w.expert_up.codec != kQ4K) throw std::runtime_error("expert gate and up rows are expected in Q4_K");
            if (w.full) {
                w.q_norm = reals_of(pack, l, Q_NORM, 1, HD);
                w.k_norm = reals_of(pack, l, K_NORM, 1, HD);
                w.k = card.get<u32>(S::key_words(cells / kPage));
                w.v = card.get<u32>(S::value_words(cells / kPage));
                w.meta = card.get<float>(S::meta_words(cells / kPage));
            } else {
                w.taps = reals_of(pack, l, TAPS, RAW, kTaps);
                w.dt = reals_of(pack, l, DT, 1, VH);
                w.rate = reals_of(pack, l, RATE, 1, VH);
                w.gamma = reals_of(pack, l, GAMMA, 1, DS);
                w.state = card.get<float>(D::state_words());
                w.half = card.get<u32>(D::half_words());
                w.past = card.get<float>(D::past_words());
            }
            layers.push_back(w);
        }
        if (closes) {
            out_norm = reals_of(pack, MODEL, OUT_NORM, 1, H);
            head = rows_of(pack, MODEL, HEAD, vocab, H);
            vocab_out = card.get<float>((size_t) vocab);
        }
        constexpr size_t B = WIDE, N = B * K;
        res = card.get<float>(B * H);
        xf = card.get<float>(B * H);
        X = card.get<u32>(B * H / 4);
        XM = card.get<float>(B * H / 16);
        ones = const_cast<float*>(constant(std::vector<float>(B, 1.f)));
        raw = card.get<float>(B * ATTN_ROWS);
        z = card.get<float>(B * A);
        ab = card.get<float>(B * AB);
        mixer = card.get<float>(B * A);
        AX = card.get<u32>(B * A / 4);
        AM = card.get<float>(B * A / 16);
        y = card.get<float>(B * H);
        logd = card.get<float>(D::log_delta_words());
        logc = card.get<float>((size_t) VH * D::LOG);
        logk = card.get<u32>(D::log_key_words());
        logits = card.get<float>(B * NE);
        sgate = card.get<float>(B);
        glu = card.get<float>(B * UP);
        FX = card.get<u32>(B * F / 4);
        FM = card.get<float>(B * F / 16);
        shared = card.get<float>(B * H);
        pick = card.get<u32>(N);
        weight = card.get<float>(N);
        plan = card.get<PlanHead>(1);
        calls = card.get<PlaneCall>(N);
        cold = card.get<u32>(2 * N);
        gain = card.get<float>(N * B);
        hid = card.get<float>(N * B * UP);
        HX = card.get<u32>(N * B * F / 4);
        HM = card.get<float>(N * B * F / 16);
        moe = card.get<float>(B * H);
        Q = card.get<u32>(B * QH * S::QD);
        qf = card.get<float>(B * QH);
        const size_t runs = ATTN_TEAMS / 2;
        part = card.get<float>(runs * B * QH * HD);
        zr = card.get<float2>(runs * B * QH);
        const int note_words = NOTE_REFS + cells / kPage * 4;
        notes = card.get<u32>((size_t) note_words);
        list = card.pinned<u32>(LIST_MOST * 4);
        std::vector<u32> held(2 * NE), chain(WIDE), none(WIDE, 0u), before(WIDE), order(WIDE);
        for (u32 e = 0; e < NE; ++e) held[2 * e] = held[2 * e + 1] = e;
        for (int b = 0; b < WIDE; ++b) {
            before[b] = (1u << b) - 1u;
            order[b] = (u32) b;
            for (int i = 0; i < kHistory; ++i) chain[b] |= (b + i < kHistory ? (u32) (b + i) : kFromWindow + (u32) (b + i - kHistory)) << (8 * i);
        }
        where = constant(held);
        prev = constant(chain);
        seen = constant(none);
        anc = constant(before);
        slot = constant(order);
        std::vector<u64> turns(RD / 2);
        rope_table(turns.data(), RD, THETA);
        inc = constant(turns);
        late = card.pinned<u32>(16);
        *late = 0;
        if (const char* const ms = std::getenv("FORGE_MO55_STAY_MS")) stay_ticks = (u32) std::clamp(std::atoi(ms), 0, 1000) * 100000u;
        door = card.pinned<u32>(16);
        *door = 0;
        for (int t = 0; t < RING; ++t) {
            host[t].notes = card.pinned<u32>((size_t) note_words);
            host[t].stamp = card.pinned<u32>(16);
            *host[t].stamp = 0;
            if (opens) host[t].x = card.pinned<float>(B * H);
            if (closes) {
                host[t].hidden = card.pinned<float>(B * H);
                host[t].logits = card.pinned<float>(LOGIT_ROWS * (size_t) vocab);
            }
            dev[t].notes = card.here(host[t].notes);
            dev[t].stamp = card.here(host[t].stamp);
            if (opens) dev[t].x = card.here(host[t].x);
            if (closes) {
                dev[t].hidden = card.here(host[t].hidden);
                dev[t].logits = card.here(host[t].logits);
            }
        }
    }

    void clear() {
        for (Layer& l : layers)
            if (!l.full) {
                card.zero(l.state, D::state_words() * 4);
                card.zero(l.half, D::half_words() * 4);
                card.zero(l.past, D::past_words() * 4);
            }
        card.settle();
    }

    template <int B> void mix(const Layer& l, int n, int pages) {
        if (l.full) {
            constexpr int BA = kAttnRows<B>;
            const int span = attn_span(pages, std::max(1, ATTN_TEAMS / S::jobs(BA, 1))), runs = (pages + span - 1) / span;
            card.run((ATTN_ROWS / kTile<H> + 7) / 8, 256, k_mix_rows<B>, l.a.w, l.b.w, l.c.w, l.a.codec, l.b.codec, l.c.codec, QROWS, KROWS, KROWS, ATTN_ROWS, ATTN_ROWS, ATTN_ROWS, X, XM, raw, raw + QROWS, raw + QROWS + KROWS);
            card.run((attn_prep_jobs<S>(B) + 7) / 8, 256, k_attn_prep<S, B, 1, RD, Pairing::Halves, AXES, true>, raw, ones, l.q_norm, l.k_norm, inc, notes + NOTE_POS, notes + NOTE_SLOT, Q, l.k, l.v, qf, l.meta, ATTN_ROWS, 0, 2 * HD,
                     QROWS, HD, QROWS + KROWS, HD, EPS, .0625f);
            card.run(S::jobs(BA, runs), S::WV * 32, k_attn<S, BA, false>, l.k, l.v, Q, l.meta, qf, (const PageRef*) (notes + NOTE_REFS), nullptr, notes + NOTE_LIST, notes + NOTE_ANC, (const int*) (notes + NOTE_LO), (const int*) (notes + NOTE_HI),
                     part, zr, span, 1, 0.f);
            card.run(B, 256, k_attn_flat<B>, part, zr, raw, AX, AM, runs);
            card.run(kOutBlocks, 256, k_out_fold<B>, l.out.w, l.out.codec, AX, AM, y, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u);
        } else {
            card.run(((RAW + A + AB) / kTile<H> + 7) / 8, 256, k_mix_rows<B>, l.a.w, l.b.w, l.c.w, l.a.codec, l.b.codec, l.c.codec, RAW, A, AB, RAW, A, AB, X, XM, raw, z, ab);
            card.run(VH, D::WV * 32, k_delta<D, B, 1, 1, Act::Silu>, raw, ones, z, ones, ab, l.taps, l.dt, l.rate, l.gamma, l.half, prev, seen, anc, slot, l.past, logd, logc, mixer, logk, EPS, 0.08838834764831845f);
            card.run(B, 256, k_quant<B>, mixer, AX, AM);
            const u32 u = (u32) n;
            card.run(kOutBlocks + delta_fold_coal_jobs<D>(), 256, k_out_fold<B>, l.out.w, l.out.codec, AX, AM, y, l.state, l.past, logc, l.half, logk, logd, (1u << u) - 1u, u | (u + 1) << 8 | (u + 2) << 16);
        }
    }
    template <int B> void feed(const Layer& l) {
        card.run(kGateBlocks + UP / (8 * kTile<H>), 256, k_gates<B>, l.gates, xf, logits, sgate, l.shared_up.w, l.shared_up.codec, X, XM, glu);
        card.run(1 + B, 256, k_pick<B>, logits, ones, where, pick, weight, plan, calls, cold, gain, glu, FX, FM);
        card.run((kUpWaves<B> + H / kTile<F> + 7) / 8, 256, k_expert_up<B>, plan, calls, l.expert_up.w, X, XM, hid, l.shared_down.w, l.shared_down.codec, FX, FM, shared);
        card.run(kCalls<B> * B, 32, k_expert_mid<B>, plan, calls, hid, HX, HM);
        if (l.expert_down.codec == kQ4K) card.run(H / kDownRows<B, kQ4K>, 256, k_expert_down<B, kQ4K>, plan, calls, l.expert_down.w, HX, HM, gain, moe);
        else card.run(H / kDownRows<B, kQ6F>, 256, k_expert_down<B, kQ6F>, plan, calls, l.expert_down.w, HX, HM, gain, moe);
    }
    template <int B> void pass(int t, int n, int pages, const float* x, float* hand, const std::vector<int>& ask, bool hidden, u32 epoch) {
        const int note_words = NOTE_REFS + pages * 4;
        card.run((note_words / 4 + B * H / 4 + 255) / 256, 256, k_intake, dev[t].notes, notes, note_words, x, res, B * H);
        bool due = false;
        for (const Layer& l : layers) {
            card.run(B, 256, k_norm<B>, res, nullptr, due ? moe : nullptr, shared, sgate, l.norm_mix, xf, X, XM);
            mix<B>(l, n, pages);
            card.run(B, 256, k_norm<B>, res, y, nullptr, nullptr, nullptr, l.norm_ffn, xf, X, XM);
            feed<B>(l);
            due = true;
        }
        if (!closes) card.run(2 * B, 256, k_hand<B>, res, moe, shared, sgate, hand);
        else if (hidden || !ask.empty()) {
            card.run(B, 256, k_norm<B>, res, nullptr, moe, shared, sgate, out_norm, xf, X, XM);
            if (hidden) card.run(2 * n, 256, k_give, xf, dev[t].hidden, n * H);
            for (size_t i = 0; i < ask.size(); ++i) {
                card.run(((vocab + kTile<H> - 1) / kTile<H> + 7) / 8, 256, k_head<B>, head.w, head.codec, vocab, ask[i], X, XM, vocab_out);
                card.run((vocab / 4 + 255) / 256, 256, k_give, vocab_out, dev[t].logits + i * (size_t) vocab, vocab);
            }
        }
        card.run(1, 32, k_stamp, dev[t].stamp, epoch);
        card.kick();
    }

    void open_door() {
        *(volatile u32*) door = knock;
        _mm_sfence();
    }
    void stay() {
#ifndef FORGE_LANES
        if (!stay_ticks) return;
        card.run(1, 32, k_hold, (const u32*) card.here(door), ++knock, stay_ticks, NAPS, nullptr);
        card.kick();
#endif
    }
    void follow(u32* stamp, u32 epoch) { card.run(1, 32, k_hold, (const u32*) card.here(stamp), epoch, FOLLOW_TICKS, NAPS, card.here(late)); }

    template <class F> void full_layers(F&& f) {
        for (Layer& l : layers)
            if (l.full) f(l);
    }
    void blind(const std::vector<uint32_t>& gone) {
        for (size_t at = 0; at < gone.size(); at += LIST_MOST) {
            const int n = (int) std::min<size_t>(LIST_MOST, gone.size() - at);
            std::copy_n(gone.data() + at, n, list);
            full_layers([&](Layer& l) { card.run((n * KVH + 31) / 32, 32, k_blind, l.meta, card.here(list), n); });
            card.settle();
        }
    }
    void turn(const std::vector<TurnAsk>& asks) {
        for (size_t at = 0; at < asks.size(); at += LIST_MOST) {
            const int n = (int) std::min<size_t>(LIST_MOST, asks.size() - at);
            std::memcpy(list, asks.data() + at, (size_t) n * sizeof(TurnAsk));
            full_layers([&](Layer& l) {
                if (!l.kept) {
                    l.kept = card.get<u32>(S::key_words(slots / kPage));
                    l.kept_scale = card.get<float>((size_t) slots * KVH);
                }
                card.run(n * KVH, 32, k_turn, l.k, l.meta, l.kept, l.kept_scale, card.here(list), inc);
            });
            card.settle();
        }
    }
    void move(const std::vector<MoveAsk>& asks) {
        for (size_t at = 0; at < asks.size(); at += LIST_MOST) {
            const int n = (int) std::min<size_t>(LIST_MOST, asks.size() - at);
            std::memcpy(list, asks.data() + at, (size_t) n * sizeof(MoveAsk));
            full_layers([&](Layer& l) { card.run(n * KVH, 32, k_kv_move<S>, l.k, l.v, l.meta, (const uint2*) card.here(list)); });
            card.settle();
        }
    }
    void snapshot(int which, bool save) {
        if ((int) saved.size() <= which) saved.resize((size_t) which + 1);
        auto& s = saved[(size_t) which];
        const size_t bytes[3] = {D::state_words() * 4, D::half_words() * 4, (size_t) kHistory * RAW * 4};
        if (save && s.empty())
            for (const Layer& l : layers)
                for (const size_t b : bytes)
                    if (!l.full) s.push_back(card.get<uint8_t>(b));
        size_t at = 0;
        for (Layer& l : layers) {
            if (l.full) continue;
            void* const live[3] = {l.state, l.half, l.past};
            for (int i = 0; i < 3; ++i, ++at) save ? card.copy(s[at], live[i], bytes[i]) : card.copy(live[i], s[at], bytes[i]);
        }
        card.settle();
    }
};

class Engine {
    std::string path_;
    PackFileView pack_;
    Side side_[2];
    Cells cells_;
    const uint8_t* embed_ = nullptr;
    float* hand_[RING] = {};
    float* hand_dev_[2][RING] = {};
    u32 epoch_ = 0;
    int split_ = 0, snapshots_ = 0;
    std::vector<bool> filled_;
    bool lost_ = false;
    ForgeMo55Stats stats_{};
    double load_seconds_ = 0;

    static int best_split(const PackMap& m) {
        std::vector<uint64_t> by(LAYERS);
        uint64_t end = 0, all = 0, best = ~0ull;
        for (const Entry& e : m.table) {
            const int l = (int) (e.key >> 16), kind = (int) (e.key & 0xffff);
            if (l < LAYERS) by[l] += e.bytes;
            else if (kind != EMBED) end += e.bytes;
        }
        for (const uint64_t b : by) all += b;
        int cut = LAYERS / 2;
        uint64_t left = 0;
        for (int l = 0; l < LAYERS; ++l) {
            const uint64_t right = all - left + end, most = std::max(left, right);
            if (l && most < best) best = most, cut = l;
            left += by[l];
        }
        return cut;
    }
    void embed_row(int token, float* to) const {
        const uint8_t* p = embed_ + (size_t) token * row_bytes(kQ4K, H);
        const auto half_of = [](const uint8_t* at) {
            uint16_t h;
            std::memcpy(&h, at, 2);
            return _cvtsh_ss(h);
        };
        for (int block = 0; block < H / 256; ++block, p += 144) {
            const float d = half_of(p), dmin = half_of(p + 2);
            for (int g = 0; g < 8; ++g, to += 32) {
                const int i = g & 3;
                const int s = g < 4 ? p[4 + i] & 63 : (p[12 + i] & 15) | (p[4 + i] >> 6) << 4;
                const int m = g < 4 ? p[8 + i] & 63 : (p[12 + i] >> 4) | (p[8 + i] >> 6) << 4;
                const float scale = d * (float) s, low = dmin * (float) m;
                const uint8_t* const q = p + 16 + (g >> 1) * 32;
                for (int c = 0; c < 32; ++c) to[c] = scale * (float) (g & 1 ? q[c] >> 4 : q[c] & 15) - low;
            }
        }
    }
    template <class F> void both(F&& f) {
        for (Side& s : side_) f(s);
    }
    void usable() {
        if (lost_) throw Lost("a card stopped earlier: create the engine again");
        both([](Side& s) { s.open_door(); });
    }
    bool told(Side& s, int t, u32 epoch, double from, u32& looks) {
        const auto seen = [&] { return *(const volatile u32*) s.host[t].stamp == epoch; };
        if (*(const volatile u32*) s.late) throw Lost("the second card waited too long for the first");
        if (seen()) return true;
        if (++looks % 65536) {
            _mm_pause();
            return false;
        }
        if (s.card.idle() && !seen()) throw Lost("a card went idle without finishing its pass");
        if (clock_now() - from > 20) throw Lost("a pass did not end in 20 s");
        return false;
    }

public:
    explicit Engine(const ForgeMo55Config& c) : path_(c.pack ? c.pack : ""), pack_(path_), cells_(std::max<int>(c.ctx, PAGE_SLOTS)) {
        const double from = clock_now();
        const Entry& e = pack_.map.find(MODEL, EMBED, (int) pack_.map.head.vocab, H);
        if (e.codec != kQ4K) throw std::runtime_error("the word table is expected in Q4_K");
        embed_ = pack_.base + e.at;
        split_ = c.split > 0 && c.split < LAYERS ? c.split : best_split(pack_.map);
        snapshots_ = c.snapshots > 0 ? c.snapshots : 2;
        filled_.assign((size_t) snapshots_, false);
        side_[0].furnish(pack_, c.bus_first > 0 ? c.bus_first : 3, 0, split_, cells_.slots());
        side_[1].furnish(pack_, c.bus_second > 0 ? c.bus_second : 6, split_, LAYERS, cells_.slots());
        for (int t = 0; t < RING; ++t) {
            hand_[t] = side_[0].card.pinned<float>((size_t) WIDE * H);
            both([&](Side& s) { hand_dev_[&s - side_][t] = s.card.here(hand_[t]); });
        }
#ifndef FORGE_LANES
        std::exception_ptr bad;
        std::thread other([&] {
            try {
                side_[1].stream(path_);
            } catch (...) {
                bad = std::current_exception();
            }
        });
        try {
            side_[0].stream(path_);
        } catch (...) {
            other.join();
            throw;
        }
        other.join();
        if (bad) std::rethrow_exception(bad);
#endif
        both([](Side& s) { s.clear(); });
        load_seconds_ = clock_now() - from;
    }
    int vocab() const { return (int) pack_.map.head.vocab; }
    int snapshots() const { return snapshots_; }
    Side& side(int i) { return side_[i]; }
    const Cells& cells() const { return cells_; }

    void info(ForgeMo55Info& to) const {
        to = {FORGE_MO55_ABI, H, vocab(), LAYERS, split_, cells_.slots(), snapshots_, 0, side_[0].card.held(), side_[1].card.held(), load_seconds_};
    }
    ForgeMo55Stats stats() const {
        ForgeMo55Stats s = stats_;
        s.launches = side_[0].card.launches + side_[1].card.launches;
        return s;
    }

    void decode(const ForgeMo55Batch& q) {
        usable();
        if (q.count <= 0 || !q.tokens == !q.embeddings) throw std::invalid_argument("a batch holds either tokens or embeddings, at least one row");
        if (!q.positions) throw std::invalid_argument("a batch needs its positions");
        if (q.want_logits && !q.logits && std::any_of(q.want_logits, q.want_logits + q.count, [](int8_t w) { return w != 0; })) throw std::invalid_argument("logits were asked for without room for them");
        if (q.tokens)
            for (int i = 0; i < q.count; ++i)
                if (q.tokens[i] < 0 || q.tokens[i] >= vocab()) throw std::invalid_argument("a token is outside the vocabulary");
        const double from = clock_now();
        settle_cells(q.count);
        struct Part {
            int at, n, pages;
            std::vector<int> ask;
            u32 epoch;
        };
        std::vector<Part> parts;
        for (int at = 0; at < q.count;) {
            const int n = std::min(WIDE, q.count - at);
            parts.push_back({at, n, 0, {}, 0});
            at += n;
        }
        int given = 0, handed = 0, done = 0;
        size_t logit_row = 0;
        u32 looks = 0;
        const int all = (int) parts.size();
        try {
            while (done < all) {
                if (given < all && given - done < RING) {
                    Part& p = parts[given];
                    const int t = given % RING;
                    p.epoch = ++epoch_ ? epoch_ : ++epoch_;
                    prepare(q, p, t);
                    launch(side_[0], t, p.n, p.pages, side_[0].dev[t].x, hand_dev_[0][t], {}, false, p.epoch);
                    ++given;
                    if (all == 1) {
                        side_[1].follow(side_[0].host[t].stamp, p.epoch);
                        launch(side_[1], t, p.n, p.pages, hand_dev_[1][t], nullptr, p.ask, q.hidden != nullptr, p.epoch);
                        ++handed;
                        both([](Side& s) { s.stay(); });
                    }
                }
                if (handed < given && told(side_[0], handed % RING, parts[handed].epoch, from, looks)) {
                    const Part& p = parts[handed];
                    launch(side_[1], handed % RING, p.n, p.pages, hand_dev_[1][handed % RING], nullptr, p.ask, q.hidden != nullptr, p.epoch);
                    ++handed;
                }
                if (done < handed && told(side_[1], done % RING, parts[done].epoch, from, looks)) {
                    const Part& p = parts[done];
                    const Ticket& h = side_[1].host[done % RING];
                    if (q.hidden) std::memcpy(q.hidden + (size_t) p.at * H, h.hidden, (size_t) p.n * H * 4);
                    for (size_t i = 0; i < p.ask.size(); ++i, ++logit_row) std::memcpy(q.logits + logit_row * (size_t) vocab(), h.logits + i * (size_t) vocab(), (size_t) vocab() * 4);
                    ++done;
                }
            }
        } catch (...) {
            lost_ = true;
            throw;
        }
        stats_.passes += all;
        stats_.rows += q.count;
        stats_.last_ms = (clock_now() - from) * 1e3;
        stats_.total_ms += stats_.last_ms;
    }

    void clear() {
        usable();
        cells_.clear();
        both([](Side& s) { s.clear(); });
    }
    static int32_t end_of(int32_t to) { return to < 0 ? std::numeric_limits<int32_t>::max() : to; }
    void remove(int32_t from, int32_t to) {
        usable();
        const auto gone = cells_.remove(std::max(from, 0), end_of(to));
        both([&](Side& s) { s.blind(gone); });
    }
    void shift(int32_t from, int32_t to, int32_t by) {
        usable();
        cells_.add(std::max(from, 0), end_of(to), by);
    }
    void snapshot(int which, bool save) {
        usable();
        if (which < 0 || which >= snapshots_) throw std::invalid_argument("no such snapshot slot");
        if (!save && !filled_[(size_t) which]) throw std::invalid_argument("nothing was saved in this snapshot slot");
        both([&](Side& s) { s.snapshot(which, save); });
        filled_[(size_t) which] = true;
    }

private:
    void settle_cells(int rows) {
        if (cells_.live() + rows > cells_.slots()) throw Full("the context is full");
        const auto turns = cells_.turns();
        if (!turns.empty()) both([&](Side& s) { s.turn(turns); });
        if (cells_.room() >= rows) return;
        const auto moves = cells_.compact();
        if (!moves.empty()) both([&](Side& s) { s.move(moves); });
        if (cells_.room() < rows) throw Full("the context is full");
    }
    template <class Part> void prepare(const ForgeMo55Batch& q, Part& p, int t) {
        const int width = p.n == 1 ? 1 : WIDE;
        u32* const notes = side_[0].host[t].notes;
        for (int b = 0; b < WIDE; ++b) {
            const int i = p.at + std::min(b, p.n - 1);
            for (int a = 0; a < AXES; ++a) notes[NOTE_POS + b * AXES + a] = (u32) q.positions[(size_t) a * q.count + i];
            notes[NOTE_SLOT + b] = kNoSlot;
            notes[NOTE_LO + b] = 0;
            notes[NOTE_HI + b] = 0;
            notes[NOTE_ANC + b] = 0;
            if (b < p.n) {
                const Cells::Seat seat = cells_.sit(q.positions[i]);
                notes[NOTE_SLOT + b] = seat.slot;
                notes[NOTE_HI + b] = (u32) seat.order;
                if (q.want_logits && q.want_logits[i]) p.ask.push_back(b);
            }
            if (b >= width) continue;
            float* const x = side_[0].host[t].x + (size_t) b * H;
            if (q.tokens) embed_row(q.tokens[i], x);
            else std::memcpy(x, q.embeddings + (size_t) i * H, H * 4);
        }
        const std::vector<int>& pages = cells_.pages();
        p.pages = (int) pages.size();
        notes[NOTE_LIST] = 0;
        notes[NOTE_LIST + 1] = (u32) p.pages;
        for (int i = 0; i < p.pages; ++i) {
            u32* const r = notes + NOTE_REFS + i * 4;
            r[0] = (u32) pages[(size_t) i];
            r[1] = (u32) (i * kPage);
            r[2] = (1u << p.n) - 1u;
            r[3] = (u32) kPage;
        }
        std::memcpy(side_[1].host[t].notes, notes, (size_t) (NOTE_REFS + p.pages * 4) * 4);
        _mm_sfence();
    }
    static void launch(Side& s, int t, int n, int pages, const float* x, float* hand, const std::vector<int>& ask, bool hidden, u32 epoch) {
        if (n == 1) s.pass<1>(t, n, pages, x, hand, ask, hidden, epoch);
        else s.pass<WIDE>(t, n, pages, x, hand, ask, hidden, epoch);
    }
};

}
