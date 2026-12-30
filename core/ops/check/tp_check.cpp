#include "sim_hip.hpp"

#include "host_check.hpp"
#include "../../tp_collectives.cuh"

namespace check {

using namespace forge;
using namespace forge::tp;

namespace {

template <class T> struct Pairwise {
    T* at[2]{};
    size_t n;
    explicit Pairwise(size_t n_) : n(n_) {
        for (int c = 0; c < 2; ++c) {
            (void) hipSetDevice(c);
            (void) hipMalloc((void**) &at[c], n * sizeof(T));
        }
    }
    ~Pairwise() { for (T* p : at) (void) hipFree(p); }
    Two<T> two() const { return {{at[0], at[1]}}; }
    Two<const T> in() const { return {{at[0], at[1]}}; }
    T* operator[](int c) const { return at[c]; }
};

size_t peer_from = 0;

struct Rig {
    PairCard card[2];
    PeerPair pair;
    bool up = false;
    Rig(bool peer, size_t bytes, u32 tokens, u32 patience_us = 1000000) {
        for (int c = 0; c < 2; ++c) {
            card[c].device = c;
            (void) hipSetDevice(c);
            (void) hipStreamCreate(&card[c].stream);
        }
        up = pair.open(card[0], card[1], {bytes, tokens, peer, patience_us, 256, peer_from});
    }
    ~Rig() {
        (void) pair.close();
        for (PairCard& c : card) (void) hipStreamDestroy(c.stream);
    }
};

float odd_float() {
    switch (rng.u() % 9) {
        case 0: return -0.f;
        case 1: return 0.f;
        case 2: return 1e9f * rng.n();
        case 3: return 1e-7f * rng.n();
        case 4: return 65519.f;
        default: return 30.f * rng.n();
    }
}
float rounded(float x) { return (float) (_Float16) (x > 65504.f ? 65504.f : x < -65504.f ? -65504.f : x); }
u32 bits(float x) { return __builtin_bit_cast(u32, x); }
size_t apart(const float* a, const float* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += bits(a[i]) != bits(b[i]);
    return d;
}
std::string wire_name(bool peer) { return !peer ? "host" : peer_from ? "mixed" : "p2p"; }

void reduce(Rig& rig, bool peer, bool half, u32 n, bool residual) {
    Pairwise<float> part(n), res(n), out(n);
    size_t cards = 0, wrong = 0;
    bool fine = true;
    for (int round = 0; round < 3; ++round) {
        for (u32 i = 0; i < n; ++i) {
            for (int c = 0; c < 2; ++c) part[c][i] = odd_float();
            res[0][i] = res[1][i] = odd_float();
        }
        const Two<const float> r = residual ? res.in() : Two<const float>{};
        fine &= half ? tp_allreduce_fp16(rig.pair, part.in(), r, out.two(), n) : tp_allreduce_f32_sym(rig.pair, part.in(), r, out.two(), n);
        fine &= rig.pair.verify().ok;
        for (u32 i = 0; i < n; ++i) {
            const float s = half ? rounded(part[0][i]) + rounded(part[1][i]) : part[0][i] + part[1][i], want = residual ? res[0][i] + s : s;
            wrong += bits(out[0][i]) != bits(want);
        }
        cards += apart(out[0], out[1], n);
    }
    expect("pair, " + wire_name(peer) + ": sum of " + std::to_string(n) + (half ? " in fp16" : " in fp32") + (residual ? " on a residual" : ""),
           fine && !cards && !wrong, std::to_string(cards) + " bits apart, " + std::to_string(wrong) + " wrong");
}

void trade(Rig& rig, bool peer, u32 words0, u32 words1) {
    const u32 words[2] = {words0, words1}, most = std::max(words0, words1);
    Pairwise<u32> give(most + 4), land(most + 4);
    size_t wrong = 0;
    bool fine = true;
    for (int round = 0; round < 3; ++round) {
        for (int c = 0; c < 2; ++c)
            for (u32 i = 0; i < most + 4; ++i) {
                give[c][i] = rng.u();
                land[c][i] = 0x7e57u;
            }
        fine &= tp_trade_bulk(rig.pair, give.in(), land.two(), words0, words1) && rig.pair.verify().ok;
        for (int c = 0; c < 2; ++c)
            for (u32 i = 0; i < most + 4; ++i) wrong += land[c][i] != (i < words[1 - c] ? give[1 - c][i] : 0x7e57u);
    }
    expect("pair, " + wire_name(peer) + ": trade of " + std::to_string(words0 * 4) + " and " + std::to_string(words1 * 4) + " bytes", fine && !wrong, std::to_string(wrong) + " words wrong");
}

void shout(Rig& rig, bool peer, u32 words) {
    Pairwise<u32> give(words), land(words);
    size_t wrong = 0;
    bool fine = true;
    for (int round = 0; round < 8; ++round) {
        const int root = round & 1;
        for (u32 i = 0; i < words; ++i) give[root][i] = rng.u();
        fine &= tp_broadcast_bulk(rig.pair, (u32) root, give[root], land[1 - root], words) && rig.pair.verify().ok;
        for (u32 i = 0; i < words; ++i) wrong += land[1 - root][i] != give[root][i];
    }
    expect("pair, " + wire_name(peer) + ": broadcast of " + std::to_string(words * 4) + " bytes", fine && !wrong, std::to_string(wrong) + " words wrong");
}

void moe(Rig& rig, bool peer, u32 tokens, u32 top, u32 dim, u32 home, bool home_only, int lean) {
    constexpr u32 EXPERTS = 256;
    const size_t all = (size_t) tokens * dim;
    Pairwise<u32> ids((size_t) tokens * top), owners(EXPERTS / 32);
    Pairwise<float> x(all), part(all), res(all), out(all);
    for (u32 i = 0; i < EXPERTS / 32; ++i) owners[0][i] = owners[1][i] = lean == 1 ? 0u : rng.u();
    for (size_t i = 0; i < ids.n; ++i) ids[0][i] = ids[1][i] = lean == 2 && rng.u() % 4 ? kNoExpert : (u32) rng.below(EXPERTS);
    std::vector<float> full(all);
    for (size_t i = 0; i < all; ++i) {
        full[i] = odd_float();
        res[0][i] = res[1][i] = odd_float();
        for (int c = 0; c < 2; ++c) {
            part[c][i] = odd_float();
            out[c][i] = 77.f;
        }
    }
    for (int c = 0; c < 2; ++c)
        for (u32 t = 0; t < tokens; ++t)
            for (u32 i = 0; i < dim; ++i) x[c][(size_t) t * dim + i] = (t < home) == (c == 0) ? full[(size_t) t * dim + i] : 55.f;
    std::vector<u32> hit[2];
    for (int c = 0; c < 2; ++c) {
        hit[c].assign(tokens, 0u);
        for (size_t i = 0; i < ids.n; ++i)
            if (const u32 id = ids[0][i]; id != kNoExpert && (int) ((owners[0][id / 32] >> (id % 32)) & 1u) == c) hit[c][i / top] |= 1u << (i % top);
    }
    size_t bad_plan = 0, bad_in = 0, bad_out = 0;
    MoeCall m;
    m.ids = ids.in();
    m.owners = owners.in();
    m.tokens = tokens;
    m.top = top;
    m.dim = dim;
    m.home = home;
    m.x = x.in();
    m.land = x.two();
    m.part = part.in();
    m.res = res.in();
    m.out = out.two();
    m.home_only = home_only;
    int asked = 0;
    bool fine = tp_moe_scatter_gather(rig.pair, m, [&](u32, hipStream_t, const u32*) { return ++asked > 0; }) && asked == 2 && rig.pair.verify().ok;
    for (int c = 0; c < 2; ++c) {
        const u32* p = rig.pair.plan((u32) c);
        for (u32 s = 0; s < 2; ++s) {
            u32 n = 0;
            for (u32 t = 0; t < tokens; ++t) {
                bad_plan += p[kPlanHead + s * tokens + t] != hit[s][t];
                if (hit[s][t]) bad_plan += p[kPlanHead + (2 + s) * tokens + n++] != t;
            }
            bad_plan += p[s] != n;
        }
        for (u32 t = 0; t < tokens; ++t) {
            const bool here = (t < home) == (c == 0), wants = home_only ? here : true;
            for (u32 i = 0; i < dim; ++i) {
                const size_t at = (size_t) t * dim + i;
                const float in = here ? full[at] : hit[c][t] ? rounded(full[at]) : 55.f;
                bad_in += bits(x[c][at]) != bits(in);
                float s = -0.f;
                if (hit[c][t]) s += rounded(part[c][at]);
                if (hit[1 - c][t]) s += rounded(part[1 - c][at]);
                bad_out += bits(out[c][at]) != bits(wants ? res[c][at] + s : 77.f);
            }
        }
    }
    const size_t cards = home_only ? 0 : apart(out[0], out[1], all);
    expect("pair, " + wire_name(peer) + ": experts, " + std::to_string(tokens) + " x " + std::to_string(dim) + ", top " + std::to_string(top) + (home_only ? ", home" : ""),
           fine && !bad_plan && !bad_in && !bad_out && !cards,
           std::to_string(cards) + " bits apart, plan " + std::to_string(bad_plan) + ", in " + std::to_string(bad_in) + ", out " + std::to_string(bad_out));
}

void split_legs(bool peer) {
    Rig rig(peer, 65536, 0);
    constexpr u32 n = 2688;
    Pairwise<float> part(n), out(n);
    bool fine = rig.up;
    size_t cards = 0;
    for (int round = 0; round < 20; ++round) {
        for (u32 i = 0; i < n; ++i)
            for (int c = 0; c < 2; ++c) part[c][i] = odd_float();
        const u32 tag = rig.pair.next();
        for (const u32 leg : {kSend, kTake})
            for (u32 c = 0; c < 2; ++c) fine &= rig.pair.reduce_on(c, tag, true, part[(int) c], nullptr, out[(int) c], n, leg);
        fine &= rig.pair.verify().ok;
        cards += apart(out[0], out[1], n);
    }
    expect("pair, " + wire_name(peer) + ": sent first, taken later", fine && !cards);
}

void long_batch(bool peer) {
    Rig rig(peer, 65536, 0);
    constexpr u32 n = 64, ROUNDS = 400;
    Pairwise<float> part(n), sum(n);
    for (u32 i = 0; i < n; ++i)
        for (int c = 0; c < 2; ++c) {
            part[c][i] = (float) (i + 1);
            sum[c][i] = 0.f;
        }
    bool fine = rig.up;
    for (u32 r = 0; r < ROUNDS; ++r) fine &= tp_allreduce_fp16(rig.pair, part.in(), sum.in(), sum.two(), n);
    fine &= rig.pair.verify().ok;
    size_t wrong = 0;
    for (u32 i = 0; i < n; ++i)
        for (int c = 0; c < 2; ++c) wrong += sum[c][i] != (float) (2 * ROUNDS * (i + 1));
    expect("pair, " + wire_name(peer) + ": 400 sums queued before anyone waits", fine && !wrong);
}

void traps(bool peer) {
    constexpr u32 n = 2048;
    Rig rig(peer, 65536, 0, 30000);
    Pairwise<float> part(n), out(n);
    for (u32 i = 0; i < n; ++i) part[0][i] = part[1][i] = 1.f;
    u32 tag = rig.pair.next();
    bool sent = rig.up;
    for (u32 c = 0; c < 2; ++c) sent &= rig.pair.reduce_on(c, tag, true, part[(int) c], nullptr, out[(int) c], n);
    (void) hipSetDevice(0);
    (void) hipStreamSynchronize(rig.card[0].stream);
    const PairVerdict stuck = rig.pair.verify();
    expect("pair, " + wire_name(peer) + ": waiting for one card with the other unsent is caught", sent && stuck.known && !stuck.ok && stuck.why == kLate && stuck.tag == tag,
           "why " + std::to_string(stuck.why));
    expect("pair, " + wire_name(peer) + ": a failure stays until recover()", !rig.pair.verify().ok && rig.pair.recover() && rig.pair.verify().ok);
    sent = tp_allreduce_fp16(rig.pair, part.in(), {}, out.two(), n);
    expect("pair, " + wire_name(peer) + ": the same sum through the pair", sent && rig.pair.verify().ok && out[0][n - 1] == 2.f && out[1][0] == 2.f);
    tag = rig.pair.next();
    sent = rig.pair.reduce_on(1, tag, true, part[1], nullptr, out[1], n);
    const PairVerdict alone = rig.pair.verify();
    expect("pair, " + wire_name(peer) + ": one card alone gives up and says which", sent && alone.known && alone.why == kLate && alone.card == 1 && alone.tag == tag);
    expect("pair, " + wire_name(peer) + ": and the pair goes on", rig.pair.recover() && tp_allreduce_fp16(rig.pair, part.in(), {}, out.two(), n) && rig.pair.verify().ok);
}

void shapes() {
    Rig rig(true, 1 << 18, 0, 30000);
    Pairwise<u32> give(16384), land(16384);
    const u32 tag = rig.pair.next(), a[2] = {16384, 16384}, b[2] = {16384, 12288};
    const bool sent = rig.up && rig.pair.trade_on(0, tag, give[0], land[0], a) && rig.pair.trade_on(1, tag, give[1], land[1], b);
    const PairVerdict v = rig.pair.verify();
    expect("pair: two sizes for one trade are refused", sent && v.known && !v.ok && v.why == kShape, "why " + std::to_string(v.why));
}

void doors() {
    sim::peers = false;
    {
        Rig rig(true, 65536, 0);
        expect("pair: no peer access falls back to host memory", rig.up && !rig.pair.direct() && rig.pair.pinned_bytes() > 0);
    }
    sim::peers = true;
    (void) _putenv_s("FORGE_NO_P2P", "1");
    {
        Rig rig(true, 65536, 0);
        expect("pair: FORGE_NO_P2P=1 takes host memory", rig.up && !rig.pair.direct() && rig.pair.pinned_bytes() > 0);
    }
    (void) _putenv_s("FORGE_NO_P2P", "0");
    {
        Rig rig(true, 65536, 0);
        expect("pair: FORGE_NO_P2P=0 keeps the direct link", rig.up && rig.pair.direct() && rig.pair.pinned_bytes() == 0);
        Pairwise<float> y(64);
        expect("pair: refuses what it cannot carry", !tp_allreduce_fp16(rig.pair, y.in(), {}, y.two(), 12) && !tp_allreduce_fp16(rig.pair, y.in(), {}, y.two(), 1 << 20) &&
                                                         !tp_moe_gather(rig.pair, y.in(), {}, y.two(), 64) && !tp_trade_bulk(rig.pair, {}, {}, 0, 0));
    }
    (void) _putenv_s("FORGE_NO_P2P", "");
    PairCard card{0, nullptr};
    PeerPair same;
    expect("pair: one card twice is refused", !same.open(card, card, {4096}) && !same.live());
}

void travels(Rig& rig, size_t bytes, Route want, auto&& work) {
    sim::crossed = 0;
    sim::through_ram = 0;
    work();
    const size_t direct = sim::crossed, ram = sim::through_ram;
    expect("pair, mixed: " + std::to_string(bytes) + " bytes go " + (want == kPeerWrite ? "straight to the other card" : "through host memory"),
           rig.pair.route(bytes) == want && (want == kPeerWrite ? direct && !ram : ram && !direct), std::to_string(direct) + " writes across, " + std::to_string(ram) + " to host memory");
}

void both_sides() {
    Rig rig(true, moe_wire_bytes(64, 2048), 64);
    expect("pair, mixed: opens the link and a little host memory", rig.up && rig.pair.direct() && rig.pair.pinned_bytes() > 0 && rig.pair.pinned_bytes() < 128 * 1024, std::to_string(rig.pair.pinned_bytes()) + " bytes pinned");
    for (const u32 n : {8u, 4096u, 8184u}) travels(rig, n * 2, kHostRam, [&] { reduce(rig, true, true, n, true); });
    for (const u32 n : {8192u, 8200u, 40960u}) travels(rig, n * 2, kPeerWrite, [&] { reduce(rig, true, true, n, true); });
    travels(rig, 16352, kHostRam, [&] { reduce(rig, true, false, 4088, true); });
    travels(rig, 16384, kPeerWrite, [&] { reduce(rig, true, false, 4096, true); });
    travels(rig, 16368, kHostRam, [&] { trade(rig, true, 4092, 4092); });
    travels(rig, 16384, kPeerWrite, [&] { trade(rig, true, 4096, 4); });
    travels(rig, 16368, kHostRam, [&] { shout(rig, true, 4092); });
    travels(rig, 16384, kPeerWrite, [&] { shout(rig, true, 4096); });
    travels(rig, moe_wire_bytes(3, 2048), kHostRam, [&] { moe(rig, true, 3, 8, 2048, 1, false, 0); });
    travels(rig, moe_wire_bytes(4, 2048), kPeerWrite, [&] { moe(rig, true, 4, 8, 2048, 2, false, 0); });
}

void taking_turns() {
    Rig rig(true, 65536, 0);
    constexpr u32 ROUNDS = 240, sizes[] = {64, 8192, 8184, 24576, 2688, 2688, 8192, 8192};
    Pairwise<float> part(24576), sum(24576);
    std::vector<float> want(24576, 0.f);
    for (u32 i = 0; i < 24576; ++i)
        for (int c = 0; c < 2; ++c) {
            part[c][i] = (float) (i % 32 + 1);
            sum[c][i] = 0.f;
        }
    bool fine = rig.up;
    for (u32 r = 0; r < ROUNDS; ++r) {
        const u32 n = sizes[r % 8];
        fine &= tp_allreduce_fp16(rig.pair, part.in(), sum.in(), sum.two(), n);
        for (u32 i = 0; i < n; ++i) want[i] += (float) (2 * (i % 32 + 1));
    }
    fine &= rig.pair.verify().ok;
    size_t wrong = 0;
    for (u32 i = 0; i < 24576; ++i)
        for (int c = 0; c < 2; ++c) wrong += sum[c][i] != want[i];
    expect("pair, mixed: 240 sums change ways with nobody waiting", fine && !wrong, std::to_string(wrong) + " wrong");
}

void floors() {
    const auto with = [](const char* bytes, auto&& look) {
        (void) _putenv_s("FORGE_TP_P2P_MIN_BYTES", bytes);
        Rig rig(true, 65536, 0);
        const bool fine = rig.up && look(rig);
        (void) _putenv_s("FORGE_TP_P2P_MIN_BYTES", "");
        return fine;
    };
    expect("pair: FORGE_TP_P2P_MIN_BYTES=0 sends every size straight", with("0", [](Rig& r) { return r.pair.direct() && !r.pair.pinned_bytes() && r.pair.route(16) == kPeerWrite; }));
    expect("pair: FORGE_TP_P2P_MIN_BYTES=8192 moves the edge", with("8192", [](Rig& r) { return r.pair.route(8176) == kHostRam && r.pair.route(8192) == kPeerWrite; }));
    expect("pair: FORGE_TP_P2P_MIN_BYTES=49152 keeps 48 KB sums whole", with("49152", [](Rig& r) {
        reduce(r, true, true, 24568, true);
        reduce(r, true, true, 24576, true);
        return r.pair.route(49136) == kHostRam && r.pair.route(49152) == kPeerWrite;
    }));
    expect("pair: an edge past the largest message opens no link", with("1048576", [](Rig& r) { return !r.pair.direct() && r.pair.route(65536) == kHostRam; }));
    for (const char* odd : {"16k", "-1", "x"}) expect(std::string("pair: FORGE_TP_P2P_MIN_BYTES=") + odd + " is not a number and changes nothing", with(odd, [](Rig& r) { return r.pair.route(16383) == kHostRam && r.pair.route(16384) == kPeerWrite; }));
    (void) _putenv_s("FORGE_NO_P2P", "1");
    expect("pair: FORGE_NO_P2P=1 wins over FORGE_TP_P2P_MIN_BYTES=0", with("0", [](Rig& r) { return !r.pair.direct() && r.pair.route(65536) == kHostRam; }));
    (void) _putenv_s("FORGE_NO_P2P", "");
}

void early_memset() {
    u32* room = nullptr;
    (void) hipSetDevice(0);
    (void) hipMalloc((void**) &room, 4096);
    (void) hipMemset(room, 0, 4096);
    room[5] = 9u;
    (void) hipDeviceSynchronize();
    expect("pair: the test bench wipes a word that came before the memset ran", room[5] == 0u);
    (void) hipFree(room);
}

}

void collectives() {
    (void) _putenv_s("FORGE_TP_P2P_MIN_BYTES", "");
    early_memset();
    for (const auto [peer, from] : {std::pair<bool, size_t>{true, 0}, {false, 0}, {true, kPeerMinBytes}}) {
        peer_from = from;
        {
            Rig rig(peer, 1 << 18, 0);
            expect("pair, " + wire_name(peer) + ": opens and probes", rig.up && rig.pair.direct() == peer);
            for (const u32 n : {8u, 1024u, 2048u, 2688u, 4096u, 5120u, 8192u}) reduce(rig, peer, true, n, n != 1024u);
            for (const u32 n : {2048u, 2688u, 4096u, 5120u, 8192u, 16384u}) reduce(rig, peer, false, n, n != 2048u);
            reduce(rig, peer, true, 40960, true);
            trade(rig, peer, 4, 4);
            trade(rig, peer, 8192, 8192);
            trade(rig, peer, 8196, 8196);
            trade(rig, peer, 24576, 9216);
            trade(rig, peer, 20, 65536);
            trade(rig, peer, 65536, 65536);
            shout(rig, peer, 1024);
            shout(rig, peer, 50000);
        }
        {
            Rig rig(peer, moe_wire_bytes(512, 2048), 512);
            for (const u32 m : {1u, 2u, 7u, 32u, 33u, 128u}) moe(rig, peer, m, 8, 2048, m / 2, false, 0);
            moe(rig, peer, 512, 8, 256, 200, false, 0);
            moe(rig, peer, 512, 8, 2048, 512, false, 0);
            moe(rig, peer, 100, 10, 2688 / 8 * 8, 100, true, 0);
            moe(rig, peer, 100, 2, 512, 37, true, 2);
            moe(rig, peer, 100, 2, 512, 37, false, 2);
            moe(rig, peer, 5, 8, 2688, 5, false, 1);
            moe(rig, peer, 5, 8, 2688, 0, true, 1);
            moe(rig, peer, 64, 32, 5120 / 8, 64, false, 0);
        }
        split_legs(peer);
        long_batch(peer);
        traps(peer);
    }
    both_sides();
    taking_turns();
    floors();
    peer_from = 0;
    {
        Rig rig(true, moe_wire_bytes(2100, 64), kMoeMost);
        moe(rig, true, 2100, 4, 64, 1000, false, 2);
    }
    shapes();
    doors();
}

}
