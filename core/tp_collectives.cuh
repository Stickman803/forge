#pragma once
#include "ops/rdna2_norms.cuh"
#include "transport.cuh"

#include <type_traits>
#if !defined(FORGE_LANES) || defined(FORGE_SIM_HIP)
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <thread>
#endif

namespace forge::tp {

using namespace forge::ops;

template <class P> concept Readable = requires(P p) { *p; } || requires(P p) { p[0]; } || requires(P p) { (V*) p; };
static_assert(Readable<V*> && !Readable<Tx>);

constexpr u32 kPairLook = 64, kPairFirstLook = 8;
constexpr u32 kPairTicks = 1000000u * kTicksPerUs;
constexpr u32 kCellTeam = 32, kBulkTeam = 256, kCellBlocks = 256, kCellWords = kCellPayloadBytes / 4;
constexpr u32 kFlagWords = kMaxGroups * kFlagStride;
constexpr u32 kNoExpert = ~0u, kPlanHead = 8, kMoeMost = 4096, kMoeTop = 32;

enum Leg : u32 { kSend = 1, kTake = 2, kSwap = 3 };
enum Fault : u32 { kFine, kLate, kPeerStopped, kShape };
enum MoeWay : u32 { kMoeOut, kMoeHome, kMoeBoth };

__host__ __device__ constexpr u32 wire_cells(u32 words) { return (words + kCellWords - 1) / kCellWords; }
__host__ __device__ constexpr u32 moe_stride(u32 dim) { return (dim / 2 + 11) / 12 * 12; }
constexpr size_t moe_wire_bytes(u32 tokens, u32 dim) { return (size_t) tokens * moe_stride(dim) * 4; }
constexpr u32 moe_plan_words(u32 tokens) { return kPlanHead + 4 * tokens; }
static_assert(moe_stride(2688) == 1344 && moe_stride(2048) == 1032 && moe_stride(2048) % 3 == 0 && moe_stride(2048) % 4 == 0);

__host__ __device__ __forceinline__ constexpr u32 blend(u32 h, u32 v) {
    h = (h ^ v) * 0x9e3779b1u;
    return h ^ (h >> 15);
}
struct Mark {
    u32 base;
    FORGE_FI explicit Mark(u32 tag) : base(blend(0x5bd1e995u, tag)) {}
    FORGE_FI u32 operator()(u32 at, u32 x, u32 y, u32 z) const { return blend(blend(blend(blend(base, at), x), y), z); }
};

FORGE_FI float half_range(float x) { return x > 65504.f ? 65504.f : x < -65504.f ? -65504.f : x; }
FORGE_FI u32 to_halves(float a, float b) { return pack_half(half_range(a), half_range(b)); }

#ifdef FORGE_LANES
inline u32 swap_word(u32* p, u32 v) { return std::exchange(*p, v); }
inline void ld4_four(v4 (&x)[4], V* p, u32 step) {
    for (u32 i = 0; i < 4; ++i) x[i] = ld4(p + (size_t) i * step);
}
#else
FORGE_FI u32 swap_word(u32* p, u32 v) { return __hip_atomic_exchange(glob(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
FORGE_FI void ld4_four(v4 (&x)[4], V* p, u32 step) {
    asm volatile("global_load_dwordx4 %0, %4, off glc slc dlc\n\t"
                 "global_load_dwordx4 %1, %5, off glc slc dlc\n\t"
                 "global_load_dwordx4 %2, %6, off glc slc dlc\n\t"
                 "global_load_dwordx4 %3, %7, off glc slc dlc\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(x[0]), "=&v"(x[1]), "=&v"(x[2]), "=&v"(x[3])
                 : "v"(p), "v"(p + step), "v"(p + 2 * (size_t) step), "v"(p + 3 * (size_t) step) : "memory");
}
#endif

struct Wire {
    V *rx, *rx_stop;
    Tx tx, tx_stop;
    u32* ledger;
    u32 read, tag, ticks;

    FORGE_FI bool fail(u32 why, u32 at) const {
        if (swap_word(ledger, read) != read) {
            const Gptr<u32> note = glob(ledger);
            note[1] = why;
            note[2] = tag;
            note[3] = at;
        }
        stv(rx_stop, read);
        tx_stop.store(read);
        return false;
    }
    FORGE_FI bool waits(u64 from, u32 polls, u32 at) const {
        if (polls % kPairLook == kPairFirstLook) {
            if (ldl2((V*) ledger) == read) return false;
            const u32 why = ldv(rx_stop) == read ? kPeerStopped : rtc() - from > ticks ? kLate : kFine;
            if (why != kFine) return fail(why, at);
        }
        nap();
        return true;
    }
};

template <u32 HEAD, class Source, class Sink>
FORGE_FI bool swap_cells(const Wire& w, u32 legs, u32 site, u32 give, u32 take, Source&& source, Sink&& sink) {
    const u32 step = gridDim.x * kCellTeam, first = blockIdx.x * kCellTeam + (threadIdx.x & 31u);
    const Mark mark(w.tag);
    if (legs & kSend) {
        const u32 cells = HEAD + wire_cells(give);
#pragma nounroll
        for (u32 c = first; c < cells; c += step) {
            u32 x[kCellWords] = {site, give, 0u};
            if (c >= HEAD) {
                const u32 i = (c - HEAD) * kCellWords;
#pragma unroll
                for (u32 k = 0; k < kCellWords; ++k) x[k] = i + k < give ? source(i, k) : 0u;
            }
            (w.tx + (size_t) c * 4).store(v4{x[0], x[1], x[2], mark(c, x[0], x[1], x[2])});
        }
    }
    if (legs & kTake) {
        const u32 cells = HEAD + wire_cells(take);
        const u64 from = rtc();
        u32 polls = 0;
#pragma nounroll
        for (u32 c = first; c < cells; c += step) {
            V* const at = w.rx + (size_t) c * 4;
            v4 v = ld4(at);
#pragma nounroll
            while (v.w != mark(c, v.x, v.y, v.z)) {
                if (!w.waits(from, ++polls, c)) return false;
                v = ld4(at);
            }
            if (c < HEAD) {
                if (v.x != site || v.y != take) return w.fail(kShape, v.y);
                continue;
            }
            const u32 i = (c - HEAD) * kCellWords;
#pragma unroll
            for (u32 k = 0; k < kCellWords; ++k)
                if (i + k < take) sink(i, k, (u32) v[k]);
        }
    }
    return true;
}

template <class Source, class Sink>
FORGE_FI bool swap_bulk(const Wire& w, u32 legs, u32 site, u32 give, u32 take, u32 flags_at, LdsWord* stop, Source&& source, Sink&& sink) {
    const u32 g = blockIdx.x, step = gridDim.x * kBulkTeam * 4, first = (g * kBulkTeam + threadIdx.x) * 4;
    const Mark mark(w.tag);
    if (legs & kSend) {
#pragma nounroll
        for (u32 i = first; i < give; i += step) (w.tx + i).store(v4{source(i, 0u), source(i, 1u), source(i, 2u), source(i, 3u)});
        FENCE;
        lds_barrier();
        if (threadIdx.x == 0) {
            (w.tx + (flags_at + g * kFlagStride)).store(v4{w.tag, give, site, mark(g, w.tag, give, site)});
            FENCE;
        }
    }
    if (legs & kTake) {
        if (threadIdx.x == 0) {
            V* const at = w.rx + (flags_at + g * kFlagStride);
            const u64 from = rtc();
            u32 polls = 0;
            bool here = true;
            v4 v = ld4(at);
#pragma nounroll
            while (here && (v.x != w.tag || v.w != mark(g, v.x, v.y, v.z))) {
                here = w.waits(from, ++polls, g);
                v = ld4(at);
            }
            if (here && (v.y != take || v.z != site)) here = w.fail(kShape, v.y);
            *stop = here ? 0u : 1u;
        }
        lds_barrier();
        if (*stop) return false;
        u32 i = first;
#pragma nounroll
        for (; i + 3 * step < take; i += 4 * step) {
            v4 x[4];
            ld4_four(x, w.rx + i, step);
#pragma unroll
            for (u32 j = 0; j < 4; ++j)
#pragma unroll
                for (u32 k = 0; k < 4; ++k) sink(i + j * step, k, (u32) x[j][k]);
        }
#pragma nounroll
        for (; i < take; i += step) {
            const v4 x = ld4(w.rx + i);
#pragma unroll
            for (u32 k = 0; k < 4; ++k) sink(i, k, (u32) x[k]);
        }
    }
    return true;
}

template <bool BULK, u32 HEAD, class Source, class Sink>
FORGE_FI bool swap_words(const Wire& w, u32 legs, u32 site, u32 give, u32 take, u32 flags_at, LdsWord* stop, Source&& source, Sink&& sink) {
    if constexpr (BULK) return swap_bulk(w, legs, site, give, take, flags_at, stop, source, sink);
    else return swap_cells<HEAD>(w, legs, site, give, take, source, sink);
}

template <bool HALF, bool BULK>
__global__ void __launch_bounds__(BULK ? kBulkTeam : kCellTeam)
k_tp_allreduce(const float* part_, const float* res_, float* out_, V* rx, V* tx, V* rx_stop, V* tx_stop, u32* ledger,
               u32 read, u32 tag, u32 ticks, u32 n, u32 flags_at, u32 legs) {
    __shared__ u32 stop;
    constexpr u32 PER = HALF ? 2 : 1;
    const Gptr<const float> part = glob(part_), res = glob(res_);
    const Gptr<float> out = glob(out_);
    const Wire w{rx, rx_stop, Tx(tx), Tx(tx_stop), ledger, read, tag, ticks};
    const auto word = [&](u32 i, u32 k) __attribute__((always_inline)) {
        const Gptr<const float> p = part + (size_t) i * PER;
        if constexpr (HALF) return to_halves(p[2 * k], p[2 * k + 1]);
        else return __builtin_bit_cast(u32, (float) p[k]);
    };
    const auto land = [&](u32 i, u32 k, u32 got) __attribute__((always_inline)) {
        const size_t at = (size_t) i * PER;
        const u32 mine = word(i, k);
        if constexpr (HALF) {
            const half2 a = __builtin_bit_cast(half2, mine), b = __builtin_bit_cast(half2, got);
            const float s0 = (float) a.x + (float) b.x, s1 = (float) a.y + (float) b.y;
            out[at + 2 * k] = res_ ? res[at + 2 * k] + s0 : s0;
            out[at + 2 * k + 1] = res_ ? res[at + 2 * k + 1] + s1 : s1;
        } else {
            const float s = __builtin_bit_cast(float, mine) + __builtin_bit_cast(float, got);
            out[at + k] = res_ ? res[at + k] + s : s;
        }
    };
    (void) swap_words<BULK, 0>(w, legs, 0x52454455u ^ n, n / PER, n / PER, flags_at, (LdsWord*) &stop, word, land);
    FENCE;
}

template <bool BULK>
__global__ void __launch_bounds__(BULK ? kBulkTeam : kCellTeam)
k_tp_trade(const u32* give_, u32* land_, V* rx, V* tx, V* rx_stop, V* tx_stop, u32* ledger,
           u32 read, u32 tag, u32 ticks, u32 give, u32 take, u32 site, u32 flags_at, u32 legs) {
    __shared__ u32 stop;
    const Gptr<const u32> from = glob(give_);
    const Gptr<u32> to = glob(land_);
    const Wire w{rx, rx_stop, Tx(tx), Tx(tx_stop), ledger, read, tag, ticks};
    (void) swap_words<BULK, 1>(w, legs, site, give, take, flags_at, (LdsWord*) &stop,
        [&](u32 i, u32 k) __attribute__((always_inline)) { return from[(size_t) i + k]; },
        [&](u32 i, u32 k, u32 got) __attribute__((always_inline)) { to[(size_t) i + k] = got; });
    FENCE;
}

template <int = 0>
__global__ void __launch_bounds__(256) k_tp_moe_plan(const u32* ids_, const u32* owners_, u32* plan_, u32 tokens, u32 top, u32 home) {
    constexpr u32 CHUNKS = kMoeMost / 32, WAVES = 8;
    __shared__ u32 seen_[2 * CHUNKS];
    LdsWord* const seen = (LdsWord*) seen_;
    const Gptr<const u32> ids = glob(ids_), owners = glob(owners_);
    const Gptr<u32> plan = glob(plan_);
    const u32 wave = (u32) rfl((int) (threadIdx.x >> 5)), lane = threadIdx.x & 31u, chunks = (tokens + 31) / 32;
#pragma nounroll
    for (u32 q = wave; q < chunks; q += WAVES) {
        const u32 t = q * 32 + lane;
        u32 hit[2] = {0u, 0u};
        if (t < tokens)
#pragma nounroll
            for (u32 k = 0; k < top; ++k) {
                const u32 id = ids[(size_t) t * top + k];
                if (id == kNoExpert) continue;
                const u32 bit = 1u << k, second = (owners[id >> 5] >> (id & 31u)) & 1u;
                hit[0] |= second ? 0u : bit;
                hit[1] |= second ? bit : 0u;
            }
#pragma unroll
        for (u32 c = 0; c < 2; ++c) {
            const u32 m = ballot(hit[c] != 0u);
            if (lane == 0) seen[c * CHUNKS + q] = m;
            if (t < tokens) plan[kPlanHead + (size_t) c * tokens + t] = hit[c];
        }
    }
    lds_barrier();
#pragma nounroll
    for (u32 q = wave; q < chunks; q += WAVES)
#pragma unroll
        for (u32 c = 0; c < 2; ++c) {
            u32 before = 0;
#pragma nounroll
            for (u32 p = 0; p < q; ++p) before += (u32) __builtin_popcount(seen[c * CHUNKS + p]);
            const u32 m = seen[c * CHUNKS + q];
            if ((m >> lane) & 1u) plan[kPlanHead + (size_t) (2 + c) * tokens + before + (u32) __builtin_popcount(m & ((1u << lane) - 1u))] = q * 32 + lane;
        }
    if (threadIdx.x == 0) {
        u32 count[2] = {0u, 0u}, below[2] = {0u, 0u}, digest = blend(blend(0x4d6f4521u, tokens), home);
#pragma nounroll
        for (u32 p = 0; p < chunks; ++p) {
            const u32 at = p * 32, under = home <= at ? 0u : home >= at + 32 ? ~0u : (1u << (home - at)) - 1u;
#pragma unroll
            for (u32 c = 0; c < 2; ++c) {
                const u32 m = seen[c * CHUNKS + p];
                count[c] += (u32) __builtin_popcount(m);
                below[c] += (u32) __builtin_popcount(m & under);
                digest = blend(digest, m);
            }
        }
        plan[0] = count[0];
        plan[1] = count[1];
        plan[2] = below[0];
        plan[3] = below[1];
        plan[4] = digest;
        plan[5] = tokens;
        plan[6] = home;
        plan[7] = top;
    }
    FENCE;
}

template <bool BULK>
__global__ void __launch_bounds__(BULK ? kBulkTeam : kCellTeam)
k_tp_moe_rows(const u32* plan_, const float* part_, const float* res_, float* out_, V* rx, V* tx, V* rx_stop, V* tx_stop, u32* ledger,
              u32 read, u32 tag, u32 ticks, u32 card, u32 tokens, u32 dim, u32 way, u32 flags_at, u32 legs) {
    __shared__ u32 stop;
    const Gptr<const u32> plan = glob(plan_);
    const Gptr<const float> part = glob(part_), res = glob(res_);
    const Gptr<float> out = glob(out_);
    const Wire w{rx, rx_stop, Tx(tx), Tx(tx_stop), ledger, read, tag, ticks};
    const u32 other = 1u - card, stride = moe_stride(dim), half = dim / 2, home = plan[6];
    const auto first_of = [&](u32 c) __attribute__((always_inline)) { return way != kMoeBoth && c == 0u ? plan[2] : 0u; };
    const auto count_of = [&](u32 c) __attribute__((always_inline)) { return way == kMoeBoth ? plan[c] : c == 0u ? plan[0] - plan[2] : plan[3]; };
    const u32 give_side = way == kMoeOut ? other : card, take_side = 1u - give_side;
    const u32 give_rows = count_of(give_side), take_rows = count_of(take_side);
    const Gptr<const u32> give_list = plan + kPlanHead + (size_t) (2 + give_side) * tokens + first_of(give_side);
    const Gptr<const u32> take_list = plan + kPlanHead + (size_t) (2 + take_side) * tokens + first_of(take_side);
    const Gptr<const u32> mine = plan + kPlanHead + (size_t) card * tokens, theirs = plan + kPlanHead + (size_t) other * tokens;
    const auto halves = [&](size_t at) __attribute__((always_inline)) { return __builtin_bit_cast(half2, to_halves(part[at], part[at + 1])); };
    const auto word = [&](u32 i, u32 k) __attribute__((always_inline)) {
        const u32 row = i / stride, col = i - row * stride + k;
        if (col >= half) return 0u;
        const size_t at = (size_t) give_list[row] * dim + col * 2;
        return to_halves(part[at], part[at + 1]);
    };
    const auto settle = [&](size_t at, bool held, float got0, float got1) __attribute__((always_inline)) {
        float s0 = -0.f, s1 = -0.f;
        if (held) {
            const half2 h = halves(at);
            s0 = (float) h.x;
            s1 = (float) h.y;
        }
        s0 += got0;
        s1 += got1;
        out[at] = res_ ? res[at] + s0 : s0;
        out[at + 1] = res_ ? res[at + 1] + s1 : s1;
    };
    const auto land = [&](u32 i, u32 k, u32 got) __attribute__((always_inline)) {
        const u32 row = i / stride, col = i - row * stride + k;
        if (col >= half) return;
        const u32 t = take_list[row];
        const size_t at = (size_t) t * dim + col * 2;
        const half2 h = __builtin_bit_cast(half2, got);
        if (way == kMoeOut) {
            out[at] = (float) h.x;
            out[at + 1] = (float) h.y;
        } else settle(at, mine[t] != 0u, (float) h.x, (float) h.y);
    };
    const u32 site = blend(plan[4], dim * 4 + way);
    const bool whole = swap_words<BULK, 1>(w, legs, site, give_rows * stride, take_rows * stride, flags_at, (LdsWord*) &stop, word, land);
    if (whole && (legs & kTake) && way != kMoeOut) {
        const u32 lo = way == kMoeHome && card == 1u ? home : 0u, hi = way == kMoeHome && card == 0u ? home : tokens;
        const u32 team = BULK ? kBulkTeam : kCellTeam, runs = dim / 8;
#pragma nounroll
        for (u32 e = blockIdx.x * team + threadIdx.x; e < (hi - lo) * runs; e += gridDim.x * team) {
            const u32 t = lo + e / runs;
            if (theirs[t] != 0u) continue;
            const size_t at = (size_t) t * dim + (e % runs) * 8;
            const bool held = mine[t] != 0u;
#pragma unroll
            for (u32 k = 0; k < 4; ++k) settle(at + 2 * k, held, -0.f, -0.f);
        }
    }
    FENCE;
}

template <int = 0>
__global__ void __launch_bounds__(32) k_tp_tap(V* tap, u32 tag) {
    if (threadIdx.x == 0) Tx(tap).store(tag);
    FENCE;
}

constexpr u32 kProbeStep = 256;
constexpr u32 probe_marks(u32 words) { return (words + kProbeStep - 1) / kProbeStep + 1; }
FORGE_FI u32 probe_at(u32 i, u32 words) { return i * kProbeStep < words ? i * kProbeStep : words - 32; }
template <int = 0>
__global__ void __launch_bounds__(256) k_tp_probe_write(V* tx, u32 words, u32 marks, u32 salt) {
#pragma nounroll
    for (u32 i = blockIdx.x * 256 + threadIdx.x; i < marks; i += gridDim.x * 256) (Tx(tx) + probe_at(i, words)).store(blend(salt, i));
    FENCE;
}
template <int = 0>
__global__ void __launch_bounds__(256) k_tp_probe_read(V* rx, u32* missed, u32 words, u32 marks, u32 salt, u32 ticks) {
    const u64 from = rtc();
#pragma nounroll
    for (u32 i = blockIdx.x * 256 + threadIdx.x; i < marks; i += gridDim.x * 256) {
        V* const at = rx + probe_at(i, words);
        bool here = ldv(at) == blend(salt, i);
#pragma nounroll
        while (!here && rtc() - from < ticks) {
            nap();
            here = ldv(at) == blend(salt, i);
        }
        if (!here) __hip_atomic_fetch_add(glob(missed), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    FENCE;
}

#if !defined(FORGE_LANES) || defined(FORGE_SIM_HIP)

struct PairCard {
    int device = 0;
    hipStream_t stream = nullptr;
};
struct PairRoom {
    size_t bytes = 0;
    u32 tokens = 0;
    bool peer = true;
    u32 patience_us = kPairTicks / kTicksPerUs;
    u32 kick_every = 256;
    size_t peer_min = kPeerMinBytes;
};
template <class A> struct Two {
    A* at[2] = {nullptr, nullptr};
    A* operator[](u32 c) const { return at[c]; }
    explicit operator bool() const { return at[0] && at[1]; }
};
struct PairVerdict {
    bool known = false, ok = false;
    u32 why = kFine, card = 0, tag = 0, at = 0;
};

class HoldDevice {
    int was_ = -1;
public:
    HoldDevice() { if (hipGetDevice(&was_) != hipSuccess) was_ = -1; }
    ~HoldDevice() { if (was_ >= 0) (void) hipSetDevice(was_); }
    HoldDevice(const HoldDevice&) = delete;
    HoldDevice& operator=(const HoldDevice&) = delete;
};

inline bool kick_pair(const PairCard& one, const PairCard& two) {
    const HoldDevice hold;
    bool fine = true;
    for (const PairCard* c : {&one, &two}) {
        const hipError_t s = hipSetDevice(c->device), q = s == hipSuccess ? hipStreamQuery(c->stream) : s;
        fine &= q == hipSuccess || q == hipErrorNotReady;
    }
    return fine;
}

inline bool sync_pair(const PairCard& one, const PairCard& two, u32 most_ms) {
    if (!kick_pair(one, two)) return false;
    const HoldDevice hold;
    const auto from = std::chrono::steady_clock::now(), until = from + std::chrono::milliseconds(most_ms), doze = from + std::chrono::milliseconds(3);
    for (;;) {
        bool done = true;
        for (const PairCard* c : {&one, &two}) {
            if (hipSetDevice(c->device) != hipSuccess) return false;
            const hipError_t e = hipStreamQuery(c->stream);
            if (e != hipSuccess && e != hipErrorNotReady) return false;
            done &= e == hipSuccess;
        }
        if (done) return true;
        const auto now = std::chrono::steady_clock::now();
        if (now > until) return false;
        if (now > doze) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

template <class... A>
hipError_t launch_on(const PairCard& card, u32 blocks, u32 threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
    static_assert(((std::is_pointer_v<A> || (std::is_arithmetic_v<A> && sizeof(A) <= 4)) && ...));
    const hipError_t e = hipSetDevice(card.device);
    if (e != hipSuccess) return e;
#ifdef FORGE_LANES
    return sim::launch(card.stream, (int) blocks, (int) threads, [=] { kernel(args...); });
#else
    void* params[] = {&args...};
    return hipLaunchKernel((const void*) kernel, dim3(blocks), dim3(threads), params, 0, card.stream);
#endif
}

class PeerPair {
    static constexpr u32 kBookWords = 64, kMissedAt = 32, kProbeTicks = 100000u * kTicksPerUs;
    PairCard cards_[2];
    PairRoom room_;
    PeerChannel channel_, small_;
    u32* book_[2]{};
    size_t cell_words_ = 0, raw_words_ = 0, slot_words_ = 0, small_words_ = 0, peer_min_ = 0;
    u32 read_ = 0, since_ = 0, planned_ = 0;

    struct Port {
        V *rx, *tx, *rx_stop, *tx_stop;
    };
    Port port(u32 c, u32 tag, size_t bytes) const {
        const Endpoint& e = channel_[(int) c];
        const bool small = small_words_ && route(bytes) == kHostRam;
        const Endpoint& way = small ? small_[(int) c] : e;
        const size_t at = (tag & 1u) * (small ? small_words_ : slot_words_) + (goes_bulk(bytes) ? cell_words_ : 0);
        return {way.rx + at, (way.tx + at).argument(), e.rx_stop, e.tx_stop.argument()};
    }
    bool start(bool peer) {
        const size_t tagged = room_.bytes < kTaggedLimit ? room_.bytes : kTaggedLimit, page = 4095;
        const size_t cells = slot_bytes_for(tagged + kCellPayloadBytes) / 4, raw = room_.bytes > kTaggedLimit ? ((room_.bytes + page) & ~page) / 4 : 0;
        const size_t direct = (cells + raw + (raw ? kFlagWords : 0) + 1023) & ~size_t(1023), mapped = slot_bytes_for(room_.bytes + kCellPayloadBytes) / 4;
        if (!channel_.open(cards_[0].device, cards_[1].device, 8 * direct, 8 * mapped, peer)) return false;
        if (channel_.words() > UINT32_MAX) return false;
        cell_words_ = channel_.direct() ? cells : mapped;
        raw_words_ = channel_.direct() ? raw : 0;
        slot_words_ = channel_.direct() ? direct : mapped;
        if (channel_.direct() && peer_min_) {
            const size_t most = room_.bytes < peer_min_ ? room_.bytes : peer_min_ - 1;
            small_words_ = slot_bytes_for(most + kCellPayloadBytes) / 4;
            if (!small_.open(cards_[0].device, cards_[1].device, 8 * small_words_, 0, false)) return false;
        }
        const size_t book = (kBookWords + (size_t) moe_plan_words(room_.tokens)) * 4;
        for (u32 c = 0; c < 2; ++c)
            if (hipSetDevice(cards_[c].device) != hipSuccess || hipMalloc((void**) &book_[c], book) != hipSuccess ||
                hipMemset(book_[c], 0, book) != hipSuccess || !channel_.keep(cards_[c].device, book_[c])) return false;
        for (const PairCard& c : cards_)
            if (hipSetDevice(c.device) != hipSuccess || hipDeviceSynchronize() != hipSuccess) return false;
        return probe(channel_) && (!small_words_ || probe(small_)) && wipe() && renew();
    }
    bool wipe() { return channel_.reset() && (!small_words_ || small_.reset()); }
    bool renew() {
        read_ = channel_.reserve(1);
        since_ = 0;
        return read_ != 0;
    }
    bool probe(const PeerChannel& way) {
        const u32 words = (u32) way.words(), marks = probe_marks(words), blocks = marks / 256 < 64 ? marks / 256 + 1 : 64;
        constexpr u32 salt[2] = {0x5a3c0001u, 0x5a3c0002u};
        for (u32 c = 0; c < 2; ++c)
            if (launch_on(cards_[c], blocks, 256, k_tp_probe_write<>, way[(int) c].tx.argument(), words, marks, salt[c]) != hipSuccess) return false;
        for (u32 c = 0; c < 2; ++c)
            if (launch_on(cards_[c], blocks, 256, k_tp_probe_read<>, way[(int) c].rx, book_[c] + kMissedAt, words, marks, salt[1 - c], kProbeTicks) != hipSuccess) return false;
        if (!sync_pair(cards_[0], cards_[1], 10000)) return false;
        u32 missed[2] = {~0u, ~0u};
        for (u32 c = 0; c < 2; ++c)
            if (hipSetDevice(cards_[c].device) != hipSuccess || hipMemcpy(&missed[c], book_[c] + kMissedAt, 4, hipMemcpyDeviceToHost) != hipSuccess) return false;
        return missed[0] == 0 && missed[1] == 0;
    }
    bool drop() {
        const HoldDevice hold;
        for (u32 c = 0; c < 2; ++c) {
            if (!book_[c]) continue;
            (void) hipSetDevice(cards_[c].device);
            (void) hipFree(book_[c]);
            book_[c] = nullptr;
        }
        channel_.close();
        small_.close();
        cell_words_ = raw_words_ = slot_words_ = small_words_ = 0;
        read_ = since_ = planned_ = 0;
        return true;
    }
public:
    PeerPair() = default;
    PeerPair(const PeerPair&) = delete;
    PeerPair& operator=(const PeerPair&) = delete;
    ~PeerPair() { (void) close(); }

    static bool peer_barred() {
        const char* v = std::getenv("FORGE_NO_P2P");
        return v && *v && std::strcmp(v, "0") != 0;
    }
    static size_t peer_from(size_t asked) {
        const char* const v = std::getenv("FORGE_TP_P2P_MIN_BYTES");
        if (!v || !*v) return asked;
        size_t bytes = 0;
        const char* const end = v + std::strlen(v);
        const auto [at, e] = std::from_chars(v, end, bytes);
        return e == std::errc() && at == end ? bytes : asked;
    }
    bool open(const PairCard& one, const PairCard& two, const PairRoom& room) {
        if (!close() || !room.bytes || room.bytes > size_t(1) << 30 || room.tokens > kMoeMost || !room.patience_us || !room.kick_every) return false;
        const HoldDevice hold;
        cards_[0] = one;
        cards_[1] = two;
        room_ = room;
        if (room_.patience_us > kPairTicks / kTicksPerUs) room_.patience_us = kPairTicks / kTicksPerUs;
        peer_min_ = peer_from(room.peer_min);
        if (room.peer && !peer_barred() && room.bytes >= peer_min_ && start(true)) return true;
        drop();
        if (start(false)) return true;
        drop();
        return false;
    }
    bool close() {
        if (read_ && !sync()) return false;
        return drop();
    }
    bool live() const { return read_ != 0; }
    bool direct() const { return channel_.direct(); }
    size_t pinned_bytes() const { return channel_.pinned_bytes() + small_.pinned_bytes(); }
    Route route(size_t bytes) const { return route_for(bytes, direct(), peer_min_); }
    const PairCard& card(u32 c) const { return cards_[c]; }
    const u32* plan(u32 c) const { return book_[c] + kBookWords; }
    V* tap_word(u32 c) const { return channel_[(int) c].tap_word.argument(); }
    bool goes_bulk(size_t bytes) const { return mode_for(bytes, route(bytes) == kPeerWrite) == kModeBulkPeer; }

    bool kick() {
        since_ = 0;
        return kick_pair(cards_[0], cards_[1]);
    }
    bool sync(u32 most_ms = 10000) {
        since_ = 0;
        return sync_pair(cards_[0], cards_[1], most_ms);
    }
    PairVerdict verify() {
        PairVerdict v;
        if (!live() || !sync()) return v;
        const HoldDevice hold;
        u32 note[2][4]{};
        for (u32 c = 0; c < 2; ++c)
            if (hipSetDevice(cards_[c].device) != hipSuccess || hipMemcpy(note[c], book_[c], 16, hipMemcpyDeviceToHost) != hipSuccess) return v;
        v.known = true;
        for (u32 c = 0; c < 2; ++c)
            if (note[c][0] == read_ && (v.why == kFine || v.why == kPeerStopped)) {
                v.why = note[c][1];
                v.tag = note[c][2];
                v.at = note[c][3];
                v.card = c;
            }
        v.ok = v.why == kFine;
        return v;
    }
    bool recover() {
        if (!live() || !sync()) return false;
        const HoldDevice hold;
        return wipe() && renew();
    }
    bool fetch(u32 c, void* to, const void* from, size_t bytes) {
        if (!live() || !sync()) return false;
        const HoldDevice hold;
        return hipSetDevice(cards_[c].device) == hipSuccess && hipMemcpy(to, from, bytes, hipMemcpyDeviceToHost) == hipSuccess;
    }
    u32 next() {
        if (!live()) return 0;
        if (channel_.rolls(2)) {
            const HoldDevice hold;
            if (!verify().ok || !wipe() || !renew()) return 0;
        }
        return channel_.reserve(1);
    }
    bool paced(bool launched) {
        if (++since_ >= room_.kick_every || !launched) (void) kick();
        return launched;
    }
    bool tap() {
        const HoldDevice hold;
        bool fine = live();
        for (u32 c = 0; fine && c < 2; ++c) fine = launch_on(cards_[c], 1, 32, k_tp_tap<>, tap_word(c), read_) == hipSuccess;
        return fine;
    }

    bool reduce_on(u32 c, u32 tag, bool half, const float* part, const float* res, float* out, u32 n, u32 legs = kSwap) {
        const size_t bytes = (size_t) n * (half ? 2 : 4);
        if (!live() || !tag || !part || !out || !n || n % 8 || bytes > room_.bytes) return false;
        const HoldDevice hold;
        const bool bulk = goes_bulk(bytes);
        const Port p = port(c, tag, bytes);
        const u32 blocks = blocks_for((u32) (bytes / 4), 0, bulk), ticks = room_.patience_us * kTicksPerUs, flags = (u32) raw_words_;
        const auto kernel = half ? (bulk ? k_tp_allreduce<true, true> : k_tp_allreduce<true, false>) : (bulk ? k_tp_allreduce<false, true> : k_tp_allreduce<false, false>);
        return launch_on(cards_[c], blocks, bulk ? kBulkTeam : kCellTeam, kernel, part, res, out, p.rx, p.tx, p.rx_stop, p.tx_stop, book_[c],
                         read_, tag, ticks, n, flags, legs) == hipSuccess;
    }
    bool trade_on(u32 c, u32 tag, const u32* give, u32* land, const u32 (&words)[2], u32 legs = kSwap) {
        const u32 most = words[0] > words[1] ? words[0] : words[1], out = words[c], in = words[1 - c];
        if (!live() || !tag || !most || words[0] % 4 || words[1] % 4 || (size_t) most * 4 > room_.bytes || (out && !give) || (in && !land)) return false;
        const HoldDevice hold;
        const bool bulk = goes_bulk((size_t) most * 4);
        const Port p = port(c, tag, (size_t) most * 4);
        const u32 site = blend(blend(0x54524144u, words[0]), words[1]);
        return launch_on(cards_[c], blocks_for(most, 1, bulk), bulk ? kBulkTeam : kCellTeam, bulk ? k_tp_trade<true> : k_tp_trade<false>,
                         give, land, p.rx, p.tx, p.rx_stop, p.tx_stop, book_[c], read_, tag, room_.patience_us * kTicksPerUs,
                         out, in, site, (u32) raw_words_, legs) == hipSuccess;
    }
    bool plan_on(u32 c, const u32* ids, const u32* owners, u32 tokens, u32 top, u32 home) {
        if (!live() || !ids || !owners || !tokens || tokens > room_.tokens || !top || top > kMoeTop || home > tokens) return false;
        const HoldDevice hold;
        planned_ = tokens;
        return launch_on(cards_[c], 1, 256, k_tp_moe_plan<>, ids, owners, book_[c] + kBookWords, tokens, top, home) == hipSuccess;
    }
    bool rows_on(u32 c, u32 tag, const float* part, const float* res, float* out, u32 dim, MoeWay way, u32 legs = kSwap) {
        const size_t bytes = moe_wire_bytes(planned_, dim);
        if (!live() || !tag || !planned_ || !dim || dim % 8 || !part || !out || (way != kMoeOut && part == out) || bytes > room_.bytes) return false;
        const HoldDevice hold;
        const bool bulk = goes_bulk(bytes);
        const Port p = port(c, tag, bytes);
        return launch_on(cards_[c], blocks_for((u32) (bytes / 4), 1, bulk), bulk ? kBulkTeam : kCellTeam, bulk ? k_tp_moe_rows<true> : k_tp_moe_rows<false>,
                         plan(c), part, res, out, p.rx, p.tx, p.rx_stop, p.tx_stop, book_[c], read_, tag, room_.patience_us * kTicksPerUs,
                         c, planned_, dim, way, (u32) raw_words_, legs) == hipSuccess;
    }
    static u32 blocks_for(u32 words, u32 head, bool bulk) {
        const u32 lanes = bulk ? words / 4 : wire_cells(words) + head, team = bulk ? kBulkTeam : kCellTeam, most = bulk ? kMaxGroups : kCellBlocks;
        const u32 blocks = (lanes + team - 1) / team;
        return blocks < most ? blocks : most;
    }
};

inline bool tp_allreduce_fp16(PeerPair& pair, Two<const float> part, Two<const float> res, Two<float> out, u32 n) {
    const u32 tag = pair.next();
    return pair.paced(pair.reduce_on(0, tag, true, part[0], res[0], out[0], n) && pair.reduce_on(1, tag, true, part[1], res[1], out[1], n));
}
inline bool tp_allreduce_f32_sym(PeerPair& pair, Two<const float> part, Two<const float> res, Two<float> out, u32 n) {
    const u32 tag = pair.next();
    return pair.paced(pair.reduce_on(0, tag, false, part[0], res[0], out[0], n) && pair.reduce_on(1, tag, false, part[1], res[1], out[1], n));
}
inline bool tp_trade_bulk(PeerPair& pair, Two<const u32> give, Two<u32> land, u32 words0, u32 words1) {
    const u32 tag = pair.next(), words[2] = {words0, words1};
    return pair.paced(pair.trade_on(0, tag, give[0], land[0], words) && pair.trade_on(1, tag, give[1], land[1], words));
}
inline bool tp_broadcast_bulk(PeerPair& pair, u32 root, const u32* from, u32* to, u32 words) {
    if (root > 1) return false;
    Two<const u32> give;
    Two<u32> land;
    give.at[root] = from;
    land.at[1 - root] = to;
    return tp_trade_bulk(pair, give, land, root == 0 ? words : 0u, root == 1 ? words : 0u);
}
inline bool tp_moe_plan(PeerPair& pair, Two<const u32> ids, Two<const u32> owners, u32 tokens, u32 top, u32 home) {
    return pair.plan_on(0, ids[0], owners[0], tokens, top, home) && pair.plan_on(1, ids[1], owners[1], tokens, top, home);
}
inline bool tp_moe_scatter(PeerPair& pair, Two<const float> x, Two<float> land, u32 dim) {
    const u32 tag = pair.next();
    return pair.paced(pair.rows_on(0, tag, x[0], nullptr, land[0], dim, kMoeOut) && pair.rows_on(1, tag, x[1], nullptr, land[1], dim, kMoeOut));
}
inline bool tp_moe_gather(PeerPair& pair, Two<const float> part, Two<const float> res, Two<float> out, u32 dim, bool home_only = false) {
    const u32 tag = pair.next();
    const MoeWay way = home_only ? kMoeHome : kMoeBoth;
    return pair.paced(pair.rows_on(0, tag, part[0], res[0], out[0], dim, way) && pair.rows_on(1, tag, part[1], res[1], out[1], dim, way));
}

struct MoeCall {
    Two<const u32> ids, owners;
    u32 tokens = 0, top = 0, dim = 0, home = 0;
    Two<const float> x;
    Two<float> land;
    Two<const float> part, res;
    Two<float> out;
    bool home_only = false;
};
template <class Experts>
bool tp_moe_scatter_gather(PeerPair& pair, const MoeCall& m, Experts&& experts) {
    if (!tp_moe_plan(pair, m.ids, m.owners, m.tokens, m.top, m.home)) return false;
    if (m.x && !tp_moe_scatter(pair, m.x, m.land, m.dim)) return false;
    for (u32 c = 0; c < 2; ++c) {
        const HoldDevice hold;
        if (hipSetDevice(pair.card(c).device) != hipSuccess || !experts(c, pair.card(c).stream, pair.plan(c))) return pair.paced(false);
    }
    return tp_moe_gather(pair, m.part, m.res, m.out, m.dim, m.home_only);
}

#endif

}
