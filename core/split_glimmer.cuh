#pragma once
#include "full_layer.cuh"
#include "pair_wire.cuh"
#include "ops/rdna2_attn.cuh"
#ifndef FORGE_LANES
#include "program.cuh"
#endif

namespace forge::split {
using namespace ops;
using layer::Launch;
using pair::V;
using pair::v4;
using pair::Tx;
using pair::Post;
using pair::fresh;
using pair::drain;
using pair::kFlag;

struct Int4 {
    const uint4* codes;
    const SO* scales;
};

#ifndef FORGE_FAST_BEND
#define FORGE_FAST_BEND 1
#endif

constexpr int B = 16, H = 6656, HH = H / 2, HD = 128, QH = 16, HALF_A = QH * HD, ROWS_A = 2 * HALF_A + 2 * HD;
constexpr int PARTS_A = 4, PARTS_O = 4, PARTS_D = 8, PARTS_FAR = 2, TAKERS = 4, SENDERS = 4;
constexpr float kScore = 3.87f * 0.08838834764831845f, kBlind = -1e30f;

template <int N> struct Part {
    static_assert(N % 256 == 0);
    static constexpr int ROW = N / 4, GROUPS = N / 256, SUMS = ROW * B, SCALE = SUMS + GROUPS * B, SHARE = SCALE + B, WORDS = (SHARE + B + 63) & ~63;
};
template <int C> using Half = Part<C / 2>;

constexpr int LATE = 1, THIRD = 2;
enum : int { AS_IT_IS = 1, NORMED = 2, OPENING = 3 };
struct Wire {
    V *rx, *rx_stop, *tx_stop;
    u32* ledger;
    u32 read;
    FORGE_FI v4 sealed(V* flag, u32 tag, u32 site) const {
        v4 x{};
        (void) Post{rx, rx_stop, tx_stop, ledger, read, tag, site}.until([&]() __attribute__((always_inline)) {
            x = fresh(flag);
            return x.x == tag && x.w == ~(x.x ^ x.y ^ x.z);
        });
        return x;
    }
};
FORGE_FI void seal(Tx flag, u32 tag, float a, float b) {
    const u32 y = __builtin_bit_cast(u32, a), z = __builtin_bit_cast(u32, b);
    flag.store(v4{tag, y, z, ~(tag ^ y ^ z)});
}

template <int N, int HOW>
FORGE_FI void take_part(u32* to_, const u32* mine_, int own, const Wire& wire, u32* ready, u32 tag, int g, int step = TAKERS) {
    typedef Part<N> S;
    constexpr int C = 2 * N;
    const Gptr<const u32> mine = (Gptr<const u32>) mine_;
    const Gptr<u32> to = (Gptr<u32>) to_;
#pragma nounroll
    for (int b = g; b < B; b += step) {
        lds_barrier();
        if (threadIdx.x == 0) {
            const v4 s = wire.sealed(wire.rx + S::ROW * B + b * kFlag, tag, C);
            const float sc = __builtin_bit_cast(float, (u32) s.y), ss = __builtin_bit_cast(float, (u32) s.z);
            if constexpr (HOW == OPENING) {
                to[S::SCALE + b] = s.y;
                to[S::SHARE + b] = s.z;
            } else {
                const float own_sc = __builtin_bit_cast(float, (u32) mine[S::SCALE + b]), own_ss = __builtin_bit_cast(float, (u32) mine[S::SHARE + b]);
                const float n = HOW == NORMED ? rsqn(fmaf(own ? ss + own_ss : own_ss + ss, 1.f / C, 1e-5f)) : 1.f;
                to[S::SCALE + b] = __builtin_bit_cast(u32, sc * n);
                to[S::SHARE + b] = __builtin_bit_cast(u32, own_sc / sc);
            }
        }
        lds_barrier();
        V* const row = wire.rx + (size_t) b * S::ROW;
#pragma nounroll
        for (int c = threadIdx.x * 4; c < (S::ROW + (int) blockDim.x * 4 - 1) / ((int) blockDim.x * 4) * ((int) blockDim.x * 4); c += blockDim.x * 4) {
            v4 v{};
            if (c < S::ROW) v = fresh(row + c);
            int s = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s = dot4(v[i], 0x01010101u, s);
                if (c < S::ROW) to[(c + i) * B + b] = v[i];
            }
            s += xlane<1>(s);
            s += xlane<2>(s);
            s += xlane<4>(s);
            s += xlane<8>(s);
            if (c < S::ROW && (lane_id() & 15) == 0) to[S::SUMS + c / 64 * B + b] = __builtin_bit_cast(u32, (float) s);
        }
    }
    drain();
    lds_barrier();
    if (threadIdx.x == 0) (void) atomicAdd(ready, 1u);
}
template <int C, bool NORM>
FORGE_FI void take_half(u32* x, int own, const Wire& wire, u32* ready, u32 tag, int g) {
    typedef Half<C> S;
    take_part<C / 2, NORM ? NORMED : AS_IT_IS>(x + (1 - own) * S::WORDS, x + own * S::WORDS, own, wire, ready, tag, g);
}

FORGE_FI void wait_ready(const u32* ready, u32 want, int which = 0) {
#ifdef FORGE_LANES
    if (ready[which] != want) lanes::fail("a product ran before its other half was in", (int) ready[which], (int) want);
#else
    const u64 start = tp::rtc();
#pragma nounroll
    while ((int) (peek(ready + which) - want) < 0) {
        if (peek(ready + LATE)) break;
        if (tp::rtc() - start > 2ull * relay::kMaxTicks) {
            (void) atomicExch(const_cast<u32*>(ready) + LATE, 1u);
            break;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    asm volatile("buffer_gl1_inv\n\ts_dcache_inv" ::: "memory");
#endif
}

typedef u32 u32x16 __attribute__((ext_vector_type(16)));
typedef u32 u32x8 __attribute__((ext_vector_type(8)));
template <int N> struct LineOf;
template <> struct LineOf<16> { typedef u32x16 T; };
template <> struct LineOf<8> { typedef u32x8 T; };
static_assert(B == 16);
constexpr int AHEAD_X = 4, AHEAD_K = 4, SHARE = 8;

template <int N> struct Pairs {
    typedef typename LineOf<N>::T T;
    const volatile T FORGE_AS4* next;
    T line[4];
    int step;
    FORGE_FI Pairs(const u32 FORGE_AS4* at, int step_) : next((const volatile T FORGE_AS4*) at), step(step_) { pull(0); }
    FORGE_FI void pull(int to) {
        line[to] = next[0];
        line[to + 1] = next[step];
        next += 2 * step;
        FORGE_PIN();
    }
    template <class Use> FORGE_FI void both(int c, Use use) {
        const int at = c % 4;
        use(c, 0, line[at][0]);
        FORGE_PIN();
        pull(at ^ 2);
#pragma unroll
        for (int b = 1; b < N; ++b) use(c, b, line[at][b]);
#pragma unroll
        for (int b = 0; b < N; ++b) use(c + 1, b, line[at + 1][b]);
        FORGE_PIN();
    }
};
template <int ROWS, bool RETIRE = false>
FORGE_FI void groups_sum(float (&y)[B], Gptr<const u32x4> w, const Gptr<const u32> q, const u32 FORGE_AS4* const X, const float FORGE_AS4* const GS, int lo, int hi, u32 at16) {
    constexpr size_t STRIDE = (size_t) ROWS;
    u32x4 v = *(Gptr<const u32x4>) ((Gptr<const char>) w + at16);
#pragma nounroll
    for (int g = lo; g < hi; ++g) {
        const u32 at4 = quarter(at16);
        const SO e = __builtin_bit_cast(SO, *(Gptr<const u32>) ((Gptr<const char>) (q + g * 32) + at4));
        FORGE_PIN();
        int acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0;
#pragma nounroll
        for (int s = 0; s < 8; ++s) {
            const u32x16 FORGE_AS4* const words = (const u32x16 FORGE_AS4*) (X + (size_t) (g * 8 + s) * 8 * B);
            u32x16 line[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) line[c] = words[c];
            FORGE_PIN();
            u32 nib[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) nib[c] = (c & 1 ? v[c >> 1] >> 4 : v[c >> 1]) & 0x0F0F0F0Fu;
            w += g + 1 < hi || s < 7 ? STRIDE : 0;
            v = *(Gptr<const u32x4>) ((Gptr<const char>) w + at16);
            FORGE_PIN();
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int b = 0; b < B; ++b) acc[b] = dot4(nib[t * 4 + c], line[c][b], acc[b]);
                }
                FORGE_PIN();
                if (t == 0) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) line[c] = words[4 + c];
                    FORGE_PIN();
                }
            }
        }
        const float sc = (float) e.s, of = (float) e.o;
#pragma unroll
        for (int b = 0; b < B; ++b) y[b] += sc * ((float) acc[b] + of * GS[(size_t) g * B + b]);
    }
}
template <int ROWS, int COLS, int P, bool AWAIT = false>
FORGE_FI void halves_sum(float (&y)[B], const uint4* W_, const SO* so_, const u32* x_, const u32* ready, u32 want, int own, int rb, int p) {
    typedef Half<COLS> S;
    constexpr int HG = COLS / 512;
    static_assert(ROWS % 32 == 0 && P <= HG);
    const u32 at16 = (u32) lane_id() * 16u;
    const u32 FORGE_AS4* const base = (const u32 FORGE_AS4*) x_;
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = 0.f;
#pragma nounroll
    for (int h = 0; h < 2; ++h) {
        const int half = own ^ h, turn = h ? P - 1 - p : p, lo = turn * HG / P, hi = (turn + 1) * HG / P;
        const u32 FORGE_AS4* const X = base + half * S::WORDS;
        if (AWAIT && !h) wait_ready(ready, want, THIRD);
        if (h) {
            wait_ready(ready, want);
            const float FORGE_AS4* const share = (const float FORGE_AS4*) (X + S::SHARE);
#pragma unroll
            for (int b = 0; b < B; ++b) y[b] *= share[b];
        }
        groups_sum<ROWS>(y, (Gptr<const u32x4>) W_ + (size_t) (half * HG + lo) * 8 * ROWS + rb * 32, (Gptr<const u32>) so_ + ((size_t) rb * 2 * HG + half * HG) * 32, X, (const float FORGE_AS4*) (X + S::SUMS), lo, hi, at16);
    }
    const float FORGE_AS4* const scale = (const float FORGE_AS4*) (base + (1 - own) * S::WORDS + S::SCALE);
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] *= scale[b];
}
template <int ROWS, int N, int P>
FORGE_FI void part_sum(float (&y)[B], const uint4* W_, const SO* so_, const u32* x_, int rb, int p) {
    typedef Part<N> S;
    constexpr int G = N / 256;
    static_assert(ROWS % 32 == 0 && P <= G);
    const int lo = p * G / P, hi = (p + 1) * G / P;
    const u32 FORGE_AS4* const X = (const u32 FORGE_AS4*) x_;
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = 0.f;
    groups_sum<ROWS>(y, (Gptr<const u32x4>) W_ + (size_t) lo * 8 * ROWS + rb * 32, (Gptr<const u32>) so_ + (size_t) rb * G * 32, X, (const float FORGE_AS4*) (X + S::SUMS), lo, hi, (u32) lane_id() * 16u);
    const float FORGE_AS4* const scale = (const float FORGE_AS4*) (X + S::SCALE);
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] *= scale[b];
}

template <int N> FORGE_FI void give_part(const u32* x, Tx tx, u32 tag, int g) {
    typedef Part<N> S;
    const Gptr<const u32> mine = (Gptr<const u32>) x;
#pragma nounroll
    for (int b = g; b < B; b += TAKERS)
#pragma nounroll
        for (int c = threadIdx.x * 4; c < S::ROW; c += blockDim.x * 4) {
            v4 v;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = mine[(c + i) * B + b];
            (tx + (size_t) b * S::ROW + c).store(v);
        }
    drain();
    lds_barrier();
    if (threadIdx.x == 0)
#pragma nounroll
        for (int b = g; b < B; b += TAKERS)
            seal(tx + (size_t) S::ROW * B + b * kFlag, tag, __builtin_bit_cast(float, (u32) mine[S::SCALE + b]), __builtin_bit_cast(float, (u32) mine[S::SHARE + b]));
}
template <int C> FORGE_FI void give_half(const u32* x, int own, Tx tx, u32 tag, int g) { give_part<C / 2>(x + own * Half<C>::WORDS, tx, tag, g); }
template <int C> __global__ void __launch_bounds__(256) give(const u32* x, V* tx, u32 tag, int own) { give_half<C>(x, own, Tx(tx), tag, blockIdx.x); }

constexpr int SUM_GROUP = 64, SUM_SCALES = HH / SUM_GROUP, SUM_ROW = HH / 4 + SUM_SCALES, SUM_SITE = 7;
static_assert(HH % 256 == 0 && SUM_SCALES % 4 == 0 && SUM_SCALES <= 64);
constexpr u32 SUM_AREA = (u32) (B * SUM_ROW + B * kFlag);
constexpr int SUM_RUN = 512, SUM_RUNS = (HH + SUM_RUN - 1) / SUM_RUN, SUM_READY = 16;
constexpr int sum_jobs(int run, int parts) { return parts * ((run + 1) * SUM_RUN < HH ? SUM_RUN : HH - run * SUM_RUN) / 32; }
template <int P> FORGE_FI void give_sums(const float* part, V* to, const u32* ready, u32 count, u32 tag, int g) {
    __shared__ float scales_[64];
    LdsReal* const scales = (LdsReal*) scales_;
    const int lane = lane_id(), at = threadIdx.x * 16, run = rfl(at / SUM_RUN);
#pragma nounroll
    for (int own = 0; own < 2; ++own) {
        if (run < SUM_RUNS) wait_ready(ready, count * (u32) sum_jobs(run, P), SUM_READY + own * SUM_RUNS + run);
        const Tx area(to + (size_t) own * SUM_AREA);
#pragma nounroll
        for (int b = g; b < B; b += SENDERS) {
            const Tx row = area + (size_t) b * SUM_ROW;
            float y[16], am = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) y[i] = 0.f;
            if (at < HH)
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const Gptr<const float> from = (Gptr<const float>) part + ((size_t) p * B + b) * H + own * HH + at;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const f32x4 v = *(Gptr<const f32x4>) (from + 4 * i);
#pragma unroll
                        for (int k = 0; k < 4; ++k) y[4 * i + k] += v[k];
                    }
                }
#pragma unroll
            for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(y[i]));
            am = fmaxf(am, xlanef<1>(am));
            am = fmaxf(am, xlanef<2>(am));
            const float sc = act_scale(am), k = rcpn(sc);
            if (at < HH) {
                v4 q{};
#pragma unroll
                for (int i = 0; i < 16; ++i) q[i / 4] = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(y[i] * k) + 128.f, (u32) (i & 3), q[i / 4]);
#pragma unroll
                for (int i = 0; i < 4; ++i) q[i] ^= 0x80808080u;
                (row + at / 4).store(q);
                if (!(lane & 3)) scales[at / SUM_GROUP] = sc;
            }
            lds_barrier();
            const int i = threadIdx.x * 4;
            if (i < SUM_SCALES) (row + HH / 4 + i).store(v4{__builtin_bit_cast(u32, (float) scales[i]), __builtin_bit_cast(u32, (float) scales[i + 1]), __builtin_bit_cast(u32, (float) scales[i + 2]), __builtin_bit_cast(u32, (float) scales[i + 3])});
            drain();
            lds_barrier();
            if (threadIdx.x == 0) seal(area + (size_t) B * SUM_ROW + b * kFlag, tag, 0.f, 0.f);
            lds_barrier();
        }
    }
}
FORGE_FI void take_sums(float* to_, const Wire& wire, u32 tag, int g) {
    __shared__ float scales_[64];
    LdsReal* const scales = (LdsReal*) scales_;
#pragma nounroll
    for (int b = g; b < B; b += TAKERS) {
        lds_barrier();
        if (threadIdx.x == 0) (void) wire.sealed(wire.rx + (size_t) B * SUM_ROW + b * kFlag, tag, SUM_SITE);
        lds_barrier();
        V* const row = wire.rx + (size_t) b * SUM_ROW;
        const int i = threadIdx.x * 4, at = threadIdx.x * 16;
        if (i < SUM_SCALES) {
            const v4 s = fresh(row + HH / 4 + i);
#pragma unroll
            for (int k = 0; k < 4; ++k) scales[i + k] = __builtin_bit_cast(float, (u32) s[k]);
        }
        lds_barrier();
        if (at < HH) {
            const v4 q = fresh(row + at / 4);
            const float sc = scales[at / SUM_GROUP];
            const Gptr<float> to = (Gptr<float>) to_ + (size_t) b * HH + at;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f32x4 v;
#pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = sc * (float) ((int) (q[j] << (24 - 8 * k)) >> 24);
                *(Gptr<f32x4>) (to + 4 * j) = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256) read_lines(const uint4* codes, int lines) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= lines) return;
    const u32 v = ((Gptr<const u32>) codes)[(size_t) i * 32];
    asm volatile("" :: "v"(v));
}

template <int C>
FORGE_FI void send_tiles(const u32* x, int own, Tx tx, u32 tag, int g) {
    typedef Half<C> S;
    const Gptr<const u32> mine = (Gptr<const u32>) x + own * S::WORDS;
#pragma unroll
    for (int j = 0; j < (S::SCALE + TAKERS * 1024 - 1) / (TAKERS * 1024); ++j) {
        const int i = ((g + j * TAKERS) * 256 + threadIdx.x) * 4;
        if (i < S::SCALE) (tx + i).store(*(Gptr<const v4>) (mine + i));
    }
    drain();
    lds_barrier();
    const int b = g + threadIdx.x * TAKERS;
    if (b < B) seal(tx + (size_t) S::SCALE + b * kFlag, tag, __builtin_bit_cast(float, (u32) mine[S::SCALE + b]), __builtin_bit_cast(float, (u32) mine[S::SHARE + b]));
}
template <int C> __global__ void __launch_bounds__(256) give_tiles(const u32* x, V* tx, u32 tag, int own) { send_tiles<C>(x, own, Tx(tx), tag, blockIdx.x); }

template <int C, bool NORM>
FORGE_FI void receive_tiles(u32* x, int own, const Wire& wire, u32* ready, u32 tag, int g, V* relay_to = nullptr) {
    typedef Half<C> S;
    const Gptr<const u32> mine = (Gptr<const u32>) x + own * S::WORDS;
    const Gptr<u32> to = (Gptr<u32>) x + (1 - own) * S::WORDS;
    const int b = g + threadIdx.x * TAKERS;
    float raw_sc = 0.f, raw_ss = 0.f;
    if (b < B) {
        const v4 s = wire.sealed(wire.rx + S::SCALE + b * kFlag, tag, C);
        const float sc = __builtin_bit_cast(float, (u32) s.y), ss = __builtin_bit_cast(float, (u32) s.z);
        raw_sc = sc;
        raw_ss = ss;
        const float own_sc = __builtin_bit_cast(float, (u32) mine[S::SCALE + b]), own_ss = __builtin_bit_cast(float, (u32) mine[S::SHARE + b]);
        const float n = NORM ? rsqn(fmaf(own ? ss + own_ss : own_ss + ss, 1.f / C, 1e-5f)) : 1.f;
        to[S::SCALE + b] = __builtin_bit_cast(u32, sc * n);
        to[S::SHARE + b] = __builtin_bit_cast(u32, own_sc / sc);
    }
    lds_barrier();
#pragma unroll
    for (int j = 0; j < (S::SCALE + TAKERS * 1024 - 1) / (TAKERS * 1024); ++j) {
        const int i = ((g + j * TAKERS) * 256 + threadIdx.x) * 4;
        if (i < S::SCALE) {
            const v4 q = fresh(wire.rx + i);
            *(Gptr<v4>) (to + i) = q;
            if (relay_to) (Tx(relay_to) + i).store(q);
        }
    }
    drain();
    lds_barrier();
    if (threadIdx.x == 0) (void) atomicAdd(ready, 1u);
    if (relay_to && b < B) seal(Tx(relay_to) + (size_t) S::SCALE + b * kFlag, tag, raw_sc, raw_ss);
}

template <int N>
FORGE_FI void receive_far_open(u32* to_, const Wire& wire, u32* ready, u32 tag, int g) {
    typedef Part<N> S;
    const Gptr<u32> to = (Gptr<u32>) to_;
    const int b = g + threadIdx.x * TAKERS;
    if (b < B) {
        const v4 s = wire.sealed(wire.rx + S::SCALE + b * kFlag, tag, 2 * N);
        to[S::SCALE + b] = s.y;
        to[S::SHARE + b] = s.z;
    }
    lds_barrier();
#pragma unroll
    for (int j = 0; j < (S::SCALE + TAKERS * 1024 - 1) / (TAKERS * 1024); ++j) {
        const int i = ((g + j * TAKERS) * 256 + threadIdx.x) * 4;
        if (i < S::SCALE) *(Gptr<v4>) (to + i) = fresh(wire.rx + i);
    }
    drain();
    lds_barrier();
    if (threadIdx.x == 0) (void) atomicAdd(ready, 1u);
}

template <int N, bool NORM>
FORGE_FI void receive_far_peer(u32* to_, V* one_rx, const Wire& wire, u32* ready, u32 tag, int g) {
    typedef Part<N> S;
    constexpr int C = 2 * N;
    const Gptr<u32> to = (Gptr<u32>) to_;
    const int b = g + threadIdx.x * TAKERS;
    if (b < B) {
        const v4 s1 = wire.sealed(wire.rx + S::SCALE + b * kFlag, tag, C);
        const v4 s0 = Wire{one_rx, wire.rx_stop, wire.tx_stop, wire.ledger, wire.read}.sealed(one_rx + S::SCALE + b * kFlag, tag, C);
        const float sc = __builtin_bit_cast(float, (u32) s1.y), ss = __builtin_bit_cast(float, (u32) s1.z);
        const float own_sc = __builtin_bit_cast(float, (u32) s0.y), own_ss = __builtin_bit_cast(float, (u32) s0.z);
        const float n = NORM ? rsqn(fmaf(own_ss + ss, 1.f / C, 1e-5f)) : 1.f;
        to[S::SCALE + b] = __builtin_bit_cast(u32, sc * n);
        to[S::SHARE + b] = __builtin_bit_cast(u32, own_sc / sc);
    }
    lds_barrier();
#pragma unroll
    for (int j = 0; j < (S::SCALE + TAKERS * 1024 - 1) / (TAKERS * 1024); ++j) {
        const int i = ((g + j * TAKERS) * 256 + threadIdx.x) * 4;
        if (i < S::SCALE) *(Gptr<v4>) (to + i) = fresh(wire.rx + i);
    }
    drain();
    lds_barrier();
    if (threadIdx.x == 0) (void) atomicAdd(ready, 1u);
}

#ifdef FORGE_LANES
constexpr bool TILED = false;
#else
constexpr bool TILED = true;
#endif
constexpr int NOBODY = 0, OUTWARD = -1, SUMMED = 1;
template <int WHO> constexpr int messengers_for(const V* away) { return WHO == SUMMED || (WHO == OUTWARD && away != nullptr) ? 3 * TAKERS : 2 * TAKERS; }

template <int M, int C, int P, bool NORM, bool HEAD = false, int WHO = NOBODY>
__global__ void __launch_bounds__(256) product(const uint4* w, const SO* so, u32* x, float* out_, V* tx, V* rx, V* rx_stop, V* tx_stop, u32* ledger, u32* ready, u32 want, u32 read, u32 tag, int own, V* away, V* away_peer, V* far_rx_stop, V* far_tx_stop) {
    const int g = blockIdx.x;
    const int msg = messengers_for<WHO>(away);
    if (g < TAKERS) {
        if (tx) {
            if constexpr (TILED) send_tiles<C>(x, own, Tx(tx), tag, g);
            else give_half<C>(x, own, Tx(tx), tag, g);
        }
        return;
    }
    if (g < 2 * TAKERS) {
        if constexpr (TILED) receive_tiles<C, NORM>(x, own, {rx, rx_stop, tx_stop, ledger, read}, ready, tag, g - TAKERS, WHO == OUTWARD ? away_peer : nullptr);
        else take_half<C, NORM>(x, own, {rx, rx_stop, tx_stop, ledger, read}, ready, tag, g - TAKERS);
        return;
    }
    if constexpr (WHO != NOBODY)
        if (g < msg) {
            if constexpr (WHO == OUTWARD) {
                if (away) send_tiles<C>(x, own, Tx(away), tag, g - 2 * TAKERS);
            } else take_sums(out_ + (size_t) P * B * M, {away, far_rx_stop, far_tx_stop, ledger, read}, tag, g - 2 * TAKERS);
            return;
        }
    const int j = rfl((int) ((g - msg) * 8 + (threadIdx.x >> 5))), rb = j % (M / 32), p = j / (M / 32);
    if (j >= M / 32 * P) return;
    float y[B];
    halves_sum<M, C, P>(y, w, so, x, ready, want, own, rb, p);
    const Gptr<float> out = (Gptr<float>) out_ + (size_t) p * B * M + rb * 32 + lane_id();
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t) b * M] = HEAD ? 20.f * tanhf(y[b] * (0.19611613513818404f / 20.f)) : y[b];
}

template <int M, int C, bool HEAD = false, bool NORM = true>
__global__ void __launch_bounds__(256) far_product(const uint4* w, const SO* so, u32* x, float* out_, V* one, V* two, V* rx_stop, V* tx_stop, u32* ledger, u32* ready, u32 want, u32 read, u32 tag) {
    typedef Half<C> S;
    const int g = blockIdx.x;
    if (g < TAKERS) {
        receive_far_open<C / 2>(x, {one, rx_stop, tx_stop, ledger, read}, ready + THIRD, tag, g);
        return;
    }
    if (g < 2 * TAKERS) {
        receive_far_peer<C / 2, NORM>(x + S::WORDS, one, {two, rx_stop, tx_stop, ledger, read}, ready, tag, g - TAKERS);
        return;
    }
    const int rb = rfl((int) ((g - 2 * TAKERS) * 8 + (threadIdx.x >> 5)));
    if (rb >= M / 32) return;
    float y[B];
    halves_sum<M, C, 1, true>(y, w, so, x, ready, want, 0, rb, 0);
    const Gptr<float> out = (Gptr<float>) out_ + rb * 32 + lane_id();
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t) b * M] = HEAD ? 20.f * tanhf(y[b] * (0.19611613513818404f / 20.f)) : y[b];
}

template <int M, int P> constexpr int DOWN_GROUPS = (M / 32 * P + 7) / 8;
template <int M, int N, int P>
__global__ void __launch_bounds__(256) far_down(const uint4* w, const SO* so, const u32* x, float* out_, V* to, u32* ready, u32 count, u32 tag) {
#ifdef FORGE_LANES
    const int sender = (int) blockIdx.x - DOWN_GROUPS<M, P>, g = blockIdx.x;
#else
    const int sender = (int) blockIdx.x < SENDERS ? (int) blockIdx.x : -1, g = (int) blockIdx.x - SENDERS;
#endif
    if (sender >= 0) {
        give_sums<P>(out_, to, ready, count, tag, sender);
        return;
    }
    constexpr int HALF_RB = HH / 32;
    const int j = rfl((int) (g * 8 + (threadIdx.x >> 5)));
    if (j >= M / 32 * P) return;
    const int own = j / (HALF_RB * P), rem = j % (HALF_RB * P), rb = own * HALF_RB + rem % HALF_RB, p = rem / HALF_RB;
    float y[B];
    part_sum<M, N, P>(y, w, so, x, rb, p);
    const Gptr<float> out = (Gptr<float>) out_ + (size_t) p * B * M + rb * 32 + lane_id();
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t) b * M] = y[b];
    drain();
    if (lane_id() == 0) (void) atomicAdd(ready + SUM_READY + own * SUM_RUNS + (rb % (HH / 32)) / (SUM_RUN / 32), 1u);
}

FORGE_FI void lead(float& top, int& at) {
    const float m = wmax32(top);
    at = (int) -wmax32(top == m ? -(float) at : kBlind);
    top = m;
}

__global__ void __launch_bounds__(256) pick(const float* logits, float* best, int rows, int first) {
    __shared__ float tops[8], ats[8];
    const int b = blockIdx.x, lane = lane_id(), w = rfl((int) (threadIdx.x >> 5));
    const Gptr<const f32x4> y = (Gptr<const f32x4>) logits + (size_t) b * (rows / 4);
    float top = kBlind;
    int at = 0;
#pragma nounroll
    for (int j = threadIdx.x; j < ((rows / 4 + 255) & ~255); j += 256) {
        const f32x4 v = j < rows / 4 ? y[j] : f32x4{kBlind, kBlind, kBlind, kBlind};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool more = v[i] > top;
            top = more ? v[i] : top;
            at = more ? j * 4 + i : at;
        }
    }
    lead(top, at);
    if (lane == 0) {
        tops[w] = top;
        ats[w] = (float) at;
    }
    lds_barrier();
    if (w == 0) {
        top = lane < 8 ? tops[lane & 7] : kBlind;
        at = lane < 8 ? (int) ats[lane & 7] : 0;
        lead(top, at);
        if (lane == 0) {
            const Gptr<float> to = (Gptr<float>) best + b * 2;
            to[0] = top;
            to[1] = (float) (first + at);
        }
    }
}

template <int C> FORGE_FI void note_half(u32* x, int b, float sc, float ss) {
    if (threadIdx.x) return;
    const Gptr<u32> X = (Gptr<u32>) x;
    X[Half<C>::SCALE + b] = __builtin_bit_cast(u32, sc);
    X[Half<C>::SHARE + b] = __builtin_bit_cast(u32, ss);
}
template <int C, int DIM, int WV>
FORGE_FI void keep_half(const float (&z)[Cols<DIM, WV>::NG][8], u32* x, int b, int w, float sc, float ss) {
    typedef Cols<DIM, WV> S;
    static_assert(DIM == C / 2);
    const int lane = lane_id();
    const float k = rcpn(sc);
    const Gptr<u32> X = uni_g(x);
#pragma unroll
    for (int i = 0; i < S::NG; ++i)
        if (S::on(i, w)) {
            const int g = S::group(i, w);
            u32 q[2] = {0u, 0u};
#pragma unroll
            for (int n = 0; n < 8; ++n) q[n & 1] = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(z[i][n] * k) + 128.f, (u32) (n >> 1), q[n & 1]);
            q[0] ^= 0x80808080u;
            q[1] ^= 0x80808080u;
            const u32 at = g * 64 + lane * 2;
            X[at * B + b] = q[0];
            X[(at + 1) * B + b] = q[1];
            const int s = wsum32i(dot4(q[1], 0x01010101u, dot4(q[0], 0x01010101u, 0)));
            if (lane == 0) X[Half<C>::SUMS + g * B + b] = __builtin_bit_cast(u32, (float) s);
        }
    note_half<C>(x, b, sc, ss);
}

enum : int { FIRST = 1, SECOND = 2, WHOLE = 3 };
template <int P, int STAGE>
__global__ void __launch_bounds__(256) resid(float* res, const float* part, const float* post, const float* pre, u32* x, V* tx_ss, V* rx_ss, V* rx_stop, V* tx_stop,
                                             u32* ledger, u32 read, u32 tag, int own) {
    typedef Cols<HH, 8> C;
    __shared__ float red_[25];
    LdsReal* const red = (LdsReal*) red_;
    const int b = blockIdx.x, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    float y[C::NG][8], r[C::NG][8], g_pre[C::NG][8], g_post[C::NG][8];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = r[i][j] = g_pre[i][j] = g_post[i][j] = 0.f;
    if constexpr (P > 0) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) load_parts<P>(uni_g(part) + (size_t) b * HH + C::group(i, w) * 256 + lane * 8, (size_t) B * HH, 1.f, y[i]);
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(y[i][j], y[i][j], ss);
        ss = team_sum<8>(ss, w, red);
        if constexpr ((STAGE & FIRST) != 0) {
            if (threadIdx.x == 0) {
                seal(Tx(tx_ss) + b * kFlag, tag, ss, 0.f);
                drain();
            }
        }
        if constexpr (STAGE == FIRST) return;
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
                const int col = C::group(i, w) * 256 + lane * 8;
                load8(uni_g(post) + col, g_post[i]);
                load8(uni_g(res) + (size_t) b * HH + col, r[i]);
                load8(uni_g(pre) + col, g_pre[i]);
            }
        if constexpr ((STAGE & SECOND) != 0) {
            if (threadIdx.x == 0) {
                const float peer = __builtin_bit_cast(float, (u32) Wire{rx_ss, rx_stop, tx_stop, ledger, read}.sealed(rx_ss + b * kFlag, tag, 1).y);
                red[24] = own ? peer + ss : ss + peer;
            }
        }
        lds_barrier();
        const float n = rsqn(fmaf(red[24], 1.f / H, 1e-8f));
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) y[i][j] *= g_post[i][j] * n;
            }
    } else {
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
                const int col = C::group(i, w) * 256 + lane * 8;
                load8(uni_g(res) + (size_t) b * HH + col, r[i]);
                load8(uni_g(pre) + col, g_pre[i]);
            }
    }
    float ss = 0.f, am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            if constexpr (P > 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) r[i][j] += y[i][j];
                store8(uni_g(res) + (size_t) b * HH + col, r[i]);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss = fmaf(r[i][j], r[i][j], ss);
                y[i][j] = r[i][j] * g_pre[i][j];
                am = fmaxf(am, fabsf(y[i][j]));
            }
        }
    team_sum_max<8>(ss, am, w, red + 8);
    keep_half<H, HH, 8>(y, x, b, w, act_scale(am), ss);
}

constexpr int BLOCK = 32, PAGE = 64, REACH = 2048, MIX_ROWS = 8;
constexpr int AT_POS = 0, AT_KIN = B, AT_LOCAL = 2 * B, AT_GLOBAL = 3 * B, AT_FROM = 2 * B, AT_FILLED = 3 * B, AT_PAST = AT_FILLED + 1, AT_CHUNKS = AT_FILLED + 2, AT_FILLED_TWO = AT_FILLED + 3, ASK_WORDS = 4 * B;
FORGE_FI int asked(const u32* ask, int at) { return (int) ((const u32 FORGE_AS4*) ask)[at]; }

enum : int { KEPT_ROWS = 0, FIRST_ROW = 1, TAPPED_ROWS = 2, OTHER_FROM = 3, OTHER_FIRST = 4, ORDER_WORDS = 16 };
FORGE_FI int home(int kb, int blocks, int fresh_block) { return kb < blocks ? kb : fresh_block; }

FORGE_FI void put_half(u32* at, int high, float x) {
    const Gptr<_Float16> to = (Gptr<_Float16>) at;
    to[high] = (_Float16) x;
}

template <int KV, int CUT = 0>
__global__ void __launch_bounds__(256) score(const u32* q, const u32* keys, const u32* keys_two, u32* weights, float* tops, float* sums, const u32* ask, int ring, int reach, int fresh_block) {
    const int past = asked(ask, AT_PAST), filled = asked(ask, AT_FILLED), blocks = past + 1;
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), h = j / (SHARE * blocks) * SHARE + j % SHARE, kb = j / SHARE % blocks, lane = lane_id();
    if (h < QH) {
        const Gptr<const u32x4> k = (Gptr<const u32x4>) keys + ((size_t) home(kb, past, fresh_block) + h / (QH / KV) * (fresh_block + 1)) * 16 * 32;
        const Gptr<const u32x4> k_two = (Gptr<const u32x4>) (kb == past ? keys : keys_two) + ((size_t) home(kb, past, fresh_block) + h / (QH / KV) * (fresh_block + 1)) * 16 * 32;
        u32x4 v[AHEAD_K], v_two[AHEAD_K];
#pragma unroll
        for (int i = 0; i < AHEAD_K; ++i) {
            v[i] = k[i * 32 + lane];
            if constexpr (CUT > 0) v_two[i] = k_two[i * 32 + lane];
        }
        Pairs<B> s((const u32 FORGE_AS4*) q + h * (HD / 2) * B, 1);
        float a[B];
#pragma unroll
        for (int b = 0; b < B; ++b) a[b] = 0.f;
#pragma nounroll
        for (int st = 0; st < 16; st += AHEAD_K)
#pragma unroll
            for (int i = 0; i < AHEAD_K; ++i) {
#pragma unroll
                for (int c = 0; c < 4; c += 2) s.both(c, [&](int at, int b, u32 word) { a[b] = fdot2(CUT > 0 && b >= CUT ? v_two[i][at] : v[i][at], word, a[b]); });
                v[i] = k[(st + i + AHEAD_K) * 32 + lane];
                if constexpr (CUT > 0) v_two[i] = k_two[(st + i + AHEAD_K) * 32 + lane];
                FORGE_PIN();
            }
        const u32x16 FORGE_AS4* const about = (const u32x16 FORGE_AS4*) ask;
        const u32x16 pos = about[AT_POS / B], kin = about[AT_KIN / B];
        const bool now = kb == past;
        const int slot = kb * BLOCK + lane, last = filled - 1, off = last - slot;
        int at = last - (off < 0 ? off + ring : off % ring);
        if (now) at = lane < B ? (int) ((Gptr<const u32>) ask)[AT_POS + (lane & (B - 1))] : -1;
        else if (at >= filled || at < (int) ((const u32 FORGE_AS4*) ask)[AT_FROM]) at = -1;
        int at_two = at;
        if constexpr (CUT > 0) {
            const int filled_two = asked(ask, AT_FILLED_TWO), off_two = filled_two - 1 - slot;
            if (!now) {
                at_two = filled_two - 1 - (off_two < 0 ? off_two + ring : off_two % ring);
                if (at_two >= filled_two || at_two < (int) ((const u32 FORGE_AS4*) ask)[AT_FROM + B - 1]) at_two = -1;
            }
        }
        u32 pack[B];
        float top = 0.f, sum = 0.f;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int there = CUT > 0 && b >= CUT ? at_two : at;
            const bool seen = there >= 0 && there > (int) pos[b] - reach && (!now || (kin[b] >> lane & 1u));
            const float m = wmax32(seen ? a[b] : kBlind), e = seen ? expn(a[b] - m) : 0.f, z = wsum32(e);
            top = lane == b ? m : top;
            sum = lane == b ? z : sum;
            pack[b] = pack_half(e, xlanef<1>(e));
        }
        if (lane < B) {
            tops[(h * blocks + kb) * B + lane] = top;
            sums[(h * blocks + kb) * B + lane] = sum;
        }
        if (!(lane & 1)) {
            const Gptr<u32x4> to = (Gptr<u32x4>) weights + ((size_t) (h * blocks + kb) * 16 + lane / 2) * (B / 4);
#pragma unroll
            for (int i = 0; i < B / 4; ++i) to[i] = u32x4{pack[4 * i], pack[4 * i + 1], pack[4 * i + 2], pack[4 * i + 3]};
        }
    }
}

template <int KV, int CUT = 0>
__global__ void __launch_bounds__(256) mix(const u32* values, const u32* values_two, const u32* weights, const float* tops, const float* sums, float* part, float* total, const u32* ask, int fresh_block) {
    constexpr int N = MIX_ROWS;
    const int past = asked(ask, AT_PAST), chunks = asked(ask, AT_CHUNKS), blocks = past + 1;
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), h = j % QH, c = j / (QH * (B / N)), b0 = j / QH % (B / N) * N, lane = lane_id();
    if (c < chunks) {
        const Gptr<const float> t = (Gptr<const float>) tops + (size_t) h * blocks * B + b0;
        float top[N], z[N], all[N][4];
#pragma unroll
        for (int b = 0; b < N; ++b) {
            top[b] = kBlind;
            z[b] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) all[b][i] = 0.f;
        }
#pragma nounroll
        for (int kb = lane; kb < ((blocks + 31) & ~31); kb += 32) {
            float m[N];
#pragma unroll
            for (int b = 0; b < N; ++b) m[b] = kBlind;
            if (kb < blocks)
#pragma unroll
                for (int b = 0; b < N; b += 8) load8(t + kb * B + b, *(float (*)[8]) (m + b));
#pragma unroll
            for (int b = 0; b < N; ++b) top[b] = fmaxf(top[b], m[b]);
        }
#pragma unroll
        for (int b = 0; b < N; ++b) top[b] = wmax32(top[b]);
        const float FORGE_AS4* const m = (const float FORGE_AS4*) tops + (size_t) h * blocks * B + b0;
        const float FORGE_AS4* const s = (const float FORGE_AS4*) sums + (size_t) h * blocks * B + b0;
        const int first = c * blocks / chunks;
        Pairs<N> e((const u32 FORGE_AS4*) weights + (size_t) (h * blocks + first) * 16 * B + b0, B / N);
        const Gptr<const u32x4> V = (Gptr<const u32x4>) values + (size_t) (h / (QH / KV) * (fresh_block + 1)) * 16 * 32 + lane;
        static_assert(CUT == 0 || CUT == B - N / 2);
        const Gptr<const u32x4> V_two = (Gptr<const u32x4>) (b0 ? values_two : values) + (size_t) (h / (QH / KV) * (fresh_block + 1)) * 16 * 32 + lane;
        const auto two_at = [&](int block) __attribute__((always_inline)) { return block == fresh_block ? V : V_two; };
        int there = home(first, past, fresh_block);
        u32x4 ahead[AHEAD_K], ahead_two[AHEAD_K];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ahead[i] = V[((size_t) there * 16 + i) * 32];
            if constexpr (CUT > 0) ahead_two[i] = two_at(there)[((size_t) there * 16 + i) * 32];
        }
#pragma nounroll
        for (int kb = first; kb < (c + 1) * blocks / chunks; ++kb) {
            const int here = there;
            there = home(kb + 1, past, fresh_block);
            float now[N][4];
#pragma unroll
            for (int b = 0; b < N; ++b)
#pragma unroll
                for (int i = 0; i < 4; ++i) now[b][i] = 0.f;
#pragma nounroll
            for (int st = 0; st < 16; st += AHEAD_K)
#pragma unroll
                for (int k = 0; k < AHEAD_K; k += 2) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int t = st + k + 2 + i;
                        ahead[(k ^ 2) + i] = V[((size_t) (t < 16 ? here : there) * 16 + t % 16) * 32];
                        if constexpr (CUT > 0) ahead_two[(k ^ 2) + i] = two_at(t < 16 ? here : there)[((size_t) (t < 16 ? here : there) * 16 + t % 16) * 32];
                    }
                    FORGE_PIN();
                    e.both(k % 4, [&](int at, int b, u32 word) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) now[b][i] = fdot2(CUT > 0 && b >= N / 2 ? ahead_two[at][i] : ahead[at][i], word, now[b][i]);
                    });
                }
#pragma unroll
            for (int b = 0; b < N; ++b) {
                const float f = expn(m[kb * B + b] - top[b]);
                z[b] = fmaf(f, s[kb * B + b], z[b]);
#pragma unroll
                for (int i = 0; i < 4; ++i) all[b][i] = fmaf(f, now[b][i], all[b][i]);
            }
        }
#pragma unroll
        for (int b = 0; b < N; ++b) {
            *((Gptr<f32x4>) part + ((size_t) ((b0 + b) * QH + h) * chunks + c) * 32 + lane) = f32x4{all[b][0], all[b][1], all[b][2], all[b][3]};
            if (lane == 0) total[((b0 + b) * QH + h) * chunks + c] = z[b];
        }
    }
}

FORGE_FI float four_bits(float x) {
    const float hi = wmax32(x), lo = -wmax32(-x);
    const float sc = (float) (_Float16) fmaxf((hi > lo ? hi - lo : fabsf(hi)) / 15.f, 0x1p-24f);
    const float of = (float) (_Float16) (lo / sc);
    return (fminf(15.f, fmaxf(0.f, __builtin_rintf(x / sc - of))) + of) * sc;
}

template <int PARTS, bool GATED>
FORGE_FI void close_heads(f32x4 acc, float z, const float* raw, u32* x, LdsReal* red, FORGE_AS3 int* count) {
    const int b = blockIdx.x, h = threadIdx.x >> 5, lane = lane_id();
    const Gptr<const float> gate = (Gptr<const float>) raw + (size_t) b * ROWS_A + HALF_A + 2 * HD + h * HD + lane * 4;
    f32x4 g{};
    if constexpr (GATED) {
        g = *(Gptr<const f32x4>) gate;
#pragma unroll
        for (int p = 1; p < PARTS; ++p) g += *(Gptr<const f32x4>) (gate + (size_t) p * B * ROWS_A);
    }
    const float r = rcpn(fmaxf(z, 1.0e-30f));
    float y[8], am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[i] = acc[i] * r * (GATED ? sigmn(g[i]) : 1.f);
        am = fmaxf(am, fabsf(y[i]));
        y[4 + i] = xlanef<1>(y[i]);
    }
    const float sc = act_scale(team_max<16>(am, h, red)), k = rcpn(sc);
    u32 w[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i & 1] = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(y[i] * k) + 128.f, (u32) (i >> 1), w[i & 1]);
    w[0] ^= 0x80808080u;
    w[1] ^= 0x80808080u;
    const bool even = !(lane & 1);
    const int s = wsum32i(even ? dot4(w[1], 0x01010101u, dot4(w[0], 0x01010101u, 0)) : 0);
    const u32 at = h * (HD / 4) + lane;
    const Gptr<u32> X = uni_g(x);
    if (even) {
        X[at * B + b] = w[0];
        X[(at + 1) * B + b] = w[1];
    }
    if (lane == 0) count[h] = s;
    lds_barrier();
    if (lane == 0 && !(h & 1)) X[Half<2 * HALF_A>::SUMS + (h >> 1) * B + b] = __builtin_bit_cast(u32, (float) (count[h] + count[h + 1]));
    note_half<2 * HALF_A>(x, b, sc, 0.f);
}

template <int PARTS, bool GATED>
__global__ void __launch_bounds__(512) finish(const float* part, const float* total, const float* raw, u32* x, const u32* ask) {
    __shared__ float red[16];
    __shared__ int count[16];
    const int chunks = asked(ask, AT_CHUNKS), b = blockIdx.x, h = threadIdx.x >> 5, lane = lane_id();
    f32x4 acc{};
    float z = 0.f;
#pragma nounroll
    for (int c = 0; c < chunks; ++c) {
        acc += *((Gptr<const f32x4>) part + ((size_t) (b * QH + h) * chunks + c) * 32 + lane);
        z += total[(b * QH + h) * chunks + c];
    }
    close_heads<PARTS, GATED>(acc, z, raw, x, (LdsReal*) red, (FORGE_AS3 int*) count);
}

typedef AttnShape<QH, 1, HD, 8, Keys::I8, Feed::Scalar, true, 2> Whole;
typedef TwoLists<Whole> Shared;
constexpr int HEAD_GROUPS = B * (QH + 2) / 8, REF_WAVE = 32;
static_assert(B * (QH + 2) % 8 == 0 && PAGE == kPage);
constexpr int EVERY = 1 << 24;
constexpr int refs_from(int filled, int reach) { return filled < reach ? 0 : (filled - reach + 1) / PAGE; }
constexpr int refs_of(int filled, int from = 0) { return (filled + PAGE - 1) / PAGE - from + 1; }

template <bool LOCAL, int PARTS, bool PAIR>
__global__ void __launch_bounds__(256) heads(const float* raw, const u64* inc, u32* q, float* qf, u32* keys, u32* values, float* meta, PageRef* refs, u32* list, int* lowest, const u32* ask, const u32* pages, int filled, int reach, int fresh_page, int ring_pages, int ring_at, int book_at, int filled_two, int ring_at_two, int book_at_two, int cut, int span, int span_two) {
    constexpr int AT_KEPT = LOCAL ? AT_LOCAL : AT_GLOBAL;
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), h = j % (QH + 2), b = j / (QH + 2), lane = lane_id();
    if (b >= B) {
        const int i = (j - B * (QH + 2)) * REF_WAVE + lane;
        if (i < B) lowest[i] = (int) ask[AT_POS + i] - reach + 1;
        if constexpr (PAIR) {
            const int from_one = refs_from(filled, reach), one = refs_of(filled, from_one), from_two = refs_from(filled_two, reach), both = one + refs_of(filled_two, from_two);
            const bool two = i >= one;
            const int p = two ? from_two + i - one : from_one + i, full = two ? filled_two : filled, end = two ? both : one;
            if (i < end - 1) refs[i] = {LOCAL ? (u32) (p % ring_pages + (two ? ring_at_two : ring_at)) : pages[p + (two ? book_at_two : book_at)], p * PAGE, (1u << B) - 1u, (u32) imin(PAGE, full - p * PAGE)};
            if (i == end - 1) refs[i] = {(u32) fresh_page, 0, (1u << B) - 1u, (u32) B | kOwnPage};
            if (i < 6) list[i] = (u32) (i == 0 ? 0 : i == 1 ? one : i == 2 ? both : i == 3 ? cut : i == 4 ? span : span_two);
        } else {
            const int from = refs_from(filled, reach), n = refs_of(filled, from), p = from + i;
            if (i < n - 1) refs[i] = {LOCAL ? (u32) (p % ring_pages + ring_at) : pages[p + book_at], p * PAGE, (1u << B) - 1u, (u32) imin(PAGE, filled - p * PAGE)};
            if (i == n - 1) refs[i] = {(u32) fresh_page, 0, (1u << B) - 1u, (u32) B | kOwnPage};
            if (i < 2) list[i] = i ? (u32) n : 0u;
        }
        return;
    }
    float x[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float* at = raw + (size_t) b * ROWS_A + h * HD + i * 32 + lane;
        x[i] = at[0];
#pragma unroll
        for (int p = 1; p < PARTS; ++p) x[i] += at[(size_t) p * B * ROWS_A];
        ss = fmaf(x[i], x[i], ss);
    }
    if (h <= QH) {
        const float n = rsqn(fmaf(wsum32(ss), 1.f / HD, 1e-5f));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= n;
        if constexpr (LOCAL)
#pragma unroll
            for (int i = 0; i < 2; ++i) rope_pair(x[i], x[i + 2], rope_turn((int) ask[AT_POS + b], inc[i * 32 + lane]));
    }
    if (!LOCAL && h >= QH)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = four_bits(x[i]);
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(x[i]));
    m = fmaxf(wmax32(m), 1.0e-20f);
    const float k = 127.f * rcpn(m);
    u32 c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = (u32) (int) __builtin_rintf(x[i] * k) & 255u;
    if (h == QH + 1) {
        const u32 slots[2] = {(u32) (fresh_page * PAGE + b), ask[AT_KEPT + b]};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const u32 at = slots[s];
            if ((int) at < 0) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) poke<uint8_t>(values, ((at / 4) * HD + i * 32 + lane) * 4 + at % 4, (uint8_t) c[i]);
            if (lane == 0) {
                meta[meta_at(at, 1)] = log2n(m);
                meta[meta_at(at, 2)] = k;
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c[i] |= (u32) xlane<1>((int) c[i]) << 8;
        c[i] |= (u32) xlane<2>((int) c[i]) << 16;
    }
    if (h < QH) {
        if (!(lane & 3))
#pragma unroll
            for (int i = 0; i < 4; ++i) q[(b * QH + h) * (HD / 4) + i * 8 + lane / 4] = c[i];
        if (lane == 0) qf[b * QH + h] = m * (kLog2e / 127.f) * kScore;
        return;
    }
    const u32 slots[2] = {(u32) (fresh_page * PAGE + b), ask[AT_KEPT + b]};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const u32 at = slots[s];
        if ((int) at < 0) break;
        if (!(lane & 3))
#pragma unroll
            for (int i = 0; i < 4; ++i) keys[(size_t) at * (HD / 4) + i * 8 + lane / 4] = c[i];
        if (lane == 0) meta[meta_at(at, 0)] = m * (1.f / 127.f);
    }
}

template <int PARTS>
__global__ void __launch_bounds__(512) gather(const float* part, const float2* totals, const float* raw, u32* x, int runs) {
    __shared__ float red[16];
    __shared__ int count[16];
    const int b = blockIdx.x, h = threadIdx.x >> 5, lane = lane_id(), row = b * QH + h, hop = B * QH;
    const Gptr<const f32x2> t = (Gptr<const f32x2>) totals + row;
    float top = kBlind, z = 0.f;
#pragma nounroll
    for (int r = lane; r < ((runs + 31) & ~31); r += 32) top = fmaxf(top, r < runs ? ((Gptr<const float>) (t + (size_t) r * hop))[1] : kBlind);
    top = wmax32(top);
    f32x4 acc{};
#pragma nounroll
    for (int r = 0; r < runs; ++r) {
        const f32x2 now = t[(size_t) r * hop];
        const float f = exp2n(now[1] - top);
        z = fmaf(f, now[0], z);
        acc += f * *((Gptr<const f32x4>) part + ((size_t) r * hop + row) * 32 + lane);
    }
    close_heads<PARTS, true>(acc, z, raw, x, (LdsReal*) red, (FORGE_AS3 int*) count);
}

template <int F>
__global__ void __launch_bounds__(512) swiglu(const float* part, u32* x) {
    typedef Cols<F, 16> C;
    __shared__ float red[16];
    const int b = blockIdx.x, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    float z[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            const Gptr<const float> at = uni_g(part) + (size_t) b * 2 * F + C::group(i, w) * 256 + lane * 8;
            float u[8];
            load8(at, z[i]);
            load8(at + F, u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                z[i][j] = z[i][j] * sigmn(z[i][j]) * u[j];
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    }
    keep_half<2 * F, F, 16>(z, x, b, w, act_scale(team_max<16>(am, w, (LdsReal*) red)), 0.f);
}

__global__ void __launch_bounds__(64) bring(const u32* from, u32* to, int words) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    if (i < words) to[i] = from[i];
}

__global__ void __launch_bounds__(128) keep(const u64* pools, const u32* plan, const u32* order, int ring_fresh, int page_fresh) {
    const int l = blockIdx.x / B, i = blockIdx.x % B, d = threadIdx.x;
    if (i >= asked(order, KEPT_ROWS)) return;
    const bool local = l % 4 != 3;
    const int to = (int) plan[(local ? 1 : 2 + l / 4) * B + i], from = (local ? ring_fresh : page_fresh) * PAGE + (int) plan[i];
    if (to < 0) return;
    const Gptr<u32> keys = (Gptr<u32>) (uintptr_t) pools[3 * l];
    const Gptr<uint8_t> values = (Gptr<uint8_t>) (uintptr_t) pools[3 * l + 1];
    const Gptr<float> meta = (Gptr<float>) (uintptr_t) pools[3 * l + 2];
    if (d < HD / 4) keys[(size_t) to * (HD / 4) + d] = keys[(size_t) from * (HD / 4) + d];
    values[((size_t) (to / 4) * HD + d) * 4 + to % 4] = values[((size_t) (from / 4) * HD + d) * 4 + from % 4];
    if (d < 3) meta[meta_at(to, d)] = meta[meta_at(from, d)];
}

constexpr int RANKED = 1024, TEAMS = 512;
__global__ void __launch_bounds__(256) rank_tops(const float* logits, float* tops, u32* count, int rows, int teams, int groups) {
    const int b = blockIdx.x / groups, g = (blockIdx.x % groups) * 8 + (int) (threadIdx.x >> 5), lane = lane_id();
    if (g >= teams) return;
    if (g == 0 && lane == 0) count[b] = 0;
    const Gptr<const float> y = (Gptr<const float>) logits + (size_t) b * rows + g * 512 + lane;
    float m = kBlind;
#pragma nounroll
    for (int k = 0; k < 512; k += 32)
        if (g * 512 + k + lane < rows) m = fmaxf(m, y[k]);
    m = wmax32(m);
    if (lane == 0) tops[b * TEAMS + g] = m;
}
__global__ void __launch_bounds__(256) rank_cut(const float* tops, float* cut, int teams, int want) {
    __shared__ float v_[TEAMS];
    LdsReal* const v = (LdsReal*) v_;
    const int b = blockIdx.x;
    for (int i = threadIdx.x; i < TEAMS; i += 256) v[i] = i < teams ? tops[b * TEAMS + i] : kBlind;
    lds_barrier();
    const int last = (teams < want ? teams : want) - 1;
    for (int i = threadIdx.x; i < teams; i += 256) {
        const float vi = v[i];
        int above = 0;
#pragma nounroll
        for (int j = 0; j < teams; ++j) {
            const float vj = v[j];
            above += vj > vi || (vj == vi && j < i) ? 1 : 0;
        }
        if (above == last) cut[b] = vi;
    }
}
__global__ void __launch_bounds__(256) rank_list(const float* logits, const float* cut, u32* count, u32* ids, float* values, int rows, int teams, int groups, int first) {
    const int b = blockIdx.x / groups, g = (blockIdx.x % groups) * 8 + (int) (threadIdx.x >> 5), lane = lane_id();
    if (g >= teams) return;
    const Gptr<const float> y = (Gptr<const float>) logits + (size_t) b * rows;
    const float floor = cut[b];
#pragma nounroll
    for (int r = g * 512 + lane; r < (g + 1) * 512; r += 32)
        if (r < rows && y[r] >= floor) {
            const u32 n = atomicAdd(&count[b], 1u);
            if (n < (u32) RANKED) {
                ids[(size_t) b * RANKED + n] = first + r;
                values[(size_t) b * RANKED + n] = y[r];
            }
        }
}
__global__ void __launch_bounds__(256) rank_sort(const u32* count, const u32* dev_ids, const float* dev_values, u32* ranked, u32* out_ids, float* out_values, int keep_n) {
    __shared__ float sv_[RANKED];
    __shared__ u32 si_[RANKED];
    LdsReal* const sv = (LdsReal*) sv_;
    LdsWord* const si = (LdsWord*) si_;
    const int b = blockIdx.x;
    const u32 raw_n = count[b];
    if (raw_n == 0 || raw_n > (u32) RANKED) {
        if (threadIdx.x == 0) ranked[b] = raw_n;
        return;
    }
    const int n = (int) raw_n;
    for (int i = threadIdx.x; i < n; i += 256) {
        sv[i] = ((Gptr<const float>) dev_values)[(size_t) b * RANKED + i];
        si[i] = ((Gptr<const u32>) dev_ids)[(size_t) b * RANKED + i];
    }
    lds_barrier();
    for (int i = threadIdx.x; i < n; i += 256) {
        const float vi = sv[i];
        const u32 idi = si[i];
        int pos = 0;
#pragma nounroll
        for (int j = 0; j < n; ++j) {
            const float vj = sv[j];
            pos += (vj > vi || (vj == vi && si[j] < idi)) ? 1 : 0;
        }
        if (pos < keep_n) {
            out_ids[(size_t) b * RANKED + pos] = idi;
            out_values[(size_t) b * RANKED + pos] = vi;
        }
    }
    if (threadIdx.x == 0) ranked[b] = n < keep_n ? (u32) n : (u32) keep_n;
}

__global__ void __launch_bounds__(64) finish_pass(const u32* ledger, const u32* ready, u32* told, u32 epoch) {
    const int i = (int) threadIdx.x;
    if (i < 4) told[i] = ledger[i];
    else if (i < 6) told[i] = ready[i - 4];
#ifndef FORGE_LANES
    drain();
    lds_barrier();
    if (i == 0) tp::stv((V*) told + 16, epoch);
#else
    (void) epoch;
#endif
}

__global__ void __launch_bounds__(256) copy_rows(const float* from, float* to, int rows, int step_from, int step_to) {
    for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < rows * HH; i += gridDim.x * 1024)
        *(f32x4*) (to + (size_t) (i / HH) * step_to + i % HH) = *(const f32x4*) (from + (size_t) (i / HH) * step_from + i % HH);
}

#ifndef FORGE_LANES
__global__ void __launch_bounds__(32) gate(V* go, u32 tag) {
    if (threadIdx.x) return;
    const u64 start = tp::rtc();
    while (tp::ldv(go) != tag && tp::rtc() - start < relay::kMaxTicks) __builtin_amdgcn_s_sleep(127);
}
__global__ void __launch_bounds__(32) stamp(u32* at) {
    if (threadIdx.x) return;
    u64 core;
    asm volatile("s_memtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(core) :: "memory");
    at[0] = (u32) tp::rtc();
    at[1] = (u32) core;
}
#endif

}
