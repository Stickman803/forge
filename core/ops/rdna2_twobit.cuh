#pragma once
#include "rdna2_norms.cuh"

namespace forge::ops {

enum class TwoBit : int { Iq2K, Tern4, Tern5 };

constexpr int kTileRows = 32;
constexpr signed char kIq2Book[8] = {-31, -13, 1, 17, -26, -8, 6, 22};
constexpr u32 book_word(int at) {
    u32 v = 0;
    for (int i = 0; i < 4; ++i) v |= (u32) (unsigned char) kIq2Book[at + i] << (8 * i);
    return v;
}

template <TwoBit F> struct TwoFormat;
template <> struct TwoFormat<TwoBit::Iq2K> { static constexpr int COLS = 256, QUADS = 4, TAIL = 3; };
template <> struct TwoFormat<TwoBit::Tern4> { static constexpr int COLS = 512, QUADS = 8, TAIL = 1; };
template <> struct TwoFormat<TwoBit::Tern5> { static constexpr int COLS = 512, QUADS = 6, TAIL = 3; };

template <TwoBit F_, int ROWS_, int COLS_> struct TwoShape {
    static constexpr TwoBit F = F_;
    typedef TwoFormat<F> Fmt;
    static constexpr int ROWS = ROWS_, COLS = COLS_, TILES = ROWS / kTileRows, STEPS = COLS / Fmt::COLS;
    static constexpr int LANE_WORDS = Fmt::QUADS * 4 + Fmt::TAIL, STEP_WORDS = LANE_WORDS * kTileRows, TILE_WORDS = STEPS * STEP_WORDS;
    static constexpr size_t WORDS = (size_t) TILES * TILE_WORDS, BYTES = WORDS * 4;
    static_assert(ROWS % kTileRows == 0 && COLS % Fmt::COLS == 0);
};

typedef u32 u32x3 __attribute__((ext_vector_type(3), aligned(4)));

template <int QUADS, int TAIL> struct Loaded {
    u32 w[QUADS * 4 + TAIL];
};
template <int QUADS, int TAIL> FORGE_FI void pull_step(Gptr<const u32> at, int lane, Loaded<QUADS, TAIL>& v) {
    const u32 off = (u32) lane * 16u;
#pragma unroll
    for (int q = 0; q < QUADS; ++q) {
        const u32x4 t = *(Gptr<const u32x4>) ((Gptr<const char>) (at + q * 128) + off);
        v.w[q * 4] = t.x;
        v.w[q * 4 + 1] = t.y;
        v.w[q * 4 + 2] = t.z;
        v.w[q * 4 + 3] = t.w;
    }
    if constexpr (TAIL == 3) {
        const u32x3 t = *(Gptr<const u32x3>) ((Gptr<const char>) (at + QUADS * 128) + (u32) lane * 12u);
        v.w[QUADS * 4] = t.x;
        v.w[QUADS * 4 + 1] = t.y;
        v.w[QUADS * 4 + 2] = t.z;
    } else v.w[QUADS * 4] = *(Gptr<const u32>) ((Gptr<const char>) (at + QUADS * 128) + (u32) lane * 4u);
}

#ifdef FORGE_LANES
template <int B> FORGE_FI const u32 FORGE_AS4* settle(const u32 FORGE_AS4* x, int (&)[B]) { return x; }
#else
template <int B> FORGE_FI const u32 FORGE_AS4* settle(const u32 FORGE_AS4* x, int (&acc)[B]) {
    FORGE_PIN();
#pragma unroll
    for (int b = 0; b < B; ++b) asm volatile("" : "+v"(acc[b]));
    asm volatile("" : "+s"(x));
    return x;
}
#endif
FORGE_FI int mad24(int a, int b, int c) { return ((int) ((u32) a << 8) >> 8) * b + c; }
FORGE_FI float half_low(u32 v) { return (float) __builtin_bit_cast(half2, v).x; }
FORGE_FI float half_high(u32 v) { return (float) __builtin_bit_cast(half2, v).y; }

struct TwoArgs {
    const u32 *W, *X;
    const float *GS, *xs;
    float* out;
    u32 first, ring, distinct;
};

template <int B> FORGE_FI void iq2k_step(const Loaded<4, 3>& v, const u32 FORGE_AS4* x, float (&y)[B]) {
    constexpr u32 LOW = book_word(0), HIGH = book_word(4);
    const u32 head = v.w[16];
    int acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u32 shifted = (u32) ((int) (head << (15 - i)) >> 31) & 0x04040404u;
        const int scale = (int) (v.w[17 + i / 8] << (28 - 4 * (i % 8))) >> 28;
        int sum[B];
#pragma unroll
        for (int b = 0; b < B; ++b) sum[b] = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 weight = perm(HIGH, LOW, ((v.w[i] >> (2 * k)) & 0x03030303u) | shifted);
#pragma unroll
            for (int b = 0; b < B; ++b) sum[b] = dot4(weight, x[(i * 4 + k) * B + b], sum[b]);
        }
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = mad24(sum[b], scale, acc[b]);
        if (i % (B > 1 ? 2 : 4) == (B > 1 ? 1 : 3)) x = settle(x, acc);
    }
    const float d = half_low(head);
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = fmaf(d, (float) acc[b], y[b]);
}
template <int B> FORGE_FI void tern4_half(const u32* w, float d, const u32 FORGE_AS4* x, const float FORGE_AS4* gs, float (&y)[B]) {
    int acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 code = (w[i] >> (2 * k)) & 0x03030303u;
#pragma unroll
            for (int b = 0; b < B; ++b) acc[b] = dot4(code, x[(i * 4 + k) * B + b], acc[b]);
        }
        if (i % (B > 1 ? 2 : 4) == (B > 1 ? 1 : 3)) x = settle(x, acc);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = fmaf(d, (float) acc[b] - gs[b], y[b]);
}
template <int B> FORGE_FI void tern5_half(const u32* w, float d, const u32 FORGE_AS4* x, const float FORGE_AS4* gs, float (&y)[B]) {
    int acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0;
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        u32 even = w[i] & 0x00FF00FFu, odd = (w[i] >> 8) & 0x00FF00FFu;
        const int planes = i < 12 ? 5 : 4;
#pragma unroll
        for (int k = 0; k < planes; ++k) {
            even += even << 1;
            odd += odd << 1;
            const u32 code = perm(odd, even, 0x07030501u);
            even &= 0x00FF00FFu;
            odd &= 0x00FF00FFu;
#pragma unroll
            for (int b = 0; b < B; ++b) acc[b] = dot4(code, x[(i * 5 + k) * B + b], acc[b]);
        }
        if (B > 1 || i % 3 == 2) x = settle(x, acc);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = fmaf(d, (float) acc[b] - gs[b], y[b]);
}

template <class S, int B, int CHAIN>
FORGE_JOB void two_job(const TwoArgs& a, int job_) {
    typedef typename S::Fmt Fmt;
    const int job = rfl(job_), lane = lane_id(), jobs = S::TILES / CHAIN;
    const u32 nth = (u32) (job / jobs), expert = (a.first + nth) % a.ring;
    const u32 FORGE_AS4* X = (const u32 FORGE_AS4*) uni(a.X);
    const float FORGE_AS4* GS = (const float FORGE_AS4*) uni(a.GS);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(a.xs);
    const Gptr<float> out = uni_g(a.out) + (size_t) (expert % a.distinct) * B * S::ROWS;
    Gptr<const u32> at = uni_g(a.W) + (size_t) expert * S::WORDS + (size_t) (job % jobs) * CHAIN * S::TILE_WORDS;
#pragma nounroll
    for (int c = 0; c < CHAIN; ++c) {
        float y[B];
#pragma unroll
        for (int b = 0; b < B; ++b) y[b] = 0.f;
#pragma nounroll
        for (int s = 0; s < S::STEPS; ++s) {
            Loaded<Fmt::QUADS, Fmt::TAIL> v;
            pull_step(at, lane, v);
            at += S::STEP_WORDS;
            const u32 FORGE_AS4* x = X + s * (Fmt::COLS / 4) * B;
            if constexpr (S::F == TwoBit::Iq2K) iq2k_step<B>(v, x, y);
            else {
                const float FORGE_AS4* gs = GS + s * 2 * B;
                if constexpr (S::F == TwoBit::Tern4) {
                    tern4_half<B>(v.w, half_low(v.w[32]), x, gs, y);
                    tern4_half<B>(v.w + 16, half_high(v.w[32]), x + 64 * B, gs + B, y);
                } else {
                    tern5_half<B>(v.w, half_low(v.w[26]), x, gs, y);
                    tern5_half<B>(v.w + 13, half_high(v.w[26]), x + 64 * B, gs + B, y);
                }
            }
        }
        const int row = ((job % jobs) * CHAIN + c) * kTileRows + lane;
#pragma unroll
        for (int b = 0; b < B; ++b) out[(size_t) b * S::ROWS + row] = y[b] * xs[b];
    }
}

template <class S, int B, int CHAIN>
__global__ void __launch_bounds__(32) k_two(const u32* W, const u32* X, const float* GS, const float* xs, float* out, u32 first, u32 ring, u32 distinct) {
    two_job<S, B, CHAIN>({W, X, GS, xs, out, first, ring, distinct}, (int) blockIdx.x);
}

template <class S>
FORGE_JOB void read_job(const u32* W_, u32* out_, u32 first, u32 ring, int job_) {
    typedef typename S::Fmt Fmt;
    const int job = rfl(job_), lane = lane_id();
    Gptr<const u32> at = uni_g(W_) + (size_t) ((first + (u32) (job / S::TILES)) % ring) * S::WORDS + (size_t) (job % S::TILES) * S::TILE_WORDS;
    u32 all = 0;
#pragma nounroll
    for (int s = 0; s < S::STEPS; ++s) {
        Loaded<Fmt::QUADS, Fmt::TAIL> v;
        pull_step(at, lane, v);
        at += S::STEP_WORDS;
#pragma unroll
        for (int i = 0; i < S::LANE_WORDS; ++i) all ^= v.w[i];
    }
    uni_g(out_)[(size_t) (job % S::TILES) * kTileRows + lane] = all;
}
template <class S> __global__ void __launch_bounds__(32) k_read(const u32* W, u32* out, u32 first, u32 ring) { read_job<S>(W, out, first, ring, (int) blockIdx.x); }

}
