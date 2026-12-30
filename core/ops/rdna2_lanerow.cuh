#pragma once
#include "rdna2_norms.cuh"

namespace forge::ops {

enum class Grid : int { Fp8, Fp6 };

struct LaneRows {
    size_t high = 0, step = 0, tail = 0, bytes = 0;
};
__host__ __device__ constexpr size_t lane_pad(size_t n) { return (n + 255u) & ~(size_t) 255u; }
__host__ __device__ constexpr LaneRows lane_rows(Grid g, int rows, int cols, int tail = 0) {
    const size_t codes = (size_t) ((rows + 31) / 32) * 32u * (size_t) cols;
    const bool six = g == Grid::Fp6;
    LaneRows l;
    l.high = lane_pad(six ? codes / 2 : codes);
    l.step = l.high + (six ? lane_pad(codes / 4) : 0);
    l.tail = l.step + lane_pad(codes / 32);
    l.bytes = l.tail + lane_pad((size_t) tail * (size_t) cols * 2u);
    return l;
}

template <class T> using Sptr = const T FORGE_AS4*;
FORGE_FI float bits_f(u32 u) { return __builtin_bit_cast(float, u); }
FORGE_FI float half_f(u32 u) { return (float) __builtin_bit_cast(_Float16, (uint16_t) u); }

FORGE_FI void six_bits(const u32 (&v)[3], u32 (&c)[4]) {
    c[0] = (v[0] & 0x0F0F0F0Fu) | ((v[2] & 0x03030303u) << 4);
    c[1] = ((v[0] >> 4) & 0x0F0F0F0Fu) | (((v[2] >> 2) & 0x03030303u) << 4);
    c[2] = (v[1] & 0x0F0F0F0Fu) | (((v[2] >> 4) & 0x03030303u) << 4);
    c[3] = ((v[1] >> 4) & 0x0F0F0F0Fu) | (((v[2] >> 6) & 0x03030303u) << 4);
}

#if defined(FORGE_WHOLE_PASS) && !defined(FORGE_LANES)
constexpr bool kLanePieces = true;
FORGE_FI int once(int v) {
    asm volatile("" : "+s"(v));
    return v;
}
#else
constexpr bool kLanePieces = false;
FORGE_FI int once(int v) { return v; }
#endif

template <Grid G> FORGE_FI void lane_weights(const u32 (&v)[4], float (&w)[16]) {
    u32 c[4] = {v[0], v[1], v[2], v[3]};
    if constexpr (G == Grid::Fp6) six_bits({v[0], v[1], v[2]}, c);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const u32 d = c[k];
        const u32 even = G == Grid::Fp6 ? ((d & 0x001F001Fu) << 7) | ((d & 0x00200020u) << 10) : ((d & 0x007F007Fu) << 7) | ((d & 0x00800080u) << 8);
        const u32 odd = G == Grid::Fp6 ? ((d & 0x1F001F00u) >> 1) | ((d & 0x20002000u) << 2) : ((d & 0x7F007F00u) >> 1) | (d & 0x80008000u);
        w[k * 4 + 0] = half_f(even);
        w[k * 4 + 1] = half_f(odd);
        w[k * 4 + 2] = half_f(even >> 16);
        w[k * 4 + 3] = half_f(odd >> 16);
    }
}

FORGE_FI void lane_out(Gptr<float> y, Gptr<float> y2, int row, int t, int ys, int split, int ys2, float v) {
    if (row < split) y[(size_t) t * ys + row] = v;
    else y2[(size_t) t * ys2 + (row - split)] = v;
}

template <int B, int KS>
FORGE_FI void lane_tail_row(Gptr<const u32> W, Gptr<const float> x, LdsReal* part, int tid, int n, int cols, int xs, float (&out)[B]) {
    const int lane = lane_id(), wave = tid >> 5;
    float s[B] = {};
#pragma nounroll
    for (int i = tid; i < cols / 8; i += KS * 32) {
        const u32x4 v = *(Gptr<const u32x4>) (W + (size_t) n * (cols / 2) + (size_t) i * 4);
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const Gptr<const f32x4> p = (Gptr<const f32x4>) (x + (size_t) b * xs + (size_t) i * 8);
            const f32x4 x0 = p[0], x1 = p[1];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float a = k < 2 ? x0[k * 2] : x1[k * 2 - 4], c = k < 2 ? x0[k * 2 + 1] : x1[k * 2 - 3];
                s[b] = fmaf(bits_f(v[k] & 0xFFFF0000u), c, fmaf(bits_f(v[k] << 16), a, s[b]));
            }
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float all = wsum32(s[b]);
        if (lane == 0) part[wave * B + b] = all;
    }
    lds_barrier();
#pragma unroll
    for (int b = 0; b < B; ++b) {
        out[b] = 0.f;
#pragma unroll
        for (int k = 0; k < KS; ++k) out[b] += part[k * B + b];
    }
}

template <int B, int KS> constexpr int lane_lds() { return KS * 2 * B * 32; }
template <Grid G, int B, int KS>
FORGE_JOB void lane_rows_job(const Spot& spot, const u32* W_, const float* x_, float* y_, float* y2_, int rows_, int cols_, int xs_, int ys_, int split_, int ys2_, int rows_now, int tail_, int relu2, float clamp) {
    constexpr int R = 2;
    constexpr bool SIX = G == Grid::Fp6;
    LdsReal* const part = (LdsReal*) spot.lds;
    const int rows = rfl(rows_), cols = rfl(cols_), xs = rfl(xs_), ys = rfl(ys_), split = rfl(split_), ys2 = rfl(ys2_), T = rfl(rows_now), tail = rfl(tail_);
    const int nblk = (rows + 31) >> 5, groups = (nblk + R - 1) / R, j = rfl(spot.job);
    const LaneRows at = lane_rows(G, rows, cols, tail);
    const Gptr<const char> base = (Gptr<const char>) uni_g(W_);
    const Gptr<float> y = uni_g(y_), y2 = uni_g(y2_);
    if (j >= groups) {
        float out[B];
        const int n = j - groups;
        lane_tail_row<B, KS>((Gptr<const u32>) (base + at.tail), uni_g(x_), part, spot.tid, n, cols, xs, out);
#pragma unroll
        for (int b = 0; b < B; ++b)
            if (spot.tid == b && b < T) lane_out(y, y2, rows + n, b, ys, split, ys2, out[b]);
        return;
    }
    const int lane = lane_id(), wave = rfl(spot.tid >> 5), S = cols >> 4;
    const int packs = S >> 3, s0 = wave * packs / KS * 8, s1 = (wave + 1) * packs / KS * 8;
    const Sptr<float> X = (Sptr<float>) uni(x_);
    const size_t N = (size_t) nblk * 32u;
    const Gptr<const char> high = base + at.high, step = base + at.step;
    int first[R];
#pragma unroll
    for (int r = 0; r < R; ++r) first[r] = (j * R + r < nblk ? j * R + r : nblk - 1) * 32;
    float acc[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    u32 group[R] = {};
#pragma nounroll
    for (int s = s0; s < s1; s += 2) {
        u32 v[2][R][4];
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t i = (size_t) (s + g) * N + first[r];
                if constexpr (SIX) {
                    const u32x2 lo = ((Gptr<const u32x2>) (base + i * 8u))[lane];
                    v[g][r][0] = lo.x;
                    v[g][r][1] = lo.y;
                    v[g][r][2] = ((Gptr<const u32>) (high + i * 4u))[lane];
                    v[g][r][3] = 0u;
                } else {
                    const u32x4 q = ((Gptr<const u32x4>) (base + i * 16u))[lane];
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[g][r][k] = q[k];
                }
            }
        if ((s & 7) == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t i = (size_t) (s >> 3) * N + first[r];
                group[r] = ((Gptr<const u32>) (step + i * 4u))[lane];
            }
        }
        float sum[R][B];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < B; ++b) sum[r][b] = 0.f;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            constexpr int PART = B > 1 && kLanePieces ? 8 : 16;
            float w[R][16];
#pragma unroll
            for (int r = 0; r < R; ++r) lane_weights<G>(v[g][r], w[r]);
#pragma unroll
            for (int p = 0; p < 16; p += PART) {
                const int first_x = PART < 16 ? once((s + g) * 16 + p) : (s + g) * 16;
                float xv[B][PART];
#pragma unroll
                for (int b = 0; b < B; ++b)
#pragma unroll
                    for (int e = 0; e < PART; ++e) xv[b][e] = X[(size_t) b * xs + (size_t) first_x + e];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int e = 0; e < PART; ++e)
#pragma unroll
                        for (int b = 0; b < B; ++b) sum[r][b] = fmaf(w[r][p + e], xv[b][e], sum[r][b]);
                if constexpr (B > 1) FORGE_PIN();
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int q = (s >> 1) & 3;
            const float scale = bits_f((u32) ((int) (signed char) (group[r] >> (q * 8)) + 127 + (G == Grid::Fp6 ? 14 : 8)) << 23);
#pragma unroll
            for (int b = 0; b < B; ++b) acc[r][b] = fmaf(sum[r][b], scale, acc[r][b]);
        }
    }
    if constexpr (KS > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < B; ++b) part[((wave * R + r) * B + b) * 32 + lane] = acc[r][b];
        lds_barrier();
        if (wave) return;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = (j * R + r) * 32 + lane;
        if (row >= rows) continue;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float a = acc[r][b];
#pragma unroll
            for (int k = 1; k < KS; ++k) a += part[((k * R + r) * B + b) * 32 + lane];
            if (relu2) a = act<Act::Relu2>(a, clamp);
            if (b < T) lane_out(y, y2, row, b, ys, split, ys2, a);
        }
    }
}

template <Grid G, int B, int KS>
__global__ void __launch_bounds__(KS * 32)
k_lane_rows(const u32* W_, const float* x_, float* y_, float* y2_, int rows_, int cols_, int xs_, int ys_, int split_, int ys2_, int rows_now, int tail_, int relu2, float clamp) {
    __shared__ float part[lane_lds<B, KS>()];
#ifndef FORGE_LANES
    asm volatile("s_dcache_inv" ::: "memory");
#endif
    lane_rows_job<G, B, KS>(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) part}, W_, x_, y_, y2_, rows_, cols_, xs_, ys_, split_, ys2_, rows_now, tail_, relu2, clamp);
}

__host__ constexpr int lane_groups(int rows, int tail) { return ((rows + 31) / 32 + 1) / 2 + tail; }

struct LaneMat {
    u32* w = nullptr;
    int rows = 0, cols = 0, tail = 0;
    Grid grid = Grid::Fp6;
    LaneRows at() const { return lane_rows(grid, rows, cols, tail); }
    const u32* steps() const { return w + at().step / 4; }
    const u32* tails() const { return w + at().tail / 4; }
    int span() const { return (rows + 31) / 32 * 32; }
};

}
