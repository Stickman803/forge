#pragma once
#include "rdna2_lanerow.cuh"

namespace forge::ops {

constexpr int kColumnTeamRows = 64, kColumnGroup = 32;
__host__ __device__ constexpr size_t column_bytes(int rows, int cols) { return (size_t) (cols / kColumnGroup) * (size_t) (kColumnGroup + 1) * (size_t) rows; }
__host__ __device__ constexpr int column_teams(int rows) { return rows / kColumnTeamRows; }

struct ColumnMat {
    u32* w = nullptr;
    int rows = 0, cols = 0;
};

__global__ void __launch_bounds__(32)
k_columns_from_rows(const u32* W_, u32* to_, int rows_, int cols_) {
    const int rows = rfl(rows_), cols = rfl(cols_), row = rfl((int) blockIdx.x) * 32 + lane_id();
    const LaneRows at = lane_rows(Grid::Fp8, rows, cols);
    const Gptr<const char> from = (Gptr<const char>) uni_g(W_);
    const Gptr<unsigned char> to = (Gptr<unsigned char>) uni_g(to_);
#pragma nounroll
    for (int s = 0; s < cols / 16; ++s) {
        const u32x4 v = *(Gptr<const u32x4>) (from + ((size_t) s * rows + row) * 16u);
        const size_t group = (size_t) (s >> 1) * (size_t) (kColumnGroup + 1) * (size_t) rows + (size_t) row;
        if ((s & 1) == 0) {
            const u32 e = *(Gptr<const u32>) (from + at.step + ((size_t) (s >> 3) * rows + row) * 4u);
            to[group] = (unsigned char) (e >> (((s >> 1) & 3) * 8));
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) to[group + (size_t) (1 + (s & 1) * 16 + k) * (size_t) rows] = (unsigned char) (v[k >> 2] >> ((k & 3) * 8));
    }
}

template <int B> constexpr int active_columns_lds() { return 8 * 2 * B * 32; }
template <int B>
FORGE_JOB void active_columns_job(const Spot& spot, const u32* W_, const float* x_, float* y_, int rows_, int cols_, int xs_, int ys_, int T_) {
    constexpr int R = 2, FEW = 4;
    LdsReal* const part = (LdsReal*) spot.lds;
    const int rows = rfl(rows_), cols = rfl(cols_), xs = rfl(xs_), ys = rfl(ys_), T = rfl(T_), lane = lane_id(), wave = rfl(spot.tid >> 5);
    const int groups = cols / kColumnGroup, g1 = rfl((wave + 1) * groups / 8), row = rfl(spot.job) * kColumnTeamRows + lane * R;
    const Gptr<const char> W = (Gptr<const char>) uni_g(W_);
    const Gptr<const float> x = uni_g(x_);
    const Gptr<float> y = uni_g(y_);
    struct Ahead {
        float x[B];
        u32 step;
    };
    const auto bring = [&](int g) __attribute__((always_inline)) {
        Ahead a;
#pragma unroll
        for (int b = 0; b < B; ++b) a.x[b] = x[(size_t) b * xs + (size_t) g * kColumnGroup + lane];
        a.step = *(Gptr<const uint16_t>) (W + (size_t) g * (size_t) (kColumnGroup + 1) * (size_t) rows + row);
        return a;
    };
    float acc[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    int g = rfl(wave * groups / 8);
    Ahead next = bring(g);
#pragma nounroll
    for (; g < g1; ++g) {
        const Ahead now = next;
        if (g + 1 < g1) next = bring(g + 1);
        bool on = false;
#pragma unroll
        for (int b = 0; b < B; ++b) on = on || (b < T && now.x[b] != 0.f);
        u32 left = ballot(on);
        const Gptr<const char> at = W + ((size_t) g * (size_t) (kColumnGroup + 1) + 1u) * (size_t) rows + row;
        float sum[R][B];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < B; ++b) sum[r][b] = 0.f;
#pragma nounroll
        while (left) {
            u32 v[FEW][4];
            u32 go = left;
#pragma unroll
            for (int q = 0; q < FEW; ++q) {
#pragma unroll
                for (int i = 0; i < 4; ++i) v[q][i] = 0u;
                if (!left) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = left ? __builtin_ctz(left) : 0;
                    v[q][i] = *(Gptr<const uint16_t>) (at + (size_t) c * (size_t) rows);
                    left &= left - 1u;
                }
            }
#pragma unroll
            for (int q = 0; q < FEW; ++q) {
                if (!go) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const bool real = go != 0u;
                    const int c = real ? __builtin_ctz(go) : 0;
                    go &= go - 1u;
                    const u32 d = v[q][i];
                    const float w0 = half_f(((d & 0x7Fu) << 7) | ((d & 0x80u) << 8)), w1 = half_f(((d & 0x7F00u) >> 1) | (d & 0x8000u));
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        const float a = real ? __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, now.x[b]), c)) : 0.f;
                        sum[0][b] = fmaf(w0, a, sum[0][b]);
                        sum[1][b] = fmaf(w1, a, sum[1][b]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float scale = bits_f((u32) ((int) (signed char) (now.step >> (r * 8)) + 135) << 23);
#pragma unroll
            for (int b = 0; b < B; ++b) acc[r][b] = fmaf(sum[r][b], scale, acc[r][b]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) part[((wave * R + r) * B + b) * 32 + lane] = acc[r][b];
    lds_barrier();
    if (wave) return;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        if (b >= T) continue;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[r][b];
#pragma unroll
            for (int k = 1; k < 8; ++k) a += part[((k * R + r) * B + b) * 32 + lane];
            y[(size_t) b * ys + (size_t) (row + r)] = a;
        }
    }
}
template <int B>
__global__ void __launch_bounds__(256)
k_active_columns(const u32* W, const float* x, float* y, int rows, int cols, int xs, int ys, int T) {
    __shared__ u32 lds[active_columns_lds<B>()];
    active_columns_job<B>(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, W, x, y, rows, cols, xs, ys, T);
}

}
