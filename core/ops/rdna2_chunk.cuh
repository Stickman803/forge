#pragma once
#include "rdna2_lanerow.cuh"
#include "rdna2_moe.cuh"

namespace forge::ops {

typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));

constexpr int kChunkTile = 32, kChunkStep = 64, kChunkRun = 64, kChunkWindows = 16;
constexpr int kBf16Shift = 8, kActShift = 7;

struct ChunkHead {
    u32 runs, held, first[kChunkWindows + 1];
};
struct ChunkRun {
    u32 a, b, from, to;
};
static_assert(sizeof(ChunkRun) == 16);

constexpr int chunk_tiles(int T) { return (T + kChunkTile - 1) / kChunkTile; }
constexpr int chunk_sets(int rows) { return (rows + 63) / 64; }
constexpr int chunk_runs(int experts, int cap) { return experts + cap / kChunkRun + 1; }
constexpr size_t half_words(int cols, int T) { return (size_t) T * (size_t) (cols / 2); }

FORGE_FI u32 half_scale(int k) {
    const u32 h = k <= 14 ? (u32) (15 - k) << 10 : k <= 24 ? 1u << (24 - k) : 0u;
    return h | h << 16;
}
FORGE_FI u32 half_mul(u32 a, u32 b) { return __builtin_bit_cast(u32, __builtin_bit_cast(half2, a) * __builtin_bit_cast(half2, b)); }
FORGE_FI u32 bf16_pair(u32 v) {
    constexpr unsigned short cut = (112 - kBf16Shift) << 7;
    const u16x2 e = __builtin_elementwise_sub_sat(__builtin_bit_cast(u16x2, v & 0x7fff7fffu), u16x2{cut, cut});
    return __builtin_bit_cast(u32, (u16x2) (e << 3)) | (v & 0x80008000u);
}
FORGE_FI void e4m3_pairs(u32 d, u32& lo, u32& hi) {
    const u32 top = (d & 0x80808080u) | ((d >> 1) & 0x3f3f3f3fu), low = (d << 7) & 0x80808080u;
    lo = perm(top, low, 0x05010400u);
    hi = perm(top, low, 0x07030602u);
}
FORGE_FI void e2m3_pairs(u32 d, u32& lo, u32& hi) {
    const u32 top = ((d & 0x20202020u) << 2) | ((d >> 1) & 0x0f0f0f0fu), low = (d << 7) & 0x80808080u;
    lo = perm(top, low, 0x05010400u);
    hi = perm(top, low, 0x07030602u);
}
FORGE_FI void e2m1_pairs(u32 code, u32& lo, u32& hi) {
    const u32 top = perm(0x46444240u, 0x3e3c3800u, code & 0x07070707u) | ((code << 4) & 0x80808080u);
    lo = perm(0u, top, 0x010c000cu);
    hi = perm(0u, top, 0x030c020cu);
}
FORGE_FI int top_byte(int m, u32 v) {
    return imax(imax(imax(m, (int) (v & 255u)), imax((int) ((v >> 8) & 255u), (int) ((v >> 16) & 255u))), (int) (v >> 24));
}
FORGE_FI int top_signed(int m, u32 v) {
    return imax(imax(imax(m, (int) (signed char) v), imax((int) (signed char) (v >> 8), (int) (signed char) (v >> 16))), (int) v >> 24);
}

struct Bf16Rows {
    struct Row {
        Gptr<const u32> w;
    };
    Gptr<const u32> W;
    int stride, col0, cols;
    FORGE_FI Bf16Rows(const u32* w, const u32*, int stride_, int col0_, int cols_) : W(uni_g(w)), stride(rfl(stride_)), col0(rfl(col0_)), cols(rfl(cols_)) {}
    FORGE_FI Row open(int r) const { return {W + (size_t) r * (size_t) (stride / 2) + (size_t) (col0 / 2)}; }
    FORGE_FI float scale(const Row&) const { return 1.f / (float) (1 << kBf16Shift); }
    FORGE_FI void step(const Row& q, int s, u32 (&o)[32]) const {
        const Gptr<const u32x4> p = (Gptr<const u32x4>) (q.w + (size_t) s * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u32x4 v = p[i];
            o[i * 4] = bf16_pair(v.x);
            o[i * 4 + 1] = bf16_pair(v.y);
            o[i * 4 + 2] = bf16_pair(v.z);
            o[i * 4 + 3] = bf16_pair(v.w);
        }
    }
};

struct E4m3Rows {
    struct Row {
        Gptr<const u32> w, s;
        int top;
    };
    Gptr<const u32> W, S;
    int stride, col0, cols;
    FORGE_FI E4m3Rows(const u32* w, const u32* s, int stride_, int col0_, int cols_) : W(uni_g(w)), S(uni_g(s)), stride(rfl(stride_)), col0(rfl(col0_)), cols(rfl(cols_)) {}
    FORGE_FI Row open(int r) const {
        Row q{W + (size_t) r * (size_t) (stride / 4) + (size_t) (col0 / 4), S + (size_t) r * (size_t) (stride / 128) + (size_t) (col0 / 128), -128};
#pragma nounroll
        for (int i = 0; i < cols / 128; ++i) q.top = top_signed(q.top, q.s[i]);
        return q;
    }
    FORGE_FI float scale(const Row& q) const { return __builtin_bit_cast(float, (u32) (q.top + 127 + 8) << 23); }
    FORGE_FI void step(const Row& q, int s, u32 (&o)[32]) const {
        const Gptr<const u32x4> p = (Gptr<const u32x4>) (q.w + (size_t) s * 16);
        const u32 e = q.s[s >> 1] >> (16 * (s & 1));
        const u32 k[2] = {half_scale(q.top - (int) (signed char) e), half_scale(q.top - (int) (signed char) (e >> 8))};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32x4 v = p[i];
            const u32 d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u32 lo, hi;
                e4m3_pairs(d[j], lo, hi);
                o[i * 8 + j * 2] = half_mul(lo, k[i >> 1]);
                o[i * 8 + j * 2 + 1] = half_mul(hi, k[i >> 1]);
            }
        }
    }
};

constexpr int lane_origin(int row, int col) { return row << 16 | col; }

template <Grid G> struct LaneReader {
    struct Row {
        Gptr<const u32> s;
        int row, top;
    };
    static constexpr int kLift = G == Grid::Fp6 ? 12 : 0, kGrid = G == Grid::Fp6 ? 14 : 8, kCodes = G == Grid::Fp6 ? 2 : 4;
    Gptr<const u32> W, S;
    int all, row0, col0, cols;
    FORGE_FI LaneReader(const u32* w, const u32* s, int rows_all, int origin, int cols_)
        : W(uni_g(w)), S(uni_g(s)), all(rfl(rows_all)), row0(rfl(origin) >> 16), col0(rfl(origin) & 0xffff), cols(rfl(cols_)) {}
    FORGE_FI Row open(int r) const {
        Row q{S + (size_t) (col0 / 128) * (size_t) all + (size_t) (row0 + r), row0 + r, -128};
#pragma nounroll
        for (int i = 0; i < cols / 128; ++i) q.top = top_signed(q.top, q.s[(size_t) i * (size_t) all]);
        return q;
    }
    FORGE_FI float scale(const Row& q) const { return bits_f((u32) (q.top + 127 + kGrid - kLift) << 23); }
    FORGE_FI void step(const Row& q, int s, u32 (&o)[32]) const {
        const Gptr<const u32> high = W + (size_t) ((u32) ((size_t) (S - W) >> 6) / 3u) * 128u;
        const u32 e = q.s[(size_t) (s >> 1) * (size_t) all] >> (16 * (s & 1));
        const u32 k[2] = {half_scale(q.top - (int) (signed char) e - kLift), half_scale(q.top - (int) (signed char) (e >> 8) - kLift)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t at = (size_t) (col0 / 16 + s * 4 + i) * (size_t) all;
            u32 c[4];
            if constexpr (G == Grid::Fp6) {
                const u32x2 lo = ((Gptr<const u32x2>) (W + at * kCodes))[q.row];
                six_bits({lo.x, lo.y, (high + at)[q.row]}, c);
            } else {
                const u32x4 v = ((Gptr<const u32x4>) (W + at * kCodes))[q.row];
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j] = v[j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u32 lo, hi;
                if constexpr (G == Grid::Fp6) e2m3_pairs(c[j], lo, hi);
                else e4m3_pairs(c[j], lo, hi);
                o[i * 8 + j * 2] = half_mul(lo, k[i >> 1]);
                o[i * 8 + j * 2 + 1] = half_mul(hi, k[i >> 1]);
            }
        }
    }
};

template <class S, bool DOWN> struct PlaneRows {
    static_assert((DOWN ? S::DOWN_CODEC : S::CODEC) == Codec::Mxfp4 && !S::GATED);
    static constexpr int ROWS = DOWN ? S::DIM : S::UP, COLS = DOWN ? S::HID : S::DIM, STRIPES = COLS / 128;
    struct Row {
        Gptr<const u32> a, b, s;
        int top;
    };
    Gptr<const u32> A, B, E;
    FORGE_FI PlaneRows(const u32* poolA, const u32* poolB, u32 sa, u32 sb) {
        const Gptr<const u32> pa = uni_g(poolA) + (size_t) sa * (S::A_BYTES / 4), pb = uni_g(poolB) + (size_t) sb * (S::B_BYTES / 4);
        A = pa + (DOWN ? S::UP_CODES / 4 : 0u);
        B = pb + (DOWN ? S::UP_CODES / 4 : 0u);
        E = pa + (S::AUX_AT + (DOWN ? S::pad(S::UP_AUX) : 0u)) / 4;
    }
    FORGE_FI Row open(int r) const {
        Row q{A + (size_t) r * (size_t) (STRIPES * 8), B + (size_t) r * (size_t) (STRIPES * 8), E + (size_t) r * (size_t) STRIPES, 0};
#pragma nounroll
        for (int i = 0; i < STRIPES; ++i) q.top = top_byte(q.top, q.s[i]);
        return q;
    }
    FORGE_FI float scale(const Row& q) const { return __builtin_bit_cast(float, (u32) q.top << 23); }
    FORGE_FI void step(const Row& q, int s, u32 (&o)[32]) const {
        const int stripe = s >> 1, half = s & 1;
        const Gptr<const u32x4> pa = (Gptr<const u32x4>) (q.a + (size_t) stripe * 8), pb = (Gptr<const u32x4>) (q.b + (size_t) stripe * 8);
        const u32x4 a0 = pa[0], a1 = pa[1], b0 = pb[0], b1 = pb[1];
        const u32 a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        const u32 e = q.s[stripe] >> (16 * half);
        const u32 k[2] = {half_scale(q.top - (int) (e & 255u)), half_scale(q.top - (int) ((e >> 8) & 255u))};
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int at = 2 * (half * 2 + g);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const u32 code = (((a[d] >> at) & 0x03030303u) << 2) | ((b[d] >> at) & 0x03030303u);
                u32 lo, hi;
                e2m1_pairs(code, lo, hi);
                o[g * 16 + d * 2] = half_mul(lo, k[g]);
                o[g * 16 + d * 2 + 1] = half_mul(hi, k[g]);
            }
        }
    }
};

#ifndef FORGE_LANES
#define FORGE_DOT4(t, u, w, a, b)                                                                   \
    "v_dot2c_f32_f16 %[p" #t "], s" #a ", %[a" #w "]\n\tv_dot2c_f32_f16 %[q" #t "], s" #a ", %[b" #w "]\n\t" \
    "v_dot2c_f32_f16 %[p" #u "], s" #b ", %[a" #w "]\n\tv_dot2c_f32_f16 %[q" #u "], s" #b ", %[b" #w "]\n\t"
#define FORGE_LOW16(t, u) \
    FORGE_DOT4(t, u, 0, 36, 52) FORGE_DOT4(t, u, 1, 37, 53) FORGE_DOT4(t, u, 2, 38, 54) FORGE_DOT4(t, u, 3, 39, 55) \
    FORGE_DOT4(t, u, 4, 40, 56) FORGE_DOT4(t, u, 5, 41, 57) FORGE_DOT4(t, u, 6, 42, 58) FORGE_DOT4(t, u, 7, 43, 59) \
    FORGE_DOT4(t, u, 8, 44, 60) FORGE_DOT4(t, u, 9, 45, 61) FORGE_DOT4(t, u, 10, 46, 62) FORGE_DOT4(t, u, 11, 47, 63) \
    FORGE_DOT4(t, u, 12, 48, 64) FORGE_DOT4(t, u, 13, 49, 65) FORGE_DOT4(t, u, 14, 50, 66) FORGE_DOT4(t, u, 15, 51, 67)
#define FORGE_HIGH16(t, u) \
    FORGE_DOT4(t, u, 16, 68, 84) FORGE_DOT4(t, u, 17, 69, 85) FORGE_DOT4(t, u, 18, 70, 86) FORGE_DOT4(t, u, 19, 71, 87) \
    FORGE_DOT4(t, u, 20, 72, 88) FORGE_DOT4(t, u, 21, 73, 89) FORGE_DOT4(t, u, 22, 74, 90) FORGE_DOT4(t, u, 23, 75, 91) \
    FORGE_DOT4(t, u, 24, 76, 92) FORGE_DOT4(t, u, 25, 77, 93) FORGE_DOT4(t, u, 26, 78, 94) FORGE_DOT4(t, u, 27, 79, 95) \
    FORGE_DOT4(t, u, 28, 80, 96) FORGE_DOT4(t, u, 29, 81, 97) FORGE_DOT4(t, u, 30, 82, 98) FORGE_DOT4(t, u, 31, 83, 99)
#define FORGE_FETCH(low, high, at, next) "s_load_dwordx16 s[" #low "], %[x], " #at "\n\ts_load_dwordx16 s[" #high "], %[x], " #next "\n\t"
#define FORGE_WAIT "s_waitcnt lgkmcnt(0)\n\t"
#define FORGE_PAIR(t, u, at, next, then, after) \
    FORGE_WAIT FORGE_FETCH(68:83, 84:99, at, next) FORGE_LOW16(t, u) FORGE_WAIT FORGE_FETCH(36:51, 52:67, then, after) FORGE_HIGH16(t, u) \
    "s_cmp_le_i32 %[n], " #u " + 1\n\ts_cbranch_scc1 .Ltiled%=\n\t"
#define FORGE_LAST_PAIR(t, u, at, next) FORGE_WAIT FORGE_FETCH(68:83, 84:99, at, next) FORGE_LOW16(t, u) FORGE_WAIT FORGE_HIGH16(t, u)
#define FORGE_SUMS(t) [p##t] "+&v"(p[t]), [q##t] "+&v"(q[t])
#define FORGE_PAIR_OF(w) [a##w] "v"(a[w]), [b##w] "v"(b[w])
FORGE_FI void tile_step(const u32 FORGE_AS4* x, int n, const u32 (&a)[32], const u32 (&b)[32], float (&p)[kChunkTile], float (&q)[kChunkTile]) {
    static_assert(kChunkTile == 32);
    asm volatile(
        FORGE_FETCH(36:51, 52:67, 0, 256)
        FORGE_PAIR(0, 1, 64, 320, 512, 768)
        FORGE_PAIR(2, 3, 576, 832, 1024, 1280)
        FORGE_PAIR(4, 5, 1088, 1344, 1536, 1792)
        FORGE_PAIR(6, 7, 1600, 1856, 2048, 2304)
        FORGE_PAIR(8, 9, 2112, 2368, 2560, 2816)
        FORGE_PAIR(10, 11, 2624, 2880, 3072, 3328)
        FORGE_PAIR(12, 13, 3136, 3392, 3584, 3840)
        FORGE_PAIR(14, 15, 3648, 3904, 4096, 4352)
        FORGE_PAIR(16, 17, 4160, 4416, 4608, 4864)
        FORGE_PAIR(18, 19, 4672, 4928, 5120, 5376)
        FORGE_PAIR(20, 21, 5184, 5440, 5632, 5888)
        FORGE_PAIR(22, 23, 5696, 5952, 6144, 6400)
        FORGE_PAIR(24, 25, 6208, 6464, 6656, 6912)
        FORGE_PAIR(26, 27, 6720, 6976, 7168, 7424)
        FORGE_PAIR(28, 29, 7232, 7488, 7680, 7936)
        FORGE_LAST_PAIR(30, 31, 7744, 8000)
        ".Ltiled%=:\n\ts_waitcnt lgkmcnt(0)"
        : FORGE_SUMS(0), FORGE_SUMS(1), FORGE_SUMS(2), FORGE_SUMS(3),
          FORGE_SUMS(4), FORGE_SUMS(5), FORGE_SUMS(6), FORGE_SUMS(7),
          FORGE_SUMS(8), FORGE_SUMS(9), FORGE_SUMS(10), FORGE_SUMS(11),
          FORGE_SUMS(12), FORGE_SUMS(13), FORGE_SUMS(14), FORGE_SUMS(15),
          FORGE_SUMS(16), FORGE_SUMS(17), FORGE_SUMS(18), FORGE_SUMS(19),
          FORGE_SUMS(20), FORGE_SUMS(21), FORGE_SUMS(22), FORGE_SUMS(23),
          FORGE_SUMS(24), FORGE_SUMS(25), FORGE_SUMS(26), FORGE_SUMS(27),
          FORGE_SUMS(28), FORGE_SUMS(29), FORGE_SUMS(30), FORGE_SUMS(31)
        : [x] "s"(x), [n] "s"(n),
          FORGE_PAIR_OF(0), FORGE_PAIR_OF(1), FORGE_PAIR_OF(2), FORGE_PAIR_OF(3),
          FORGE_PAIR_OF(4), FORGE_PAIR_OF(5), FORGE_PAIR_OF(6), FORGE_PAIR_OF(7),
          FORGE_PAIR_OF(8), FORGE_PAIR_OF(9), FORGE_PAIR_OF(10), FORGE_PAIR_OF(11),
          FORGE_PAIR_OF(12), FORGE_PAIR_OF(13), FORGE_PAIR_OF(14), FORGE_PAIR_OF(15),
          FORGE_PAIR_OF(16), FORGE_PAIR_OF(17), FORGE_PAIR_OF(18), FORGE_PAIR_OF(19),
          FORGE_PAIR_OF(20), FORGE_PAIR_OF(21), FORGE_PAIR_OF(22), FORGE_PAIR_OF(23),
          FORGE_PAIR_OF(24), FORGE_PAIR_OF(25), FORGE_PAIR_OF(26), FORGE_PAIR_OF(27),
          FORGE_PAIR_OF(28), FORGE_PAIR_OF(29), FORGE_PAIR_OF(30), FORGE_PAIR_OF(31)
        : "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43",
          "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51",
          "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59",
          "s60", "s61", "s62", "s63", "s64", "s65", "s66", "s67",
          "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75",
          "s76", "s77", "s78", "s79", "s80", "s81", "s82", "s83",
          "s84", "s85", "s86", "s87", "s88", "s89", "s90", "s91",
          "s92", "s93", "s94", "s95", "s96", "s97", "s98", "s99", "scc");
}
#undef FORGE_PAIR_OF
#undef FORGE_SUMS
#undef FORGE_LAST_PAIR
#undef FORGE_PAIR
#undef FORGE_WAIT
#undef FORGE_FETCH
#undef FORGE_HIGH16
#undef FORGE_LOW16
#undef FORGE_DOT4
#endif

template <class Rows>
FORGE_FI void chunk_tile(const Rows& rows, const typename Rows::Row& r0, const typename Rows::Row& r1, int first, int steps, int by,
                         const u32 FORGE_AS4* X, int span, int nt_, float (&y0)[kChunkTile], float (&y1)[kChunkTile]) {
    const int nt = rfl(nt_);
#pragma unroll
    for (int t = 0; t < kChunkTile; ++t) y0[t] = y1[t] = 0.f;
#pragma nounroll
    for (int s = first; s < steps; s += by) {
        u32 w0[32], w1[32];
        rows.step(r0, s, w0);
        rows.step(r1, s, w1);
        const u32 FORGE_AS4* const xs = X + ((size_t) (s >> 1) * (size_t) span) * 64u + (size_t) (s & 1) * 32u;
#ifndef FORGE_LANES
        tile_step(xs, nt, w0, w1, y0, y1);
#else
#pragma unroll
        for (int t = 0; t < kChunkTile; ++t) {
            if (t < nt) {
                const u32 FORGE_AS4* const x = xs + t * 64;
                float p0 = y0[t], p1 = y1[t];
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const u32 v = x[i];
                    p0 = fdot2(w0[i], v, p0);
                    p1 = fdot2(w1[i], v, p1);
                }
                y0[t] = p0;
                y1[t] = p1;
            }
        }
#endif
    }
}

constexpr int kChunkMeet = 16;
template <int WV> constexpr int chunk_lds() { return kChunkMeet * WV * 64; }

template <int WV, class Put>
FORGE_FI void chunk_meet(const float (&y0)[kChunkTile], const float (&y1)[kChunkTile], float s0, float s1, int w, int nt, LdsReal* red, const Put& put) {
    const int lane = lane_id();
#pragma unroll
    for (int h = 0; h < kChunkTile; h += kChunkMeet) {
        if (h) lds_barrier();
#pragma unroll
        for (int t = 0; t < kChunkMeet; ++t) {
            red[(t * WV + w) * 64 + lane] = y0[h + t] * s0;
            red[(t * WV + w) * 64 + 32 + lane] = y1[h + t] * s1;
        }
        lds_barrier();
        const auto sum = [&](int t, int r) __attribute__((always_inline)) {
            float v = red[t * WV * 64 + r];
#pragma unroll
            for (int i = 1; i < WV; ++i) v += red[(t * WV + i) * 64 + r];
            return v;
        };
        put(h, imin(kChunkMeet, nt - h), sum);
    }
}

__global__ void __launch_bounds__(256) k_half_rows(const float* x_, u32* out_, float* inv_, int xs, int cols, int T) {
    __shared__ float red[8];
    const int t = rfl((int) blockIdx.x), tid = (int) threadIdx.x, w = tid >> 5, n = rfl(cols), nt = rfl(T);
    if (t >= nt) return;
    const Gptr<const float> x = uni_g(x_) + (size_t) t * (size_t) rfl(xs);
    float m = 0.f;
#pragma nounroll
    for (int c = tid * 4; c < n; c += 1024) {
        const f32x4 v = *(Gptr<const f32x4>) (x + c);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    m = team_max<8>(m, w, (LdsReal*) red);
    const int e = imax(-100, imin(100, 14 + 126 - (int) (__builtin_bit_cast(u32, m) >> 23)));
    const float s = __builtin_ldexpf(1.f, e);
    if (tid == 0) uni_g(inv_)[t] = __builtin_ldexpf(1.f, -e);
    const Gptr<u32> out = uni_g(out_);
#pragma nounroll
    for (int c = tid * 4; c < n; c += 1024) {
        const f32x4 v = *(Gptr<const f32x4>) (x + c);
        *(Gptr<u32x2>) (out + ((size_t) (c >> 7) * (size_t) nt + (size_t) t) * 64u + (size_t) ((c & 127) >> 1)) = u32x2{pack_half(v.x * s, v.y * s), pack_half(v.z * s, v.w * s)};
    }
}

template <class Rows, Act A = Act::None>
__global__ void __launch_bounds__(128) k_chunk_gemm(const u32* W, const u32* S, const u32* X, const float* inv_, float* Y_,
                                                    int rows_, int cols, int stride, int col0, int T, int ys, int yoff, int add, float clamp) {
    constexpr int WV = 4;
    __shared__ float red[chunk_lds<WV>()];
    const int w = rfl((int) (threadIdx.x >> 5)), lane = lane_id(), nr = rfl(rows_), nt = rfl(T), sets = chunk_sets(nr);
    const int job = rfl((int) blockIdx.x), tiles = chunk_tiles(nt), set = job / tiles, t0 = job % tiles * kChunkTile;
    if (set >= sets) return;
    const Rows rows(W, S, stride, col0, cols);
    const auto r0 = rows.open(imin(set * 64 + lane, nr - 1)), r1 = rows.open(imin(set * 64 + 32 + lane, nr - 1));
    float y0[kChunkTile], y1[kChunkTile];
    const int n = imin(kChunkTile, nt - t0);
    chunk_tile(rows, r0, r1, w, rows.cols / kChunkStep, WV, (const u32 FORGE_AS4*) uni(X) + (size_t) t0 * 64u, nt, n, y0, y1);
    const Gptr<float> Y = uni_g(Y_) + rfl(yoff);
    const Gptr<const float> inv = uni_g(inv_);
    const int ld = rfl(ys), more = rfl(add);
    chunk_meet<WV>(y0, y1, rows.scale(r0), rows.scale(r1), w, n, (LdsReal*) red, [&](int h, int nh, const auto& sum) __attribute__((always_inline)) {
#pragma nounroll
        for (int i = (int) threadIdx.x; i < nh * 64; i += 128) {
            const int t = i >> 6, r = set * 64 + (i & 63);
            if (r >= nr) continue;
            const Gptr<float> y = Y + (size_t) (t0 + h + t) * (size_t) ld + r;
            float v = sum(t, i & 63) * inv[t0 + h + t];
            if (more) v += *y;
            *y = act<A>(v, clamp);
        }
    });
}

template <int NE, int K>
__global__ void __launch_bounds__(NE) k_chunk_group(const u32* pick_, const u32* where_, ChunkHead* head_, ChunkRun* runs_, u32* ent_, u32* at_, int pairs, int cap) {
    __shared__ u32 cnt[NE], cur[NE], sa[NE], sb[NE];
    const Gptr<const u32> pick = uni_g(pick_), where = uni_g(where_);
    const Gptr<ChunkRun> runs = uni_g(runs_);
    const Gptr<ChunkHead> head = uni_g(head_);
    const Gptr<u32> ent = uni_g(ent_), at = uni_g(at_);
    const int tid = (int) threadIdx.x, n = rfl(pairs), room = rfl(cap);
    const u32x2 wh = *(Gptr<const u32x2>) (where + tid * 2);
    const bool held = wh.x != kNotHeld && wh.y != kNotHeld;
    sa[tid] = held ? wh.x : kNotHeld;
    sb[tid] = wh.y;
    cnt[tid] = 0u;
    lds_barrier();
#pragma nounroll
    for (int p = tid; p < n; p += NE) {
        const u32 e = pick[p];
        if (sa[e] != kNotHeld) (void) __hip_atomic_fetch_add((LdsWord*) &cnt[e], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    lds_barrier();
    if (tid == 0) {
        u32 o = 0u, r = 0u, w = 0u;
#pragma nounroll
        for (int e = 0; e < NE; ++e) {
            u32 left = cnt[e];
            cur[e] = o;
#pragma nounroll
            while (left) {
                const u32 in = o % (u32) room, most = (u32) room - in < (u32) kChunkRun ? (u32) room - in : (u32) kChunkRun, len = left < most ? left : most;
                if (!in) head->first[w++] = r;
                *(Gptr<u32x4>) (runs + r++) = u32x4{sa[e], sb[e], o, o + len};
                o += len;
                left -= len;
            }
        }
#pragma nounroll
        for (; w <= (u32) kChunkWindows; ++w) head->first[w] = r;
        head->runs = r;
        head->held = o;
    }
    lds_barrier();
#pragma nounroll
    for (int p = tid; p < n; p += NE) {
        const u32 e = pick[p];
        u32 to = kNotHeld;
        if (sa[e] != kNotHeld) {
            to = __hip_atomic_fetch_add((LdsWord*) &cur[e], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            ent[to] = (u32) p / (u32) K;
        }
        at[p] = to;
    }
}

template <int COLS>
__global__ void __launch_bounds__(256) k_chunk_gather(const u32* X_, const ChunkHead* head_, const u32* ent_, u32* out_, int T, int cap, int window) {
    static_assert(COLS % 128 == 0);
    constexpr int CELLS = COLS / 8, ROWS = 256 / 32;
    const int tid = (int) threadIdx.x, room = rfl(cap), nt = rfl(T), from = rfl(window) * room, n = imin((int) uni_g(head_)->held - from, room);
    const Gptr<const u32> ent = uni_g(ent_);
    const Gptr<const forge::u32x4> X = (Gptr<const forge::u32x4>) uni_g(X_);
    const Gptr<forge::u32x4> out = (Gptr<forge::u32x4>) uni_g(out_);
    const int e = rfl((int) blockIdx.x) * ROWS + (tid >> 5);
    if (e >= n) return;
    const size_t t = ent[from + e];
#pragma nounroll
    for (int c = tid & 31; c < CELLS; c += 32) {
        const size_t part = (size_t) (c >> 4), at = (size_t) (c & 15);
        out[(part * (size_t) room + (size_t) e) * 16u + at] = X[(part * (size_t) nt + t) * 16u + at];
    }
}

struct ChunkExperts {
    const ChunkHead* head;
    const ChunkRun* runs;
    const u32 *ent, *poolA, *poolB, *X;
    const float* inv;
    void* out;
    int cap, window;
    float clamp;
};
template <class S, bool DOWN, int WV, Act A>
FORGE_JOB void chunk_expert_job(const ChunkExperts& a, int job_, int w_, LdsReal* red) {
    using Rows = PlaneRows<S, DOWN>;
    constexpr int SETS = Rows::ROWS / 64, STEPS = Rows::COLS / kChunkStep;
    const int job = rfl(job_), w = rfl(w_), lane = lane_id(), set = job % SETS, win = rfl(a.window), cap = rfl(a.cap);
    const u32 FORGE_AS4* const head = (const u32 FORGE_AS4*) uni(a.head);
    const u32 run = head[2 + win] + (u32) (job / SETS);
    if (run >= head[3 + win]) return;
    const u32 FORGE_AS4* const c = (const u32 FORGE_AS4*) uni(a.runs) + run * 4u;
    const u32 sa = c[0], sb = c[1], from = c[2], to = c[3];
    const u32 FORGE_AS4* const ent = (const u32 FORGE_AS4*) uni(a.ent);
    const u32 base = (u32) win * (u32) cap;
    const Rows rows(a.poolA, a.poolB, sa, sb);
    const auto r0 = rows.open(set * 64 + lane), r1 = rows.open(set * 64 + 32 + lane);
    const float s0 = rows.scale(r0), s1 = rows.scale(r1), clamp = a.clamp;
    const Gptr<const float> inv = uni_g(a.inv);
#pragma nounroll
    for (u32 t0 = from; t0 < to; t0 += (u32) kChunkTile) {
        if (t0 != from) lds_barrier();
        const int n = imin(kChunkTile, (int) (to - t0));
        float y0[kChunkTile], y1[kChunkTile];
        chunk_tile(rows, r0, r1, w, STEPS, WV, (const u32 FORGE_AS4*) uni(a.X) + (size_t) (t0 - base) * 64u, cap, n, y0, y1);
        chunk_meet<WV>(y0, y1, s0, s1, w, n, red, [&](int h, int nh, const auto& sum) __attribute__((always_inline)) {
            const size_t e0 = (size_t) (t0 - base) + (size_t) h;
            if constexpr (DOWN) {
                const Gptr<float> out = uni_g((float*) a.out);
#pragma nounroll
                for (int i = (int) threadIdx.x; i < nh * 64; i += WV * 32)
                    out[(e0 + (size_t) (i >> 6)) * (size_t) S::DIM + (size_t) (set * 64 + (i & 63))] = sum(i >> 6, i & 63) * (1.f / (float) (1 << kActShift));
            } else {
                const Gptr<u32> out = uni_g((u32*) a.out);
#pragma nounroll
                for (int i = (int) threadIdx.x; i < nh * 32; i += WV * 32) {
                    const int t = i >> 5, u = (i & 31) * 2;
                    const float g = inv[ent[t0 + (u32) (h + t)]];
                    const float k = (float) (1 << kActShift);
                    out[((size_t) (set >> 1) * (size_t) cap + e0 + (size_t) t) * 64u + (size_t) ((set & 1) * 32 + (i & 31))] =
                        pack_half(act<A>(sum(t, u) * g, clamp) * k, act<A>(sum(t, u + 1) * g, clamp) * k);
                }
            }
        });
    }
}
template <class S> constexpr int chunk_up_jobs(int runs) { return runs * (S::UP / 64); }
template <class S> constexpr int chunk_down_jobs(int runs) { return runs * (S::DIM / 64); }
constexpr int kUpWaves = 3, kDownWaves = 8;

template <class S, Act A>
__global__ void __launch_bounds__(kUpWaves * 32) k_chunk_up(const ChunkHead* head, const ChunkRun* runs, const u32* ent, const u32* poolA, const u32* poolB,
                                                            const u32* X, const float* inv, u32* H, int cap, int window, float clamp) {
    __shared__ float red[chunk_lds<kUpWaves>()];
    chunk_expert_job<S, false, kUpWaves, A>({head, runs, ent, poolA, poolB, X, inv, H, cap, window, clamp}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}
template <class S>
__global__ void __launch_bounds__(kDownWaves * 32) k_chunk_down(const ChunkHead* head, const ChunkRun* runs, const u32* ent, const u32* poolA, const u32* poolB,
                                                                const u32* H, float* out, int cap, int window) {
    __shared__ float red[chunk_lds<kDownWaves>()];
    chunk_expert_job<S, true, kDownWaves, Act::None>({head, runs, ent, poolA, poolB, H, nullptr, out, cap, window, 0.f}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}
template <int DIM, int K>
__global__ void __launch_bounds__(256) k_chunk_sum(const u32* at_, const float* weight_, const float* eo_, float* out_, int T, int cap, int window) {
    const int t = rfl((int) blockIdx.x), j = (int) threadIdx.x * 4, win = rfl(window), room = rfl(cap);
    if (t >= rfl(T)) return;
    const u32 FORGE_AS4* const at = (const u32 FORGE_AS4*) uni(at_) + (size_t) t * K;
    const float FORGE_AS4* const weight = (const float FORGE_AS4*) uni(weight_) + (size_t) t * K;
    const Gptr<const float> eo = uni_g(eo_);
    if (j >= DIM) return;
    const Gptr<f32x4> out = (Gptr<f32x4>) (uni_g(out_) + (size_t) t * DIM + j);
    f32x4 s = {0.f, 0.f, 0.f, 0.f};
    if (win) s = *out;
#pragma nounroll
    for (int k = 0; k < K; ++k) {
        const u32 e = at[k];
        if (e == kNotHeld || (int) (e / (u32) room) != win) continue;
        s += weight[k] * *(Gptr<const f32x4>) (eo + (size_t) (e % (u32) room) * DIM + j);
    }
    *out = s;
}

}
