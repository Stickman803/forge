#pragma once
#include "cpu_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifndef FORGE_CPU_SPARSE_POP
#define FORGE_CPU_SPARSE_POP 24
#endif

#ifndef FORGE_CPU_SCHED
#define FORGE_CPU_SCHED 2
#endif

#ifndef FORGE_CPU_SMALL_N
#define FORGE_CPU_SMALL_N 2
#endif

#ifndef FORGE_CPU_BAND
#define FORGE_CPU_BAND kBand
#endif

namespace forge::cpu {

struct PlanePair {
    const uint8_t *a = nullptr, *b = nullptr;
};

struct ChunkLaneStats {
    int pairs = 0, experts = 0;
};

namespace chunk {

constexpr int kBlock = 256, kTokens = 64, kStride = 12, kBand = 8;
constexpr uint32_t kColumnsA = 0x414C4F43u, kColumnsB = 0x424C4F43u;

struct alignas(32) ShiftTable {
    int8_t v[10][32];
};
constexpr ShiftTable shift_table() {
    ShiftTable t{};
    const int mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int d = 0; d < 10; ++d)
        for (int c = 0; c < 32; ++c) {
            const int m = mag[c & 7] * 8, r = d == 0 ? m : d < 9 ? (m + (1 << (d - 1))) >> d : 0;
            t.v[d][c] = static_cast<int8_t>(c & 8 ? -r : r);
        }
    return t;
}
inline constexpr ShiftTable kShift = shift_table();

template <bool OFFSET>
__attribute__((always_inline)) inline void transpose8_store(
    const __m256i r0, const __m256i r1, const __m256i r2, const __m256i r3,
    const __m256i r4, const __m256i r5, const __m256i r6, const __m256i r7,
    __m256i* p, const __m256i ones, __m256i& s0, __m256i& s1, __m256i& s2, __m256i& s3) {
    const __m256i t0 = _mm256_unpacklo_epi32(r0, r1), t1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi32(r2, r3), t3 = _mm256_unpackhi_epi32(r2, r3);
    const __m256i t4 = _mm256_unpacklo_epi32(r4, r5), t5 = _mm256_unpackhi_epi32(r4, r5);
    const __m256i t6 = _mm256_unpacklo_epi32(r6, r7), t7 = _mm256_unpackhi_epi32(r6, r7);
    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);
    const __m256i p0 = _mm256_permute2x128_si256(u0, u4, 0x20);
    const __m256i p1 = _mm256_permute2x128_si256(u1, u5, 0x20);
    const __m256i p2 = _mm256_permute2x128_si256(u2, u6, 0x20);
    const __m256i p3 = _mm256_permute2x128_si256(u3, u7, 0x20);
    const __m256i p4 = _mm256_permute2x128_si256(u0, u4, 0x31);
    const __m256i p5 = _mm256_permute2x128_si256(u1, u5, 0x31);
    const __m256i p6 = _mm256_permute2x128_si256(u2, u6, 0x31);
    const __m256i p7 = _mm256_permute2x128_si256(u3, u7, 0x31);
    p[0] = p0; p[1] = p1; p[2] = p2; p[3] = p3;
    p[4] = p4; p[5] = p5; p[6] = p6; p[7] = p7;
    if constexpr (OFFSET) {
        s0 = _mm256_dpbusd_avx_epi32(s0, ones, p0);
        s1 = _mm256_dpbusd_avx_epi32(s1, ones, p1);
        s2 = _mm256_dpbusd_avx_epi32(s2, ones, p2);
        s3 = _mm256_dpbusd_avx_epi32(s3, ones, p3);
        s0 = _mm256_dpbusd_avx_epi32(s0, ones, p4);
        s1 = _mm256_dpbusd_avx_epi32(s1, ones, p5);
        s2 = _mm256_dpbusd_avx_epi32(s2, ones, p6);
        s3 = _mm256_dpbusd_avx_epi32(s3, ones, p7);
    }
}

template <int COLS, bool OFFSET, bool MASKED>
__attribute__((always_inline)) inline void open_rows_impl(
    const uint8_t* a, const uint8_t* b, const uint8_t* ex, int row, int blk, uint8_t gmask, __m256i* P, __m256i& sum, __m256& z) {
    const __m256i m0 = _mm256_set1_epi8(0x03), m1 = _mm256_set1_epi8(0x0C);
    const __m128i nine = _mm_set1_epi8(9);
    const __m256i ones = _mm256_set1_epi8(1);
    alignas(32) int32_t tops[8];
    uint64_t d64[8];
    const uint8_t* const pa0 = a + static_cast<size_t>(row) * (COLS / 4) + static_cast<size_t>(blk) * 64u;
    const uint8_t* const pb0 = b + static_cast<size_t>(row) * (COLS / 4) + static_cast<size_t>(blk) * 64u;
    const uint8_t* e = ex + static_cast<size_t>(row) * (COLS / 32) + static_cast<size_t>(blk) * 8u;
    for (int r = 0; r < 8; ++r, e += COLS / 32) {
        const __m128i ev = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(e));
        __m128i mv = _mm_max_epu8(ev, _mm_srli_epi64(ev, 32));
        mv = _mm_max_epu8(mv, _mm_srli_epi32(mv, 16));
        mv = _mm_max_epu8(mv, _mm_srli_epi16(mv, 8));
        const int top = _mm_cvtsi128_si32(mv) & 255;
        tops[r] = top;
        const __m128i dv = _mm_min_epu8(_mm_sub_epi8(_mm_set1_epi8(static_cast<char>(top)), ev), nine);
        d64[r] = static_cast<uint64_t>(_mm_cvtsi128_si64(dv));
    }
    const __m256i tv = _mm256_load_si256(reinterpret_cast<const __m256i*>(tops));
    const __m256i valid = _mm256_cmpgt_epi32(tv, _mm256_set1_epi32(4));
    z = _mm256_castsi256_ps(_mm256_and_si256(valid, _mm256_slli_epi32(_mm256_sub_epi32(tv, _mm256_set1_epi32(4)), 23)));
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    auto emit_group = [&](int s, int k) __attribute__((always_inline)) {
        const int g = s * 4 + k;
        if constexpr (MASKED) {
            if (!((gmask >> g) & 1u)) return;
        }
        const int shift_d = g * 8;
        __m256i v[8];
        for (int r = 0; r < 8; ++r) {
            const __m256i A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa0 + static_cast<size_t>(r) * (COLS / 4) + s * 32));
            const __m256i B = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb0 + static_cast<size_t>(r) * (COLS / 4) + s * 32));
            __m256i code;
            if (k == 0) code = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(A, m0), 2), _mm256_and_si256(B, m0));
            else if (k == 1) code = _mm256_or_si256(_mm256_and_si256(A, m1), _mm256_and_si256(_mm256_srli_epi16(B, 2), m0));
            else if (k == 2) code = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 2), m1), _mm256_and_si256(_mm256_srli_epi16(B, 4), m0));
            else code = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 4), m1), _mm256_and_si256(_mm256_srli_epi16(B, 6), m0));
            const unsigned dr = static_cast<unsigned>((d64[r] >> shift_d) & 0xFFu);
            v[r] = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kShift.v[dr])), code);
        }
        transpose8_store<OFFSET>(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], P + g * 8, ones, s0, s1, s2, s3);
    };
    emit_group(0, 0); emit_group(0, 1); emit_group(0, 2); emit_group(0, 3);
    emit_group(1, 0); emit_group(1, 1); emit_group(1, 2); emit_group(1, 3);
    if constexpr (OFFSET) sum = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
}

template <int COLS, bool OFFSET>
inline void open_rows(const uint8_t* a, const uint8_t* b, const uint8_t* ex, int row, int blk, uint8_t gmask, __m256i* P, __m256i& sum, __m256& z) {
    if constexpr (OFFSET) {
        open_rows_impl<COLS, true, false>(a, b, ex, row, blk, 0xFFu, P, sum, z);
    } else {
        if (gmask == 0xFFu) open_rows_impl<COLS, false, false>(a, b, ex, row, blk, 0xFFu, P, sum, z);
        else open_rows_impl<COLS, false, true>(a, b, ex, row, blk, gmask, P, sum, z);
    }
}

__attribute__((always_inline)) inline void pack_u32_transpose(const uint8_t* const* src_ptrs, int count, uint32_t* dst) {
    const size_t stride = static_cast<size_t>(count);
    int k = 0;
    for (; k + 4 <= count; k += 4) {
        const uint8_t* p0 = src_ptrs[k + 0];
        const uint8_t* p1 = src_ptrs[k + 1];
        const uint8_t* p2 = src_ptrs[k + 2];
        const uint8_t* p3 = src_ptrs[k + 3];
        for (int c = 0; c < kBlock / 4; c += 4) {
            const size_t boff = static_cast<size_t>(c) * 4u;
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + boff));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + boff));
            const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + boff));
            const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + boff));
            const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
            const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
            const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
            const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(c + 0) * stride + k), _mm_unpacklo_epi64(t0, t2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(c + 1) * stride + k), _mm_unpackhi_epi64(t0, t2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(c + 2) * stride + k), _mm_unpacklo_epi64(t1, t3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(c + 3) * stride + k), _mm_unpackhi_epi64(t1, t3));
        }
    }
    for (; k < count; ++k) {
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src_ptrs[k]);
        for (int c = 0; c < kBlock / 4; ++c) dst[static_cast<size_t>(c) * stride + k] = s[c];
    }
}

template <int N>
__attribute__((always_inline)) inline void dot_2xN_active(const __m256i* P0, const __m256i* P1, const uint32_t* xp, size_t stride, const uint8_t* act_c, int na, __m256i* out0, __m256i* out1) {
    __m256i a0[N], a1[N];
    for (int j = 0; j < N; ++j) {
        a0[j] = _mm256_setzero_si256();
        a1[j] = _mm256_setzero_si256();
    }
    for (int k = 0; k < na; ++k) {
        const int c = act_c[k];
        const __m256i W0 = P0[c];
        const __m256i W1 = P1[c];
        const uint32_t* x0 = xp + static_cast<size_t>(k) * stride;
        for (int j = 0; j < N; ++j) {
            const __m256i xv = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(x0 + j)));
            a0[j] = _mm256_dpbusd_avx_epi32(a0[j], xv, W0);
            a1[j] = _mm256_dpbusd_avx_epi32(a1[j], xv, W1);
        }
    }
    for (int j = 0; j < N; ++j) {
        out0[j] = a0[j];
        out1[j] = a1[j];
    }
}

inline void dot_2x_active_packed(const __m256i* P0, const __m256i* P1, const uint32_t* xp, size_t stride, const uint8_t* act_c, int na, int m, __m256i* out0, __m256i* out1) {
    int at = 0;
    while (m - at >= 10) {
        if (m - at == 10) {
            dot_2xN_active<5>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at);
            at += 5;
            dot_2xN_active<5>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at);
            return;
        }
        dot_2xN_active<6>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at);
        at += 6;
    }
    const int rem = m - at;
    if (rem == 0) return;
    if (rem > 6) {
        const int a = rem / 2;
        if (a == 4) {
            dot_2xN_active<4>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at);
            at += 4;
        } else {
            dot_2xN_active<3>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at);
            at += 3;
        }
    }
    switch (m - at) {
        case 6: dot_2xN_active<6>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at); break;
        case 5: dot_2xN_active<5>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at); break;
        case 4: dot_2xN_active<4>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at); break;
        case 3: dot_2xN_active<3>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at); break;
        case 2: dot_2xN_active<2>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at); break;
        case 1: dot_2xN_active<1>(P0, P1, xp + at, stride, act_c, na, out0 + at, out1 + at); break;
        default: break;
    }
}

__attribute__((always_inline)) inline void pack_u32_transpose_active(const uint8_t* const* src_ptrs, int count, const uint8_t* act_c, int na, uint32_t* dst) {
    const size_t stride = static_cast<size_t>(count);
    for (int k = 0; k < na; ++k) {
        const size_t off = static_cast<size_t>(act_c[k]) * 4u;
        uint32_t* out = dst + static_cast<size_t>(k) * stride;
        for (int j = 0; j < count; ++j) {
            std::memcpy(out + j, src_ptrs[j] + off, 4u);
        }
    }
}

template <int N>
__attribute__((always_inline)) inline void dot_2xN_packed(const __m256i* P0, const __m256i* P1, const uint32_t* xp, size_t stride, __m256i* out0, __m256i* out1) {
    __m256i a0[N], a1[N];
    for (int j = 0; j < N; ++j) {
        a0[j] = _mm256_setzero_si256();
        a1[j] = _mm256_setzero_si256();
    }
    for (int c = 0; c < kBlock / 4; ++c) {
        const __m256i W0 = P0[c];
        const __m256i W1 = P1[c];
        const uint32_t* x0 = xp + static_cast<size_t>(c) * stride;
        for (int j = 0; j < N; ++j) {
            const __m256i xv = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(x0 + j)));
            a0[j] = _mm256_dpbusd_avx_epi32(a0[j], xv, W0);
            a1[j] = _mm256_dpbusd_avx_epi32(a1[j], xv, W1);
        }
    }
    for (int j = 0; j < N; ++j) {
        out0[j] = a0[j];
        out1[j] = a1[j];
    }
}

inline void dot_2x_dense_packed(const __m256i* P0, const __m256i* P1, const uint32_t* xp, size_t stride, int m, __m256i* out0, __m256i* out1) {
    int at = 0;
    while (m - at >= 10) {
        if (m - at == 10) {
            dot_2xN_packed<5>(P0, P1, xp + at, stride, out0 + at, out1 + at);
            at += 5;
            dot_2xN_packed<5>(P0, P1, xp + at, stride, out0 + at, out1 + at);
            return;
        }
        dot_2xN_packed<6>(P0, P1, xp + at, stride, out0 + at, out1 + at);
        at += 6;
    }
    const int rem = m - at;
    if (rem == 0) return;
    if (rem > 6) {
        const int a = rem / 2;
        if (a == 4) {
            dot_2xN_packed<4>(P0, P1, xp + at, stride, out0 + at, out1 + at);
            at += 4;
        } else {
            dot_2xN_packed<3>(P0, P1, xp + at, stride, out0 + at, out1 + at);
            at += 3;
        }
    }
    switch (m - at) {
        case 6: dot_2xN_packed<6>(P0, P1, xp + at, stride, out0 + at, out1 + at); break;
        case 5: dot_2xN_packed<5>(P0, P1, xp + at, stride, out0 + at, out1 + at); break;
        case 4: dot_2xN_packed<4>(P0, P1, xp + at, stride, out0 + at, out1 + at); break;
        case 3: dot_2xN_packed<3>(P0, P1, xp + at, stride, out0 + at, out1 + at); break;
        case 2: dot_2xN_packed<2>(P0, P1, xp + at, stride, out0 + at, out1 + at); break;
        case 1: dot_2xN_packed<1>(P0, P1, xp + at, stride, out0 + at, out1 + at); break;
        default: break;
    }
}

template <int N>
__attribute__((always_inline)) inline void dot_group_packed(const __m256i* P, const uint32_t* xp, size_t stride, __m256i* out) {
    if constexpr (N == 1) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (int c = 0; c < kBlock / 4; c += 4) {
            a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(xp + (c + 0) * stride))), P[c + 0]);
            a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(xp + (c + 1) * stride))), P[c + 1]);
            a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(xp + (c + 2) * stride))), P[c + 2]);
            a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(xp + (c + 3) * stride))), P[c + 3]);
        }
        out[0] = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        return;
    } else if constexpr (N <= 4) {
        __m256i a0[N], a1[N];
        for (int j = 0; j < N; ++j) {
            a0[j] = _mm256_setzero_si256();
            a1[j] = _mm256_setzero_si256();
        }
        for (int c = 0; c < kBlock / 4; c += 2) {
            const __m256i W0 = P[c + 0];
            const uint32_t* x0 = xp + (c + 0) * stride;
            for (int j = 0; j < N; ++j) {
                a0[j] = _mm256_dpbusd_avx_epi32(a0[j], _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(x0 + j))), W0);
            }
            const __m256i W1 = P[c + 1];
            const uint32_t* x1 = xp + (c + 1) * stride;
            for (int j = 0; j < N; ++j) {
                a1[j] = _mm256_dpbusd_avx_epi32(a1[j], _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(x1 + j))), W1);
            }
        }
        for (int j = 0; j < N; ++j) out[j] = _mm256_add_epi32(a0[j], a1[j]);
        return;
    } else {
        __m256i acc[N];
        for (int j = 0; j < N; ++j) acc[j] = _mm256_setzero_si256();
        for (int c = 0; c < kBlock / 4; ++c) {
            const __m256i W = P[c];
            const uint32_t* x0 = xp + c * stride;
            for (int j = 0; j < N; ++j) {
                acc[j] = _mm256_dpbusd_avx_epi32(acc[j], _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(x0 + j))), W);
            }
        }
        for (int j = 0; j < N; ++j) out[j] = acc[j];
    }
}

inline void dot_dense_packed(const __m256i* P, const uint32_t* xp, int stride, int m, __m256i* dots) {
    int at = 0;
    while (m - at >= 20) { dot_group_packed<12>(P, xp + at, stride, dots + at); at += 12; }
    const int rem = m - at;
    if (rem == 0) return;
    if (rem > 12) {
        const int a = rem / 2;
        if (a == 9) { dot_group_packed<9>(P, xp + at, stride, dots + at); at += 9; }
        else if (a == 8) { dot_group_packed<8>(P, xp + at, stride, dots + at); at += 8; }
        else if (a == 7) { dot_group_packed<7>(P, xp + at, stride, dots + at); at += 7; }
        else { dot_group_packed<6>(P, xp + at, stride, dots + at); at += 6; }
    }
    const int tail = m - at;
    switch (tail) {
        case 12: dot_group_packed<12>(P, xp + at, stride, dots + at); break;
        case 11: dot_group_packed<11>(P, xp + at, stride, dots + at); break;
        case 10: dot_group_packed<10>(P, xp + at, stride, dots + at); break;
        case 9: dot_group_packed<9>(P, xp + at, stride, dots + at); break;
        case 8: dot_group_packed<8>(P, xp + at, stride, dots + at); break;
        case 7: dot_group_packed<7>(P, xp + at, stride, dots + at); break;
        case 6: dot_group_packed<6>(P, xp + at, stride, dots + at); break;
        case 5: dot_group_packed<5>(P, xp + at, stride, dots + at); break;
        case 4: dot_group_packed<4>(P, xp + at, stride, dots + at); break;
        case 3: dot_group_packed<3>(P, xp + at, stride, dots + at); break;
        case 2: dot_group_packed<2>(P, xp + at, stride, dots + at); break;
        case 1: dot_group_packed<1>(P, xp + at, stride, dots + at); break;
        default: break;
    }
}

__attribute__((always_inline)) inline int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

__attribute__((always_inline)) inline int32_t hsum_sad_u64(__m256i v) {
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return static_cast<int32_t>(_mm_cvtsi128_si64(s));
}

template <int N>
__attribute__((always_inline)) inline void dot_group(const __m256i* P, const uint8_t* const* x, __m256i* out) {
    __m256i acc[N];
    for (int j = 0; j < N; ++j) acc[j] = _mm256_setzero_si256();
    for (int c = 0; c < kBlock / 4; ++c) {
        const __m256i W = P[c];
        for (int j = 0; j < N; ++j) acc[j] = _mm256_dpbusd_avx_epi32(acc[j], _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(x[j] + c * 4))), W);
    }
    for (int j = 0; j < N; ++j) out[j] = acc[j];
}

inline void dot_dense_batch(const __m256i* P, const uint8_t* const* px, int m, __m256i* dots) {
    int at = 0;
    while (at + 12 <= m) { dot_group<12>(P, px + at, dots + at); at += 12; }
    const int rem = m - at;
    if (rem == 0) return;
    if (rem >= 10) { dot_group<10>(P, px + at, dots + at); at += 10; }
    else if (rem >= 8) { dot_group<8>(P, px + at, dots + at); at += 8; }
    else if (rem >= 6) { dot_group<6>(P, px + at, dots + at); at += 6; }
    else if (rem >= 4) { dot_group<4>(P, px + at, dots + at); at += 4; }
    const int tail = m - at;
    if (tail == 3) dot_group<3>(P, px + at, dots + at);
    else if (tail == 2) dot_group<2>(P, px + at, dots + at);
    else if (tail == 1) dot_group<1>(P, px + at, dots + at);
}

struct NzEntry {
    uint32_t val;
    uint32_t off32;
};

__attribute__((always_inline)) inline __m256i dot_sparse_list(const uint8_t* P_bytes, const NzEntry* nz, int cnt) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    int k = 0;
    for (; k + 4 <= cnt; k += 4) {
        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(&nz[k].val))), *reinterpret_cast<const __m256i*>(P_bytes + nz[k].off32));
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(&nz[k + 1].val))), *reinterpret_cast<const __m256i*>(P_bytes + nz[k + 1].off32));
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(&nz[k + 2].val))), *reinterpret_cast<const __m256i*>(P_bytes + nz[k + 2].off32));
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(&nz[k + 3].val))), *reinterpret_cast<const __m256i*>(P_bytes + nz[k + 3].off32));
    }
    for (; k < cnt; ++k) {
        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(&nz[k].val))), *reinterpret_cast<const __m256i*>(P_bytes + nz[k].off32));
    }
    return _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
}

template <bool OFFSET>
inline uint64_t to_bytes_block(const float* x, uint8_t* q, float& scale) {
    const __m256 sign = _mm256_set1_ps(-0.f);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i mid = _mm256_set1_epi8(static_cast<char>(OFFSET ? 128 : 0));
    const __m256i zero = _mm256_setzero_si256();
    __m256 top = _mm256_setzero_ps();
    for (int i = 0; i < kBlock; i += 8) top = _mm256_max_ps(top, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps(top, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    const float m = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
    const float most = OFFSET ? 127.f : 255.f;
    scale = m > 0.f ? m / most : 0.f;
    if constexpr (!OFFSET) {
        if (m == 0.f) {
            std::memset(q, 0, kBlock);
            return 0ull;
        }
    }
    const __m256 k = _mm256_set1_ps(m > 0.f ? most / m : 0.f);
    uint64_t qmask = 0ull;
    for (int i = 0; i < kBlock; i += 32) {
        const auto part = [&](int at) { return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + at), k)); };
        const __m256i lo = _mm256_packs_epi32(part(0), part(8)), hi = _mm256_packs_epi32(part(16), part(24));
        const __m256i bytes = OFFSET ? _mm256_xor_si256(_mm256_packs_epi16(lo, hi), mid) : _mm256_packus_epi16(lo, hi);
        const __m256i perm = _mm256_permutevar8x32_epi32(bytes, order);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + i), perm);
        if constexpr (!OFFSET) {
            const uint32_t nz = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(perm, zero))))) & 0xFFu;
            qmask |= static_cast<uint64_t>(nz) << (i >> 2);
        }
    }
    return qmask;
}

template <bool OFFSET>
inline void to_bytes(const float* x, int n, uint8_t* q, float* scale) {
    for (int b = 0; b < n / kBlock; ++b, x += kBlock, q += kBlock) {
        (void) to_bytes_block<OFFSET>(x, q, scale[b]);
    }
}

struct SparseBuf {
    std::vector<NzEntry> nz;
    void ensure(int hblk) {
        const size_t need = static_cast<size_t>(hblk) * kTokens * 64u;
        if (nz.size() < need) nz.resize(need);
    }
};

template <int HID, int DIM, int N, class Act>
__attribute__((always_inline)) inline void multiply_up_small(
    const uint8_t* a, const uint8_t* b, const uint8_t* ex,
    const uint8_t* const* x, const float* const* scale,
    float* hid_blk, uint8_t* q_out, float* s_out, uint64_t* qmask_out, Act&& act) {
    constexpr int HBLK = HID / kBlock, DBLK = DIM / kBlock;
    const __m256i m0 = _mm256_set1_epi8(0x03), m1 = _mm256_set1_epi8(0x0C);
    const __m128i nine = _mm_set1_epi8(9);
    const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(-128));
    const __m256i zero = _mm256_setzero_si256();
    const uint8_t* px[DBLK][N];
    float sc_blk[DBLK][N];
    for (int blk = 0; blk < DBLK; ++blk) {
        for (int j = 0; j < N; ++j) {
            px[blk][j] = x[j] + blk * kBlock;
            sc_blk[blk][j] = scale[j][blk];
        }
    }
    for (int hblk = 0; hblk < HBLK; ++hblk) {
        const int r_base = hblk * kBlock;
        for (int r_in = 0; r_in < kBlock; ++r_in) {
            const int row = r_base + r_in;
            if (row + 2 < HID) {
                const size_t off_pf = static_cast<size_t>(row + 2) * (DIM / 4);
                prefetch_t0(a + off_pf);
                prefetch_t0(b + off_pf);
            }
            float acc_f[N];
            for (int j = 0; j < N; ++j) acc_f[j] = 0.f;
            for (int blk = 0; blk < DBLK; ++blk) {
                const uint8_t* const e = ex + static_cast<size_t>(row) * (DIM / 32) + static_cast<size_t>(blk) * 8u;
                const __m128i ev = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(e));
                __m128i mv = _mm_max_epu8(ev, _mm_srli_epi64(ev, 32));
                mv = _mm_max_epu8(mv, _mm_srli_epi32(mv, 16));
                mv = _mm_max_epu8(mv, _mm_srli_epi16(mv, 8));
                const int top = _mm_cvtsi128_si32(mv) & 255;
                const __m128i dv = _mm_min_epu8(_mm_sub_epi8(_mm_set1_epi8(static_cast<char>(top)), ev), nine);
                const uint64_t d64 = static_cast<uint64_t>(_mm_cvtsi128_si64(dv));
                const uint32_t zb = top > 4 ? (static_cast<uint32_t>(top - 4) << 23) : 0u;
                float z_f;
                std::memcpy(&z_f, &zb, 4);
                const uint8_t* const pa = a + static_cast<size_t>(row) * (DIM / 4) + static_cast<size_t>(blk) * 64u;
                const uint8_t* const pb = b + static_cast<size_t>(row) * (DIM / 4) + static_cast<size_t>(blk) * 64u;
                __m256i vacc[N];
                for (int j = 0; j < N; ++j) vacc[j] = _mm256_setzero_si256();
                __m256i s_acc = _mm256_setzero_si256();
                for (int s = 0; s < 2; ++s) {
                    const __m256i A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + s * 32));
                    const __m256i B = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + s * 32));
                    for (int k = 0; k < 4; ++k) {
                        const int g = s * 4 + k;
                        __m256i code;
                        if (k == 0) code = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(A, m0), 2), _mm256_and_si256(B, m0));
                        else if (k == 1) code = _mm256_or_si256(_mm256_and_si256(A, m1), _mm256_and_si256(_mm256_srli_epi16(B, 2), m0));
                        else if (k == 2) code = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 2), m1), _mm256_and_si256(_mm256_srli_epi16(B, 4), m0));
                        else code = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 4), m1), _mm256_and_si256(_mm256_srli_epi16(B, 6), m0));
                        const unsigned dg = static_cast<unsigned>((d64 >> (g * 8)) & 0xFFu);
                        const __m256i w = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kShift.v[dg])), code);
                        s_acc = _mm256_add_epi64(s_acc, _mm256_sad_epu8(_mm256_xor_si256(w, sign_flip), zero));
                        for (int j = 0; j < N; ++j) {
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px[blk][j] + g * 32));
                            vacc[j] = _mm256_dpbusd_avx_epi32(vacc[j], xv, w);
                        }
                    }
                }
                const int32_t back = (hsum_sad_u64(s_acc) - 32768) << 7;
                for (int j = 0; j < N; ++j) {
                    const float term = static_cast<float>(hsum_i32(vacc[j]) - back) * z_f;
                    acc_f[j] = std::fmaf(term, sc_blk[blk][j], acc_f[j]);
                }
            }
            for (int j = 0; j < N; ++j) hid_blk[static_cast<size_t>(j) * kBlock + r_in] = acc_f[j];
        }
        for (int j = 0; j < N; ++j) {
            float* const hb = hid_blk + static_cast<size_t>(j) * kBlock;
            act(hb, kBlock);
            uint8_t* const qb = q_out + static_cast<size_t>(j) * HID + static_cast<size_t>(hblk) * kBlock;
            float& sb = s_out[static_cast<size_t>(j) * HBLK + static_cast<size_t>(hblk)];
            qmask_out[static_cast<size_t>(hblk) * kTokens + static_cast<size_t>(j)] = to_bytes_block<false>(hb, qb, sb);
        }
    }
}

template <int HID, int DIM, class Act>
inline void multiply_up_fused(const uint8_t* a, const uint8_t* b, const uint8_t* ex,
                              const uint8_t* const* x, const float* const* scale, int n,
                              float* hid_blk, uint8_t* q_out, float* s_out, uint64_t* qmask_out, Act&& act) {
    static_assert(HID % kBlock == 0 && DIM % kBlock == 0);
    if (n <= FORGE_CPU_SMALL_N) {
        switch (n) {
            case 1: multiply_up_small<HID, DIM, 1>(a, b, ex, x, scale, hid_blk, q_out, s_out, qmask_out, act); return;
            case 2: multiply_up_small<HID, DIM, 2>(a, b, ex, x, scale, hid_blk, q_out, s_out, qmask_out, act); return;
            case 3: multiply_up_small<HID, DIM, 3>(a, b, ex, x, scale, hid_blk, q_out, s_out, qmask_out, act); return;
            case 4: multiply_up_small<HID, DIM, 4>(a, b, ex, x, scale, hid_blk, q_out, s_out, qmask_out, act); return;
            default: break;
        }
    }
    constexpr int HBLK = HID / kBlock, DBLK = DIM / kBlock;
    alignas(64) uint32_t x_pack[DBLK][(kBlock / 4) * kTokens];
    const uint8_t* blk_ptrs[kTokens];
    float sc_blk[DBLK][kTokens];
    for (int blk = 0; blk < DBLK; ++blk) {
        for (int j = 0; j < n; ++j) {
            sc_blk[blk][j] = scale[j][blk];
            blk_ptrs[j] = x[j] + blk * kBlock;
        }
        pack_u32_transpose(blk_ptrs, n, x_pack[blk]);
    }
    alignas(32) __m256i P0[kBlock / 4];
    alignas(32) __m256i P1[kBlock / 4];
    __m256 acc0[kTokens], acc1[kTokens];
    __m256i dots0[kTokens], dots1[kTokens];
    for (int hblk = 0; hblk < HBLK; ++hblk) {
        const int r_base = hblk * kBlock;
        for (int r_in = 0; r_in < kBlock; r_in += 16) {
            const int row = r_base + r_in;
            if (row + 16 < HID) {
                const size_t off_next = static_cast<size_t>(row + 16) * (DIM / 4);
                for (int r = 0; r < 16; ++r) {
                    prefetch_t0(a + off_next + static_cast<size_t>(r) * (DIM / 4));
                    prefetch_t0(b + off_next + static_cast<size_t>(r) * (DIM / 4));
                }
            }
            for (int j = 0; j < n; ++j) {
                acc0[j] = _mm256_setzero_ps();
                acc1[j] = _mm256_setzero_ps();
            }
            for (int blk = 0; blk < DBLK; ++blk) {
                __m256i sum0, sum1;
                __m256 z0, z1;
                open_rows<DIM, true>(a, b, ex, row, blk, 0xFFu, P0, sum0, z0);
                open_rows<DIM, true>(a, b, ex, row + 8, blk, 0xFFu, P1, sum1, z1);
                const __m256i back0 = _mm256_slli_epi32(sum0, 7);
                const __m256i back1 = _mm256_slli_epi32(sum1, 7);
                dot_2x_dense_packed(P0, P1, x_pack[blk], static_cast<size_t>(n), n, dots0, dots1);
                const float* const sb = sc_blk[blk];
                for (int j = 0; j < n; ++j) {
                    const __m256 sv = _mm256_set1_ps(sb[j]);
                    acc0[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(dots0[j], back0)), z0), sv, acc0[j]);
                    acc1[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(dots1[j], back1)), z1), sv, acc1[j]);
                }
            }
            for (int j = 0; j < n; ++j) {
                float* const hb = hid_blk + static_cast<size_t>(j) * kBlock + r_in;
                _mm256_storeu_ps(hb, acc0[j]);
                _mm256_storeu_ps(hb + 8, acc1[j]);
            }
        }
        for (int j = 0; j < n; ++j) {
            float* const hb = hid_blk + static_cast<size_t>(j) * kBlock;
            act(hb, kBlock);
            uint8_t* const qb = q_out + static_cast<size_t>(j) * HID + static_cast<size_t>(hblk) * kBlock;
            float& sb = s_out[static_cast<size_t>(j) * HBLK + static_cast<size_t>(hblk)];
            qmask_out[static_cast<size_t>(hblk) * kTokens + static_cast<size_t>(j)] = to_bytes_block<false>(hb, qb, sb);
        }
    }
}

inline uint64_t load_u64_unaligned(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

inline __m256i pack4_col_u64(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3, size_t off) {
    const __m128i v0 = _mm_cvtsi64_si128(static_cast<long long>(load_u64_unaligned(p0 + off)));
    const __m128i v1 = _mm_cvtsi64_si128(static_cast<long long>(load_u64_unaligned(p1 + off)));
    const __m128i v2 = _mm_cvtsi64_si128(static_cast<long long>(load_u64_unaligned(p2 + off)));
    const __m128i v3 = _mm_cvtsi64_si128(static_cast<long long>(load_u64_unaligned(p3 + off)));
    const __m128i v01 = _mm_unpacklo_epi8(v0, v1);
    const __m128i v23 = _mm_unpacklo_epi8(v2, v3);
    return _mm256_set_m128i(_mm_unpackhi_epi16(v01, v23), _mm_unpacklo_epi16(v01, v23));
}

inline __m256 pow2_top8(__m128i top8_bytes) {
    const __m128i four = _mm_set1_epi8(4);
    const __m128i adj = _mm_subs_epu8(top8_bytes, four);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(adj), 23));
}

struct ByteShift {
    __m256i by, keep;
    explicit ByteShift(__m128i d)
        : by(_mm256_cvtepu8_epi32(d)),
          keep(_mm256_shuffle_epi8(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(_mm_setr_epi8(-1, 127, 63, 31, 15, 7, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0), d)),
                                   _mm256_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12))) {}
};

template <int DIM, int HID>
inline void open_columns(const uint8_t* down_a, const uint8_t* down_b, const uint8_t* down_ex,
                           int slab, int blk, uint64_t active, __m256i P[4][kBlock / 4], __m256 z[4]) {
    constexpr size_t kColRowBytes = DIM / 4u;
    const size_t slab_off = static_cast<size_t>(slab) * 8u;
    __m256i ex_v[8];
    __m256i top_v = _mm256_setzero_si256();
    for (int g = 0; g < 8; ++g) {
        ex_v[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(down_ex + static_cast<size_t>(blk * 8 + g) * DIM + static_cast<size_t>(slab * 32)));
        top_v = _mm256_max_epu8(top_v, ex_v[g]);
    }
    const __m128i top_lo = _mm256_castsi256_si128(top_v);
    const __m128i top_hi = _mm256_extracti128_si256(top_v, 1);
    z[0] = pow2_top8(top_lo);
    z[1] = pow2_top8(_mm_srli_si128(top_lo, 8));
    z[2] = pow2_top8(top_hi);
    z[3] = pow2_top8(_mm_srli_si128(top_hi, 8));

    const __m256i nine = _mm256_set1_epi8(9);
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0c = _mm256_set1_epi8(12);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i mag2_lut = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 16, 32, 48, 64, 96, static_cast<char>(128), static_cast<char>(192),
                      0, 16, 32, 48, 64, 96, static_cast<char>(128), static_cast<char>(192)));
    const __m256i sign_lut = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));

    for (int g = 0; g < 8; ++g) {
        uint32_t gm = static_cast<uint32_t>((active >> (g * 8)) & 0xFFu);
        if (gm == 0u) continue;
        const __m256i d_v = _mm256_min_epu8(_mm256_subs_epu8(top_v, ex_v[g]), nine);
        const __m128i d_lo = _mm256_castsi256_si128(d_v);
        const __m128i d_hi = _mm256_extracti128_si256(d_v, 1);
        const ByteShift by0(d_lo);
        const ByteShift by1(_mm_srli_si128(d_lo, 8));
        const ByteShift by2(d_hi);
        const ByteShift by3(_mm_srli_si128(d_hi, 8));

        const auto scaled = [&](__m256i codes, const ByteShift& s) {
            const __m256i mag = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(mag2_lut, codes), s.by), s.keep);
            return _mm256_sign_epi8(_mm256_avg_epu8(mag, zero), _mm256_shuffle_epi8(sign_lut, codes));
        };

        for (; gm != 0u; ) {
            const int k = __builtin_ctz(gm);
            gm &= gm - 1u;
            if (gm != 0u) {
                const int kn = __builtin_ctz(gm);
                const size_t cn = static_cast<size_t>(blk * kBlock + (g * 8 + kn) * 4);
                prefetch_t0(down_a + cn * kColRowBytes + slab_off);
                prefetch_t0(down_b + cn * kColRowBytes + slab_off);
            }
            const int c = g * 8 + k;
            const size_t col0 = static_cast<size_t>(blk * kBlock + c * 4);
            const __m256i aq = pack4_col_u64(down_a + (col0 + 0u) * kColRowBytes, down_a + (col0 + 1u) * kColRowBytes,
                                             down_a + (col0 + 2u) * kColRowBytes, down_a + (col0 + 3u) * kColRowBytes, slab_off);
            const __m256i bq = pack4_col_u64(down_b + (col0 + 0u) * kColRowBytes, down_b + (col0 + 1u) * kColRowBytes,
                                             down_b + (col0 + 2u) * kColRowBytes, down_b + (col0 + 3u) * kColRowBytes, slab_off);
            const __m256i c0 = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(aq, 2), m0c), _mm256_and_si256(bq, m03));
            const __m256i c1 = _mm256_or_si256(_mm256_and_si256(aq, m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 2), m03));
            const __m256i c2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 2), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 4), m03));
            const __m256i c3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 4), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 6), m03));
            P[0][c] = scaled(c0, by0);
            P[1][c] = scaled(c1, by1);
            P[2][c] = scaled(c2, by2);
            P[3][c] = scaled(c3, by3);
        }
    }
}

template <int COLS>
struct Split {
    static constexpr int HBLK = COLS / kBlock;
    uint64_t any[HBLK];
    uint8_t gmask[HBLK];
    uint8_t sp_idx[HBLK][kTokens], dn_idx[HBLK][kTokens];
    const uint8_t* dn_px[HBLK][kTokens];
    alignas(64) uint32_t dn_pack[HBLK][(kBlock / 4) * kTokens];
    uint8_t dn_act[HBLK][kBlock / 4];
    int dn_na[HBLK];
    float sp_sc[HBLK][kTokens], dn_sc[HBLK][kTokens];
    int sp_off[HBLK][kTokens], sp_len[HBLK][kTokens];
    int sp_cnt[HBLK], dn_cnt[HBLK];
    const NzEntry* nz;

    void sort(const uint8_t* q_in, const float* s_in, const uint64_t* qmask_in, SparseBuf& sb, int n);
    __attribute__((always_inline)) inline void add_2x(int blk, const __m256i* P0, const __m256i* P1, __m256 z0, __m256 z1, __m256* acc0, __m256* acc1) const {
        const uint8_t* const at0 = reinterpret_cast<const uint8_t*>(P0);
        const uint8_t* const at1 = reinterpret_cast<const uint8_t*>(P1);
        for (int k = 0; k < sp_cnt[blk]; ++k) {
            const int j = sp_idx[blk][k];
            const __m256 sv = _mm256_set1_ps(sp_sc[blk][k]);
            const NzEntry* const nzp = nz + sp_off[blk][k];
            const int len = sp_len[blk][k];
            acc0[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dot_sparse_list(at0, nzp, len)), z0), sv, acc0[j]);
            acc1[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dot_sparse_list(at1, nzp, len)), z1), sv, acc1[j]);
        }
        const int dc = dn_cnt[blk];
        if (!dc) return;
        __m256i dots0[kTokens], dots1[kTokens];
        if (dn_na[blk] == kBlock / 4) dot_2x_dense_packed(P0, P1, dn_pack[blk], static_cast<size_t>(dc), dc, dots0, dots1);
        else dot_2x_active_packed(P0, P1, dn_pack[blk], static_cast<size_t>(dc), dn_act[blk], dn_na[blk], dc, dots0, dots1);
        for (int k = 0; k < dc; ++k) {
            const int j = dn_idx[blk][k];
            const __m256 sv = _mm256_set1_ps(dn_sc[blk][k]);
            acc0[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dots0[k]), z0), sv, acc0[j]);
            acc1[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dots1[k]), z1), sv, acc1[j]);
        }
    }
    __attribute__((always_inline)) inline void add(int blk, const __m256i* P, __m256 z, __m256* acc) const {
        const uint8_t* const at = reinterpret_cast<const uint8_t*>(P);
        for (int k = 0; k < sp_cnt[blk]; ++k) {
            const int j = sp_idx[blk][k];
            const __m256i d = dot_sparse_list(at, nz + sp_off[blk][k], sp_len[blk][k]);
            acc[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d), z), _mm256_set1_ps(sp_sc[blk][k]), acc[j]);
        }
        const int dc = dn_cnt[blk];
        if (!dc) return;
        __m256i dots[kTokens];
        if (dn_na[blk] == kBlock / 4) {
            dot_dense_packed(P, dn_pack[blk], static_cast<size_t>(dc), dc, dots);
        } else {
            const int na = dn_na[blk];
            for (int k = 0; k < dc; ++k) {
                __m256i a0 = _mm256_setzero_si256();
                const uint32_t* xp = dn_pack[blk] + k;
                for (int t = 0; t < na; ++t) {
                    const __m256i xv = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(xp + static_cast<size_t>(t) * dc)));
                    a0 = _mm256_dpbusd_avx_epi32(a0, xv, P[dn_act[blk][t]]);
                }
                dots[k] = a0;
            }
        }
        for (int k = 0; k < dc; ++k) {
            const int j = dn_idx[blk][k];
            acc[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dots[k]), z), _mm256_set1_ps(dn_sc[blk][k]), acc[j]);
        }
    }
};

template <int COLS>
void Split<COLS>::sort(const uint8_t* q_in, const float* s_in, const uint64_t* qmask_in, SparseBuf& sb, int n) {
    sb.ensure(HBLK);
    int nz_pos = 0;
    NzEntry* const nz_base = sb.nz.data();
    nz = nz_base;
    for (int blk = 0; blk < HBLK; ++blk) {
        const uint64_t* const qm = qmask_in + static_cast<size_t>(blk) * kTokens;
        uint64_t blk_or = 0ull, dn_or = 0ull;
        int sc = 0, dc = 0, sp_sum = 0;
        const int nz_blk_start = nz_pos;
        for (int j = 0; j < n; ++j) {
            uint64_t m = qm[j];
            if (!m) continue;
            blk_or |= m;
            const int pop = __builtin_popcountll(m);
            const float sj = s_in[static_cast<size_t>(j) * HBLK + blk];
            const uint8_t* const qptr = q_in + static_cast<size_t>(j) * COLS + static_cast<size_t>(blk) * kBlock;
            if (pop <= FORGE_CPU_SPARSE_POP) {
                sp_idx[blk][sc] = static_cast<uint8_t>(j);
                sp_sc[blk][sc] = sj;
                sp_off[blk][sc] = nz_pos;
                sp_len[blk][sc] = pop;
                sp_sum += pop;
                ++sc;
                const uint32_t* const src = reinterpret_cast<const uint32_t*>(qptr);
                while (m) {
                    const int c = __builtin_ctzll(m);
                    m &= m - 1u;
                    nz_base[static_cast<size_t>(nz_pos)] = {src[c], static_cast<uint32_t>(c * 32)};
                    ++nz_pos;
                }
            } else {
                dn_idx[blk][dc] = static_cast<uint8_t>(j);
                dn_px[blk][dc] = qptr;
                dn_sc[blk][dc] = sj;
                dn_or |= m;
                ++dc;
            }
        }
        const int union_pop = __builtin_popcountll(blk_or);
        if (sc >= 8 && dc == 0 && union_pop > 0 && sp_sum * 20 > union_pop * sc * 13) {
            nz_pos = nz_blk_start;
            for (int k = 0; k < sc; ++k) {
                const int j = sp_idx[blk][k];
                dn_idx[blk][dc] = static_cast<uint8_t>(j);
                dn_px[blk][dc] = q_in + static_cast<size_t>(j) * COLS + static_cast<size_t>(blk) * kBlock;
                dn_sc[blk][dc] = sp_sc[blk][k];
                ++dc;
            }
            dn_or = blk_or;
            sc = 0;
        }
        sp_cnt[blk] = sc;
        dn_cnt[blk] = dc;
        if (dc > 0) {
            const int dn_pop = __builtin_popcountll(dn_or);
            if (dn_pop < 56) {
                int na = 0;
                uint64_t m = dn_or;
                while (m) {
                    const int c = __builtin_ctzll(m);
                    m &= m - 1u;
                    dn_act[blk][na++] = static_cast<uint8_t>(c);
                }
                dn_na[blk] = na;
                pack_u32_transpose_active(dn_px[blk], dc, dn_act[blk], na, dn_pack[blk]);
            } else {
                dn_na[blk] = kBlock / 4;
                pack_u32_transpose(dn_px[blk], dc, dn_pack[blk]);
            }
        } else {
            dn_na[blk] = 0;
        }
        uint8_t gm = 0u;
        for (int g = 0; g < 8; ++g)
            if ((blk_or >> (g * 8)) & 0xFFull) gm |= static_cast<uint8_t>(1u << g);
        gmask[blk] = gm;
        any[blk] = blk_or;
    }
}

template <int ROWS, int COLS, int N>
__attribute__((always_inline)) inline void multiply_down_rows_small(
    const uint8_t* a, const uint8_t* b, const uint8_t* ex, const Split<COLS>& in, float* const* out) {
    constexpr int HBLK = COLS / kBlock;
    const __m256i m0 = _mm256_set1_epi8(0x03), m1 = _mm256_set1_epi8(0x0C);
    const __m128i nine = _mm_set1_epi8(9);
    const uint8_t* px[HBLK][N];
    float sc[HBLK][N];
    for (int blk = 0; blk < HBLK; ++blk) {
        if (!in.gmask[blk]) continue;
        for (int j = 0; j < N; ++j) {
            px[blk][j] = nullptr;
            sc[blk][j] = 0.f;
        }
        for (int k = 0; k < in.dn_cnt[blk]; ++k) {
            const int j = in.dn_idx[blk][k];
            px[blk][j] = in.dn_px[blk][k];
            sc[blk][j] = in.dn_sc[blk][k];
        }
        for (int k = 0; k < in.sp_cnt[blk]; ++k) {
            const int j = in.sp_idx[blk][k];
            sc[blk][j] = in.sp_sc[blk][k];
            px[blk][j] = nullptr;
        }
    }
    alignas(32) uint8_t sp_tmp[HBLK][N][kBlock];
    for (int blk = 0; blk < HBLK; ++blk) {
        if (!in.gmask[blk]) continue;
        for (int k = 0; k < in.sp_cnt[blk]; ++k) {
            const int j = in.sp_idx[blk][k];
            std::memset(sp_tmp[blk][j], 0, kBlock);
            const NzEntry* const nz = in.nz + in.sp_off[blk][k];
            const int len = in.sp_len[blk][k];
            for (int t = 0; t < len; ++t) {
                const int c = static_cast<int>(nz[t].off32 >> 5);
                std::memcpy(sp_tmp[blk][j] + c * 4, &nz[t].val, 4);
            }
            px[blk][j] = sp_tmp[blk][j];
        }
    }
    for (int row = 0; row < ROWS; ++row) {
        float acc_f[N];
        for (int j = 0; j < N; ++j) acc_f[j] = 0.f;
        for (int blk = 0; blk < HBLK; ++blk) {
            const uint8_t gm = in.gmask[blk];
            if (!gm) continue;
            const uint8_t* const e = ex + static_cast<size_t>(row) * (COLS / 32) + static_cast<size_t>(blk) * 8u;
            const __m128i ev = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(e));
            __m128i mv = _mm_max_epu8(ev, _mm_srli_epi64(ev, 32));
            mv = _mm_max_epu8(mv, _mm_srli_epi32(mv, 16));
            mv = _mm_max_epu8(mv, _mm_srli_epi16(mv, 8));
            const int top = _mm_cvtsi128_si32(mv) & 255;
            const __m128i dv = _mm_min_epu8(_mm_sub_epi8(_mm_set1_epi8(static_cast<char>(top)), ev), nine);
            const uint64_t d64 = static_cast<uint64_t>(_mm_cvtsi128_si64(dv));
            const uint32_t zb = top > 4 ? (static_cast<uint32_t>(top - 4) << 23) : 0u;
            float z_f;
            std::memcpy(&z_f, &zb, 4);
            const uint8_t* const pa = a + static_cast<size_t>(row) * (COLS / 4) + static_cast<size_t>(blk) * 64u;
            const uint8_t* const pb = b + static_cast<size_t>(row) * (COLS / 4) + static_cast<size_t>(blk) * 64u;
            __m256i vacc[N];
            for (int j = 0; j < N; ++j) vacc[j] = _mm256_setzero_si256();
            for (int s = 0; s < 2; ++s) {
                const uint8_t sm = static_cast<uint8_t>((gm >> (s * 4)) & 0x0Fu);
                if (!sm) continue;
                const __m256i A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + s * 32));
                const __m256i B = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + s * 32));
                for (int k = 0; k < 4; ++k) {
                    if (!((sm >> k) & 1u)) continue;
                    const int g = s * 4 + k;
                    __m256i code;
                    if (k == 0) code = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(A, m0), 2), _mm256_and_si256(B, m0));
                    else if (k == 1) code = _mm256_or_si256(_mm256_and_si256(A, m1), _mm256_and_si256(_mm256_srli_epi16(B, 2), m0));
                    else if (k == 2) code = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 2), m1), _mm256_and_si256(_mm256_srli_epi16(B, 4), m0));
                    else code = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 4), m1), _mm256_and_si256(_mm256_srli_epi16(B, 6), m0));
                    const unsigned dg = static_cast<unsigned>((d64 >> (g * 8)) & 0xFFu);
                    const __m256i w = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(kShift.v[dg])), code);
                    for (int j = 0; j < N; ++j) {
                        if (!px[blk][j]) continue;
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px[blk][j] + g * 32));
                        vacc[j] = _mm256_dpbusd_avx_epi32(vacc[j], xv, w);
                    }
                }
            }
            for (int j = 0; j < N; ++j) {
                if (!px[blk][j]) continue;
                const float term = static_cast<float>(hsum_i32(vacc[j])) * z_f;
                acc_f[j] = std::fmaf(term, sc[blk][j], acc_f[j]);
            }
        }
        for (int j = 0; j < N; ++j) out[j][row] = acc_f[j];
    }
}

template <int ROWS, int COLS>
inline void multiply_down_rows(const uint8_t* a, const uint8_t* b, const uint8_t* ex, const Split<COLS>& in, int n, float* const* out) {
    static_assert(ROWS % 16 == 0 && COLS % kBlock == 0);
    if (n <= FORGE_CPU_SMALL_N) {
        switch (n) {
            case 1: multiply_down_rows_small<ROWS, COLS, 1>(a, b, ex, in, out); return;
            case 2: multiply_down_rows_small<ROWS, COLS, 2>(a, b, ex, in, out); return;
            case 3: multiply_down_rows_small<ROWS, COLS, 3>(a, b, ex, in, out); return;
            case 4: multiply_down_rows_small<ROWS, COLS, 4>(a, b, ex, in, out); return;
            default: break;
        }
    }
    constexpr int HBLK = COLS / kBlock;
    const uint8_t* const gmask = in.gmask;
    alignas(32) __m256i P0[kBlock / 4] = {};
    alignas(32) __m256i P1[kBlock / 4] = {};
    __m256 acc0[kTokens], acc1[kTokens];
    for (int row = 0; row < ROWS; row += 16) {
        for (int j = 0; j < n; ++j) {
            acc0[j] = _mm256_setzero_ps();
            acc1[j] = _mm256_setzero_ps();
        }
        for (int blk = 0; blk < HBLK; ++blk) {
            const uint8_t gm = gmask[blk];
            if (!gm) continue;
            if (blk + 1 < HBLK && gmask[blk + 1]) {
                const size_t base_pf = static_cast<size_t>(row) * (COLS / 4) + static_cast<size_t>(blk + 1) * 64u;
                for (int r = 0; r < 16; ++r) {
                    prefetch_t0(a + base_pf + static_cast<size_t>(r) * (COLS / 4));
                    prefetch_t0(b + base_pf + static_cast<size_t>(r) * (COLS / 4));
                }
            }
            __m256i unused_sum0{}, unused_sum1{};
            __m256 z0, z1;
            open_rows<COLS, false>(a, b, ex, row, blk, gm, P0, unused_sum0, z0);
            open_rows<COLS, false>(a, b, ex, row + 8, blk, gm, P1, unused_sum1, z1);
            in.add_2x(blk, P0, P1, z0, z1, acc0, acc1);
        }
        for (int j = 0; j < n; ++j) {
            _mm256_storeu_ps(out[j] + row, acc0[j]);
            _mm256_storeu_ps(out[j] + row + 8, acc1[j]);
        }
    }
}

template <int ROWS, int COLS, int N>
__attribute__((always_inline)) inline void multiply_down_columns_small(
    const uint8_t* down_a, const uint8_t* down_b, const uint8_t* down_ex, const Split<COLS>& in, float* const* out) {
    constexpr int HBLK = COLS / kBlock;
    constexpr int B = FORGE_CPU_BAND;
    constexpr size_t kColRowBytes = ROWS / 4u;
    const __m256i nine = _mm256_set1_epi8(9);
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0c = _mm256_set1_epi8(12);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i mag2_lut = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 16, 32, 48, 64, 96, static_cast<char>(128), static_cast<char>(192),
                      0, 16, 32, 48, 64, 96, static_cast<char>(128), static_cast<char>(192)));
    const __m256i sign_lut = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
    uint32_t x_val[HBLK][kBlock / 4][N];
    float sc[HBLK][N];
    for (int blk = 0; blk < HBLK; ++blk) {
        if (!in.any[blk]) continue;
        std::memset(x_val[blk], 0, sizeof(x_val[blk]));
        for (int j = 0; j < N; ++j) sc[blk][j] = 0.f;
        for (int k = 0; k < in.dn_cnt[blk]; ++k) {
            const int j = in.dn_idx[blk][k];
            sc[blk][j] = in.dn_sc[blk][k];
            const uint32_t* const src = reinterpret_cast<const uint32_t*>(in.dn_px[blk][k]);
            for (int c = 0; c < kBlock / 4; ++c) x_val[blk][c][j] = src[c];
        }
        for (int k = 0; k < in.sp_cnt[blk]; ++k) {
            const int j = in.sp_idx[blk][k];
            sc[blk][j] = in.sp_sc[blk][k];
            const NzEntry* const nz = in.nz + in.sp_off[blk][k];
            const int len = in.sp_len[blk][k];
            for (int t = 0; t < len; ++t) x_val[blk][nz[t].off32 >> 5][j] = nz[t].val;
        }
    }
    alignas(32) __m256 acc[B][4][N];
    for (int band = 0; band < ROWS / 32; band += B) {
        for (int i = 0; i < B; ++i)
            for (int sub = 0; sub < 4; ++sub)
                for (int j = 0; j < N; ++j) acc[i][sub][j] = _mm256_setzero_ps();
        for (int blk = 0; blk < HBLK; ++blk) {
            const uint64_t active = in.any[blk];
            if (!active) continue;
            for (int i = 0; i < B; ++i) {
                const int slab = band + i;
                const size_t slab_off = static_cast<size_t>(slab) * 8u;
                __m256i ex_v[8];
                __m256i top_v = _mm256_setzero_si256();
                for (int g = 0; g < 8; ++g) {
                    ex_v[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(down_ex + static_cast<size_t>(blk * 8 + g) * ROWS + static_cast<size_t>(slab * 32)));
                    top_v = _mm256_max_epu8(top_v, ex_v[g]);
                }
                const __m128i top_lo = _mm256_castsi256_si128(top_v);
                const __m128i top_hi = _mm256_extracti128_si256(top_v, 1);
                const __m256 z0 = pow2_top8(top_lo);
                const __m256 z1 = pow2_top8(_mm_srli_si128(top_lo, 8));
                const __m256 z2 = pow2_top8(top_hi);
                const __m256 z3 = pow2_top8(_mm_srli_si128(top_hi, 8));
                __m256i d0[N], d1[N], d2[N], d3[N];
                for (int j = 0; j < N; ++j) {
                    d0[j] = _mm256_setzero_si256();
                    d1[j] = _mm256_setzero_si256();
                    d2[j] = _mm256_setzero_si256();
                    d3[j] = _mm256_setzero_si256();
                }
                for (int g = 0; g < 8; ++g) {
                    uint32_t gm = static_cast<uint32_t>((active >> (g * 8)) & 0xFFu);
                    if (gm == 0u) continue;
                    const __m256i d_v = _mm256_min_epu8(_mm256_subs_epu8(top_v, ex_v[g]), nine);
                    const __m128i d_lo = _mm256_castsi256_si128(d_v);
                    const __m128i d_hi = _mm256_extracti128_si256(d_v, 1);
                    const ByteShift by0(d_lo);
                    const ByteShift by1(_mm_srli_si128(d_lo, 8));
                    const ByteShift by2(d_hi);
                    const ByteShift by3(_mm_srli_si128(d_hi, 8));
                    const auto scaled = [&](__m256i codes, const ByteShift& s) {
                        const __m256i mag = _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(mag2_lut, codes), s.by), s.keep);
                        return _mm256_sign_epi8(_mm256_avg_epu8(mag, zero), _mm256_shuffle_epi8(sign_lut, codes));
                    };
                    for (; gm != 0u; ) {
                        const int k = __builtin_ctz(gm);
                        gm &= gm - 1u;
                        if (gm != 0u) {
                            const int kn = __builtin_ctz(gm);
                            const size_t cn = static_cast<size_t>(blk * kBlock + (g * 8 + kn) * 4);
                            prefetch_t0(down_a + cn * kColRowBytes + slab_off);
                            prefetch_t0(down_b + cn * kColRowBytes + slab_off);
                        }
                        const int c = g * 8 + k;
                        const size_t col0 = static_cast<size_t>(blk * kBlock + c * 4);
                        const __m256i aq = pack4_col_u64(down_a + (col0 + 0u) * kColRowBytes, down_a + (col0 + 1u) * kColRowBytes,
                                                         down_a + (col0 + 2u) * kColRowBytes, down_a + (col0 + 3u) * kColRowBytes, slab_off);
                        const __m256i bq = pack4_col_u64(down_b + (col0 + 0u) * kColRowBytes, down_b + (col0 + 1u) * kColRowBytes,
                                                         down_b + (col0 + 2u) * kColRowBytes, down_b + (col0 + 3u) * kColRowBytes, slab_off);
                        const __m256i w0 = scaled(_mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(aq, 2), m0c), _mm256_and_si256(bq, m03)), by0);
                        const __m256i w1 = scaled(_mm256_or_si256(_mm256_and_si256(aq, m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 2), m03)), by1);
                        const __m256i w2 = scaled(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 2), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 4), m03)), by2);
                        const __m256i w3 = scaled(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 4), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 6), m03)), by3);
                        for (int j = 0; j < N; ++j) {
                            const uint32_t xv_u = x_val[blk][c][j];
                            if (!xv_u) continue;
                            const __m256i xv = _mm256_set1_epi32(static_cast<int>(xv_u));
                            d0[j] = _mm256_dpbusd_avx_epi32(d0[j], xv, w0);
                            d1[j] = _mm256_dpbusd_avx_epi32(d1[j], xv, w1);
                            d2[j] = _mm256_dpbusd_avx_epi32(d2[j], xv, w2);
                            d3[j] = _mm256_dpbusd_avx_epi32(d3[j], xv, w3);
                        }
                    }
                }
                for (int j = 0; j < N; ++j) {
                    const __m256 sv = _mm256_set1_ps(sc[blk][j]);
                    acc[i][0][j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d0[j]), z0), sv, acc[i][0][j]);
                    acc[i][1][j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d1[j]), z1), sv, acc[i][1][j]);
                    acc[i][2][j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d2[j]), z2), sv, acc[i][2][j]);
                    acc[i][3][j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d3[j]), z3), sv, acc[i][3][j]);
                }
            }
        }
        for (int i = 0; i < B; ++i)
            for (int sub = 0; sub < 4; ++sub)
                for (int j = 0; j < N; ++j) _mm256_storeu_ps(out[j] + band * 32 + (i * 4 + sub) * 8, acc[i][sub][j]);
    }
}

template <int ROWS, int COLS>
inline void multiply_down_columns(const uint8_t* a, const uint8_t* b, const uint8_t* ex, const Split<COLS>& in, int n, float* const* out) {
    static_assert(ROWS % (32 * FORGE_CPU_BAND) == 0 && COLS % kBlock == 0);
    if (n <= FORGE_CPU_SMALL_N) {
        switch (n) {
            case 1: multiply_down_columns_small<ROWS, COLS, 1>(a, b, ex, in, out); return;
            case 2: multiply_down_columns_small<ROWS, COLS, 2>(a, b, ex, in, out); return;
            case 3: multiply_down_columns_small<ROWS, COLS, 3>(a, b, ex, in, out); return;
            case 4: multiply_down_columns_small<ROWS, COLS, 4>(a, b, ex, in, out); return;
            default: break;
        }
    }
    constexpr int B = FORGE_CPU_BAND;
    alignas(32) __m256i P[4][kBlock / 4] = {};
    alignas(32) __m256 acc_buf[B * 4 * kTokens];
    const size_t ns = static_cast<size_t>(n);
    for (int band = 0; band < ROWS / 32; band += B) {
        for (int i = 0; i < B * 4; ++i)
            for (int j = 0; j < n; ++j) acc_buf[static_cast<size_t>(i) * ns + j] = _mm256_setzero_ps();
        for (int blk = 0; blk < COLS / kBlock; ++blk) {
            if (!in.any[blk]) continue;
            for (int i = 0; i < B; ++i) {
                __m256 z[4];
                open_columns<ROWS, COLS>(a, b, ex, band + i, blk, in.any[blk], P, z);
                in.add_2x(blk, P[0], P[1], z[0], z[1], acc_buf + static_cast<size_t>(i * 4 + 0) * ns, acc_buf + static_cast<size_t>(i * 4 + 1) * ns);
                in.add_2x(blk, P[2], P[3], z[2], z[3], acc_buf + static_cast<size_t>(i * 4 + 2) * ns, acc_buf + static_cast<size_t>(i * 4 + 3) * ns);
            }
        }
        for (int i = 0; i < B * 4; ++i)
            for (int j = 0; j < n; ++j) _mm256_storeu_ps(out[j] + band * 32 + i * 8, acc_buf[static_cast<size_t>(i) * ns + j]);
    }
}

}

template <class S>
class ChunkLane {
    static_assert(S::DIM % chunk::kBlock == 0 && S::HID % chunk::kBlock == 0);
    static constexpr int DIM = S::DIM, HID = S::HID, DBLK = DIM / chunk::kBlock, HBLK = HID / chunk::kBlock;

    struct Job {
        int expert, from, count;
    };
    struct alignas(64) Desk {
        std::vector<float> hid;
        std::vector<uint8_t> bytes;
        std::vector<float> scale;
        std::vector<uint64_t> qmask;
        chunk::SparseBuf sp;
        chunk::Split<HID> split;
    };

public:
    explicit ChunkLane(int threads, int leave = 0, bool first = false) {
        const auto profile = threads <= 8 ? PoolProfile::POnlyPhys : threads <= 20 ? PoolProfile::HybridPhys : PoolProfile::HybridAll;
        if (!pool_.init(profile, 200, 100, false, first, static_cast<uint32_t>(std::max(1, threads)), leave)) throw std::runtime_error("the prompt lane has no threads");
        desks_.resize(pool_.worker_count());
        for (Desk& d : desks_) {
            d.hid.resize(static_cast<size_t>(chunk::kTokens) * chunk::kBlock);
            d.bytes.resize(static_cast<size_t>(chunk::kTokens) * HID);
            d.scale.resize(static_cast<size_t>(chunk::kTokens) * HBLK);
            d.qmask.resize(static_cast<size_t>(HBLK) * chunk::kTokens);
            d.sp.ensure(HBLK);
        }
    }

    int threads() const { return static_cast<int>(pool_.worker_count()); }
    uint64_t lead() const { return pool_.seat(0); }

    template <class Home, class Act>
    ChunkLaneStats run(int T, int K, int experts, const uint32_t* pick, const float* weight, const uint8_t* held, const float* lat, float* out, Home&& home, Act&& act) {
        first_.assign(static_cast<size_t>(experts) + 1, 0);
        for (int p = 0; p < T * K; ++p)
            if (!held[pick[p]]) ++first_[pick[p] + 1];
        for (int e = 0; e < experts; ++e) first_[static_cast<size_t>(e) + 1] += first_[static_cast<size_t>(e)];
        const int pairs = first_[static_cast<size_t>(experts)];
        ChunkLaneStats st{pairs, 0};
        if (pairs == 0) {
            std::memset(out, 0, sizeof(float) * static_cast<size_t>(T) * DIM);
            return st;
        }
        token_.resize(static_cast<size_t>(pairs));
        gain_.resize(static_cast<size_t>(pairs));
        where_.assign(static_cast<size_t>(T) * static_cast<size_t>(K), -1);
        used_.assign(static_cast<size_t>(T), 0);
        next_.assign(first_.begin(), first_.end());
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K; ++k) {
                const size_t p = static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k);
                if (held[pick[p]]) continue;
                const int to = next_[pick[p]]++;
                token_[static_cast<size_t>(to)] = t;
                gain_[static_cast<size_t>(to)] = weight[p];
                where_[p] = to;
                used_[static_cast<size_t>(t)] = 1;
            }
        jobs_.clear();
        planes_.resize(static_cast<size_t>(experts));
        columns_.assign(static_cast<size_t>(experts), 0);
        for (int e = 0; e < experts; ++e) {
            const int from = first_[static_cast<size_t>(e)], to = first_[static_cast<size_t>(e) + 1];
            if (from == to) continue;
            planes_[static_cast<size_t>(e)] = home(e);
            if (!planes_[static_cast<size_t>(e)].a || !planes_[static_cast<size_t>(e)].b) throw std::runtime_error("a cold expert is not in locked memory");
            columns_[static_cast<size_t>(e)] = by_columns(planes_[static_cast<size_t>(e)].a);
            ++st.experts;
            for (int at = from; at < to; at += chunk::kTokens) jobs_.push_back({e, at, std::min(chunk::kTokens, to - at)});
        }
#if FORGE_CPU_SCHED >= 2
        if (st.experts <= 40) {
            const size_t n0 = jobs_.size();
            for (size_t i = 0; i < n0; ++i) {
                const Job jb = jobs_[i];
                if (jb.count < 24) continue;
                const int parts = (jb.count + 15) / 16;
                const int base = jb.count / parts;
                const int rem = jb.count % parts;
                int at = jb.from;
                for (int p = 0; p < parts; ++p) {
                    const int c = base + (p < rem ? 1 : 0);
                    if (p == 0) jobs_[i] = {jb.expert, at, c};
                    else jobs_.push_back({jb.expert, at, c});
                    at += c;
                }
            }
        }
#endif
        std::sort(jobs_.begin(), jobs_.end(), [](const Job& x, const Job& y) { return x.count > y.count; });
        lat_bytes_.resize(static_cast<size_t>(T) * DIM);
        lat_scale_.resize(static_cast<size_t>(T) * DBLK);
        if (each_.size() < static_cast<size_t>(pairs) * DIM) each_.resize(static_cast<size_t>(pairs) * DIM);

        pool_.parallel_for(static_cast<uint32_t>(T), [&](uint32_t, uint32_t b, uint32_t e) {
            for (uint32_t t = b; t < e; ++t)
                if (used_[t]) chunk::to_bytes<true>(lat + static_cast<size_t>(t) * DIM, DIM, lat_bytes_.data() + static_cast<size_t>(t) * DIM, lat_scale_.data() + static_cast<size_t>(t) * DBLK);
        }, SplitMode::Dynamic, 32);
#if FORGE_CPU_SCHED == 0
        pool_.parallel_for(static_cast<uint32_t>(jobs_.size()), [&](uint32_t w, uint32_t b, uint32_t e) {
            for (uint32_t j = b; j < e; ++j) work(desks_[w], jobs_[j], act);
        }, SplitMode::Dynamic, 1);
#else
        {
            const uint32_t nj = static_cast<uint32_t>(jobs_.size());
            const uint32_t nw = pool_.worker_count();
            const CoreSlot* const slots = pool_.slots();
            bool has_p = false, has_e = false;
            for (uint32_t i = 0; i < nw; ++i) {
                if (slots[i].is_p_core) has_p = true;
                else has_e = true;
            }
            if (has_p && has_e && nj > 1) {
                std::atomic<uint64_t> bounds{static_cast<uint64_t>(nj) << 32};
                pool_.parallel_for(nw, [&](uint32_t w, uint32_t, uint32_t) {
                    const bool is_p = slots[w].is_p_core != 0;
                    for (;;) {
                        uint64_t cur = bounds.load(std::memory_order_acquire);
                        int idx = -1;
                        for (;;) {
                            const uint32_t h = static_cast<uint32_t>(cur & 0xFFFFFFFFu);
                            const uint32_t t = static_cast<uint32_t>(cur >> 32);
                            if (h >= t) { idx = -1; break; }
                            if (is_p) {
                                const uint64_t nxt = (static_cast<uint64_t>(t) << 32) | static_cast<uint64_t>(h + 1u);
                                if (bounds.compare_exchange_weak(cur, nxt, std::memory_order_acq_rel, std::memory_order_acquire)) {
                                    idx = static_cast<int>(h);
                                    break;
                                }
                            } else {
                                const uint32_t pick_i = t - 1u;
                                const uint32_t rem = t - h;
                                const int jc = jobs_[pick_i].count;
                                if ((jc >= 24 && rem <= 12u) || (jc >= 12 && rem <= 6u)) { idx = -1; break; }
                                const uint64_t nxt = (static_cast<uint64_t>(pick_i) << 32) | static_cast<uint64_t>(h);
                                if (bounds.compare_exchange_weak(cur, nxt, std::memory_order_acq_rel, std::memory_order_acquire)) {
                                    idx = static_cast<int>(pick_i);
                                    break;
                                }
                            }
                        }
                        if (idx < 0) break;
                        work(desks_[w], jobs_[static_cast<size_t>(idx)], act);
                    }
                }, SplitMode::Equal, 1);
            } else {
                pool_.parallel_for(nj, [&](uint32_t w, uint32_t b, uint32_t e) {
                    for (uint32_t j = b; j < e; ++j) work(desks_[w], jobs_[j], act);
                }, SplitMode::Dynamic, 1);
            }
        }
#endif
        pool_.parallel_for(static_cast<uint32_t>(T), [&](uint32_t, uint32_t b, uint32_t e) {
            for (uint32_t t = b; t < e; ++t) {
                float* const o = out + static_cast<size_t>(t) * DIM;
                std::memset(o, 0, sizeof(float) * DIM);
                if (!used_[t]) continue;
                for (int k = 0; k < K; ++k) {
                    const int p = where_[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                    if (p < 0) continue;
                    const __m256 g = _mm256_set1_ps(gain_[static_cast<size_t>(p)]);
                    const float* const y = each_.data() + static_cast<size_t>(p) * DIM;
                    for (int i = 0; i < DIM; i += 8) _mm256_storeu_ps(o + i, _mm256_fmadd_ps(g, _mm256_loadu_ps(y + i), _mm256_loadu_ps(o + i)));
                }
            }
        }, SplitMode::Dynamic, 32);
        return st;
    }

private:
    static bool by_columns(const uint8_t* a) {
        uint32_t m[2];
        std::memcpy(m, a + S::LEVELS_AT + 8u, sizeof m);
        if ((m[0] == chunk::kColumnsA) != (m[1] == chunk::kColumnsB)) throw std::runtime_error("half of an expert is kept by columns");
        return m[0] == chunk::kColumnsA;
    }

    template <class Act>
    void work(Desk& d, const Job& job, Act&& act) {
        const PlanePair& p = planes_[static_cast<size_t>(job.expert)];
        const uint8_t* x[chunk::kTokens];
        const float* s[chunk::kTokens];
        float* y[chunk::kTokens];
        for (int j = 0; j < job.count; ++j) {
            const size_t t = static_cast<size_t>(token_[static_cast<size_t>(job.from + j)]);
            x[j] = lat_bytes_.data() + t * DIM;
            s[j] = lat_scale_.data() + t * DBLK;
            y[j] = each_.data() + static_cast<size_t>(job.from + j) * DIM;
        }
        chunk::multiply_up_fused<HID, DIM>(p.a, p.b, p.a + S::AUX_AT, x, s, job.count,
                                           d.hid.data(), d.bytes.data(), d.scale.data(), d.qmask.data(), act);
        d.split.sort(d.bytes.data(), d.scale.data(), d.qmask.data(), d.sp, job.count);
        const uint8_t *const a = p.a + S::UP_CODES, *const b = p.b + S::UP_CODES, *const ex = p.a + S::AUX_AT + S::pad(S::UP_AUX);
        if (columns_[static_cast<size_t>(job.expert)]) chunk::multiply_down_columns<DIM, HID>(a, b, ex, d.split, job.count, y);
        else chunk::multiply_down_rows<DIM, HID>(a, b, ex, d.split, job.count, y);
    }

    HeteroSpinPool pool_;
    std::vector<Desk> desks_;
    std::vector<int> first_, next_, token_, where_;
    std::vector<float> gain_, lat_scale_, each_;
    std::vector<uint8_t> lat_bytes_, used_, columns_;
    std::vector<PlanePair> planes_;
    std::vector<Job> jobs_;
};

}