#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#ifndef FORGE_LANES
extern "C" {
__device__ float __ocml_native_exp_f32(float);
__device__ float __ocml_native_recip_f32(float);
}
#endif

namespace forge {

typedef uint32_t u32;
typedef uint64_t u64;

#define FORGE_FI __device__ __forceinline__
#define FORGE_NI __device__ __attribute__((noinline))
#define FORGE_AS4 __attribute__((address_space(4)))
#define FORGE_AS1 __attribute__((address_space(1)))
#define FORGE_PIN() __builtin_amdgcn_sched_barrier(0)
#ifndef FORGE_JOB
#define FORGE_JOB FORGE_FI
#endif

constexpr int kVgprPool = 1024;
constexpr int kVgprGranule = 16;
constexpr int kMaxWavesPerSimd = 16;

constexpr int waves_per_simd(int vgprs) {
    const int a = vgprs <= 0 ? kVgprGranule : (vgprs + kVgprGranule - 1) / kVgprGranule * kVgprGranule;
    const int n = kVgprPool / a;
    return n > kMaxWavesPerSimd ? kMaxWavesPerSimd : n;
}
constexpr int wave_slots(int cus, int vgprs) { return cus * 2 * waves_per_simd(vgprs); }
static_assert(wave_slots(40, 64) == 1280 && wave_slots(28, 64) == 896);
static_assert(wave_slots(40, 51) == 1280 && wave_slots(40, 88) == 800 && wave_slots(40, 96) == 800 && wave_slots(40, 112) == 720);

FORGE_FI int rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
template <class T> using Gptr = T FORGE_AS1*;
template <class T> FORGE_FI Gptr<T> glob(T* p) { return (Gptr<T>) p; }
template <class T> FORGE_FI T* uni(T* p) {
    const u64 v = (u64) p;
    const u32 lo = (u32) rfl((int) (u32) v), hi = (u32) rfl((int) (u32) (v >> 32));
    return (T*) (((u64) hi << 32) | lo);
}
FORGE_FI u64 rfl64(u64 v) { return ((u64) (u32) rfl((int) (u32) (v >> 32)) << 32) | (u32) rfl((int) (u32) v); }
FORGE_FI int dot4(u32 a, u32 b, int acc) { return __builtin_amdgcn_sdot4((int) a, (int) b, acc, false); }
template <int B> FORGE_FI int xlane(int v) {
    if constexpr (B == 16) return __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + B, 0xf, 0xf, false);
}
template <int B> FORGE_FI float xlanef(float v) { return __builtin_bit_cast(float, xlane<B>(__builtin_bit_cast(int, v))); }
FORGE_FI int wsum32i(int v) {
    v += xlane<1>(v);
    v += xlane<2>(v);
    v += xlane<4>(v);
    v += xlane<8>(v);
    return v + xlane<16>(v);
}
FORGE_FI float wsum32(float v) {
    v += xlanef<1>(v);
    v += xlanef<2>(v);
    v += xlanef<4>(v);
    v += xlanef<8>(v);
    return v + xlanef<16>(v);
}
FORGE_FI float wmax32(float v) {
    v = fmaxf(v, xlanef<1>(v));
    v = fmaxf(v, xlanef<2>(v));
    v = fmaxf(v, xlanef<4>(v));
    v = fmaxf(v, xlanef<8>(v));
    return fmaxf(v, xlanef<16>(v));
}

struct SO {
    _Float16 s, o;
};
static_assert(sizeof(SO) == 4);

#ifdef FORGE_LANES
FORGE_FI u32 quarter(u32 v) { return v >> 2; }
#else
FORGE_FI u32 quarter(u32 v) {
    u32 r;
    asm volatile("v_lshrrev_b32 %0, 2, %1" : "=v"(r) : "v"(v));
    return r;
}
#endif
template <int ROWS, int COLS, int P, int PER, int R, int B, bool TOTAL = false>
FORGE_JOB void parts_job(const uint4* W_, const SO* so_, const u32* X_, const float* GS_, float* out_, int j_) {
    constexpr int NBLK = ROWS / 32, G = COLS / 256, TILES = NBLK / R;
    constexpr size_t STRIDE = (size_t) NBLK * 32;
    static_assert(ROWS % (32 * R) == 0 && COLS % 256 == 0 && P <= G && P % PER == 0 && (!TOTAL || PER == P));
    const Gptr<const u32x4> W = (Gptr<const u32x4>) W_;
    const Gptr<const u32> so = (Gptr<const u32>) so_;
    const Gptr<float> out = (Gptr<float>) out_;
    const u32 FORGE_AS4* X = (const u32 FORGE_AS4*) X_;
    const float FORGE_AS4* GS = (const float FORGE_AS4*) GS_;
    const int j = rfl(j_), lane = threadIdx.x & 31, rb0 = (j % TILES) * R, p0 = j / TILES * PER;
    const u32 at16 = (u32) lane * 16u;
    Gptr<const u32> q[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) q[rr] = so + (size_t) (rb0 + rr) * G * 32;
    float all[TOTAL ? R : 1][TOTAL ? B : 1];
    if constexpr (TOTAL)
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
#pragma unroll
            for (int b = 0; b < B; ++b) all[rr][b] = 0.f;
#pragma nounroll
    for (int p = p0; p < p0 + PER; ++p) {
        const int g0 = p * G / P, g1 = (p + 1) * G / P;
        Gptr<const u32x4> w[R];
        float y[R][B];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            w[rr] = W + (size_t) g0 * 8 * STRIDE + (rb0 + rr) * 32;
#pragma unroll
            for (int b = 0; b < B; ++b) y[rr][b] = 0.f;
        }
#pragma nounroll
        for (int g = g0; g < g1; ++g) {
            int acc[R][B];
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
#pragma unroll
                for (int b = 0; b < B; ++b) acc[rr][b] = 0;
#pragma nounroll
            for (int s = 0; s < 8; ++s) {
                u32x4 v[R];
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    v[rr] = *(Gptr<const u32x4>) ((Gptr<const char>) w[rr] + at16);
                    w[rr] += STRIDE;
                }
                const u32 FORGE_AS4* x = X + (size_t) (g * 8 + s) * 8 * B;
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const u32 n = (c & 1 ? v[rr][c >> 1] >> 4 : v[rr][c >> 1]) & 0x0F0F0F0Fu;
#pragma unroll
                        for (int b = 0; b < B; ++b) acc[rr][b] = dot4(n, x[c * B + b], acc[rr][b]);
                    }
            }
            const u32 at4 = quarter(at16);
            float gs[B];
#pragma unroll
            for (int b = 0; b < B; ++b) gs[b] = GS[(size_t) g * B + b];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const SO e = __builtin_bit_cast(SO, *(Gptr<const u32>) ((Gptr<const char>) (q[rr] + g * 32) + at4));
                const float sc = (float) e.s, of = (float) e.o;
#pragma unroll
                for (int b = 0; b < B; ++b) y[rr][b] += sc * ((float) acc[rr][b] + of * gs[b]);
            }
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
#pragma unroll
            for (int b = 0; b < B; ++b) {
                if constexpr (TOTAL) all[rr][b] += y[rr][b];
                else out[((size_t) p * B + b) * ROWS + (rb0 + rr) * 32 + lane] = y[rr][b];
            }
    }
    if constexpr (TOTAL)
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
#pragma unroll
            for (int b = 0; b < B; ++b) out[(size_t) b * ROWS + (rb0 + rr) * 32 + lane] = all[rr][b];
}
template <int ROWS, int COLS, int GP, int R, int B>
FORGE_FI void dense_job(const uint4* W, const SO* so, const u32* X, const float* GS, float* out, int j) {
    static_assert(COLS / 256 % GP == 0);
    parts_job<ROWS, COLS, COLS / 256 / GP, 1, R, B>(W, so, X, GS, out, j);
}
#ifdef FORGE_LANES
FORGE_FI float silu(float g) { return g / (1.0f + expf(-g)); }
FORGE_FI float fast_rcp(float x) { return 1.0f / x; }
#else
FORGE_FI float silu(float g) { return g * __ocml_native_recip_f32(1.0f + __ocml_native_exp_f32(-g)); }
FORGE_FI float fast_rcp(float x) { return __ocml_native_recip_f32(x); }
#endif
__host__ __device__ __forceinline__ float act_scale(float amax) { return fmaxf(amax / 127.0f, 5.9604645e-8f); }
FORGE_FI int quant8_rcp(float v, float inv_s) {
    const int q = (int) __builtin_rintf(v * inv_s);
    return q > 127 ? 127 : q < -127 ? -127 : q;
}
FORGE_FI int quant8(float v, float s) { return quant8_rcp(v, fast_rcp(s)); }

}  // namespace forge
