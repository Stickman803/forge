#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef FORGE_LANES
extern "C" {
__device__ float __ocml_native_exp_f32(float);
__device__ float __ocml_native_recip_f32(float);
}
#endif

namespace kf {

using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using u16 = uint16_t;
using u8 = uint8_t;
using i8 = int8_t;

#ifdef FORGE_LANES
#define KF_FI inline
#define KF_AS1
#define KF_AS3
#define KF_AS4
#define KF_PIN() ((void)0)
#define KF_WAVES_PER_EU(lo, hi)
#else
#define KF_FI __device__ __forceinline__
#ifdef __HIP_DEVICE_COMPILE__
#define KF_AS1 __attribute__((address_space(1)))
#define KF_AS3 __attribute__((address_space(3)))
#define KF_AS4 __attribute__((address_space(4)))
#define KF_PIN() __builtin_amdgcn_sched_barrier(0)
#define KF_WAVES_PER_EU(lo, hi) __attribute__((amdgpu_waves_per_eu(lo, hi)))
#else
#define KF_AS1
#define KF_AS3
#define KF_AS4
#define KF_PIN() ((void)0)
#define KF_WAVES_PER_EU(lo, hi)
#endif
#endif

#ifdef FORGE_LANES
typedef u32 u32x2_v __attribute__((ext_vector_type(2)));
typedef u32 u32x4_v __attribute__((ext_vector_type(4)));
typedef u32x2_v u32x2 __attribute__((aligned(4)));
typedef u32x4_v u32x4 __attribute__((aligned(4)));
#else
typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
#endif
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef u32 u32_a2 __attribute__((aligned(2)));

template <class T> using Gptr = T KF_AS1*;
template <class T> using Lptr = T KF_AS3*;
template <class T> using Sptr = const T KF_AS4*;

enum QuantFmt : int {
    KF_INT4_QAT = 1,
    KF_Q4_0 = 4,
    KF_Q8_0 = 8,
    KF_Q4_K = 12,
    KF_Q5_K = 13,
    KF_Q6_K = 14,
    KF_IQ4_XS = 23
};

enum FuseMode : int {
    KF_FUSE_NONE = 0,
    KF_FUSE_SILU_MUL = 1,
    KF_FUSE_RESIDUAL_ADD = 2,
    KF_FUSE_RMSNORM = 3
};

constexpr int kVgprPool = 1024;
constexpr int kVgprGranule = 16;
constexpr int kMaxWavesPerSimd = 16;
constexpr int kRx6600CoopWgMax = 28;
constexpr int kRx6700CoopWgMax = 40;

constexpr int waves_per_simd(int vgprs) {
    const int a = vgprs <= 0 ? kVgprGranule : ((vgprs + kVgprGranule - 1) / kVgprGranule) * kVgprGranule;
    const int n = kVgprPool / a;
    return n > kMaxWavesPerSimd ? kMaxWavesPerSimd : n;
}

constexpr int min_waves_for_cap(int vcap) {
    return vcap <= 64 ? 12 : vcap <= 80 ? 10 : vcap <= 96 ? 8 : vcap <= 128 ? 8 : vcap <= 160 ? 6 : 4;
}

constexpr int coop_wg_cap(bool is_gfx1032, int requested) {
    const int lim = is_gfx1032 ? kRx6600CoopWgMax : kRx6700CoopWgMax;
    return requested < 1 ? 1 : (requested > lim ? lim : requested);
}

constexpr int kf_pow2_ge(int n) {
    int k = 1;
    while (k < n) k <<= 1;
    return k;
}

struct KF_SO {
    _Float16 s;
    _Float16 o;
};
static_assert(sizeof(KF_SO) == 4);

struct alignas(16) KF_Q81 {
    float d;
    float s0;
    float s1;
    float s_all;
    u32 q[8];
};
static_assert(sizeof(KF_Q81) == 48);

KF_FI int kf_lane() { return (int)(threadIdx.x & 31u); }
KF_FI int kf_rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
KF_FI int kf_imin(int a, int b) { return a < b ? a : b; }
KF_FI int kf_imax(int a, int b) { return a > b ? a : b; }

template <class T> KF_FI T* kf_uni(T* p) {
    const u64 v = (u64)(uintptr_t)p;
    const u32 lo = (u32)kf_rfl((int)(u32)v);
    const u32 hi = (u32)kf_rfl((int)(u32)(v >> 32));
    return (T*)(uintptr_t)(((u64)hi << 32) | (u64)lo);
}

template <class T> KF_FI Gptr<T> kf_glob(T* p) { return (Gptr<T>)kf_uni(p); }
template <class T> KF_FI Sptr<T> kf_scal(const T* p) { return (Sptr<T>)kf_uni(p); }

#ifdef FORGE_LANES
KF_FI void kf_lds_barrier() { lanes::barrier(); }
KF_FI void kf_wave_lds_fence() { (void)kf_rfl(0); }
KF_FI float kf_silu(float g) { return g / (1.0f + std::exp(-g)); }
KF_FI float kf_rcp(float x) { return 1.0f / x; }
KF_FI float kf_rsq(float x) { return 1.0f / std::sqrt(x); }
KF_FI float kf_exp2(float x) { return std::exp2(x); }
KF_FI u32 kf_alignbyte(u32 hi, u32 lo, u32 b) {
    const u64 w = ((u64)hi << 32) | (u64)lo;
    return (u32)(w >> ((b & 3u) * 8u));
}
#else
KF_FI void kf_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}
KF_FI void kf_wave_lds_fence() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}
KF_FI float kf_silu(float g) { return g * __ocml_native_recip_f32(1.0f + __ocml_native_exp_f32(-g)); }
KF_FI float kf_rcp(float x) { return __builtin_amdgcn_rcpf(x); }
KF_FI float kf_rsq(float x) { return __builtin_amdgcn_rsqf(x); }
KF_FI float kf_exp2(float x) { return __builtin_amdgcn_exp2f(x); }
KF_FI u32 kf_alignbyte(u32 hi, u32 lo, u32 b) { return __builtin_amdgcn_alignbyte(hi, lo, b); }
#endif

KF_FI int kf_dot4(u32 a, u32 b, int acc) { return __builtin_amdgcn_sdot4((int)a, (int)b, acc, false); }
KF_FI int kf_dot8(u32 a, u32 b, int acc) { return __builtin_amdgcn_sdot8((int)a, (int)b, acc, false); }
KF_FI int kf_dot16(u32x4 a, u32x4 b, int acc) {
    acc = kf_dot4(a.x, b.x, acc);
    acc = kf_dot4(a.y, b.y, acc);
    acc = kf_dot4(a.z, b.z, acc);
    return kf_dot4(a.w, b.w, acc);
}
KF_FI float kf_fdot2(u32 a, u32 b, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, a), __builtin_bit_cast(f16x2, b), acc, false);
}
KF_FI u32 kf_perm(u32 hi, u32 lo, u32 sel) { return (u32)__builtin_amdgcn_perm(hi, lo, sel); }

template <int N>
KF_FI void kf_load_svec_u32(Sptr<u32> p, u32 (&dst)[N]) {
#ifdef FORGE_LANES
    for (int i = 0; i < N; ++i) dst[i] = p[i];
#else
    if constexpr (N % 4 == 0) {
        Sptr<u32x4> p4 = (Sptr<u32x4>)p;
#pragma unroll
        for (int q = 0; q < N / 4; ++q) {
            const u32x4 v = p4[q];
            dst[q * 4 + 0] = v.x;
            dst[q * 4 + 1] = v.y;
            dst[q * 4 + 2] = v.z;
            dst[q * 4 + 3] = v.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) dst[i] = p[i];
    }
#endif
}

template <int N>
KF_FI void kf_load_svec_f32(Sptr<float> p, float (&dst)[N]) {
#ifdef FORGE_LANES
    for (int i = 0; i < N; ++i) dst[i] = p[i];
#else
    if constexpr (N % 4 == 0) {
        Sptr<f32x4> p4 = (Sptr<f32x4>)p;
#pragma unroll
        for (int q = 0; q < N / 4; ++q) {
            const f32x4 v = p4[q];
            dst[q * 4 + 0] = v.x;
            dst[q * 4 + 1] = v.y;
            dst[q * 4 + 2] = v.z;
            dst[q * 4 + 3] = v.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) dst[i] = p[i];
    }
#endif
}

template <int B> KF_FI int kf_xlane(int v) {
    if constexpr (B == 16) return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + B, 0xf, 0xf, false);
}

template <int B> KF_FI float kf_xlanef(float v) {
    return __builtin_bit_cast(float, kf_xlane<B>(__builtin_bit_cast(int, v)));
}

KF_FI int kf_wsum32i(int v) {
    v += kf_xlane<1>(v);
    v += kf_xlane<2>(v);
    v += kf_xlane<4>(v);
    v += kf_xlane<8>(v);
    return v + kf_xlane<16>(v);
}

KF_FI float kf_wsum32(float v) {
    v += kf_xlanef<1>(v);
    v += kf_xlanef<2>(v);
    v += kf_xlanef<4>(v);
    v += kf_xlanef<8>(v);
    return v + kf_xlanef<16>(v);
}

KF_FI float kf_wmax32(float v) {
    v = fmaxf(v, kf_xlanef<1>(v));
    v = fmaxf(v, kf_xlanef<2>(v));
    v = fmaxf(v, kf_xlanef<4>(v));
    v = fmaxf(v, kf_xlanef<8>(v));
    return fmaxf(v, kf_xlanef<16>(v));
}

template <int B, int N> KF_FI void kf_pair_level(float* v, bool odd) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B) {
        const float a = v[i], b = v[i + B];
        v[i] = (odd ? b : a) + kf_xlanef<B>(odd ? a : b);
    }
}

template <int N> KF_FI float kf_many_sums(float* v, int lane) {
    if constexpr (N > 1) kf_pair_level<1, N>(v, (lane & 1) != 0);
    if constexpr (N > 2) kf_pair_level<2, N>(v, (lane & 2) != 0);
    if constexpr (N > 4) kf_pair_level<4, N>(v, (lane & 4) != 0);
    if constexpr (N > 8) kf_pair_level<8, N>(v, (lane & 8) != 0);
    if constexpr (N > 16) kf_pair_level<16, N>(v, (lane & 16) != 0);
    float r = v[0];
    if constexpr (N <= 1) r += kf_xlanef<1>(r);
    if constexpr (N <= 2) r += kf_xlanef<2>(r);
    if constexpr (N <= 4) r += kf_xlanef<4>(r);
    if constexpr (N <= 8) r += kf_xlanef<8>(r);
    if constexpr (N <= 16) r += kf_xlanef<16>(r);
    return r;
}

template <int N> KF_FI float kf_many_sums16(float* v, int lane) {
    if constexpr (N > 1) kf_pair_level<1, N>(v, (lane & 1) != 0);
    if constexpr (N > 2) kf_pair_level<2, N>(v, (lane & 2) != 0);
    if constexpr (N > 4) kf_pair_level<4, N>(v, (lane & 4) != 0);
    if constexpr (N > 8) kf_pair_level<8, N>(v, (lane & 8) != 0);
    float r = v[0];
    if constexpr (N <= 1) r += kf_xlanef<1>(r);
    if constexpr (N <= 2) r += kf_xlanef<2>(r);
    if constexpr (N <= 4) r += kf_xlanef<4>(r);
    if constexpr (N <= 8) r += kf_xlanef<8>(r);
    return r;
}

template <int N> KF_FI float kf_many_sums8(float* v, int lane) {
    if constexpr (N > 1) kf_pair_level<1, N>(v, (lane & 1) != 0);
    if constexpr (N > 2) kf_pair_level<2, N>(v, (lane & 2) != 0);
    if constexpr (N > 4) kf_pair_level<4, N>(v, (lane & 4) != 0);
    float r = v[0];
    if constexpr (N <= 1) r += kf_xlanef<1>(r);
    if constexpr (N <= 2) r += kf_xlanef<2>(r);
    if constexpr (N <= 4) r += kf_xlanef<4>(r);
    return r;
}

KF_FI float kf_half_to_f32(u32 bits) {
    return (float)__builtin_bit_cast(_Float16, (u16)(bits & 0xFFFFu));
}

KF_FI u32 kf_u16(Gptr<const u8> p, size_t off) {
    const size_t a4 = off & ~(size_t)3u;
    const u32 sh = (u32)(off & 3u);
    Gptr<const u32> w = (Gptr<const u32>)(p + a4);
    const u32 w0 = w[0];
    if (sh <= 2u) return (w0 >> (sh * 8u)) & 0xFFFFu;
    return ((w0 >> 24) | (w[1] << 8)) & 0xFFFFu;
}

KF_FI u32 kf_load_u32_a2(Gptr<const u8> p, size_t off) {
    const size_t a4 = off & ~(size_t)3u;
    const u32 sh = (u32)(off & 3u);
    Gptr<const u32> w = (Gptr<const u32>)(p + a4);
    const u32 v0 = w[0];
    if (sh == 0u) return v0;
    return kf_alignbyte(w[1], v0, sh);
}

KF_FI u32x4 kf_load_u32x4_a2(Gptr<const u8> p, size_t off) {
    const size_t a4 = off & ~(size_t)3u;
    const u32 sh = (u32)(off & 3u);
    Gptr<const u32> w = (Gptr<const u32>)(p + a4);
    const u32x4 v0 = *(Gptr<const u32x4>)w;
    if (sh == 0u) return v0;
    const u32 v4 = w[4];
    return u32x4{
        kf_alignbyte(v0.y, v0.x, sh),
        kf_alignbyte(v0.z, v0.y, sh),
        kf_alignbyte(v0.w, v0.z, sh),
        kf_alignbyte(v4, v0.w, sh)
    };
}

KF_FI u32 kf_iq4_lut4(u32 nib4) {
    return kf_perm(0x091522cfu, 0x40529881u, nib4) ^ kf_perm(0x8ea6ba35u, 0x26190dfeu, nib4 ^ 0x08080808u);
}

KF_FI u32 kf_pack_lo_nibs_s4(u32 a, u32 b) {
    u32 la = ((a & 0x0F000F00u) >> 4) | (a & 0x000F000Fu);
    la = (la | (la >> 8)) & 0x0000FFFFu;
    u32 lb = ((b & 0x0F000F00u) >> 4) | (b & 0x000F000Fu);
    lb = (lb | (lb >> 8)) << 16;
    return (la | lb) ^ 0x88888888u;
}

KF_FI void kf_q4k_scale_min(Gptr<const u8> scb, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = (int)(scb[j] & 63u);
        mn = (int)(scb[j + 4] & 63u);
    } else {
        sc = (int)((scb[j + 4] & 15u) | ((scb[j - 4] >> 6) << 4));
        mn = (int)((scb[j + 4] >> 4) | ((scb[j] >> 6) << 4));
    }
}

KF_FI void kf_q4k_hdr_pair(u32x4 h, int pair, int& sca, int& mna, int& scb, int& mnb) {
    const int ba = 2 * pair;
    const int bb = ba + 1;
    if (pair < 2) {
        sca = (int)((h.y >> (8 * ba)) & 63u);
        mna = (int)((h.z >> (8 * ba)) & 63u);
        scb = (int)((h.y >> (8 * bb)) & 63u);
        mnb = (int)((h.z >> (8 * bb)) & 63u);
    } else {
        const int ka = ba - 4;
        const int kb = bb - 4;
        sca = (int)(((h.w >> (8 * ka)) & 15u) | (((h.y >> (8 * ka + 6)) & 3u) << 4));
        mna = (int)(((h.w >> (8 * ka + 4)) & 15u) | (((h.z >> (8 * ka + 6)) & 3u) << 4));
        scb = (int)(((h.w >> (8 * kb)) & 15u) | (((h.y >> (8 * kb + 6)) & 3u) << 4));
        mnb = (int)(((h.w >> (8 * kb + 4)) & 15u) | (((h.z >> (8 * kb + 6)) & 3u) << 4));
    }
}

KF_FI int kf_extract_i8(u32x4 v, int idx) {
    const u32 w = (idx >> 2) == 0 ? v.x : (idx >> 2) == 1 ? v.y : (idx >> 2) == 2 ? v.z : v.w;
    return (int)(i8)((w >> (8 * (idx & 3))) & 255u);
}

template <int FMT> __host__ __device__ constexpr size_t kf_row_bytes(int cols) {
    if constexpr (FMT == KF_Q4_0) return (size_t)(cols / 32) * 18u;
    else if constexpr (FMT == KF_Q8_0) return (size_t)(cols / 32) * 34u;
    else if constexpr (FMT == KF_Q4_K) return (size_t)(cols / 256) * 144u;
    else if constexpr (FMT == KF_Q5_K) return (size_t)(cols / 256) * 176u;
    else if constexpr (FMT == KF_Q6_K) return (size_t)(cols / 256) * 210u;
    else if constexpr (FMT == KF_IQ4_XS) return (size_t)(cols / 256) * 136u;
    else return (size_t)(cols / 2);
}

template <int FMT>
KF_FI float kf_dequant_one_weight(
    Gptr<const u8> w_raw, Gptr<const u32> so_u32, int rows_total, int K, int row, int col) {
    if constexpr (FMT == KF_INT4_QAT) {
        const Gptr<const u32x4> Wq = (Gptr<const u32x4>)w_raw;
        const int g = col >> 8;
        const int st = col >> 5;
        const int in32 = col & 31;
        const int widx = in32 >> 3;
        const int nidx = in32 & 7;
        const u32x4 v = Wq[(size_t)st * (size_t)rows_total + (size_t)row];
        const u32 word = (widx == 0 ? v.x : widx == 1 ? v.y : widx == 2 ? v.z : v.w);
        const u32 q4 = (word >> (4 * nidx)) & 15u;
        const KF_SO sq = __builtin_bit_cast(KF_SO, so_u32[((size_t)(row >> 5) * (size_t)(K >> 8) + (size_t)g) * 32u + (size_t)(row & 31)]);
        return (float)sq.s * ((float)q4 + (float)sq.o);
    } else if constexpr (FMT == KF_Q4_0) {
        const int st = col >> 5;
        const int in32 = col & 31;
        const Gptr<const u8> blk = w_raw + ((size_t)row * (size_t)(K >> 5) + (size_t)st) * 18u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const u32 qb = (u32)blk[2 + (in32 & 15)];
        const int q4 = (int)((qb >> (4 * (in32 >> 4))) & 15u) - 8;
        return d * (float)q4;
    } else if constexpr (FMT == KF_Q4_K) {
        const int sb = col >> 8;
        const int in256 = col & 255;
        const int j = in256 >> 5;
        const int in32 = in256 & 31;
        const Gptr<const u8> blk = w_raw + ((size_t)row * (size_t)(K >> 8) + (size_t)sb) * 144u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const float dmin = kf_half_to_f32(kf_u16(blk, 2));
        int sc = 0, mn = 0;
        kf_q4k_scale_min(blk + 4, j, sc, mn);
        const u32 qb = (u32)blk[16 + (j >> 1) * 32 + in32];
        const u32 q4 = (qb >> (4 * (j & 1))) & 15u;
        return d * (float)sc * (float)q4 - dmin * (float)mn;
    } else {
        (void)w_raw; (void)so_u32; (void)rows_total; (void)K; (void)row; (void)col;
        return 0.0f;
    }
}

template <int K, int M, int WV>
__global__ void __launch_bounds__(WV * 32) kf_quant_i8_g256(
    const float* x_in_, u32* x8_out_, float* gs_out_, float* scale_out_, int n_valid) {
    static_assert(K % 256 == 0 && WV >= 1 && WV <= 8);
    alignas(16) __shared__ float lds_max_[WV];
    Lptr<float> lds_max = (Lptr<float>)lds_max_;
    const int b = kf_rfl((int)blockIdx.x);
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    Gptr<const float> x_in = kf_glob(x_in_) + (size_t)b * (size_t)K;
    Gptr<u32> X8 = kf_glob(x8_out_);
    Gptr<float> GS = kf_glob(gs_out_);
    Gptr<float> SC = kf_glob(scale_out_);
    constexpr int G = K / 256;
    if (b >= n_valid) {
        for (int g = w; g < G; g += WV) {
            const size_t at = (size_t)(g * 64 + lane * 2) * (size_t)M + (size_t)b;
            X8[at] = 0u;
            X8[at + (size_t)M] = 0u;
            if (lane == 0) GS[(size_t)g * (size_t)M + (size_t)b] = 0.0f;
        }
        if (w == 0 && lane == 0) SC[b] = 5.9604645e-8f;
        return;
    }
    float local_max = 0.0f;
    for (int g = w; g < G; g += WV) {
        const size_t base = (size_t)(g * 256 + lane * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(x_in[base + (size_t)i]));
    }
    local_max = kf_wmax32(local_max);
    if constexpr (WV > 1) {
        if (lane == 0) lds_max[w] = local_max;
        kf_lds_barrier();
        local_max = lds_max[0];
#pragma unroll
        for (int i = 1; i < WV; ++i) local_max = fmaxf(local_max, lds_max[i]);
    }
    const float sc = fmaxf(local_max * (1.0f / 127.0f), 5.9604645e-8f);
    const float inv = kf_rcp(sc);
    for (int g = w; g < G; g += WV) {
        const size_t base = (size_t)(g * 256 + lane * 8);
        u32 w0 = 0u, w1 = 0u;
        int s8 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = (int)__builtin_rintf(x_in[base + (size_t)i] * inv);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            s8 += q;
            const u32 qb = (u32)q & 255u;
            if ((i & 1) == 0) w0 |= qb << (8 * (i >> 1));
            else w1 |= qb << (8 * (i >> 1));
        }
        const size_t at = (size_t)(g * 64 + lane * 2) * (size_t)M + (size_t)b;
        X8[at] = w0;
        X8[at + (size_t)M] = w1;
        const int gsum = kf_wsum32i(s8);
        if (lane == 0) GS[(size_t)g * (size_t)M + (size_t)b] = (float)gsum;
    }
    if (w == 0 && lane == 0) SC[b] = sc;
}

template <int K, int M>
__global__ void __launch_bounds__(256) kf_quant_q81(
    const float* x_in_, u32* q81_out_, int n_valid) {
    static_assert(K % 32 == 0);
    constexpr int NB = K / 32;
    const int job = kf_rfl((int)(blockIdx.x * 8u + (threadIdx.x >> 5)));
    if (job >= M * NB) return;
    const int b = job / NB;
    const int sb = job % NB;
    const int lane = kf_lane();
    Gptr<KF_Q81> dst = (Gptr<KF_Q81>)kf_glob(q81_out_) + (size_t)b * (size_t)NB + (size_t)sb;
    if (b >= n_valid) {
        if (lane < 8) dst->q[lane] = 0u;
        if (lane == 0) {
            dst->d = 0.0f;
            dst->s0 = 0.0f;
            dst->s1 = 0.0f;
            dst->s_all = 0.0f;
        }
        return;
    }
    const float xv = kf_glob(x_in_)[(size_t)b * (size_t)K + (size_t)(sb * 32 + lane)];
    const float amax = kf_wmax32(fabsf(xv));
    const float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f * kf_rcp(amax)) : 0.0f;
    int q = (int)__builtin_rintf(xv * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    const int q_lo = lane < 16 ? q : 0;
    const int q_hi = lane >= 16 ? q : 0;
    const int sum_lo = kf_wsum32i(q_lo);
    const int sum_hi = kf_wsum32i(q_hi);
    u32 packed = (u32)q & 255u;
    packed |= ((u32)kf_xlane<1>((int)packed) & 255u) << 8;
    packed |= ((u32)kf_xlane<2>((int)packed) & 0xFFFFu) << 16;
    if ((lane & 3) == 0) dst->q[lane >> 2] = packed;
    if (lane == 0) {
        const float s0 = d * (float)sum_lo;
        const float s1 = d * (float)sum_hi;
        dst->d = d;
        dst->s0 = s0;
        dst->s1 = s1;
        dst->s_all = s0 + s1;
    }
}

template <int K, int M, int MAX_OUT>
__global__ void __launch_bounds__(256) kf_detect_outliers(
    const float* x_in_, u32* mask_words_, int* n_outliers_, int* outlier_cols_, float outlier_mult, int n_valid) {
    static_assert(K % 256 == 0 && MAX_OUT >= 1);
    alignas(16) __shared__ float lds_sum_[8];
    Lptr<float> lds_sum = (Lptr<float>)lds_sum_;
    const int g = kf_rfl((int)blockIdx.x);
    const int tid = (int)threadIdx.x;
    const int w = kf_rfl(tid >> 5);
    const int lane = kf_lane();
    const int col = g * 256 + tid;
    Gptr<const float> X = kf_glob(x_in_);
    Gptr<u32> mask_words = kf_glob(mask_words_);
    Gptr<int> n_out = kf_glob(n_outliers_);
    Gptr<int> out_cols = kf_glob(outlier_cols_);

    float c_max = 0.0f;
    for (int b = 0; b < n_valid; ++b) {
        c_max = fmaxf(c_max, fabsf(X[(size_t)b * (size_t)K + (size_t)col]));
    }
    const float w_sum = kf_wsum32(c_max);
    if (lane == 0) lds_sum[w] = w_sum;
    kf_lds_barrier();
    const float blk_mean = (lds_sum[0] + lds_sum[1] + lds_sum[2] + lds_sum[3] +
                            lds_sum[4] + lds_sum[5] + lds_sum[6] + lds_sum[7]) * (1.0f / 256.0f);
    const bool is_out = (blk_mean > 1.0e-20f) && (c_max > outlier_mult * blk_mean);
    if (lane == 0) mask_words[g * 8 + w] = 0u;
    kf_lds_barrier();
    u32 kept_bit = 0u;
    if (is_out) {
        const u32 idx = __hip_atomic_fetch_add((Gptr<u32>)n_out, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if ((int)idx < MAX_OUT) {
            out_cols[idx] = col;
            kept_bit = 1u;
        }
    }
    const u32 kept_mask = __builtin_amdgcn_ballot_w32(kept_bit != 0u);
    if (lane == 0) mask_words[g * 8 + w] = kept_mask;
}

template <int K, int M, int WV, int MAX_OUT>
__global__ void __launch_bounds__(WV * 32) kf_quant_outlier_split_i4(
    const float* x_in_, const u32* mask_words_, const int* n_outliers_, const int* outlier_cols_,
    u32* x4_out_, float* gs256_out_, float* gs32_out_, float* scale_out_, float* x_res_out_, int n_valid) {
    static_assert(K % 256 == 0 && WV >= 1 && WV <= 8);
    alignas(16) __shared__ float lds_max_[WV];
    Lptr<float> lds_max = (Lptr<float>)lds_max_;
    const int b = kf_rfl((int)blockIdx.x);
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    constexpr int G = K / 256;
    Gptr<const float> x_in = kf_glob(x_in_) + (size_t)b * (size_t)K;
    Gptr<const u32> mask_w = kf_glob(mask_words_);
    Gptr<u32> X4 = kf_glob(x4_out_);
    Gptr<float> GS256 = kf_glob(gs256_out_);
    Gptr<float> GS32 = kf_glob(gs32_out_);
    Gptr<float> SC = kf_glob(scale_out_);
    Gptr<float> XRES = kf_glob(x_res_out_);
    const int n_out = n_outliers_ ? kf_rfl(kf_imin(*kf_glob(n_outliers_), MAX_OUT)) : 0;

    if (b >= n_valid) {
        for (int g = w; g < G; g += WV) {
            X4[(size_t)(g * 32 + lane) * (size_t)M + (size_t)b] = 0u;
            if ((lane & 3) == 0 && GS32) GS32[(size_t)(g * 8 + (lane >> 2)) * (size_t)M + (size_t)b] = 0.0f;
            if (lane == 0 && GS256) GS256[(size_t)g * (size_t)M + (size_t)b] = 0.0f;
        }
        for (int u = w * 32 + lane; u < n_out; u += WV * 32) {
            XRES[(size_t)u * (size_t)M + (size_t)b] = 0.0f;
        }
        if (w == 0 && lane == 0) SC[b] = 5.9604645e-8f;
        return;
    }

    float inlier_max = 0.0f;
    float total_max = 0.0f;
    for (int g = w; g < G; g += WV) {
        const int c0 = g * 256 + lane * 8;
        const u32 mw = mask_w ? mask_w[g * 8 + (lane >> 2)] : 0u;
        const u32 m8 = (mw >> ((lane & 3) * 8)) & 255u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float av = fabsf(x_in[c0 + i]);
            total_max = fmaxf(total_max, av);
            if (((m8 >> i) & 1u) == 0u) inlier_max = fmaxf(inlier_max, av);
        }
    }
    inlier_max = kf_wmax32(inlier_max);
    total_max = kf_wmax32(total_max);
    if constexpr (WV > 1) {
        if (lane == 0) lds_max[w] = inlier_max;
        kf_lds_barrier();
        inlier_max = lds_max[0];
#pragma unroll
        for (int i = 1; i < WV; ++i) inlier_max = fmaxf(inlier_max, lds_max[i]);
        kf_lds_barrier();
        if (lane == 0) lds_max[w] = total_max;
        kf_lds_barrier();
        total_max = lds_max[0];
#pragma unroll
        for (int i = 1; i < WV; ++i) total_max = fmaxf(total_max, lds_max[i]);
    }
    const float chosen_max = inlier_max > 1.0e-20f ? inlier_max : total_max;
    const float sc = fmaxf(chosen_max * (1.0f / 7.0f), 5.9604645e-8f);
    const float inv = kf_rcp(sc);

    for (int g = w; g < G; g += WV) {
        const int c0 = g * 256 + lane * 8;
        u32 packed = 0u;
        int s8 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = (int)__builtin_rintf(x_in[c0 + i] * inv);
            q = q > 7 ? 7 : (q < -8 ? -8 : q);
            s8 += q;
            packed |= ((u32)q & 15u) << (4 * i);
        }
        X4[(size_t)(g * 32 + lane) * (size_t)M + (size_t)b] = packed;
        int s32 = s8;
        s32 += kf_xlane<1>(s32);
        s32 += kf_xlane<2>(s32);
        if ((lane & 3) == 0 && GS32) {
            GS32[(size_t)(g * 8 + (lane >> 2)) * (size_t)M + (size_t)b] = (float)s32;
        }
        const int s256 = kf_wsum32i(s8);
        if (lane == 0 && GS256) {
            GS256[(size_t)g * (size_t)M + (size_t)b] = (float)s256;
        }
    }

    if (n_out > 0 && outlier_cols_ && XRES) {
        Gptr<const int> ocols = kf_glob(outlier_cols_);
        for (int u = w * 32 + lane; u < n_out; u += WV * 32) {
            const int c = ocols[u];
            const float xv = x_in[c];
            int q = (int)__builtin_rintf(xv * inv);
            q = q > 7 ? 7 : (q < -8 ? -8 : q);
            XRES[(size_t)u * (size_t)M + (size_t)b] = xv - sc * (float)q;
        }
    }
    if (w == 0 && lane == 0) SC[b] = sc;
}

template <int N_OUT, int M, int P, int WV, int FUSE>
__global__ void __launch_bounds__(WV * 32) KF_WAVES_PER_EU(12, 16) kf_reduce_epilogue(
    const float* part_in_, const float* aux_in_, float* out_, float eps, int n_valid) {
    static_assert(N_OUT % 32 == 0 && P >= 1 && WV >= 1 && WV <= 8);
    constexpr int ROWS_IN = (FUSE == KF_FUSE_SILU_MUL) ? (2 * N_OUT) : N_OUT;
    alignas(16) __shared__ float lds_red_[WV];
    Lptr<float> lds_red = (Lptr<float>)lds_red_;
    const int b = kf_rfl((int)blockIdx.x);
    if (b >= n_valid) return;
    const int tid = (int)threadIdx.x;
    const int w = kf_rfl(tid >> 5);
    const int lane = kf_lane();
    constexpr int NT = WV * 32;
    Gptr<const float> part = kf_glob(part_in_);
    Gptr<const float> aux = kf_glob(aux_in_);
    Gptr<float> out = kf_glob(out_ + (size_t)b * (size_t)N_OUT);

    if constexpr (FUSE == KF_FUSE_RMSNORM) {
        float ss = 0.0f;
        for (int r = tid; r < N_OUT; r += NT) {
            float v = 0.0f;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                v += part[((size_t)p * (size_t)M + (size_t)b) * (size_t)ROWS_IN + (size_t)r];
            }
            ss = fmaf(v, v, ss);
        }
        ss = kf_wsum32(ss);
        if constexpr (WV > 1) {
            if (lane == 0) lds_red[w] = ss;
            kf_lds_barrier();
            ss = lds_red[0];
#pragma unroll
            for (int i = 1; i < WV; ++i) ss += lds_red[i];
        }
        const float norm = kf_rsq(fmaf(ss, 1.0f / (float)N_OUT, eps));
        for (int r = tid; r < N_OUT; r += NT) {
            float v = 0.0f;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                v += part[((size_t)p * (size_t)M + (size_t)b) * (size_t)ROWS_IN + (size_t)r];
            }
            const float g = aux ? aux[r] : 1.0f;
            out[r] = v * norm * g;
        }
    } else {
        for (int r = tid; r < N_OUT; r += NT) {
            float v = 0.0f;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                v += part[((size_t)p * (size_t)M + (size_t)b) * (size_t)ROWS_IN + (size_t)r];
            }
            if constexpr (FUSE == KF_FUSE_SILU_MUL) {
                float u = 0.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    u += part[((size_t)p * (size_t)M + (size_t)b) * (size_t)ROWS_IN + (size_t)(N_OUT + r)];
                }
                v = kf_silu(v) * u;
            } else if constexpr (FUSE == KF_FUSE_RESIDUAL_ADD) {
                if (aux) v += aux[(size_t)b * (size_t)N_OUT + (size_t)r];
            }
            out[r] = v;
        }
    }
}

template <int SIDES, int R, int M>
KF_FI void kf_consume_qat_step(const u32x4 (&w)[SIDES][R], Sptr<u32> xs, int (&acc)[SIDES][R][M]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        u32 x0[M];
        kf_load_svec_u32<M>(xs + (size_t)(j * 2) * (size_t)M, x0);
#pragma unroll
        for (int sd = 0; sd < SIDES; ++sd) {
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const u32 word = j == 0 ? w[sd][rr].x : j == 1 ? w[sd][rr].y : j == 2 ? w[sd][rr].z : w[sd][rr].w;
                const u32 lo = word & 0x0F0F0F0Fu;
#pragma unroll
                for (int b = 0; b < M; ++b) acc[sd][rr][b] = kf_dot4(lo, x0[b], acc[sd][rr][b]);
            }
        }
        if constexpr (M >= 16) KF_PIN();
        u32 x1[M];
        kf_load_svec_u32<M>(xs + (size_t)(j * 2 + 1) * (size_t)M, x1);
#pragma unroll
        for (int sd = 0; sd < SIDES; ++sd) {
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const u32 word = j == 0 ? w[sd][rr].x : j == 1 ? w[sd][rr].y : j == 2 ? w[sd][rr].z : w[sd][rr].w;
                const u32 hi = (word >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (int b = 0; b < M; ++b) acc[sd][rr][b] = kf_dot4(hi, x1[b], acc[sd][rr][b]);
            }
        }
        if constexpr (M >= 16) KF_PIN();
    }
}

template <int N_OUT, int K, int M, int P, int R, int NW, int KU, int VCAP, int FUSE>
__global__ void __launch_bounds__(NW * 32) KF_WAVES_PER_EU(min_waves_for_cap(VCAP), 16) kf_gemv_qat_dot4c(
    const uint4* W_, const u32* so_, const u32* X8_, const float* GS_, const float* x_scale_,
    const float* aux_, float* out_, int n_valid) {
    constexpr bool INTRA_WG = (P > 1 && NW >= P && (NW % P == 0) && FUSE != KF_FUSE_RMSNORM);
    constexpr bool SINGLE_LAUNCH = (P == 1 && FUSE != KF_FUSE_RMSNORM) || INTRA_WG;
    constexpr bool PAIRED_SILU = SINGLE_LAUNCH && (FUSE == KF_FUSE_SILU_MUL);
    constexpr int ROWS_MAT = (FUSE == KF_FUSE_SILU_MUL) ? (2 * N_OUT) : N_OUT;
    constexpr int ROWS_ITER = PAIRED_SILU ? N_OUT : ROWS_MAT;
    constexpr int SIDES = PAIRED_SILU ? 2 : 1;
    constexpr int G = K / 256;
    constexpr int TILES = ROWS_ITER / (32 * R);
    constexpr int TEAMS = INTRA_WG ? (NW / P) : 1;
    static_assert(N_OUT % (32 * R) == 0 && K % 256 == 0 && G % P == 0 && (8 % KU == 0));

    alignas(16) __shared__ float lds_qat_[INTRA_WG ? (NW * M * 32) : 1];
    Lptr<float> lds_qat = (Lptr<float>)lds_qat_;

    const int lane = kf_lane();
    const int wv = kf_rfl((int)(threadIdx.x >> 5));
    int rb0 = 0;
    int p = 0;
    bool active = true;
    if constexpr (INTRA_WG) {
        const int team = wv / P;
        p = wv % P;
        const int tile_idx = (int)blockIdx.x * TEAMS + team;
        active = tile_idx < TILES;
        rb0 = (active ? tile_idx : 0) * R;
    } else {
        const int job = kf_rfl((int)(blockIdx.x * (u32)NW + (u32)wv));
        if (job >= TILES * P) return;
        rb0 = (job % TILES) * R;
        p = job / TILES;
    }

    const int g0 = kf_rfl((p * G) / P);
    const int g1 = kf_rfl(((p + 1) * G) / P);

    Gptr<const u32x4> W = (Gptr<const u32x4>)kf_glob(W_);
    Gptr<const u32> so_u32 = kf_glob(so_);
    Sptr<u32> X8 = kf_scal(X8_);
    Sptr<float> GS = kf_scal(GS_);
    Sptr<float> x_sc = kf_scal(x_scale_);
    Gptr<const float> aux = kf_glob(aux_);
    Gptr<float> out = kf_glob(out_);

    float y[SIDES][R][M];
#pragma unroll
    for (int sd = 0; sd < SIDES; ++sd)
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
#pragma unroll
            for (int b = 0; b < M; ++b) y[sd][rr][b] = 0.0f;

    if (active) {
#pragma nounroll
        for (int g = g0; g < g1; ++g) {
            int acc[SIDES][R][M];
            u32 packed_so[SIDES][R];
#pragma unroll
            for (int sd = 0; sd < SIDES; ++sd) {
                const int side_blk = (sd * N_OUT) >> 5;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    packed_so[sd][rr] = so_u32[((size_t)(side_blk + rb0 + rr) * (size_t)G + (size_t)g) * 32u + (size_t)lane];
#pragma unroll
                    for (int b = 0; b < M; ++b) acc[sd][rr][b] = 0;
                }
            }

            if constexpr (KU >= 2) {
                u32x4 wa[SIDES][R];
#pragma unroll
                for (int sd = 0; sd < SIDES; ++sd) {
                    const int side_off = sd * N_OUT;
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        wa[sd][rr] = W[(size_t)(g * 8) * (size_t)ROWS_MAT + (size_t)(side_off + (rb0 + rr) * 32 + lane)];
                    }
                }
                KF_PIN();
#pragma nounroll
                for (int s = 0; s < 6; s += 2) {
                    u32x4 wb[SIDES][R];
#pragma unroll
                    for (int sd = 0; sd < SIDES; ++sd) {
                        const int side_off = sd * N_OUT;
#pragma unroll
                        for (int rr = 0; rr < R; ++rr) {
                            wb[sd][rr] = W[(size_t)(g * 8 + s + 1) * (size_t)ROWS_MAT + (size_t)(side_off + (rb0 + rr) * 32 + lane)];
                        }
                    }
                    KF_PIN();
                    kf_consume_qat_step<SIDES, R, M>(wa, X8 + (size_t)(g * 8 + s) * 8u * (size_t)M, acc);
#pragma unroll
                    for (int sd = 0; sd < SIDES; ++sd) {
                        const int side_off = sd * N_OUT;
#pragma unroll
                        for (int rr = 0; rr < R; ++rr) {
                            wa[sd][rr] = W[(size_t)(g * 8 + s + 2) * (size_t)ROWS_MAT + (size_t)(side_off + (rb0 + rr) * 32 + lane)];
                        }
                    }
                    KF_PIN();
                    kf_consume_qat_step<SIDES, R, M>(wb, X8 + (size_t)(g * 8 + s + 1) * 8u * (size_t)M, acc);
                }
                u32x4 wb[SIDES][R];
#pragma unroll
                for (int sd = 0; sd < SIDES; ++sd) {
                    const int side_off = sd * N_OUT;
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        wb[sd][rr] = W[(size_t)(g * 8 + 7) * (size_t)ROWS_MAT + (size_t)(side_off + (rb0 + rr) * 32 + lane)];
                    }
                }
                KF_PIN();
                kf_consume_qat_step<SIDES, R, M>(wa, X8 + (size_t)(g * 8 + 6) * 8u * (size_t)M, acc);
                kf_consume_qat_step<SIDES, R, M>(wb, X8 + (size_t)(g * 8 + 7) * 8u * (size_t)M, acc);
            } else {
#pragma nounroll
                for (int s = 0; s < 8; ++s) {
                    u32x4 wa[SIDES][R];
#pragma unroll
                    for (int sd = 0; sd < SIDES; ++sd) {
                        const int side_off = sd * N_OUT;
#pragma unroll
                        for (int rr = 0; rr < R; ++rr) {
                            wa[sd][rr] = W[(size_t)(g * 8 + s) * (size_t)ROWS_MAT + (size_t)(side_off + (rb0 + rr) * 32 + lane)];
                        }
                    }
                    kf_consume_qat_step<SIDES, R, M>(wa, X8 + (size_t)(g * 8 + s) * 8u * (size_t)M, acc);
                }
            }

            KF_PIN();
            float gs[M];
            kf_load_svec_f32<M>(GS + (size_t)g * (size_t)M, gs);
#pragma unroll
            for (int sd = 0; sd < SIDES; ++sd) {
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const KF_SO e = __builtin_bit_cast(KF_SO, packed_so[sd][rr]);
                    const float sc = (float)e.s;
                    const float of = (float)e.o;
#pragma unroll
                    for (int b = 0; b < M; ++b) {
                        y[sd][rr][b] = fmaf(sc, fmaf(of, gs[b], (float)acc[sd][rr][b]), y[sd][rr][b]);
                    }
                }
            }
        }
    }

    KF_PIN();
    float sc_tok[M];
    kf_load_svec_f32<M>(x_sc, sc_tok);

    if constexpr (INTRA_WG) {
        const int team = wv / P;
        constexpr int B_PER_W = (M + P - 1) / P;
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            float gate_keep[B_PER_W > 0 ? B_PER_W : 1];
#pragma unroll
            for (int sd = 0; sd < SIDES; ++sd) {
                if (active) {
#pragma unroll
                    for (int b = 0; b < M; ++b) {
                        lds_qat[((team * P + p) * M + b) * 32 + lane] = y[sd][rr][b];
                    }
                }
                kf_lds_barrier();
                if (active) {
                    const int row = (rb0 + rr) * 32 + lane;
                    int idx = 0;
                    for (int b = p; b < M; b += P, ++idx) {
                        float sum = lds_qat[((team * P + 0) * M + b) * 32 + lane];
#pragma unroll
                        for (int j = 1; j < P; ++j) sum += lds_qat[((team * P + j) * M + b) * 32 + lane];
                        sum *= sc_tok[b];
                        if constexpr (PAIRED_SILU) {
                            if (sd == 0) {
                                gate_keep[idx] = sum;
                            } else if (b < n_valid) {
                                out[(size_t)b * (size_t)N_OUT + (size_t)row] = kf_silu(gate_keep[idx]) * sum;
                            }
                        } else if (b < n_valid) {
                            if constexpr (FUSE == KF_FUSE_RESIDUAL_ADD) {
                                if (aux) sum += aux[(size_t)b * (size_t)N_OUT + (size_t)row];
                            }
                            out[(size_t)b * (size_t)N_OUT + (size_t)row] = sum;
                        }
                    }
                }
                if (sd + 1 < SIDES || rr + 1 < R) kf_lds_barrier();
            }
        }
    } else {
        (void)lds_qat;
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const int row = (rb0 + rr) * 32 + lane;
#pragma unroll
            for (int b = 0; b < M; ++b) {
                if (b < n_valid) {
                    if constexpr (P == 1 && FUSE != KF_FUSE_RMSNORM) {
                        float val = y[0][rr][b] * sc_tok[b];
                        if constexpr (PAIRED_SILU) {
                            const float up_val = y[1][rr][b] * sc_tok[b];
                            val = kf_silu(val) * up_val;
                        } else if constexpr (FUSE == KF_FUSE_RESIDUAL_ADD) {
                            if (aux) val += aux[(size_t)b * (size_t)N_OUT + (size_t)row];
                        }
                        out[(size_t)b * (size_t)N_OUT + (size_t)row] = val;
                    } else {
                        out[((size_t)p * (size_t)M + (size_t)b) * (size_t)ROWS_MAT + (size_t)row] = y[0][rr][b] * sc_tok[b];
                    }
                }
            }
        }
    }
}

template <int FMT, int M>
struct KfSidewaysAct {
    u32x4 xa[M];
    u32x4 xb[M];
    float da[M];
    float db[M];
    float sa[M];
    float sb[M];
};

template <int FMT, int M>
KF_FI void kf_load_sideways_act(Gptr<const KF_Q81> Xq, int nb, int sb_idx, int sub, int n_valid, KfSidewaysAct<FMT, M>& act) {
#pragma unroll
    for (int b = 0; b < M; ++b) {
        if (b < n_valid) {
            Gptr<const KF_Q81> base = Xq + (size_t)b * (size_t)nb + (size_t)(sb_idx * 8);
            if constexpr (FMT == KF_Q4_K || FMT == KF_Q5_K) {
                const int ba = 2 * (sub >> 1);
                const int bb = ba + 1;
                const int h16 = sub & 1;
                Gptr<const KF_Q81> pa = base + ba;
                Gptr<const KF_Q81> pb = base + bb;
                act.xa[b] = *(Gptr<const u32x4>)(&pa->q[h16 * 4]);
                act.xb[b] = *(Gptr<const u32x4>)(&pb->q[h16 * 4]);
                act.da[b] = pa->d;
                act.db[b] = pb->d;
                act.sa[b] = h16 ? pa->s1 : pa->s0;
                act.sb[b] = h16 ? pb->s1 : pb->s0;
            } else if constexpr (FMT == KF_Q6_K) {
                const int half_id = sub >> 2;
                const int odd_sub = (sub >> 1) & 1;
                const int h16 = sub & 1;
                const int ba = 4 * half_id + odd_sub;
                const int bb = ba + 2;
                Gptr<const KF_Q81> pa = base + ba;
                Gptr<const KF_Q81> pb = base + bb;
                act.xa[b] = *(Gptr<const u32x4>)(&pa->q[h16 * 4]);
                act.xb[b] = *(Gptr<const u32x4>)(&pb->q[h16 * 4]);
                act.da[b] = pa->d;
                act.db[b] = pb->d;
                act.sa[b] = h16 ? pa->s1 : pa->s0;
                act.sb[b] = h16 ? pb->s1 : pb->s0;
            } else {
                Gptr<const KF_Q81> p0 = base + sub;
                act.xa[b] = *(Gptr<const u32x4>)(&p0->q[0]);
                act.xb[b] = *(Gptr<const u32x4>)(&p0->q[4]);
                act.da[b] = p0->d;
                act.db[b] = 0.0f;
                act.sa[b] = p0->s_all;
                act.sb[b] = 0.0f;
            }
        } else {
            act.xa[b] = u32x4{0u, 0u, 0u, 0u};
            act.xb[b] = u32x4{0u, 0u, 0u, 0u};
            act.da[b] = 0.0f;
            act.db[b] = 0.0f;
            act.sa[b] = 0.0f;
            act.sb[b] = 0.0f;
        }
    }
}

template <int FMT, int M>
KF_FI void kf_sideways_sb_dot(Gptr<const u8> sb_ptr, int sub, const KfSidewaysAct<FMT, M>& act, float (&out_m)[M]) {
    if constexpr (FMT == KF_Q8_0) {
        Gptr<const u8> blk = sb_ptr + (size_t)sub * 34u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const u32x4 wa = kf_load_u32x4_a2(blk, 2u);
        const u32x4 wb = kf_load_u32x4_a2(blk, 18u);
#pragma unroll
        for (int b = 0; b < M; ++b) {
            int s = kf_dot16(wa, act.xa[b], 0);
            s = kf_dot16(wb, act.xb[b], s);
            out_m[b] = (float)s * (d * act.da[b]);
        }
    } else if constexpr (FMT == KF_Q4_0) {
        Gptr<const u8> blk = sb_ptr + (size_t)sub * 18u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const u32x4 raw = kf_load_u32x4_a2(blk, 2u);
        const u32x4 wa = u32x4{raw.x & 0x0F0F0F0Fu, raw.y & 0x0F0F0F0Fu, raw.z & 0x0F0F0F0Fu, raw.w & 0x0F0F0F0Fu};
        const u32x4 wb = u32x4{(raw.x >> 4) & 0x0F0F0F0Fu, (raw.y >> 4) & 0x0F0F0F0Fu, (raw.z >> 4) & 0x0F0F0F0Fu, (raw.w >> 4) & 0x0F0F0F0Fu};
#pragma unroll
        for (int b = 0; b < M; ++b) {
            int s = kf_dot16(wa, act.xa[b], 0);
            s = kf_dot16(wb, act.xb[b], s);
            out_m[b] = d * fmaf((float)s, act.da[b], -8.0f * act.sa[b]);
        }
    } else if constexpr (FMT == KF_IQ4_XS) {
        const u32x2 hdr = *(Gptr<const u32x2>)sb_ptr;
        const float d = kf_half_to_f32(hdr.x & 0xFFFFu);
        const int ls = (int)(((hdr.y >> (4 * sub)) & 15u) | (((hdr.x >> (16 + 2 * sub)) & 3u) << 4)) - 32;
        const float sc = d * (float)ls;
        const u32x4 raw = *(Gptr<const u32x4>)(sb_ptr + 8u + (size_t)sub * 16u);
        const u32x4 wa = u32x4{
            kf_iq4_lut4(raw.x & 0x0F0F0F0Fu),
            kf_iq4_lut4(raw.y & 0x0F0F0F0Fu),
            kf_iq4_lut4(raw.z & 0x0F0F0F0Fu),
            kf_iq4_lut4(raw.w & 0x0F0F0F0Fu)
        };
        const u32x4 wb = u32x4{
            kf_iq4_lut4((raw.x >> 4) & 0x0F0F0F0Fu),
            kf_iq4_lut4((raw.y >> 4) & 0x0F0F0F0Fu),
            kf_iq4_lut4((raw.z >> 4) & 0x0F0F0F0Fu),
            kf_iq4_lut4((raw.w >> 4) & 0x0F0F0F0Fu)
        };
#pragma unroll
        for (int b = 0; b < M; ++b) {
            int s = kf_dot16(wa, act.xa[b], 0);
            s = kf_dot16(wb, act.xb[b], s);
            out_m[b] = (float)s * (sc * act.da[b]);
        }
    } else if constexpr (FMT == KF_Q4_K || FMT == KF_Q5_K) {
        const u32x4 h = *(Gptr<const u32x4>)sb_ptr;
        const float d = kf_half_to_f32(h.x & 0xFFFFu);
        const float dm = kf_half_to_f32(h.x >> 16);
        const int pair = sub >> 1;
        int sca = 0, mna = 0, scb = 0, mnb = 0;
        kf_q4k_hdr_pair(h, pair, sca, mna, scb, mnb);
        constexpr size_t qs_off = (FMT == KF_Q5_K) ? 48u : 16u;
        const u32x4 raw = *(Gptr<const u32x4>)(sb_ptr + qs_off + (size_t)sub * 16u);
        u32x4 wa = u32x4{raw.x & 0x0F0F0F0Fu, raw.y & 0x0F0F0F0Fu, raw.z & 0x0F0F0F0Fu, raw.w & 0x0F0F0F0Fu};
        u32x4 wb = u32x4{(raw.x >> 4) & 0x0F0F0F0Fu, (raw.y >> 4) & 0x0F0F0F0Fu, (raw.z >> 4) & 0x0F0F0F0Fu, (raw.w >> 4) & 0x0F0F0F0Fu};
        if constexpr (FMT == KF_Q5_K) {
            const u32x4 qh = *(Gptr<const u32x4>)(sb_ptr + 16u + (size_t)(sub & 1) * 16u);
            const u32 sha = (u32)(2 * pair);
            const u32 shb = sha + 1u;
            wa.x |= ((qh.x >> sha) & 0x01010101u) << 4;
            wa.y |= ((qh.y >> sha) & 0x01010101u) << 4;
            wa.z |= ((qh.z >> sha) & 0x01010101u) << 4;
            wa.w |= ((qh.w >> sha) & 0x01010101u) << 4;
            wb.x |= ((qh.x >> shb) & 0x01010101u) << 4;
            wb.y |= ((qh.y >> shb) & 0x01010101u) << 4;
            wb.z |= ((qh.z >> shb) & 0x01010101u) << 4;
            wb.w |= ((qh.w >> shb) & 0x01010101u) << 4;
        }
        const float fa = d * (float)sca;
        const float fb = d * (float)scb;
        const float ga = -dm * (float)mna;
        const float gb = -dm * (float)mnb;
#pragma unroll
        for (int b = 0; b < M; ++b) {
            const int sa_i = kf_dot16(wa, act.xa[b], 0);
            const int sb_i = kf_dot16(wb, act.xb[b], 0);
            float t = fmaf((float)sa_i, fa * act.da[b], ga * act.sa[b]);
            t = fmaf((float)sb_i, fb * act.db[b], t);
            out_m[b] = fmaf(gb, act.sb[b], t);
        }
    } else if constexpr (FMT == KF_Q6_K) {
        const int half_id = sub >> 2;
        const int odd_sub = (sub >> 1) & 1;
        const int h16 = sub & 1;
        const int ba = 4 * half_id + odd_sub;
        const int bb = ba + 2;
        const u32x4 ql = kf_load_u32x4_a2(sb_ptr, (size_t)sub * 16u);
        const u32x4 qh = kf_load_u32x4_a2(sb_ptr, 128u + (size_t)(half_id * 32 + h16 * 16));
        const u32x4 sc16 = kf_load_u32x4_a2(sb_ptr, 192u);
        const float d = kf_half_to_f32(kf_u16(sb_ptr, 208u));
        const int sca = kf_extract_i8(sc16, ba * 2 + h16);
        const int scb = kf_extract_i8(sc16, bb * 2 + h16);
        const u32 sha = (u32)(2 * odd_sub);
        const u32 shb = sha + 4u;
        const u32x4 wa = u32x4{
            (ql.x & 0x0F0F0F0Fu) | (((qh.x >> sha) & 0x03030303u) << 4),
            (ql.y & 0x0F0F0F0Fu) | (((qh.y >> sha) & 0x03030303u) << 4),
            (ql.z & 0x0F0F0F0Fu) | (((qh.z >> sha) & 0x03030303u) << 4),
            (ql.w & 0x0F0F0F0Fu) | (((qh.w >> sha) & 0x03030303u) << 4)
        };
        const u32x4 wb = u32x4{
            ((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> shb) & 0x03030303u) << 4),
            ((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> shb) & 0x03030303u) << 4),
            ((ql.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> shb) & 0x03030303u) << 4),
            ((ql.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> shb) & 0x03030303u) << 4)
        };
        const float fa = d * (float)sca;
        const float fb = d * (float)scb;
#pragma unroll
        for (int b = 0; b < M; ++b) {
            const int sa_i = kf_dot16(wa, act.xa[b], 0);
            const int sb_i = kf_dot16(wb, act.xb[b], 0);
            out_m[b] = fa * fmaf((float)sa_i, act.da[b], -32.0f * act.sa[b]) +
                       fb * fmaf((float)sb_i, act.db[b], -32.0f * act.sb[b]);
        }
    }
}

template <int FMT, int N_OUT, int K, int M, int TH, int KS, int NW, int KU, int VCAP, int FUSE>
__global__ void __launch_bounds__(NW * 32) KF_WAVES_PER_EU(min_waves_for_cap(VCAP), 16) kf_gemv_blk_dot4c(
    const u8* W_, const u32* Xq_, const float* aux_, float* out_, int n_valid) {
    constexpr int G = K / 256;
    static_assert(K % 256 == 0 && (TH == 2 || TH == 4 || TH == 8) && KS >= 1 && G % KS == 0 && NW % KS == 0 && KU >= 1);
    constexpr bool INREG_SILU = (FUSE == KF_FUSE_SILU_MUL);
    constexpr int SIDES = INREG_SILU ? 2 : 1;
    constexpr int ROWS_MAT = INREG_SILU ? (2 * N_OUT) : N_OUT;
    constexpr int TEAMS_PER_WG = NW / KS;
    constexpr int NB = K / 32;
    constexpr int G_PER_KS = G / KS;
    constexpr int SB_W = (G_PER_KS % 4 == 0) ? 4 : ((G_PER_KS % 2 == 0) ? 2 : 1);
    constexpr int NSLAB_W = G_PER_KS / SB_W;
    constexpr int LANES_ROW = SB_W * 8;
    constexpr int PAR_ROWS = 32 / LANES_ROW;
    constexpr int EFF_PAR = (TH < PAR_ROWS) ? TH : PAR_ROWS;
    constexpr int U_SUB = TH / EFF_PAR;
    constexpr int TILE_R = TH * KU;
    constexpr int BM = (U_SUB * M <= LANES_ROW) ? M : (LANES_ROW / U_SUB);
    constexpr int NV = kf_pow2_ge(U_SUB * BM);
    constexpr size_t ROW_B = kf_row_bytes<FMT>(K);
    constexpr size_t SB_B = ROW_B / (size_t)G;
    static_assert(TH % EFF_PAR == 0 && BM >= 1 && NV <= LANES_ROW);

    alignas(16) __shared__ float lds_blk_[NW * SIDES * M * TILE_R];
    Lptr<float> lds_blk = (Lptr<float>)lds_blk_;

    const int wv = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    const int team_in_wg = wv / KS;
    const int ks_id = wv % KS;
    const int row_tile0 = ((int)blockIdx.x * TEAMS_PER_WG + team_in_wg) * TILE_R;
    const bool team_active = row_tile0 < N_OUT;
    if constexpr (KS == 1) {
        if (!team_active) return;
    }

    const int sub = lane & 7;
    const int sb_local = (lane >> 3) % SB_W;
    const int grp_id = lane / LANES_ROW;
    const int l_sub = lane % LANES_ROW;

    Gptr<const u8> W = kf_glob(W_);
    Gptr<const KF_Q81> Xq = (Gptr<const KF_Q81>)kf_glob(Xq_);
    Gptr<const float> aux = kf_glob(aux_);
    Gptr<float> out = kf_glob(out_);

    if (team_active) {
#pragma nounroll
        for (int sl = 0; sl < NSLAB_W; ++sl) {
            const int sb_idx = ks_id * G_PER_KS + sl * SB_W + sb_local;
            KfSidewaysAct<FMT, M> act;
            kf_load_sideways_act<FMT, M>(Xq, NB, sb_idx, sub, n_valid, act);

#pragma nounroll
            for (int st = 0; st < KU; ++st) {
                const int row0 = row_tile0 + st * TH;
#pragma unroll
                for (int sd = 0; sd < SIDES; ++sd) {
                    const int side_base = sd * N_OUT;
                    float rdot[U_SUB][M];
                    if constexpr ((FMT == KF_Q6_K || FMT == KF_Q5_K || FMT == KF_Q8_0) && U_SUB >= 4) {
#pragma nounroll
                        for (int u = 0; u < U_SUB; ++u) {
                            const int r_in_th = (grp_id < EFF_PAR ? grp_id : 0) * U_SUB + u;
                            const int r_clamp = kf_imin(row0 + r_in_th, N_OUT - 1);
                            Gptr<const u8> sb_ptr = W + (size_t)(side_base + r_clamp) * ROW_B + (size_t)sb_idx * SB_B;
                            kf_sideways_sb_dot<FMT, M>(sb_ptr, sub, act, rdot[u]);
                        }
                    } else {
#pragma unroll
                        for (int u = 0; u < U_SUB; ++u) {
                            const int r_in_th = (grp_id < EFF_PAR ? grp_id : 0) * U_SUB + u;
                            const int r_clamp = kf_imin(row0 + r_in_th, N_OUT - 1);
                            Gptr<const u8> sb_ptr = W + (size_t)(side_base + r_clamp) * ROW_B + (size_t)sb_idx * SB_B;
                            kf_sideways_sb_dot<FMT, M>(sb_ptr, sub, act, rdot[u]);
                        }
                    }

#pragma unroll
                    for (int b0 = 0; b0 < M; b0 += BM) {
                        float v[NV];
#pragma unroll
                        for (int i = 0; i < NV; ++i) v[i] = 0.0f;
#pragma unroll
                        for (int u = 0; u < U_SUB; ++u) {
#pragma unroll
                            for (int bi = 0; bi < BM; ++bi) {
                                if (b0 + bi < M) v[u * BM + bi] = rdot[u][b0 + bi];
                            }
                        }
                        float red = 0.0f;
                        if constexpr (SB_W == 4) red = kf_many_sums<NV>(v, lane);
                        else if constexpr (SB_W == 2) red = kf_many_sums16<NV>(v, lane);
                        else red = kf_many_sums8<NV>(v, lane);

                        if (grp_id < EFF_PAR && l_sub < U_SUB * BM) {
                            const int u_out = l_sub / BM;
                            const int bi_out = l_sub % BM;
                            if (b0 + bi_out < M) {
                                const int r_tile = st * TH + grp_id * U_SUB + u_out;
                                const int lds_idx = ((wv * SIDES + sd) * M + (b0 + bi_out)) * TILE_R + r_tile;
                                if (sl == 0) lds_blk[lds_idx] = red;
                                else lds_blk[lds_idx] += red;
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (KS > 1) {
        kf_lds_barrier();
        if (ks_id != 0 || !team_active) return;
        for (int r_off = lane; r_off < TILE_R; r_off += 32) {
            const int row = row_tile0 + r_off;
            if (row < N_OUT) {
#pragma unroll
                for (int b = 0; b < M; ++b) {
                    if (b < n_valid) {
                        float g_sum = 0.0f;
                        float u_sum = 0.0f;
#pragma unroll
                        for (int k = 0; k < KS; ++k) {
                            const int w_src = team_in_wg * KS + k;
                            g_sum += lds_blk[((w_src * SIDES + 0) * M + b) * TILE_R + r_off];
                            if constexpr (INREG_SILU) u_sum += lds_blk[((w_src * SIDES + 1) * M + b) * TILE_R + r_off];
                        }
                        if constexpr (INREG_SILU) g_sum = kf_silu(g_sum) * u_sum;
                        else if constexpr (FUSE == KF_FUSE_RESIDUAL_ADD) {
                            if (aux) g_sum += aux[(size_t)b * (size_t)N_OUT + (size_t)row];
                        }
                        if constexpr (FUSE == KF_FUSE_RMSNORM) {
                            out[(size_t)b * (size_t)ROWS_MAT + (size_t)row] = g_sum;
                        } else {
                            out[(size_t)b * (size_t)N_OUT + (size_t)row] = g_sum;
                        }
                    }
                }
            }
        }
    } else {
        kf_wave_lds_fence();
        for (int r_off = lane; r_off < TILE_R; r_off += 32) {
            const int row = row_tile0 + r_off;
            if (row < N_OUT) {
#pragma unroll
                for (int b = 0; b < M; ++b) {
                    if (b < n_valid) {
                        float val = lds_blk[((wv * SIDES + 0) * M + b) * TILE_R + r_off];
                        if constexpr (INREG_SILU) {
                            const float u_val = lds_blk[((wv * SIDES + 1) * M + b) * TILE_R + r_off];
                            val = kf_silu(val) * u_val;
                        } else if constexpr (FUSE == KF_FUSE_RESIDUAL_ADD) {
                            if (aux) val += aux[(size_t)b * (size_t)N_OUT + (size_t)row];
                        }
                        if constexpr (FUSE == KF_FUSE_RMSNORM) {
                            out[(size_t)b * (size_t)ROWS_MAT + (size_t)row] = val;
                        } else {
                            out[(size_t)b * (size_t)N_OUT + (size_t)row] = val;
                        }
                    }
                }
            }
        }
    }
}

template <int FMT>
KF_FI void kf_load_tile_s4_cell(
    Gptr<const u8> W_raw, int rows_mat, int K, int row, int sub_s,
    u32x4& w_s4, f32x2& sc_of) {
    if constexpr (FMT == KF_INT4_QAT) {
        const Gptr<const u32x4> Wq = (Gptr<const u32x4>)W_raw;
        const u32x4 v = Wq[(size_t)sub_s * (size_t)rows_mat + (size_t)row];
        w_s4 = u32x4{v.x ^ 0x88888888u, v.y ^ 0x88888888u, v.z ^ 0x88888888u, v.w ^ 0x88888888u};
        sc_of = f32x2{1.0f, 0.0f};
    } else if constexpr (FMT == KF_Q4_0) {
        const Gptr<const u8> blk = W_raw + ((size_t)row * (size_t)(K >> 5) + (size_t)sub_s) * 18u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const u32x4 q = kf_load_u32x4_a2(blk, 2u);
        w_s4 = u32x4{
            kf_pack_lo_nibs_s4(q.x, q.y),
            kf_pack_lo_nibs_s4(q.z, q.w),
            kf_pack_lo_nibs_s4(q.x >> 4, q.y >> 4),
            kf_pack_lo_nibs_s4(q.z >> 4, q.w >> 4)
        };
        sc_of = f32x2{d, 0.0f};
    } else if constexpr (FMT == KF_Q4_K) {
        const int sb = sub_s >> 3;
        const int j = sub_s & 7;
        const Gptr<const u8> blk = W_raw + ((size_t)row * (size_t)(K >> 8) + (size_t)sb) * 144u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const float dmin = kf_half_to_f32(kf_u16(blk, 2));
        int sc = 0, mn = 0;
        kf_q4k_scale_min(blk + 4, j, sc, mn);
        const Gptr<const u32x4> qs4 = (Gptr<const u32x4>)(blk + 16u + (size_t)(j >> 1) * 32u);
        const u32x4 qa = qs4[0];
        const u32x4 qb = qs4[1];
        const u32 sh = (u32)(4 * (j & 1));
        w_s4 = u32x4{
            kf_pack_lo_nibs_s4(qa.x >> sh, qa.y >> sh),
            kf_pack_lo_nibs_s4(qa.z >> sh, qa.w >> sh),
            kf_pack_lo_nibs_s4(qb.x >> sh, qb.y >> sh),
            kf_pack_lo_nibs_s4(qb.z >> sh, qb.w >> sh)
        };
        const float dsc = d * (float)sc;
        sc_of = f32x2{dsc, 8.0f * dsc - dmin * (float)mn};
    }
}

template <int FMT, int N_OUT, int K, int M, int TN, int TM, int NW, int BKS, int P, int VCAP, int FUSE>
__global__ void __launch_bounds__(NW * 32) KF_WAVES_PER_EU(min_waves_for_cap(VCAP), 16) kf_gemm_dot8_outlier_split(
    const u8* W_raw_, const u32* so_raw_, const u32* X4_, const float* GS_, const float* x_scale_,
    const int* n_outliers_, const int* outlier_cols_, const float* x_res_,
    const float* aux_, float* out_, int n_valid) {
    static_assert((FMT == KF_INT4_QAT || FMT == KF_Q4_0 || FMT == KF_Q4_K) && K % 256 == 0);
    constexpr bool INREG_SILU = (P == 1 && FUSE == KF_FUSE_SILU_MUL);
    static_assert(!INREG_SILU || (TN >= 2 && TN % 2 == 0));
    constexpr int ROWS_MAT = (FUSE == KF_FUSE_SILU_MUL) ? (2 * N_OUT) : N_OUT;
    constexpr int BN = 32 * TN;
    constexpr int BT = NW * TM;
    constexpr int NT = NW * 32;
    constexpr int G = K / 256;
    constexpr int NSG = 8 / BKS;
    constexpr int WPT = (BN * BKS + NT - 1) / NT;
    constexpr int NTT = M / BT;
    constexpr int NRT = INREG_SILU ? (N_OUT / (16 * TN)) : (ROWS_MAT / BN);
    static_assert(M % BT == 0 && 8 % BKS == 0 && ((BN * BKS) % NT == 0 || NT % (BN * BKS) == 0) && G % P == 0 && WPT >= 1);

    alignas(16) __shared__ u32 lds_w_[NW > 1 ? 2 : 1][NW > 1 ? (BKS * 4 * BN) : 1];
    alignas(16) __shared__ float lds_sc_[(NW > 1 && FMT != KF_INT4_QAT) ? 2 : 1][(NW > 1 && FMT != KF_INT4_QAT) ? (BKS * 2 * BN) : 1];
    Lptr<u32> lw0 = (Lptr<u32>)lds_w_[0];
    Lptr<u32> lw1 = (Lptr<u32>)lds_w_[NW > 1 ? 1 : 0];
    Lptr<float> ls0 = (Lptr<float>)lds_sc_[0];
    Lptr<float> ls1 = (Lptr<float>)lds_sc_[(NW > 1 && FMT != KF_INT4_QAT) ? 1 : 0];

    const int tid = (int)threadIdx.x;
    const int lane = kf_lane();
    const int wv = kf_rfl(tid >> 5);
    const int bid = kf_rfl((int)blockIdx.x);
    if (bid >= NTT * NRT * P) return;
    const int tt = kf_rfl(bid % NTT);
    const int rt = kf_rfl((bid / NTT) % NRT);
    const int p = kf_rfl(bid / (NTT * NRT));
    const int tw = kf_rfl(tt * BT + wv * TM);
    const int n0 = kf_rfl(INREG_SILU ? (rt * (BN / 2)) : (rt * BN));
    const int g0 = kf_rfl((p * G) / P);
    const int g1 = kf_rfl(((p + 1) * G) / P);

    Gptr<const u8> W_raw = kf_glob(W_raw_);
    Gptr<const u32> so_u32 = kf_glob(so_raw_);
    Sptr<u32> X4 = kf_scal(X4_);
    Sptr<float> GS = kf_scal(GS_);
    Sptr<float> x_sc = kf_scal(x_scale_);
    Gptr<const float> aux = kf_glob(aux_);
    Gptr<float> out = kf_glob(out_);

    const auto phys_row = [&](int local_r) __attribute__((always_inline)) -> int {
        if constexpr (INREG_SILU) {
            return (local_r < (BN / 2)) ? (n0 + local_r) : (N_OUT + n0 + local_r - (BN / 2));
        } else {
            return n0 + local_r;
        }
    };

    float y[TN][TM];
    int acc[TN][TM];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            y[j][i] = 0.0f;
            acc[j][i] = 0;
        }
    }

    if constexpr (NW == 1) {
#pragma nounroll
        for (int g = g0; g < g1; ++g) {
            KF_SO sq[TN];
            if constexpr (FMT == KF_INT4_QAT) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int pr = phys_row(32 * j + lane);
                    sq[j] = __builtin_bit_cast(KF_SO, so_u32[((size_t)(pr >> 5) * (size_t)G + (size_t)g) * 32u + (size_t)lane]);
                }
            }
#pragma nounroll
            for (int sb = 0; sb < 8; ++sb) {
                u32x4 wq[TN];
                f32x2 sf[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    kf_load_tile_s4_cell<FMT>(W_raw, ROWS_MAT, K, phys_row(32 * j + lane), g * 8 + sb, wq[j], sf[j]);
                }
                Sptr<u32> Xsb = X4 + (size_t)((g * 8 + sb) * 4) * (size_t)M + (size_t)tw;
                if constexpr (TM >= 16) {
#pragma nounroll
                    for (int d = 0; d < 4; ++d) {
                        u32 xv[TM];
                        kf_load_svec_u32<TM>(Xsb + (size_t)d * (size_t)M, xv);
#pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            const u32 wd = (d == 0 ? wq[j].x : d == 1 ? wq[j].y : d == 2 ? wq[j].z : wq[j].w);
#pragma unroll
                            for (int i = 0; i < TM; ++i) acc[j][i] = kf_dot8(wd, xv[i], acc[j][i]);
                        }
                    }
                } else {
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        u32 xv[TM];
                        kf_load_svec_u32<TM>(Xsb + (size_t)d * (size_t)M, xv);
#pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            const u32 wd = (d == 0 ? wq[j].x : d == 1 ? wq[j].y : d == 2 ? wq[j].z : wq[j].w);
#pragma unroll
                            for (int i = 0; i < TM; ++i) acc[j][i] = kf_dot8(wd, xv[i], acc[j][i]);
                        }
                    }
                }
                if constexpr (FMT != KF_INT4_QAT) {
                    KF_PIN();
                    float gs32[TM];
                    kf_load_svec_f32<TM>(GS + (size_t)(g * 8 + sb) * (size_t)M + (size_t)tw, gs32);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            if constexpr (FMT == KF_Q4_0) {
                                y[j][i] = fmaf(sf[j].x, (float)acc[j][i], y[j][i]);
                            } else {
                                y[j][i] = fmaf(sf[j].x, (float)acc[j][i], fmaf(sf[j].y, gs32[i], y[j][i]));
                            }
                            acc[j][i] = 0;
                        }
                    }
                }
            }
            if constexpr (FMT == KF_INT4_QAT) {
                KF_PIN();
                float gs256[TM];
                kf_load_svec_f32<TM>(GS + (size_t)g * (size_t)M + (size_t)tw, gs256);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const float sc = (float)sq[j].s;
                    const float of8 = (float)sq[j].o + 8.0f;
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        y[j][i] = fmaf(sc, fmaf(of8, gs256[i], (float)acc[j][i]), y[j][i]);
                        acc[j][i] = 0;
                    }
                }
            }
        }
    } else {
        u32x4 rw[WPT];
        f32x2 rsc[WPT];
        const auto gload = [&](int sub_base) __attribute__((always_inline)) {
#pragma unroll
            for (int v = 0; v < WPT; ++v) {
                const int e = tid + NT * v;
                if (e < BN * BKS) {
                    const int sb_off = e / BN;
                    const int lr = e % BN;
                    kf_load_tile_s4_cell<FMT>(W_raw, ROWS_MAT, K, phys_row(lr), sub_base + sb_off, rw[v], rsc[v]);
                } else {
                    rw[v] = u32x4{0u, 0u, 0u, 0u};
                    rsc[v] = f32x2{0.0f, 0.0f};
                }
            }
        };
        const auto lstore = [&](int buf) __attribute__((always_inline)) {
            Lptr<u32> wb = buf ? lw1 : lw0;
#pragma unroll
            for (int v = 0; v < WPT; ++v) {
                const int e = tid + NT * v;
                if (e < BN * BKS) {
                    const int sb_off = e / BN;
                    const int lr = e % BN;
                    const u32x4 q = rw[v];
                    wb[(sb_off * 4 + 0) * BN + lr] = q.x;
                    wb[(sb_off * 4 + 1) * BN + lr] = q.y;
                    wb[(sb_off * 4 + 2) * BN + lr] = q.z;
                    wb[(sb_off * 4 + 3) * BN + lr] = q.w;
                }
            }
            if constexpr (FMT != KF_INT4_QAT) {
                Lptr<float> sb = buf ? ls1 : ls0;
#pragma unroll
                for (int v = 0; v < WPT; ++v) {
                    const int e = tid + NT * v;
                    if (e < BN * BKS) {
                        const int sb_off = e / BN;
                        const int lr = e % BN;
                        sb[(sb_off * 2 + 0) * BN + lr] = rsc[v].x;
                        sb[(sb_off * 2 + 1) * BN + lr] = rsc[v].y;
                    }
                }
            }
        };

        KF_SO sq[TN];
        const int ns = kf_rfl((g1 - g0) * NSG);
        int buf = 0;
        gload(g0 * 8);
        lstore(0);
        kf_lds_barrier();

#pragma nounroll
        for (int s = 0; s < ns; ++s) {
            const int g = kf_rfl(g0 + s / NSG);
            if constexpr (FMT == KF_INT4_QAT) {
                if ((s & (NSG - 1)) == 0) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int pr = phys_row(32 * j + lane);
                        sq[j] = __builtin_bit_cast(KF_SO, so_u32[((size_t)(pr >> 5) * (size_t)G + (size_t)g) * 32u + (size_t)lane]);
                    }
                }
            }
            if (s + 1 < ns) gload(g0 * 8 + (s + 1) * BKS);
            KF_PIN();

            Lptr<const u32> lbuf = buf ? lw1 : lw0;
            Lptr<const float> sbuf = buf ? ls1 : ls0;
            const int sub0 = g0 * 8 + s * BKS;

#pragma nounroll
            for (int sb = 0; sb < BKS; ++sb) {
                Sptr<u32> Xsb = X4 + (size_t)((sub0 + sb) * 4) * (size_t)M + (size_t)tw;
                if constexpr (TM >= 16) {
#pragma nounroll
                    for (int d = 0; d < 4; ++d) {
                        u32 xv[TM];
                        kf_load_svec_u32<TM>(Xsb + (size_t)d * (size_t)M, xv);
#pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            const u32 wd = lbuf[(sb * 4 + d) * BN + 32 * j + lane];
#pragma unroll
                            for (int i = 0; i < TM; ++i) acc[j][i] = kf_dot8(wd, xv[i], acc[j][i]);
                        }
                    }
                } else {
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        u32 xv[TM];
                        kf_load_svec_u32<TM>(Xsb + (size_t)d * (size_t)M, xv);
#pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            const u32 wd = lbuf[(sb * 4 + d) * BN + 32 * j + lane];
#pragma unroll
                            for (int i = 0; i < TM; ++i) acc[j][i] = kf_dot8(wd, xv[i], acc[j][i]);
                        }
                    }
                }
                if constexpr (FMT != KF_INT4_QAT) {
                    float gs32[TM];
                    kf_load_svec_f32<TM>(GS + (size_t)(sub0 + sb) * (size_t)M + (size_t)tw, gs32);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const float sfx = sbuf[(sb * 2 + 0) * BN + 32 * j + lane];
                        const float sfy = sbuf[(sb * 2 + 1) * BN + 32 * j + lane];
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            if constexpr (FMT == KF_Q4_0) {
                                y[j][i] = fmaf(sfx, (float)acc[j][i], y[j][i]);
                            } else {
                                y[j][i] = fmaf(sfx, (float)acc[j][i], fmaf(sfy, gs32[i], y[j][i]));
                            }
                            acc[j][i] = 0;
                        }
                    }
                }
            }

            if (s + 1 < ns) lstore(buf ^ 1);
            if constexpr (FMT == KF_INT4_QAT) {
                if (((s + 1) & (NSG - 1)) == 0) {
                    KF_PIN();
                    float gs256[TM];
                    kf_load_svec_f32<TM>(GS + (size_t)g * (size_t)M + (size_t)tw, gs256);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const float sc = (float)sq[j].s;
                        const float of8 = (float)sq[j].o + 8.0f;
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            y[j][i] = fmaf(sc, fmaf(of8, gs256[i], (float)acc[j][i]), y[j][i]);
                            acc[j][i] = 0;
                        }
                    }
                }
            }
            if (s + 1 < ns) {
                kf_lds_barrier();
                buf ^= 1;
            }
        }
    }

    KF_PIN();
    float sc_tok[TM];
    kf_load_svec_f32<TM>(x_sc + (size_t)tw, sc_tok);
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int i = 0; i < TM; ++i) y[j][i] *= sc_tok[i];

    if (p == 0 && n_outliers_ && outlier_cols_ && x_res_) {
        const int n_out = kf_rfl(kf_imin(*kf_glob(n_outliers_), 128));
        if (n_out > 0) {
            Sptr<int> ocols = kf_scal(outlier_cols_);
            Sptr<float> xres = kf_scal(x_res_);
#pragma nounroll
            for (int u = 0; u < n_out; ++u) {
                const int col = ocols[u];
                float xr[TM];
                kf_load_svec_f32<TM>(xres + (size_t)u * (size_t)M + (size_t)tw, xr);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const float w_rc = kf_dequant_one_weight<FMT>(W_raw, so_u32, ROWS_MAT, K, phys_row(32 * j + lane), col);
#pragma unroll
                    for (int i = 0; i < TM; ++i) y[j][i] = fmaf(w_rc, xr[i], y[j][i]);
                }
            }
        }
    }

    if constexpr (INREG_SILU) {
        constexpr int HALF_TN = TN / 2;
#pragma unroll
        for (int j = 0; j < HALF_TN; ++j) {
            const int row = n0 + 32 * j + lane;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m_idx = tw + i;
                if (m_idx < n_valid) {
                    out[(size_t)m_idx * (size_t)N_OUT + (size_t)row] = kf_silu(y[j][i]) * y[j + HALF_TN][i];
                }
            }
        }
    } else if constexpr (P == 1 && FUSE != KF_FUSE_RMSNORM) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int row = n0 + 32 * j + lane;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m_idx = tw + i;
                if (m_idx < n_valid) {
                    float val = y[j][i];
                    if constexpr (FUSE == KF_FUSE_RESIDUAL_ADD) {
                        if (aux) val += aux[(size_t)m_idx * (size_t)N_OUT + (size_t)row];
                    }
                    out[(size_t)m_idx * (size_t)N_OUT + (size_t)row] = val;
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int row = n0 + 32 * j + lane;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m_idx = tw + i;
                if (m_idx < n_valid) {
                    out[((size_t)p * (size_t)M + (size_t)m_idx) * (size_t)ROWS_MAT + (size_t)row] = y[j][i];
                }
            }
        }
    }
}

template <int FMT>
KF_FI void kf_load_tile_i8_cell(
    Gptr<const u8> W_raw, int K, int row, int sub_s,
    u32 (&w_i8)[8], f32x4& sc_of4) {
    const size_t rb = kf_row_bytes<FMT>(K);
    const Gptr<const u8> row_p = W_raw + (size_t)row * rb;
    if constexpr (FMT == KF_Q8_0) {
        const Gptr<const u8> blk = row_p + (size_t)sub_s * 34u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const u32x4 qa = kf_load_u32x4_a2(blk, 2u);
        const u32x4 qb = kf_load_u32x4_a2(blk, 18u);
        w_i8[0] = qa.x; w_i8[1] = qa.y; w_i8[2] = qa.z; w_i8[3] = qa.w;
        w_i8[4] = qb.x; w_i8[5] = qb.y; w_i8[6] = qb.z; w_i8[7] = qb.w;
        sc_of4 = f32x4{d, d, 0.0f, 0.0f};
    } else if constexpr (FMT == KF_IQ4_XS) {
        const int sb = sub_s >> 3;
        const int j = sub_s & 7;
        const Gptr<const u8> blk = row_p + (size_t)sb * 136u;
        const u32x2 hdr = *(Gptr<const u32x2>)blk;
        const float d = kf_half_to_f32(hdr.x & 0xFFFFu);
        const int ls = (int)(((hdr.y >> (4 * j)) & 15u) | (((hdr.x >> (16 + 2 * j)) & 3u) << 4)) - 32;
        const u32x4 qs = *(Gptr<const u32x4>)(blk + 8u + (size_t)(j * 16));
        w_i8[0] = kf_iq4_lut4(qs.x & 0x0F0F0F0Fu);
        w_i8[1] = kf_iq4_lut4(qs.y & 0x0F0F0F0Fu);
        w_i8[2] = kf_iq4_lut4(qs.z & 0x0F0F0F0Fu);
        w_i8[3] = kf_iq4_lut4(qs.w & 0x0F0F0F0Fu);
        w_i8[4] = kf_iq4_lut4((qs.x >> 4) & 0x0F0F0F0Fu);
        w_i8[5] = kf_iq4_lut4((qs.y >> 4) & 0x0F0F0F0Fu);
        w_i8[6] = kf_iq4_lut4((qs.z >> 4) & 0x0F0F0F0Fu);
        w_i8[7] = kf_iq4_lut4((qs.w >> 4) & 0x0F0F0F0Fu);
        const float sc = d * (float)ls;
        sc_of4 = f32x4{sc, sc, 0.0f, 0.0f};
    } else if constexpr (FMT == KF_Q5_K) {
        const int sb = sub_s >> 3;
        const int j = sub_s & 7;
        const Gptr<const u8> blk = row_p + (size_t)sb * 176u;
        const float d = kf_half_to_f32(kf_u16(blk, 0));
        const float dmin = kf_half_to_f32(kf_u16(blk, 2));
        int sc = 0, mn = 0;
        kf_q4k_scale_min(blk + 4, j, sc, mn);
        const Gptr<const u32x4> qs = (Gptr<const u32x4>)(blk + 48u + (size_t)(j >> 1) * 32u);
        const Gptr<const u32x4> qh = (Gptr<const u32x4>)(blk + 16u);
        const u32 sh = (u32)(4 * (j & 1));
        const u32x4 qa = qs[0], qb = qs[1], ha = qh[0], hb = qh[1];
        w_i8[0] = ((qa.x >> sh) & 0x0F0F0F0Fu) | (((ha.x >> j) & 0x01010101u) << 4);
        w_i8[1] = ((qa.y >> sh) & 0x0F0F0F0Fu) | (((ha.y >> j) & 0x01010101u) << 4);
        w_i8[2] = ((qa.z >> sh) & 0x0F0F0F0Fu) | (((ha.z >> j) & 0x01010101u) << 4);
        w_i8[3] = ((qa.w >> sh) & 0x0F0F0F0Fu) | (((ha.w >> j) & 0x01010101u) << 4);
        w_i8[4] = ((qb.x >> sh) & 0x0F0F0F0Fu) | (((hb.x >> j) & 0x01010101u) << 4);
        w_i8[5] = ((qb.y >> sh) & 0x0F0F0F0Fu) | (((hb.y >> j) & 0x01010101u) << 4);
        w_i8[6] = ((qb.z >> sh) & 0x0F0F0F0Fu) | (((hb.z >> j) & 0x01010101u) << 4);
        w_i8[7] = ((qb.w >> sh) & 0x0F0F0F0Fu) | (((hb.w >> j) & 0x01010101u) << 4);
        const float dsc = d * (float)sc;
        const float off = -dmin * (float)mn;
        sc_of4 = f32x4{dsc, dsc, off, off};
    } else if constexpr (FMT == KF_Q6_K) {
        const int sb = sub_s >> 3;
        const int j = sub_s & 7;
        const int half_id = j >> 2;
        const int sub4 = j & 3;
        const Gptr<const u8> blk = row_p + (size_t)sb * 210u;
        const float d = kf_half_to_f32(kf_u16(blk, 208));
        const int sca = (int)(i8)blk[192 + half_id * 8 + sub4 * 2];
        const int scb = (int)(i8)blk[192 + half_id * 8 + sub4 * 2 + 1];
        const size_t ql_off = (size_t)(half_id * 64 + (sub4 & 1) * 32);
        const size_t qh_off = 128u + (size_t)(half_id * 32);
        const u32 sh_l = (u32)(4 * (sub4 >> 1));
        const u32 sh_h = (u32)(2 * sub4);
        const u32x4 la = kf_load_u32x4_a2(blk, ql_off);
        const u32x4 lb = kf_load_u32x4_a2(blk, ql_off + 16u);
        const u32x4 ha = kf_load_u32x4_a2(blk, qh_off);
        const u32x4 hb = kf_load_u32x4_a2(blk, qh_off + 16u);
        w_i8[0] = ((la.x >> sh_l) & 0x0F0F0F0Fu) | (((ha.x >> sh_h) & 0x03030303u) << 4);
        w_i8[1] = ((la.y >> sh_l) & 0x0F0F0F0Fu) | (((ha.y >> sh_h) & 0x03030303u) << 4);
        w_i8[2] = ((la.z >> sh_l) & 0x0F0F0F0Fu) | (((ha.z >> sh_h) & 0x03030303u) << 4);
        w_i8[3] = ((la.w >> sh_l) & 0x0F0F0F0Fu) | (((ha.w >> sh_h) & 0x03030303u) << 4);
        w_i8[4] = ((lb.x >> sh_l) & 0x0F0F0F0Fu) | (((hb.x >> sh_h) & 0x03030303u) << 4);
        w_i8[5] = ((lb.y >> sh_l) & 0x0F0F0F0Fu) | (((hb.y >> sh_h) & 0x03030303u) << 4);
        w_i8[6] = ((lb.z >> sh_l) & 0x0F0F0F0Fu) | (((hb.z >> sh_h) & 0x03030303u) << 4);
        w_i8[7] = ((lb.w >> sh_l) & 0x0F0F0F0Fu) | (((hb.w >> sh_h) & 0x03030303u) << 4);
        const float dsca = d * (float)sca;
        const float dscb = d * (float)scb;
        sc_of4 = f32x4{dsca, dscb, -32.0f * dsca, -32.0f * dscb};
    }
}

template <int FMT, int N_OUT, int K, int M, int TN, int TM, int NW, int BKS, int P, int VCAP, int FUSE>
__global__ void __launch_bounds__(NW * 32) KF_WAVES_PER_EU(min_waves_for_cap(VCAP), 16) kf_gemm_dot4c_tiled(
    const u8* W_raw_, const u32* Xq_, const float* aux_, float* out_, int n_valid) {
    static_assert((FMT == KF_Q8_0 || FMT == KF_IQ4_XS || FMT == KF_Q5_K || FMT == KF_Q6_K) && K % 256 == 0);
    constexpr bool INREG_SILU = (P == 1 && FUSE == KF_FUSE_SILU_MUL);
    static_assert(!INREG_SILU || (TN >= 2 && TN % 2 == 0));
    constexpr int ROWS_MAT = (FUSE == KF_FUSE_SILU_MUL) ? (2 * N_OUT) : N_OUT;
    constexpr int BN = 32 * TN;
    constexpr int BT = NW * TM;
    constexpr int NT = NW * 32;
    constexpr int NB = K / 32;
    constexpr int WPT = (BN * BKS + NT - 1) / NT;
    constexpr int NTT = M / BT;
    constexpr int NRT = INREG_SILU ? (N_OUT / (16 * TN)) : (ROWS_MAT / BN);
    static_assert(M % BT == 0 && NB % (P * BKS) == 0);

    alignas(16) __shared__ u32 lds_w_[BKS * 8 * BN];
    alignas(16) __shared__ float lds_sc_[BKS * 4 * BN];
    Lptr<u32> lw = (Lptr<u32>)lds_w_;
    Lptr<float> ls = (Lptr<float>)lds_sc_;

    const int tid = (int)threadIdx.x;
    const int lane = kf_lane();
    const int wv = kf_rfl(tid >> 5);
    const int bid = kf_rfl((int)blockIdx.x);
    if (bid >= NTT * NRT * P) return;
    const int tt = kf_rfl(bid % NTT);
    const int rt = kf_rfl((bid / NTT) % NRT);
    const int p = kf_rfl(bid / (NTT * NRT));
    const int tw = kf_rfl(tt * BT + wv * TM);
    const int n0 = kf_rfl(INREG_SILU ? (rt * (BN / 2)) : (rt * BN));
    const int s_begin = kf_rfl((p * NB) / P);
    const int s_end = kf_rfl(((p + 1) * NB) / P);

    Gptr<const u8> W_raw = kf_glob(W_raw_);
    Sptr<KF_Q81> Xq = (Sptr<KF_Q81>)kf_scal(Xq_);
    Gptr<const float> aux = kf_glob(aux_);
    Gptr<float> out = kf_glob(out_);

    const auto phys_row = [&](int local_r) __attribute__((always_inline)) -> int {
        if constexpr (INREG_SILU) {
            return (local_r < (BN / 2)) ? (n0 + local_r) : (N_OUT + n0 + local_r - (BN / 2));
        } else {
            return n0 + local_r;
        }
    };

    float y[TN][TM];
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int i = 0; i < TM; ++i) y[j][i] = 0.0f;

#pragma nounroll
    for (int s0 = s_begin; s0 < s_end; s0 += BKS) {
#pragma unroll
        for (int v = 0; v < WPT; ++v) {
            const int e = tid + NT * v;
            if (e < BN * BKS) {
                const int sb = e / BN;
                const int lr = e % BN;
                u32 wi[8];
                f32x4 sf;
                kf_load_tile_i8_cell<FMT>(W_raw, K, phys_row(lr), s0 + sb, wi, sf);
#pragma unroll
                for (int k = 0; k < 8; ++k) lw[(sb * 8 + k) * BN + lr] = wi[k];
                ls[(sb * 4 + 0) * BN + lr] = sf.x;
                ls[(sb * 4 + 1) * BN + lr] = sf.y;
                ls[(sb * 4 + 2) * BN + lr] = sf.z;
                ls[(sb * 4 + 3) * BN + lr] = sf.w;
            }
        }
        kf_lds_barrier();

#pragma unroll
        for (int sb = 0; sb < BKS; ++sb) {
            u32 wq[TN][8];
            f32x4 sf[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int lr = 32 * j + lane;
#pragma unroll
                for (int k = 0; k < 8; ++k) wq[j][k] = lw[(sb * 8 + k) * BN + lr];
                sf[j] = f32x4{
                    ls[(sb * 4 + 0) * BN + lr],
                    ls[(sb * 4 + 1) * BN + lr],
                    ls[(sb * 4 + 2) * BN + lr],
                    ls[(sb * 4 + 3) * BN + lr]
                };
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m_idx = tw + i;
                if (m_idx < n_valid) {
                    Sptr<u32> x_u32 = (Sptr<u32>)(Xq + (size_t)m_idx * (size_t)NB + (size_t)(s0 + sb));
                    float hdr[4];
                    u32 xq[8];
                    kf_load_svec_f32<4>((Sptr<float>)x_u32, hdr);
                    kf_load_svec_u32<8>(x_u32 + 4, xq);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        int da = kf_dot4(wq[j][0], xq[0], 0);
                        da = kf_dot4(wq[j][1], xq[1], da);
                        da = kf_dot4(wq[j][2], xq[2], da);
                        da = kf_dot4(wq[j][3], xq[3], da);
                        int db = kf_dot4(wq[j][4], xq[4], 0);
                        db = kf_dot4(wq[j][5], xq[5], db);
                        db = kf_dot4(wq[j][6], xq[6], db);
                        db = kf_dot4(wq[j][7], xq[7], db);
                        float term = fmaf((float)da, sf[j].x * hdr[0], sf[j].z * hdr[1]);
                        term = fmaf((float)db, sf[j].y * hdr[0], term);
                        term = fmaf(sf[j].w, hdr[2], term);
                        y[j][i] += term;
                    }
                }
            }
        }
        kf_lds_barrier();
    }

    if constexpr (INREG_SILU) {
        constexpr int HALF_TN = TN / 2;
#pragma unroll
        for (int j = 0; j < HALF_TN; ++j) {
            const int row = n0 + 32 * j + lane;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m_idx = tw + i;
                if (m_idx < n_valid) {
                    out[(size_t)m_idx * (size_t)N_OUT + (size_t)row] = kf_silu(y[j][i]) * y[j + HALF_TN][i];
                }
            }
        }
    } else if constexpr (P == 1 && FUSE != KF_FUSE_RMSNORM) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int row = n0 + 32 * j + lane;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m_idx = tw + i;
                if (m_idx < n_valid) {
                    float val = y[j][i];
                    if constexpr (FUSE == KF_FUSE_RESIDUAL_ADD) {
                        if (aux) val += aux[(size_t)m_idx * (size_t)N_OUT + (size_t)row];
                    }
                    out[(size_t)m_idx * (size_t)N_OUT + (size_t)row] = val;
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int row = n0 + 32 * j + lane;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m_idx = tw + i;
                if (m_idx < n_valid) {
                    out[((size_t)p * (size_t)M + (size_t)m_idx) * (size_t)ROWS_MAT + (size_t)row] = y[j][i];
                }
            }
        }
    }
}

}
