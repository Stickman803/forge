#pragma once
#include "../../core/ops/rdna2_attn.cuh"
#include "../../core/ops/rdna2_gemm_i4.cuh"
#include "../../core/wire12b.cuh"
#include <type_traits>
#ifndef FORGE_LANES
#include "../../core/transport.cuh"
#endif

namespace forge::read128 {
using namespace forge::ops;

constexpr int kChunk = 128;
constexpr int kH = 6656;
constexpr int kHD = 128;
constexpr int kQH = 32;
constexpr int kQHHalf = 16;
constexpr int kKVH = 2;
constexpr int kKVHHalf = 1;
constexpr int kFHub = 10752;
constexpr int kFTwin = 9216;
constexpr int kFAll = kFHub + kFTwin;
constexpr int kAHalf = (kQHHalf + 2 * kKVHHalf + kQHHalf) * kHD;
constexpr int kOIn = kQH * kHD;
constexpr int kVocab = 202048;
constexpr int kHeadHub = 134144;
constexpr int kHeadTwin = kVocab - kHeadHub;
constexpr int kLayers = 52;
constexpr int kWin = 2048;
constexpr int kRingDefault = 2176;
constexpr int kMaxStages = 3;
constexpr int kMaxCoopWgGfx1032 = 28;
constexpr float kScore = 3.87f * 0.08838834764831845f;
constexpr float kOutMul = 0.19611613513818404f;
constexpr float kSoftCap = 20.0f;

constexpr int coop_wg_limit(bool is_gfx1032, int requested) {
    if (requested < 1) return 1;
    if (is_gfx1032 && requested > kMaxCoopWgGfx1032) return kMaxCoopWgGfx1032;
    return requested;
}

template <int C, int MT>
constexpr size_t quant_words = ((size_t)(C / 4) + (size_t)(C / 256) + 1u) * (size_t)MT;

template <int C, int MT>
__host__ __device__ __forceinline__ const float* x_sums_ptr(const u32* x) {
    return (const float*)(x + (size_t)(C / 4) * (size_t)MT);
}

template <int C, int MT>
__host__ __device__ __forceinline__ float* x_sums_mut(u32* x) {
    return (float*)(x + (size_t)(C / 4) * (size_t)MT);
}

template <int C, int MT>
__host__ __device__ __forceinline__ const float* x_scale_ptr(const u32* x) {
    return x_sums_ptr<C, MT>(x) + (size_t)(C / 256) * (size_t)MT;
}

template <int C, int MT>
__host__ __device__ __forceinline__ float* x_scale_mut(u32* x) {
    return x_sums_mut<C, MT>(x) + (size_t)(C / 256) * (size_t)MT;
}

__host__ __device__ __forceinline__ int read128_gemm_grid(int rows, int mt, int p, int tn, int tm, int nw) {
    return (rows / (32 * tn)) * (mt / (nw * tm)) * p;
}

template <int N> struct ReadVec;
template <> struct ReadVec<16> {
    typedef u32 U __attribute__((ext_vector_type(16), aligned(4)));
    typedef float F __attribute__((ext_vector_type(16), aligned(4)));
};
template <> struct ReadVec<8> {
    typedef u32 U __attribute__((ext_vector_type(8), aligned(4)));
    typedef float F __attribute__((ext_vector_type(8), aligned(4)));
};
template <> struct ReadVec<4> {
    typedef u32 U __attribute__((ext_vector_type(4), aligned(4)));
    typedef float F __attribute__((ext_vector_type(4), aligned(4)));
};

FORGE_FI u32 pack_f16x2(float a, float b) {
    const u32 lo = (u32)__builtin_bit_cast(unsigned short, (_Float16)a);
    const u32 hi = (u32)__builtin_bit_cast(unsigned short, (_Float16)b);
    return lo | (hi << 16);
}
FORGE_FI void unpack_f16x2(u32 packed, float& a, float& b) {
    a = (float)__builtin_bit_cast(_Float16, (unsigned short)(packed & 0xFFFFu));
    b = (float)__builtin_bit_cast(_Float16, (unsigned short)(packed >> 16));
}

template <int TN, int TM, int NW, int BKS, int MT>
__global__ void __launch_bounds__(NW * 32) k_read128_gemm_base(
    const uint4* W_, const SO* so_, const u32* X_, const float* GS_, float* out_, int nblk, int S, int P) {
    constexpr int BN = 32 * TN;
    constexpr int BT = NW * TM;
    constexpr int NT = NW * 32;
    constexpr int KD = BKS * 8;
    constexpr int RWS = KD + 4;
    constexpr int NSG = 8 / BKS;
    constexpr int WPT = (BN * BKS + NT - 1) / NT;
    constexpr int NTT = MT / BT;
    static_assert(8 % BKS == 0 && MT % BT == 0 && (BN * BKS) % NT == 0 && RWS % 4 == 0);
    __shared__ __attribute__((aligned(16))) u32 lw_[2][BN * RWS];
    LdsWord* const lw0 = (LdsWord*)lw_[0];
    LdsWord* const lw1 = (LdsWord*)lw_[1];
    const Gptr<const u32x4> W = (Gptr<const u32x4>)W_;
    const Gptr<const u32> so = (Gptr<const u32>)so_;
    const u32 FORGE_AS4* Xg = (const u32 FORGE_AS4*)X_;
    const float FORGE_AS4* GSg = (const float FORGE_AS4*)GS_;
    Gptr<float> out = (Gptr<float>)out_;
    const int tid = (int)threadIdx.x;
    const int lane = lane_id();
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int rows = rfl(nblk * 32);
    const int G = rfl(S / 8);
    const int nrt = rfl(rows / BN);
    const int bid = rfl((int)blockIdx.x);
    const int tt = rfl(bid % NTT);
    const int rt = rfl((bid / NTT) % nrt);
    const int p = rfl(bid / (NTT * nrt));
    const int n0 = rfl(rt * BN);
    const int tw = rfl(tt * BT + wv * TM);
    const int g0 = rfl(p * G / P);
    const int g1 = rfl((p + 1) * G / P);
    const u32 FORGE_AS4* const X = Xg + tw;
    const float FORGE_AS4* const GS = GSg + tw;
    const Gptr<const u32x4> Wt = W + n0;
    const Gptr<const u32> sot = so + (size_t)(n0 >> 5) * (size_t)G * 32u + (size_t)lane;
    u32x4 rw[WPT];
    SO sq[TN];
    int acc[TN][TM];
    float y[TN][TM];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            acc[j][i] = 0;
            y[j][i] = 0.f;
        }
    }
    const auto gload = [&](int stg) __attribute__((always_inline)) {
        const Gptr<const u32x4> w0 = Wt + (size_t)(g0 * 8 + stg * BKS) * (size_t)rows;
#pragma unroll
        for (int v = 0; v < WPT; ++v) {
            const int e = tid + NT * v;
            rw[v] = w0[(size_t)(e / BN) * (size_t)rows + (size_t)(e % BN)];
        }
    };
    const auto lstore = [&](int buf) __attribute__((always_inline)) {
        LdsWord* const base = buf ? lw1 : lw0;
#pragma unroll
        for (int v = 0; v < WPT; ++v) {
            const int e = tid + NT * v;
            const u32x4 q = rw[v];
            LdsWord* const d = base + (e % BN) * RWS + (e / BN) * 8;
            const u32 m = 0x0F0F0F0Fu;
            d[0] = q.x & m;
            d[1] = (q.x >> 4) & m;
            d[2] = q.y & m;
            d[3] = (q.y >> 4) & m;
            d[4] = q.z & m;
            d[5] = (q.z >> 4) & m;
            d[6] = q.w & m;
            d[7] = (q.w >> 4) & m;
        }
    };
    const int ns = rfl((g1 - g0) * NSG);
    int buf = 0;
    gload(0);
    lstore(0);
    lds_barrier();
#pragma nounroll
    for (int s = 0; s < ns; ++s) {
        const int g = rfl(g0 + s / NSG);
#pragma unroll
        for (int j = 0; j < TN; ++j) sq[j] = __builtin_bit_cast(SO, sot[((size_t)j * (size_t)G + (size_t)g) * 32u]);
        if (s + 1 < ns) gload(s + 1);
        FORGE_PIN();
        LdsWord* const lbuf = buf ? lw1 : lw0;
        const u32 FORGE_AS4* const Xs = X + (size_t)(g0 * 8 + s * BKS) * 8u * (size_t)MT;
#pragma unroll
        for (int kq = 0; kq < KD / 4; ++kq) {
            u32 b[TN][4];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                LdsWord* const bp = lbuf + (lane + 32 * j) * RWS + 4 * kq;
                b[j][0] = bp[0];
                b[j][1] = bp[1];
                b[j][2] = bp[2];
                b[j][3] = bp[3];
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                u32 x[TM];
#pragma unroll
                for (int i = 0; i < TM; ++i) x[i] = Xs[(size_t)(4 * kq + q) * (size_t)MT + (size_t)i];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) acc[j][i] = dot4(b[j][q], x[i], acc[j][i]);
                }
            }
        }
        if ((s + 1) % NSG == 0) {
            float gs[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) gs[i] = GS[(size_t)g * (size_t)MT + (size_t)i];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const float sc = (float)sq[j].s;
                const float of = (float)sq[j].o;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    y[j][i] += sc * ((float)acc[j][i] + of * gs[i]);
                    acc[j][i] = 0;
                }
            }
        }
        if (s + 1 < ns) lstore(buf ^ 1);
        lds_barrier();
        buf ^= 1;
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            out[((size_t)p * (size_t)MT + (size_t)(tw + i)) * (size_t)rows + (size_t)(n0 + lane + 32 * j)] = y[j][i];
        }
    }
}

template <int TN, int TM, int NW, int BKS, int MT>
FORGE_FI void read128_gemm_body(
    const uint4* W_, const SO* so_, const u32* X_, const float* GS_, float* out_,
    int nblk, int S, int P, LdsWord* lw0_, LdsWord* lw1_) {
    constexpr int BN = 32 * TN;
    constexpr int BT = NW * TM;
    constexpr int NT = NW * 32;
    constexpr int NSG = 8 / BKS;
    constexpr int WPT = (BN * BKS) / NT;
    constexpr int NTT = MT / BT;
    static_assert(8 % BKS == 0 && MT % BT == 0 && (BN * BKS) % NT == 0 && (TM == 16 || TM == 8 || TM == 4));
    typedef typename ReadVec<TM>::U UVec;
    typedef typename ReadVec<TM>::F FVec;
    u32x4 FORGE_AS3* const lw0 = (u32x4 FORGE_AS3*)lw0_;
    u32x4 FORGE_AS3* const lw1 = (u32x4 FORGE_AS3*)lw1_;
    const Gptr<const u32x4> W = uni_g((const u32x4*)W_);
    const Gptr<const u32> so = uni_g((const u32*)so_);
    const u32 FORGE_AS4* const Xg = (const u32 FORGE_AS4*)uni(X_);
    const float FORGE_AS4* const GSg = (const float FORGE_AS4*)uni(GS_);
    Gptr<float> out = uni_g(out_);
    const int tid = (int)threadIdx.x;
    const int lane = lane_id();
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int rows = rfl(nblk * 32);
    const int G = rfl(S / 8);
    const int nrt = rfl(rows / BN);
    const int bid = rfl((int)blockIdx.x);
    const int tt = rfl(bid % NTT);
    const int rt = rfl((bid / NTT) % nrt);
    const int p = rfl(bid / (NTT * nrt));
    const int n0 = rfl(rt * BN);
    const int tw = rfl(tt * BT + wv * TM);
    const int g0 = rfl(p * G / P);
    const int g1 = rfl((p + 1) * G / P);
    const u32 FORGE_AS4* const X = Xg + tw;
    const float FORGE_AS4* const GS = GSg + tw;
    const Gptr<const u32x4> Wt = W + n0;
    const Gptr<const u32> sot = so + (size_t)(n0 >> 5) * (size_t)G * 32u + (size_t)lane;

    u32x4 rw[WPT];
    float y[TN][TM];
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int i = 0; i < TM; ++i) y[j][i] = 0.f;

    const auto gload = [&](int sub_s) __attribute__((always_inline)) {
        const Gptr<const u32x4> w0 = Wt + (size_t)sub_s * (size_t)rows;
#pragma unroll
        for (int v = 0; v < WPT; ++v) {
            const int e = tid + NT * v;
            rw[v] = w0[(size_t)(e / BN) * (size_t)rows + (size_t)(e % BN)];
        }
    };
    const auto lstore = [&](int buf) __attribute__((always_inline)) {
        u32x4 FORGE_AS3* const base = buf ? lw1 : lw0;
#pragma unroll
        for (int v = 0; v < WPT; ++v) base[tid + NT * v] = rw[v];
    };

    int acc[TN][TM];
    SO sq[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int i = 0; i < TM; ++i) acc[j][i] = 0;

    const int ns = rfl((g1 - g0) * NSG);
    int buf = 0;
    gload(g0 * 8);
    lstore(0);
    lds_barrier();

#pragma nounroll
    for (int s = 0; s < ns; ++s) {
        const int g = rfl(g0 + s / NSG);
        if ((s & (NSG - 1)) == 0) {
#pragma unroll
            for (int j = 0; j < TN; ++j) sq[j] = __builtin_bit_cast(SO, sot[((size_t)j * (size_t)G + (size_t)g) * 32u]);
        }
        if (s + 1 < ns) gload(g0 * 8 + (s + 1) * BKS);
        FORGE_PIN();

        const u32x4 FORGE_AS3* const lbuf = buf ? lw1 : lw0;
        const u32 FORGE_AS4* const Xh = X + (size_t)(g0 * 8 + s * BKS) * 8u * (size_t)MT;

#pragma nounroll
        for (int sb = 0; sb < BKS; ++sb) {
            u32x4 wq[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) wq[j] = lbuf[sb * BN + lane + 32 * j];
            const u32 FORGE_AS4* const Xsb = Xh + (size_t)(sb * 8) * (size_t)MT;
            UVec xa0 = *(const UVec FORGE_AS4*)(Xsb + 0u * (size_t)MT);
            UVec xa1 = *(const UVec FORGE_AS4*)(Xsb + 1u * (size_t)MT);
            UVec xb0{}, xb1{};
            FORGE_PIN();

            const auto step_pair = [&](int c0, const UVec& u0, const UVec& u1, UVec& n0, UVec& n1, bool load_next) __attribute__((always_inline)) {
                u32 nb0[TN], nb1[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const u32 w = wq[j][c0 >> 1];
                    nb0[j] = w & 0x0F0F0F0Fu;
                    nb1[j] = (w >> 4) & 0x0F0F0F0Fu;
                    acc[j][0] = dot4(nb0[j], u0[0], acc[j][0]);
                    acc[j][0] = dot4(nb1[j], u1[0], acc[j][0]);
                }
                FORGE_PIN();
                if (load_next) {
                    n0 = *(const UVec FORGE_AS4*)(Xsb + (size_t)(c0 + 2) * (size_t)MT);
                    n1 = *(const UVec FORGE_AS4*)(Xsb + (size_t)(c0 + 3) * (size_t)MT);
                }
                FORGE_PIN();
#pragma unroll
                for (int j = 0; j < TN; ++j) {
#pragma unroll
                    for (int i = 1; i < TM; ++i) acc[j][i] = dot4(nb0[j], u0[i], acc[j][i]);
                }
#pragma unroll
                for (int j = 0; j < TN; ++j) {
#pragma unroll
                    for (int i = 1; i < TM; ++i) acc[j][i] = dot4(nb1[j], u1[i], acc[j][i]);
                }
                FORGE_PIN();
            };

            step_pair(0, xa0, xa1, xb0, xb1, true);
            step_pair(2, xb0, xb1, xa0, xa1, true);
            step_pair(4, xa0, xa1, xb0, xb1, true);
            step_pair(6, xb0, xb1, xa0, xa1, false);
        }

        if (s + 1 < ns) lstore(buf ^ 1);
        if (((s + 1) & (NSG - 1)) == 0) {
            const FVec gs_vec = *(const FVec FORGE_AS4*)(GS + (size_t)g * (size_t)MT);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const float sc = (float)sq[j].s;
                const float of = (float)sq[j].o;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    y[j][i] += sc * ((float)acc[j][i] + of * gs_vec[i]);
                    acc[j][i] = 0;
                }
            }
        }
        if (s + 1 < ns) {
            lds_barrier();
            buf ^= 1;
        }
    }

#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            out[((size_t)p * (size_t)MT + (size_t)(tw + i)) * (size_t)rows + (size_t)(n0 + lane + 32 * j)] = y[j][i];
        }
    }
}

template <int TN, int TM, int NW, int BKS, int MT>
__global__ void __launch_bounds__(NW * 32) k_read128_gemm(
    const uint4* W_, const SO* so_, const u32* X_, const float* GS_, float* out_, int nblk, int S, int P) {
    constexpr int BN = 32 * TN;
    __shared__ __attribute__((aligned(16))) u32 lw_[2][BKS * BN * 4];
    read128_gemm_body<TN, TM, NW, BKS, MT>(W_, so_, X_, GS_, out_, nblk, S, P, (LdsWord*)lw_[0], (LdsWord*)lw_[1]);
}

template <int TN, int TM, int NW, int BKS, int MT>
__global__ void __launch_bounds__(NW * 32) k_read128_gemm_pair(
    const uint4* W0_, const SO* so0_, float* out0_,
    const uint4* W1_, const SO* so1_, float* out1_,
    const u32* X_, const float* GS_, int nblk, int S, int P) {
    constexpr int BN = 32 * TN;
    __shared__ __attribute__((aligned(16))) u32 lw_[2][BKS * BN * 4];
    const bool h1 = rfl((int)blockIdx.y) != 0;
    read128_gemm_body<TN, TM, NW, BKS, MT>(
        h1 ? W1_ : W0_, h1 ? so1_ : so0_, X_, GS_, h1 ? out1_ : out0_,
        nblk, S, P, (LdsWord*)lw_[0], (LdsWord*)lw_[1]);
}

template <int DIM, int MT, int WV, int MODE, bool HALF, bool I4 = false, bool PLAN = false, bool UNIT_XS = false>
__global__ void __launch_bounds__(WV * 32) k_read128_norm_quant(
    float* res_, const float* part0_, const float* xs0_, const float* part1_, const float* xs1_,
    const float* post_, const float* pre_, u32* x_, int n_valid, float eps_post, float eps_pre, const float* mid_ = nullptr, float least = 0.f,
    const float* tail0_ = nullptr, const float* tail1_ = nullptr, int tail_from = 1 << 30, int tail_stride = 0) {
    typedef Cols<DIM, WV> C;
    __shared__ float red_[4 * WV];
    LdsReal* const red = (LdsReal*)red_;
    const int b = rfl((int)blockIdx.x);
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<float> res = uni_g(res_) + (size_t)b * (size_t)DIM;
    const Gptr<const float> pre = uni_g(pre_);
    Gptr<u32> X = uni_g(x_);
    Gptr<float> sc_out = uni_g(x_scale_mut<DIM, MT>(x_));
    if (b >= n_valid) {
#pragma unroll
        for (int i = 0; i < C::NG; ++i) {
            if (C::on(i, w)) {
                const int g = C::group(i, w);
                if constexpr (I4) {
                    zero_group_i4<DIM, MT, PLAN>(X, g, b, lane);
                } else {
                    Gptr<float> GS = uni_g(x_sums_mut<DIM, MT>(x_));
                    const u32 at = (u32)(g * 64 + lane * 2) * (u32)MT + (u32)b;
                    X[at] = 0u;
                    X[at + (u32)MT] = 0u;
                    if (lane == 0) GS[(size_t)g * (size_t)MT + (size_t)b] = 0.f;
                }
            }
        }
        if (w == 0 && lane == 0) sc_out[b] = 5.9604645e-8f;
        return;
    }
    float y[C::NG][8];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = 0.f;

    if constexpr (MODE > 0) {
        const float f0 = UNIT_XS ? 1.f : ((const float FORGE_AS4*)uni(xs0_))[b];
        const Gptr<const float> p0 = uni_g(part0_) + (size_t)b * (size_t)DIM;
#pragma unroll
        for (int i = 0; i < C::NG; ++i) {
            if (C::on(i, w)) {
                const int grp_col = C::group(i, w) * 256;
                const int c = grp_col + lane * 8;
                float t[8];
                load8(p0 + c, t);
#pragma unroll
                for (int j = 0; j < 8; ++j) y[i][j] = UNIT_XS ? t[j] : t[j] * f0;
                if (rfl(grp_col >= tail_from)) {
                    const size_t tc = (size_t)b * (size_t)tail_stride + (size_t)(c - tail_from);
                    float s0[8];
                    load8(uni_g(tail0_) + tc, s0);
#pragma unroll
                    for (int j = 0; j < 8; ++j) y[i][j] += s0[j];
                    if (rfl(tail1_ != nullptr)) {
                        float s1[8];
                        load8(uni_g(tail1_) + tc, s1);
#pragma unroll
                        for (int j = 0; j < 8; ++j) y[i][j] += s1[j];
                    }
                }
            }
        }
        if constexpr (MODE == 2) {
            const float f1 = UNIT_XS ? 1.f : ((const float FORGE_AS4*)uni(xs1_))[b];
            const Gptr<const float> p1 = uni_g(part1_) + (size_t)b * (size_t)DIM;
#pragma unroll
            for (int i = 0; i < C::NG; ++i) {
                if (C::on(i, w)) {
                    const int c = C::group(i, w) * 256 + lane * 8;
                    float t[8];
                    load8(p1 + c, t);
#pragma unroll
                    for (int j = 0; j < 8; ++j) y[i][j] += UNIT_XS ? t[j] : t[j] * f1;
                }
            }
        }
        float ss0 = 0.f;
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) ss0 = fmaf(y[i][j], y[i][j], ss0);
        const float n = rsqn(fmaf(team_sum<WV>(ss0, w, red), 1.f / (float)DIM, eps_post));
        const Gptr<const float> post = uni_g(post_);
#pragma unroll
        for (int i = 0; i < C::NG; ++i) {
            if (C::on(i, w)) {
                float g[8];
                load8(post + C::group(i, w) * 256 + lane * 8, g);
#pragma unroll
                for (int j = 0; j < 8; ++j) y[i][j] *= g[j] * n;
            }
        }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, w)) {
            const int c = C::group(i, w) * 256 + lane * 8;
            float r[8];
            float g[8];
            load8(res + c, r);
            load8(pre + c, g);
            if constexpr (MODE > 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) r[j] += y[i][j];
                store8(res + c, r);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss = fmaf(r[j], r[j], ss);
                y[i][j] = r[j] * g[j];
            }
        }
    }
    const float n = rsqn(fmaf(team_sum<WV>(ss, w, red + WV), 1.f / (float)DIM, eps_pre));
    const Gptr<const float> mid = uni_g(mid_);
    const bool shifted = rfl(mid_ != nullptr);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, w)) {
            float m[8] = {};
            if (shifted) load8(mid + C::group(i, w) * 256 + lane * 8, m);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                y[i][j] = fmaf(y[i][j], n, -m[j]);
                am = fmaxf(am, fabsf(y[i][j]));
            }
        }
    }
    const float sc = input_scale<HALF>(fmaxf(team_max<WV>(am, w, red + 2 * WV), least));
    if constexpr (I4) {
        quant_cols_i4<DIM, MT, WV, PLAN>(y, rcpn(sc), X, b, w);
    } else {
        Gptr<float> GS = uni_g(x_sums_mut<DIM, MT>(x_));
        quant_cols<DIM, MT, WV>(y, rcpn(sc), X, GS, b, w);
    }
    if (w == 0 && lane == 0) sc_out[b] = sc;
}

template <int HID, int MT, int WV, bool HALF, bool I4 = false, bool READY = false, bool PLAN = false>
FORGE_FI void read128_swiglu_quant_body(
    const float* part_, const u32* x_in_, u32* x_out_, int n_valid, int b, LdsReal* red, const float* mid_ = nullptr, float least = 0.f) {
    typedef Cols<HID, WV> C;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    Gptr<u32> X = uni_g(x_out_);
    Gptr<float> sc_out = uni_g(x_scale_mut<HID, MT>(x_out_));
    if (b >= n_valid) {
#pragma unroll
        for (int i = 0; i < C::NG; ++i) {
            if (C::on(i, w)) {
                const int g = C::group(i, w);
                if constexpr (I4) {
                    zero_group_i4<HID, MT, PLAN>(X, g, b, lane);
                } else {
                    Gptr<float> GS = uni_g(x_sums_mut<HID, MT>(x_out_));
                    const u32 at = (u32)(g * 64 + lane * 2) * (u32)MT + (u32)b;
                    X[at] = 0u;
                    X[at + (u32)MT] = 0u;
                    if (lane == 0) GS[(size_t)g * (size_t)MT + (size_t)b] = 0.f;
                }
            }
        }
        if (w == 0 && lane == 0) sc_out[b] = 5.9604645e-8f;
        return;
    }
    float f = 1.f;
    if constexpr (!READY) f = ((const float FORGE_AS4*)x_scale_ptr<kH, MT>(x_in_))[b];
    const Gptr<const float> part = uni_g(part_) + (size_t)b * (size_t)(READY ? HID : 2 * HID);
    float z[C::NG][8];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            const Gptr<const float> at = part + C::group(i, w) * 256 + lane * 8;
            load8(at, z[i]);
            if constexpr (!READY) {
                float u[8];
                load8(at + HID, u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float g = z[i][j] * f;
                    z[i][j] = (g * sigmn(g)) * (u[j] * f);
                }
            }
            if constexpr (READY) {
                float m[8];
                load8(uni_g(mid_) + C::group(i, w) * 256 + lane * 8, m);
#pragma unroll
                for (int j = 0; j < 8; ++j) z[i][j] -= m[j];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    const float sc = input_scale<HALF>(fmaxf(team_max<WV>(am, w, red), least));
    if constexpr (I4) {
        quant_cols_i4<HID, MT, WV, PLAN>(z, rcpn(sc), X, b, w);
    } else {
        Gptr<float> GS = uni_g(x_sums_mut<HID, MT>(x_out_));
        quant_cols<HID, MT, WV>(z, rcpn(sc), X, GS, b, w);
    }
    if (w == 0 && lane == 0) sc_out[b] = sc;
}

template <int HID, int MT, int WV, bool HALF, bool I4 = false>
__global__ void __launch_bounds__(WV * 32) k_read128_swiglu_quant(
    const float* part_, const u32* x_in_, u32* x_out_, int n_valid) {
    __shared__ float red_[WV];
    read128_swiglu_quant_body<HID, MT, WV, HALF, I4>(part_, x_in_, x_out_, n_valid, rfl((int)blockIdx.x), (LdsReal*)red_);
}

template <int HID0, int HID1, int MT, int WV, bool HALF, bool I4 = false>
__global__ void __launch_bounds__(WV * 32) k_read128_swiglu_quant_pair(
    const float* part0_, u32* x_out0_, const float* part1_, u32* x_out1_,
    const u32* x_in_, int n_valid) {
    __shared__ float red_[WV];
    const int b = rfl((int)blockIdx.x);
    if (rfl((int)blockIdx.y) != 0) {
        read128_swiglu_quant_body<HID1, MT, WV, HALF, I4>(part1_, x_in_, x_out1_, n_valid, b, (LdsReal*)red_);
    } else {
        read128_swiglu_quant_body<HID0, MT, WV, HALF, I4>(part0_, x_in_, x_out0_, n_valid, b, (LdsReal*)red_);
    }
}

template <int HID0, int HID1, int MT, int WV, bool HALF, bool I4 = false, bool PLAN = false>
__global__ void __launch_bounds__(WV * 32) k_read128_ready_quant_pair(
    const float* part0_, u32* x_out0_, const float* part1_, u32* x_out1_, const float* mid_, float least, int n_valid) {
    __shared__ float red_[WV];
    const int b = rfl((int)blockIdx.x);
    if (rfl((int)blockIdx.y) != 0) {
        read128_swiglu_quant_body<HID1, MT, WV, HALF, I4, true, PLAN>(part1_, nullptr, x_out1_, n_valid, b, (LdsReal*)red_, mid_ + HID0, least);
    } else {
        read128_swiglu_quant_body<HID0, MT, WV, HALF, I4, true, PLAN>(part0_, nullptr, x_out0_, n_valid, b, (LdsReal*)red_, mid_, least);
    }
}

template <int MT, bool LOCAL>
FORGE_FI void read128_attn_prep_body(
    const float* raw_, const float* xs_, const u64* inc_, const u32* pos_, const u32* page_table_,
    u32* Q_, u32* K_, u32* V_, float* qf_, float* meta_, int n_valid, int ring, int pool_pages) {
    constexpr int JOBS_PER_TOK = kQHHalf + 2 * kKVHHalf;
    const int j = rfl((int)(blockIdx.x * 8u + (threadIdx.x >> 5)));
    if (j >= n_valid * JOBS_PER_TOK) return;
    const int b = rfl(j / JOBS_PER_TOK);
    const int kind_h = rfl(j % JOBS_PER_TOK);
    const int lane = lane_id();
    const float f = ((const float FORGE_AS4*)uni(xs_))[b];
    const int at = kind_h < kQHHalf ? kind_h * kHD : kind_h == kQHHalf ? kQHHalf * kHD : (kQHHalf + 1) * kHD;
    const Gptr<const float> raw = uni_g(raw_) + (size_t)b * (size_t)kAHalf + (size_t)at;
    float x[4];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = raw[i * 32 + lane] * f;
        ss = fmaf(x[i], x[i], ss);
    }
    if (kind_h <= kQHHalf) {
        const float n = rsqn(fmaf(wsum32(ss), 1.f / (float)kHD, 1e-5f));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= n;
        if constexpr (LOCAL) {
            const u32 p = ((const u32 FORGE_AS4*)uni(pos_))[b];
            const Gptr<const u64> inc = uni_g(inc_);
#pragma unroll
            for (int i = 0; i < 2; ++i) rope_pair(x[i], x[i + 2], rope_turn(p, inc[i * 32 + lane]));
        }
    }
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(x[i]));
    m = fmaxf(wmax32(m), 1.0e-20f);
    const float k = 127.f * rcpn(m);
    if (kind_h < kQHHalf) {
        Gptr<u32> Q = uni_g(Q_);
        Gptr<float> qf = uni_g(qf_);
        const u32 base = (u32)(b * kQHHalf + kind_h) * 32u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = i * 32 + lane;
            const u32 b0 = (u32)(int)__builtin_rintf(x[i] * k) & 255u;
            const u32 p16 = b0 | ((u32)xlane<1>((int)b0) << 8);
            const u32 p32 = p16 | ((u32)xlane<2>((int)p16) << 16);
            if ((lane & 3) == 0) Q[base + (u32)(d >> 2)] = p32;
        }
        if (lane == 0) qf[(size_t)b * (size_t)kQHHalf + (size_t)kind_h] = m * (kLog2e / 127.f) * kScore;
        return;
    }
    const u32 p = ((const u32 FORGE_AS4*)uni(pos_))[b];
    const u32 lp = p / (u32)kPage;
    const u32 in_p = p % (u32)kPage;
    u32 slot = 0u;
    if constexpr (LOCAL) {
        slot = p % (u32)ring;
    } else {
        if ((int)lp >= pool_pages) return;
        const u32 phys = ((const u32 FORGE_AS4*)uni(page_table_))[lp];
        slot = phys * (u32)kPage + in_p;
    }
    Gptr<float> meta = uni_g(meta_);
    if (kind_h == kQHHalf) {
        Gptr<u32> K = uni_g(K_);
        const size_t base = (size_t)slot * 32u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = i * 32 + lane;
            const u32 b0 = (u32)(int)__builtin_rintf(x[i] * k) & 255u;
            const u32 p16 = b0 | ((u32)xlane<1>((int)b0) << 8);
            const u32 p32 = p16 | ((u32)xlane<2>((int)p16) << 16);
            if ((lane & 3) == 0) K[base + (size_t)(d >> 2)] = p32;
        }
        if (lane == 0) meta[meta_at(slot, 0)] = m * (1.f / 127.f);
    } else {
        Gptr<uint8_t> Vb = (Gptr<uint8_t>)uni(V_);
        const size_t base = ((size_t)(slot / 4u) * (size_t)kHD) * 4u + (size_t)(slot % 4u);
#pragma unroll
        for (int i = 0; i < 4; ++i) Vb[base + (size_t)(i * 32 + lane) * 4u] = (uint8_t)(int)__builtin_rintf(x[i] * k);
        if (lane == 0) {
            meta[meta_at(slot, 1)] = log2n(m);
            meta[meta_at(slot, 2)] = 127.f * rcpn(m);
        }
    }
}

template <int MT, bool LOCAL>
__global__ void __launch_bounds__(256) k_read128_attn_prep(
    const float* raw_, const float* xs_, const u64* inc_, const u32* pos_, const u32* page_table_,
    u32* Q_, u32* K_, u32* V_, float* qf_, float* meta_, int n_valid, int ring, int pool_pages) {
    read128_attn_prep_body<MT, LOCAL>(raw_, xs_, inc_, pos_, page_table_, Q_, K_, V_, qf_, meta_, n_valid, ring, pool_pages);
}

template <int MT, bool LOCAL>
__global__ void __launch_bounds__(256) k_read128_attn_prep_pair(
    const float* raw0_, u32* Q0_, u32* K0_, u32* V0_, float* qf0_, float* meta0_,
    const float* raw1_, u32* Q1_, u32* K1_, u32* V1_, float* qf1_, float* meta1_,
    const float* xs_, const u64* inc_, const u32* pos_, const u32* page_table_,
    int n_valid, int ring, int pool_pages) {
    const bool h1 = rfl((int)blockIdx.y) != 0;
    read128_attn_prep_body<MT, LOCAL>(
        h1 ? raw1_ : raw0_, xs_, inc_, pos_, page_table_,
        h1 ? Q1_ : Q0_, h1 ? K1_ : K0_, h1 ? V1_ : V0_, h1 ? qf1_ : qf0_, h1 ? meta1_ : meta0_,
        n_valid, ring, pool_pages);
}

template <int BM, int HPG>
constexpr int flash_i8_threads = (BM * HPG <= 64) ? 256 : 512;

template <int MT, int BM, int HPG, bool LOCAL>
FORGE_FI void read128_flash_i8_body(
    const u32* K_, const u32* V_, const u32* Q_, const float* meta_, const float* qf_,
    const u32* page_table_, const u32* pos_, float* part_, float2* zr_,
    int n_valid, int ring, int win, int pool_pages, int splits,
    LdsWord* lK, LdsWord* lV, LdsReal* lMs, LdsReal* lMl, LdsReal* lIv,
    LdsWord* lEw, LdsReal* lF, LdsReal* lMc) {
    constexpr int NT = flash_i8_threads<BM, HPG>;
    constexpr int NW = NT / 32;
    constexpr int SUBS = NT / (BM * HPG);
    constexpr int QW = 32 / SUBS;
    constexpr int WPT = NW / BM;
    constexpr int HPW = HPG / WPT;
    constexpr int KV_LOADS = (kPage * 32) / (NT * 4);
    static_assert((BM == 8 || BM == 16) && (HPG == 8 || HPG == 16) && kQHHalf % HPG == 0 && MT % BM == 0);
    static_assert((SUBS == 4 || SUBS == 2) && NW % BM == 0 && HPG % WPT == 0 && KV_LOADS >= 1);

    const int tid = (int)threadIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const int tile = rfl((int)blockIdx.x);
    const int split = rfl((int)blockIdx.y);
    const int bt = rfl(tile % (MT / BM));
    const int hg = rfl(tile / (MT / BM));
    const int b0 = rfl(bt * BM);
    const int h0 = rfl(hg * HPG);
    if (b0 >= n_valid) return;

    const Gptr<const u32x4> K4 = (Gptr<const u32x4>)uni_g(K_);
    const Gptr<const u32x4> V4 = (Gptr<const u32x4>)uni_g(V_);
    const Gptr<const u32> Q = uni_g(Q_);
    const Gptr<const float> meta = uni_g(meta_);
    const Gptr<const float> qf = uni_g(qf_);
    const u32 FORGE_AS4* const pt = (const u32 FORGE_AS4*)uni(page_table_);
    const u32 FORGE_AS4* const pos = (const u32 FORGE_AS4*)uni(pos_);

    const int bh = tid / SUBS;
    const int lb = bh / HPG;
    const int lh = bh % HPG;
    const int sub = tid & (SUBS - 1);
    const bool tb_valid = (b0 + lb) < n_valid;
    const u32 pq = tb_valid ? pos[b0 + lb] : 0u;
    const int p_lo = LOCAL ? imax(0, (int)pq - win + 1) : 0;
    const int p_hi = tb_valid ? (int)pq : -1;
    const float cq = tb_valid ? qf[(size_t)(b0 + lb) * (size_t)kQHHalf + (size_t)(h0 + lh)] : 0.f;

    u32 q[QW] = {};
    if (tb_valid) {
        const Gptr<const u32x4> qp = (Gptr<const u32x4>)(Q + ((size_t)(b0 + lb) * (size_t)kQHHalf + (size_t)(h0 + lh)) * 32u + (size_t)(sub * QW));
#pragma unroll
        for (int i = 0; i < QW / 4; ++i) {
            const u32x4 vq = qp[i];
            q[i * 4 + 0] = vq.x;
            q[i * 4 + 1] = vq.y;
            q[i * 4 + 2] = vq.z;
            q[i * 4 + 3] = vq.w;
        }
    }

    int lo_min = 0x7fffffff;
    int lo_max = 0;
    int hi_max = 0;
    int hi_min = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        if (b0 + i < n_valid) {
            const int pi = (int)pos[b0 + i];
            const int li = LOCAL ? imax(0, pi - win + 1) : 0;
            lo_min = imin(lo_min, li);
            lo_max = imax(lo_max, li);
            hi_max = imax(hi_max, pi);
            hi_min = imin(hi_min, pi);
        }
    }
    const int p_first = rfl(lo_min / kPage);
    const int p_last = rfl(hi_max / kPage);
    const int n_pages = rfl(p_last - p_first + 1);
    const int i0 = rfl(split * n_pages / splits);
    const int i1 = rfl((split + 1) * n_pages / splits);
    const bool all_toks_valid = (b0 + BM) <= n_valid;

    const int wb = rfl(w / WPT);
    const int wh = rfl((w % WPT) * HPW);

    float R = kBlind;
    float z = 0.f;
    float acc[HPW][4];
#pragma unroll
    for (int h = 0; h < HPW; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[h][c] = 0.f;

    u32x4 FORGE_AS3* const lK4 = (u32x4 FORGE_AS3*)lK;
    u32x4 FORGE_AS3* const lV4 = (u32x4 FORGE_AS3*)lV;

#pragma nounroll
    for (int pi = i0; pi < i1; ++pi) {
        const int lp = rfl(p_first + pi);
        int phys_page = 0;
        if constexpr (LOCAL) {
            phys_page = rfl((int)(((u32)lp * (u32)kPage) % (u32)ring) / kPage);
        } else {
            phys_page = rfl(lp < pool_pages ? (int)pt[lp] : 0);
        }
        const size_t k_base4 = (size_t)phys_page * (size_t)(kPage * 8);
        const size_t v_base4 = (size_t)phys_page * (size_t)(kQuads * (kHD / 4));
#pragma unroll
        for (int i = 0; i < KV_LOADS; ++i) lK4[tid + i * NT] = K4[k_base4 + (size_t)(tid + i * NT)];
#pragma unroll
        for (int i = 0; i < KV_LOADS; ++i) lV4[tid + i * NT] = V4[v_base4 + (size_t)(tid + i * NT)];
        if (tid < kPage) {
            const u32 slot = (u32)(phys_page * kPage + tid);
            lMs[tid] = meta[meta_at(slot, 0)];
            lMl[tid] = meta[meta_at(slot, 1)];
            lIv[tid] = meta[meta_at(slot, 2)];
        }
        lds_barrier();

        const int page_tok0 = lp * kPage;
        const bool full_page = all_toks_valid && (page_tok0 >= lo_max) && (page_tok0 + kPage - 1 <= hi_min);

#pragma nounroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const int s0 = q4 * 16;
            float l[16];
            float M = kBlind;
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                const f32x4 ms4 = *(const f32x4 FORGE_AS3*)(lMs + s0 + jb * 4);
                const f32x4 ml4 = *(const f32x4 FORGE_AS3*)(lMl + s0 + jb * 4);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = jb * 4 + jj;
                    const int s = s0 + j;
                    const u32x4 FORGE_AS3* const kp = (const u32x4 FORGE_AS3*)(lK + s * 32 + sub * QW);
                    int dot = 0;
#pragma unroll
                    for (int c4 = 0; c4 < QW / 4; ++c4) {
                        const u32x4 kq = kp[c4];
                        dot = dot4(kq.x, q[c4 * 4 + 0], dot);
                        dot = dot4(kq.y, q[c4 * 4 + 1], dot);
                        dot = dot4(kq.z, q[c4 * 4 + 2], dot);
                        dot = dot4(kq.w, q[c4 * 4 + 3], dot);
                    }
                    dot += xlane<1>(dot);
                    if constexpr (SUBS == 4) dot += xlane<2>(dot);
                    float val;
                    if (full_page) {
                        val = fmaf((float)dot * ms4[jj], cq, ml4[jj]);
                    } else {
                        const int tok = page_tok0 + s;
                        const bool seen = tb_valid && tok >= p_lo && tok <= p_hi;
                        val = seen ? fmaf((float)dot * ms4[jj], cq, ml4[jj]) : kBlind;
                    }
                    l[j] = val;
                    M = fmaxf(M, val);
                }
            }
            const bool valid = full_page || (M > -1.0e20f);
            const float new_R = valid ? fmaxf(R, M) : R;
            const float f_old = valid ? (R > -1.0e20f ? exp2n(R - new_R) : 0.f) : 1.f;
            const float mc = valid ? exp2n(M - new_R) : 0.f;
            const float up = kTopWeight - fmaxf(M, -1.0e20f);
            float zc_part = 0.f;
            if constexpr (SUBS == 4) {
                const f32x4 iv4 = *(const f32x4 FORGE_AS3*)(lIv + s0 + sub * 4);
                u32 ew = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j = sub * 4 + k;
                    const float r = valid ? __builtin_rintf(exp2n(l[j] + up)) : 0.f;
                    ew = __builtin_amdgcn_cvt_pk_u8_f32(r, (u32)k, ew);
                    zc_part = fmaf(r, iv4[k], zc_part);
                }
                zc_part += xlanef<1>(zc_part);
                zc_part += xlanef<2>(zc_part);
                lEw[bh * 4 + sub] = ew;
            } else {
                const f32x4 iv0 = *(const f32x4 FORGE_AS3*)(lIv + s0 + sub * 8);
                const f32x4 iv1 = *(const f32x4 FORGE_AS3*)(lIv + s0 + sub * 8 + 4);
                u32 ew0 = 0u, ew1 = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float r0 = valid ? __builtin_rintf(exp2n(l[sub * 8 + k] + up)) : 0.f;
                    ew0 = __builtin_amdgcn_cvt_pk_u8_f32(r0, (u32)k, ew0);
                    zc_part = fmaf(r0, iv0[k], zc_part);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float r1 = valid ? __builtin_rintf(exp2n(l[sub * 8 + 4 + k] + up)) : 0.f;
                    ew1 = __builtin_amdgcn_cvt_pk_u8_f32(r1, (u32)k, ew1);
                    zc_part = fmaf(r1, iv1[k], zc_part);
                }
                zc_part += xlanef<1>(zc_part);
                lEw[bh * 4 + sub * 2 + 0] = ew0;
                lEw[bh * 4 + sub * 2 + 1] = ew1;
            }
            if (sub == 0) {
                lF[bh] = f_old;
                lMc[bh] = mc;
                z = fmaf(mc, zc_part, z * f_old);
                R = new_R;
            }
            lds_barrier();

            if (b0 + wb < n_valid) {
                u32x4 v[4];
                const u32x4 FORGE_AS3* const vp = (const u32x4 FORGE_AS3*)(lV + q4 * 4 * kHD + lane * 4);
#pragma unroll
                for (int qu = 0; qu < 4; ++qu) v[qu] = vp[qu * (kHD / 4)];
#pragma unroll
                for (int h = 0; h < HPW; ++h) {
                    const int idx = wb * HPG + wh + h;
                    const float fo = lF[idx];
                    const float mo = lMc[idx];
                    const u32x4 ewq = *(const u32x4 FORGE_AS3*)(lEw + idx * 4);
                    int ih[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int qu = 0; qu < 4; ++qu) {
                        ih[0] = dot4(v[qu].x, ewq[qu], ih[0]);
                        ih[1] = dot4(v[qu].y, ewq[qu], ih[1]);
                        ih[2] = dot4(v[qu].z, ewq[qu], ih[2]);
                        ih[3] = dot4(v[qu].w, ewq[qu], ih[3]);
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[h][c] = fmaf(mo, (float)ih[c], acc[h][c] * fo);
                    FORGE_PIN();
                }
            }
            lds_barrier();
        }
    }

    Gptr<float> part = uni_g(part_);
    Gptr<f32x2> zr = uni_g((f32x2*)zr_);
    if (b0 + wb < n_valid) {
#pragma unroll
        for (int h = 0; h < HPW; ++h) {
            const size_t at = ((size_t)split * (size_t)MT + (size_t)(b0 + wb)) * (size_t)kQHHalf + (size_t)(h0 + wh + h);
            *(Gptr<f32x4>)(part + at * (size_t)kHD + (size_t)(lane * 4)) = f32x4{acc[h][0], acc[h][1], acc[h][2], acc[h][3]};
        }
    }
    if (sub == 0 && tb_valid) {
        const size_t at = ((size_t)split * (size_t)MT + (size_t)(b0 + lb)) * (size_t)kQHHalf + (size_t)(h0 + lh);
        zr[at] = f32x2{z, R};
    }
}

template <int MT, int BM, int HPG, bool LOCAL>
__global__ void __launch_bounds__((flash_i8_threads<BM, HPG>)) k_read128_flash_i8(
    const u32* K_, const u32* V_, const u32* Q_, const float* meta_, const float* qf_,
    const u32* page_table_, const u32* pos_, float* part_, float2* zr_,
    int n_valid, int ring, int win, int pool_pages, int splits) {
    __shared__ __attribute__((aligned(16))) u32 lK_[kPage * 32];
    __shared__ __attribute__((aligned(16))) u32 lV_[kQuads * kHD];
    __shared__ __attribute__((aligned(16))) float lMs_[kPage];
    __shared__ __attribute__((aligned(16))) float lMl_[kPage];
    __shared__ __attribute__((aligned(16))) float lIv_[kPage];
    __shared__ __attribute__((aligned(16))) u32 lEw_[BM * HPG * 4];
    __shared__ float lF_[BM * HPG];
    __shared__ float lMc_[BM * HPG];
    read128_flash_i8_body<MT, BM, HPG, LOCAL>(
        K_, V_, Q_, meta_, qf_, page_table_, pos_, part_, zr_,
        n_valid, ring, win, pool_pages, splits,
        (LdsWord*)lK_, (LdsWord*)lV_, (LdsReal*)lMs_, (LdsReal*)lMl_, (LdsReal*)lIv_,
        (LdsWord*)lEw_, (LdsReal*)lF_, (LdsReal*)lMc_);
}

template <int MT, int BM, int HPG, bool LOCAL>
__global__ void __launch_bounds__((flash_i8_threads<BM, HPG>)) k_read128_flash_i8_pair(
    const u32* K0_, const u32* V0_, const u32* Q0_, const float* meta0_, const float* qf0_, float* part0_, float2* zr0_,
    const u32* K1_, const u32* V1_, const u32* Q1_, const float* meta1_, const float* qf1_, float* part1_, float2* zr1_,
    const u32* page_table_, const u32* pos_,
    int n_valid, int ring, int win, int pool_pages, int splits) {
    __shared__ __attribute__((aligned(16))) u32 lK_[kPage * 32];
    __shared__ __attribute__((aligned(16))) u32 lV_[kQuads * kHD];
    __shared__ __attribute__((aligned(16))) float lMs_[kPage];
    __shared__ __attribute__((aligned(16))) float lMl_[kPage];
    __shared__ __attribute__((aligned(16))) float lIv_[kPage];
    __shared__ __attribute__((aligned(16))) u32 lEw_[BM * HPG * 4];
    __shared__ float lF_[BM * HPG];
    __shared__ float lMc_[BM * HPG];
    const bool h1 = rfl((int)blockIdx.z) != 0;
    read128_flash_i8_body<MT, BM, HPG, LOCAL>(
        h1 ? K1_ : K0_, h1 ? V1_ : V0_, h1 ? Q1_ : Q0_, h1 ? meta1_ : meta0_, h1 ? qf1_ : qf0_,
        page_table_, pos_, h1 ? part1_ : part0_, h1 ? zr1_ : zr0_,
        n_valid, ring, win, pool_pages, splits,
        (LdsWord*)lK_, (LdsWord*)lV_, (LdsReal*)lMs_, (LdsReal*)lMl_, (LdsReal*)lIv_,
        (LdsWord*)lEw_, (LdsReal*)lF_, (LdsReal*)lMc_);
}

#ifdef __HIP_DEVICE_COMPILE__
#define FORGE_R128_WAVES(lo, hi) __attribute__((amdgpu_waves_per_eu(lo, hi)))
#else
#define FORGE_R128_WAVES(lo, hi)
#endif

FORGE_FI int dot4_z(u32 a, u32 b) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(FORGE_LANES)
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return dot4(a, b, 0);
#endif
}

template <int MT, int BM, int NW, bool LOCAL, int QBUFS = 2>
FORGE_FI void read128_flash_i8_pipe_bm_body(
    const u32* K_, const u32* V_, const u32* Q_, const float* meta_, const float* qf_,
    const u32* page_table_, const u32* pos_, float* part_, float2* zr_,
    int n_valid, int ring, int win, int pool_pages, int splits,
    LdsWord* lK, LdsWord* lV, LdsReal* lMeta, LdsWord* lEw, LdsReal* lFMc) {
    constexpr int HPG = 16;
    constexpr int NT = NW * 32;
    constexpr int SUBS = NT / (BM * HPG);
    constexpr int QW = 32 / SUBS;
    constexpr int WPT = NW / BM;
    constexpr int HPW = HPG / WPT;
    static_assert((NT == 512 || NT == 1024) && (SUBS == 4 || SUBS == 2) && (QBUFS == 2 || QBUFS == 4) && NT == BM * HPG * SUBS && NW % BM == 0);

    const int tid = (int)threadIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const int tile = rfl((int)blockIdx.x);
    const int split = rfl((int)blockIdx.y);
    const int bt = rfl(tile % (MT / BM));
    const int hg = rfl(tile / (MT / BM));
    const int b0 = rfl(bt * BM);
    const int h0 = rfl(hg * HPG);
    if (b0 >= n_valid) return;

    const Gptr<const u32x4> K4 = (Gptr<const u32x4>)uni_g(K_);
    const Gptr<const u32x4> V4 = (Gptr<const u32x4>)uni_g(V_);
    const Gptr<const u32> Q = uni_g(Q_);
    const Gptr<const f32x4> meta4 = (Gptr<const f32x4>)uni_g(meta_);
    const Gptr<const float> qf = uni_g(qf_);
    const u32 FORGE_AS4* const pt = (const u32 FORGE_AS4*)uni(page_table_);
    const u32 FORGE_AS4* const pos = (const u32 FORGE_AS4*)uni(pos_);

    const int bh = tid / SUBS;
    const int lb = bh / HPG;
    const int lh = bh % HPG;
    const int sub = tid & (SUBS - 1);
    const bool tb_valid = (b0 + lb) < n_valid;
    const u32 pq = tb_valid ? pos[b0 + lb] : 0u;
    const int p_lo = LOCAL ? imax(0, (int)pq - win + 1) : 0;
    const int p_hi = tb_valid ? (int)pq : -1;
    const float cq = tb_valid ? qf[(size_t)(b0 + lb) * (size_t)kQHHalf + (size_t)(h0 + lh)] : 0.f;

    u32 q[QW] = {};
    if (tb_valid) {
        const Gptr<const u32x4> qp = (Gptr<const u32x4>)(Q + ((size_t)(b0 + lb) * (size_t)kQHHalf + (size_t)(h0 + lh)) * 32u + (size_t)(sub * QW));
#pragma unroll
        for (int i = 0; i < QW / 4; ++i) {
            const u32x4 vq = qp[i];
            q[i * 4 + 0] = vq.x;
            q[i * 4 + 1] = vq.y;
            q[i * 4 + 2] = vq.z;
            q[i * 4 + 3] = vq.w;
        }
    }

    int lo_min = 0x7fffffff;
    int lo_max = 0;
    int hi_max = 0;
    int hi_min = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        if (b0 + i < n_valid) {
            const int pi = (int)pos[b0 + i];
            const int li = LOCAL ? imax(0, pi - win + 1) : 0;
            lo_min = imin(lo_min, li);
            lo_max = imax(lo_max, li);
            hi_max = imax(hi_max, pi);
            hi_min = imin(hi_min, pi);
        }
    }
    const int p_first = rfl(lo_min / kPage);
    const int p_last = rfl(hi_max / kPage);
    const int n_pages = rfl(p_last - p_first + 1);
    const int i0 = rfl(split * n_pages / splits);
    const int i1 = rfl((split + 1) * n_pages / splits);
    const bool all_toks_valid = (b0 + BM) <= n_valid;

    const int wb = rfl(w / WPT);
    const int wh = rfl((w % WPT) * HPW);

    float R = kBlind;
    float z = 0.f;
    float acc[HPW][4];
#pragma unroll
    for (int h = 0; h < HPW; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[h][c] = 0.f;

    if (i0 < i1) {
        u32x4 FORGE_AS3* const lK4 = (u32x4 FORGE_AS3*)lK;
        u32x4 FORGE_AS3* const lV4 = (u32x4 FORGE_AS3*)lV;
        f32x4 FORGE_AS3* const lMeta4 = (f32x4 FORGE_AS3*)lMeta;
        LdsReal* const lMs = lMeta;
        LdsReal* const lMl = lMeta + kPage;
        LdsReal* const lIv = lMeta + 2 * kPage;
        const bool meta_active = (tid < kPage) && ((tid & 6) != 6);
        const int meta_dst4 = ((tid >> 1) & 3) * 16 + (tid >> 3) * 2 + (tid & 1);
        const Gptr<const u32x4> KV4_split = (w < 16) ? K4 : V4;
        u32x4 FORGE_AS3* const lKV4_split = (w < 16) ? lK4 : lV4;

        const auto phys_of = [&](int lp) __attribute__((always_inline)) -> int {
            if constexpr (LOCAL) {
                return rfl((int)(((u32)lp * (u32)kPage) % (u32)ring) / kPage);
            } else {
                return rfl(lp < pool_pages ? (int)pt[lp] : 0);
            }
        };

        const auto load_page_lds = [&](int phys) __attribute__((always_inline)) {
            if constexpr (NT == 512) {
                const size_t kb = (size_t)phys * (size_t)(kPage * 8) + (size_t)tid;
                const u32x4 k0 = K4[kb];
                const u32x4 v0 = V4[kb];
                const f32x4 m0 = meta4[(size_t)phys * 64u + (size_t)(tid & 63)];
                lK4[tid] = k0;
                lV4[tid] = v0;
                if (meta_active) lMeta4[meta_dst4] = m0;
            } else {
                const size_t kb = (size_t)phys * (size_t)(kPage * 8) + (size_t)(tid & 511);
                const u32x4 kv0 = KV4_split[kb];
                const f32x4 m0 = meta4[(size_t)phys * 64u + (size_t)(tid & 63)];
                lKV4_split[tid & 511] = kv0;
                if (meta_active) lMeta4[meta_dst4] = m0;
            }
            lds_barrier();
        };

        const auto score_quarter = [&](int q4, int qbuf, int page_tok0, bool full_page) __attribute__((always_inline)) {
            const int s0 = q4 * 16;
            LdsWord* const lEw_b = lEw + qbuf * (BM * HPG * 4);
            f32x2 FORGE_AS3* const lFMc_b = (f32x2 FORGE_AS3*)lFMc + qbuf * (BM * HPG);
            const f32x4 FORGE_AS3* const ms4_p = (const f32x4 FORGE_AS3*)(lMs + s0);
            const f32x4 FORGE_AS3* const ml4_p = (const f32x4 FORGE_AS3*)(lMl + s0);
            float M = kBlind;
            float zc_part = 0.f;

            if constexpr (SUBS == 4) {
                const u32x4 FORGE_AS3* const km[4] = {
                    (const u32x4 FORGE_AS3*)(lK + (s0 + (sub ^ 0) * 4) * 32 + sub * QW),
                    (const u32x4 FORGE_AS3*)(lK + (s0 + (sub ^ 2) * 4) * 32 + sub * QW),
                    (const u32x4 FORGE_AS3*)(lK + (s0 + (sub ^ 1) * 4) * 32 + sub * QW),
                    (const u32x4 FORGE_AS3*)(lK + (s0 + (sub ^ 3) * 4) * 32 + sub * QW)
                };
                int dot_my[4];
                int dj0 = 0, dj1 = 0;
                u32x4 ka0 = km[0][0];
                u32x4 ka1 = km[0][1];
                u32x4 kb0{}, kb1{};
#pragma unroll
                for (int step = 0; step < 16; ++step) {
                    const int jb = step & 3;
                    const int k = step >> 2;
                    const u32x4 c0 = (step & 1) ? kb0 : ka0;
                    const u32x4 c1 = (step & 1) ? kb1 : ka1;
                    u32x4& n0 = (step & 1) ? ka0 : kb0;
                    u32x4& n1 = (step & 1) ? ka1 : kb1;
                    if (step + 1 < 16) {
                        const int njb = (step + 1) & 3;
                        const int nk_idx = (step + 1) >> 2;
                        n0 = km[njb][nk_idx * 8 + 0];
                        n1 = km[njb][nk_idx * 8 + 1];
                    }
                    FORGE_PIN();
                    int dot = dot4_z(c0.x, q[0]);
                    dot = dot4(c0.y, q[1], dot);
                    dot = dot4(c0.z, q[2], dot);
                    dot = dot4(c0.w, q[3], dot);
                    dot = dot4(c1.x, q[4], dot);
                    dot = dot4(c1.y, q[5], dot);
                    dot = dot4(c1.z, q[6], dot);
                    dot = dot4(c1.w, q[7], dot);
                    if (jb == 0) {
                        dj0 = dot;
                    } else if (jb == 1) {
                        dj0 += xlane<2>(dot);
                    } else if (jb == 2) {
                        dj1 = dot;
                    } else {
                        const int p1 = dj1 + xlane<2>(dot);
                        dot_my[k] = dj0 + xlane<1>(p1);
                    }
                    FORGE_PIN();
                }
                const f32x4 ms_my = ms4_p[sub];
                const f32x4 ml_my = ml4_p[sub];
                float l_my[4];
                if (full_page) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) l_my[k] = fmaf((float)dot_my[k] * ms_my[k], cq, ml_my[k]);
                } else {
                    const int base_tok = page_tok0 + s0 + sub * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int tok = base_tok + k;
                        const bool seen = tb_valid && tok >= p_lo && tok <= p_hi;
                        l_my[k] = seen ? fmaf((float)dot_my[k] * ms_my[k], cq, ml_my[k]) : kBlind;
                    }
                }
                M = fmaxf(fmaxf(l_my[0], l_my[1]), fmaxf(l_my[2], l_my[3]));
                M = fmaxf(M, xlanef<1>(M));
                M = fmaxf(M, xlanef<2>(M));
                const bool valid = full_page || (M > -1.0e20f);
                const float new_R = valid ? fmaxf(R, M) : R;
                const float f_old = valid ? (R > -1.0e20f ? exp2n(R - new_R) : 0.f) : 1.f;
                const float mc = valid ? exp2n(M - new_R) : 0.f;
                const float up = kTopWeight - fmaxf(M, -1.0e20f);
                const f32x4 iv4 = *(const f32x4 FORGE_AS3*)(lIv + s0 + sub * 4);
                u32 ew = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float r = valid ? __builtin_rintf(exp2n(l_my[k] + up)) : 0.f;
                    ew = __builtin_amdgcn_cvt_pk_u8_f32(r, (u32)k, ew);
                    zc_part = fmaf(r, iv4[k], zc_part);
                }
                zc_part += xlanef<1>(zc_part);
                zc_part += xlanef<2>(zc_part);
                lEw_b[bh * 4 + sub] = ew;
                if (sub == 0) {
                    lFMc_b[bh] = f32x2{f_old, mc};
                    z = fmaf(mc, zc_part, z * f_old);
                    R = new_R;
                }
            } else {
                const u32x4 FORGE_AS3* const km0 = (const u32x4 FORGE_AS3*)(lK + (s0 + sub * 8) * 32 + sub * QW);
                const u32x4 FORGE_AS3* const km1 = (const u32x4 FORGE_AS3*)(lK + (s0 + (sub ^ 1) * 8) * 32 + sub * QW);
                const int base_tok0 = page_tok0 + s0 + sub * 8;
                float l_lo[4], l_hi[4];
                {
                    int dot_h[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        int d_my = 0;
                        {
                            u32x4 ck = km0[p * 8 + 0];
                            FORGE_PIN();
                            d_my = dot4_z(ck.x, q[0]);
                            d_my = dot4(ck.y, q[1], d_my);
                            d_my = dot4(ck.z, q[2], d_my);
                            d_my = dot4(ck.w, q[3], d_my);
                            FORGE_PIN();
                            ck = km0[p * 8 + 1];
                            FORGE_PIN();
                            d_my = dot4(ck.x, q[4], d_my);
                            d_my = dot4(ck.y, q[5], d_my);
                            d_my = dot4(ck.z, q[6], d_my);
                            d_my = dot4(ck.w, q[7], d_my);
                            FORGE_PIN();
                            ck = km0[p * 8 + 2];
                            FORGE_PIN();
                            d_my = dot4(ck.x, q[8], d_my);
                            d_my = dot4(ck.y, q[9], d_my);
                            d_my = dot4(ck.z, q[10], d_my);
                            d_my = dot4(ck.w, q[11], d_my);
                            FORGE_PIN();
                            ck = km0[p * 8 + 3];
                            FORGE_PIN();
                            d_my = dot4(ck.x, q[12], d_my);
                            d_my = dot4(ck.y, q[13], d_my);
                            d_my = dot4(ck.z, q[14], d_my);
                            d_my = dot4(ck.w, q[15], d_my);
                            FORGE_PIN();
                        }
                        int d_ot = 0;
                        {
                            u32x4 hk = km1[p * 8 + 0];
                            FORGE_PIN();
                            d_ot = dot4_z(hk.x, q[0]);
                            d_ot = dot4(hk.y, q[1], d_ot);
                            d_ot = dot4(hk.z, q[2], d_ot);
                            d_ot = dot4(hk.w, q[3], d_ot);
                            FORGE_PIN();
                            hk = km1[p * 8 + 1];
                            FORGE_PIN();
                            d_ot = dot4(hk.x, q[4], d_ot);
                            d_ot = dot4(hk.y, q[5], d_ot);
                            d_ot = dot4(hk.z, q[6], d_ot);
                            d_ot = dot4(hk.w, q[7], d_ot);
                            FORGE_PIN();
                            hk = km1[p * 8 + 2];
                            FORGE_PIN();
                            d_ot = dot4(hk.x, q[8], d_ot);
                            d_ot = dot4(hk.y, q[9], d_ot);
                            d_ot = dot4(hk.z, q[10], d_ot);
                            d_ot = dot4(hk.w, q[11], d_ot);
                            FORGE_PIN();
                            hk = km1[p * 8 + 3];
                            FORGE_PIN();
                            d_ot = dot4(hk.x, q[12], d_ot);
                            d_ot = dot4(hk.y, q[13], d_ot);
                            d_ot = dot4(hk.z, q[14], d_ot);
                            d_ot = dot4(hk.w, q[15], d_ot);
                            FORGE_PIN();
                        }
                        dot_h[p] = d_my + xlane<1>(d_ot);
                        FORGE_PIN();
                    }
                    const f32x4 ms0 = ms4_p[sub * 2 + 0];
                    const f32x4 ml0 = ml4_p[sub * 2 + 0];
                    FORGE_PIN();
                    if (full_page) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) l_lo[k] = fmaf((float)dot_h[k] * ms0[k], cq, ml0[k]);
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int tok0 = base_tok0 + k;
                            const bool seen0 = tb_valid && tok0 >= p_lo && tok0 <= p_hi;
                            l_lo[k] = seen0 ? fmaf((float)dot_h[k] * ms0[k], cq, ml0[k]) : kBlind;
                        }
                    }
                    FORGE_PIN();
                }
                {
                    int dot_h[4];
#pragma unroll
                    for (int p = 4; p < 8; ++p) {
                        int d_my = 0;
                        {
                            u32x4 ck = km0[p * 8 + 0];
                            FORGE_PIN();
                            d_my = dot4_z(ck.x, q[0]);
                            d_my = dot4(ck.y, q[1], d_my);
                            d_my = dot4(ck.z, q[2], d_my);
                            d_my = dot4(ck.w, q[3], d_my);
                            FORGE_PIN();
                            ck = km0[p * 8 + 1];
                            FORGE_PIN();
                            d_my = dot4(ck.x, q[4], d_my);
                            d_my = dot4(ck.y, q[5], d_my);
                            d_my = dot4(ck.z, q[6], d_my);
                            d_my = dot4(ck.w, q[7], d_my);
                            FORGE_PIN();
                            ck = km0[p * 8 + 2];
                            FORGE_PIN();
                            d_my = dot4(ck.x, q[8], d_my);
                            d_my = dot4(ck.y, q[9], d_my);
                            d_my = dot4(ck.z, q[10], d_my);
                            d_my = dot4(ck.w, q[11], d_my);
                            FORGE_PIN();
                            ck = km0[p * 8 + 3];
                            FORGE_PIN();
                            d_my = dot4(ck.x, q[12], d_my);
                            d_my = dot4(ck.y, q[13], d_my);
                            d_my = dot4(ck.z, q[14], d_my);
                            d_my = dot4(ck.w, q[15], d_my);
                            FORGE_PIN();
                        }
                        int d_ot = 0;
                        {
                            u32x4 hk = km1[p * 8 + 0];
                            FORGE_PIN();
                            d_ot = dot4_z(hk.x, q[0]);
                            d_ot = dot4(hk.y, q[1], d_ot);
                            d_ot = dot4(hk.z, q[2], d_ot);
                            d_ot = dot4(hk.w, q[3], d_ot);
                            FORGE_PIN();
                            hk = km1[p * 8 + 1];
                            FORGE_PIN();
                            d_ot = dot4(hk.x, q[4], d_ot);
                            d_ot = dot4(hk.y, q[5], d_ot);
                            d_ot = dot4(hk.z, q[6], d_ot);
                            d_ot = dot4(hk.w, q[7], d_ot);
                            FORGE_PIN();
                            hk = km1[p * 8 + 2];
                            FORGE_PIN();
                            d_ot = dot4(hk.x, q[8], d_ot);
                            d_ot = dot4(hk.y, q[9], d_ot);
                            d_ot = dot4(hk.z, q[10], d_ot);
                            d_ot = dot4(hk.w, q[11], d_ot);
                            FORGE_PIN();
                            hk = km1[p * 8 + 3];
                            FORGE_PIN();
                            d_ot = dot4(hk.x, q[12], d_ot);
                            d_ot = dot4(hk.y, q[13], d_ot);
                            d_ot = dot4(hk.z, q[14], d_ot);
                            d_ot = dot4(hk.w, q[15], d_ot);
                            FORGE_PIN();
                        }
                        dot_h[p - 4] = d_my + xlane<1>(d_ot);
                        FORGE_PIN();
                    }
                    const f32x4 ms1 = ms4_p[sub * 2 + 1];
                    const f32x4 ml1 = ml4_p[sub * 2 + 1];
                    FORGE_PIN();
                    if (full_page) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) l_hi[k] = fmaf((float)dot_h[k] * ms1[k], cq, ml1[k]);
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int tok1 = base_tok0 + 4 + k;
                            const bool seen1 = tb_valid && tok1 >= p_lo && tok1 <= p_hi;
                            l_hi[k] = seen1 ? fmaf((float)dot_h[k] * ms1[k], cq, ml1[k]) : kBlind;
                        }
                    }
                    FORGE_PIN();
                }
                M = fmaxf(fmaxf(fmaxf(l_lo[0], l_lo[1]), fmaxf(l_lo[2], l_lo[3])),
                          fmaxf(fmaxf(l_hi[0], l_hi[1]), fmaxf(l_hi[2], l_hi[3])));
                M = fmaxf(M, xlanef<1>(M));
                const bool valid = full_page || (M > -1.0e20f);
                const float new_R = valid ? fmaxf(R, M) : R;
                const float f_old = valid ? (R > -1.0e20f ? exp2n(R - new_R) : 0.f) : 1.f;
                const float mc = valid ? exp2n(M - new_R) : 0.f;
                const float up = kTopWeight - fmaxf(M, -1.0e20f);
                const f32x4 iv0 = *(const f32x4 FORGE_AS3*)(lIv + s0 + sub * 8);
                u32 ew0 = 0u;
                float zc0 = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float r0 = valid ? __builtin_rintf(exp2n(l_lo[k] + up)) : 0.f;
                    ew0 = __builtin_amdgcn_cvt_pk_u8_f32(r0, (u32)k, ew0);
                    zc0 = fmaf(r0, iv0[k], zc0);
                }
                lEw_b[bh * 4 + sub * 2 + 0] = ew0;
                FORGE_PIN();
                const f32x4 iv1 = *(const f32x4 FORGE_AS3*)(lIv + s0 + sub * 8 + 4);
                u32 ew1 = 0u;
                float zc1 = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float r1 = valid ? __builtin_rintf(exp2n(l_hi[k] + up)) : 0.f;
                    ew1 = __builtin_amdgcn_cvt_pk_u8_f32(r1, (u32)k, ew1);
                    zc1 = fmaf(r1, iv1[k], zc1);
                }
                zc_part = zc0 + zc1;
                zc_part += xlanef<1>(zc_part);
                lEw_b[bh * 4 + sub * 2 + 1] = ew1;
                if (sub == 0) {
                    lFMc_b[bh] = f32x2{f_old, mc};
                    z = fmaf(mc, zc_part, z * f_old);
                    R = new_R;
                }
            }
        };

        const auto mix_quarter = [&](int q4, int qbuf) __attribute__((always_inline)) {
            if (b0 + wb < n_valid) {
                LdsWord* const lEw_b = lEw + qbuf * (BM * HPG * 4);
                f32x2 FORGE_AS3* const lFMc_b = (f32x2 FORGE_AS3*)lFMc + qbuf * (BM * HPG);
                const u32x4 FORGE_AS3* const vp = (const u32x4 FORGE_AS3*)(lV + q4 * 4 * kHD + lane * 4);
                const int idx0 = wb * HPG + wh;
                const u32x4 FORGE_AS3* const lEw4_w = (const u32x4 FORGE_AS3*)lEw_b + idx0;
                const f32x2 FORGE_AS3* const lFMc_w = lFMc_b + idx0;
                if constexpr (HPW <= 8) {
                    u32x4 v[4];
#pragma unroll
                    for (int qu = 0; qu < 4; ++qu) v[qu] = vp[qu * (kHD / 4)];
                    f32x2 fmc_c = lFMc_w[0];
                    u32x4 ewq_c = lEw4_w[0];
                    f32x2 fmc_n{};
                    u32x4 ewq_n{};
#pragma unroll
                    for (int h = 0; h < HPW; ++h) {
                        if (h + 1 < HPW) {
                            fmc_n = lFMc_w[h + 1];
                            ewq_n = lEw4_w[h + 1];
                        }
                        FORGE_PIN();
                        int ih0 = dot4_z(v[0].x, ewq_c[0]);
                        int ih1 = dot4_z(v[0].y, ewq_c[0]);
                        int ih2 = dot4_z(v[0].z, ewq_c[0]);
                        int ih3 = dot4_z(v[0].w, ewq_c[0]);
#pragma unroll
                        for (int qu = 1; qu < 4; ++qu) {
                            ih0 = dot4(v[qu].x, ewq_c[qu], ih0);
                            ih1 = dot4(v[qu].y, ewq_c[qu], ih1);
                            ih2 = dot4(v[qu].z, ewq_c[qu], ih2);
                            ih3 = dot4(v[qu].w, ewq_c[qu], ih3);
                        }
                        acc[h][0] = fmaf(fmc_c.y, (float)ih0, acc[h][0] * fmc_c.x);
                        acc[h][1] = fmaf(fmc_c.y, (float)ih1, acc[h][1] * fmc_c.x);
                        acc[h][2] = fmaf(fmc_c.y, (float)ih2, acc[h][2] * fmc_c.x);
                        acc[h][3] = fmaf(fmc_c.y, (float)ih3, acc[h][3] * fmc_c.x);
                        if (h + 1 < HPW) {
                            fmc_c = fmc_n;
                            ewq_c = ewq_n;
                        }
                        FORGE_PIN();
                    }
                } else {
                    for (int h = 0; h < HPW; ++h) {
                        const u32x4 ewq_c = lEw4_w[h];
                        const u32x4 vq0 = vp[0];
                        FORGE_PIN();
                        int ih0 = dot4_z(vq0.x, ewq_c[0]);
                        int ih1 = dot4_z(vq0.y, ewq_c[0]);
                        int ih2 = dot4_z(vq0.z, ewq_c[0]);
                        int ih3 = dot4_z(vq0.w, ewq_c[0]);
                        FORGE_PIN();
#pragma unroll
                        for (int qu = 1; qu < 4; ++qu) {
                            const u32x4 vq = vp[qu * (kHD / 4)];
                            FORGE_PIN();
                            ih0 = dot4(vq.x, ewq_c[qu], ih0);
                            ih1 = dot4(vq.y, ewq_c[qu], ih1);
                            ih2 = dot4(vq.z, ewq_c[qu], ih2);
                            ih3 = dot4(vq.w, ewq_c[qu], ih3);
                            FORGE_PIN();
                        }
                        const f32x2 fmc_c = lFMc_w[h];
                        acc[h][0] = fmaf(fmc_c.y, (float)ih0, acc[h][0] * fmc_c.x);
                        acc[h][1] = fmaf(fmc_c.y, (float)ih1, acc[h][1] * fmc_c.x);
                        acc[h][2] = fmaf(fmc_c.y, (float)ih2, acc[h][2] * fmc_c.x);
                        acc[h][3] = fmaf(fmc_c.y, (float)ih3, acc[h][3] * fmc_c.x);
                        FORGE_PIN();
                    }
                }
            }
        };

        const auto run_quarters = [&](int cur_lp) __attribute__((always_inline)) {
            const int page_tok0 = cur_lp * kPage;
            const bool full_page = all_toks_valid && (page_tok0 >= lo_max) && (page_tok0 + kPage - 1 <= hi_min);
            if constexpr (QBUFS == 4) {
#pragma nounroll
                for (int q4 = 0; q4 < 4; ++q4) score_quarter(q4, q4, page_tok0, full_page);
                lds_barrier();
#pragma nounroll
                for (int q4 = 0; q4 < 4; ++q4) mix_quarter(q4, q4);
            } else {
#pragma nounroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    score_quarter(q4, q4 & 1, page_tok0, full_page);
                    lds_barrier();
                    mix_quarter(q4, q4 & 1);
                }
            }
        };

        int cur_lp = rfl(p_first + i0);
        load_page_lds(phys_of(cur_lp));

#pragma nounroll
        for (int pi = i0; pi < i1 - 1; ++pi) {
            const int next_lp = rfl(cur_lp + 1);
            const int next_phys = phys_of(next_lp);
            if constexpr (NT == 512 && BM == 8) {
                const size_t nkb = (size_t)next_phys * (size_t)(kPage * 8) + (size_t)tid;
                const u32x4 nk = K4[nkb];
                const u32x4 nv = V4[nkb];
                const f32x4 nm = meta4[(size_t)next_phys * 64u + (size_t)(tid & 63)];
                FORGE_PIN();
                run_quarters(cur_lp);
                lds_barrier();
                lK4[tid] = nk;
                lV4[tid] = nv;
                if (meta_active) lMeta4[meta_dst4] = nm;
            } else if constexpr (NT == 512) {
                const u32x4 nk = K4[(size_t)next_phys * (size_t)(kPage * 8) + (size_t)tid];
                FORGE_PIN();
                run_quarters(cur_lp);
                lds_barrier();
                lK4[tid] = nk;
                lV4[tid] = V4[(size_t)next_phys * (size_t)(kPage * 8) + (size_t)tid];
                if (meta_active) lMeta4[meta_dst4] = meta4[(size_t)next_phys * 64u + (size_t)(tid & 63)];
            } else if constexpr (BM == 16) {
                const size_t nkb = (size_t)next_phys * (size_t)(kPage * 8) + (size_t)(tid & 511);
                const u32x4 nkv = KV4_split[nkb];
                const f32x4 nm = meta4[(size_t)next_phys * 64u + (size_t)(tid & 63)];
                FORGE_PIN();
                run_quarters(cur_lp);
                lds_barrier();
                lKV4_split[tid & 511] = nkv;
                if (meta_active) lMeta4[meta_dst4] = nm;
            } else {
                const size_t nkb = (size_t)next_phys * (size_t)(kPage * 8) + (size_t)(tid & 511);
                const u32x4 nkv = KV4_split[nkb];
                FORGE_PIN();
                run_quarters(cur_lp);
                lds_barrier();
                lKV4_split[tid & 511] = nkv;
                if (meta_active) lMeta4[meta_dst4] = meta4[(size_t)next_phys * 64u + (size_t)(tid & 63)];
            }
            lds_barrier();
            cur_lp = next_lp;
        }
        run_quarters(cur_lp);
    }

    Gptr<float> part = uni_g(part_);
    Gptr<f32x2> zr = uni_g((f32x2*)zr_);
    if (b0 + wb < n_valid) {
#pragma unroll
        for (int h = 0; h < HPW; ++h) {
            const size_t at = ((size_t)split * (size_t)MT + (size_t)(b0 + wb)) * (size_t)kQHHalf + (size_t)(h0 + wh + h);
            *(Gptr<f32x4>)(part + at * (size_t)kHD + (size_t)(lane * 4)) = f32x4{acc[h][0], acc[h][1], acc[h][2], acc[h][3]};
        }
    }
    if ((lane_id() & (SUBS - 1)) == 0) {
        const int bh_end = ((w << 5) | lane_id()) / SUBS;
        const int lb_end = bh_end / HPG;
        const int lh_end = bh_end % HPG;
        if (b0 + lb_end < n_valid) {
            const size_t at = ((size_t)split * (size_t)MT + (size_t)(b0 + lb_end)) * (size_t)kQHHalf + (size_t)(h0 + lh_end);
            zr[at] = f32x2{z, R};
        }
    }
}

template <int MT, bool LOCAL, int QBUFS = 2>
__global__ void __launch_bounds__(512) FORGE_R128_WAVES(8, 8) k_read128_flash_i8_pipe_pair(
    const u32* K0_, const u32* V0_, const u32* Q0_, const float* meta0_, const float* qf0_, float* part0_, float2* zr0_,
    const u32* K1_, const u32* V1_, const u32* Q1_, const float* meta1_, const float* qf1_, float* part1_, float2* zr1_,
    const u32* page_table_, const u32* pos_,
    int n_valid, int ring, int win, int pool_pages, int splits) {
    __shared__ __attribute__((aligned(16))) u32 lK_[kPage * 32];
    __shared__ __attribute__((aligned(16))) u32 lV_[kQuads * kHD];
    __shared__ __attribute__((aligned(16))) float lMeta_[3 * kPage];
    __shared__ __attribute__((aligned(16))) u32 lEw_[QBUFS * 8 * 16 * 4];
    __shared__ __attribute__((aligned(16))) float lFMc_[QBUFS * 8 * 16 * 2];
    const bool h1 = rfl((int)blockIdx.z) != 0;
    read128_flash_i8_pipe_bm_body<MT, 8, 16, LOCAL, QBUFS>(
        h1 ? K1_ : K0_, h1 ? V1_ : V0_, h1 ? Q1_ : Q0_, h1 ? meta1_ : meta0_, h1 ? qf1_ : qf0_,
        page_table_, pos_, h1 ? part1_ : part0_, h1 ? zr1_ : zr0_,
        n_valid, ring, win, pool_pages, splits,
        (LdsWord*)lK_, (LdsWord*)lV_, (LdsReal*)lMeta_, (LdsWord*)lEw_, (LdsReal*)lFMc_);
}

template <int MT>
__global__ void __launch_bounds__(512) FORGE_R128_WAVES(8, 8) k_read128_flash_i8_pipe_bm16_512_pair(
    const u32* K0_, const u32* V0_, const u32* Q0_, const float* meta0_, const float* qf0_, float* part0_, float2* zr0_,
    const u32* K1_, const u32* V1_, const u32* Q1_, const float* meta1_, const float* qf1_, float* part1_, float2* zr1_,
    const u32* page_table_, const u32* pos_,
    int n_valid, int ring, int win, int pool_pages, int splits) {
    __shared__ __attribute__((aligned(16))) u32 lK_[kPage * 32];
    __shared__ __attribute__((aligned(16))) u32 lV_[kQuads * kHD];
    __shared__ __attribute__((aligned(16))) float lMeta_[3 * kPage];
    __shared__ __attribute__((aligned(16))) u32 lEw_[2 * 16 * 16 * 4];
    __shared__ __attribute__((aligned(16))) float lFMc_[2 * 16 * 16 * 2];
    const bool h1 = rfl((int)blockIdx.z) != 0;
    read128_flash_i8_pipe_bm_body<MT, 16, 16, false, 2>(
        h1 ? K1_ : K0_, h1 ? V1_ : V0_, h1 ? Q1_ : Q0_, h1 ? meta1_ : meta0_, h1 ? qf1_ : qf0_,
        page_table_, pos_, h1 ? part1_ : part0_, h1 ? zr1_ : zr0_,
        n_valid, ring, win, pool_pages, splits,
        (LdsWord*)lK_, (LdsWord*)lV_, (LdsReal*)lMeta_, (LdsWord*)lEw_, (LdsReal*)lFMc_);
}

template <int MT, int BM>
__global__ void __launch_bounds__(1024) FORGE_R128_WAVES(8, 8) k_read128_flash_i8_pipe_wide_pair(
    const u32* K0_, const u32* V0_, const u32* Q0_, const float* meta0_, const float* qf0_, float* part0_, float2* zr0_,
    const u32* K1_, const u32* V1_, const u32* Q1_, const float* meta1_, const float* qf1_, float* part1_, float2* zr1_,
    const u32* page_table_, const u32* pos_,
    int n_valid, int ring, int win, int pool_pages, int splits) {
    __shared__ __attribute__((aligned(16))) u32 lK_[kPage * 32];
    __shared__ __attribute__((aligned(16))) u32 lV_[kQuads * kHD];
    __shared__ __attribute__((aligned(16))) float lMeta_[3 * kPage];
    __shared__ __attribute__((aligned(16))) u32 lEw_[2 * BM * 16 * 4];
    __shared__ __attribute__((aligned(16))) float lFMc_[2 * BM * 16 * 2];
    const bool h1 = rfl((int)blockIdx.z) != 0;
    read128_flash_i8_pipe_bm_body<MT, BM, 32, false, 2>(
        h1 ? K1_ : K0_, h1 ? V1_ : V0_, h1 ? Q1_ : Q0_, h1 ? meta1_ : meta0_, h1 ? qf1_ : qf0_,
        page_table_, pos_, h1 ? part1_ : part0_, h1 ? zr1_ : zr0_,
        n_valid, ring, win, pool_pages, splits,
        (LdsWord*)lK_, (LdsWord*)lV_, (LdsReal*)lMeta_, (LdsWord*)lEw_, (LdsReal*)lFMc_);
}

template <int MT, int WV, bool HALF, bool I4 = false, bool PLAN = false, bool UNIT_XS = false>
__global__ void __launch_bounds__(WV * 32) k_read128_attn_fin_pair(
    const float* part0_, const float2* zr0_, const float* raw0_,
    const float* part1_, const float2* zr1_, const float* raw1_,
    const float* xs_, u32* x_out_, int splits, int n_valid,
    const float* gate_s0_ = nullptr, const float* gate_s1_ = nullptr, int gate_split_row = 1 << 30, int gate_split_stride = 0) {
    typedef Cols<kOIn, WV> C;
    static_assert(kOIn == kQH * kHD && kOIn == 4096);
    __shared__ float red_[WV];
    LdsReal* const red = (LdsReal*)red_;
    const int b = rfl((int)blockIdx.x);
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    Gptr<u32> X = uni_g(x_out_);
    Gptr<float> sc_out = uni_g(x_scale_mut<kOIn, MT>(x_out_));
    if (b >= n_valid) {
#pragma unroll
        for (int i = 0; i < C::NG; ++i) {
            if (C::on(i, w)) {
                const int g = C::group(i, w);
                if constexpr (I4) {
                    zero_group_i4<kOIn, MT, PLAN>(X, g, b, lane);
                } else {
                    Gptr<float> GS = uni_g(x_sums_mut<kOIn, MT>(x_out_));
                    const u32 at = (u32)(g * 64 + lane * 2) * (u32)MT + (u32)b;
                    X[at] = 0u;
                    X[at + (u32)MT] = 0u;
                    if (lane == 0) GS[(size_t)g * (size_t)MT + (size_t)b] = 0.f;
                }
            }
        }
        if (w == 0 && lane == 0) sc_out[b] = 5.9604645e-8f;
        return;
    }
    const float fxs = UNIT_XS ? 1.f : ((const float FORGE_AS4*)uni(xs_))[b];
    float y[C::NG][8];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) y[i][k] = 0.f;
        if (C::on(i, w)) {
            const int c0 = C::group(i, w) * 256 + lane * 8;
            const int hd = c0 / kHD;
            const int d0 = c0 % kHD;
            const int half = hd >= kQHHalf ? 1 : 0;
            const int h = hd & (kQHHalf - 1);
            const Gptr<const float> part = uni_g(half ? part1_ : part0_);
            const Gptr<const f32x2> zr = uni_g((const f32x2*)(half ? zr1_ : zr0_));
            const Gptr<const float> raw = uni_g(half ? raw1_ : raw0_);
            float top = kBlind;
#pragma nounroll
            for (int sp = 0; sp < splits; ++sp) {
                const size_t at = ((size_t)sp * (size_t)MT + (size_t)b) * (size_t)kQHHalf + (size_t)h;
                top = fmaxf(top, zr[at].y);
            }
            float z = 0.f;
#pragma nounroll
            for (int sp = 0; sp < splits; ++sp) {
                const size_t at = ((size_t)sp * (size_t)MT + (size_t)b) * (size_t)kQHHalf + (size_t)h;
                const f32x2 t = zr[at];
                if (t.x > 0.f && top > -1.0e20f) {
                    const float scale = exp2n(t.y - top);
                    float v[8];
                    load8(part + at * (size_t)kHD + d0, v);
                    z = fmaf(scale, t.x, z);
#pragma unroll
                    for (int k = 0; k < 8; ++k) y[i][k] = fmaf(scale, v[k], y[i][k]);
                }
            }
            const float inv_z = z > 0.f ? rcpn(z) : 0.f;
            const int gate_off = (kQHHalf + 2 * kKVHHalf + h) * kHD + d0;
            const int gate_grp = (kQHHalf + 2 * kKVHHalf) * kHD + (C::group(i, w) & 7) * 256;
            float g[8];
            load8(raw + (size_t)b * (size_t)kAHalf + (size_t)gate_off, g);
            if (rfl(gate_grp >= gate_split_row)) {
                const Gptr<const float> gs = uni_g(half ? gate_s1_ : gate_s0_);
                float g2[8];
                load8(gs + (size_t)b * (size_t)gate_split_stride + (size_t)(gate_off - gate_split_row), g2);
#pragma unroll
                for (int k = 0; k < 8; ++k) g[k] += g2[k];
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                y[i][k] = y[i][k] * inv_z * sigmn(UNIT_XS ? g[k] : g[k] * fxs);
                am = fmaxf(am, fabsf(y[i][k]));
            }
        }
    }
    const float sc = input_scale<HALF>(team_max<WV>(am, w, red));
    if constexpr (I4) {
        quant_cols_i4<kOIn, MT, WV, PLAN>(y, rcpn(sc), X, b, w);
    } else {
        Gptr<float> GS = uni_g(x_sums_mut<kOIn, MT>(x_out_));
        quant_cols<kOIn, MT, WV>(y, rcpn(sc), X, GS, b, w);
    }
    if (w == 0 && lane == 0) sc_out[b] = sc;
}

template <int MT>
__global__ void __launch_bounds__(256) k_read128_copy_rows(
    const float* src_, float* dst_, int n_valid, int dim) {
    Gptr<const float> src = uni_g(src_);
    Gptr<float> dst = uni_g(dst_);
    const int i = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    const int total = n_valid * dim;
    if (i >= total) return;
    *(Gptr<f32x4>)(dst + i) = *(Gptr<const f32x4>)(src + i);
}

__global__ void __launch_bounds__(256) k_read128_logits_cap(
    const float* raw_, const float* xs_, float* out_, int rows, int n_valid, int vocab, int offset) {
    Gptr<const float> raw = uni_g(raw_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*)uni(xs_);
    Gptr<float> out = uni_g(out_);
    const int idx = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    if (idx >= n_valid * rows) return;
    const int b = idx / rows;
    const int r = idx % rows;
    const f32x4 v = *(Gptr<const f32x4>)(raw + idx);
    const float f = xs[b] * (kOutMul / kSoftCap);
    f32x4 o;
    o.x = kSoftCap * tanhf(v.x * f);
    o.y = kSoftCap * tanhf(v.y * f);
    o.z = kSoftCap * tanhf(v.z * f);
    o.w = kSoftCap * tanhf(v.w * f);
    *(Gptr<f32x4>)(out + (size_t)b * (size_t)vocab + (size_t)(offset + r)) = o;
}

__global__ void __launch_bounds__(256) k_read128_pack_f16(
    const float* src_, unsigned short* dst_, int words) {
    Gptr<const float> src = uni_g(src_);
    Gptr<unsigned short> dst = uni_g(dst_);
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int i = tid * 8;
    if (i + 7 < words) {
        const Gptr<const f32x4> s4 = (Gptr<const f32x4>)(src + i);
        const f32x4 a = s4[0], b = s4[1];
        const u32x4 packed = {
            pack_f16x2(a.x, a.y),
            pack_f16x2(a.z, a.w),
            pack_f16x2(b.x, b.y),
            pack_f16x2(b.z, b.w)
        };
        Gptr<u32x4> d4 = (Gptr<u32x4>)dst + tid;
#ifdef FORGE_LANES
        *d4 = packed;
#else
        tp::st4((tp::V*)d4, packed);
#endif
        return;
    }
    for (int k = i; k + 1 < words; k += 2) {
        const u32 p2 = pack_f16x2(src[k], src[k + 1]);
        Gptr<u32> d1 = (Gptr<u32>)dst + (k >> 1);
#ifdef FORGE_LANES
        *d1 = p2;
#else
        tp::stv((tp::V*)d1, p2);
#endif
    }
}

__global__ void __launch_bounds__(256) k_read128_unpack_f16(
    const unsigned short* src_, float* dst_, int words) {
    Gptr<const unsigned short> src = uni_g(src_);
    Gptr<float> dst = uni_g(dst_);
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int i = tid * 8;
    if (i + 7 < words) {
        Gptr<const u32x4> s4 = (Gptr<const u32x4>)src + tid;
#ifdef FORGE_LANES
        const u32x4 packed = *s4;
#else
        const u32x4 packed = tp::ld4((tp::V*)s4);
#endif
        float x0, x1, x2, x3, x4, x5, x6, x7;
        unpack_f16x2(packed.x, x0, x1);
        unpack_f16x2(packed.y, x2, x3);
        unpack_f16x2(packed.z, x4, x5);
        unpack_f16x2(packed.w, x6, x7);
        Gptr<f32x4> d4 = (Gptr<f32x4>)(dst + i);
        d4[0] = f32x4{x0, x1, x2, x3};
        d4[1] = f32x4{x4, x5, x6, x7};
        return;
    }
    for (int k = i; k + 1 < words; k += 2) {
        Gptr<const u32> s1 = (Gptr<const u32>)src + (k >> 1);
#ifdef FORGE_LANES
        const u32 p2 = *s1;
#else
        const u32 p2 = tp::ldv((tp::V*)s1);
#endif
        float a, b;
        unpack_f16x2(p2, a, b);
        dst[k] = a;
        dst[k + 1] = b;
    }
}

__global__ void __launch_bounds__(256) k_read128_unpack_f16_pos(
    const unsigned short* src_, float* dst_, const u32* pos_src_, u32* pos_dst_, int words, int n_pos) {
    Gptr<const unsigned short> src = uni_g(src_);
    Gptr<float> dst = uni_g(dst_);
    Gptr<const u32> pos_src = uni_g(pos_src_);
    Gptr<u32> pos_dst = uni_g(pos_dst_);
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (tid * 4 < n_pos) {
        Gptr<const u32x4> ps = (Gptr<const u32x4>)pos_src + tid;
#ifdef FORGE_LANES
        ((Gptr<u32x4>)pos_dst)[tid] = *ps;
#else
        ((Gptr<u32x4>)pos_dst)[tid] = tp::ld4((tp::V*)ps);
#endif
    }
    const int i = tid * 8;
    if (i + 7 < words) {
        Gptr<const u32x4> s4 = (Gptr<const u32x4>)src + tid;
#ifdef FORGE_LANES
        const u32x4 packed = *s4;
#else
        const u32x4 packed = tp::ld4((tp::V*)s4);
#endif
        float x0, x1, x2, x3, x4, x5, x6, x7;
        unpack_f16x2(packed.x, x0, x1);
        unpack_f16x2(packed.y, x2, x3);
        unpack_f16x2(packed.z, x4, x5);
        unpack_f16x2(packed.w, x6, x7);
        Gptr<f32x4> d4 = (Gptr<f32x4>)(dst + i);
        d4[0] = f32x4{x0, x1, x2, x3};
        d4[1] = f32x4{x4, x5, x6, x7};
        return;
    }
    for (int k = i; k + 1 < words; k += 2) {
        Gptr<const u32> s1 = (Gptr<const u32>)src + (k >> 1);
#ifdef FORGE_LANES
        const u32 p2 = *s1;
#else
        const u32 p2 = tp::ldv((tp::V*)s1);
#endif
        float a, b;
        unpack_f16x2(p2, a, b);
        dst[k] = a;
        dst[k + 1] = b;
    }
}

__global__ void __launch_bounds__(256) k_read128_unpack_f32_pos(
    const float* src_, float* dst_, const u32* pos_src_, u32* pos_dst_, int words, int n_pos) {
    Gptr<const float> src = uni_g(src_);
    Gptr<float> dst = uni_g(dst_);
    Gptr<const u32> pos_src = uni_g(pos_src_);
    Gptr<u32> pos_dst = uni_g(pos_dst_);
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (tid * 4 < n_pos) {
        Gptr<const u32x4> ps = (Gptr<const u32x4>)pos_src + tid;
#ifdef FORGE_LANES
        ((Gptr<u32x4>)pos_dst)[tid] = *ps;
#else
        ((Gptr<u32x4>)pos_dst)[tid] = tp::ld4((tp::V*)ps);
#endif
    }
    const int i = tid * 4;
    if (i + 3 < words) {
        Gptr<const u32x4> s4 = (Gptr<const u32x4>)src + tid;
#ifdef FORGE_LANES
        const u32x4 v = *s4;
#else
        const u32x4 v = tp::ld4((tp::V*)s4);
#endif
        ((Gptr<u32x4>)dst)[tid] = v;
    }
}

__global__ void __launch_bounds__(256) k_read128_pack_w12b(
    const float* src_, u32* codes_, unsigned short* scales_, int words) {
    Gptr<const float> src = uni_g(src_);
    Gptr<u32> codes = uni_g(codes_);
    Gptr<unsigned short> scales = uni_g(scales_);
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int i = tid * 8;
    if (i + 7 >= words) return;
    const Gptr<const f32x4> s4 = (Gptr<const f32x4>)(src + i);
    const f32x4 a = s4[0], b = s4[1];
    const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) am = fmaxf(am, fabsf(x[k]));
    am = fmaxf(am, xlanef<1>(am));
    am = fmaxf(am, xlanef<2>(am));
    const uint16_t sb = wire12b::group_scale_bf16(am, true);
    const float sc = wire12b::bf16_to_f32(sb);
    const float inv = sc > 0.f ? (1.0f / sc) : 0.f;
    int32_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k] = wire12b::quant_q12(x[k], inv);
    u32 w0, w1, w2;
    wire12b::join8(q, w0, w1, w2);
    Gptr<u32> cd = codes + tid * 3;
    Gptr<unsigned short> sd = scales;
#ifdef FORGE_LANES
    cd[0] = w0;
    cd[1] = w1;
    cd[2] = w2;
    if ((lane_id() & 3) == 0) sd[tid >> 2] = sb;
#else
    tp::stv((tp::V*)(cd + 0), w0);
    tp::stv((tp::V*)(cd + 1), w1);
    tp::stv((tp::V*)(cd + 2), w2);
    const u32 sb_other = (u32)xlane<4>((int)sb);
    if ((lane_id() & 7) == 0) {
        Gptr<u32> sd2 = (Gptr<u32>)sd + (tid >> 3);
        tp::stv((tp::V*)sd2, (u32)sb | (sb_other << 16));
    }
#endif
}

__global__ void __launch_bounds__(256) k_read128_unpack_w12b_pos(
    const u32* codes_, const unsigned short* scales_, float* dst_,
    const u32* pos_src_, u32* pos_dst_, int words, int n_pos) {
    Gptr<const u32> codes = uni_g(codes_);
    Gptr<const unsigned short> scales = uni_g(scales_);
    Gptr<float> dst = uni_g(dst_);
    Gptr<const u32> pos_src = uni_g(pos_src_);
    Gptr<u32> pos_dst = uni_g(pos_dst_);
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (tid * 4 < n_pos && pos_src && pos_dst) {
        Gptr<const u32x4> ps = (Gptr<const u32x4>)pos_src + tid;
#ifdef FORGE_LANES
        ((Gptr<u32x4>)pos_dst)[tid] = *ps;
#else
        ((Gptr<u32x4>)pos_dst)[tid] = tp::ld4((tp::V*)ps);
#endif
    }
    const int i = tid * 8;
    if (i + 7 >= words) return;
    Gptr<const u32> cs = codes + tid * 3;
    Gptr<const u32> ss2 = (Gptr<const u32>)scales + (tid >> 3);
#ifdef FORGE_LANES
    const u32 w0 = cs[0], w1 = cs[1], w2 = cs[2];
    const u32 sp = *ss2;
#else
    const u32 w0 = tp::ldv((tp::V*)(cs + 0));
    const u32 w1 = tp::ldv((tp::V*)(cs + 1));
    const u32 w2 = tp::ldv((tp::V*)(cs + 2));
    const u32 sp = tp::ldv((tp::V*)ss2);
#endif
    const uint16_t sb = (uint16_t)(((tid >> 2) & 1) ? (sp >> 16) : (sp & 0xFFFFu));
    const float sc = wire12b::bf16_to_f32(sb);
    int32_t q[8];
    wire12b::values8(w0, w1, w2, q);
    Gptr<f32x4> d4 = (Gptr<f32x4>)(dst + i);
    d4[0] = f32x4{(float)q[0] * sc, (float)q[1] * sc, (float)q[2] * sc, (float)q[3] * sc};
    d4[1] = f32x4{(float)q[4] * sc, (float)q[5] * sc, (float)q[6] * sc, (float)q[7] * sc};
}

__global__ void __launch_bounds__(32) k_read128_stage_wait(
    unsigned int* flag_, unsigned int want, unsigned int* err_out_, unsigned int max_ticks) {
    if (threadIdx.x) return;
#ifdef FORGE_LANES
    (void)max_ticks;
    if (*flag_ < want) *err_out_ = 1u;
#else
    const u64 t0 = tp::rtc();
    const u64 limit = (u64)max_ticks * 100000ull;
    while (tp::ldv((tp::V*)flag_) < want) {
        if (tp::rtc() - t0 > limit) {
            tp::stv((tp::V*)err_out_, 1u);
            return;
        }
        __builtin_amdgcn_s_sleep(4);
    }
#endif
}

__global__ void __launch_bounds__(32) k_read128_stage_wait_stamp(
    unsigned int* flag_, unsigned int want, unsigned int* err_out_, unsigned int max_ticks, unsigned int* stamp_out_) {
    if (threadIdx.x) return;
#ifdef FORGE_LANES
    (void)max_ticks;
    if (*flag_ < want) *err_out_ = 1u;
    if (stamp_out_) {
        stamp_out_[0] = 0u;
        stamp_out_[1] = 0u;
    }
#else
    const u64 t0 = tp::rtc();
    const u64 limit = (u64)max_ticks * 100000ull;
    while (tp::ldv((tp::V*)flag_) < want) {
        if (tp::rtc() - t0 > limit) {
            tp::stv((tp::V*)err_out_, 1u);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    if (stamp_out_) {
        const u64 t = tp::rtc();
        stamp_out_[0] = (u32)t;
        stamp_out_[1] = (u32)(t >> 32);
    }
#endif
}

__global__ void __launch_bounds__(32) k_read128_stage_signal(
    unsigned int* flag_, unsigned int value) {
    if (threadIdx.x) return;
#ifdef FORGE_LANES
    *flag_ = value;
#else
    FENCE;
    tp::stv((tp::V*)flag_, value);
#endif
}

__global__ void __launch_bounds__(32) k_read128_stage_signal_stamp(
    unsigned int* flag_, unsigned int value, unsigned int* stamp_out_) {
    if (threadIdx.x) return;
#ifdef FORGE_LANES
    if (stamp_out_) {
        stamp_out_[0] = 0u;
        stamp_out_[1] = 0u;
    }
    *flag_ = value;
#else
    if (stamp_out_) {
        const u64 t = tp::rtc();
        stamp_out_[0] = (u32)t;
        stamp_out_[1] = (u32)(t >> 32);
    }
    FENCE;
    tp::stv((tp::V*)flag_, value);
#endif
}

__global__ void __launch_bounds__(32) k_read128_stamp(unsigned int* out_) {
    if (threadIdx.x) return;
#ifndef FORGE_LANES
    const u64 t = tp::rtc();
    out_[0] = (u32)t;
    out_[1] = (u32)(t >> 32);
#else
    out_[0] = 0u;
    out_[1] = 0u;
#endif
}

}
