#pragma once
#include "../../../core/ops/rdna2_moe.cuh"
#include "../../../core/ops/rdna2_attn.cuh"
#include "../../../core/ops/rdna2_norms.cuh"
#include "mistral_shape.hpp"

#ifndef FORGE_LANES
#include "../../../core/transport.cuh"
#endif

namespace forge::mistral::ops {

using forge::Gptr;
using forge::u32;
using forge::u64;
using forge::uni;
using forge::rfl;
using forge::wsum32;
using forge::wmax32;
using forge::ops::Act;
using forge::ops::Codec;
using forge::ops::LdsReal;
using forge::ops::LdsWord;
using forge::ops::PlanHead;
using forge::ops::PlaneCall;
using forge::ops::PlaneShape;
using forge::ops::Score;
using forge::ops::Spot;
using forge::ops::act;
using forge::act_scale;
using forge::xlane;
using forge::xlanef;
using forge::ops::expn;
using forge::ops::f32x4;
using forge::ops::lane_id;
using forge::ops::lds_barrier;
using forge::ops::rcpn;
using forge::ops::rsqn;
using forge::ops::sigmn;
using forge::ops::softplusn;
using forge::ops::u32x2;
using forge::ops::uni_g;

using M5ExpertShape = PlaneShape<Codec::Mxfp4, kLatent, kExpHidden, false>;
static_assert(M5ExpertShape::A_BYTES == kPlaneABytes && M5ExpertShape::B_BYTES == kPlaneBBytes);

#ifdef __HIP_DEVICE_COMPILE__
#define FORGE_M5_WAVES(lo, hi) __attribute__((amdgpu_waves_per_eu(lo, hi)))
#else
#define FORGE_M5_WAVES(lo, hi)
#endif

FORGE_FI float m5_u2f(u32 u) { return __builtin_bit_cast(float, u); }
FORGE_FI u32 m5_f2u(float f) { return __builtin_bit_cast(u32, f); }

FORGE_FI float m5_bf16_to_f32(u32 h) { return m5_u2f(h << 16); }

FORGE_FI u32 m5_f32_to_bf16(float f) {
    u32 u = m5_f2u(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

#ifndef FORGE_M5_KV8
#define FORGE_M5_KV8 0
#endif

constexpr int kKRow = FORGE_M5_KV8 ? kHeadDim / 4 + 4 : kHeadDim / 2;
constexpr int kIKRow = FORGE_M5_KV8 ? kIdxDim / 4 + 4 : kIdxDim / 2;
constexpr int kIKPage = FORGE_M5_KV8 ? 64 * (kIdxDim / 4) + 64 : 64 * (kIdxDim / 2);

#if FORGE_M5_KV8
struct M5Kv8 {
    u32 code, scale;
};

FORGE_FI u32 m5_e4m3_code(float v) {
    const float c = fminf(fmaxf(v, -448.f), 448.f) * (1.f / 256.f);
    const uint16_t h = __builtin_bit_cast(uint16_t, (_Float16) c);
    const uint16_t mag = (uint16_t) (h & 0x7FFFu);
    const uint16_t rnd = mag >= 0x3F00u ? (uint16_t) 0x3F00u : (uint16_t) ((mag + 0x3Fu + ((mag >> 7) & 1u)) & 0x7F80u);
    return ((u32) (h >> 8) & 0x80u) | (u32) (rnd >> 7);
}

FORGE_FI M5Kv8 m5_kv8_pair(float a, float b) {
    float m = fmaxf(fabsf(a), fabsf(b));
    m = fmaxf(m, xlanef<1>(m));
    m = fmaxf(m, xlanef<2>(m));
    m = fmaxf(m, xlanef<4>(m));
    m = fmaxf(m, xlanef<8>(m));
    const float raw = m * (1.f / 448.f);
    u32 e = (m5_f2u(raw) + 0x7FFFFFu) >> 23;
    e = e < 1u ? 1u : (e > 254u ? 254u : e);
    const float inv = raw > 0.f ? m5_u2f((254u - e) << 23) : 0.f;
    return {m5_e4m3_code(a * inv) | (m5_e4m3_code(b * inv) << 8), e};
}

FORGE_FI void m5_kv8_put(Gptr<u32> row, int d2, M5Kv8 k, int dims) {
    ((Gptr<uint16_t>) row)[d2] = (uint16_t) k.code;
    if ((d2 & 15) == 0) ((Gptr<uint8_t>) row)[dims + (d2 >> 4)] = (uint8_t) k.scale;
}

FORGE_FI void m5_ik_page_put(Gptr<u32> pool, size_t slot, int d2, M5Kv8 k) {
    const size_t page = slot >> 6, key = slot & 63u;
    const Gptr<u32> base = pool + page * kIKPage;
    ((Gptr<uint16_t>) (base + (size_t) (d2 >> 3) * 256u + key * 4u))[d2 & 7] = (uint16_t) k.code;
    if ((d2 & 15) == 0) ((Gptr<uint8_t>) (base + 2048u + key))[d2 >> 4] = (uint8_t) k.scale;
}

FORGE_FI float m5_kv8_unit(u32 e) {
    const u32 b = e + 8u;
    return m5_u2f((b > 254u ? 254u : b) << 23);
}

FORGE_FI u32 m5_kv8_half(int k) {
    const u32 h = k >= -14 ? (u32) ((k > 15 ? 15 : k) + 15) << 10 : (k >= -24 ? 1u << (k + 24) : 0u);
    return h | (h << 16);
}
#endif

FORGE_FI float m5_e4m3_raw(u32 c) {
    const uint16_t bits = (uint16_t) (((c & 0x80u) << 8) | ((c & 0x7Fu) << 7));
    return (float) __builtin_bit_cast(_Float16, bits);
}

FORGE_FI void m5_e4m3x4_raw(u32 pk, float& w0, float& w1, float& w2, float& w3) {
    w0 = (float) __builtin_bit_cast(_Float16, (uint16_t) (((pk << 8) & 0x8000u) | ((pk << 7) & 0x3F80u)));
    w1 = (float) __builtin_bit_cast(_Float16, (uint16_t) ((pk & 0x8000u) | ((pk >> 1) & 0x3F80u)));
    w2 = (float) __builtin_bit_cast(_Float16, (uint16_t) (((pk >> 8) & 0x8000u) | ((pk >> 9) & 0x3F80u)));
    w3 = (float) __builtin_bit_cast(_Float16, (uint16_t) (((pk >> 16) & 0x8000u) | ((pk >> 17) & 0x3F80u)));
}

#if FORGE_M5_KV8
FORGE_FI void m5_eight(Gptr<const u32> row, int at, int dims, f32x4& k0, f32x4& k1) {
    const u32x2 w = *(Gptr<const u32x2>) (row + at * 2);
    const float f = m5_kv8_unit((row[dims / 4 + (at >> 4)] >> (((at >> 2) & 3) * 8)) & 255u);
    float a, b, c, d;
    m5_e4m3x4_raw(w.x, a, b, c, d);
    k0 = f32x4{a * f, b * f, c * f, d * f};
    m5_e4m3x4_raw(w.y, a, b, c, d);
    k1 = f32x4{a * f, b * f, c * f, d * f};
}

FORGE_FI void m5_eight_page(Gptr<const u32> pool, size_t phys, int at, f32x4& k0, f32x4& k1) {
    const size_t page = phys >> 6, key = phys & 63u;
    const Gptr<const u32> base = pool + page * kIKPage;
    const u32x2 w = *(Gptr<const u32x2>) (base + (size_t) (at >> 1) * 256u + key * 4u + (size_t) ((at & 1) * 2));
    const float f = m5_kv8_unit((base[2048u + key] >> ((at >> 2) * 8)) & 255u);
    float a, b, c, d;
    m5_e4m3x4_raw(w.x, a, b, c, d);
    k0 = f32x4{a * f, b * f, c * f, d * f};
    m5_e4m3x4_raw(w.y, a, b, c, d);
    k1 = f32x4{a * f, b * f, c * f, d * f};
}
#endif

FORGE_FI float m5_e4m3_to_f32(u32 c) {
    return m5_e4m3_raw(c) * 256.0f;
}

FORGE_FI float m5_pow2_i8(int s) {
    return m5_u2f((u32) (s + 127) << 23);
}

FORGE_FI u32 m5_ordk(float f) {
    const u32 u = m5_f2u(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

FORGE_FI float m5_sigm(float x) {
    return x >= 0.f ? rcpn(1.f + expn(-x)) : expn(x) * rcpn(1.f + expn(x));
}

FORGE_FI float m5_silu(float x) { return x * m5_sigm(x); }

FORGE_FI float m5_softplus(float x) {
    return softplusn(x);
}

FORGE_FI float m5_sqrelu(float v, float clamp) {
    return act<Act::Relu2>(v, clamp);
}

FORGE_FI float m5_sum16(float v) {
    v += xlanef<1>(v);
    v += xlanef<2>(v);
    v += xlanef<4>(v);
    return v + xlanef<8>(v);
}

FORGE_FI void m5_radix_step(LdsWord* hist, LdsWord* p_prefix, LdsWord* p_mask, LdsWord* p_want, int pass, int tid) {
    if (tid < 32) {
        const int b0 = 255 - tid * 8;
        u32 h[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = hist[b0 - k];
        const u32 csum = ((h[0] + h[1]) + (h[2] + h[3])) + ((h[4] + h[5]) + (h[6] + h[7]));
        const u32 w = *p_want;
        const u32 pf = *p_prefix;
        const u32 mk = *p_mask;
        u32 cum = 0u;
        int win = 31;
        bool found = false;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const u32 ci = (u32) __builtin_amdgcn_readlane((int) csum, i);
            if (!found && cum + ci >= w) {
                win = i;
                found = true;
            }
            if (!found) cum += ci;
        }
        if (tid == win) {
            int b = b0;
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                if (cum + h[k] >= w) break;
                cum += h[k];
                --b;
            }
            if (b < 0) b = 0;
            *p_want = w - cum;
            *p_prefix = pf | ((u32) b << (pass * 8));
            *p_mask = mk | (255u << (pass * 8));
        }
    }
}

FORGE_FI void m5_scan256_pair(LdsWord* cgt, LdsWord* ceq, LdsWord* p_total_gt, int tid) {
    if (tid < 32) {
        const int base = tid * 8;
        u32 g[8], q[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            g[k] = cgt[base + k];
            q[k] = ceq[base + k];
        }
        const u32 gs = ((g[0] + g[1]) + (g[2] + g[3])) + ((g[4] + g[5]) + (g[6] + g[7]));
        const u32 qs = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
        u32 goff = 0u, qoff = 0u, gtot = 0u;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const u32 gi = (u32) __builtin_amdgcn_readlane((int) gs, i);
            const u32 qi = (u32) __builtin_amdgcn_readlane((int) qs, i);
            if (i < tid) {
                goff += gi;
                qoff += qi;
            }
            gtot += gi;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            cgt[base + k] = goff;
            ceq[base + k] = qoff;
            goff += g[k];
            qoff += q[k];
        }
        if (tid == 0) *p_total_gt = gtot;
    }
}

FORGE_JOB void rinit_job(const Spot& spot, float* R_, const float* x0_, int dim, int T) {
    const Gptr<float> R = uni_g(R_);
    const Gptr<const float> x0 = uni_g(x0_);
    const int t = rfl(spot.job), tid = spot.tid;
    const int d0 = rfl(dim), nt = rfl(T);
    if (t >= nt) return;
    if ((d0 & 3) == 0) {
        const int d4 = d0 >> 2;
        const Gptr<const f32x4> x4 = (Gptr<const f32x4>) (x0 + (size_t) t * d0);
        const Gptr<f32x4> r0 = (Gptr<f32x4>) (R + (size_t) (t * kStreams + 0) * d0);
        const Gptr<f32x4> r1 = (Gptr<f32x4>) (R + (size_t) (t * kStreams + 1) * d0);
        const Gptr<f32x4> r2 = (Gptr<f32x4>) (R + (size_t) (t * kStreams + 2) * d0);
        for (int i = tid; i < d4; i += 256) {
            const f32x4 v = x4[i];
            r0[i] = v;
            r1[i] = v;
            r2[i] = v;
        }
    } else {
        for (int d = tid; d < d0; d += 256) {
            const float v = x0[(size_t) t * d0 + d];
            R[(size_t) (t * kStreams + 0) * d0 + d] = v;
            R[(size_t) (t * kStreams + 1) * d0 + d] = v;
            R[(size_t) (t * kStreams + 2) * d0 + d] = v;
        }
    }
}

__global__ void __launch_bounds__(256)
k_rinit_m5(float* R_, const float* x0_, int dim, int T) {
    rinit_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, R_, x0_, dim, T);
}

FORGE_JOB void read_job(const Spot& spot, const float* R_, float* o0_, const float* g0_, float* o1_, const float* g1_, float a00, float a01, float a02, float a10, float a11, float a12, int dim, int T, int dual, float eps) {
    LdsReal* const wred = (LdsReal*) (spot.lds);
    const Gptr<const float> R = uni_g(R_);
    const Gptr<float> o0 = uni_g(o0_), o1 = uni_g(o1_);
    const Gptr<const float> g0 = uni_g(g0_), g1 = uni_g(g1_);
    const int t = rfl(spot.job), tid = spot.tid;
    const int warp = tid >> 5, lane = lane_id();
    const int d0 = rfl(dim), nt = rfl(T), two = rfl(dual);
    if (t >= nt) return;
    if ((d0 & 3) == 0 && d0 <= 3072) {
        const int d4 = d0 >> 2;
        const Gptr<const f32x4> r0 = (Gptr<const f32x4>) (R + (size_t) (t * kStreams + 0) * d0);
        const Gptr<const f32x4> r1 = (Gptr<const f32x4>) (R + (size_t) (t * kStreams + 1) * d0);
        const Gptr<const f32x4> r2 = (Gptr<const f32x4>) (R + (size_t) (t * kStreams + 2) * d0);
        f32x4 c0[3], c1[3];
        float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            if (i < d4) {
                const f32x4 s0 = r0[i], s1 = r1[i], s2 = r2[i];
                const f32x4 x0 = {
                    fmaf(a02, s2.x, fmaf(a01, s1.x, a00 * s0.x)),
                    fmaf(a02, s2.y, fmaf(a01, s1.y, a00 * s0.y)),
                    fmaf(a02, s2.z, fmaf(a01, s1.z, a00 * s0.z)),
                    fmaf(a02, s2.w, fmaf(a01, s1.w, a00 * s0.w))};
                c0[k] = x0;
                ss0 = fmaf(x0.w, x0.w, fmaf(x0.z, x0.z, fmaf(x0.y, x0.y, fmaf(x0.x, x0.x, ss0))));
                if (two) {
                    const f32x4 x1 = {
                        fmaf(a12, s2.x, fmaf(a11, s1.x, a10 * s0.x)),
                        fmaf(a12, s2.y, fmaf(a11, s1.y, a10 * s0.y)),
                        fmaf(a12, s2.z, fmaf(a11, s1.z, a10 * s0.z)),
                        fmaf(a12, s2.w, fmaf(a11, s1.w, a10 * s0.w))};
                    c1[k] = x1;
                    ss1 = fmaf(x1.w, x1.w, fmaf(x1.z, x1.z, fmaf(x1.y, x1.y, fmaf(x1.x, x1.x, ss1))));
                }
            }
        }
        ss0 = wsum32(ss0);
        if (two) ss1 = wsum32(ss1);
        if (lane == 0) {
            wred[warp] = ss0;
            if (two) wred[8 + warp] = ss1;
        }
        lds_barrier();
        float tot0 = wred[0], tot1 = two ? wred[8] : 0.f;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            tot0 += wred[i];
            if (two) tot1 += wred[8 + i];
        }
        const float inv_d = 1.0f / (float) d0;
        const float k0 = rsqn(tot0 * inv_d + eps);
        const float k1 = two ? rsqn(tot1 * inv_d + eps) : 0.f;
        const Gptr<f32x4> dst0 = (Gptr<f32x4>) (o0 + (size_t) t * d0);
        const Gptr<const f32x4> gw0 = (Gptr<const f32x4>) g0;
        const Gptr<f32x4> dst1 = (Gptr<f32x4>) (o1 + (size_t) t * d0);
        const Gptr<const f32x4> gw1 = (Gptr<const f32x4>) g1;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            if (i < d4) {
                const f32x4 g4 = gw0[i];
                dst0[i] = f32x4{c0[k].x * k0 * g4.x, c0[k].y * k0 * g4.y, c0[k].z * k0 * g4.z, c0[k].w * k0 * g4.w};
                if (two) {
                    const f32x4 h4 = gw1[i];
                    dst1[i] = f32x4{c1[k].x * k1 * h4.x, c1[k].y * k1 * h4.y, c1[k].z * k1 * h4.z, c1[k].w * k1 * h4.w};
                }
            }
        }
        return;
    }
    float ss0 = 0.f, ss1 = 0.f;
    for (int d = tid; d < d0; d += 256) {
        const float s0 = R[(size_t) (t * kStreams + 0) * d0 + d];
        const float s1 = R[(size_t) (t * kStreams + 1) * d0 + d];
        const float s2 = R[(size_t) (t * kStreams + 2) * d0 + d];
        const float x0 = fmaf(a02, s2, fmaf(a01, s1, a00 * s0));
        ss0 = fmaf(x0, x0, ss0);
        if (two) {
            const float x1 = fmaf(a12, s2, fmaf(a11, s1, a10 * s0));
            ss1 = fmaf(x1, x1, ss1);
        }
    }
    ss0 = wsum32(ss0);
    if (two) ss1 = wsum32(ss1);
    if (lane == 0) {
        wred[warp] = ss0;
        wred[8 + warp] = ss1;
    }
    lds_barrier();
    float tot0 = wred[0], tot1 = wred[8];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        tot0 += wred[i];
        tot1 += wred[8 + i];
    }
    const float k0 = rsqn(tot0 / (float) d0 + eps);
    const float k1 = two ? rsqn(tot1 / (float) d0 + eps) : 0.f;
    for (int d = tid; d < d0; d += 256) {
        const float s0 = R[(size_t) (t * kStreams + 0) * d0 + d];
        const float s1 = R[(size_t) (t * kStreams + 1) * d0 + d];
        const float s2 = R[(size_t) (t * kStreams + 2) * d0 + d];
        const float x0 = fmaf(a02, s2, fmaf(a01, s1, a00 * s0));
        o0[(size_t) t * d0 + d] = x0 * k0 * g0[d];
        if (two) {
            const float x1 = fmaf(a12, s2, fmaf(a11, s1, a10 * s0));
            o1[(size_t) t * d0 + d] = x1 * k1 * g1[d];
        }
    }
}

__global__ void __launch_bounds__(256)
k_read_m5(const float* R_, float* o0_, const float* g0_, float* o1_, const float* g1_,
          float a00, float a01, float a02, float a10, float a11, float a12,
          int dim, int T, int dual, float eps) {
    __shared__ u32 lds[16];
    read_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, R_, o0_, g0_, o1_, g1_, a00, a01, a02, a10, a11, a12, dim, T, dual, eps);
}

FORGE_JOB void write_job(const Spot& spot, float* R_, const float* u_, const float* u2_, float w0, float w1, float w2, float gam0, float gam1, float gam2, int dim, int T, int has_u2) {
    const Gptr<float> R = uni_g(R_);
    const Gptr<const float> u = uni_g(u_), u2 = uni_g(u2_);
    const int t = rfl(spot.job), tid = spot.tid;
    const int d0 = rfl(dim), nt = rfl(T), add2 = rfl(has_u2);
    if (t >= nt) return;
    if ((d0 & 3) == 0) {
        const int d4 = d0 >> 2;
        const Gptr<const f32x4> u4 = (Gptr<const f32x4>) (u + (size_t) t * d0);
        const Gptr<const f32x4> v4 = (Gptr<const f32x4>) (u2 + (size_t) t * d0);
        const Gptr<f32x4> r0 = (Gptr<f32x4>) (R + (size_t) (t * kStreams + 0) * d0);
        const Gptr<f32x4> r1 = (Gptr<f32x4>) (R + (size_t) (t * kStreams + 1) * d0);
        const Gptr<f32x4> r2 = (Gptr<f32x4>) (R + (size_t) (t * kStreams + 2) * d0);
        for (int i = tid; i < d4; i += 256) {
            f32x4 x = u4[i];
            if (add2) {
                const f32x4 y = v4[i];
                x = f32x4{x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w};
            }
            const f32x4 s0 = r0[i], s1 = r1[i], s2 = r2[i];
            r0[i] = f32x4{fmaf(gam0, s0.x, w0 * x.x), fmaf(gam0, s0.y, w0 * x.y), fmaf(gam0, s0.z, w0 * x.z), fmaf(gam0, s0.w, w0 * x.w)};
            r1[i] = f32x4{fmaf(gam1, s1.x, w1 * x.x), fmaf(gam1, s1.y, w1 * x.y), fmaf(gam1, s1.z, w1 * x.z), fmaf(gam1, s1.w, w1 * x.w)};
            r2[i] = f32x4{fmaf(gam2, s2.x, w2 * x.x), fmaf(gam2, s2.y, w2 * x.y), fmaf(gam2, s2.z, w2 * x.z), fmaf(gam2, s2.w, w2 * x.w)};
        }
    } else {
        for (int d = tid; d < d0; d += 256) {
            const float x = u[(size_t) t * d0 + d] + (add2 ? u2[(size_t) t * d0 + d] : 0.f);
            const size_t base = (size_t) (t * kStreams) * d0 + d;
            R[base + (size_t) 0 * d0] = fmaf(gam0, R[base + (size_t) 0 * d0], w0 * x);
            R[base + (size_t) 1 * d0] = fmaf(gam1, R[base + (size_t) 1 * d0], w1 * x);
            R[base + (size_t) 2 * d0] = fmaf(gam2, R[base + (size_t) 2 * d0], w2 * x);
        }
    }
}

__global__ void __launch_bounds__(256)
k_write_m5(float* R_, const float* u_, const float* u2_,
           float w0, float w1, float w2, float gam0, float gam1, float gam2,
           int dim, int T, int has_u2) {
    write_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, R_, u_, u2_, w0, w1, w2, gam0, gam1, gam2, dim, T, has_u2);
}

FORGE_JOB void rms_job(const Spot& spot, const float* in_, float* out_, const float* g_, int n, int T, int is_, int os_, float eps) {
    LdsReal* const wred = (LdsReal*) (spot.lds);
    const Gptr<const float> in = uni_g(in_), g = uni_g(g_);
    const Gptr<float> out = uni_g(out_);
    const int t = rfl(spot.job), tid = spot.tid;
    const int warp = tid >> 5;
    const int nn = rfl(n), nt = rfl(T), istr = rfl(is_), ostr = rfl(os_);
    if (t >= nt) return;
    if (((nn | istr | ostr) & 3) == 0 && nn <= 3072) {
        const int n4 = nn >> 2;
        const Gptr<const f32x4> in4 = (Gptr<const f32x4>) (in + (size_t) t * istr);
        f32x4 cv[3];
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            if (i < n4) {
                const f32x4 v = in4[i];
                cv[k] = v;
                ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
            }
        }
        const float tot = forge::ops::team_sum<8>(ss, warp, (LdsReal*) wred);
        const float scale = rsqn(tot * (1.0f / (float) nn) + eps);
        const Gptr<f32x4> out4 = (Gptr<f32x4>) (out + (size_t) t * ostr);
        const Gptr<const f32x4> g4 = (Gptr<const f32x4>) g;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            if (i < n4) {
                const f32x4 gw = g4[i];
                out4[i] = f32x4{cv[k].x * scale * gw.x, cv[k].y * scale * gw.y, cv[k].z * scale * gw.z, cv[k].w * scale * gw.w};
            }
        }
        return;
    }
    float ss = 0.f;
    for (int d = tid; d < nn; d += 256) {
        const float v = in[(size_t) t * istr + d];
        ss = fmaf(v, v, ss);
    }
    const float k = rsqn(forge::ops::team_sum<8>(ss, warp, (LdsReal*) wred) / (float) nn + eps);
    for (int d = tid; d < nn; d += 256) out[(size_t) t * ostr + d] = in[(size_t) t * istr + d] * k * g[d];
}

__global__ void __launch_bounds__(256)
k_rms_m5(const float* in_, float* out_, const float* g_, int n, int T, int is_, int os_, float eps) {
    __shared__ u32 lds[8];
    rms_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, in_, out_, g_, n, T, is_, os_, eps);
}

FORGE_JOB void ln_job(const Spot& spot, const float* in_, float* out_, const float* g_, const float* b_, int n, int T, int is_, int os_, float eps) {
    LdsReal* const wred = (LdsReal*) (spot.lds);
    const Gptr<const float> in = uni_g(in_), g = uni_g(g_), b = uni_g(b_);
    const Gptr<float> out = uni_g(out_);
    const int t = rfl(spot.job), tid = spot.tid;
    const int warp = tid >> 5;
    const int nn = rfl(n), nt = rfl(T), istr = rfl(is_), ostr = rfl(os_);
    if (t >= nt) return;
    const float inv_n = 1.0f / (float) nn;
    if (((nn | istr | ostr) & 3) == 0 && nn <= 3072) {
        const int n4 = nn >> 2;
        const Gptr<const f32x4> in4 = (Gptr<const f32x4>) (in + (size_t) t * istr);
        f32x4 cv[3];
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            if (i < n4) {
                const f32x4 v = in4[i];
                cv[k] = v;
                s += (v.x + v.y) + (v.z + v.w);
            }
        }
        const float mu = forge::ops::team_sum<8>(s, warp, (LdsReal*) wred) * inv_n;
        lds_barrier();
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            if (i < n4) {
                const float dx = cv[k].x - mu, dy = cv[k].y - mu, dz = cv[k].z - mu, dw = cv[k].w - mu;
                ss = fmaf(dw, dw, fmaf(dz, dz, fmaf(dy, dy, fmaf(dx, dx, ss))));
            }
        }
        const float sc = rsqn(forge::ops::team_sum<8>(ss, warp, (LdsReal*) wred) * inv_n + eps);
        const Gptr<f32x4> out4 = (Gptr<f32x4>) (out + (size_t) t * ostr);
        const Gptr<const f32x4> g4 = (Gptr<const f32x4>) g;
        const Gptr<const f32x4> b4 = (Gptr<const f32x4>) b;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            if (i < n4) {
                const f32x4 gw = g4[i], bw = b4[i];
                out4[i] = f32x4{
                    fmaf((cv[k].x - mu) * sc, gw.x, bw.x),
                    fmaf((cv[k].y - mu) * sc, gw.y, bw.y),
                    fmaf((cv[k].z - mu) * sc, gw.z, bw.z),
                    fmaf((cv[k].w - mu) * sc, gw.w, bw.w)};
            }
        }
        return;
    }
    float s = 0.f;
    for (int d = tid; d < nn; d += 256) s += in[(size_t) t * istr + d];
    const float mu = forge::ops::team_sum<8>(s, warp, (LdsReal*) wred) * inv_n;
    lds_barrier();
    float ss = 0.f;
    for (int d = tid; d < nn; d += 256) {
        const float x = in[(size_t) t * istr + d] - mu;
        ss = fmaf(x, x, ss);
    }
    const float sc = rsqn(forge::ops::team_sum<8>(ss, warp, (LdsReal*) wred) * inv_n + eps);
    for (int d = tid; d < nn; d += 256) out[(size_t) t * ostr + d] = (in[(size_t) t * istr + d] - mu) * sc * g[d] + b[d];
}

__global__ void __launch_bounds__(256)
k_ln_m5(const float* in_, float* out_, const float* g_, const float* b_, int n, int T, int is_, int os_, float eps) {
    __shared__ u32 lds[8];
    ln_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, in_, out_, g_, b_, n, T, is_, os_, eps);
}

FORGE_FI void m5_bf16_dot8(forge::u32x4 wv, f32x4 x0, f32x4 x1, float& acc) {
    acc = fmaf(m5_u2f(wv.x << 16), x0.x, acc);
    acc = fmaf(m5_u2f(wv.x & 0xFFFF0000u), x0.y, acc);
    acc = fmaf(m5_u2f(wv.y << 16), x0.z, acc);
    acc = fmaf(m5_u2f(wv.y & 0xFFFF0000u), x0.w, acc);
    acc = fmaf(m5_u2f(wv.z << 16), x1.x, acc);
    acc = fmaf(m5_u2f(wv.z & 0xFFFF0000u), x1.y, acc);
    acc = fmaf(m5_u2f(wv.w << 16), x1.z, acc);
    acc = fmaf(m5_u2f(wv.w & 0xFFFF0000u), x1.w, acc);
}

FORGE_FI void m5_gemv_bf16_row(Gptr<const u32> W, Gptr<const float> x, Gptr<float> y,
                               int r, int nc, int nt, int xs, int ys, int yoff, int lane) {
    const int nvec = nc >> 3;
    if (nt == 1) {
        float acc = 0.f;
        for (int c = lane; c < nvec; c += 32) {
            const forge::u32x4 wv = *(Gptr<const forge::u32x4>) (W + (size_t) c * 4u);
            const Gptr<const f32x4> xp = (Gptr<const f32x4>) (x + (size_t) c * 8u);
            m5_bf16_dot8(wv, xp[0], xp[1], acc);
        }
        acc = wsum32(acc);
        if (lane == 0) y[yoff + r] = acc;
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int t1 = (t0 + 1 < nt) ? (t0 + 1) : t0;
        const int t2 = (t0 + 2 < nt) ? (t0 + 2) : t0;
        const int t3 = (t0 + 3 < nt) ? (t0 + 3) : t0;
        const Gptr<const float> rx0 = x + (size_t) t0 * xs;
        const Gptr<const float> rx1 = x + (size_t) t1 * xs;
        const Gptr<const float> rx2 = x + (size_t) t2 * xs;
        const Gptr<const float> rx3 = x + (size_t) t3 * xs;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int c = lane; c < nvec; c += 32) {
            const forge::u32x4 wv = *(Gptr<const forge::u32x4>) (W + (size_t) c * 4u);
            const size_t off = (size_t) c * 8u;
            const Gptr<const f32x4> p0 = (Gptr<const f32x4>) (rx0 + off);
            const Gptr<const f32x4> p1 = (Gptr<const f32x4>) (rx1 + off);
            const Gptr<const f32x4> p2 = (Gptr<const f32x4>) (rx2 + off);
            const Gptr<const f32x4> p3 = (Gptr<const f32x4>) (rx3 + off);
            m5_bf16_dot8(wv, p0[0], p0[1], a0);
            m5_bf16_dot8(wv, p1[0], p1[1], a1);
            m5_bf16_dot8(wv, p2[0], p2[1], a2);
            m5_bf16_dot8(wv, p3[0], p3[1], a3);
        }
        a0 = wsum32(a0);
        a1 = wsum32(a1);
        a2 = wsum32(a2);
        a3 = wsum32(a3);
        if (lane == 0) {
            y[(size_t) t0 * ys + yoff + r] = a0;
            if (t0 + 1 < nt) y[(size_t) (t0 + 1) * ys + yoff + r] = a1;
            if (t0 + 2 < nt) y[(size_t) (t0 + 2) * ys + yoff + r] = a2;
            if (t0 + 3 < nt) y[(size_t) (t0 + 3) * ys + yoff + r] = a3;
        }
    }
}

__global__ void __launch_bounds__(128)
k_gemv_bf16_m5(const u32* W_, const float* x_, float* y_,
               int rows, int cols, int T, int xs, int ys, int yoff) {
    const int wave = (int) (threadIdx.x >> 5), lane = lane_id();
    const int r = rfl((int) blockIdx.x) * 4 + wave;
    const int nr = rfl(rows), nc = rfl(cols), nt = rfl(T);
    if (r >= nr || nt <= 0) return;
    const Gptr<const u32> W = uni_g(W_) + (size_t) r * (size_t) (nc >> 1);
    m5_gemv_bf16_row(W, uni_g(x_), uni_g(y_), r, nc, nt, rfl(xs), rfl(ys), rfl(yoff), lane);
}

FORGE_JOB void gemv_bf16_dual_job(const Spot& spot, const u32* W0_, const u32* W1_, const float* x_, float* y0_, float* y1_,
                                  int rows0, int rows1, int cols, int T, int xs, int ys0, int yoff0, int ys1, int yoff1) {
    const int wave = spot.tid >> 5, lane = lane_id();
    const int b = rfl(spot.job);
    const int nr0 = rfl(rows0), nr1 = rfl(rows1), nc = rfl(cols), nt = rfl(T);
    if (nt <= 0) return;
    const int nb0 = (nr0 + 3) >> 2;
    Gptr<const u32> W;
    Gptr<float> y;
    int r, ys, yoff;
    if (b < nb0) {
        r = b * 4 + wave;
        if (r >= nr0) return;
        W = uni_g(W0_) + (size_t) r * (size_t) (nc >> 1);
        y = uni_g(y0_);
        ys = rfl(ys0);
        yoff = rfl(yoff0);
    } else {
        r = (b - nb0) * 4 + wave;
        if (r >= nr1) return;
        W = uni_g(W1_) + (size_t) r * (size_t) (nc >> 1);
        y = uni_g(y1_);
        ys = rfl(ys1);
        yoff = rfl(yoff1);
    }
    m5_gemv_bf16_row(W, uni_g(x_), y, r, nc, nt, rfl(xs), ys, yoff, lane);
}
__global__ void __launch_bounds__(128)
k_gemv_bf16_dual_m5(const u32* W0_, const u32* W1_, const float* x_, float* y0_, float* y1_,
                    int rows0, int rows1, int cols, int T, int xs, int ys0, int yoff0, int ys1, int yoff1) {
    gemv_bf16_dual_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, W0_, W1_, x_, y0_, y1_, rows0, rows1, cols, T, xs, ys0, yoff0, ys1, yoff1);
}

FORGE_FI float m5_fp8_dot8(float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
                           f32x4 x0, f32x4 x1) {
    float bs = 0.f;
    bs = fmaf(w0, x0.x, bs);
    bs = fmaf(w1, x0.y, bs);
    bs = fmaf(w2, x0.z, bs);
    bs = fmaf(w3, x0.w, bs);
    bs = fmaf(w4, x1.x, bs);
    bs = fmaf(w5, x1.y, bs);
    bs = fmaf(w6, x1.z, bs);
    return fmaf(w7, x1.w, bs);
}

FORGE_FI void m5_gemv_fp8_row(Gptr<const u32> W, Gptr<const signed char> S, Gptr<const float> x, Gptr<float> y,
                              int r, int nc, int nt, int xs, int ys, int yoff, int ak, float clamp, int lane) {
    const int nblk = nc >> 5;
    const int nblk8 = nblk & ~7;
    const int grp = lane >> 2, sub = lane & 3;
    if (nt == 1) {
        float acc = 0.f;
        for (int b0 = 0; b0 < nblk8; b0 += 8) {
            const float sc = m5_pow2_i8((int) S[b0 + grp]) * 256.0f;
            const u32x2 wv = *(Gptr<const u32x2>) (W + (size_t) b0 * 8u + (size_t) lane * 2u);
            const Gptr<const f32x4> xp = (Gptr<const f32x4>) (x + (size_t) b0 * 32u + (size_t) lane * 8u);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            m5_e4m3x4_raw(wv.x, w0, w1, w2, w3);
            m5_e4m3x4_raw(wv.y, w4, w5, w6, w7);
            acc = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, xp[0], xp[1]), sc, acc);
        }
        if (nblk8 + grp < nblk) {
            const int b = nblk8 + grp;
            const float sc = m5_pow2_i8((int) S[b]) * 256.0f;
            const u32x2 wv = *(Gptr<const u32x2>) (W + (size_t) b * 8u + (size_t) sub * 2u);
            const Gptr<const f32x4> xp = (Gptr<const f32x4>) (x + (size_t) b * 32u + (size_t) sub * 8u);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            m5_e4m3x4_raw(wv.x, w0, w1, w2, w3);
            m5_e4m3x4_raw(wv.y, w4, w5, w6, w7);
            acc = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, xp[0], xp[1]), sc, acc);
        }
        acc = wsum32(acc);
        if (lane == 0) {
            if (ak == 1) acc = m5_sqrelu(acc, clamp);
            y[yoff + r] = acc;
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int t1 = (t0 + 1 < nt) ? (t0 + 1) : t0;
        const int t2 = (t0 + 2 < nt) ? (t0 + 2) : t0;
        const int t3 = (t0 + 3 < nt) ? (t0 + 3) : t0;
        const Gptr<const float> rx0 = x + (size_t) t0 * xs;
        const Gptr<const float> rx1 = x + (size_t) t1 * xs;
        const Gptr<const float> rx2 = x + (size_t) t2 * xs;
        const Gptr<const float> rx3 = x + (size_t) t3 * xs;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int b0 = 0; b0 < nblk8; b0 += 8) {
            const float sc = m5_pow2_i8((int) S[b0 + grp]) * 256.0f;
            const u32x2 wv = *(Gptr<const u32x2>) (W + (size_t) b0 * 8u + (size_t) lane * 2u);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            m5_e4m3x4_raw(wv.x, w0, w1, w2, w3);
            m5_e4m3x4_raw(wv.y, w4, w5, w6, w7);
            const size_t off = (size_t) b0 * 32u + (size_t) lane * 8u;
            const Gptr<const f32x4> p0 = (Gptr<const f32x4>) (rx0 + off);
            const Gptr<const f32x4> p1 = (Gptr<const f32x4>) (rx1 + off);
            const Gptr<const f32x4> p2 = (Gptr<const f32x4>) (rx2 + off);
            const Gptr<const f32x4> p3 = (Gptr<const f32x4>) (rx3 + off);
            a0 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p0[0], p0[1]), sc, a0);
            a1 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p1[0], p1[1]), sc, a1);
            a2 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p2[0], p2[1]), sc, a2);
            a3 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p3[0], p3[1]), sc, a3);
        }
        if (nblk8 + grp < nblk) {
            const int b = nblk8 + grp;
            const float sc = m5_pow2_i8((int) S[b]) * 256.0f;
            const u32x2 wv = *(Gptr<const u32x2>) (W + (size_t) b * 8u + (size_t) sub * 2u);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            m5_e4m3x4_raw(wv.x, w0, w1, w2, w3);
            m5_e4m3x4_raw(wv.y, w4, w5, w6, w7);
            const size_t off = (size_t) b * 32u + (size_t) sub * 8u;
            const Gptr<const f32x4> p0 = (Gptr<const f32x4>) (rx0 + off);
            const Gptr<const f32x4> p1 = (Gptr<const f32x4>) (rx1 + off);
            const Gptr<const f32x4> p2 = (Gptr<const f32x4>) (rx2 + off);
            const Gptr<const f32x4> p3 = (Gptr<const f32x4>) (rx3 + off);
            a0 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p0[0], p0[1]), sc, a0);
            a1 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p1[0], p1[1]), sc, a1);
            a2 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p2[0], p2[1]), sc, a2);
            a3 = fmaf(m5_fp8_dot8(w0, w1, w2, w3, w4, w5, w6, w7, p3[0], p3[1]), sc, a3);
        }
        a0 = wsum32(a0);
        a1 = wsum32(a1);
        a2 = wsum32(a2);
        a3 = wsum32(a3);
        if (lane == 0) {
            if (ak == 1) {
                a0 = m5_sqrelu(a0, clamp);
                a1 = m5_sqrelu(a1, clamp);
                a2 = m5_sqrelu(a2, clamp);
                a3 = m5_sqrelu(a3, clamp);
            }
            y[(size_t) t0 * ys + yoff + r] = a0;
            if (t0 + 1 < nt) y[(size_t) (t0 + 1) * ys + yoff + r] = a1;
            if (t0 + 2 < nt) y[(size_t) (t0 + 2) * ys + yoff + r] = a2;
            if (t0 + 3 < nt) y[(size_t) (t0 + 3) * ys + yoff + r] = a3;
        }
    }
}

__global__ void __launch_bounds__(128)
k_gemv_fp8_m5(const u32* W_, const u32* S_, const float* x_, float* y_,
              int rows, int cols, int T, int xs, int ys, int yoff, int act_kind, float clamp) {
    const int wave = (int) (threadIdx.x >> 5), lane = lane_id();
    const int r = rfl((int) blockIdx.x) * 4 + wave;
    const int nr = rfl(rows), nc = rfl(cols), nt = rfl(T);
    if (r >= nr || nt <= 0) return;
    const int nblk = nc >> 5;
    const Gptr<const u32> W = uni_g(W_) + (size_t) r * (size_t) (nc >> 2);
    const Gptr<const signed char> S = (Gptr<const signed char>) uni_g(S_) + (size_t) r * (size_t) nblk;
    m5_gemv_fp8_row(W, S, uni_g(x_), uni_g(y_), r, nc, nt, rfl(xs), rfl(ys), rfl(yoff), rfl(act_kind), clamp, lane);
}

__global__ void __launch_bounds__(128)
k_gemv_fp8_qkv_m5(const u32* WQ_, const u32* SQ_, const u32* WK_, const u32* SK_, const u32* WV_, const u32* SV_,
                  const float* x_, float* q_, float* kv_, int qrows, int kvrows, int cols, int T, int xs) {
    const int wave = (int) (threadIdx.x >> 5), lane = lane_id();
    const int b = rfl((int) blockIdx.x);
    const int nq = rfl(qrows), nkv = rfl(kvrows), nc = rfl(cols), nt = rfl(T), xstr = rfl(xs);
    if (nt <= 0) return;
    const int nbq = nq >> 2, nbkv = nkv >> 2;
    const int nblk = nc >> 5;
    Gptr<const u32> W;
    Gptr<const signed char> S;
    Gptr<float> y;
    int r, ys, yoff;
    if (b < nbq) {
        r = b * 4 + wave;
        W = uni_g(WQ_) + (size_t) r * (size_t) (nc >> 2);
        S = (Gptr<const signed char>) uni_g(SQ_) + (size_t) r * (size_t) nblk;
        y = uni_g(q_);
        ys = nq;
        yoff = 0;
    } else if (b < nbq + nbkv) {
        r = (b - nbq) * 4 + wave;
        W = uni_g(WK_) + (size_t) r * (size_t) (nc >> 2);
        S = (Gptr<const signed char>) uni_g(SK_) + (size_t) r * (size_t) nblk;
        y = uni_g(kv_);
        ys = 2 * nkv;
        yoff = 0;
    } else {
        r = (b - nbq - nbkv) * 4 + wave;
        if (r >= nkv) return;
        W = uni_g(WV_) + (size_t) r * (size_t) (nc >> 2);
        S = (Gptr<const signed char>) uni_g(SV_) + (size_t) r * (size_t) nblk;
        y = uni_g(kv_);
        ys = 2 * nkv;
        yoff = nkv;
    }
    m5_gemv_fp8_row(W, S, uni_g(x_), y, r, nc, nt, xstr, ys, yoff, 0, 0.f, lane);
}

template <int QD, int VD, int STEPS> constexpr int gdp_lds() { return QD + STEPS * QD + STEPS * VD + (STEPS + 1) * 257; }
FORGE_FI int own(int v) {
#ifndef FORGE_LANES
    asm volatile("" : "+v"(v));
#endif
    return v;
}
template <class V> FORGE_FI Gptr<V> past(Gptr<V> base, u32 bytes) {
    if constexpr (std::is_const_v<V>) return (Gptr<V>) ((Gptr<const char>) base + bytes);
    else return (Gptr<V>) ((Gptr<char>) base + bytes);
}
template <int QD, int VD, int STEPS, class Place>
FORGE_FI void gdp_rows(const Spot& spot, const Place& at, const float* proj_, const float* cw_, const float* alog_, const float* dtb_, const float* onorm_, float* out_, int nh, int T, int ps, int os, float eps) {
    constexpr int ELEMS = QD + STEPS * QD + STEPS * VD;
    constexpr int ROWS = ELEMS + VD + STEPS + 1;
    constexpr int LANE_S = (QD * VD) / 256;
    constexpr int QPER = QD / 32;
    constexpr int HCH = (ELEMS + 255) / 256;
    static_assert(VD == 64 && QD == 128 && STEPS == 3 && LANE_S == 32);
    LdsReal* const vec = (LdsReal*) (spot.lds);
    LdsReal* const inv = (LdsReal*) (spot.lds + ELEMS);
    LdsReal (*const pp)[256] = (LdsReal(*)[256]) (spot.lds + ELEMS + (STEPS + 1));

    const int tid = spot.tid, h = rfl(spot.job);
    const int nheads = rfl(nh), nt = rfl(T), pstr = rfl(ps), ostr = rfl(os);
    if (h >= nheads || nt <= 0) return;
    const Gptr<const float> proj = uni_g(proj_), cw = uni_g(cw_) + (size_t) h * (ELEMS * 4);
    const Gptr<float> out = uni_g(out_) + h * VD;
    const int warp = tid >> 5, lane = lane_id();
    const int j = tid & (VD - 1), qd = tid / VD;
    const float qscale = rsqn((float) QD);
    const u32 word = (u32) tid * 4u, four = (u32) tid * 16u, mine = (u32) (j * QD + qd * LANE_S) * 4u;
    const int spin = lane & 7;
    const auto quad = [](int i, int s) __attribute__((always_inline)) { return i ^ s; };

    struct Row {
        float raw[HCH], beta[STEPS], decay, gate;
    };
    const auto bring = [&](int t) __attribute__((always_inline)) {
        const Gptr<const float> pr = proj + (size_t) t * pstr;
        const u32 k = word + (u32) (nheads * QD + h * (STEPS * QD) - QD) * 4u, v = word + (u32) (nheads * (QD + STEPS * QD) + h * (STEPS * VD) + 512 - (QD + STEPS * QD)) * 4u;
        Row r;
        r.raw[0] = *past(pr, tid < QD ? word + (u32) h * (QD * 4u) : k);
        r.raw[1] = *past(pr + 256, k);
        r.raw[2] = tid < ELEMS - 512 ? *past(pr, v) : 0.f;
#pragma unroll
        for (int u = 0; u < STEPS; ++u) r.beta[u] = pr[nheads * (ELEMS + VD) + h * STEPS + u];
        r.decay = pr[nheads * (ROWS - 1) + h];
        r.gate = *past(pr + nheads * ELEMS + h * VD, (u32) j * 4u);
        return r;
    };

    float S[LANE_S], old[HCH][3];
    const auto load = [&](Gptr<const float> fromH, Gptr<const float> fromS) __attribute__((always_inline)) {
        const Gptr<const f32x4> s = (Gptr<const f32x4>) (fromS + (size_t) h * (VD * QD));
        const int a = own(spin);
#pragma unroll
        for (int i = 0; i < LANE_S / 4; ++i) {
            const f32x4 sv = *past(s, mine + (u32) quad(i, a) * 16u);
            S[i * 4 + 0] = sv.x;
            S[i * 4 + 1] = sv.y;
            S[i * 4 + 2] = sv.z;
            S[i * 4 + 3] = sv.w;
        }
#pragma unroll
        for (int i = 0; i < HCH; ++i) {
            if (tid + i * 256 >= ELEMS) {
                old[i][0] = old[i][1] = old[i][2] = 0.f;
                continue;
            }
            const f32x4 v = *past((Gptr<const f32x4>) (fromH + ((size_t) h * ELEMS + i * 256) * 4u), four);
            old[i][0] = v.x;
            old[i][1] = v.y;
            old[i][2] = v.z;
        }
    };
    Row next = bring(0);
    f32x4 cv[HCH];
#pragma unroll
    for (int i = 0; i < HCH; ++i) cv[i] = tid + i * 256 < ELEMS ? *past((Gptr<const f32x4>) (cw + i * 1024), four) : f32x4{0.f, 0.f, 0.f, 0.f};
    const float slow = uni_g(alog_)[h], tilt = uni_g(dtb_)[h], on = *past(uni_g(onorm_) + h * VD, (u32) j * 4u);
    load(at.liveH, at.liveS);

    int cur = -1;
#pragma nounroll
    for (int t = 0; t < nt; ++t) {
        const int parent = at.parent(t);
        if (parent != cur) {
#ifndef FORGE_LANES
            FENCE;
#endif
            load(parent < 0 ? at.liveH : (Gptr<const float>) at.H(parent), parent < 0 ? at.liveS : (Gptr<const float>) at.S(parent));
        }
        const Row now = next;
        if (t + 1 < nt) next = bring(t + 1);
        const bool keep = at.keep(t);
#pragma unroll
        for (int i = 0; i < HCH; ++i) {
            if (tid + i * 256 >= ELEMS) continue;
            const float s = fmaf(cv[i].w, now.raw[i], fmaf(cv[i].z, old[i][2], fmaf(cv[i].y, old[i][1], cv[i].x * old[i][0])));
            vec[tid + i * 256] = m5_silu(s);
            old[i][0] = old[i][1];
            old[i][1] = old[i][2];
            old[i][2] = now.raw[i];
            if (keep) *past((Gptr<f32x4>) (at.H(t) + ((size_t) h * ELEMS + i * 256) * 4u), four) = f32x4{old[i][0], old[i][1], old[i][2], 0.f};
        }
        lds_barrier();
        if (warp < STEPS + 1) {
            const int base = warp * QD + lane * QPER;
            float ss = 0.f;
#pragma unroll
            for (int r = 0; r < QPER; ++r) {
                const float v = vec[base + r];
                ss = fmaf(v, v, ss);
            }
            const float k = rsqn(wsum32(ss) + 1.0e-6f);
            if (lane == 0) inv[warp] = warp == 0 ? k * qscale : k;
        }
        lds_barrier();
        const float g = expn(-expn(slow) * m5_softplus(now.decay + tilt));
#pragma unroll
        for (int r = 0; r < LANE_S; ++r) S[r] *= g;

        float beta[STEPS];
#pragma unroll
        for (int u = 0; u < STEPS; ++u) beta[u] = now.beta[u];
#pragma nounroll
        for (int u = 0; u < STEPS; ++u) {
            const int kbase = QD + u * QD + qd * LANE_S;
            const float ki = inv[1 + u];
            const int a = own(spin);
            float kk[LANE_S];
            float p = 0.f;
#pragma unroll
            for (int r = 0; r < LANE_S; ++r) {
                kk[r] = vec[kbase + quad(r >> 2, a) * 4 + (r & 3)] * ki;
                p = fmaf(S[r], kk[r], p);
            }
            pp[u][tid] = p;
            lds_barrier();
            const float vpred = ((pp[u][j] + pp[u][VD + j]) + pp[u][2 * VD + j]) + pp[u][3 * VD + j];
            const float diff = (vec[QD + STEPS * QD + u * VD + j] - vpred) * m5_sigm(beta[0]);
#pragma unroll
            for (int k = 1; k < STEPS; ++k) beta[k - 1] = beta[k];
#pragma unroll
            for (int r = 0; r < LANE_S; ++r) S[r] = fmaf(kk[r], diff, S[r]);
            lds_barrier();
        }
        {
            const float qi = inv[0];
            const int a = own(spin);
            float p = 0.f;
#pragma unroll
            for (int r = 0; r < LANE_S; ++r) p = fmaf(S[r], vec[qd * LANE_S + quad(r >> 2, a) * 4 + (r & 3)] * qi, p);
            pp[STEPS][tid] = p;
        }
        if (keep) {
            const Gptr<f32x4> to = (Gptr<f32x4>) (at.S(t) + (size_t) h * (VD * QD));
            const int a = own(spin);
#pragma unroll
            for (int i = 0; i < LANE_S / 4; ++i) *past(to, mine + (u32) quad(i, a) * 16u) = f32x4{S[i * 4 + 0], S[i * 4 + 1], S[i * 4 + 2], S[i * 4 + 3]};
        }
        lds_barrier();
        float gt_j = 0.f;
        if (qd == 0) {
            const float o = ((pp[STEPS][j] + pp[STEPS][VD + j]) + pp[STEPS][2 * VD + j]) + pp[STEPS][3 * VD + j];
            gt_j = o * m5_silu(now.gate);
            const float s32 = wsum32(gt_j * gt_j);
            if (lane == 0) inv[warp] = s32;
        }
        lds_barrier();
        if (qd == 0) {
            const float gi = rsqn((inv[0] + inv[1]) * (1.0f / (float) VD) + eps);
            *past(out + (size_t) t * ostr, (u32) j * 4u) = gt_j * gi * on;
        }
        cur = t;
        if (t + 1 < nt) lds_barrier();
    }
}

struct GdpTree {
    Gptr<const float> liveH, liveS;
    Gptr<float> stageH, stageS;
    Gptr<const u32> anc;
    int he, se;
    FORGE_FI Gptr<float> H(int t) const { return stageH + (size_t) t * (size_t) he; }
    FORGE_FI Gptr<float> S(int t) const { return stageS + (size_t) t * (size_t) se; }
    FORGE_FI bool keep(int) const { return true; }
    FORGE_FI int parent(int t) const {
        const u32 older = t > 0 ? (u32) rfl((int) anc[t]) & ((1u << t) - 1u) : 0u;
        return older ? 31 - __builtin_clz(older) : -1;
    }
};
struct GdpLine {
    Gptr<const float> liveH, liveS;
    Gptr<float> toH, toS;
    int he, se, all, last;
    FORGE_FI Gptr<float> H(int t) const { return toH + (size_t) (all ? t : 0) * (size_t) he; }
    FORGE_FI Gptr<float> S(int t) const { return toS + (size_t) (all ? t : 0) * (size_t) se; }
    FORGE_FI bool keep(int t) const { return all || t == last; }
    FORGE_FI int parent(int t) const { return t - 1; }
};
template <int QD, int VD, int STEPS>
FORGE_JOB void gdp_job(const Spot& spot, const float* proj_, const float* cw_, const float* Hin_, const float* Sin_, float* Hout_, float* Sout_, const float* alog_, const float* dtb_, const float* onorm_, float* out_, int nh, int T, int ps, int os, int every, float eps) {
    const GdpLine at{uni_g(Hin_), uni_g(Sin_), uni_g(Hout_), uni_g(Sout_), rfl(nh) * (QD + STEPS * QD + STEPS * VD) * 4, rfl(nh) * VD * QD, rfl(every), rfl(T) - 1};
    gdp_rows<QD, VD, STEPS>(spot, at, proj_, cw_, alog_, dtb_, onorm_, out_, nh, T, ps, os, eps);
}
template <int QD, int VD, int STEPS>
FORGE_JOB void gdp_tree_job(const Spot& spot, const float* proj_, const float* cw_, const float* liveH_, const float* liveS_, float* stageH_, float* stageS_, const u32* anc_, const float* alog_, const float* dtb_, const float* onorm_, float* out_, int nh, int T, int ps, int os, int ooff, int h_elems, int s_elems, float eps) {
    const GdpTree at{uni_g(liveH_), uni_g(liveS_), uni_g(stageH_), uni_g(stageS_), uni_g(anc_), rfl(h_elems), rfl(s_elems)};
    gdp_rows<QD, VD, STEPS>(spot, at, proj_, cw_, alog_, dtb_, onorm_, out_ + ooff, nh, T, ps, os, eps);
}
template <int QD, int VD, int STEPS>
__global__ void __launch_bounds__(256) FORGE_M5_WAVES(8, 8)
k_gdp_m5(const float* proj_, const float* cw_, const float* Hin_, const float* Sin_,
         float* Hout_, float* Sout_, const float* alog_, const float* dtb_, const float* onorm_,
         float* out_, int nh, int T, int ps, int os, int every, float eps) {
    __shared__ u32 lds[gdp_lds<QD, VD, STEPS>()];
    gdp_job<QD, VD, STEPS>(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, proj_, cw_, Hin_, Sin_, Hout_, Sout_, alog_, dtb_, onorm_, out_, nh, T, ps, os, every, eps);
}

template <int QD, int VD, int STEPS>
__global__ void __launch_bounds__(256)
k_gdp_tree_m5(const float* proj_, const float* cw_, const float* liveH_, const float* liveS_,
              float* stageH_, float* stageS_, const u32* anc_,
              const float* alog_, const float* dtb_, const float* onorm_,
              float* out_, int nh, int T, int ps, int os, int ooff, int h_elems, int s_elems, float eps) {
    __shared__ u32 lds[gdp_lds<QD, VD, STEPS>()];
    gdp_tree_job<QD, VD, STEPS>(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, proj_, cw_, liveH_, liveS_, stageH_, stageS_, anc_, alog_, dtb_, onorm_, out_, nh, T, ps, os, ooff, h_elems, s_elems, eps);
}

__global__ void __launch_bounds__(256)
k_kvstore_m5(const float* kv_, const float* ik_, u32* K_, u32* V_, u32* IK_,
             int T, int pos0, int ks, int iks, int hd, int idxd) {
    const Gptr<const float> kv = uni_g(kv_), ik = uni_g(ik_);
    const Gptr<u32> K = uni_g(K_), V = uni_g(V_), IK = uni_g(IK_);
    const int d2 = (int) threadIdx.x, t = rfl((int) blockIdx.x);
    const int nt = rfl(T), p0 = rfl(pos0), kstr = rfl(ks), ikstr = rfl(iks), hdim = rfl(hd), idim = rfl(idxd);
    if (t >= nt) return;
    const size_t pos = (size_t) (p0 + t);
    if (d2 * 2 < hdim) {
        const size_t kbase = (size_t) t * kstr + d2 * 2;
        K[pos * (size_t) (hdim / 2) + d2] = m5_f32_to_bf16(kv[kbase]) | (m5_f32_to_bf16(kv[kbase + 1]) << 16);
        V[pos * (size_t) (hdim / 2) + d2] = m5_f32_to_bf16(kv[kbase + hdim]) | (m5_f32_to_bf16(kv[kbase + hdim + 1]) << 16);
    }
    if (d2 * 2 < idim) {
        const size_t ibase = (size_t) t * ikstr + d2 * 2;
        IK[pos * (size_t) (idim / 2) + d2] = m5_f32_to_bf16(ik[ibase]) | (m5_f32_to_bf16(ik[ibase + 1]) << 16);
    }
}

__global__ void __launch_bounds__(256)
k_idx_score_m5(const float* q_, const float* wp_, const u32* IK_, float* scores_,
               int n_tok, int t_first, int pos0, int qs, int wps, int cap, int gx, float wscale) {
    const Gptr<const float> qin = uni_g(q_), wp = uni_g(wp_);
    const Gptr<const u32> IK = uni_g(IK_);
    const Gptr<float> scores = uni_g(scores_);
    const int job = rfl((int) blockIdx.x), gxc = rfl(gx);
    const int y = job / gxc, bx = job % gxc;
    const int tid = (int) threadIdx.x, t = rfl(t_first) + y;
    const int nt = rfl(n_tok), n = rfl(pos0) + t + 1;
    if (y >= nt) return;
    const int warp = tid >> 5, lane = lane_id();
    const int half = lane >> 4, sub = lane & 15;
    const int slot = warp * 2 + half;

    const Gptr<const float> wr = wp + (size_t) t * (size_t) wps;
    const float rw0 = wr[0] * wscale, rw1 = wr[1] * wscale, rw2 = wr[2] * wscale, rw3 = wr[3] * wscale;

    const Gptr<const float> qr = qin + (size_t) t * (size_t) qs + (size_t) (sub * 8);
    f32x4 rq0[kIdxHeads], rq1[kIdxHeads];
#pragma unroll
    for (int hh = 0; hh < kIdxHeads; ++hh) {
        const Gptr<const f32x4> qh4 = (Gptr<const f32x4>) (qr + hh * kIdxDim);
        rq0[hh] = qh4[0];
        rq1[hh] = qh4[1];
    }

    const Gptr<float> out_row = scores + (size_t) y * (size_t) cap;
    for (int m = 0; m < 16; ++m) {
        if (bx * 256 + m * 16 + warp * 2 >= n) break;
        const int jp = bx * 256 + m * 16 + slot;
        const bool valid = jp < n;
        const forge::u32x4 kv = valid
            ? *(Gptr<const forge::u32x4>) (IK + (size_t) jp * (kIdxDim / 2) + (size_t) (sub * 4))
            : forge::u32x4{0u, 0u, 0u, 0u};
        const f32x4 k0 = {m5_u2f(kv.x << 16), m5_u2f(kv.x & 0xFFFF0000u), m5_u2f(kv.y << 16), m5_u2f(kv.y & 0xFFFF0000u)};
        const f32x4 k1 = {m5_u2f(kv.z << 16), m5_u2f(kv.z & 0xFFFF0000u), m5_u2f(kv.w << 16), m5_u2f(kv.w & 0xFFFF0000u)};
        float d0 = fmaf(rq1[0].w, k1.w, fmaf(rq1[0].z, k1.z, fmaf(rq1[0].y, k1.y, fmaf(rq1[0].x, k1.x,
                   fmaf(rq0[0].w, k0.w, fmaf(rq0[0].z, k0.z, fmaf(rq0[0].y, k0.y, rq0[0].x * k0.x)))))));
        float d1 = fmaf(rq1[1].w, k1.w, fmaf(rq1[1].z, k1.z, fmaf(rq1[1].y, k1.y, fmaf(rq1[1].x, k1.x,
                   fmaf(rq0[1].w, k0.w, fmaf(rq0[1].z, k0.z, fmaf(rq0[1].y, k0.y, rq0[1].x * k0.x)))))));
        float d2 = fmaf(rq1[2].w, k1.w, fmaf(rq1[2].z, k1.z, fmaf(rq1[2].y, k1.y, fmaf(rq1[2].x, k1.x,
                   fmaf(rq0[2].w, k0.w, fmaf(rq0[2].z, k0.z, fmaf(rq0[2].y, k0.y, rq0[2].x * k0.x)))))));
        float d3 = fmaf(rq1[3].w, k1.w, fmaf(rq1[3].z, k1.z, fmaf(rq1[3].y, k1.y, fmaf(rq1[3].x, k1.x,
                   fmaf(rq0[3].w, k0.w, fmaf(rq0[3].z, k0.z, fmaf(rq0[3].y, k0.y, rq0[3].x * k0.x)))))));
        d0 = m5_sum16(d0);
        d1 = m5_sum16(d1);
        d2 = m5_sum16(d2);
        d3 = m5_sum16(d3);
        if (sub == 0 && valid) {
            float sc = 0.f;
            if (d0 > 0.f) sc = fmaf(rw0, d0, sc);
            if (d1 > 0.f) sc = fmaf(rw1, d1, sc);
            if (d2 > 0.f) sc = fmaf(rw2, d2, sc);
            if (d3 > 0.f) sc = fmaf(rw3, d3, sc);
            out_row[jp] = sc;
        }
    }
}

__global__ void __launch_bounds__(256)
k_idx_select_m5(const float* scores_, int* sel_, int* nsel_, int n_tok, int t_first, int pos0, int cap, int topk) {
    __shared__ u32 hist[256];
    __shared__ u32 cgt[256];
    __shared__ u32 ceq[256];
    __shared__ u32 prefix, mask, want, total_gt;
    const Gptr<const float> scores = uni_g(scores_);
    const Gptr<int> sel = uni_g(sel_), nsel = uni_g(nsel_);
    const int tid = (int) threadIdx.x, y = rfl((int) blockIdx.x);
    if (y >= rfl(n_tok)) return;
    const int n = rfl(pos0) + rfl(t_first) + y + 1;
    const int tk = rfl(topk);
    if (n <= tk) {
        if (tid == 0) nsel[y] = -n;
        return;
    }
    const Gptr<const float> sc = scores + (size_t) y * cap;
    if (tid == 0) {
        prefix = 0u;
        mask = 0u;
        want = (u32) tk;
    }
    lds_barrier();
    for (int pass = 3; pass >= 0; --pass) {
        hist[tid] = 0u;
        lds_barrier();
        const u32 pf = prefix, mk = mask;
        for (int i = tid; i < n; i += 256) {
            const u32 k = m5_ordk(sc[i]);
            if ((k & mk) == pf) (void) __hip_atomic_fetch_add((LdsWord*) &hist[(k >> (pass * 8)) & 255u], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        lds_barrier();
        m5_radix_step((LdsWord*) hist, (LdsWord*) &prefix, (LdsWord*) &mask, (LdsWord*) &want, pass, tid);
        lds_barrier();
    }
    const u32 thr = prefix, need_eq = want;
    const int len = (n + 255) / 256;
    const int lo = tid * len, hi = (lo + len < n) ? lo + len : n;
    u32 g = 0u, q = 0u;
    for (int i = lo; i < hi; ++i) {
        const u32 k = m5_ordk(sc[i]);
        g += k > thr ? 1u : 0u;
        q += k == thr ? 1u : 0u;
    }
    cgt[tid] = g;
    ceq[tid] = q;
    lds_barrier();
    m5_scan256_pair((LdsWord*) cgt, (LdsWord*) ceq, (LdsWord*) &total_gt, tid);
    lds_barrier();
    u32 og = cgt[tid], oq = ceq[tid];
    const u32 tg = total_gt;
    Gptr<int> out = sel + (size_t) y * tk;
    for (int i = lo; i < hi; ++i) {
        const u32 k = m5_ordk(sc[i]);
        if (k > thr) {
            if (og < (u32) tk) out[og] = i;
            ++og;
        } else if (k == thr) {
            if (oq < need_eq && tg + oq < (u32) tk) out[tg + oq] = i;
            ++oq;
        }
    }
    if (tid == 0) nsel[y] = tk;
}

__global__ void __launch_bounds__(256)
k_attn_m5(const float* q_, const u32* K_, const u32* V_, const int* sel_, const int* nsel_,
          float* out_, int n_tok, int t_first, int qs, int os, int topk, int nheads, float scale) {
    __shared__ float lg[kIdxTopK];
    __shared__ float po[7 * kHeadDim];
    __shared__ float wred[16];
    const Gptr<const float> q = uni_g(q_);
    const Gptr<const u32> K = uni_g(K_), V = uni_g(V_);
    const Gptr<const int> sel = uni_g(sel_), nsel = uni_g(nsel_);
    const Gptr<float> out = uni_g(out_);
    const int job = rfl((int) blockIdx.x), nh = rfl(nheads);
    const int y = job / nh, h = job % nh;
    const int tid = (int) threadIdx.x;
    if (y >= rfl(n_tok)) return;
    const int t = rfl(t_first) + y, tk = rfl(topk);
    const int nr = nsel[y];
    const bool ident = nr < 0;
    const int ns = ident ? -nr : nr;
    const Gptr<const int> row_sel = sel + (size_t) y * tk;
    const int stripe = tid >> 5, chunk = tid & 31;

    const Gptr<const f32x4> q4 = (Gptr<const f32x4>) (q + (size_t) t * (size_t) qs + (size_t) (h * kHeadDim + chunk * 8));
    const f32x4 qv0 = q4[0], qv1 = q4[1];

    float lmax = -3.0e38f;
    for (int s = stripe; s < ns; s += 8) {
        const int jp = rfl(ident ? s : row_sel[s]);
        const forge::u32x4 kv = *(Gptr<const forge::u32x4>) (K + (size_t) jp * (kHeadDim / 2) + (size_t) (chunk * 4));
        float dot = 0.f;
        dot = fmaf(qv0.x, m5_u2f(kv.x << 16), dot);
        dot = fmaf(qv0.y, m5_u2f(kv.x & 0xFFFF0000u), dot);
        dot = fmaf(qv0.z, m5_u2f(kv.y << 16), dot);
        dot = fmaf(qv0.w, m5_u2f(kv.y & 0xFFFF0000u), dot);
        dot = fmaf(qv1.x, m5_u2f(kv.z << 16), dot);
        dot = fmaf(qv1.y, m5_u2f(kv.z & 0xFFFF0000u), dot);
        dot = fmaf(qv1.z, m5_u2f(kv.w << 16), dot);
        dot = fmaf(qv1.w, m5_u2f(kv.w & 0xFFFF0000u), dot);
        const float l = wsum32(dot) * scale;
        if (chunk == 0) {
            lg[s] = l;
            lmax = fmaxf(lmax, l);
        }
    }
    if (chunk == 0) wred[stripe] = lmax;
    lds_barrier();
    float m = wred[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, wred[i]);

    float sum = 0.f;
    for (int s = tid; s < ns; s += 256) {
        const float w = expn(lg[s] - m);
        lg[s] = w;
        sum += w;
    }
    sum = wsum32(sum);
    if (chunk == 0) wred[8 + stripe] = sum;
    lds_barrier();
    float den = wred[8];
#pragma unroll
    for (int i = 1; i < 8; ++i) den += wred[8 + i];
    const float inv_d = den > 0.f ? rcpn(den) : 0.f;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = stripe; s < ns; s += 8) {
        const int jp = rfl(ident ? s : row_sel[s]);
        const forge::u32x4 vv = *(Gptr<const forge::u32x4>) (V + (size_t) jp * (kHeadDim / 2) + (size_t) (chunk * 4));
        const float p = lg[s];
        acc[0] = fmaf(p, m5_u2f(vv.x << 16), acc[0]);
        acc[1] = fmaf(p, m5_u2f(vv.x & 0xFFFF0000u), acc[1]);
        acc[2] = fmaf(p, m5_u2f(vv.y << 16), acc[2]);
        acc[3] = fmaf(p, m5_u2f(vv.y & 0xFFFF0000u), acc[3]);
        acc[4] = fmaf(p, m5_u2f(vv.z << 16), acc[4]);
        acc[5] = fmaf(p, m5_u2f(vv.z & 0xFFFF0000u), acc[5]);
        acc[6] = fmaf(p, m5_u2f(vv.w << 16), acc[6]);
        acc[7] = fmaf(p, m5_u2f(vv.w & 0xFFFF0000u), acc[7]);
    }
    if (stripe > 0) {
        LdsReal* dst = (LdsReal*) &po[(stripe - 1) * kHeadDim + chunk * 8];
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = acc[e];
    }
    lds_barrier();
    if (stripe == 0) {
#pragma unroll
        for (int s = 0; s < 7; ++s) {
            const LdsReal* src = (const LdsReal*) &po[s * kHeadDim + chunk * 8];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += src[e];
        }
        Gptr<f32x4> out4 = (Gptr<f32x4>) (out + (size_t) t * (size_t) os + (size_t) (h * kHeadDim + chunk * 8));
        out4[0] = f32x4{acc[0] * inv_d, acc[1] * inv_d, acc[2] * inv_d, acc[3] * inv_d};
        out4[1] = f32x4{acc[4] * inv_d, acc[5] * inv_d, acc[6] * inv_d, acc[7] * inv_d};
    }
}

FORGE_JOB void quant_flat_job(const float* lat_, u32* XF_, float* sums_, float* xn_, int cols, int B, int b, int tid, LdsReal* wred) {
    const Gptr<const float> lat = uni_g(lat_);
    const Gptr<u32> XF = uni_g(XF_);
    const Gptr<float> sums = uni_g(sums_), xn = uni_g(xn_);
    const int warp = tid >> 5, lane = lane_id();
    const int nc = rfl(cols), nb = rfl(B);
    if (b >= nb) return;
    const Gptr<const float> row = lat + (size_t) b * (size_t) nc;
    if (nc == kLatent) {
        float rv[3];
        float mx = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int g = warp + k * 8;
            const float v = row[g * 32 + lane];
            rv[k] = v;
            mx = fmaxf(mx, fabsf(v));
        }
        const float sc = act_scale(forge::ops::team_max<8>(mx, warp, wred));
        if (tid == 0) xn[b] = sc;
        const float inv = rcpn(sc);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int g = warp + k * 8;
            const int q = (int) __builtin_rintf(rv[k] * inv);
            u32 w = (u32) (q & 0xFF);
            w |= (u32) (xlane<1>(q) & 0xFF) << 8;
            w |= (u32) (xlane<2>(q) & 0xFF) << 16;
            w |= (u32) (xlane<3>(q) & 0xFF) << 24;
            if ((lane & 3) == 0) XF[(size_t) (g * 8 + (lane >> 2)) * (size_t) nb + (size_t) b] = w;
            const int s = forge::wsum32i(q);
            if (lane == 0) sums[(size_t) g * (size_t) nb + (size_t) b] = (float) s;
        }
        return;
    }
    float mx = 0.f;
    for (int c = tid; c < nc; c += 256) mx = fmaxf(mx, fabsf(row[c]));
    const float sc = act_scale(forge::ops::team_max<8>(mx, warp, wred));
    if (tid == 0) xn[b] = sc;
    const float inv = rcpn(sc);
    const int ngrp = nc >> 5;
    for (int g = warp; g < ngrp; g += 8) {
        const int q = (int) __builtin_rintf(row[g * 32 + lane] * inv);
        u32 w = (u32) (q & 0xFF);
        w |= (u32) (xlane<1>(q) & 0xFF) << 8;
        w |= (u32) (xlane<2>(q) & 0xFF) << 16;
        w |= (u32) (xlane<3>(q) & 0xFF) << 24;
        if ((lane & 3) == 0) XF[(size_t) (g * 8 + (lane >> 2)) * (size_t) nb + (size_t) b] = w;
        const int s = forge::wsum32i(q);
        if (lane == 0) sums[(size_t) g * (size_t) nb + (size_t) b] = (float) s;
    }
}
__global__ void __launch_bounds__(256)
k_quant_flat_m5(const float* lat_, u32* XF_, float* sums_, float* xn_, int cols, int B) {
    __shared__ float wred[8];
    quant_flat_job(lat_, XF_, sums_, xn_, cols, B, rfl((int) blockIdx.x), (int) threadIdx.x, (LdsReal*) wred);
}
template <int NE, int K, int B>
FORGE_JOB void plan_and_quant_job(const Spot& spot, const u32* pick, const u32* where, const float* weight, PlanHead* head, PlaneCall* calls, u32* cold, float* gain, float cut,
                                  const float* lat, u32* XF, float* sums, float* xn, int cols) {
    const int job = rfl(spot.job);
    if (job) quant_flat_job(lat, XF, sums, xn, cols, B, job - 1, spot.tid, (LdsReal*) spot.lds);
    else if (spot.tid < 32) forge::ops::plan_job<NE, K, B>({pick, where, weight, head, calls, cold, gain, cut}, spot.lds);
}
template <int NE, int K, int B>
__global__ void __launch_bounds__(256)
k_plan_and_quant_m5(const u32* pick, const u32* where, const float* weight, PlanHead* head, PlaneCall* calls, u32* cold, float* gain, float cut,
                    const float* lat, u32* XF, float* sums, float* xn, int cols) {
    __shared__ u32 lds[forge::ops::plan_lds<NE>()];
    plan_and_quant_job<NE, K, B>(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, pick, where, weight, head, calls, cold, gain, cut, lat, XF, sums, xn, cols);
}

__global__ void __launch_bounds__(256)
k_combine_moe_m5(const float* hub_, const float* twin_, const float* cpu_, float* out_, int n, float scale) {
    const Gptr<const float> h = uni_g(hub_), tw = uni_g(twin_), c = uni_g(cpu_);
    const Gptr<float> out = uni_g(out_);
    const int nn = rfl(n);
    const int i = rfl((int) blockIdx.x) * 256 + (int) threadIdx.x;
    if ((nn & 3) == 0) {
        if (i < (nn >> 2)) {
            const f32x4 hv = ((Gptr<const f32x4>) h)[i];
            const f32x4 tv = ((Gptr<const f32x4>) tw)[i];
            const f32x4 cv = ((Gptr<const f32x4>) c)[i];
            ((Gptr<f32x4>) out)[i] = f32x4{
                (hv.x + tv.x + cv.x) * scale,
                (hv.y + tv.y + cv.y) * scale,
                (hv.z + tv.z + cv.z) * scale,
                (hv.w + tv.w + cv.w) * scale};
        }
    } else if (i < nn) {
        out[i] = (h[i] + tw[i] + c[i]) * scale;
    }
}

__global__ void __launch_bounds__(32)
k_plane_mid_m5(const PlanHead* head_, const PlaneCall* calls_, float* hid_,
               u32* HF_, float* sums_, float* hn_, int hid_dim, int up_dim, int B, float clamp) {
    const int j = rfl((int) blockIdx.x), lane = lane_id();
    const int nb = rfl(B), hd = rfl(hid_dim), ud = rfl(up_dim);
    const int n = j / nb, b = j % nb;
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(head_))[0]) return;
    if (!((((const u32 FORGE_AS4*) uni(calls_))[n * 4 + 3] >> b) & 1u)) return;
    const Gptr<const float> hid = uni_g((const float*) hid_) + (size_t) (n * nb + b) * ud;
    float m = 0.f;
    for (int i = lane; i < hd; i += 32) {
        const float v = m5_sqrelu(hid[i], clamp);
        m = fmaxf(m, fabsf(v));
    }
    const float sc = act_scale(wmax32(m)), k = rcpn(sc);
    const Gptr<u32> HF = uni_g(HF_) + (size_t) (n * nb) * (hd / 4) + b;
    const Gptr<float> sums = uni_g(sums_) + (size_t) (n * nb) * (hd / 32) + b;
    for (int g = 0; g < hd / 32; ++g) {
        const float v = m5_sqrelu(hid[g * 32 + lane], clamp);
        const int q = (int) __builtin_rintf(v * k);
        u32 w = (u32) (q & 0xFF);
        w |= (u32) (xlane<1>(q) & 0xFF) << 8;
        w |= (u32) (xlane<2>(q) & 0xFF) << 16;
        w |= (u32) (xlane<3>(q) & 0xFF) << 24;
        if ((lane & 3) == 0) HF[(size_t) (g * 8 + (lane >> 2)) * nb] = w;
        const int s = forge::wsum32i(q);
        if (lane == 0) sums[(size_t) g * nb] = (float) s;
    }
    const Gptr<float> hn = uni_g(hn_);
    if (lane == 0) hn[n * nb + b] = sc;
}

FORGE_JOB void plane_mid_256_job(const Spot& spot, const PlanHead* head_, const PlaneCall* calls_, float* hid_, u32* HF_, float* sums_, float* hn_, int hid_dim, int up_dim, int B, float clamp, int across_) {
    LdsReal* const wred = (LdsReal*) (spot.lds);
    const int j = rfl(spot.job), tid = spot.tid;
    const int warp = tid >> 5, lane = lane_id();
    const int nb = rfl(B), hd = rfl(hid_dim), ud = rfl(up_dim);
    const int n = j / nb, b = j % nb;
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(head_))[0]) return;
    if (!((((const u32 FORGE_AS4*) uni(calls_))[n * 4 + 3] >> b) & 1u)) return;
    const Gptr<const float> hid = uni_g((const float*) hid_) + (size_t) (n * nb + b) * ud;
    const Gptr<u32> HF = uni_g(HF_) + (size_t) (n * nb) * (hd / 4) + b;
    const Gptr<float> sums = uni_g(sums_) + (size_t) (n * nb) * (hd / 32) + b;
    const Gptr<float> hn = uni_g(hn_);
    if (hd == 4096) {
        LdsWord* const turned = (LdsWord*) (spot.lds + 8);
        const Gptr<const f32x4> hid4 = (Gptr<const f32x4>) hid;
        f32x4 rv[4];
        float mx = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const f32x4 raw = hid4[warp * 128 + k * 32 + lane];
            const f32x4 v = {
                m5_sqrelu(raw.x, clamp),
                m5_sqrelu(raw.y, clamp),
                m5_sqrelu(raw.z, clamp),
                m5_sqrelu(raw.w, clamp)};
            rv[k] = v;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        const float sc = act_scale(forge::ops::team_max<8>(mx, warp, (LdsReal*) wred));
        if (tid == 0) hn[n * nb + b] = sc;
        const float inv = rcpn(sc);
        const int across = rfl(across_);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q0 = (int) __builtin_rintf(rv[k].x * inv);
            const int q1 = (int) __builtin_rintf(rv[k].y * inv);
            const int q2 = (int) __builtin_rintf(rv[k].z * inv);
            const int q3 = (int) __builtin_rintf(rv[k].w * inv);
            const u32 w = (u32) (q0 & 0xFF) | ((u32) (q1 & 0xFF) << 8) | ((u32) (q2 & 0xFF) << 16) | ((u32) (q3 & 0xFF) << 24);
            if (across) ((LdsWord*) turned)[lane * 32 + warp * 4 + k] = w;
            else HF[(size_t) (warp * 128 + k * 32 + lane) * (size_t) nb] = w;
            int s = (q0 + q1) + (q2 + q3);
            s += xlane<1>(s);
            s += xlane<2>(s);
            s += xlane<4>(s);
            if ((lane & 7) == 0) {
                sums[(size_t) (warp * 16 + k * 4 + (lane >> 3)) * (size_t) nb] = (float) s;
            }
        }
        if (!across) return;
        lds_barrier();
#pragma unroll
        for (int i = tid; i < 1024; i += 256) HF[(size_t) i * (size_t) nb] = ((const LdsWord*) turned)[i];
        return;
    }
    float mx = 0.f;
    for (int i = tid; i < hd; i += 256) {
        const float v = m5_sqrelu(hid[i], clamp);
        mx = fmaxf(mx, fabsf(v));
    }
    const float sc = act_scale(forge::ops::team_max<8>(mx, warp, (LdsReal*) wred));
    if (tid == 0) hn[n * nb + b] = sc;
    const float inv = rcpn(sc);
    for (int g = warp; g < hd / 32; g += 8) {
        const float v = m5_sqrelu(hid[g * 32 + lane], clamp);
        const int q = (int) __builtin_rintf(v * inv);
        u32 w = (u32) (q & 0xFF);
        w |= (u32) (xlane<1>(q) & 0xFF) << 8;
        w |= (u32) (xlane<2>(q) & 0xFF) << 16;
        w |= (u32) (xlane<3>(q) & 0xFF) << 24;
        if ((lane & 3) == 0) HF[(size_t) (g * 8 + (lane >> 2)) * (size_t) nb] = w;
        const int s = forge::wsum32i(q);
        if (lane == 0) sums[(size_t) g * (size_t) nb] = (float) s;
    }
}

__global__ void __launch_bounds__(256)
k_plane_mid_256_m5(const PlanHead* head_, const PlaneCall* calls_, float* hid_,
                   u32* HF_, float* sums_, float* hn_, int hid_dim, int up_dim, int B, float clamp, int across_) {
    __shared__ u32 lds[8 + 1024];
    plane_mid_256_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, head_, calls_, hid_, HF_, sums_, hn_, hid_dim, up_dim, B, clamp, across_);
}

__global__ void __launch_bounds__(32)
k_wait_host_m5(const u32* flag_, u32 want, u32 max_ticks, u32* status_) {
#ifndef FORGE_LANES
    const Gptr<const u32> flag = uni_g(flag_);
    const Gptr<u32> status = uni_g(status_);
    if (lane_id() != 0) return;
    const u64 t0 = forge::tp::rtc();
    u32 iter = 0u;
    for (;;) {
        const u32 v = forge::tp::ldv((forge::tp::V*) flag);
        if ((int32_t) (v - want) >= 0) {
            status[0] = 0u;
            return;
        }
        if ((++iter & 63u) == 0u) {
            if (forge::tp::rtc() - t0 > (u64) max_ticks) {
                status[0] = 1u;
                return;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
#else
    (void) flag_;
    (void) want;
    (void) max_ticks;
    const Gptr<u32> status = uni_g(status_);
    if (lane_id() == 0) status[0] = 0u;
#endif
}

FORGE_JOB void set_flag_job(const Spot&, u32* flag_, u32 val) {
    const Gptr<u32> flag = uni_g(flag_);
    const u32 v = (u32) rfl((int) val);
    if (lane_id() == 0) {
#ifndef FORGE_LANES
        forge::tp::stv((forge::tp::V*) flag, v);
        FENCE;
#else
        flag[0] = v;
#endif
    }
}

__global__ void __launch_bounds__(32)
k_set_flag_m5(u32* flag_, u32 val) {
    set_flag_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, flag_, val);
}

FORGE_JOB void copy_u32_job(const Spot& spot, const u32* src_, u32* dst_, int n) {
    const Gptr<const u32> src = uni_g(src_);
    const Gptr<u32> dst = uni_g(dst_);
    const int nn = rfl(n);
    const int i = rfl(spot.job) * 256 + spot.tid;
    if (i < nn) dst[i] = src[i];
}

__global__ void __launch_bounds__(256)
k_copy_u32_m5(const u32* src_, u32* dst_, int n) {
    copy_u32_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, src_, dst_, n);
}

FORGE_JOB void splice_gdp_job(const Spot& spot, const u32* src_, u32* dst_, int twin_cols, int total_cols, int dst_off, int T) {
    const Gptr<const u32> src = uni_g(src_);
    const Gptr<u32> dst = uni_g(dst_);
    const int tc = rfl(twin_cols), tot = rfl(total_cols), off = rfl(dst_off), nt = rfl(T);
    const int t = rfl(spot.job);
    if (t >= nt) return;
    const int tid = spot.tid;
    const Gptr<const forge::u32x4> s4 = (Gptr<const forge::u32x4>) (src + (size_t) t * (size_t) tc);
    const Gptr<forge::u32x4> d4 = (Gptr<forge::u32x4>) (dst + (size_t) t * (size_t) tot + (size_t) off);
    const int n4 = tc >> 2;
    for (int i = tid; i < n4; i += 256) d4[i] = s4[i];
}

__global__ void __launch_bounds__(256)
k_splice_gdp_m5(const u32* src_, u32* dst_, int twin_cols, int total_cols, int dst_off, int T) {
    splice_gdp_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, src_, dst_, twin_cols, total_cols, dst_off, T);
}

__global__ void __launch_bounds__(256)
k_pack_moe_in_m5(const u32* pick_, const u32* weight_, const u32* lat_, u32* dst_, int n_pick, int n_lat) {
    const Gptr<const u32> pick = uni_g(pick_), weight = uni_g(weight_), lat = uni_g(lat_);
    const Gptr<u32> dst = uni_g(dst_);
    const int np = rfl(n_pick), nl = rfl(n_lat);
    const int i = rfl((int) blockIdx.x) * 256 + (int) threadIdx.x;
    if (i < np) dst[i] = pick[i];
    else if (i < 2 * np) dst[i] = weight[i - np];
    else if (i < 2 * np + nl) dst[i] = lat[i - 2 * np];
}

FORGE_JOB void pack_and_stage_moe_in_job(const Spot& spot, const u32* pick_, const u32* weight_, const u32* lat_, u32* wire_, u32* pick_h_, u32* weight_h_, u32* lat_h_, u32* flag_, int n_pick, int n_lat, u32 tag) {
    const Gptr<const u32> pick = uni_g(pick_), weight = uni_g(weight_), lat = uni_g(lat_);
    const Gptr<u32> wire = uni_g(wire_), pick_h = uni_g(pick_h_), weight_h = uni_g(weight_h_), lat_h = uni_g(lat_h_);
    const Gptr<u32> flag = uni_g(flag_);
    const int np = rfl(n_pick), nl = rfl(n_lat);
    const u32 vtag = (u32) rfl((int) tag);
    const int tid = spot.tid;
    for (int i = tid; i < np; i += 256) {
        const u32 p = pick[i];
        const u32 w = weight[i];
        wire[i] = p;
        wire[np + i] = w;
#ifndef FORGE_LANES
        forge::tp::stv((forge::tp::V*) (pick_h + i), p);
        forge::tp::stv((forge::tp::V*) (weight_h + i), w);
#else
        pick_h[i] = p;
        weight_h[i] = w;
#endif
    }
    const int nl4 = nl >> 2;
    const int wbase = 2 * np;
    const Gptr<const forge::u32x4> lat4 = (Gptr<const forge::u32x4>) lat;
    for (int i = tid; i < nl4; i += 256) {
        const forge::u32x4 v = lat4[i];
        wire[wbase + i * 4 + 0] = v.x;
        wire[wbase + i * 4 + 1] = v.y;
        wire[wbase + i * 4 + 2] = v.z;
        wire[wbase + i * 4 + 3] = v.w;
#ifndef FORGE_LANES
        forge::tp::st4((forge::tp::V*) (lat_h + i * 4), __builtin_bit_cast(forge::tp::v4, v));
#else
        ((Gptr<forge::u32x4>) lat_h)[i] = v;
#endif
    }
    for (int i = nl4 * 4 + tid; i < nl; i += 256) {
        const u32 v = lat[i];
        wire[wbase + i] = v;
#ifndef FORGE_LANES
        forge::tp::stv((forge::tp::V*) (lat_h + i), v);
#else
        lat_h[i] = v;
#endif
    }
#ifndef FORGE_LANES
    FENCE;
#endif
    lds_barrier();
    if (tid == 0) {
#ifndef FORGE_LANES
        forge::tp::stv((forge::tp::V*) flag, vtag);
        FENCE;
#else
        flag[0] = vtag;
#endif
    }
}

__global__ void __launch_bounds__(256)
k_pack_and_stage_moe_in_m5(const u32* pick_, const u32* weight_, const u32* lat_,
                           u32* wire_, u32* pick_h_, u32* weight_h_, u32* lat_h_,
                           u32* flag_, int n_pick, int n_lat, u32 tag) {
    pack_and_stage_moe_in_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, pick_, weight_, lat_, wire_, pick_h_, weight_h_, lat_h_, flag_, n_pick, n_lat, tag);
}

FORGE_JOB void unpack_moe_in_job(const Spot& spot, const u32* src_, u32* pick_, u32* weight_, u32* lat_, int n_pick, int n_lat) {
    const Gptr<const u32> src = uni_g(src_);
    const Gptr<u32> pick = uni_g(pick_), weight = uni_g(weight_), lat = uni_g(lat_);
    const int np = rfl(n_pick), nl = rfl(n_lat);
    const int i = rfl(spot.job) * 256 + spot.tid;
    if (i < np) pick[i] = src[i];
    else if (i < 2 * np) weight[i - np] = src[i];
    else if (i < 2 * np + nl) lat[i - 2 * np] = src[i];
}

__global__ void __launch_bounds__(256)
k_unpack_moe_in_m5(const u32* src_, u32* pick_, u32* weight_, u32* lat_, int n_pick, int n_lat) {
    unpack_moe_in_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, src_, pick_, weight_, lat_, n_pick, n_lat);
}

FORGE_JOB void zero_f32_job(const Spot&, float* dst_, int n) {
    const Gptr<float> dst = uni_g(dst_);
    const int nn = rfl(n);
    if ((nn & 3) == 0) {
        const Gptr<f32x4> dst4 = (Gptr<f32x4>) dst;
        const int n4 = nn >> 2;
        for (int i = lane_id(); i < n4; i += 32) dst4[i] = f32x4{0.f, 0.f, 0.f, 0.f};
    } else {
        for (int i = lane_id(); i < nn; i += 32) dst[i] = 0.f;
    }
}

__global__ void __launch_bounds__(32)
k_zero_f32_m5(float* dst_, int n) {
    zero_f32_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, dst_, n);
}

}
