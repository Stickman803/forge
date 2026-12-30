#pragma once
#include "full_layer.cuh"
#include "ops/rdna2_attn.cuh"

namespace forge::layer {

struct Int4 {
    const uint4* codes;
    const SO* scales;
};

template <int M, int C, int B, int R>
__global__ void __launch_bounds__(32) project(const uint4* w, const SO* so, const u32* x, const float* sums, float* out) {
    static_assert(R == 1 || R == 2);
    dense_job<M, C, C / 256, R, B>(w, so, x, sums, out, blockIdx.x);
}

template <int M, int R, int C, int B>
inline void gemv(Launch& run, Int4 w, const Quant<C, B>& q, float* out) {
    run(M / (32 * R), 32, project<M, C, B, R>, w.codes, w.scales, q.x, q.sums, out);
}

template <class S, int B, int RD>
__global__ void __launch_bounds__(256) prepare(const float* raw, const float* scale, const float* gq, const float* gk, const u64* inc,
                                               const u32* pos, const u32* slot, u32* q, u32* k, u32* v, float* qf, float* meta, float score) {
    constexpr int H = S::HD, K = S::QH * H, V = K + S::KVH * H;
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (j < attn_prep_jobs<S>(B))
        attn_prep_job<S, B, 1, RD>({raw, scale, gq, gk, inc, pos, slot, q, k, v, qf, meta, V + S::KVH * H,
                                   0, H, K, H, V, H, 1e-5f, score}, j);
}

template <class S, int B>
__global__ void __launch_bounds__(S::WV * 32)
attend(const u32* k, const u32* v, const u32* q, const float* meta, const float* qf,
                                                    const PageRef* refs, const u32* list, const u32* anc, const int* lo, const int* hi,
                                                    float* part, float2* zr, int span) {
    __shared__ float red[attn_lds(S::WV)];
    attn_job<S, B, false>({k, v, q, meta, qf, refs, nullptr, list, anc, lo, hi, part, zr, span, 1, 0.f},
                          blockIdx.x, threadIdx.x >> 5, (LdsReal*) red);
}

template <class S, int B>
__global__ void __launch_bounds__(128) finish_attention(const float* part, const float2* zr, float* scale, float* sums, float* out, u32* x) {
    __shared__ float red[attn_fin_lds(4)];
    attn_fin_job<S, B, 4, 0>({part, zr, nullptr, nullptr, scale, sums, out, x, 1, 0, 0, 0},
                             blockIdx.x, threadIdx.x >> 5, (LdsReal*) red);
}

template <int C>
__global__ void __launch_bounds__(256) residual(float* res, const float* part, const float* scale, const float* post) {
    static_assert(C % 4 == 0);
    __shared__ float red[8];
    const int b = blockIdx.x, t = threadIdx.x;
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(res) + (size_t) b * C);
    const Gptr<const f32x4> P = (Gptr<const f32x4>) (uni_g(part) + (size_t) b * C);
    const Gptr<const f32x4> G = post ? (Gptr<const f32x4>) uni_g(post) : nullptr;
    float n = ((const float FORGE_AS4*) uni(scale))[b];
    if (G) {
        float ss = 0.f;
        for (int i = t; i < C / 4; i += 256) {
            const f32x4 y = P[i] * n;
            ss = fmaf(y[0], y[0], fmaf(y[1], y[1], fmaf(y[2], y[2], fmaf(y[3], y[3], ss))));
        }
        n *= rsqn(fmaf(team_sum<8>(ss, t >> 5, (LdsReal*) red), 1.f / C, 1e-8f));
        for (int i = t; i < C / 4; i += 256) R[i] += P[i] * (G[i] * n);
    } else {
        for (int i = t; i < C / 4; i += 256) R[i] += P[i] * n;
    }
}

template <class S, int B>
__global__ void __launch_bounds__(32) global_qkv(float* raw, const float* scale) {
    constexpr int HD = S::HD, HEADS = S::QH + 2 * S::KVH;
    const int h = blockIdx.x % HEADS, b = blockIdx.x / HEADS;
    float* p = raw + blockIdx.x * HD + threadIdx.x;
    float v[HD / 32], ss = 0.f;
#pragma unroll
    for (int j = 0; j < HD / 32; ++j) {
        v[j] = p[j * 32] * scale[b];
        ss = fmaf(v[j], v[j], ss);
    }
    const float n = h < S::QH + S::KVH ? rsqn(wsum32(ss) / HD + 1e-5f) : 1.f;
#pragma unroll
    for (int j = 0; j < HD / 32; ++j) {
        float x = v[j] * n;
        if (h >= S::QH) {
            const float hi = wmax32(x), lo = -wmax32(-x);
            const float sc = (float) (_Float16) fmaxf((hi > lo ? hi - lo : fabsf(hi)) / 15.f, 0x1p-24f);
            const float of = (float) (_Float16) (lo / sc);
            x = (fminf(15.f, fmaxf(0.f, __builtin_rintf(x / sc - of))) + of) * sc;
        }
        p[j * 32] = x;
    }
}

template <class S, int B>
__global__ void __launch_bounds__(32) global_prompt(const float* raw, float* part, float2* zr) {
    constexpr int HD = S::HD, ROW = (S::QH + 2 * S::KVH) * HD;
    const int h = blockIdx.x % S::QH, b = blockIdx.x / S::QH, lane = threadIdx.x;
    const float* q = raw + b * ROW + h * HD + lane;
    const float* kv = raw + (S::QH + h / S::HK) * HD + lane;
    float acc[HD / 32] = {}, z = 0.f, top = kBlind;
#pragma nounroll
    for (int i = 0; i <= b; ++i) {
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < HD / 32; ++j) dot = fmaf(q[32 * j], kv[i * ROW + 32 * j], dot);
        const float a = wsum32(dot) * (3.87f / sqrtf((float) HD));
        const float m = fmaxf(a, top), keep = expn(top - m), add = expn(a - m);
        z = fmaf(keep, z, add);
#pragma unroll
        for (int j = 0; j < HD / 32; ++j)
            acc[j] = fmaf(add, kv[i * ROW + S::KVH * HD + 32 * j], keep * acc[j]);
        top = m;
    }
#pragma unroll
    for (int j = 0; j < HD / 32; ++j) part[blockIdx.x * HD + lane + 32 * j] = acc[j];
    if (!lane) zr[blockIdx.x] = float2{z, top * kLog2e};
}

template <class S, int B>
__global__ void __launch_bounds__(128) gated_finish(const float* part, const float2* zr, const float* gate, const float* xs,
                                                   float* scale, float* sums, float* out, u32* x) {
    __shared__ float red[attn_fin_lds(4)];
    attn_fin_job<S, B, 4, 1, true>({part, zr, gate, xs, scale, sums, out, x, 1, S::QH * S::HD, 0, S::HD},
                                   blockIdx.x, threadIdx.x >> 5, (LdsReal*) red);
}

struct GlimmerWeights {
    Int4 qkv, o, gate_up, down;
    const float *pre, *gq, *gk, *ffn, *post_attn, *post_ffn;
};
struct Pages {
    const u64* inc;
    const u32 *pos, *slot, *list, *anc;
    const int *lo, *hi;
    const PageRef* refs;
    u32 *k, *v;
    float* meta;
    int span;
};

template <int B = 16, int H = 6656, int F = 19968, class S = AttnShape<32, 2, 128, 8>>
struct Glimmer {
    static constexpr int A = S::QH * S::HD, QKV = A + 2 * S::KVH * S::HD;
    static_assert(S::KEYS == Keys::I8 && S::FEED == Feed::Scalar && B % S::RT == 0);
    struct Scratch {
        Quant<H, B> h;
        Quant<A, B> a;
        Quant<F, B> f;
        alignas(16) float raw[B * QKV], part[B * A], attn[B * A], y[B * H], gate_up[B * F * 2];
        float2 zr[B * S::QH];
        u32 q[B * S::QH * S::QD];
        float qf[B * S::QH];
    };
    template <int R = 2, int RD = S::HD>
    static void forward(Launch& run, const GlimmerWeights& w, Pages p, Scratch& s, float* res) {
        run(B, 256, normalize<H, B, 0>, res, nullptr, nullptr, nullptr, w.pre, nullptr, s.h.x, s.h.sums, s.h.scale, 1e-5f);
        gemv<QKV, 1>(run, w.qkv, s.h, s.raw);
        run((attn_prep_jobs<S>(B) + 7) / 8, 256, prepare<S, B, RD>, s.raw, s.h.scale, w.gq, w.gk, p.inc,
            p.pos, p.slot, s.q, p.k, p.v, s.qf, p.meta, 3.87f / sqrtf((float) S::HD));
        run(S::jobs(B, 1), S::WV * 32, attend<S, B>, p.k, p.v, s.q, p.meta, s.qf, p.refs, p.list, p.anc,
            p.lo, p.hi, s.part, s.zr, p.span);
        run(B, 128, finish_attention<S, B>, s.part, s.zr, s.a.scale, s.a.sums, s.attn, s.a.x);
        finish<R, false>(run, w, s, res);
    }
    static void global(Launch& run, const GlimmerWeights& w, Int4 gate, Scratch& s, float* res) {
        static_assert(A <= 2 * F);
        run(B, 256, normalize<H, B, 0, false, true>, res, nullptr, nullptr, nullptr, w.pre, nullptr, s.h.x, s.h.sums, s.h.scale, 1e-5f);
        gemv<QKV, 1>(run, w.qkv, s.h, s.raw);
        gemv<A, 1>(run, gate, s.h, s.gate_up);
        run(B * (S::QH + 2 * S::KVH), 32, global_qkv<S, B>, s.raw, s.h.scale);
        run(B * S::QH, 32, global_prompt<S, B>, s.raw, s.part, s.zr);
        run(B, 128, gated_finish<S, B>, s.part, s.zr, s.gate_up, s.h.scale, s.a.scale, s.a.sums, s.attn, s.a.x);
        finish<2, true>(run, w, s, res);
    }
    template <int R, bool HALF>
    static void finish(Launch& run, const GlimmerWeights& w, Scratch& s, float* res) {
        gemv<H, 1>(run, w.o, s.a, s.y);
        run(B, 256, w.post_attn ? normalize<H, B, 1, true, HALF> : normalize<H, B, 1, false, HALF>, res, s.y, s.a.scale, w.post_attn,
            w.ffn, nullptr, s.h.x, s.h.sums, s.h.scale, 1e-5f);
        gemv<2 * F, R>(run, w.gate_up, s.h, s.gate_up);
        run(B, 512, activate<F, B, 16, HALF>, s.gate_up, s.h.scale, s.f.x, s.f.sums, s.f.scale);
        gemv<H, R>(run, w.down, s.f, s.y);
        run(B, 256, residual<H>, res, s.y, s.f.scale, w.post_ffn);
    }
};

}
