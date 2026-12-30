#pragma once
#include "../core/split_glimmer.cuh"
#include "glimmer_read128/hip_glimmer_read128.cuh"

namespace forge::split::reading {
using namespace forge::split;

constexpr int SCAN_ROWS = 4, SCAN_HEADS = 8, SCAN_RUN = 32;
static_assert(QH == 2 * SCAN_HEADS && PAGE == 2 * SCAN_RUN && HD == 128);

template <int B> FORGE_FI float over(float v) {
#ifdef FORGE_LANES
    return fmaxf(v, xlanef<B>(v));
#else
    float r;
    if constexpr (B == 1) asm("v_max_f32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(v));
    else if constexpr (B == 2) asm("v_max_f32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(v));
    else if constexpr (B == 4) asm("v_max_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(v));
    else if constexpr (B == 8) asm("v_max_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(v));
    else asm("v_max_f32 %0, %1, %2" : "=v"(r) : "v"(v), "v"(xlanef<16>(v)));
    return r;
#endif
}
FORGE_FI int dot4_from_0(u32 a, u32 b) {
#ifdef FORGE_LANES
    return dot4(a, b, 0);
#else
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "s"(b));
    return r;
#endif
}
FORGE_FI float larger(float a, float b) {
#ifdef FORGE_LANES
    return fmaxf(a, b);
#else
    float r;
    asm("v_max_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#endif
}

FORGE_FI u32 byte_of(float v, int lane) {
#ifdef FORGE_LANES
    return (u32) (int) __builtin_rintf(v) << (lane % 4 * 8);
#else
    return __builtin_amdgcn_cvt_pk_u8_f32(v, (u32) lane, 0u);
#endif
}

constexpr float kTopNarrow = 3.9068906f;
FORGE_FI int dot8u(u32 a, u32 b, int acc) {
#ifdef FORGE_LANES
    for (int i = 0; i < 8; ++i) acc += (int) ((a >> 4 * i & 15u) * (b >> 4 * i & 15u));
    return acc;
#else
    return (int) __builtin_amdgcn_udot8(a, b, (u32) acc, false);
#endif
}

__global__ void __launch_bounds__(256) narrow_values(const u32* v0, const float* m0, const float* mean0, u32* h0, float* n0, const u32* v1, const float* m1, const float* mean1, u32* h1, float* n1, const u32* pages, int from, int count, const u32* k0, u32* tile0, const u32* k1, u32* tile1) {
    const int word = rfl(from / 8 + (int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    if (word * 8 >= from + count) return;
    const bool two = rfl((int) blockIdx.y) != 0;
    const u32 slot = ((const u32 FORGE_AS4*) uni(pages))[word / 8] * PAGE + (u32) (word % 8) * 8;
    const Gptr<const float> meta = uni_g(two ? m1 : m0), mean = uni_g(two ? mean1 : mean0) + lane * 4;
    const Gptr<const u32x4> from_ = (Gptr<const u32x4>) uni(two ? v1 : v0) + (size_t) (slot / 4) * (HD / 4) + lane;
    const Gptr<f32x4> note = (Gptr<f32x4>) uni(two ? n1 : n0) + slot;
    const Gptr<const u32x4> src = (Gptr<const u32x4>) uni(two ? k1 : k0) + (size_t) slot * 8;
    const Gptr<u32x4> dst = (Gptr<u32x4>) uni(two ? tile1 : tile0) + (size_t) (slot / SCAN_RUN) * SCAN_RUN * 8 + slot % SCAN_RUN;
#pragma unroll
    for (int i = 0; i < 2; ++i) dst[lane % 8 * SCAN_RUN + lane / 8 + 4 * i] = src[lane + 32 * i];
    const u32x4 four[2] = {from_[0], from_[HD / 4]};
    float mid[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) mid[c] = mean[c];
    u32 code[4] = {0, 0, 0, 0};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float size = rcpn(((const float FORGE_AS4*) uni(two ? m1 : m0))[meta_at(slot + (u32) t, 2)]);
        float x[4], hi = -1e30f, lo = 1e30f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            x[c] = fmaf((float) ((int) (four[t / 4][c] << (24 - t % 4 * 8)) >> 24), size, -mid[c]);
            hi = fmaxf(hi, x[c]);
            lo = fminf(lo, x[c]);
        }
        hi = wmax32(hi);
        lo = -wmax32(-lo);
        const float step = fmaxf((hi - lo) * (1.f / 15.f), 1e-12f), up = rcpn(step);
#pragma unroll
        for (int c = 0; c < 4; ++c) code[c] |= (u32) fminf(15.f, fmaxf(0.f, __builtin_rintf((x[c] - lo) * up))) << (4 * t);
        if (lane == t) note[t] = f32x4{meta[meta_at(slot + (u32) t, 0)], log2n(step), up, lo * up};
    }
    *((Gptr<u32x4>) uni(two ? h1 : h0) + (size_t) (slot / 8) * (HD / 4) + lane) = u32x4{code[0], code[1], code[2], code[3]};
}

template <bool LOCAL, bool NARROW = false>
__global__ void __launch_bounds__(128) FORGE_R128_WAVES(6, 6) scan(const u32* k0, const u32* v0, const u32* q0, const float* m0, const float* f0, float* p0, float2* z0, const u32* k1, const u32* v1, const u32* q1, const float* m1, const float* f1, float* p1, float2* z1, const u32* pages, const u32* at, int rows, int ring, int window, int splits, const float* mean0 = nullptr, const float* mean1 = nullptr) {
    static_assert(!NARROW || !LOCAL);
    constexpr int RUNS = PAGE / SCAN_RUN;
    const int w = rfl((int) (threadIdx.x >> 5)), lane = lane_id(), b = rfl((int) blockIdx.x / 2 * SCAN_ROWS + w), first = rfl((int) blockIdx.x % 2 * SCAN_HEADS), split = rfl((int) blockIdx.y);
    if (b >= rows) return;
    const bool two = rfl((int) blockIdx.z) != 0;
    const Gptr<const char> keys = (Gptr<const char>) uni(two ? k1 : k0), values = (Gptr<const char>) uni(two ? v1 : v0) + (NARROW ? 0 : 2048), meta = (Gptr<const char>) uni(two ? m1 : m0);
    const u32 key_at = (u32) lane * (NARROW ? 16 : HD), value_at = (u32) lane * 16, meta_at_ = (u32) (lane / 8 * 32 + lane % 8) * 4;
    const u32 FORGE_AS4* const q = (const u32 FORGE_AS4*) uni(two ? q1 : q0) + (size_t) (b * QH + first) * 32;
    const float FORGE_AS4* const f = (const float FORGE_AS4*) uni(two ? f1 : f0) + b * QH + first;
    const u32 FORGE_AS4* const table = (const u32 FORGE_AS4*) uni(pages);
    const Gptr<float> part = uni_g(two ? p1 : p0);
    const Gptr<f32x2> zr = uni_g((f32x2*) (two ? z1 : z0));
    const int hi = (int) ((const u32 FORGE_AS4*) uni(at))[b], lo = LOCAL ? imax(0, hi - window + 1) : 0;
    const int start = lo / PAGE, n = hi / PAGE - start + 1, to = rfl(start + (split + 1) * n / splits);
    float sum[SCAN_HEADS][4], z[SCAN_HEADS], under[SCAN_HEADS];
    const float shift = (float) (1u << (lane % 8 * 4));
#pragma unroll
    for (int h = 0; h < SCAN_HEADS; ++h) {
        z[h] = 0.f;
        under[h] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) sum[h][c] = 0.f;
    }
#pragma nounroll
    for (int s = rfl(start + split * n / splits); s < to; ++s) {
        const u32 slot = LOCAL ? (u32) s * PAGE % (u32) ring : table[s] * PAGE;
        Gptr<const char> mp = meta + (size_t) slot * 16;
        asm volatile("" : "+s"(mp));
        float ms[RUNS], ml[RUNS], iv[RUNS], of[RUNS], l[RUNS][SCAN_HEADS];
#pragma unroll
        for (int r = 0; r < RUNS; ++r) {
            const int token = s * PAGE + r * SCAN_RUN + lane;
            const bool seen = token >= lo && token <= hi;
            if constexpr (NARROW) {
                const f32x4 m = ((Gptr<const f32x4>) mp)[r * SCAN_RUN + lane];
                ms[r] = seen ? m[0] : 0.f;
                ml[r] = seen ? m[1] : kBlind;
                iv[r] = seen ? m[2] : 0.f;
                of[r] = seen ? m[3] : 0.f;
            } else {
                const Gptr<const float> m = (Gptr<const float>) (mp + (size_t) meta_at_) + r * SCAN_RUN * 4;
                ms[r] = seen ? m[0] : 0.f;
                ml[r] = seen ? m[8] : kBlind;
                iv[r] = seen ? m[16] : 0.f;
            }
        }
        {
            u32x4 k[RUNS][8];
#pragma unroll
            for (int r = 0; r < RUNS; ++r) {
                Gptr<const char> kp = keys + (size_t) (slot + r * SCAN_RUN) * HD + (NARROW ? 2048 : 0);
                asm volatile("" : "+s"(kp));
#pragma unroll
                for (int i = 0; i < 8; ++i) k[r][i] = *(Gptr<const u32x4>) (kp + (size_t) key_at + (NARROW ? i * 512 - 2048 : i * 16));
            }
#pragma unroll
            for (int h = 0; h < SCAN_HEADS; ++h) {
                const u32 FORGE_AS4* ask = q;
                asm volatile("" : "+s"(ask));
                u32 word_of[32];
#pragma unroll
                for (int i = 0; i < 32; ++i) word_of[i] = ask[h * 32 + i];
                FORGE_PIN();
                int d[RUNS][2];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
#pragma unroll
                        for (int r = 0; r < RUNS; ++r)
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                const u32 word = word_of[i * 4 + c + e * 16];
                                d[r][e] = i + c ? dot4(k[r][i + e * 4][c], word, d[r][e]) : dot4_from_0(k[r][i + e * 4][c], word);
                            }
#pragma unroll
                for (int r = 0; r < RUNS; ++r) {
                    l[r][h] = fmaf((float) (d[r][0] + d[r][1]) * ms[r], f[h], ml[r]);
                    asm volatile("" : "+v"(l[r][h]));
                }
            }
        }
        constexpr int WORDS = NARROW ? 4 : 8;
        u32x4 v[RUNS][WORDS];
#pragma unroll
        for (int r = 0; r < RUNS; ++r) {
            Gptr<const char> vp = values + (size_t) (slot + r * SCAN_RUN) * (NARROW ? HD / 2 : HD);
            asm volatile("" : "+s"(vp), "+v"(l[RUNS - 1][SCAN_HEADS - 1]));
#pragma unroll
            for (int i = 0; i < WORDS; ++i) v[r][i] = *(Gptr<const u32x4>) (vp + (size_t) value_at + (i * 512 - (NARROW ? 0 : 2048)));
        }
#pragma unroll
        for (int h = 0; h < SCAN_HEADS; ++h) {
            const float most = over<16>(over<8>(over<4>(over<2>(over<1>(larger(l[0][h], l[1][h])))))), size = exp2n(most);
            int all[4] = {0, 0, 0, 0};
            float share = 0.f, low = 0.f;
#pragma unroll
            for (int r = 0; r < RUNS; ++r) {
                float weight_of = exp2n(l[r][h] + ((NARROW ? kTopNarrow : kTopWeight) - most));
                if constexpr (NARROW) {
                    weight_of = __builtin_rintf(weight_of);
                    low = r ? fmaf(weight_of, of[r], low) : weight_of * of[r];
                }
                share = r ? fmaf(weight_of, iv[r], share) : weight_of * iv[r];
                FORGE_PIN();
                u32 word = NARROW ? (u32) (weight_of * shift) : byte_of(weight_of, lane);
                word |= (u32) xlane<1>((int) word);
                word |= (u32) xlane<2>((int) word);
                if constexpr (NARROW) word |= (u32) xlane<4>((int) word);
#pragma unroll
                for (int i = 0; i < WORDS; ++i) {
                    const u32 weight = (u32) __builtin_amdgcn_readlane((int) word, i * (32 / WORDS));
#pragma unroll
                    for (int c = 0; c < 4; ++c) all[c] = NARROW ? dot8u(v[r][i][c], weight, all[c]) : r + i ? dot4(v[r][i][c], weight, all[c]) : dot4_from_0(v[r][i][c], weight);
                }
            }
            z[h] = fmaf(size, share, z[h]);
            if constexpr (NARROW) under[h] = fmaf(size, low, under[h]);
#pragma unroll
            for (int c = 0; c < 4; ++c) sum[h][c] = fmaf(size, (float) all[c], sum[h][c]);
            FORGE_PIN();
        }
    }
#pragma unroll
    for (int h = 0; h < SCAN_HEADS; ++h) {
        const size_t to_ = (size_t) (split * read128::kChunk + b) * QH + first + h;
        const float all = wsum32(z[h]);
        if constexpr (NARROW) {
            const Gptr<const float> mean = uni_g(two ? mean1 : mean0) + lane * 4;
            const float base = wsum32(under[h]);
#pragma unroll
            for (int c = 0; c < 4; ++c) sum[h][c] += fmaf(mean[c], all, base);
        }
        *(Gptr<f32x4>) (part + to_ * HD + lane * 4) = f32x4{sum[h][0], sum[h][1], sum[h][2], sum[h][3]};
        if (lane == 0) zr[to_] = f32x2{all, all > 0.f ? 0.f : (float) kBlind};
    }
}

}
