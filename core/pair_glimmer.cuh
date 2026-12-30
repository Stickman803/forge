#pragma once
#include "full_layer_glimmer.cuh"
#include "pair_wire.cuh"

namespace forge::pair {
using layer::Int4;
using layer::Launch;

constexpr int B = 16, H = 6656, HD = 128, QH = 16, HALF_A = QH * HD, ROWS_A = 2 * HALF_A + 2 * HD, SUMS_A = 4;
constexpr int X_WORDS = H / 4 + H / 256 + 1, X_ROW = (X_WORDS + 3) & ~3;
constexpr float kScore = 3.87f * 0.08838834764831845f;

template <int C> constexpr int quant_words = (C / 4 + C / 256 + 1) * B;
struct Input {
    u32* x;
    float *sums, *scale;
    Input() = default;
    Input(u32* p, int cols) : x(p), sums((float*) p + cols / 4 * B), scale(sums + cols / 256 * B) {}
};

template <int M, int C, int P, int PER>
__global__ void __launch_bounds__(256) product(const uint4* w, const SO* so, const u32* x, const float* sums, float* out, V* tx, u32 tag) {
    constexpr int JOBS = M / 32 * (P / PER);
    int g = blockIdx.x;
    if (tx) {
        if (g < B) {
            const Tx row = Tx(tx) + (size_t) g * X_ROW;
#pragma nounroll
            for (int c = threadIdx.x * 4; c < X_WORDS; c += 1024) {
                v4 v;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = c + i < X_WORDS ? x[(c + i) * B + g] : 0u;
                (row + c).store(v);
            }
            seal_row(Tx(tx), X_ROW, B, g, tag);
            return;
        }
        g -= B;
    }
    const int j = g * 8 + (threadIdx.x >> 5);
    if (j < JOBS) parts_job<M, C, P, PER, 1, B, (PER == P && P > 1)>(w, so, x, sums, out, j);
}

__global__ void __launch_bounds__(256) fetch(V* rx, V* rx_stop, V* tx_stop, u32* ledger, u32 read, u32 tag, u32* x) {
    const int b = blockIdx.x;
    Post{rx, rx_stop, tx_stop, ledger, read, tag, 0}.row(X_ROW, b);
#pragma nounroll
    for (int c = threadIdx.x * 4; c < X_WORDS; c += 1024) {
        const v4 v = fresh(rx + (size_t) b * X_ROW + c);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (c + i < X_WORDS) x[(c + i) * B + b] = v[i];
    }
}

template <bool LOCAL>
__global__ void __launch_bounds__(256) heads(const float* raw, const float* scale, const u64* inc, float* q, float* kv, int p0) {
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), h = j % (QH + 2), b = j / (QH + 2), lane = lane_id();
    if (b >= B) return;
    const float f = scale[b];
    float x[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float* at = raw + (size_t) b * ROWS_A + h * HD + i * 32 + lane;
        x[i] = at[0];
#pragma unroll
        for (int p = 1; p < SUMS_A; ++p) x[i] += at[(size_t) p * B * ROWS_A];
        x[i] *= f;
        ss = fmaf(x[i], x[i], ss);
    }
    if (h <= QH) {
        const float n = rsqn(fmaf(wsum32(ss), 1.f / HD, 1e-5f));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= n;
        if constexpr (LOCAL)
#pragma unroll
            for (int i = 0; i < 2; ++i) rope_pair(x[i], x[i + 2], rope_turn(p0 + b, inc[i * 32 + lane]));
    }
    if (!LOCAL && h >= QH)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = wmax32(x[i]), lo = -wmax32(-x[i]);
            const float sc = (float) (_Float16) fmaxf((hi > lo ? hi - lo : fabsf(hi)) / 15.f, 0x1p-24f);
            const float of = (float) (_Float16) (lo / sc);
            x[i] = (fminf(15.f, fmaxf(0.f, __builtin_rintf(x[i] / sc - of))) + of) * sc;
        }
    float* const to = h < QH ? q + (b * QH + h) * HD : kv + ((size_t) (p0 + b) * 2 + h - QH) * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) to[i * 32 + lane] = x[i];
}

template <class W, bool SEND>
__global__ void __launch_bounds__(512) attend(const float* q_, const float* kv, const float* raw, const float* scale, float* out, V* tx, u32 tag, int p0) {
    const int b = blockIdx.x, h = threadIdx.x >> 5, lane = lane_id(), n = p0 + b + 1;
    const f32x4 q = *(const f32x4*) (q_ + (b * QH + h) * HD + lane * 4);
    f32x4 acc{};
    float z = 0.f, top = kBlind;
#pragma nounroll
    for (int s0 = 0; s0 < n; s0 += 8) {
        const float* at = kv + (size_t) s0 * 2 * HD + lane * 4;
        f32x4 k[8], v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            k[i] = *(const f32x4*) (at + i * 2 * HD);
            v[i] = *(const f32x4*) (at + i * 2 * HD + HD);
        }
        float a[8], m = top;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dot = wsum32(q.x * k[i].x + q.y * k[i].y + q.z * k[i].z + q.w * k[i].w) * kScore;
            a[i] = s0 + i < n ? dot : kBlind;
            m = fmaxf(m, a[i]);
        }
        const float keep = expn(top - m);
        acc *= keep;
        z *= keep;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e = s0 + i < n ? expn(a[i] - m) : 0.f;
            acc += e * v[i];
            z += e;
        }
        top = m;
    }
    const float* gate = raw + (size_t) b * ROWS_A + HALF_A + 2 * HD + h * HD + lane * 4;
    f32x4 g = *(const f32x4*) gate;
#pragma unroll
    for (int p = 1; p < SUMS_A; ++p) g += *(const f32x4*) (gate + (size_t) p * B * ROWS_A);
    const float f = scale[b], r = rcpn(z);
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = acc[i] * r * sigmn(g[i] * f);
    if constexpr (SEND) {
        constexpr u32 ROW = wire_words<W>(HALF_A);
        const Tx row = Tx(tx) + (size_t) b * ROW;
        if constexpr (sizeof(W) == 2) {
            const u32 lo = pack_half(y[0], y[1]), hi = pack_half(y[2], y[3]), lo1 = (u32) xlane<1>((int) lo), hi1 = (u32) xlane<1>((int) hi);
            if (!(lane & 1)) (row + (h * HD / 2 + lane * 2)).store(v4{lo, hi, lo1, hi1});
        } else (row + (h * HD + lane * 4)).store(__builtin_bit_cast(v4, f32x4{y[0], y[1], y[2], y[3]}));
        seal_row(Tx(tx), ROW, B, b, tag);
    } else *(f32x4*) (out + b * HALF_A + h * HD + lane * 4) = f32x4{y[0], y[1], y[2], y[3]};
}

template <class W>
__global__ void __launch_bounds__(256) join(const float* own, V* rx, V* rx_stop, V* tx_stop, u32* ledger, u32 read, u32 tag, u32* x, float* sums, float* scale) {
    __shared__ float red[8];
    const int b = blockIdx.x, w = threadIdx.x >> 5, at = w * 256 + lane_id() * 8;
    constexpr u32 ROW = wire_words<W>(HALF_A);
    float y[2][8];
    load8((Gptr<const float>) (own + b * HALF_A + at), y[0]);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[1][i] = 0.f;
    Post{rx, rx_stop, tx_stop, ledger, read, tag, 1}.row(ROW, b);
    V* const row = rx + (size_t) b * ROW;
    if constexpr (sizeof(W) == 2) add_halves(fresh(row + at / 2), y[1]);
    else {
        add_words(fresh(row + at), y[1], 0);
        add_words(fresh(row + at + 4), y[1], 4);
    }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(y[i >> 3][i & 7]));
    const float sc = input_scale<true>(team_max<8>(am, w, (LdsReal*) red));
    quant_cols<2 * HALF_A, B, 8>(y, rcpn(sc), (Gptr<u32>) x, (Gptr<float>) sums, b, w);
    if (threadIdx.x == 0) scale[b] = sc;
}

template <int F, int P>
__global__ void __launch_bounds__(512) swiglu(const float* part, const float* xs, u32* x, float* sums, float* scale, V* tx, V* rx, V* rx_stop, V* tx_stop, u32* ledger, u32 read, u32 tag) {
    __shared__ float red[17];
    LdsReal* const lds = (LdsReal*) red;
    const Post post{rx, rx_stop, tx_stop, ledger, read, tag, 3};
    const auto meet = [&](float top) __attribute__((always_inline)) {
        lds_barrier();
        if (threadIdx.x == 0) lds[16] = post.highest(Tx(tx), top, blockIdx.x);
        lds_barrier();
        return (float) lds[16];
    };
    glu_quant_job<F, P, B, 16, Act::Silu, true, true>({part, xs, scale, sums, x, 0.f}, blockIdx.x, threadIdx.x >> 5, lds, meet);
}

template <int P, class W>
__global__ void __launch_bounds__(256) give_down(const float* part, const float* xs, V* tx, u32 tag) {
    typedef Cols<H, 8> C;
    constexpr u32 ROW = wire_words<W>(H);
    const int b = blockIdx.x, w = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int at = C::group(i, w) * 256 + lane_id() * 8;
            float y[8];
            load_parts<P>((Gptr<const float>) (part + (size_t) b * H + at), (size_t) B * H, xs[b], y);
            put8<W>(Tx(tx) + (size_t) b * ROW, at, y);
        }
    seal_row(Tx(tx), ROW, B, b, tag);
}

template <int P, class W>
__global__ void __launch_bounds__(256) take_down(float* res, const float* part, const float* xs, const float* post, const float* pre, V* rx, V* rx_stop, V* tx_stop, u32* ledger,
                                                 u32 read, u32 tag, u32* x, float* sums, float* scale) {
    __shared__ float red[resid_norm_lds(8)];
    constexpr u32 ROW = wire_words<W>(H);
    const int b = blockIdx.x;
    const Post wait{rx, rx_stop, tx_stop, ledger, read, tag, 2};
    const auto peer = [&](float (&y)[4][8], int w) __attribute__((always_inline)) {
        wait.row(ROW, b);
        V* const row = rx + (size_t) b * ROW;
        const u32 at = w * 256 + lane_id() * 8;
        const auto add = [&](int from) __attribute__((always_inline)) {
            v4 t[4];
            fresh4(t, row + wire_words<W>(at + from), wire_words<W>(2048));
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (Cols<H, 8>::on(i, w)) {
                    if constexpr (sizeof(W) == 2) add_halves(t[i], y[i]);
                    else add_words(t[i], y[i], from);
                }
        };
        add(0);
        if constexpr (sizeof(W) == 4) add(4);
    };
    resid_norm_job<H, P, B, 8, 1, 1, true, true>({part, xs, post, pre, nullptr, nullptr, res, nullptr, scale, sums, x, 1e-8f, 1e-5f}, b, threadIdx.x >> 5, (LdsReal*) red, peer);
}

template <int ROWS, int VOCAB>
__global__ void __launch_bounds__(256) logits_out(const float* raw, const float* scale, float* to) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= B * ROWS) return;
    const f32x4 r = *(const f32x4*) (raw + i);
    const float f = scale[i / ROWS] * (0.19611613513818404f / 20.f);
    f32x4 y;
#pragma unroll
    for (int k = 0; k < 4; ++k) y[k] = 20.f * tanhf(r[k] * f);
    *(f32x4*) (to + (size_t) (i / ROWS) * VOCAB + i % ROWS) = y;
}

__global__ void __launch_bounds__(256) copy4(const float* from, float* to, int words) {
    for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < words; i += gridDim.x * 1024) *(f32x4*) (to + i) = *(const f32x4*) (from + i);
}

#ifndef FORGE_LANES
__global__ void __launch_bounds__(32) gate(V* go, u32 tag) {
    if (threadIdx.x) return;
    const u64 start = tp::rtc();
    while (tp::ldv(go) != tag && tp::rtc() - start < relay::kMaxTicks) __builtin_amdgcn_s_sleep(1);
}
__global__ void __launch_bounds__(32) stamp(u32* at) {
    if (threadIdx.x == 0) *at = (u32) tp::rtc();
}
#endif

}
