#pragma once

namespace forge::qwen4 {

template <class D> constexpr int kChunkGroups = 2 * D::KH + D::VH;

template <class D>
__global__ void __launch_bounds__(128) k_chunk_ready(const float* raw_, const float* xs_, const float* taps_, const float* past_, float* qk_, float* val_, float eps) {
    static_assert(D::S == 128);
    constexpr int ROW = D::ROW, QK = 2 * D::KH;
    __shared__ float red_[4 * B];
    LdsReal* red = (LdsReal*) red_;
    const int g = rfl((int) blockIdx.x), tile = rfl((int) blockIdx.y), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const int ch = g * 128 + w * 32 + lane;
    const Gptr<const float> raw = uni_g(raw_) + (size_t) tile * B * ROW + ch;
    const Gptr<const float> past = uni_g(past_) + ch;
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_) + tile * B;
    const f32x4 tap = *(Gptr<const f32x4>) (uni_g(taps_) + (size_t) ch * kTaps);
    float x[kHistory + B];
    if (tile) {
#pragma unroll
        for (int i = 0; i < kHistory; ++i) x[i] = raw[(ptrdiff_t) (i - kHistory) * ROW] * xs[i - kHistory];
    } else {
#pragma unroll
        for (int i = 0; i < kHistory; ++i) x[i] = past[(size_t) i * ROW];
    }
#pragma unroll
    for (int b = 0; b < B; ++b) x[kHistory + b] = raw[(size_t) b * ROW] * xs[b];
    float y[B];
#pragma unroll
    for (int b = 0; b < B; ++b)
        y[b] = act<Act::Silu>(fmaf(x[b + 2], tap.z, fmaf(x[b + 1], tap.y, fmaf(x[b], tap.x, x[b + 3] * tap.w))), 0.f);
    if (g >= QK) {
        const Gptr<float> val = uni_g(val_) + (size_t) tile * B * D::VH * 128 + (ch - QK * 128);
#pragma unroll
        for (int b = 0; b < B; ++b) val[(size_t) b * D::VH * 128] = y[b];
        return;
    }
    const Gptr<float> qk = uni_g(qk_) + (size_t) tile * B * QK * 128 + ch;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float ss = wsum32(y[b] * y[b]);
        if (lane == 0) red[b * 4 + w] = ss;
    }
    lds_barrier();
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float ss = red[b * 4] + red[b * 4 + 1] + red[b * 4 + 2] + red[b * 4 + 3];
        qk[(size_t) b * QK * 128] = y[b] * rsqn(ss + eps);
    }
}

FORGE_FI const float FORGE_AS4* fresh(const float FORGE_AS4* p) {
#ifndef FORGE_LANES
    asm volatile("" : "+s"(p));
#endif
    return p;
}
FORGE_FI void settle(float* v) {
#ifndef FORGE_LANES
    asm volatile("" : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]), "+v"(v[4]), "+v"(v[5]), "+v"(v[6]), "+v"(v[7]));
#else
    (void) v;
#endif
}

template <class D>
__global__ void __launch_bounds__(128) k_chunk_run(float* state_, float* past_, u32* half_, const float* qk_, const float* val_, const float* ab_, const float* dt_,
                                                  const float* rate_, const float* raw_, const float* xs_, float* y_, int rows_, float gain) {
    constexpr int S = 128, ROW = D::ROW, QK = 2 * D::KH;
    const int h = rfl((int) blockIdx.x), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id(), col = w * 32 + lane, kh = D::key_head(h), rows = rfl(rows_);
    const Gptr<float> state = uni_g(state_) + (size_t) (h * S + col) * S;
    const Gptr<const float> qv = uni_g(qk_) + kh * S + lane, vv = uni_g(val_) + h * S + col;
    const Gptr<float> out = uni_g(y_) + h * S + col;
    const float FORGE_AS4 *ab = (const float FORGE_AS4*) uni(ab_) + h, *qs = (const float FORGE_AS4*) uni(qk_) + kh * S;
    const float dt = ((const float FORGE_AS4*) uni(dt_))[h], rate = ((const float FORGE_AS4*) uni(rate_))[h];
    float s[S];
#pragma unroll
    for (int i = 0; i < S; i += 4) {
        const f32x4 v = *(Gptr<const f32x4>) (state + i);
        s[i] = v.x;
        s[i + 1] = v.y;
        s[i + 2] = v.z;
        s[i + 3] = v.w;
    }
#pragma nounroll
    for (int t = 0; t < rows; ++t) {
        const float FORGE_AS4 *at = qs + (size_t) t * QK * S, *g = ab + (size_t) t * 2 * D::VH;
        const Gptr<const float> qt = qv + (size_t) t * QK * S;
        const float v = vv[(size_t) t * D::VH * S];
        float both = 0.f;
#pragma unroll
        for (int i = 0; i < S; i += 32) both = fmaf(qt[i], qt[i + D::KH * S], both);
        const float fade = expn(softplusn(g[0] + dt) * rate), beta = sigmn(g[D::VH]);
        float a[8] = {};
        float *x = a, *y = a + 4;
#pragma unroll
        for (int p = 0; p < S; p += 32) {
            const float FORGE_AS4 *q = fresh(at) + p, *k = q + D::KH * S;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                s[p + i] *= fade;
                x[i & 3] = fmaf(s[p + i], k[i], x[i & 3]);
                y[i & 3] = fmaf(s[p + i], q[i], y[i & 3]);
            }
            settle(a);
        }
        const float d = (v - (x[0] + x[1] + x[2] + x[3])) * beta;
        out[(size_t) t * D::VH * S] = fmaf(d, wsum32(both), y[0] + y[1] + y[2] + y[3]) * gain;
#pragma unroll
        for (int p = 0; p < S; p += 32) {
            const float FORGE_AS4* k = fresh(at) + D::KH * S + p;
#pragma unroll
            for (int i = 0; i < 32; ++i) s[p + i] = fmaf(d, k[i], s[p + i]);
#pragma unroll
            for (int i = 0; i < 32; i += 8) settle(s + p + i);
        }
    }
    const auto cap = [](float v) __attribute__((always_inline)) { return fminf(fmaxf(v, -65504.f), 65504.f); };
    const Gptr<u32> half = uni_g(half_) + (size_t) (h * 2 * S + col) * D::HP;
#pragma unroll
    for (int i = 0; i < S; i += 4) {
        *(Gptr<f32x4>) (state + i) = f32x4{s[i], s[i + 1], s[i + 2], s[i + 3]};
        const Gptr<u32> to = half + (size_t) (i / (S / 2)) * S * D::HP + i % (S / 2) / 2;
        to[0] = pack_half(cap(s[i]), cap(s[i + 1]));
        to[1] = pack_half(cap(s[i + 2]), cap(s[i + 3]));
    }
    const Gptr<const float> raw = uni_g(raw_) + (size_t) (rows - kHistory) * ROW;
    const Gptr<float> past = uni_g(past_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_) + (rows - kHistory);
    const auto keep = [&](int ch) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < kHistory; ++i) past[(size_t) i * ROW + ch] = raw[(size_t) i * ROW + ch] * xs[i];
    };
    keep((QK + h) * S + col);
    if (D::leads(h)) {
        keep(kh * S + col);
        keep((D::KH + kh) * S + col);
    }
}

template <class D>
__global__ void __launch_bounds__(128) k_chunk_gate(const float* y_, const float* z_, const float* xs_, const float* gamma_, float* out_, float eps) {
    __shared__ float red_[4 * B];
    LdsReal* red = (LdsReal*) red_;
    const int h = rfl((int) blockIdx.x), tile = rfl((int) blockIdx.y), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id(), col = w * 32 + lane;
    const size_t at = (size_t) (tile * B * D::VH + h) * 128 + col;
    const Gptr<const float> y = uni_g(y_) + at, z = uni_g(z_) + at;
    const Gptr<float> out = uni_g(out_) + at;
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_) + tile * B;
    const float gamma = uni_g(gamma_)[col];
    float v[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        v[b] = y[(size_t) b * D::VH * 128];
        const float ss = wsum32(v[b] * v[b]);
        if (lane == 0) red[b * 4 + w] = ss;
    }
    lds_barrier();
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float ss = red[b * 4] + red[b * 4 + 1] + red[b * 4 + 2] + red[b * 4 + 3];
        out[(size_t) b * D::VH * 128] = v[b] * rsqn(fmaf(ss, 1.f / 128.f, eps)) * gamma * act<kOutGate>(z[(size_t) b * D::VH * 128] * xs[b], 0.f);
    }
}

}
