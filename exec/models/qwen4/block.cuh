#pragma once

namespace forge::qwen4 {

constexpr int RUN8 = 8, GRAM = RUN8 * RUN8, GATES = 2 * RUN8, KEYS16 = 2 * RUN8;
constexpr int run_blocks(int rows) { return (rows + RUN8 - 1) / RUN8; }

template <int L> FORGE_FI void fmac_share(float& a, float k, float s) {
#ifndef FORGE_LANES
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(k), "v"(s), "n"(L));
#else
    a = fmaf(share<L>(k), s, a);
#endif
}

template <class D> FORGE_FI void tapped(const float* raw_, const float* past_, const float* taps_, int ch, int t0, int T, float (&y)[RUN8]) {
    constexpr int ROW = D::ROW;
    const Gptr<const float> raw = uni_g(raw_) + (size_t) t0 * ROW + ch, past = uni_g(past_) + ch;
    const f32x4 tap = *(Gptr<const f32x4>) (uni_g(taps_) + (size_t) ch * kTaps);
    float x[kHistory + RUN8];
    if (t0) {
#pragma unroll
        for (int i = 0; i < kHistory; ++i) x[i] = raw[(ptrdiff_t) (i - kHistory) * ROW];
    } else {
#pragma unroll
        for (int i = 0; i < kHistory; ++i) x[i] = past[(size_t) i * ROW];
    }
#pragma unroll
    for (int b = 0; b < RUN8; ++b) x[kHistory + b] = raw[(size_t) b * ROW];
#pragma unroll
    for (int b = 0; b < RUN8; ++b)
        y[b] = t0 + b < T ? act<Act::Silu>(fmaf(x[b + 2], tap.z, fmaf(x[b + 1], tap.y, fmaf(x[b], tap.x, x[b + 3] * tap.w))), 0.f) : 0.f;
}

template <int N> FORGE_FI void sums_of_four(float (&v)[N], LdsReal* lds, int lane, int wave) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float s = wsum32(v[i]);
        if (lane == 0) lds[i * 4 + wave] = s;
    }
    lds_barrier();
}

template <class D>
__global__ void __launch_bounds__(128) k_block_keys(const float* raw_, const float* taps_, const float* past_, float* qk_, float* gram_, int T_, float eps) {
    static_assert(D::S == 128);
    __shared__ float lds_[(KEYS16 + GRAM) * 4];
    LdsReal *red = (LdsReal*) lds_, *dots = red + KEYS16 * 4;
    const int kh = rfl((int) blockIdx.x), block = rfl((int) blockIdx.y), d = (int) threadIdx.x, wave = rfl(d >> 5), lane = lane_id(), t0 = block * RUN8, T = rfl(T_);
    float y[2][RUN8], ss[KEYS16];
    tapped<D>(raw_, past_, taps_, (D::KH + kh) * 128 + d, t0, T, y[0]);
    tapped<D>(raw_, past_, taps_, kh * 128 + d, t0, T, y[1]);
#pragma unroll
    for (int i = 0; i < KEYS16; ++i) ss[i] = y[i / RUN8][i % RUN8] * y[i / RUN8][i % RUN8];
    sums_of_four(ss, red, lane, wave);
#pragma unroll
    for (int i = 0; i < KEYS16; ++i) y[i / RUN8][i % RUN8] *= rsqn(red[i * 4] + red[i * 4 + 1] + red[i * 4 + 2] + red[i * 4 + 3] + eps);
    const Gptr<f32x4> qk = (Gptr<f32x4>) (uni_g(qk_) + (size_t) (block * D::KH + kh) * 128 * KEYS16 + d * KEYS16);
#pragma unroll
    for (int i = 0; i < 4; ++i) qk[i] = f32x4{y[i / 2][i % 2 * 4], y[i / 2][i % 2 * 4 + 1], y[i / 2][i % 2 * 4 + 2], y[i / 2][i % 2 * 4 + 3]};
    float p[GRAM];
#pragma unroll
    for (int a = 0; a < RUN8; ++a)
#pragma unroll
        for (int b = 0; b < RUN8; ++b) p[a * RUN8 + b] = a < b ? y[0][a] * y[0][b] : y[0][b] * y[1][a];
    sums_of_four(p, dots, lane, wave);
    if (d < GRAM) uni_g(gram_)[(size_t) (block * D::KH + kh) * GRAM + d] = dots[d * 4] + dots[d * 4 + 1] + dots[d * 4 + 2] + dots[d * 4 + 3];
}

template <class D>
__global__ void __launch_bounds__(128) k_block_values(const float* raw_, const float* taps_, const float* past_, const float* ab_, const float* dt_, const float* rate_, float* val_, float* gates_, int T_) {
    const int h = rfl((int) blockIdx.x), block = rfl((int) blockIdx.y), d = (int) threadIdx.x, t0 = block * RUN8, T = rfl(T_);
    float y[RUN8];
    tapped<D>(raw_, past_, taps_, (2 * D::KH + h) * 128 + d, t0, T, y);
    const Gptr<f32x4> val = (Gptr<f32x4>) (uni_g(val_) + (size_t) (block * D::VH + h) * 128 * RUN8 + d * RUN8);
    val[0] = f32x4{y[0], y[1], y[2], y[3]};
    val[1] = f32x4{y[4], y[5], y[6], y[7]};
    const Gptr<const float> ab = uni_g(ab_) + (size_t) (t0 + d) * 2 * D::VH + h, dt = uni_g(dt_) + h, rate = uni_g(rate_) + h;
    const Gptr<float> gates = uni_g(gates_) + (size_t) (block * D::VH + h) * GATES + d;
    if (d >= RUN8) return;
    const bool on = t0 + d < T;
    gates[0] = on ? expn(softplusn(ab[0] + dt[0]) * rate[0]) : 1.f;
    gates[RUN8] = on ? sigmn(ab[D::VH]) : 0.f;
}

typedef float f32x16 __attribute__((ext_vector_type(16)));

template <class D>
__global__ void __launch_bounds__(128) k_block_run(float* state_, float* past_, u32* half_, const float* qk_, const float* gram_, const float* val_, const float* gates_,
                                                  const float* raw_, float* y_, int rows_, float gain) {
    constexpr int S = 128, ROW = D::ROW, QK = 2 * D::KH, LEG = 16, LEGS = S / LEG;
    const int h = rfl((int) blockIdx.x), col = (int) threadIdx.x, lane = lane_id(), kh = D::key_head(h), rows = rfl(rows_), blocks = run_blocks(rows);
    const Gptr<float> state = uni_g(state_) + (size_t) (h * S + col) * S;
    const Gptr<const f32x4> keys = (Gptr<const f32x4>) (uni_g(qk_) + (size_t) kh * S * KEYS16) + (lane & 15);
    const Gptr<const f32x4> vals = (Gptr<const f32x4>) (uni_g(val_) + (size_t) (h * S + col) * RUN8);
    const Gptr<f32x4> outs = (Gptr<f32x4>) (uni_g(y_) + (size_t) (h * S + col) * RUN8);
    float s[S], k[2][LEG];
#pragma unroll
    for (int i = 0; i < S; i += 4) {
        const f32x4 v = *(Gptr<const f32x4>) (state + i);
        s[i] = v.x;
        s[i + 1] = v.y;
        s[i + 2] = v.z;
        s[i + 3] = v.w;
    }
    const auto fetch = [&](float (&to)[LEG], int b, int leg) __attribute__((always_inline)) {
        FORGE_PIN();
        const Gptr<const f32x4> p = keys + ((size_t) b * D::KH * S * KEYS16 + (size_t) leg * LEG * KEYS16) / 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const f32x4 v = p[r * 16];
#pragma unroll
            for (int c = 0; c < 4; ++c) to[r * 4 + c] = v[c];
        }
        FORGE_PIN();
    };
    fetch(k[0], 0, 0);
#pragma nounroll
    for (int b = 0; b < blocks; ++b) {
        const f32x16 FORGE_AS4* gram = (const f32x16 FORGE_AS4*) (uni(gram_) + (size_t) (b * D::KH + kh) * GRAM);
        const f32x16 gate = *(const f32x16 FORGE_AS4*) (uni(gates_) + (size_t) (b * D::VH + h) * GATES);
        const Gptr<const f32x4> val = vals + (size_t) b * D::VH * S * RUN8 / 4;
        const f32x4 v[2] = {val[0], val[1]};
        float a[KEYS16];
#pragma unroll
        for (int i = 0; i < KEYS16; ++i) a[i] = 0.f;
        each<LEGS>([&](auto leg) __attribute__((always_inline)) {
            fetch(k[(leg.v + 1) & 1], b, (leg.v + 1) % LEGS);
            each<LEG>([&](auto i) __attribute__((always_inline)) {
                each<KEYS16>([&](auto j) __attribute__((always_inline)) { fmac_share<i.v % 4 * 4 + j.v / 4>(a[j.v], k[leg.v & 1][i.v / 4 * 4 + j.v % 4], s[leg.v * LEG + i.v]); });
            });
        });
        FORGE_PIN();
        const f32x16 G[4] = {gram[0], gram[1], gram[2], gram[3]};
        const auto dot = [&](int r, int c) __attribute__((always_inline)) { return G[(r * RUN8 + c) / 16][(r * RUN8 + c) % 16]; };
        float e[RUN8], all = 1.f;
#pragma unroll
        for (int t = 0; t < RUN8; ++t) {
            const float fade = gate[t];
            all *= fade;
#pragma unroll
            for (int u = t; u < RUN8; ++u) {
                a[u] *= fade;
                a[RUN8 + u] *= fade;
            }
#pragma unroll
            for (int j = 0; j < t; ++j) e[j] *= fade;
            e[t] = (v[t / 4][t % 4] - a[t]) * gate[RUN8 + t];
#pragma unroll
            for (int u = t; u < RUN8; ++u) {
                if (u > t) a[u] = fmaf(e[t], dot(t, u), a[u]);
                a[RUN8 + u] = fmaf(e[t], dot(u, t), a[RUN8 + u]);
            }
        }
        const Gptr<f32x4> out = outs + (size_t) b * D::VH * S * RUN8 / 4;
        out[0] = f32x4{a[8], a[9], a[10], a[11]} * gain;
        out[1] = f32x4{a[12], a[13], a[14], a[15]} * gain;
        const int next = imin(b + 1, blocks - 1);
        each<LEGS>([&](auto leg) __attribute__((always_inline)) {
            fetch(k[(leg.v + 1) & 1], leg.v + 1 < LEGS ? b : next, (leg.v + 1) % LEGS);
            each<2>([&](auto g) __attribute__((always_inline)) {
                constexpr int at = leg.v * LEG + g.v * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) s[at + i] *= all;
                each<RUN8>([&](auto j) __attribute__((always_inline)) {
                    each<8>([&](auto i) __attribute__((always_inline)) { fmac_share<i.v % 4 * 4 + j.v / 4>(s[at + i.v], k[leg.v & 1][(g.v * 2 + i.v / 4) * 4 + j.v % 4], e[j.v]); });
                });
            });
        });
        FORGE_PIN();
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
    const auto keep = [&](int ch) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < kHistory; ++i) past[(size_t) i * ROW + ch] = raw[(size_t) i * ROW + ch];
    };
    keep((QK + h) * S + col);
    if (D::leads(h)) {
        keep(kh * S + col);
        keep((D::KH + kh) * S + col);
    }
}

template <class D>
__global__ void __launch_bounds__(128) k_block_gate(const float* y_, const float* z_, const float* gamma_, float* out_, float eps) {
    __shared__ float red_[RUN8 * 4];
    LdsReal* red = (LdsReal*) red_;
    const int h = rfl((int) blockIdx.x), block = rfl((int) blockIdx.y), col = (int) threadIdx.x, lane = lane_id();
    const Gptr<const f32x4> y = (Gptr<const f32x4>) (uni_g(y_) + (size_t) ((block * D::VH + h) * 128 + col) * RUN8);
    const size_t at = (size_t) (block * RUN8 * D::VH + h) * 128 + col;
    const Gptr<const float> z = uni_g(z_) + at;
    const Gptr<float> out = uni_g(out_) + at;
    const float gamma = uni_g(gamma_)[col];
    const f32x4 v[2] = {y[0], y[1]};
    float ss[RUN8];
#pragma unroll
    for (int b = 0; b < RUN8; ++b) ss[b] = v[b / 4][b % 4] * v[b / 4][b % 4];
    sums_of_four(ss, red, lane, rfl(col >> 5));
#pragma unroll
    for (int b = 0; b < RUN8; ++b) {
        const float sum = red[b * 4] + red[b * 4 + 1] + red[b * 4 + 2] + red[b * 4 + 3];
        out[(size_t) b * D::VH * 128] = v[b / 4][b % 4] * rsqn(fmaf(sum, 1.f / 128.f, eps)) * gamma * act<kOutGate>(z[(size_t) b * D::VH * 128], 0.f);
    }
}

}
