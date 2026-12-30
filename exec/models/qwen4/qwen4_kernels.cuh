#pragma once
#include "../../../core/full_layer_qwen.cuh"
#include "../../../core/ops/rdna2_attn.cuh"
#include "qwen4_shape.hpp"

namespace forge::qwen4 {
using namespace forge::ops;
using namespace forge::layer;

constexpr int H = Model::hidden;
constexpr int HC = Model::streams;
constexpr int HC_DIM = HC * H;
constexpr int HC_LR = Model::stream_rank;
constexpr int F = Model::expert_ffn;
constexpr int NE = Model::experts;
constexpr int K = Model::picked;
constexpr int B = 4;
constexpr int V_ALL = Model::vocab;
constexpr int LAYERS = Model::layers;
constexpr int PLE_LAYER = Model::ngram_layer;
constexpr int PLE_HIST = 9;
constexpr int CONTEXT = Model::context;
constexpr int TILES = 512;
constexpr int PLAIN_TILES = 16;
constexpr int QSA_QH = Model::q_heads;
constexpr int QSA_KVH = Model::kv_heads;
constexpr int QSA_HD = Model::head_dim;
constexpr int QSA_A = QSA_QH * QSA_HD;
constexpr int QSA_QFULL = QSA_QH * 2 * QSA_HD;
constexpr int QSA_KV = QSA_KVH * QSA_HD;
constexpr int QSA_ROT = 64;
constexpr float QSA_ROPE_THETA = 10000000.0f;
constexpr float QSA_SCORE = 0.0625f;
constexpr float RMS_EPS = 1e-6f;

constexpr Act kOutGate = Model::out_gate == Gate::Silu ? Act::Silu : Act::Sigmoid;
using DeltaD = DeltaShape<Model::rec_values, Model::rec_keys, Model::rec_dim, Model::rec_log>;
using DeltaHalf = DeltaShape<Model::rec_values / 2, Model::rec_keys / 2, Model::rec_dim, Model::rec_log>;
using DeltaOwn = DeltaShape<Model::rec_values / 2, Model::rec_keys / 2, Model::rec_dim, Model::rec_log, KeyMap::Cycle>;
constexpr int AXES = 3;
constexpr u32 STEP_HEAD = 2, STEP_WORDS = STEP_HEAD + TILES * B * AXES, HEAD_SOME = 1024, HEAD_ROWS = 4;
using AttnS = AttnShape<QSA_QH, QSA_KVH, QSA_HD, 8, Keys::I8, Feed::Scalar>;
using AttnHalf = AttnShape<QSA_QH / 2, QSA_KVH / 2, QSA_HD, 8, Keys::I8, Feed::Scalar>;
using QwenMoE = PlaneShape<Codec::Iq4Xs, H, F, true, Codec::Q4_K>;
using QwenLayer = Qwen<B, H, F, NE, K, DeltaD>;
constexpr int GDN_A = DeltaD::VH * DeltaD::S;
constexpr int GDN_A_HALF = DeltaHalf::VH * DeltaHalf::S;
constexpr int QSA_A_HALF = (QSA_QH / 2) * QSA_HD;
constexpr int QSA_QFULL_HALF = (QSA_QH / 2) * 2 * QSA_HD;
constexpr int QSA_KV_HALF = (QSA_KVH / 2) * QSA_HD;
constexpr int N_PICKS = B * K;
constexpr int QSA_MAX_PAGES = CONTEXT / kPage;
constexpr int HUB_WIRE_WORDS = B * H / 4 + B + 2 * N_PICKS;
constexpr int TRUNK_WIRE_WORDS = B * H / 4 + B * H / 32 + B;
constexpr int TWIN_WIRE_WORDS = B * H;
constexpr int HEAD_WIRE_WORDS = B * H / 4 + B;

static_assert(DeltaD::ROW == Size::rec_row && HC_DIM == Size::trunk && QSA_A == Size::attn_out && QSA_KV == Size::attn_kv && GDN_A == Size::rec_out);
static_assert((TRUNK_WIRE_WORDS * 4) % 16 == 0);
static_assert(!kLive || (QSA_A == 4096 && QSA_QFULL == 8192 && QSA_KV == 512 && GDN_A == 4096));
static_assert(!kLive || (DeltaHalf::ROW == 4096 && GDN_A_HALF == 2048 && QSA_A_HALF == 2048 && QSA_QFULL_HALF == 4096 && QSA_KV_HALF == 256));
static_assert(!kLive || TRUNK_WIRE_WORDS == 2308);
static_assert(!kLive || (DeltaD::ROW == 8192 && HC_DIM == 8192));
static_assert(!kLive || (QwenMoE::A_BYTES == 917760u && QwenMoE::B_BYTES == 786432u));
static_assert(!kLive || B * H * 4 == 32768);

FORGE_FI float bf16_to_f32(u32 bits16) { return __builtin_bit_cast(float, bits16 << 16); }

FORGE_FI u32 read_u32_unaligned(Gptr<const uint8_t> p) {
    u32 v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

FORGE_FI float read_f16_unaligned(Gptr<const uint8_t> p) {
    unsigned short h;
    __builtin_memcpy(&h, p, 2);
    return (float) __builtin_bit_cast(_Float16, h);
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q5k(const uint8_t* w_, const u32* x_, const float* sum_,
                                                  const float* xs_, float* out_, int rows) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * (B_);
    out_ += tile * (B_ * rows);
    sum_ += tile * (B_ * C / 32);
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id(), sub = lane & 7;
    const Gptr<const uint8_t> wr = uni_g(w_) + (size_t) row * (C / 256) * 176;
    const u32 FORGE_AS4* x = (const u32 FORGE_AS4*) uni(x_);
    const float FORGE_AS4* sum = (const float FORGE_AS4*) uni(sum_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    float acc[B_] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const Gptr<const uint8_t> p = wr + (size_t) (i >> 3) * 176;
        const u32x4 hdr = *(Gptr<const u32x4>) p;
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] & 0xffffu));
        const float dmin = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] >> 16));
        const u32 sh = (u32) ((sub & 3) * 8);
        const u32 s0 = (hdr[1] >> sh) & 0xffu, s4 = (hdr[2] >> sh) & 0xffu, s8 = (hdr[3] >> sh) & 0xffu;
        const int mul = sub < 4 ? (int) (s0 & 63u) : (int) ((s8 & 15u) | ((s0 >> 6) << 4));
        const int off = sub < 4 ? (int) (s4 & 63u) : (int) ((s8 >> 4) | ((s4 >> 6) << 4));
        const float scale = d * (float) mul;
        const float shift = -dmin * (float) off;
        const u32x4 h0 = *(Gptr<const u32x4>) (p + 16);
        const u32x4 h1 = *(Gptr<const u32x4>) (p + 32);
        const Gptr<const uint8_t> pl = p + 48 + 32 * (sub >> 1);
        const u32x4 l0 = *(Gptr<const u32x4>) pl;
        const u32x4 l1 = *(Gptr<const u32x4>) (pl + 16);
        const u32 hi[8] = {h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]};
        const u32 lo[8] = {l0[0], l0[1], l0[2], l0[3], l1[0], l1[1], l1[2], l1[3]};
        const u32 lsh = (u32) (4 * (sub & 1));
        int v[B_] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 code = ((lo[j] >> lsh) & 0x0f0f0f0fu) | (((hi[j] >> sub) & 0x01010101u) << 4);
            if constexpr (B_ == 4) {
                const u32x4 xv = *(const u32x4 FORGE_AS4*) (x + (i * 8 + j) * 4);
#pragma unroll
                for (int b = 0; b < 4; ++b) v[b] = dot4(code, xv[b], v[b]);
            } else {
#pragma unroll
                for (int b = 0; b < B_; ++b) v[b] = dot4(code, x[(i * 8 + j) * B_ + b], v[b]);
            }
        }
        if constexpr (B_ == 4) {
            const f32x4 sv = *(const f32x4 FORGE_AS4*) (sum + i * 4);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc[b] = fmaf(scale, (float) v[b], acc[b]);
                acc[b] = fmaf(shift, sv[b], acc[b]);
            }
        } else {
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                acc[b] = fmaf(scale, (float) v[b], acc[b]);
                acc[b] = fmaf(shift, sum[i * B_ + b], acc[b]);
            }
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = xs ? y * xs[b] : y;
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q8(const uint8_t* w_, const u32* x_, const float* xs_,
                                                 float* out_, int rows) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * (B_);
    out_ += tile * (B_ * rows);
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id();
    const Gptr<const uint8_t> wr = uni_g(w_) + (size_t) row * (C / 32) * 34;
    const u32 FORGE_AS4* x = (const u32 FORGE_AS4*) uni(x_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    float acc[B_] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const Gptr<const uint8_t> p = wr + (size_t) i * 34;
        const float scale = read_f16_unaligned(p);
        int v[B_] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 code = read_u32_unaligned(p + 2 + 4 * j);
            if constexpr (B_ == 4) {
                const u32x4 xv = *(const u32x4 FORGE_AS4*) (x + (i * 8 + j) * 4);
#pragma unroll
                for (int b = 0; b < 4; ++b) v[b] = dot4(code, xv[b], v[b]);
            } else {
#pragma unroll
                for (int b = 0; b < B_; ++b) v[b] = dot4(code, x[(i * 8 + j) * B_ + b], v[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B_; ++b) acc[b] = fmaf(scale, (float) v[b], acc[b]);
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = xs ? y * xs[b] : y;
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q6k(const uint8_t* w_, const u32* x_, const float* xs_,
                                                  float* out_, int rows) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * (B_);
    out_ += tile * (B_ * rows);
    static_assert(C % 256 == 0);
    constexpr int NB = C / 256;
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id();
    const int half = lane >> 4;
    const int qgrp = (lane >> 2) & 3;
    const int sub4 = lane & 3;
    const int l0 = sub4 * 8;
    const int is = l0 >> 4;
    const int sc_idx = 8 * half + is + 2 * qgrp;
    const int shift_lo = (qgrp >= 2) ? 4 : 0;
    const int shift_hi = 2 * qgrp;
    const int ql_off = 64 * half + (qgrp & 1) * 32 + l0;
    const int qh_off = 128 + 32 * half + l0;
    const int x_sub = half * 32 + qgrp * 8 + sub4 * 2;
    const Gptr<const uint8_t> wr = uni_g(w_) + (size_t) row * NB * 210;
    const u32 FORGE_AS4* x = (const u32 FORGE_AS4*) uni(x_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    struct Blk {
        u32 ql0, ql1, qh0, qh1;
        unsigned short d_raw;
        int8_t sc_raw;
        u32x4 x0, x1;
    };
    const auto load_blk = [&](int blk) __attribute__((always_inline)) {
        const Gptr<const uint8_t> p = wr + (size_t) blk * 210;
        Blk r;
        r.ql0 = read_u32_unaligned(p + ql_off);
        r.ql1 = read_u32_unaligned(p + ql_off + 4);
        r.qh0 = read_u32_unaligned(p + qh_off);
        r.qh1 = read_u32_unaligned(p + qh_off + 4);
        __builtin_memcpy(&r.d_raw, p + 208, 2);
        r.sc_raw = (int8_t) p[192 + sc_idx];
        if constexpr (B_ == 4) {
            r.x0 = *(const u32x4 FORGE_AS4*) (x + (blk * 64 + x_sub) * 4);
            r.x1 = *(const u32x4 FORGE_AS4*) (x + (blk * 64 + x_sub + 1) * 4);
        }
        return r;
    };
    float acc[B_] = {};
    Blk cur = load_blk(0);
#pragma nounroll
    for (int blk = 0; blk < NB; ++blk) {
        Blk nxt;
        if (blk + 1 < NB) nxt = load_blk(blk + 1);
        FORGE_PIN();
        const float sc = (float) __builtin_bit_cast(_Float16, cur.d_raw) * (float) cur.sc_raw;
        const u32 ql[2] = {cur.ql0, cur.ql1}, qh[2] = {cur.qh0, cur.qh1};
        int v[B_] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32 raw = ((ql[j] >> shift_lo) & 0x0f0f0f0fu) | (((qh[j] >> shift_hi) & 0x03030303u) << 4);
            const u32 neg = (raw & 0x20202020u) ^ 0x20202020u;
            const u32 code = (raw & 0x1f1f1f1fu) | (neg * 7u);
            if constexpr (B_ == 4) {
                const u32x4 xv = j ? cur.x1 : cur.x0;
#pragma unroll
                for (int b = 0; b < 4; ++b) v[b] = dot4(code, xv[b], v[b]);
            } else {
#pragma unroll
                for (int b = 0; b < B_; ++b) v[b] = dot4(code, x[(blk * 64 + x_sub + j) * B_ + b], v[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B_; ++b) acc[b] = fmaf(sc, (float) v[b], acc[b]);
        cur = nxt;
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = xs ? y * xs[b] : y;
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_f32(const float* w_, const float* x_, float* out_, int rows) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C);
    out_ += tile * (B_ * rows);
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id();
    const Gptr<const float> w = uni_g(w_) + (size_t) row * C;
    const Gptr<const float> x = uni_g(x_);
    float acc[B_] = {};
    if constexpr (C % 128 == 0) {
#pragma nounroll
        for (int c = lane; c < C; c += 128) {
            const float w0 = w[c], w1 = w[c + 32], w2 = w[c + 64], w3 = w[c + 96];
            float xv[4][B_];
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                const Gptr<const float> xb = x + (size_t) b * C + c;
                xv[0][b] = xb[0];
                xv[1][b] = xb[32];
                xv[2][b] = xb[64];
                xv[3][b] = xb[96];
            }
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                float a = acc[b];
                a = fmaf(w0, xv[0][b], a);
                a = fmaf(w1, xv[1][b], a);
                a = fmaf(w2, xv[2][b], a);
                a = fmaf(w3, xv[3][b], a);
                acc[b] = a;
            }
        }
    } else {
#pragma nounroll
        for (int c = lane; c < C; c += 32) {
            const float wv = w[c];
#pragma unroll
            for (int b = 0; b < B_; ++b) acc[b] = fmaf(wv, x[(size_t) b * C + c], acc[b]);
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = y;
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_bf16(const unsigned short* w_, const float* x_, float* out_, int rows) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C);
    out_ += tile * (B_ * rows);
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id();
    const Gptr<const unsigned short> w = uni_g(w_) + (size_t) row * C;
    const Gptr<const float> x = uni_g(x_);
    float acc[B_] = {};
    if constexpr (C % 128 == 0) {
#pragma nounroll
        for (int c = lane; c < C; c += 128) {
            const u32 r0 = (u32) w[c], r1 = (u32) w[c + 32], r2 = (u32) w[c + 64], r3 = (u32) w[c + 96];
            float xv[4][B_];
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                const Gptr<const float> xb = x + (size_t) b * C + c;
                xv[0][b] = xb[0];
                xv[1][b] = xb[32];
                xv[2][b] = xb[64];
                xv[3][b] = xb[96];
            }
            const float w0 = bf16_to_f32(r0), w1 = bf16_to_f32(r1), w2 = bf16_to_f32(r2), w3 = bf16_to_f32(r3);
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                float a = acc[b];
                a = fmaf(w0, xv[0][b], a);
                a = fmaf(w1, xv[1][b], a);
                a = fmaf(w2, xv[2][b], a);
                a = fmaf(w3, xv[3][b], a);
                acc[b] = a;
            }
        }
    } else {
#pragma nounroll
        for (int c = lane; c < C; c += 32) {
            const float wv = bf16_to_f32((u32) w[c]);
#pragma unroll
            for (int b = 0; b < B_; ++b) acc[b] = fmaf(wv, x[(size_t) b * C + c], acc[b]);
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = y;
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_hc_norm(const float* R_, const float* gamma_, float* xn_, float eps) {
    const int tile = (int) blockIdx.y;
    R_ += tile * (B_ * HC_ * H_);
    xn_ += tile * (B_ * HC_ * H_);
    __shared__ float red[8];
    const int idx = (int) blockIdx.x;
    const int b = idx / HC_, c = idx % HC_;
    const int w = threadIdx.x >> 5;
    const Gptr<const float> R = uni_g(R_) + ((size_t) b * HC_ + c) * H_;
    const Gptr<const float> gamma = uni_g(gamma_) + (size_t) c * H_;
    const Gptr<float> xn = uni_g(xn_) + ((size_t) b * HC_ + c) * H_;
    if constexpr (H_ % 256 == 0 && H_ / 256 <= 8) {
        constexpr int N = H_ / 256;
        float rv[N], gv[N];
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const int d = (int) threadIdx.x + k * 256;
            rv[k] = R[d];
            gv[k] = gamma[d];
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < N; ++k) ss = fmaf(rv[k], rv[k], ss);
        ss = team_sum<8>(ss, w, (LdsReal*) red);
        const float inv = rsqn(fmaf(ss, 1.f / (float) H_, eps));
#pragma unroll
        for (int k = 0; k < N; ++k) xn[(int) threadIdx.x + k * 256] = (rv[k] * inv) * gv[k];
    } else {
        float ss = 0.f;
        for (int d = (int) threadIdx.x; d < H_; d += 256) {
            const float v = R[d];
            ss = fmaf(v, v, ss);
        }
        ss = team_sum<8>(ss, w, (LdsReal*) red);
        const float inv = rsqn(fmaf(ss, 1.f / (float) H_, eps));
        for (int d = (int) threadIdx.x; d < H_; d += 256) xn[d] = (R[d] * inv) * gamma[d];
    }
}

template <int C, int B_, int WV>
__global__ void __launch_bounds__(WV * 32) k_quant_rows(const float* x_, u32* q_, float* sums_, float* scale_) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C);
    q_ += tile * (B_ * C / 4);
    sums_ += tile * (B_ * C / 256);
    scale_ += tile * (B_);
    __shared__ float red[WV];
    const int b = (int) blockIdx.x, w = threadIdx.x >> 5;
    float z[Cols<C, WV>::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < Cols<C, WV>::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (Cols<C, WV>::on(i, w)) {
            load8(uni_g(x_) + (size_t) b * C + Cols<C, WV>::group(i, w) * 256 + lane_id() * 8, z[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    const float sc = act_scale(team_max<WV>(am, w, (LdsReal*) red));
    const Gptr<float> scale = uni_g(scale_);
    quant_cols<C, B_, WV>(z, rcpn(sc), uni_g(q_), uni_g(sums_), b, w);
    if (!threadIdx.x) scale[b] = sc;
}

template <int LR, int HC_, int B_>
__global__ void __launch_bounds__(LR) k_hc_down_silu(float* lo_) {
    const int tile = (int) blockIdx.y;
    lo_ += tile * (B_ * LR);
    const int b = (int) blockIdx.x, i = threadIdx.x;
    const Gptr<float> lo = uni_g(lo_) + (size_t) b * LR;
    const float x = lo[i] * (1.f / (float) HC_);
    lo[i] = act<Act::Silu>(x, 0.f);
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_hc_gate_mean(const float* xn_, const float* gate_, float* mixed_) {
    static_assert(H_ % 4 == 0);
    const int tile = (int) blockIdx.y;
    xn_ += tile * (B_ * HC_ * H_);
    gate_ += tile * (B_ * HC_ * H_);
    mixed_ += tile * (B_ * H_);
    const int b = (int) blockIdx.x;
    const Gptr<const f32x4> xn = (Gptr<const f32x4>) (uni_g(xn_) + (size_t) b * HC_ * H_);
    const Gptr<const f32x4> gate = (Gptr<const f32x4>) (uni_g(gate_) + (size_t) b * HC_ * H_);
    const Gptr<f32x4> mixed = (Gptr<f32x4>) (uni_g(mixed_) + (size_t) b * H_);
    constexpr int H4 = H_ / 4;
    for (int d = threadIdx.x; d < H4; d += 256) {
        f32x4 s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < HC_; ++c) {
            const size_t i = (size_t) c * H4 + d;
            const f32x4 x = xn[i], g = gate[i];
#pragma unroll
            for (int k = 0; k < 4; ++k) s[k] = fmaf(x[k], sigmn(g[k]), s[k]);
        }
        mixed[d] = s * (1.f / (float) HC_);
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_hc_write(float* R_, const float* block_out_, const float* inject_) {
    static_assert(H_ % 4 == 0);
    const int tile = (int) blockIdx.y;
    R_ += tile * (B_ * HC_ * H_);
    block_out_ += tile * (B_ * H_);
    inject_ += tile * (B_ * HC_);
    const int b = (int) blockIdx.x;
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(R_) + (size_t) b * HC_ * H_);
    const Gptr<const f32x4> bo = (Gptr<const f32x4>) (uni_g(block_out_) + (size_t) b * H_);
    const float FORGE_AS4* inj = (const float FORGE_AS4*) uni(inject_) + (size_t) b * HC_;
    float wt[HC_];
#pragma unroll
    for (int c = 0; c < HC_; ++c) wt[c] = 2.f * sigmn(inj[c] * (1.f / (float) HC_));
    constexpr int H4 = H_ / 4;
    for (int d = threadIdx.x; d < H4; d += 256) {
        const f32x4 v = bo[d];
#pragma unroll
        for (int c = 0; c < HC_; ++c) R[(size_t) c * H4 + d] += v * wt[c];
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_hc_combine_write(float* R_, const float* local_, const float* peer_,
                                                          const float* shared_, const float* sh_scale_,
                                                          const float* sg_, const float* inject_) {
    static_assert(H_ % 4 == 0);
    const int tile = (int) blockIdx.y;
    R_ += tile * (B_ * HC_ * H_);
    local_ += tile * (B_ * H_);
    peer_ += tile * (B_ * H_);
    shared_ += tile * (B_ * H_);
    sh_scale_ += tile * (B_);
    sg_ += tile * (B_);
    inject_ += tile * (B_ * HC_);
    const int b = (int) blockIdx.x;
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(R_) + (size_t) b * HC_ * H_);
    const Gptr<const f32x4> loc = (Gptr<const f32x4>) (uni_g(local_) + (size_t) b * H_);
    const Gptr<const f32x4> pe = (Gptr<const f32x4>) (uni_g(peer_) + (size_t) b * H_);
    const Gptr<const f32x4> sh = (Gptr<const f32x4>) (uni_g(shared_) + (size_t) b * H_);
    const float FORGE_AS4* inj = (const float FORGE_AS4*) uni(inject_) + (size_t) b * HC_;
    const float g = sigmn(((const float FORGE_AS4*) uni(sg_))[b]) * ((const float FORGE_AS4*) uni(sh_scale_))[b];
    float wt[HC_];
#pragma unroll
    for (int c = 0; c < HC_; ++c) wt[c] = 2.f * sigmn(inj[c] * (1.f / (float) HC_));
    constexpr int H4 = H_ / 4;
    for (int d = threadIdx.x; d < H4; d += 256) {
        const f32x4 bo = sh[d] * g + (loc[d] + pe[d]);
#pragma unroll
        for (int c = 0; c < HC_; ++c) R[(size_t) c * H4 + d] += bo * wt[c];
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_broadcast_emb(const float* emb_, float* R_) {
    const int tile = (int) blockIdx.y;
    emb_ += tile * (B_ * H_);
    R_ += tile * (B_ * HC_ * H_);
    const int b = (int) blockIdx.x;
    const Gptr<const float> emb = uni_g(emb_) + (size_t) b * H_;
    const Gptr<float> R = uni_g(R_) + (size_t) b * HC_ * H_;
    for (int d = threadIdx.x; d < H_; d += 256) {
        const float v = emb[d];
#pragma unroll
        for (int c = 0; c < HC_; ++c) R[(size_t) c * H_ + d] = v;
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_ple_gate_bcast(const float* key_, const float* query_, const float* val_,
                                                        float* gated_) {
    const int tile = (int) blockIdx.y;
    key_ += tile * (B_ * HC_ * H_);
    query_ += tile * (B_ * HC_ * H_);
    val_ += tile * (B_ * H_);
    gated_ += tile * (B_ * HC_ * H_);
    __shared__ float red[8];
    const int idx = (int) blockIdx.x;
    const int b = idx / HC_, c = idx % HC_;
    const int w = threadIdx.x >> 5;
    const Gptr<const float> key = uni_g(key_) + ((size_t) b * HC_ + c) * H_;
    const Gptr<const float> qry = uni_g(query_) + ((size_t) b * HC_ + c) * H_;
    const Gptr<const float> val = uni_g(val_) + (size_t) b * H_;
    const Gptr<float> gated = uni_g(gated_) + ((size_t) b * HC_ + c) * H_;
    float dot = 0.f;
    for (int d = threadIdx.x; d < H_; d += 256) dot = fmaf(key[d], qry[d], dot);
    const float s = team_sum<8>(dot, w, (LdsReal*) red) * (1.f / sqrtf((float) H_));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
    const float g = sigmn(sgn * mag);
    for (int d = threadIdx.x; d < H_; d += 256) gated[d] = val[d] * g;
}

template <int D_, int HIST_, int B_, bool KEEP = false>
__global__ void __launch_bounds__(256) k_ple_conv_res(float* hist_, const float* norm_g_, const unsigned short* w_,
                                                      float* R_) {
    const Gptr<float> hist = uni_g(hist_);
    const Gptr<const float> ng = uni_g(norm_g_);
    const Gptr<const unsigned short> wt = uni_g(w_);
    const Gptr<float> R = uni_g(R_);
    const int c = (int) (blockIdx.x * 256 + threadIdx.x);
    if (c >= D_) return;
    float h0[HIST_];
#pragma unroll
    for (int r = 0; r < HIST_; ++r) h0[r] = hist[(size_t) c * HIST_ + r];
    float wk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) wk[k] = (float) __builtin_bit_cast(_Float16, wt[(size_t) c * 4 + k]);
#pragma unroll
    for (int t = 0; t < B_; ++t) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = t - HIST_ + 3 * k;
            const float x = p >= 0 ? ng[(size_t) p * D_ + c] : h0[HIST_ + p];
            sum = fmaf(x, wk[k], sum);
        }
        R[(size_t) t * D_ + c] += act<Act::Silu>(sum, 0.f);
    }
    if constexpr (KEEP) return;
#pragma unroll
    for (int r = 0; r < HIST_; ++r) {
        const int p = r + B_ - HIST_;
        hist[(size_t) c * HIST_ + r] = p >= 0 ? ng[(size_t) p * D_ + c] : h0[r + B_];
    }
}

template <int D_, int B_>
__global__ void __launch_bounds__(256) k_add_inplace(float* dst_, const float* src_) {
    const int tile = (int) blockIdx.y;
    dst_ += tile * (B_ * D_);
    src_ += tile * (B_ * D_);
    const Gptr<float> dst = uni_g(dst_);
    const Gptr<const float> src = uni_g(src_);
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < (size_t) B_ * D_) dst[i] += src[i];
}

template <int C, int B_>
__global__ void __launch_bounds__(32) k_pack_ab(const float* alpha_, const float* beta_, float* ab_) {
    const int tile = (int) blockIdx.y;
    alpha_ += tile * (B_ * C);
    beta_ += tile * (B_ * C);
    ab_ += tile * (B_ * 2 * C);
    const int lane = lane_id();
    const Gptr<const float> a = uni_g(alpha_);
    const Gptr<const float> bt = uni_g(beta_);
    const Gptr<float> ab = uni_g(ab_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        ab[(size_t) (b * 2) * C + lane] = a[(size_t) b * C + lane];
        ab[(size_t) (b * 2 + 1) * C + lane] = bt[(size_t) b * C + lane];
    }
}

template <class S, int B_, int RD>
__global__ void __launch_bounds__(256) k_qsa_prep(const float* q_full_, const float* k_raw_, const float* v_raw_,
                                                  const float* gq_, const float* gk_, const u64* inc_,
                                                  const u32* pos_, const u32* slot_, u32* Q_, u32* K_, u32* V_,
                                                  float* qf_, float* meta_, float eps, float score) {
    const int tile = (int) blockIdx.y;
    q_full_ += tile * (B_ * S::QH * 2 * S::HD);
    k_raw_ += tile * (B_ * S::KVH * S::HD);
    v_raw_ += tile * (B_ * S::KVH * S::HD);
    pos_ += tile * (B_ * AXES);
    slot_ += tile * (B_);
    Q_ += tile * (B_ * S::QH * S::QD);
    qf_ += tile * (B_ * S::QH);
    const int v = (int) (blockIdx.x * 8 + (threadIdx.x >> 5));
    constexpr int NQ = B_ * S::QH, TOTAL = B_ * (S::QH + 2 * S::KVH), N = S::HD / 32, HALF = RD / 64;
    if (v >= TOTAL) return;
    const int lane = lane_id();
    const int kind = v < NQ ? 0 : 1 + (v - NQ) % 2;
    const int i = v < NQ ? v : (v - NQ) / 2;
    const int b = kind ? i / S::KVH : i / S::QH;
    const int h = kind ? i % S::KVH : i % S::QH;
    const Gptr<const float> src = kind == 0 ? uni_g(q_full_) + (size_t) b * (S::QH * 2 * S::HD) + (size_t) h * (2 * S::HD)
                                : kind == 1 ? uni_g(k_raw_) + ((size_t) b * S::KVH + h) * S::HD
                                            : uni_g(v_raw_) + ((size_t) b * S::KVH + h) * S::HD;
    float x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) x[j] = src[j * 32 + lane];
    if (kind < 2) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < N; ++j) ss = fmaf(x[j], x[j], ss);
        const float n = rsqn(fmaf(wsum32(ss), 1.f / (float) S::HD, eps));
        const Gptr<const float> g = kind ? uni_g(gk_) : uni_g(gq_);
#pragma unroll
        for (int j = 0; j < N; ++j) x[j] *= n * g[j * 32 + lane];
        const Gptr<const u32> pos = uni_g(pos_) + (size_t) b * AXES;
        const Gptr<const u64> inc = uni_g(inc_);
#pragma unroll
        for (int j = 0; j < HALF; ++j) rope_pair(x[j], x[j + HALF], rope_turn(pos[(j * 32 + lane) % AXES], inc[j * 32 + lane]));
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j) m = fmaxf(m, fabsf(x[j]));
    m = fmaxf(wmax32(m), 1.0e-20f);
    const float k = 127.f * rcpn(m);
    if (kind == 0) {
        const Gptr<uint8_t> Q = (Gptr<uint8_t>) uni(Q_) + (size_t) i * S::QD * 4;
        const Gptr<float> qf = uni_g(qf_);
#pragma unroll
        for (int j = 0; j < N; ++j) Q[j * 32 + lane] = (uint8_t) (int) __builtin_rintf(x[j] * k);
        if (!lane) qf[i] = m * (kLog2e / 127.f) * score;
        return;
    }
    const u32 sl = uni_g(slot_)[b];
    const u32 sa = slot_at<S>(sl / kPage, h, (int) (sl % kPage));
    const Gptr<float> meta = uni_g(meta_);
    if (kind == 1) {
        const Gptr<uint8_t> K = (Gptr<uint8_t>) uni(K_) + (size_t) sa * S::HD;
#pragma unroll
        for (int j = 0; j < N; ++j) K[j * 32 + lane] = (uint8_t) (int) __builtin_rintf(x[j] * k);
        if (!lane) meta[meta_at(sa, 0)] = m * (1.f / 127.f);
    } else {
        const Gptr<uint8_t> V = (Gptr<uint8_t>) uni(V_) + (size_t) (sa / 4) * S::HD * 4 + (sa % 4);
#pragma unroll
        for (int j = 0; j < N; ++j) V[(size_t) (j * 32 + lane) * 4] = (uint8_t) (int) __builtin_rintf(x[j] * k);
        if (!lane) {
            meta[meta_at(sa, 1)] = log2n(m);
            meta[meta_at(sa, 2)] = 127.f * rcpn(m);
        }
    }
}

__global__ void __launch_bounds__(32) k_step_in(const u32* from_, u32* to_) {
    const Gptr<const u32> from = uni_g(from_);
    const Gptr<u32> to = uni_g(to_);
#pragma unroll
    for (u32 i = threadIdx.x; i < STEP_WORDS; i += 32) to[i] = from[i];
}

template <int D_, int HIST_, int B_>
__global__ void __launch_bounds__(256) k_ple_hist_step(float* hist_, const float* norm_g_, const u32* step_) {
    const int count = (int) ((const u32 FORGE_AS4*) uni(step_))[1];
    const int c = (int) (blockIdx.x * 256 + threadIdx.x);
    if (c >= D_ || !count) return;
    const Gptr<float> hist = uni_g(hist_) + (size_t) c * HIST_;
    const Gptr<const float> ng = uni_g(norm_g_);
    float next[HIST_];
#pragma unroll
    for (int r = 0; r < HIST_; ++r) next[r] = r + count >= HIST_ ? ng[(size_t) (r + count - HIST_) * D_ + c] : hist[r + count];
#pragma unroll
    for (int r = 0; r < HIST_; ++r) hist[r] = next[r];
}

__global__ void __launch_bounds__(32) k_head_gmax(
    const float* oh_, float* gm_, int rows, int hwg) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = lane_id();
    const Gptr<const float> oh = (Gptr<const float>)oh_ + (size_t)b * (size_t)rows;
    float m = -3.4e38f;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r < rows) m = fmaxf(m, oh[r]);
    }
    m = wmax32(m);
    if (ln == 0) ((Gptr<float>)gm_)[(size_t)b * 512u + (size_t)wg] = m;
}

__global__ void __launch_bounds__(256) k_head_thr(
    const float* gm_, float* thr_, int* cnt_, int hwg, int want_k) {
    __shared__ float v[512];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> gm = (Gptr<const float>)gm_;
    for (int i = tid; i < 512; i += 256) v[i] = i < hwg ? gm[(size_t)b * 512u + (size_t)i] : -3.4e38f;
    lds_barrier();
    const int target_rank = (hwg < want_k ? hwg : want_k) - 1;
    for (int i = tid; i < hwg; i += 256) {
        int rank = 0;
        const float me = v[i];
        for (int j = 0; j < hwg; ++j) rank += (v[j] > me || (v[j] == me && j < i)) ? 1 : 0;
        if (rank == target_rank) ((Gptr<float>)thr_)[b] = me;
    }
    if (tid == 0) ((Gptr<int>)cnt_)[b] = 0;
}

__global__ void __launch_bounds__(32) k_head_cand(
    const float* oh_, const float* thr_, int* cnt_,
    int* ids_, float* vals_, int rows, int hwg, int id_offset) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = lane_id();
    const float th = ((Gptr<const float>)thr_)[b];
    const Gptr<const float> oh = (Gptr<const float>)oh_ + (size_t)b * (size_t)rows;
    const Gptr<int> ids = (Gptr<int>)ids_;
    const Gptr<float> vals = (Gptr<float>)vals_;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r >= rows) break;
        const float raw_v = oh[r];
        if (raw_v >= th) {
            const int n = atomicAdd(&cnt_[b], 1);
            if (n < (int) HEAD_SOME) {
                ids[(size_t)b * HEAD_SOME + (size_t)n] = r + id_offset;
                vals[(size_t)b * HEAD_SOME + (size_t)n] = raw_v;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_head_some(const int* count_, const int* ids_, const float* vals_, int* out_ids_, float* out_vals_) {
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x;
    const Gptr<const int> ids = (Gptr<const int>) ids_ + (size_t) row * HEAD_SOME;
    const Gptr<const float> vals = (Gptr<const float>) vals_ + (size_t) row * HEAD_SOME;
    const Gptr<int> out_ids = (Gptr<int>) out_ids_;
    const Gptr<float> out_vals = (Gptr<float>) out_vals_ + (size_t) row * HEAD_SOME;
    const int found = ((Gptr<const int>) count_)[row];
    const int count = found < (int) HEAD_SOME ? found : (int) HEAD_SOME;
    for (int i = tid; i < count; i += 256) {
        out_ids[(size_t) HEAD_ROWS + (size_t) row * HEAD_SOME + (size_t) i] = ids[i];
        out_vals[i] = vals[i];
    }
    if (tid == 0) out_ids[row] = found;
}

__global__ void __launch_bounds__(256) k_head_argmax4(
    const float* oh_, int rows, int active_rows, int id_offset, int* out_ids_, float* out_vals_) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int b = (int)(blockIdx.x / 4u);
    const int ch = (int)(blockIdx.x % 4u);
    if (b >= active_rows) return;
    const int rows4 = rows / 4;
    const int chunk4 = (rows4 + 3) / 4;
    const int c0 = ch * chunk4;
    const int c1 = imin(rows4, c0 + chunk4);
    const Gptr<const f32x4> row = (Gptr<const f32x4>)oh_ + (size_t)b * (size_t)rows4;
    float bv = -3.4e38f;
    int bi = 0x7fffffff;
    for (int j = c0 + (int)threadIdx.x; j < c1; j += 256) {
        const f32x4 v = row[j];
        const int base = j * 4;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
        if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
        if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
    }
    const int lane = lane_id();
    const int w = (int)(threadIdx.x >> 5);
    {
        float ov = xlanef<16>(bv);
        int oi = xlane<16>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = xlanef<8>(bv);
        oi = xlane<8>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = xlanef<4>(bv);
        oi = xlane<4>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = xlanef<2>(bv);
        oi = xlane<2>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = xlanef<1>(bv);
        oi = xlane<1>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        sv[w] = bv;
        si[w] = bi;
    }
    lds_barrier();
    if (w == 0) {
        bv = lane < 8 ? sv[lane] : -3.4e38f;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
        float ov = xlanef<4>(bv);
        int oi = xlane<4>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = xlanef<2>(bv);
        oi = xlane<2>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = xlanef<1>(bv);
        oi = xlane<1>(bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        if (lane == 0) {
            ((Gptr<int>)out_ids_)[b * 4 + ch] = bi + id_offset;
            ((Gptr<float>)out_vals_)[b * 4 + ch] = bv;
        }
    }
}

__global__ void __launch_bounds__(32) k_qsa_meta(const u32* step_, int first, u32* pos_, u32* slot_, int* lo_, int* hi_, u32* anc_,
                                                 PageRef* refs_, u32* list_) {
    const int tile = (int) blockIdx.y;
    pos_ += tile * (B * AXES);
    slot_ += tile * (B);
    lo_ += tile * (B);
    hi_ += tile * (B);
    anc_ += tile * (B);
    refs_ += tile * (QSA_MAX_PAGES + 1);
    list_ += tile * (2);
    const int p0 = (int) ((const u32 FORGE_AS4*) uni(step_))[0] + first + tile * B;
    const int lane = lane_id();
    const int pages = (p0 + B + kPage - 1) / kPage;
    const Gptr<const u32> places = uni_g(step_) + STEP_HEAD + (size_t) (first + tile * B) * AXES;
    const Gptr<u32> pos = uni_g(pos_);
    const Gptr<u32> slot = uni_g(slot_);
    const Gptr<int> lo = uni_g(lo_);
    const Gptr<int> hi = uni_g(hi_);
    const Gptr<u32> anc = uni_g(anc_);
    const Gptr<u32> refs = (Gptr<u32>) uni(refs_);
    const Gptr<u32> list = uni_g(list_);
    if (lane < B * AXES) pos[lane] = places[lane];
    if (lane < B) {
        slot[lane] = (u32) (p0 + lane);
        lo[lane] = 0;
        hi[lane] = p0 + lane;
        anc[lane] = 0u;
    }
    for (int pg = lane; pg < pages; pg += 32) {
        const Gptr<u32> rp = refs + (size_t) pg * 4;
        rp[0] = (u32) pg;
        rp[1] = (u32) (pg * kPage);
        rp[2] = (u32) ((1u << B) - 1u);
        rp[3] = (u32) kPage;
    }
    if (lane == 0) {
        list[0] = 0u;
        list[1] = (u32) pages;
    }
}

__global__ void __launch_bounds__(256) k_pack_hub_wire(const u32* flat_x_, const float* scale_, const u32* pick_,
                                                       const float* weight_, u32* wire_) {
    const int tile = (int) blockIdx.y;
    flat_x_ += tile * (B * H / 4);
    scale_ += tile * (B);
    pick_ += tile * (N_PICKS);
    weight_ += tile * (N_PICKS);
    wire_ += tile * (HUB_WIRE_WORDS);
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4;
    const Gptr<const u32x4> fx4 = (Gptr<const u32x4>) uni_g(flat_x_);
    const Gptr<u32x4> out4 = (Gptr<u32x4>) uni_g(wire_);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) out4[i] = fx4[i];
    const Gptr<const float> sc = uni_g(scale_);
    const Gptr<const u32> pk = uni_g(pick_);
    const Gptr<const float> wt = uni_g(weight_);
    const Gptr<u32> out = uni_g(wire_);
    if (tid < B) out[FX_W + tid] = __builtin_bit_cast(u32, sc[tid]);
    if (tid < N_PICKS) {
        out[FX_W + B + tid] = pk[tid];
        out[FX_W + B + N_PICKS + tid] = __builtin_bit_cast(u32, wt[tid]);
    }
}

__global__ void __launch_bounds__(256) k_unpack_twin_wire(const u32* wire_, u32* flat_x_, float* scale_, u32* pick_,
                                                          float* weight_) {
    const int tile = (int) blockIdx.y;
    flat_x_ += tile * (B * H / 4);
    scale_ += tile * (B);
    pick_ += tile * (N_PICKS);
    weight_ += tile * (N_PICKS);
    wire_ += tile * (HUB_WIRE_WORDS);
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4;
    const Gptr<const u32x4> in4 = (Gptr<const u32x4>) uni_g(wire_);
    const Gptr<u32x4> fx4 = (Gptr<u32x4>) uni_g(flat_x_);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) fx4[i] = in4[i];
    const Gptr<const u32> in = uni_g(wire_);
    const Gptr<float> sc = uni_g(scale_);
    const Gptr<u32> pk = uni_g(pick_);
    const Gptr<float> wt = uni_g(weight_);
    if (tid < B) sc[tid] = __builtin_bit_cast(float, in[FX_W + tid]);
    if (tid < N_PICKS) {
        pk[tid] = in[FX_W + B + tid];
        wt[tid] = __builtin_bit_cast(float, in[FX_W + B + N_PICKS + tid]);
    }
}

__global__ void __launch_bounds__(256) k_pack_head_wire(const u32* flat_x_, const float* scale_, u32* wire_) {
    const int tile = (int) blockIdx.y;
    flat_x_ += tile * (B * H / 4);
    scale_ += tile * (B);
    wire_ += tile * (HEAD_WIRE_WORDS);
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4;
    const Gptr<const u32x4> fx4 = (Gptr<const u32x4>) uni_g(flat_x_);
    const Gptr<u32x4> out4 = (Gptr<u32x4>) uni_g(wire_);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) out4[i] = fx4[i];
    const Gptr<const float> sc = uni_g(scale_);
    const Gptr<u32> out = uni_g(wire_);
    if (tid < B) out[FX_W + tid] = __builtin_bit_cast(u32, sc[tid]);
}

__global__ void __launch_bounds__(256) k_unpack_head_wire(const u32* wire_, u32* flat_x_, float* scale_) {
    const int tile = (int) blockIdx.y;
    flat_x_ += tile * (B * H / 4);
    scale_ += tile * (B);
    wire_ += tile * (HEAD_WIRE_WORDS);
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4;
    const Gptr<const u32x4> in4 = (Gptr<const u32x4>) uni_g(wire_);
    const Gptr<u32x4> fx4 = (Gptr<u32x4>) uni_g(flat_x_);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) fx4[i] = in4[i];
    const Gptr<const u32> in = uni_g(wire_);
    const Gptr<float> sc = uni_g(scale_);
    if (tid < B) sc[tid] = __builtin_bit_cast(float, in[FX_W + tid]);
}

__global__ void __launch_bounds__(256) k_tap_row(const float* mixed_, float* taps_) {
    const size_t b = (size_t) blockIdx.y * B + blockIdx.x;
    const Gptr<const float> from = uni_g(mixed_) + b * H;
    const Gptr<float> to = uni_g(taps_) + b * 5 * H;
    for (int c = (int) threadIdx.x; c < H; c += 256) to[c] = from[c];
}

__global__ void __launch_bounds__(32) k_copy_f32(const float* src_, float* dst_, int n) {
    const Gptr<const float> src = uni_g(src_) + blockIdx.y * n;
    const Gptr<float> dst = uni_g(dst_) + blockIdx.y * n;
    for (int i = (int) (blockIdx.x * 32 + lane_id()); i < n; i += (int) gridDim.x * 32) dst[i] = src[i];
}

__global__ void __launch_bounds__(32) k_fill_ones(float* dst_, int n) {
    const Gptr<float> dst = uni_g(dst_);
    for (int i = lane_id(); i < n; i += 32) dst[i] = 1.f;
}

__global__ void __launch_bounds__(32) k_stamp(u32* out_) {
    const Gptr<u32> out = uni_g(out_);
    if (!lane_id()) {
#ifndef FORGE_LANES
        u64 t;
        asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t) :: "memory");
        *out = (u32) t;
#else
        *out = 0u;
#endif
    }
}

__global__ void __launch_bounds__(32) k_gate(volatile u32* flag_, u32 want) {
#ifndef FORGE_LANES
    if (!lane_id()) {
        u32 v;
        u32 polls = 0;
        do {
            asm volatile("global_load_dword %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(flag_) : "memory");
            if ((int) (v - want) < 0) __builtin_amdgcn_s_sleep(1);
        } while ((int) (v - want) < 0 && ++polls < 1000000u);
        if ((int) (v - want) < 0) asm volatile("global_store_dword %0, %1, off offset:32 glc slc" : : "v"(flag_), "v"(want) : "memory");
    }
#else
    (void) flag_;
    (void) want;
#endif
}

template <int ROWS>
__global__ void __launch_bounds__(256) k_scatter_logits(const float* part_, int off, int total_v, float* out_) {
    const int tile = (int) blockIdx.y;
    part_ += tile * (B * ROWS);
    out_ += tile * (B * total_v);
    const Gptr<const float> part = uni_g(part_);
    const Gptr<float> out = uni_g(out_);
    const int idx = (int) (blockIdx.x * 256 + threadIdx.x);
    if (idx >= B * ROWS) return;
    const int b = idx / ROWS, r = idx % ROWS;
    out[(size_t) b * total_v + off + r] = part[idx];
}

template <int B_, bool NEED_FS>
FORGE_FI void emit8_flat(Gptr<u32> XF, Gptr<float> FS, int b, int g, const float (&v)[8], float k) {
    const int lane = lane_id();
    u32 w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0 = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(v[i] * k) + 128.f, (u32) i, w0);
        w1 = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(v[i + 4] * k) + 128.f, (u32) i, w1);
    }
    w0 ^= 0x80808080u;
    w1 ^= 0x80808080u;
    const size_t at = (size_t) (g * 64 + lane * 2) * B_ + b;
    XF[at] = w0;
    XF[at + B_] = w1;
    if constexpr (NEED_FS) {
        int s = dot4(w1, 0x01010101u, dot4(w0, 0x01010101u, 0));
        s += xlane<1>(s);
        s += xlane<2>(s);
        if ((lane & 3) == 0) FS[(size_t) (g * 8 + (lane >> 2)) * B_ + b] = (float) s;
    }
}

template <int C, int B_, int WV, bool NEED_FS>
__global__ void __launch_bounds__(WV * 32) k_quant_flat(const float* x_, u32* fx_, float* fs_, float* scale_) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C);
    fx_ += tile * (B_ * C / 4);
    if constexpr (NEED_FS) fs_ += tile * (B_ * C / 32);
    scale_ += tile * B_;
    __shared__ float red[WV];
    const int b = (int) blockIdx.x, w = (int) (threadIdx.x >> 5);
    float z[Cols<C, WV>::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < Cols<C, WV>::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (Cols<C, WV>::on(i, w)) {
            load8(uni_g(x_) + (size_t) b * C + Cols<C, WV>::group(i, w) * 256 + lane_id() * 8, z[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    const float sc = act_scale(team_max<WV>(am, w, (LdsReal*) red));
    const float k = rcpn(sc);
    const Gptr<u32> fx = uni_g(fx_);
    const Gptr<float> fs = NEED_FS ? uni_g(fs_) : Gptr<float>(nullptr);
#pragma unroll
    for (int i = 0; i < Cols<C, WV>::NG; ++i)
        if (Cols<C, WV>::on(i, w)) emit8_flat<B_, NEED_FS>(fx, fs, b, Cols<C, WV>::group(i, w), z[i], k);
    const Gptr<float> scale = uni_g(scale_);
    if (!threadIdx.x) scale[b] = sc;
}

template <int LR, int HC_, int B_>
__global__ void __launch_bounds__(32) k_hc_down_silu_quant_flat(const float* lo_, u32* fx_, float* scale_) {
    static_assert(LR == 256);
    const int tile = (int) blockIdx.y;
    lo_ += tile * (B_ * LR);
    fx_ += tile * (B_ * LR / 4);
    scale_ += tile * B_;
    const int b = (int) blockIdx.x, lane = lane_id();
    float z[8], am = 0.f;
    load8(uni_g(lo_) + (size_t) b * LR + lane * 8, z);
    const float inv_hc = 1.f / (float) HC_;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        z[j] = act<Act::Silu>(z[j] * inv_hc, 0.f);
        am = fmaxf(am, fabsf(z[j]));
    }
    const float sc = act_scale(wmax32(am));
    emit8_flat<B_, false>(uni_g(fx_), Gptr<float>(nullptr), b, 0, z, rcpn(sc));
    const Gptr<float> scale = uni_g(scale_);
    if (!lane) scale[b] = sc;
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_hc_gate_mean_quant_flat(const float* xn_, const float* gate_,
                                                                  float* mixed_, u32* fx_, float* fs_, float* scale_) {
    static_assert(H_ == 2048);
    const int tile = (int) blockIdx.y;
    xn_ += tile * (B_ * HC_ * H_);
    gate_ += tile * (B_ * HC_ * H_);
    mixed_ += tile * (B_ * H_);
    fx_ += tile * (B_ * H_ / 4);
    fs_ += tile * (B_ * H_ / 32);
    scale_ += tile * B_;
    __shared__ float red[8];
    const int b = (int) blockIdx.x, w = (int) (threadIdx.x >> 5), lane = lane_id();
    const Gptr<const f32x4> xn = (Gptr<const f32x4>) (uni_g(xn_) + (size_t) b * HC_ * H_);
    const Gptr<const f32x4> gate = (Gptr<const f32x4>) (uni_g(gate_) + (size_t) b * HC_ * H_);
    const Gptr<f32x4> mixed = (Gptr<f32x4>) (uni_g(mixed_) + (size_t) b * H_);
    constexpr int H4 = H_ / 4;
    const int d0 = w * 64 + lane * 2;
    float v[8], am = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = d0 + p;
        f32x4 s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < HC_; ++c) {
            const size_t idx = (size_t) c * H4 + d;
            const f32x4 x = xn[idx], g = gate[idx];
#pragma unroll
            for (int k = 0; k < 4; ++k) s[k] = fmaf(x[k], sigmn(g[k]), s[k]);
        }
        s = s * (1.f / (float) HC_);
        mixed[d] = s;
        v[p * 4 + 0] = s[0];
        v[p * 4 + 1] = s[1];
        v[p * 4 + 2] = s[2];
        v[p * 4 + 3] = s[3];
#pragma unroll
        for (int k = 0; k < 4; ++k) am = fmaxf(am, fabsf(s[k]));
    }
    const float sc = act_scale(team_max<8>(am, w, (LdsReal*) red));
    emit8_flat<B_, true>(uni_g(fx_), uni_g(fs_), b, w, v, rcpn(sc));
    const Gptr<float> scale = uni_g(scale_);
    if (!threadIdx.x) scale[b] = sc;
}

template <int HID, int B_, int WV>
__global__ void __launch_bounds__(WV * 32) k_activate_flat(const float* part_, const float* xs_, u32* fx_, float* scale_) {
    static_assert(Cols<HID, WV>::NG == 1);
    const int tile = (int) blockIdx.y;
    part_ += tile * (2 * B_ * HID);
    xs_ += tile * B_;
    fx_ += tile * (B_ * HID / 4);
    scale_ += tile * B_;
    __shared__ float red[WV];
    const int b = (int) blockIdx.x, w = (int) (threadIdx.x >> 5), lane = lane_id();
    const float f = ((const float FORGE_AS4*) uni(xs_))[b];
    const Gptr<const float> at = uni_g(part_) + (size_t) b * (2 * HID) + w * 256 + lane * 8;
    float g[8], u[8], z[8], am = 0.f;
    load8(at, g);
    load8(at + HID, u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        z[j] = act<Act::Silu>(g[j] * f, 0.f) * (u[j] * f);
        am = fmaxf(am, fabsf(z[j]));
    }
    const float sc = act_scale(team_max<WV>(am, w, (LdsReal*) red));
    emit8_flat<B_, false>(uni_g(fx_), Gptr<float>(nullptr), b, w, z, rcpn(sc));
    const Gptr<float> scale = uni_g(scale_);
    if (!threadIdx.x) scale[b] = sc;
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q5k_dual(const uint8_t* wa_, const uint8_t* wb_, const u32* x_,
                                                       const float* sum_, const float* xs_,
                                                       float* outa_, float* outb_, int rows_a, int rows_b) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * B_;
    sum_ += tile * (B_ * C / 32);
    outa_ += tile * (B_ * rows_a);
    outb_ += tile * (B_ * rows_b);
    const int blocks_a = (rows_a + 7) >> 3;
    const int wg = (int) blockIdx.x;
    const bool second = wg >= blocks_a;
    const uint8_t* w_ = second ? wb_ : wa_;
    float* out_ = second ? outb_ : outa_;
    const int rows = second ? rows_b : rows_a;
    const int row = rfl((int) ((second ? wg - blocks_a : wg) * 8 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id(), sub = lane & 7;
    const Gptr<const uint8_t> wr = uni_g(w_) + (size_t) row * (C / 256) * 176;
    const u32 FORGE_AS4* x = (const u32 FORGE_AS4*) uni(x_);
    const float FORGE_AS4* sum = (const float FORGE_AS4*) uni(sum_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    float acc[B_] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const Gptr<const uint8_t> p = wr + (size_t) (i >> 3) * 176;
        const u32x4 hdr = *(Gptr<const u32x4>) p;
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] & 0xffffu));
        const float dmin = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] >> 16));
        const u32 sh = (u32) ((sub & 3) * 8);
        const u32 s0 = (hdr[1] >> sh) & 0xffu, s4 = (hdr[2] >> sh) & 0xffu, s8 = (hdr[3] >> sh) & 0xffu;
        const int mul = sub < 4 ? (int) (s0 & 63u) : (int) ((s8 & 15u) | ((s0 >> 6) << 4));
        const int off = sub < 4 ? (int) (s4 & 63u) : (int) ((s8 >> 4) | ((s4 >> 6) << 4));
        const float scale = d * (float) mul;
        const float shift = -dmin * (float) off;
        const u32x4 h0 = *(Gptr<const u32x4>) (p + 16);
        const u32x4 h1 = *(Gptr<const u32x4>) (p + 32);
        const Gptr<const uint8_t> pl = p + 48 + 32 * (sub >> 1);
        const u32x4 l0 = *(Gptr<const u32x4>) pl;
        const u32x4 l1 = *(Gptr<const u32x4>) (pl + 16);
        const u32 hi[8] = {h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]};
        const u32 lo[8] = {l0[0], l0[1], l0[2], l0[3], l1[0], l1[1], l1[2], l1[3]};
        const u32 lsh = (u32) (4 * (sub & 1));
        int v[B_] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 code = ((lo[j] >> lsh) & 0x0f0f0f0fu) | (((hi[j] >> sub) & 0x01010101u) << 4);
            if constexpr (B_ == 4) {
                const u32x4 xv = *(const u32x4 FORGE_AS4*) (x + (i * 8 + j) * 4);
#pragma unroll
                for (int b = 0; b < 4; ++b) v[b] = dot4(code, xv[b], v[b]);
            } else {
#pragma unroll
                for (int b = 0; b < B_; ++b) v[b] = dot4(code, x[(i * 8 + j) * B_ + b], v[b]);
            }
        }
        if constexpr (B_ == 4) {
            const f32x4 sv = *(const f32x4 FORGE_AS4*) (sum + i * 4);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc[b] = fmaf(scale, (float) v[b], acc[b]);
                acc[b] = fmaf(shift, sv[b], acc[b]);
            }
        } else {
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                acc[b] = fmaf(scale, (float) v[b], acc[b]);
                acc[b] = fmaf(shift, sum[i * B_ + b], acc[b]);
            }
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = xs ? y * xs[b] : y;
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q8_dual(const uint8_t* wa_, const uint8_t* wb_, const u32* x_,
                                                      const float* xs_, float* outa_, float* outb_, int rows_a, int rows_b) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * B_;
    outa_ += tile * (B_ * rows_a);
    outb_ += tile * (B_ * rows_b);
    const int blocks_a = (rows_a + 7) >> 3;
    const int wg = (int) blockIdx.x;
    const bool second = wg >= blocks_a;
    const uint8_t* w_ = second ? wb_ : wa_;
    float* out_ = second ? outb_ : outa_;
    const int rows = second ? rows_b : rows_a;
    const int row = rfl((int) ((second ? wg - blocks_a : wg) * 8 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id();
    const Gptr<const uint8_t> wr = uni_g(w_) + (size_t) row * (C / 32) * 34;
    const u32 FORGE_AS4* x = (const u32 FORGE_AS4*) uni(x_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    float acc[B_] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const Gptr<const uint8_t> p = wr + (size_t) i * 34;
        const float scale = read_f16_unaligned(p);
        int v[B_] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 code = read_u32_unaligned(p + 2 + 4 * j);
            if constexpr (B_ == 4) {
                const u32x4 xv = *(const u32x4 FORGE_AS4*) (x + (i * 8 + j) * 4);
#pragma unroll
                for (int b = 0; b < 4; ++b) v[b] = dot4(code, xv[b], v[b]);
            } else {
#pragma unroll
                for (int b = 0; b < B_; ++b) v[b] = dot4(code, x[(i * 8 + j) * B_ + b], v[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B_; ++b) acc[b] = fmaf(scale, (float) v[b], acc[b]);
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = xs ? y * xs[b] : y;
    }
}

template <int C, int VH, int B_>
__global__ void __launch_bounds__(32) k_gdn_ab(const uint8_t* wa_, const uint8_t* wb_, const u32* x_,
                                               const float* xs_, float* ab_) {
    static_assert(B_ == 4);
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * B_;
    ab_ += tile * (B_ * 2 * VH);
    const int wg = (int) blockIdx.x;
    const bool is_beta = wg >= VH;
    const int row = rfl(is_beta ? wg - VH : wg);
    const int lane = lane_id();
    const Gptr<const uint8_t> wr = uni_g(is_beta ? wb_ : wa_) + (size_t) row * (C / 32) * 34;
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(x_);
    float acc[4] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const Gptr<const uint8_t> p = wr + (size_t) i * 34;
        const float scale = read_f16_unaligned(p);
        u32 code[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = read_u32_unaligned(p + 2 + 4 * j);
        FORGE_PIN();
        int v[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32x4 xv = x4[i * 8 + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) v[b] = dot4(code[j], xv[b], v[b]);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[b] = fmaf(scale, (float) v[b], acc[b]);
    }
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    const Gptr<float> ab = uni_g(ab_);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) ab[(size_t) (b * 2 + (is_beta ? 1 : 0)) * VH + row] = xs ? y * xs[b] : y;
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(32) k_proj_f32_w1(const float* w_, const float* x_, float* out_, int rows) {
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C);
    out_ += tile * (B_ * rows);
    const int row = rfl((int) blockIdx.x);
    if (row >= rows) return;
    const int lane = lane_id();
    const Gptr<const float> w = uni_g(w_) + (size_t) row * C;
    const Gptr<const float> x = uni_g(x_);
    float acc[B_] = {};
    if constexpr (C % 128 == 0) {
#pragma nounroll
        for (int c = lane; c < C; c += 128) {
            const float w0 = w[c], w1 = w[c + 32], w2 = w[c + 64], w3 = w[c + 96];
            float xv[4][B_];
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                const Gptr<const float> xb = x + (size_t) b * C + c;
                xv[0][b] = xb[0];
                xv[1][b] = xb[32];
                xv[2][b] = xb[64];
                xv[3][b] = xb[96];
            }
#pragma unroll
            for (int b = 0; b < B_; ++b) {
                float a = acc[b];
                a = fmaf(w0, xv[0][b], a);
                a = fmaf(w1, xv[1][b], a);
                a = fmaf(w2, xv[2][b], a);
                a = fmaf(w3, xv[3][b], a);
                acc[b] = a;
            }
        }
    } else {
#pragma nounroll
        for (int c = lane; c < C; c += 32) {
            const float wv = w[c];
#pragma unroll
            for (int b = 0; b < B_; ++b) acc[b] = fmaf(wv, x[(size_t) b * C + c], acc[b]);
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < B_; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = y;
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(32) k_hc_write_wide(float* R_, const float* block_out_, const float* inject_) {
    static_assert(H_ % 128 == 0);
    constexpr int H4 = H_ / 4, PARTS = H4 / 32;
    const int tile = (int) blockIdx.y;
    R_ += tile * (B_ * HC_ * H_);
    block_out_ += tile * (B_ * H_);
    inject_ += tile * (B_ * HC_);
    const int b = (int) blockIdx.x / PARTS;
    const int d = ((int) blockIdx.x % PARTS) * 32 + lane_id();
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(R_) + (size_t) b * HC_ * H_);
    const Gptr<const f32x4> bo = (Gptr<const f32x4>) (uni_g(block_out_) + (size_t) b * H_);
    const float FORGE_AS4* inj = (const float FORGE_AS4*) uni(inject_) + (size_t) b * HC_;
    const f32x4 v = bo[d];
#pragma unroll
    for (int c = 0; c < HC_; ++c) {
        const float wt = 2.f * sigmn(inj[c] * (1.f / (float) HC_));
        R[(size_t) c * H4 + d] += v * wt;
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(32) k_hc_combine_write_wide(float* R_, const float* local_, const float* peer_,
                                                              const float* shared_, const float* sh_scale_,
                                                              const float* sg_, const float* inject_) {
    static_assert(H_ % 128 == 0);
    constexpr int H4 = H_ / 4, PARTS = H4 / 32;
    const int tile = (int) blockIdx.y;
    R_ += tile * (B_ * HC_ * H_);
    local_ += tile * (B_ * H_);
    peer_ += tile * (B_ * H_);
    shared_ += tile * (B_ * H_);
    sh_scale_ += tile * B_;
    sg_ += tile * B_;
    inject_ += tile * (B_ * HC_);
    const int b = (int) blockIdx.x / PARTS;
    const int d = ((int) blockIdx.x % PARTS) * 32 + lane_id();
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(R_) + (size_t) b * HC_ * H_);
    const Gptr<const f32x4> loc = (Gptr<const f32x4>) (uni_g(local_) + (size_t) b * H_);
    const Gptr<const f32x4> pe = (Gptr<const f32x4>) (uni_g(peer_) + (size_t) b * H_);
    const Gptr<const f32x4> sh = (Gptr<const f32x4>) (uni_g(shared_) + (size_t) b * H_);
    const float FORGE_AS4* inj = (const float FORGE_AS4*) uni(inject_) + (size_t) b * HC_;
    const float g = sigmn(((const float FORGE_AS4*) uni(sg_))[b]) * ((const float FORGE_AS4*) uni(sh_scale_))[b];
    const f32x4 bo = sh[d] * g + (loc[d] + pe[d]);
#pragma unroll
    for (int c = 0; c < HC_; ++c) {
        const float wt = 2.f * sigmn(inj[c] * (1.f / (float) HC_));
        R[(size_t) c * H4 + d] += bo * wt;
    }
}

__global__ void __launch_bounds__(256) k_pack_trunk_wire(const u32* flat_x_, const float* flat_sum_,
                                                         const float* scale_, u32* wire_) {
    const int tile = (int) blockIdx.y;
    flat_x_ += tile * (B * H / 4);
    flat_sum_ += tile * (B * H / 32);
    scale_ += tile * B;
    wire_ += tile * TRUNK_WIRE_WORDS;
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4, FS_W = B * H / 32;
    const Gptr<const u32x4> fx4 = (Gptr<const u32x4>) uni_g(flat_x_);
    const Gptr<u32x4> out4 = (Gptr<u32x4>) uni_g(wire_);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) out4[i] = fx4[i];
    const Gptr<const float> fs = uni_g(flat_sum_);
    const Gptr<const float> sc = uni_g(scale_);
    const Gptr<u32> out = uni_g(wire_);
    if (tid < FS_W) out[FX_W + tid] = __builtin_bit_cast(u32, fs[tid]);
    if (tid < B) out[FX_W + FS_W + tid] = __builtin_bit_cast(u32, sc[tid]);
}

__global__ void __launch_bounds__(256) k_unpack_trunk_wire(const u32* wire_, u32* flat_x_, float* flat_sum_,
                                                           float* scale_) {
    const int tile = (int) blockIdx.y;
    flat_x_ += tile * (B * H / 4);
    flat_sum_ += tile * (B * H / 32);
    scale_ += tile * B;
    wire_ += tile * TRUNK_WIRE_WORDS;
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4, FS_W = B * H / 32;
    const Gptr<const u32x4> in4 = (Gptr<const u32x4>) uni_g(wire_);
    const Gptr<u32x4> fx4 = (Gptr<u32x4>) uni_g(flat_x_);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) fx4[i] = in4[i];
    const Gptr<const u32> in = uni_g(wire_);
    const Gptr<float> fs = uni_g(flat_sum_);
    const Gptr<float> sc = uni_g(scale_);
    if (tid < FS_W) fs[tid] = __builtin_bit_cast(float, in[FX_W + tid]);
    if (tid < B) sc[tid] = __builtin_bit_cast(float, in[FX_W + FS_W + tid]);
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(32) k_hc_write_tp2_wide(float* R_, const float* block_out_, const float* peer_out_,
                                                          const float* inject_) {
    static_assert(H_ % 128 == 0);
    constexpr int H4 = H_ / 4, PARTS = H4 / 32;
    const int tile = (int) blockIdx.y;
    R_ += tile * (B_ * HC_ * H_);
    block_out_ += tile * (B_ * H_);
    peer_out_ += tile * (B_ * H_);
    inject_ += tile * (B_ * HC_);
    const int b = (int) blockIdx.x / PARTS;
    const int d = ((int) blockIdx.x % PARTS) * 32 + lane_id();
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(R_) + (size_t) b * HC_ * H_);
    const Gptr<const f32x4> bo = (Gptr<const f32x4>) (uni_g(block_out_) + (size_t) b * H_);
    const Gptr<const f32x4> pe = (Gptr<const f32x4>) (uni_g(peer_out_) + (size_t) b * H_);
    const float FORGE_AS4* inj = (const float FORGE_AS4*) uni(inject_) + (size_t) b * HC_;
    const f32x4 v = bo[d] + pe[d];
#pragma unroll
    for (int c = 0; c < HC_; ++c) {
        const float wt = 2.f * sigmn(inj[c] * (1.f / (float) HC_));
        R[(size_t) c * H4 + d] += v * wt;
    }
}

template <int H_, int HC_, int B_>
__global__ void __launch_bounds__(256) k_hc_up_mean_q6k(const uint8_t* up_w_, const u32* lo_fx_, const float* lo_sc_,
                                                        const float* xn_, float* mixed_) {
    static_assert(B_ == 4 && HC_ == 4 && H_ % 16 == 0);
    const int tile = (int) blockIdx.y;
    lo_fx_ += tile * (B_ * HC_LR / 4);
    lo_sc_ += tile * B_;
    xn_ += tile * (B_ * HC_ * H_);
    mixed_ += tile * (B_ * H_);
    const int wave = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const int d0 = rfl((int) (blockIdx.x * 8 + wave) * 2);
    if (d0 >= H_) return;
    const int half = lane >> 4;
    const int qgrp = (lane >> 2) & 3;
    const int sub4 = lane & 3;
    const int l0 = sub4 * 8;
    const int is = l0 >> 4;
    const int sc_idx = 8 * half + is + 2 * qgrp;
    const int shift_lo = (qgrp >= 2) ? 4 : 0;
    const int shift_hi = 2 * qgrp;
    const int ql_off = 64 * half + (qgrp & 1) * 32 + l0;
    const int qh_off = 128 + 32 * half + l0;
    const int x_sub = half * 32 + qgrp * 8 + sub4 * 2;
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(lo_fx_);
    const u32x4 xv0 = x4[x_sub];
    const u32x4 xv1 = x4[x_sub + 1];
    const Gptr<const uint8_t> w_base = uni_g(up_w_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(lo_sc_);
    const Gptr<const float> xn = uni_g(xn_);
    const Gptr<float> mixed = uni_g(mixed_);
    struct Blk {
        u32 ql0, ql1, qh0, qh1;
        float d;
        int8_t sc_raw;
    };
    const auto load_row = [&](int r) __attribute__((always_inline)) {
        const Gptr<const uint8_t> p = w_base + (size_t) r * 210u;
        Blk bk;
        bk.ql0 = read_u32_unaligned(p + ql_off);
        bk.ql1 = read_u32_unaligned(p + ql_off + 4);
        bk.qh0 = read_u32_unaligned(p + qh_off);
        bk.qh1 = read_u32_unaligned(p + qh_off + 4);
        bk.d = read_f16_unaligned(p + 208);
        bk.sc_raw = (int8_t) p[192 + sc_idx];
        return bk;
    };
    float acc_m[4] = {};
    const auto run_step = [&](int k, const Blk& cur) __attribute__((always_inline)) {
        const int d = d0 + (k >> 2), c = k & 3;
        const float sc = cur.d * (float) cur.sc_raw;
        const u32 ql[2] = {cur.ql0, cur.ql1}, qh[2] = {cur.qh0, cur.qh1};
        const u32x4 xv[2] = {xv0, xv1};
        int v[4] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32 raw = ((ql[j] >> shift_lo) & 0x0f0f0f0fu) | (((qh[j] >> shift_hi) & 0x03030303u) << 4);
            const u32 neg = (raw & 0x20202020u) ^ 0x20202020u;
            const u32 code = (raw & 0x1f1f1f1fu) | (neg * 7u);
            v[0] = dot4(code, xv[j].x, v[0]);
            v[1] = dot4(code, xv[j].y, v[1]);
            v[2] = dot4(code, xv[j].z, v[2]);
            v[3] = dot4(code, xv[j].w, v[3]);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float g = wsum32(sc * (float) v[b]) * xs[b];
            if (!lane) {
                acc_m[b] = fmaf(xn[((size_t) b * HC_ + c) * H_ + d], sigmn(g), acc_m[b]);
                if (c == HC_ - 1) {
                    mixed[(size_t) b * H_ + d] = acc_m[b] * (1.f / (float) HC_);
                    acc_m[b] = 0.f;
                }
            }
        }
    };
    Blk cur = load_row(d0);
#pragma nounroll
    for (int k = 0; k < 7; ++k) {
        const int kn = k + 1;
        const Blk nxt = load_row((kn & 3) * H_ + d0 + (kn >> 2));
        FORGE_PIN();
        run_step(k, cur);
        cur = nxt;
    }
    run_step(7, cur);
}

struct Chain4 {
    forge::layer::Chain<B> c;
};

template <class D, int B_>
FORGE_FI void delta_fold_coal_job(float* state_, float* past_, const float* logc_, u32* half_, const u32* logk_, const float* logd_, int count) {
    static_assert(D::S == 128 && B_ == 4);
    constexpr int S = D::S, LOG = D::LOG, ROW = D::ROW;
    const int h = rfl((int) (blockIdx.x >> 3));
    const int col_blk = rfl((int) (blockIdx.x & 7));
    const int w = rfl((int) (threadIdx.x >> 5));
    const int lane = lane_id();
    const int col0 = col_blk * 16 + w * 2;
    const int kh = D::key_head(h);
    const int i = lane * 4;
    const Gptr<const float> c = uni_g(logc_) + h * LOG;
    const float end = c[count - 1];
    const float fade = expn(end);
    const Gptr<const float> ld = uni_g(logd_);
    const Gptr<const u32> lk = uni_g(logk_);
    float d0[B_], d1[B_];
    u32 k0[B_], k1[B_];
#pragma unroll
    for (int s = 0; s < B_; ++s) {
        const float ef = s < count ? expn(end - c[s]) : 0.f;
        const size_t db = (size_t) (s * D::VH + h) * S + col0;
        d0[s] = ld[db] * ef;
        d1[s] = ld[db + 1] * ef;
        const Gptr<const u32> kp = lk + (size_t) (s * D::KH + kh) * D::PAIRS + lane * 2;
        k0[s] = kp[0];
        k1[s] = kp[1];
    }
    const Gptr<float> st0 = uni_g(state_) + (size_t) (h * S + col0) * S;
    const Gptr<float> st1 = st0 + S;
    const f32x4 o0 = *(Gptr<const f32x4>) (st0 + i);
    const f32x4 o1 = *(Gptr<const f32x4>) (st1 + i);
    FORGE_PIN();
    const int hi_half = lane >> 4;
    const int sub = (lane & 15) * 2;
    const Gptr<u32> hs0 = uni_g(half_) + (size_t) ((h * 2 + hi_half) * S + col0) * D::HP + sub;
    const Gptr<u32> hs1 = hs0 + D::HP;
    const auto cap = [](float v) __attribute__((always_inline)) { return fminf(fmaxf(v, -65504.f), 65504.f); };
    const auto step_row = [&](f32x4 o, const float (&d)[B_], Gptr<float> st, Gptr<u32> hs) __attribute__((always_inline)) {
        float n0 = o.x * fade, n1 = o.y * fade, n2 = o.z * fade, n3 = o.w * fade;
#pragma unroll
        for (int s = 0; s < B_; ++s) {
            const float ds = d[s];
            n0 = fmaf(low_half(k0[s]), ds, n0);
            n1 = fmaf(high_half(k0[s]), ds, n1);
            n2 = fmaf(low_half(k1[s]), ds, n2);
            n3 = fmaf(high_half(k1[s]), ds, n3);
        }
        *(Gptr<f32x4>) (st + i) = f32x4{n0, n1, n2, n3};
        *(Gptr<u32x2>) hs = u32x2{pack_half(cap(n0), cap(n1)), pack_half(cap(n2), cap(n3))};
    };
    step_row(o0, d0, st0, hs0);
    step_row(o1, d1, st1, hs1);
    const Gptr<float> past = uni_g(past_);
    if (lane < 2) {
        const int col = col0 + lane;
        const auto move = [&](int ch) __attribute__((always_inline)) {
            float v[kHistory];
#pragma unroll
            for (int t = 0; t < kHistory; ++t) v[t] = past[(size_t) (count + t) * ROW + ch];
#pragma unroll
            for (int t = 0; t < kHistory; ++t) past[(size_t) t * ROW + ch] = v[t];
        };
        move((2 * D::KH + h) * S + col);
        if (D::leads(h)) {
            move(kh * S + col);
            move((D::KH + kh) * S + col);
        }
    }
}

template <class D, int B_>
__global__ void __launch_bounds__(256) k_delta_fold_coal(float* state_, float* past_, const float* logc_, u32* half_, const u32* logk_,
                                                         const float* logd_) {
    delta_fold_coal_job<D, B_>(state_, past_, logc_, half_, logk_, logd_, B_);
}

template <class D, int B_>
__global__ void __launch_bounds__(256) k_delta_fold_owed(float* state_, float* past_, const float* logc_, u32* half_, const u32* logk_,
                                                         const float* logd_, const u32* step_) {
    const int count = (int) ((const u32 FORGE_AS4*) uni(step_))[1];
    if (count) delta_fold_coal_job<D, B_>(state_, past_, logc_, half_, logk_, logd_, count);
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q5k_dual_r2(const uint8_t* wa_, const uint8_t* wb_, const u32* x_,
                                                          const float* sum_, const float* xs_,
                                                          float* outa_, float* outb_, int rows_a, int rows_b) {
    static_assert(B_ == 4);
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * B_;
    sum_ += tile * (B_ * C / 32);
    outa_ += tile * (B_ * rows_a);
    outb_ += tile * (B_ * rows_b);
    const int blocks_a = (rows_a + 15) >> 4;
    const int wg = (int) blockIdx.x;
    const bool second = wg >= blocks_a;
    const uint8_t* w_ = second ? wb_ : wa_;
    float* out_ = second ? outb_ : outa_;
    const int rows = second ? rows_b : rows_a;
    const int row0 = rfl((int) ((second ? wg - blocks_a : wg) * 16 + (threadIdx.x >> 5) * 2));
    if (row0 >= rows) return;
    const bool has1 = row0 + 1 < rows;
    const int lane = lane_id(), sub = lane & 7;
    const size_t row_bytes = (size_t) (C / 256) * 176u;
    const Gptr<const uint8_t> wr0 = uni_g(w_) + (size_t) row0 * row_bytes;
    const Gptr<const uint8_t> wr1 = wr0 + (has1 ? row_bytes : 0u);
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(x_);
    const Gptr<const f32x4> sum4 = (Gptr<const f32x4>) uni_g(sum_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    const u32 sh = (u32) ((sub & 3) * 8);
    const u32 lsh = (u32) (4 * (sub & 1));
    const size_t pl_off = 48u + 32u * (size_t) (sub >> 1);
    float acc0[4] = {}, acc1[4] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const size_t boff = (size_t) (i >> 3) * 176u;
        const Gptr<const uint8_t> p0 = wr0 + boff;
        const Gptr<const uint8_t> p1 = wr1 + boff;
        const u32x4 hdr0 = *(Gptr<const u32x4>) p0;
        const u32x4 hdr1 = *(Gptr<const u32x4>) p1;
        const auto dec_sc = [&](const u32x4& hdr, float& sc, float& shf) __attribute__((always_inline)) {
            const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] & 0xffffu));
            const float dmin = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] >> 16));
            const u32 s0 = (hdr[1] >> sh) & 0xffu, s4 = (hdr[2] >> sh) & 0xffu, s8 = (hdr[3] >> sh) & 0xffu;
            const int mul = sub < 4 ? (int) (s0 & 63u) : (int) ((s8 & 15u) | ((s0 >> 6) << 4));
            const int off = sub < 4 ? (int) (s4 & 63u) : (int) ((s8 >> 4) | ((s4 >> 6) << 4));
            sc = d * (float) mul;
            shf = -dmin * (float) off;
        };
        float sc0, shf0, sc1, shf1;
        dec_sc(hdr0, sc0, shf0);
        dec_sc(hdr1, sc1, shf1);
        const u32x4 h0_0 = *(Gptr<const u32x4>) (p0 + 16);
        const u32x4 l0_0 = *(Gptr<const u32x4>) (p0 + pl_off);
        const u32x4 h0_1 = *(Gptr<const u32x4>) (p1 + 16);
        const u32x4 l0_1 = *(Gptr<const u32x4>) (p1 + pl_off);
        FORGE_PIN();
        int v0[4] = {}, v1[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 c0 = ((l0_0[j] >> lsh) & 0x0f0f0f0fu) | (((h0_0[j] >> sub) & 0x01010101u) << 4);
            const u32 c1 = ((l0_1[j] >> lsh) & 0x0f0f0f0fu) | (((h0_1[j] >> sub) & 0x01010101u) << 4);
            const u32x4 xv = x4[i * 8 + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                v0[b] = dot4(c0, xv[b], v0[b]);
                v1[b] = dot4(c1, xv[b], v1[b]);
            }
        }
        const u32x4 h1_0 = *(Gptr<const u32x4>) (p0 + 32);
        const u32x4 l1_0 = *(Gptr<const u32x4>) (p0 + pl_off + 16);
        const u32x4 h1_1 = *(Gptr<const u32x4>) (p1 + 32);
        const u32x4 l1_1 = *(Gptr<const u32x4>) (p1 + pl_off + 16);
        FORGE_PIN();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 c0 = ((l1_0[j] >> lsh) & 0x0f0f0f0fu) | (((h1_0[j] >> sub) & 0x01010101u) << 4);
            const u32 c1 = ((l1_1[j] >> lsh) & 0x0f0f0f0fu) | (((h1_1[j] >> sub) & 0x01010101u) << 4);
            const u32x4 xv = x4[i * 8 + 4 + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                v0[b] = dot4(c0, xv[b], v0[b]);
                v1[b] = dot4(c1, xv[b], v1[b]);
            }
        }
        const f32x4 sv = sum4[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            acc0[b] = fmaf(sc0, (float) v0[b], acc0[b]);
            acc0[b] = fmaf(shf0, sv[b], acc0[b]);
            acc1[b] = fmaf(sc1, (float) v1[b], acc1[b]);
            acc1[b] = fmaf(shf1, sv[b], acc1[b]);
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float y0 = wsum32(acc0[b]);
        const float y1 = wsum32(acc1[b]);
        if (!lane) {
            const float s = xs ? xs[b] : 1.f;
            out[(size_t) b * rows + row0] = xs ? y0 * s : y0;
            if (has1) out[(size_t) b * rows + row0 + 1] = xs ? y1 * s : y1;
        }
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q8_r2(const uint8_t* w_, const u32* x_, const float* xs_,
                                                    float* out_, int rows) {
    static_assert(B_ == 4);
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * B_;
    out_ += tile * (B_ * rows);
    const int row0 = rfl((int) (blockIdx.x * 16 + (threadIdx.x >> 5) * 2));
    if (row0 >= rows) return;
    const bool has1 = row0 + 1 < rows;
    const int lane = lane_id();
    const size_t row_bytes = (size_t) (C / 32) * 34u;
    const Gptr<const uint8_t> wr0 = uni_g(w_) + (size_t) row0 * row_bytes;
    const Gptr<const uint8_t> wr1 = wr0 + (has1 ? row_bytes : 0u);
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(x_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    float acc0[4] = {}, acc1[4] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const Gptr<const uint8_t> p0 = wr0 + (size_t) i * 34u;
        const Gptr<const uint8_t> p1 = wr1 + (size_t) i * 34u;
        const float sc0 = read_f16_unaligned(p0);
        const float sc1 = read_f16_unaligned(p1);
        u32 c0[8], c1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            c0[j] = read_u32_unaligned(p0 + 2 + 4 * j);
            c1[j] = read_u32_unaligned(p1 + 2 + 4 * j);
        }
        FORGE_PIN();
        int v0[4] = {}, v1[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32x4 xv = x4[i * 8 + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                v0[b] = dot4(c0[j], xv[b], v0[b]);
                v1[b] = dot4(c1[j], xv[b], v1[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            acc0[b] = fmaf(sc0, (float) v0[b], acc0[b]);
            acc1[b] = fmaf(sc1, (float) v1[b], acc1[b]);
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float y0 = wsum32(acc0[b]);
        const float y1 = wsum32(acc1[b]);
        if (!lane) {
            const float s = xs ? xs[b] : 1.f;
            out[(size_t) b * rows + row0] = xs ? y0 * s : y0;
            if (has1) out[(size_t) b * rows + row0 + 1] = xs ? y1 * s : y1;
        }
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(128) k_proj_q8_dual_w4(const uint8_t* wa_, const uint8_t* wb_, const u32* x_,
                                                         const float* xs_, float* outa_, float* outb_, int rows_a, int rows_b) {
    static_assert(B_ == 4);
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * B_;
    outa_ += tile * (B_ * rows_a);
    outb_ += tile * (B_ * rows_b);
    const int blocks_a = (rows_a + 3) >> 2;
    const int wg = (int) blockIdx.x;
    const bool second = wg >= blocks_a;
    const uint8_t* w_ = second ? wb_ : wa_;
    float* out_ = second ? outb_ : outa_;
    const int rows = second ? rows_b : rows_a;
    const int row = rfl((int) ((second ? wg - blocks_a : wg) * 4 + (threadIdx.x >> 5)));
    if (row >= rows) return;
    const int lane = lane_id();
    const Gptr<const uint8_t> wr = uni_g(w_) + (size_t) row * (C / 32) * 34u;
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(x_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    float acc[4] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const Gptr<const uint8_t> p = wr + (size_t) i * 34u;
        const float scale = read_f16_unaligned(p);
        u32 code[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = read_u32_unaligned(p + 2 + 4 * j);
        FORGE_PIN();
        int v[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32x4 xv = x4[i * 8 + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) v[b] = dot4(code[j], xv[b], v[b]);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[b] = fmaf(scale, (float) v[b], acc[b]);
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = xs ? y * xs[b] : y;
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(256) k_proj_q6k_r2(const uint8_t* w_, const u32* x_, const float* xs_,
                                                     float* out_, int rows) {
    static_assert(C % 256 == 0 && B_ == 4);
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (xs_) xs_ += tile * B_;
    out_ += tile * (B_ * rows);
    constexpr int NB = C / 256;
    const int row0 = rfl((int) (blockIdx.x * 16 + (threadIdx.x >> 5) * 2));
    if (row0 >= rows) return;
    const bool has1 = row0 + 1 < rows;
    const int lane = lane_id();
    const int half = lane >> 4;
    const int qgrp = (lane >> 2) & 3;
    const int sub4 = lane & 3;
    const int l0 = sub4 * 8;
    const int is = l0 >> 4;
    const int sc_idx = 8 * half + is + 2 * qgrp;
    const int shift_lo = (qgrp >= 2) ? 4 : 0;
    const int shift_hi = 2 * qgrp;
    const int ql_off = 64 * half + (qgrp & 1) * 32 + l0;
    const int qh_off = 128 + 32 * half + l0;
    const int x_sub = half * 32 + qgrp * 8 + sub4 * 2;
    const size_t row_bytes = (size_t) NB * 210u;
    const Gptr<const uint8_t> wr0 = uni_g(w_) + (size_t) row0 * row_bytes;
    const Gptr<const uint8_t> wr1 = wr0 + (has1 ? row_bytes : 0u);
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(x_);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(xs_);
    struct Blk {
        u32 ql0_0, ql1_0, qh0_0, qh1_0;
        u32 ql0_1, ql1_1, qh0_1, qh1_1;
        float sc0, sc1;
    };
    const auto load_blk = [&](int blk) __attribute__((always_inline)) {
        const Gptr<const uint8_t> p0 = wr0 + (size_t) blk * 210u;
        const Gptr<const uint8_t> p1 = wr1 + (size_t) blk * 210u;
        Blk r;
        r.ql0_0 = read_u32_unaligned(p0 + ql_off);
        r.ql1_0 = read_u32_unaligned(p0 + ql_off + 4);
        r.qh0_0 = read_u32_unaligned(p0 + qh_off);
        r.qh1_0 = read_u32_unaligned(p0 + qh_off + 4);
        r.sc0 = read_f16_unaligned(p0 + 208) * (float) (int8_t) p0[192 + sc_idx];
        r.ql0_1 = read_u32_unaligned(p1 + ql_off);
        r.ql1_1 = read_u32_unaligned(p1 + ql_off + 4);
        r.qh0_1 = read_u32_unaligned(p1 + qh_off);
        r.qh1_1 = read_u32_unaligned(p1 + qh_off + 4);
        r.sc1 = read_f16_unaligned(p1 + 208) * (float) (int8_t) p1[192 + sc_idx];
        return r;
    };
    float acc0[4] = {}, acc1[4] = {};
    Blk cur = load_blk(0);
#pragma nounroll
    for (int blk = 0; blk < NB; ++blk) {
        Blk nxt;
        if (blk + 1 < NB) nxt = load_blk(blk + 1);
        const u32x4 xv0 = x4[blk * 64 + x_sub];
        const u32x4 xv1 = x4[blk * 64 + x_sub + 1];
        FORGE_PIN();
        const u32 ql0[2] = {cur.ql0_0, cur.ql1_0}, qh0[2] = {cur.qh0_0, cur.qh1_0};
        const u32 ql1[2] = {cur.ql0_1, cur.ql1_1}, qh1[2] = {cur.qh0_1, cur.qh1_1};
        const u32x4 xv[2] = {xv0, xv1};
        int v0[4] = {}, v1[4] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32 r0 = ((ql0[j] >> shift_lo) & 0x0f0f0f0fu) | (((qh0[j] >> shift_hi) & 0x03030303u) << 4);
            const u32 n0 = (r0 & 0x20202020u) ^ 0x20202020u;
            const u32 c0 = (r0 & 0x1f1f1f1fu) | (n0 * 7u);
            const u32 r1 = ((ql1[j] >> shift_lo) & 0x0f0f0f0fu) | (((qh1[j] >> shift_hi) & 0x03030303u) << 4);
            const u32 n1 = (r1 & 0x20202020u) ^ 0x20202020u;
            const u32 c1 = (r1 & 0x1f1f1f1fu) | (n1 * 7u);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                v0[b] = dot4(c0, xv[j][b], v0[b]);
                v1[b] = dot4(c1, xv[j][b], v1[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            acc0[b] = fmaf(cur.sc0, (float) v0[b], acc0[b]);
            acc1[b] = fmaf(cur.sc1, (float) v1[b], acc1[b]);
        }
        cur = nxt;
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float y0 = wsum32(acc0[b]);
        const float y1 = wsum32(acc1[b]);
        if (!lane) {
            const float s = xs ? xs[b] : 1.f;
            out[(size_t) b * rows + row0] = xs ? y0 * s : y0;
            if (has1) out[(size_t) b * rows + row0 + 1] = xs ? y1 * s : y1;
        }
    }
}

template <int C, int VH, int B_>
__global__ void __launch_bounds__(256) k_proj_q5k_dual_r2_ab(const uint8_t* wa_, const uint8_t* wb_,
                                                             const uint8_t* w_alpha_, const uint8_t* w_beta_,
                                                             const u32* x_, const float* sum_, const float* ab_xs_,
                                                             float* outa_, float* outb_, float* ab_,
                                                             int rows_a, int rows_b) {
    static_assert(B_ == 4 && VH % 2 == 0);
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C / 4);
    if (ab_xs_) ab_xs_ += tile * B_;
    sum_ += tile * (B_ * C / 32);
    outa_ += tile * (B_ * rows_a);
    outb_ += tile * (B_ * rows_b);
    ab_ += tile * (B_ * 2 * VH);
    const int blocks_a = (rows_a + 15) >> 4;
    const int blocks_b = (rows_b + 15) >> 4;
    const int wg = (int) blockIdx.x;
    const int lane = lane_id();
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(x_);
    if (wg >= blocks_a + blocks_b) {
        const int ab_row0 = rfl((int) ((wg - blocks_a - blocks_b) * 16 + (threadIdx.x >> 5) * 2));
        if (ab_row0 >= 2 * VH) return;
        const bool is_beta = ab_row0 >= VH;
        const int r0 = is_beta ? ab_row0 - VH : ab_row0;
        const size_t rb8 = (size_t) (C / 32) * 34u;
        const Gptr<const uint8_t> wr0 = uni_g(is_beta ? w_beta_ : w_alpha_) + (size_t) r0 * rb8;
        const Gptr<const uint8_t> wr1 = wr0 + rb8;
        float acc0[4] = {}, acc1[4] = {};
#pragma nounroll
        for (int i = lane; i < C / 32; i += 32) {
            const Gptr<const uint8_t> p0 = wr0 + (size_t) i * 34u;
            const Gptr<const uint8_t> p1 = wr1 + (size_t) i * 34u;
            const float sc0 = read_f16_unaligned(p0);
            const float sc1 = read_f16_unaligned(p1);
            u32 c0[8], c1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                c0[j] = read_u32_unaligned(p0 + 2 + 4 * j);
                c1[j] = read_u32_unaligned(p1 + 2 + 4 * j);
            }
            FORGE_PIN();
            int v0[4] = {}, v1[4] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const u32x4 xv = x4[i * 8 + j];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    v0[b] = dot4(c0[j], xv[b], v0[b]);
                    v1[b] = dot4(c1[j], xv[b], v1[b]);
                }
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc0[b] = fmaf(sc0, (float) v0[b], acc0[b]);
                acc1[b] = fmaf(sc1, (float) v1[b], acc1[b]);
            }
        }
        const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(ab_xs_);
        const Gptr<float> ab = uni_g(ab_);
        const int off_b = is_beta ? 1 : 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float y0 = wsum32(acc0[b]);
            const float y1 = wsum32(acc1[b]);
            if (!lane) {
                const float s = xs ? xs[b] : 1.f;
                const size_t base = (size_t) (b * 2 + off_b) * VH + r0;
                ab[base] = xs ? y0 * s : y0;
                ab[base + 1] = xs ? y1 * s : y1;
            }
        }
        return;
    }
    const bool second = wg >= blocks_a;
    const uint8_t* w_ = second ? wb_ : wa_;
    float* out_ = second ? outb_ : outa_;
    const int rows = second ? rows_b : rows_a;
    const int row0 = rfl((int) ((second ? wg - blocks_a : wg) * 16 + (threadIdx.x >> 5) * 2));
    if (row0 >= rows) return;
    const bool has1 = row0 + 1 < rows;
    const int sub = lane & 7;
    const size_t row_bytes = (size_t) (C / 256) * 176u;
    const Gptr<const uint8_t> wr0 = uni_g(w_) + (size_t) row0 * row_bytes;
    const Gptr<const uint8_t> wr1 = wr0 + (has1 ? row_bytes : 0u);
    const Gptr<const f32x4> sum4 = (Gptr<const f32x4>) uni_g(sum_);
    const u32 sh = (u32) ((sub & 3) * 8);
    const u32 lsh = (u32) (4 * (sub & 1));
    const size_t pl_off = 48u + 32u * (size_t) (sub >> 1);
    float acc0[4] = {}, acc1[4] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const size_t boff = (size_t) (i >> 3) * 176u;
        const Gptr<const uint8_t> p0 = wr0 + boff;
        const Gptr<const uint8_t> p1 = wr1 + boff;
        const u32x4 hdr0 = *(Gptr<const u32x4>) p0;
        const u32x4 hdr1 = *(Gptr<const u32x4>) p1;
        const auto dec_sc = [&](const u32x4& hdr, float& sc, float& shf) __attribute__((always_inline)) {
            const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] & 0xffffu));
            const float dmin = (float) __builtin_bit_cast(_Float16, (uint16_t) (hdr[0] >> 16));
            const u32 s0 = (hdr[1] >> sh) & 0xffu, s4 = (hdr[2] >> sh) & 0xffu, s8 = (hdr[3] >> sh) & 0xffu;
            const int mul = sub < 4 ? (int) (s0 & 63u) : (int) ((s8 & 15u) | ((s0 >> 6) << 4));
            const int off = sub < 4 ? (int) (s4 & 63u) : (int) ((s8 >> 4) | ((s4 >> 6) << 4));
            sc = d * (float) mul;
            shf = -dmin * (float) off;
        };
        float sc0, shf0, sc1, shf1;
        dec_sc(hdr0, sc0, shf0);
        dec_sc(hdr1, sc1, shf1);
        const u32x4 h0_0 = *(Gptr<const u32x4>) (p0 + 16);
        const u32x4 l0_0 = *(Gptr<const u32x4>) (p0 + pl_off);
        const u32x4 h0_1 = *(Gptr<const u32x4>) (p1 + 16);
        const u32x4 l0_1 = *(Gptr<const u32x4>) (p1 + pl_off);
        FORGE_PIN();
        int v0[4] = {}, v1[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 c0 = ((l0_0[j] >> lsh) & 0x0f0f0f0fu) | (((h0_0[j] >> sub) & 0x01010101u) << 4);
            const u32 c1 = ((l0_1[j] >> lsh) & 0x0f0f0f0fu) | (((h0_1[j] >> sub) & 0x01010101u) << 4);
            const u32x4 xv = x4[i * 8 + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                v0[b] = dot4(c0, xv[b], v0[b]);
                v1[b] = dot4(c1, xv[b], v1[b]);
            }
        }
        const u32x4 h1_0 = *(Gptr<const u32x4>) (p0 + 32);
        const u32x4 l1_0 = *(Gptr<const u32x4>) (p0 + pl_off + 16);
        const u32x4 h1_1 = *(Gptr<const u32x4>) (p1 + 32);
        const u32x4 l1_1 = *(Gptr<const u32x4>) (p1 + pl_off + 16);
        FORGE_PIN();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 c0 = ((l1_0[j] >> lsh) & 0x0f0f0f0fu) | (((h1_0[j] >> sub) & 0x01010101u) << 4);
            const u32 c1 = ((l1_1[j] >> lsh) & 0x0f0f0f0fu) | (((h1_1[j] >> sub) & 0x01010101u) << 4);
            const u32x4 xv = x4[i * 8 + 4 + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                v0[b] = dot4(c0, xv[b], v0[b]);
                v1[b] = dot4(c1, xv[b], v1[b]);
            }
        }
        const f32x4 sv = sum4[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            acc0[b] = fmaf(sc0, (float) v0[b], acc0[b]);
            acc0[b] = fmaf(shf0, sv[b], acc0[b]);
            acc1[b] = fmaf(sc1, (float) v1[b], acc1[b]);
            acc1[b] = fmaf(shf1, sv[b], acc1[b]);
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float y0 = wsum32(acc0[b]);
        const float y1 = wsum32(acc1[b]);
        if (!lane) {
            out[(size_t) b * rows + row0] = y0;
            if (has1) out[(size_t) b * rows + row0 + 1] = y1;
        }
    }
}

template <int C, int B_>
__global__ void __launch_bounds__(32) k_proj_f32_w1_vec4(const float* w_, const float* x_, float* out_, int rows) {
    static_assert(C % 256 == 0 && B_ == 4);
    const int tile = (int) blockIdx.y;
    x_ += tile * (B_ * C);
    out_ += tile * (B_ * rows);
    const int row = rfl((int) blockIdx.x);
    if (row >= rows) return;
    const int lane = lane_id();
    constexpr int C4 = C / 4;
    const Gptr<const f32x4> w4 = (Gptr<const f32x4>) uni_g(w_) + (size_t) row * C4;
    const Gptr<const f32x4> x4 = (Gptr<const f32x4>) uni_g(x_);
    float acc[4] = {};
#pragma nounroll
    for (int c = lane; c < C4; c += 64) {
        const f32x4 w0 = w4[c], w1 = w4[c + 32];
        f32x4 x0[4], x1[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const Gptr<const f32x4> xb = x4 + (size_t) b * C4 + c;
            x0[b] = xb[0];
            x1[b] = xb[32];
        }
        FORGE_PIN();
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            float a = acc[b];
            a = fmaf(w0.x, x0[b].x, a);
            a = fmaf(w0.y, x0[b].y, a);
            a = fmaf(w0.z, x0[b].z, a);
            a = fmaf(w0.w, x0[b].w, a);
            a = fmaf(w1.x, x1[b].x, a);
            a = fmaf(w1.y, x1[b].y, a);
            a = fmaf(w1.z, x1[b].z, a);
            a = fmaf(w1.w, x1[b].w, a);
            acc[b] = a;
        }
    }
    const Gptr<float> out = uni_g(out_);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = y;
    }
}



}
