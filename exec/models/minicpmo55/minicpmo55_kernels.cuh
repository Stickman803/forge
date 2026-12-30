#pragma once
#include "../../../core/launch.cuh"
#include "../../../core/ops/rdna2_attn.cuh"
#include "../../../core/ops/rdna2_deltanet.cuh"
#include "../../../core/ops/rdna2_moe.cuh"
#include "../../../core/steps.cuh"
#include "../../../core/transport.cuh"
#include "minicpmo55_shape.hpp"

namespace forge::minicpmo55 {
using namespace ops;

using D = DeltaShape<VH, KH, DS, WIDE, KeyMap::Cycle>;
using S = AttnShape<QH, KVH, HD, 8, Keys::I8, Feed::Scalar, true>;
static_assert(D::ROW == RAW && D::VH * D::S == A && kPage == PAGE_SLOTS);
template <int B> constexpr int kAttnRows = B < 4 ? 4 : B;

typedef const u32 FORGE_AS4* Words;
typedef const float FORGE_AS4* Reals;
typedef const f32x4 FORGE_AS4* Marks;
FORGE_FI Words words(const u32* p) { return (Words) uni(p); }
FORGE_FI Reals reals(const float* p) { return (Reals) uni(p); }
FORGE_FI Marks marks(const float* p) { return (Marks) uni(p); }

#ifdef FORGE_LANES
FORGE_FI void team_fence() { lds_barrier(); }
#else
FORGE_FI void team_fence() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory");
}
#endif

template <int B, int T> FORGE_FI void pull4(Words x, int word, const int (&who)[T], u32 (&to)[4][T]) {
    if constexpr (T == B && B % 4 == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < B / 4; ++q) {
                const u32x4 v = *(const u32x4 FORGE_AS4*) (x + (size_t) (word + j) * B + q * 4);
                to[j][q * 4] = v.x;
                to[j][q * 4 + 1] = v.y;
                to[j][q * 4 + 2] = v.z;
                to[j][q * 4 + 3] = v.w;
            }
    } else if constexpr (B == 1) {
        const u32x4 v = *(const u32x4 FORGE_AS4*) (x + word);
        to[0][0] = v.x;
        to[1][0] = v.y;
        to[2][0] = v.z;
        to[3][0] = v.w;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < T; ++t) to[j][t] = x[(size_t) (word + j) * B + who[t]];
    }
}

struct Cell {
    u32x4 a, b, h;
    u32 scales;
    float d;
};
template <int C, int CODEC> FORGE_FI Cell fetch(Gptr<const uint8_t> row, int cell) {
    Cell k;
    if constexpr (CODEC == kQ4K) {
        const Gptr<const uint8_t> p = row + (size_t) (cell >> 2) * 144;
        const Gptr<const u32x4> at = (Gptr<const u32x4>) (p + 16 + (cell & 3) * 32);
        k.a = at[0];
        k.b = at[1];
        k.h = *(Gptr<const u32x4>) p;
        k.scales = 0u;
        k.d = 0.f;
    } else {
        constexpr int NB = C / 256;
        typedef u32 u32x4_u __attribute__((ext_vector_type(4), aligned(4)));
        const Gptr<const u32x4_u> at = (Gptr<const u32x4_u>) (row + cell * 48);
        k.a = at[0];
        k.b = at[1];
        k.h = at[2];
        k.scales = *(Gptr<const u32>) (row + NB * 192 + cell * 4);
        k.d = (float) *(Gptr<const _Float16>) (row + NB * 208 + (cell >> 2) * 2) * .25f;
    }
    return k;
}

template <int T> struct Held {
    u32 x[4][4][T];
    float low[T], high[T], unit[T];
};
template <int B, int T> FORGE_FI void hold(Words x, Marks marked, int cell, const int (&who)[T], Held<T>& to) {
#pragma unroll
    for (int g = 0; g < 4; ++g) pull4<B>(x, cell * 16 + g * 4, who, to.x[g]);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const f32x4 m = marked[(size_t) cell * B + who[t]];
        to.low[t] = m.x;
        to.high[t] = m.y;
        to.unit[t] = m.z;
    }
}

template <int CODEC, int T> FORGE_FI void spend(const Cell& k, int cell, const Held<T>& q, float (&y)[T]) {
    const u32x4 a[2] = {k.a, k.b};
    if constexpr (CODEC == kQ4K) {
        const u32x4 h = k.h;
        const u32 sh = (u32) (cell & 1) * 16u;
        const u32 t1 = h.y >> sh, t2 = h.z >> sh, t3 = h.w >> sh;
        const bool low = (cell & 2) == 0;
        const u32 s = low ? t1 & 0x3f3fu : (t3 & 0x0f0fu) | ((t1 >> 2) & 0x3030u);
        const u32 m = low ? t2 & 0x3f3fu : ((t3 >> 4) & 0x0f0fu) | ((t2 >> 2) & 0x3030u);
        const float d = wide_half(h.x), dmin = -wide_half(h.x >> 16);
        const float scale[2] = {d * (float) (s & 255u), d * (float) ((s >> 8) & 255u)};
        const float shift[2] = {dmin * (float) (m & 255u), dmin * (float) ((m >> 8) & 255u)};
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            int v[T];
#pragma unroll
            for (int t = 0; t < T; ++t) v[t] = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u32 w[4] = {a[i].x, a[i].y, a[i].z, a[i].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u32 code = (g ? w[j] >> 4 : w[j]) & 0x0f0f0f0fu;
#pragma unroll
                    for (int t = 0; t < T; ++t) v[t] = dot4(code, q.x[g * 2 + i][j][t], v[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                y[t] = fmaf(scale[g] * q.unit[t], (float) v[t], y[t]);
                y[t] = fmaf(shift[g], g ? q.high[t] : q.low[t], y[t]);
            }
        }
    } else {
        const u32 high[4] = {k.h.x, k.h.y, k.h.z, k.h.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int v[T];
#pragma unroll
            for (int t = 0; t < T; ++t) v[t] = 0;
            const u32x4 l = a[g & 1];
            const u32 w[4] = {l.x, l.y, l.z, l.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 code = ((g >> 1 ? w[j] >> 2 : w[j] << 2) & 0x3c3c3c3cu) | ((high[g] << (6 - 2 * j)) & 0xc0c0c0c0u);
#pragma unroll
                for (int t = 0; t < T; ++t) v[t] = dot4(code, q.x[g][j][t], v[t]);
            }
            const float sc = k.d * (float) (int) (signed char) (k.scales >> (8 * g));
#pragma unroll
            for (int t = 0; t < T; ++t) y[t] = fmaf(sc * q.unit[t], (float) v[t], y[t]);
        }
    }
}

template <int N, int T, int L = 1> FORGE_FI float gather_rows(float (&y)[T]) {
    static_assert(T <= N && (T & (T - 1)) == 0);
    if constexpr (L < N) {
        if constexpr (L < T) {
            const bool odd = (lane_id() & L) != 0;
#pragma unroll
            for (int i = 0; i < T; i += 2 * L) {
                const float a = y[i], b = y[i + L];
                y[i] = (odd ? b : a) + xlanef<L>(odd ? a : b);
            }
        } else y[0] += xlanef<L>(y[0]);
        return gather_rows<N, T, 2 * L>(y);
    } else return y[0];
}
template <int C> constexpr int kCells = C / 64 < 32 ? C / 64 : 32;
template <int C> constexpr int kRowsPerWave = 32 / kCells<C>;
template <int C> constexpr int kTile = C == A ? 8 : 16;
constexpr int kTileRed = 8 * kTile<A> * WIDE;

template <int C, int B, int T, int CODEC, class Emit> FORGE_FI void tile_rows(Gptr<const uint8_t> w, int first, int steps, Words x, Marks m, const int (&who)[T], LdsReal* red, Emit&& emit) {
    constexpr int N = kCells<C>, HALVES = C / 64 / N;
    constexpr size_t ROW = row_bytes(CODEC, C);
    const int lane = lane_id();
    const Gptr<const uint8_t> base = w + (size_t) (first + lane / N) * ROW;
#pragma nounroll
    for (int h = 0; h < HALVES; ++h) {
        const int cell = lane % N + h * 32;
        Held<T> q;
        hold<B>(x, m, cell, who, q);
        Cell next = fetch<C, CODEC>(base, cell);
#pragma nounroll
        for (int s = 0; s < steps; ++s) {
            const Cell now = next;
            next = fetch<C, CODEC>(base + (size_t) (s + 1 < steps ? s + 1 : s) * (kRowsPerWave<C> * ROW), cell);
            float y[T];
#pragma unroll
            for (int t = 0; t < T; ++t) y[t] = 0.f;
            spend<CODEC>(now, cell, q, y);
            float v = gather_rows<N, T>(y);
            if constexpr (HALVES > 1) {
                if (lane < T) {
                    LdsReal* const at = red + s * T + lane;
                    if (h == 0) *at = v;
                    else v += *at;
                }
                if (h + 1 < HALVES) continue;
            }
            emit(s, v);
        }
    }
}

template <int C, int B> FORGE_JOB void rows_job(const uint8_t* w_, int codec, int tile_, int rows, int stride, const u32* x_, const float* m_, float* out_, LdsReal* red) {
    constexpr int N = kCells<C>, PER = kRowsPerWave<C>;
    const int first = rfl(tile_) * kTile<C>, lane = lane_id();
    if (first >= rows) return;
    const int left = (rows - first) / PER, steps = left < kTile<C> / PER ? left : kTile<C> / PER;
    const Gptr<const uint8_t> w = uni_g(w_);
    const Words x = words(x_);
    const Marks m = marks(m_);
    int who[B];
#pragma unroll
    for (int b = 0; b < B; ++b) who[b] = b;
    const Gptr<float> out = uni_g(out_) + (size_t) (lane % N) * stride + first + lane / N;
    const bool mine = lane % N < B;
    const auto emit = [&](int s, float v) __attribute__((always_inline)) {
        if (mine) out[s * PER] = v;
    };
    if (rfl(codec) == kQ4K) tile_rows<C, B, B, kQ4K>(w, first, steps, x, m, who, red, emit);
    else tile_rows<C, B, B, kQ6F>(w, first, steps, x, m, who, red, emit);
}

template <int B> __global__ void __launch_bounds__(256) k_mix_rows(const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, int codec0, int codec1, int codec2, int rows0, int rows1, int rows2,
                                                                   int stride0, int stride1, int stride2, const u32* x, const float* m, float* out0, float* out1, float* out2) {
    int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))) * kTile<H>;
    const uint8_t* w = w0;
    float* out = out0;
    int codec = codec0, rows = rows0, stride = stride0;
    if (row >= rows0) {
        row -= rows0;
        w = w1;
        out = out1;
        codec = codec1;
        rows = rows1;
        stride = stride1;
        if (row >= rows1) {
            row -= rows1;
            w = w2;
            out = out2;
            codec = codec2;
            rows = rows2;
            stride = stride2;
        }
    }
    rows_job<H, B>(w, codec, row / kTile<H>, rows, stride, x, m, out, nullptr);
}

constexpr int kOutBlocks = H / (8 * kTile<A>);
template <int B> __global__ void __launch_bounds__(256) k_out_fold(const uint8_t* w, int codec, const u32* x, const float* m, float* out,
                                                                   float* state, float* past, float* logc, u32* half, const u32* logk, const float* logd, u32 path, u32 prev) {
    __shared__ float red[kTileRed];
    const int block = rfl((int) blockIdx.x), wave = rfl((int) (threadIdx.x >> 5));
    if (block < kOutBlocks) rows_job<A, B>(w, codec, block * 8 + wave, H, H, x, m, out, (LdsReal*) red + wave * (kTile<A> * WIDE));
    else delta_fold_coal_job<D>({state, past, logc, half, logk, logd, path, prev}, block - kOutBlocks, wave);
}

template <int B> FORGE_FI void emit_flat(Gptr<u32> X, Gptr<f32x4> m, int b, int g, const float (&v)[8]) {
    const int lane = lane_id();
    float top = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) top = fmaxf(top, fabsf(v[i]));
    top = fmaxf(top, xlanef<1>(top));
    top = fmaxf(top, xlanef<2>(top));
    top = fmaxf(top, xlanef<4>(top));
    const float unit = act_scale(top), k = rcpn(unit);
    u32 w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0 = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(v[i] * k) + 128.f, (u32) i, w0);
        w1 = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(v[i + 4] * k) + 128.f, (u32) i, w1);
    }
    w0 ^= 0x80808080u;
    w1 ^= 0x80808080u;
    const size_t at = (size_t) (g * 64 + lane * 2) * B + b;
    X[at] = w0;
    X[at + B] = w1;
    int s = dot4(w1, 0x01010101u, dot4(w0, 0x01010101u, 0));
    s += xlane<1>(s);
    s += xlane<2>(s);
    const int other = xlane<4>(s);
    if ((lane & 7) == 0) m[(size_t) (g * 4 + (lane >> 3)) * B + b] = f32x4{(float) s * unit, (float) other * unit, unit, 0.f};
}

template <int B> __global__ void __launch_bounds__(256) k_norm(float* res_, const float* mixer_, const float* local_, const float* shared_, const float* sgate_, const float* pre_,
                                                               float* xf_, u32* X_, float* m_) {
    __shared__ float red[8];
    const int b = rfl((int) blockIdx.x), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const size_t at = (size_t) b * H + w * 256 + lane * 8;
    const Gptr<float> res = uni_g(res_) + at;
    float z[8], g[8];
    load8(res, z);
    if (mixer_) {
        load8(uni_g(mixer_) + at, g);
#pragma unroll
        for (int j = 0; j < 8; ++j) z[j] += g[j];
        store8(res, z);
    }
    if (local_) {
        const float gate = sigmn(reals(sgate_)[b]);
        float s[8];
        load8(uni_g(local_) + at, g);
        load8(uni_g(shared_) + at, s);
#pragma unroll
        for (int j = 0; j < 8; ++j) z[j] += fmaf(gate, s[j], g[j]);
        store8(res, z);
    }
    load8(uni_g(pre_) + w * 256 + lane * 8, g);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(z[j], z[j], ss);
    const float n = rsqn(fmaf(team_sum<8>(ss, w, (LdsReal*) red), 1.f / (float) H, EPS));
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] *= g[j] * n;
    store8(uni_g(xf_) + at, z);
    emit_flat<B>(uni_g(X_), (Gptr<f32x4>) uni_g(m_), b, w, z);
}

template <int B> __global__ void __launch_bounds__(256) k_quant(const float* y_, u32* X_, float* m_) {
    const int b = rfl((int) blockIdx.x), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const Gptr<const float> y = uni_g(y_) + (size_t) b * A;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float z[8];
        load8(y + (i * 8 + w) * 256 + lane * 8, z);
        emit_flat<B>(uni_g(X_), (Gptr<f32x4>) uni_g(m_), b, i * 8 + w, z);
    }
}

template <int B> __global__ void __launch_bounds__(256) k_attn_flat(const float* part_, const float2* zr_, const float* raw_, u32* X_, float* m_, int runs_) {
    const int b = rfl((int) blockIdx.x), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id(), runs = rfl(runs_);
    const Gptr<const float> part = uni_g(part_), raw = uni_g(raw_) + (size_t) b * ATTN_ROWS;
    const float2* zr = uni(zr_);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = i * 8 + w;
        float z[8], g[8];
        const float n = rcpn(fmaxf(meet_runs(part, zr, (u32) (b * QH + h), (u32) (kAttnRows<B> * QH), runs, HD, lane * 8, z), 1.0e-30f));
        load8(raw + h * 2 * HD + HD + lane * 8, g);
#pragma unroll
        for (int j = 0; j < 8; ++j) z[j] *= n * sigmn(g[j]);
        emit_flat<B>(uni_g(X_), (Gptr<f32x4>) uni_g(m_), b, h, z);
    }
}

constexpr int kGateTile = 8, kGateBlocks = NE / kGateTile + 1;
template <int B> __global__ void __launch_bounds__(256) k_gates(const float* gates_, const float* xf_, float* logits_, float* sgate_, const uint8_t* up, int codec, const u32* x, const float* m, float* glu) {
    __shared__ float red_[8 * kGateTile * B];
    LdsReal* const red = (LdsReal*) red_;
    const int block = rfl((int) blockIdx.x), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    if (block >= kGateBlocks) {
        rows_job<H, B>(up, codec, (block - kGateBlocks) * 8 + w, UP, UP, x, m, glu, nullptr);
        return;
    }
    const int first = block * kGateTile, count = block < NE / kGateTile ? kGateTile : 1;
    const Gptr<const float> xf = uni_g(xf_) + w * 256 + lane * 8, gates = uni_g(gates_) + (size_t) first * H + w * 256 + lane * 8;
    float z[B][8];
#pragma unroll
    for (int b = 0; b < B; ++b) load8(xf + (size_t) b * H, z[b]);
#pragma nounroll
    for (int e = 0; e < count; ++e) {
        float c[8], y[B];
        load8(gates + (size_t) e * H, c);
#pragma unroll
        for (int b = 0; b < B; ++b) {
            y[b] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) y[b] = fmaf(c[i], z[b][i], y[b]);
        }
        const float v = gather_rows<32, B>(y);
        if (lane < B) red[(w * kGateTile + e) * B + lane] = v;
    }
    lds_barrier();
    const int id = (int) threadIdx.x, e = id / B, b = id % B;
    const Gptr<float> logits = uni_g(logits_), sgate = uni_g(sgate_);
    if (e < count) {
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) v += red[(p * kGateTile + e) * B + b];
        if (first == NE) sgate[b] = v;
        else logits[(size_t) b * NE + first + e] = v;
    }
}

template <int B> __global__ void __launch_bounds__(256) k_pick(const float* logits, const float* ones, const u32* where, u32* pick, float* weight, PlanHead* head, PlaneCall* calls, u32* cold, float* gain,
                                                               const float* glu_, u32* X_, float* m_) {
    __shared__ u32 lds[plan_lds<NE>()];
    const int block = rfl((int) blockIdx.x), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    if (block == 0) {
        if (w < B) route_job<NE, K, 1, B, Score::Softmax>({logits, ones, nullptr, pick, weight}, w);
        team_fence();
        if (w == 0) plan_job<NE, K, B>({pick, where, weight, head, calls, cold, gain, 0.f}, (LdsWord*) lds);
        return;
    }
    if (w >= 2) return;
    const int b = block - 1;
    const Gptr<const float> glu = uni_g(glu_) + (size_t) b * UP + w * 256 + lane * 8;
    float g[8], u[8];
    load8(glu, g);
    load8(glu + F, u);
#pragma unroll
    for (int j = 0; j < 8; ++j) g[j] = act<Act::Silu>(g[j], 0.f) * u[j];
    emit_flat<B>(uni_g(X_), (Gptr<f32x4>) uni_g(m_), b, w, g);
}

template <int B> constexpr int kCalls = B * K;
template <int B> constexpr int kUpWaves = kCalls<B> * (UP / kTile<H>);
template <int B> __global__ void __launch_bounds__(256) k_expert_up(const PlanHead* head, const PlaneCall* calls_, const uint8_t* up_, const u32* x_, const float* m_, float* hid_,
                                                                    const uint8_t* down, int codec, const u32* sx, const float* sm, float* shared) {
    constexpr int WAVES = kUpWaves<B>, TILE = kTile<H>;
    const int v = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    if (v >= WAVES) {
        rows_job<F, B>(down, codec, v - WAVES, H, H, sx, sm, shared, nullptr);
        return;
    }
    const int n = v / (UP / TILE), first = v % (UP / TILE) * TILE;
    if ((u32) n >= ((Words) uni(head))[0]) return;
    const Words call = (Words) uni(calls_) + n * 4;
    const Gptr<const uint8_t> w = uni_g(up_) + (size_t) call[0] * UP * row_bytes(kQ4K, H);
    const Words x = words(x_);
    const Marks m = marks(m_);
    const Gptr<float> hid = uni_g(hid_) + (size_t) n * B * UP + first;
    by_rows<B>(call[3], [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
        int b = who[0];
#pragma unroll
        for (int t = 1; t < T; ++t) b = lane == t ? who[t] : b;
        const Gptr<float> to = hid + (size_t) b * UP;
        tile_rows<H, B, T, kQ4K>(w, first, TILE, x, m, who, nullptr, [&](int s, float y) __attribute__((always_inline)) {
            if (lane < T) to[s] = y;
        });
    });
}

template <int B> __global__ void __launch_bounds__(32) k_expert_mid(const PlanHead* head, const PlaneCall* calls, const float* hid_, u32* X_, float* m_) {
    const int j = rfl((int) blockIdx.x), lane = lane_id(), n = j / B, b = j % B;
    if ((u32) n >= ((Words) uni(head))[0]) return;
    if (!((((Words) uni(calls))[n * 4 + 3] >> b) & 1u)) return;
    const Gptr<const float> hid = uni_g(hid_) + (size_t) (n * B + b) * UP + lane * 8;
    const Gptr<u32> X = uni_g(X_) + (size_t) n * B * (F / 4);
    const Gptr<f32x4> m = (Gptr<f32x4>) uni_g(m_) + (size_t) n * B * (F / 64);
#pragma unroll
    for (int i = 0; i < F / 256; ++i) {
        float g[8], u[8];
        load8(hid + i * 256, g);
        load8(hid + F + i * 256, u);
#pragma unroll
        for (int k = 0; k < 8; ++k) g[k] = act<Act::Silu>(g[k], 0.f) * u[k];
        emit_flat<B>(X, m, b, i, g);
    }
}

template <int B, int CODEC> constexpr int kDownRows = B > 1 && CODEC == kQ6F ? 16 : 32;
template <int B, int CODEC> __global__ void __launch_bounds__(256) k_expert_down(const PlanHead* head, const PlaneCall* calls_, const uint8_t* down_, const u32* x_, const float* m_,
                                                                                const float* gain_, float* out_) {
    constexpr int PER = kRowsPerWave<F>, N = kCells<F>, SHARE = 4, STEPS = kDownRows<B, CODEC> / (2 * PER);
    constexpr size_t ROW = row_bytes(CODEC, F);
    __shared__ float red_[SHARE * 2 * STEPS * 32];
    LdsReal* const red = (LdsReal*) red_;
    const int block = rfl((int) blockIdx.x), w = rfl((int) (threadIdx.x >> 5)), lane = lane_id(), part = w >> 1, first = block * kDownRows<B, CODEC> + (w & 1) * (kDownRows<B, CODEC> / 2), cell = lane % N;
    const int count = (int) ((Words) uni(head))[0];
    const Words calls = (Words) uni(calls_), X = words(x_);
    const Marks marked = marks(m_);
    const Reals gain = reals(gain_);
    const Gptr<const uint8_t> down = uni_g(down_);
    float acc[STEPS][B];
#pragma unroll
    for (int s = 0; s < STEPS; ++s)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[s][b] = 0.f;
#pragma nounroll
    for (int n = part; n < count; n += SHARE) {
        const Words call = calls + n * 4;
        const Gptr<const uint8_t> base = down + ((size_t) call[0] * H + first + lane / N) * ROW;
        Cell k[STEPS];
#pragma unroll
        for (int s = 0; s < STEPS; ++s) k[s] = fetch<F, CODEC>(base + (size_t) s * (PER * ROW), cell);
        const Words x = X + (size_t) n * B * (F / 4);
        const Marks m = marked + (size_t) n * B * (F / 64);
        by_rows<(B < 2 ? B : 2)>(call[3], [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
            Held<T> q;
            hold<B>(x, m, cell, who, q);
            float g[T];
#pragma unroll
            for (int t = 0; t < T; ++t) g[t] = gain[n * B + who[t]];
#pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                float y[T];
#pragma unroll
                for (int t = 0; t < T; ++t) y[t] = 0.f;
                spend<CODEC>(k[s], cell, q, y);
#pragma unroll
                for (int t = 0; t < T; ++t)
#pragma unroll
                    for (int b = 0; b < B; ++b) acc[s][b] = who[t] == b ? fmaf(y[t], g[t], acc[s][b]) : acc[s][b];
            }
        });
    }
    const bool mine = cell < B;
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const float v = gather_rows<N, B>(acc[s]);
        if (mine) red[(w * STEPS + s) * 32 + lane] = v;
    }
    lds_barrier();
    const Gptr<float> out = uni_g(out_) + (size_t) cell * H + first + lane / N;
    if (w < 2 && mine) {
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            float v = red[(w * STEPS + s) * 32 + lane];
#pragma unroll
            for (int p = 1; p < SHARE; ++p) v += red[((p * 2 + w) * STEPS + s) * 32 + lane];
            out[s * PER] = v;
        }
    }
}

template <int B> __global__ void __launch_bounds__(256) k_head(const uint8_t* w_, int codec, int rows, int b_, const u32* x_, const float* m_, float* out_) {
    constexpr int TILE = kTile<H>;
    const int first = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))) * TILE, lane = lane_id();
    if (first >= rows) return;
    const int steps = rows - first < TILE ? rows - first : TILE;
    const int who[1] = {rfl(b_)};
    const Gptr<const uint8_t> w = uni_g(w_);
    const Words x = words(x_);
    const Marks m = marks(m_);
    const Gptr<float> out = uni_g(out_) + first;
    const auto emit = [&](int s, float v) __attribute__((always_inline)) {
        if (!lane) out[s] = v;
    };
    if (rfl(codec) == kQ4K) tile_rows<H, B, 1, kQ4K>(w, first, steps, x, m, who, nullptr, emit);
    else tile_rows<H, B, 1, kQ6F>(w, first, steps, x, m, who, nullptr, emit);
}

__global__ void __launch_bounds__(256) k_intake(const u32* host_notes, u32* notes_, int note_words, const float* host_x, float* res_, int reals_) {
    const Gptr<u32x4> notes = (Gptr<u32x4>) uni_g(notes_), res = (Gptr<u32x4>) uni_g(res_);
    const tp::v4* const from = (const tp::v4*) host_notes;
    const tp::v4* const x = (const tp::v4*) host_x;
    int i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i < note_words / 4) {
        const tp::v4 v = tp::ld4((tp::V*) (from + i));
        notes[i] = u32x4{v.x, v.y, v.z, v.w};
        return;
    }
    i -= note_words / 4;
    if (i < reals_ / 4) {
        const tp::v4 v = tp::ld4((tp::V*) (x + i));
        res[i] = u32x4{v.x, v.y, v.z, v.w};
    }
}

template <int B> __global__ void __launch_bounds__(256) k_hand(const float* res, const float* local, const float* shared, const float* sgate, float* host) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    const Gptr<const f32x4> r = (Gptr<const f32x4>) uni_g(res), l = (Gptr<const f32x4>) uni_g(local), s = (Gptr<const f32x4>) uni_g(shared);
    const Gptr<const float> open = uni_g(sgate);
    if (i >= B * H / 4) return;
    const float gate = sigmn(open[i / (H / 4)]);
    const f32x4 v = r[i] + (l[i] + s[i] * gate);
    tp::st4((tp::V*) host + (size_t) i * 4, __builtin_bit_cast(tp::v4, v));
}

__global__ void __launch_bounds__(256) k_give(const float* from, float* host, int count) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    const Gptr<const f32x4> at = (Gptr<const f32x4>) uni_g(from);
    if (i >= count / 4) return;
    const f32x4 v = at[i];
    tp::st4((tp::V*) host + (size_t) i * 4, __builtin_bit_cast(tp::v4, v));
}

__global__ void __launch_bounds__(32) k_stamp(u32* at, u32 epoch) {
    if (threadIdx.x) return;
    FENCE;
    tp::stv((tp::V*) at, epoch);
}

__global__ void __launch_bounds__(32) k_hold(const u32* door, u32 want, u32 most, u32 naps, u32* late) {
    if (threadIdx.x) return;
    const u32 from = steps::ticks();
#pragma nounroll
    while (steps::look(door) != want) {
#ifdef FORGE_LANES
        lanes::fail("a gate waits for a mark that never comes", (int) want, 0);
#endif
        if (steps::ticks() - from > most) {
            if (late) steps::post(late, 1u);
            break;
        }
#pragma nounroll
        for (u32 i = 0; i < naps; ++i) steps::nap();
    }
}

__global__ void __launch_bounds__(32) k_blind(float* meta_, const u32* list_, int count) {
    const Gptr<float> meta = uni_g(meta_);
    const int i = (int) (blockIdx.x * 32 + threadIdx.x), kv = i % KVH;
    const Gptr<const u32> list = uni_g(list_);
    if (i >= count * KVH) return;
    const u32 slot = list[i / KVH], at = slot_at<S>(slot / kPage, kv, (int) (slot % kPage));
    meta[meta_at(at, 1)] = kBlind;
    meta[meta_at(at, 2)] = 0.f;
}

struct Turned {
    u32 slot, fresh;
    int by, spare;
};
static_assert(sizeof(Turned) == 16);
__global__ void __launch_bounds__(32) k_turn(u32* K_, float* meta_, u32* kept_, float* kept_scale_, const u32* list_, const u64* inc_) {
    constexpr int N = HD / 32;
    const int job = rfl((int) blockIdx.x), lane = lane_id(), kv = job % KVH;
    const Gptr<const u32> list = uni_g(list_) + job / KVH * 4;
    const u32 slot = (u32) rfl((int) list[0]);
    const bool fresh = rfl((int) list[1]) != 0;
    const int by = rfl((int) list[2]);
    const size_t at = slot_at<S>(slot / kPage, kv, (int) (slot % kPage));
    const Gptr<signed char> keys = (Gptr<signed char>) uni_g(K_) + at * HD, kept = (Gptr<signed char>) uni_g(kept_) + at * HD;
    const Gptr<float> meta = uni_g(meta_) + meta_at((u32) at, 0), kept_scale = uni_g(kept_scale_) + at;
    const Gptr<const u64> inc = uni_g(inc_);
    float x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const signed char c = (fresh ? keys : kept)[j * 32 + lane];
        x[j] = (float) (int) c;
        if (fresh) kept[j * 32 + lane] = c;
    }
    const float was = fresh ? *meta : *kept_scale;
    if (fresh && !lane) *kept_scale = was;
    Turn t = rope_turn((u32) (by < 0 ? -by : by), inc[lane]);
    if (by < 0) t.s = -t.s;
    rope_pair(x[0], x[1], t);
    float top = 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j) top = fmaxf(top, fabsf(x[j]));
    const float sc = fmaxf(wmax32(top) * (1.f / 127.f), 1.0e-6f), k = rcpn(sc);
    const bool same = sc <= 1.f;
#pragma unroll
    for (int j = 0; j < N; ++j) keys[j * 32 + lane] = (signed char) (int) __builtin_rintf(x[j] * (same ? 1.f : k));
    if (!lane) *meta = was * (same ? 1.f : sc);
}

}
