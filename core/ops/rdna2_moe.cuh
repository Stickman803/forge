#pragma once
#include "rdna2_norms.cuh"

namespace forge::ops {

constexpr u32 kNotHeld = ~0u, kBothPlanes = 0x80000000u;
constexpr float kRouterFloor = 6.103515625e-5f;

enum class Score : int { Softmax, Sigmoid };
enum class Codec : int { Mxfp4, Q4_0, Iq4Xs, Q4_K };

struct Swizzle {
    u32 low[2], high[2], flip_low, flip_high;
};
constexpr Swizzle swizzle_of(const signed char (&book)[16]) {
    u32 v[16] = {}, low[8] = {}, high[8] = {};
    for (int i = 0; i < 16; ++i) v[i] = (u32) (unsigned char) book[i];
    const auto spill = [](const u32 (&t)[8], int c) { return c > 4 ? 255u : c == 4 ? 0u : (t[2 * c + 1] >> 7) * 255u; };
    for (int round = 0; round < 6; ++round)
        for (int c = 0; c < 8; ++c) {
            low[c] = v[c] ^ spill(high, c);
            high[c] = v[8 + c] ^ spill(low, c);
        }
    Swizzle s{};
    for (int c = 0; c < 8; ++c) {
        s.low[c / 4] |= low[c] << (8 * (c % 4));
        s.high[c / 4] |= high[c] << (8 * (c % 4));
    }
    return s;
}
constexpr u32 swizzle_byte(const Swizzle& s, u32 code) {
    const auto pick = [](const u32 (&t)[2], u32 c) { return c > 12 ? 255u : c == 12 ? 0u : c > 7 ? (t[(2 * (c - 8) + 1) / 4] >> (8 * ((2 * (c - 8) + 1) % 4) + 7) & 1u) * 255u : t[c / 4] >> (8 * (c % 4)) & 255u; };
    return pick(s.low, code) ^ pick(s.high, code ^ 8u);
}
constexpr bool swizzles(const signed char (&book)[16]) {
    const Swizzle s = swizzle_of(book);
    for (u32 c = 0; c < 16; ++c)
        if (swizzle_byte(s, c) != (u32) (unsigned char) book[c]) return false;
    return true;
}

template <Codec C> struct Book;
template <> struct Book<Codec::Mxfp4> {
    static constexpr signed char v[16] = {0, 10, 20, 30, 40, 60, 80, 120, 0, -10, -20, -30, -40, -60, -80, -120};
    static constexpr int unit = 20, block = 32, aux = 1;
};
template <> struct Book<Codec::Q4_0> {
    static constexpr signed char v[16] = {-64, -56, -48, -40, -32, -24, -16, -8, 0, 8, 16, 24, 32, 40, 48, 56};
    static constexpr int unit = 8, block = 32, aux = 2;
};
template <> struct Book<Codec::Iq4Xs> {
    static constexpr signed char v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    static constexpr int unit = 1, block = 256, aux = 8;
};
template <> struct Book<Codec::Q4_K> {
    static constexpr signed char v[16] = {0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120};
    static constexpr int unit = 8, block = 256, aux = 16;
};
static_assert(swizzles(Book<Codec::Mxfp4>::v) && swizzles(Book<Codec::Q4_0>::v) && swizzles(Book<Codec::Iq4Xs>::v) && swizzles(Book<Codec::Q4_K>::v));

FORGE_FI float wide_half(u32 w) { return (float) __builtin_bit_cast(half2, w).x; }
template <Codec C> FORGE_FI void group_scales(Gptr<const u32> aux, u32 stripe, float (&scale)[4], float (&shift)[4]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) shift[k] = 0.f;
    if constexpr (C == Codec::Mxfp4) {
        const u32 e = aux[stripe];
#pragma unroll
        for (int k = 0; k < 4; ++k) scale[k] = __builtin_bit_cast(float, ((e >> (8 * k)) & 255u) << 23);
    } else if constexpr (C == Codec::Q4_0) {
        const u32x2 e = *(Gptr<const u32x2>) (aux + stripe * 2);
        scale[0] = wide_half(e.x);
        scale[1] = wide_half(e.x >> 16);
        scale[2] = wide_half(e.y);
        scale[3] = wide_half(e.y >> 16);
    } else if constexpr (C == Codec::Iq4Xs) {
        const u32x2 e = *(Gptr<const u32x2>) (aux + stripe / 2 * 2);
        const u32 half = stripe & 1u, low = e.y >> (16 * half), up = e.x >> (16 + 8 * half);
        const float d = wide_half(e.x);
#pragma unroll
        for (int k = 0; k < 4; ++k) scale[k] = d * (float) ((int) (((low >> (4 * k)) & 15u) | ((up >> (2 * k)) & 3u) << 4) - 32);
    } else {
        const u32x4 e = *(Gptr<const u32x4>) (aux + stripe / 2 * 4);
        const u32 w[2] = {e.y, e.z};
        const float d[2] = {wide_half(e.x), -(float) Book<C>::unit * wide_half(e.x >> 16)};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const u32 six = stripe & 1u ? ((e.w >> (4 * i)) & 0x0f0f0f0fu) | ((w[i] >> 6) & 0x03030303u) << 4 : w[i] & 0x3f3f3f3fu;
#pragma unroll
            for (int k = 0; k < 4; ++k) (i ? shift : scale)[k] = d[i] * (float) ((six >> (8 * k)) & 255u);
        }
    }
}

template <Codec C, int DIM_, int HID_, bool GATED_, Codec DOWN = C> struct PlaneShape {
    static constexpr Codec CODEC = C, DOWN_CODEC = DOWN;
    static constexpr int DIM = DIM_, HID = HID_, UP = GATED_ ? 2 * HID : HID;
    static constexpr bool GATED = GATED_;
    static_assert(DIM % 256 == 0 && HID % 256 == 0);
    static constexpr u32 pad(u32 n) { return (n + 255u) & ~255u; }
    static constexpr u32 UP_CODES = (u32) UP * DIM / 4, DOWN_CODES = (u32) DIM * HID / 4;
    static constexpr u32 UP_AUX = (u32) UP * DIM / Book<C>::block * Book<C>::aux, DOWN_AUX = (u32) DIM * HID / Book<DOWN>::block * Book<DOWN>::aux;
    static constexpr u32 AUX_AT = UP_CODES + DOWN_CODES, LEVELS_AT = AUX_AT + pad(UP_AUX) + pad(DOWN_AUX), A_BYTES = LEVELS_AT + 256u, B_BYTES = UP_CODES + DOWN_CODES;
};

struct PlaneCall {
    u32 expert, a, b, rows;
};
static_assert(sizeof(PlaneCall) == 16);
struct PlanHead {
    u32 calls, cold, short_b, pairs;
};

struct Route {
    const float *part, *xs, *bias;
    u32* pick;
    float* weight;
};

template <int NE, int K, int P, int B, Score SC>
FORGE_JOB void route_job(const Route& a, int b_) {
    constexpr int N = NE / 32;
    static_assert(NE % 32 == 0 && K >= 1 && K <= 32 && K <= NE);
    constexpr float NONE = -3.0e38f;
    const int b = rfl(b_), lane = lane_id();
    const Gptr<const float> part = uni_g(a.part) + (size_t) b * NE, bias = uni_g(a.bias);
    const float xs = ((const float FORGE_AS4*) uni(a.xs))[b];
    float v[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float t = part[j * 32 + lane];
#pragma unroll
        for (int p = 1; p < P; ++p) t += part[(size_t) p * B * NE + j * 32 + lane];
        t *= xs;
        if constexpr (SC == Score::Sigmoid) t = sigmn(t);
        v[j] = fmaxf(bias ? t + bias[j * 32 + lane] : t, NONE);
    }
    float top = v[0], all = 0.f, base = 0.f;
    if constexpr (SC == Score::Softmax) {
#pragma unroll
        for (int j = 1; j < N; ++j) top = fmaxf(top, v[j]);
        base = wmax32(top);
#pragma unroll
        for (int j = 0; j < N; ++j) all += expn(v[j] - base);
        all = wsum32(all);
    }
    float sum = 0.f, my_got = 0.f;
    u32 my_id = 0u;
    const float FORGE_AS4* sbias = (const float FORGE_AS4*) uni(a.bias);
    const auto pick_one = [&](int i) __attribute__((always_inline)) {
        float m = v[0];
#pragma unroll
        for (int j = 1; j < N; ++j) m = fmaxf(m, v[j]);
        m = wmax32(m);
        int at = 0;
#pragma unroll
        for (int j = N - 1; j >= 0; --j) {
            const u32 who = ballot(v[j] == m);
            at = who ? j * 32 + __builtin_ctz(who | 0x80000000u) : at;
        }
#pragma unroll
        for (int j = 0; j < N; ++j) v[j] = at == j * 32 + lane ? -__builtin_inff() : v[j];
        const float g = SC == Score::Softmax ? expn(m - base) : sbias ? m - sbias[at] : m;
        if (lane == i) {
            my_id = (u32) at;
            my_got = g;
        }
        sum += g;
    };
    if constexpr (N * K > 64) {
#pragma nounroll
        for (int i = 0; i < K; ++i) pick_one(i);
    } else {
#pragma unroll
        for (int i = 0; i < K; ++i) pick_one(i);
    }
    const float n = rcpn(SC == Score::Softmax ? fmaxf(sum, kRouterFloor * all) : fmaxf(sum, kRouterFloor));
    const Gptr<u32> pick = uni_g(a.pick) + b * K;
    const Gptr<float> weight = uni_g(a.weight) + b * K;
    if (lane < K) {
        pick[lane] = my_id;
        weight[lane] = my_got * n;
    }
}

struct Plan {
    const u32 *pick, *where;
    const float* weight;
    PlanHead* head;
    PlaneCall* calls;
    u32* cold;
    float* gain;
    float cut;
};
template <int NE> constexpr int plan_lds() { return 2 * NE; }
#ifdef FORGE_LANES
FORGE_FI void wave_fence() { (void) ballot(true); }
#else
FORGE_FI void wave_fence() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); }
#endif
template <int NE, int K, int B>
FORGE_JOB void plan_job(const Plan& a, LdsWord* lds) {
    static_assert(NE % 32 == 0 && B >= 1 && B <= 16);
    constexpr int N = NE / 32, E = (B * K + 31) / 32;
    const int lane = lane_id();
    const Gptr<const u32> pick = uni_g(a.pick), where = uni_g(a.where);
    const Gptr<const float> weight = uni_g(a.weight);
    LdsWord* at = lds + NE;
#pragma unroll
    for (int j = 0; j < N; ++j) lds[j * 32 + lane] = 0u;
    wave_fence();
    u32 e[E];
    float g[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        const int n = i * 32 + lane;
        e[i] = 0u;
        g[i] = 0.f;
        if (n < B * K) {
            e[i] = pick[n];
            g[i] = weight[n];
            const bool heavy = g[i] >= a.cut * weight[n / K * K];
            (void) __hip_atomic_fetch_or(lds + e[i], 1u << (n / K) | (heavy ? kBothPlanes : 0u), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
    }
    wave_fence();
    const Gptr<PlaneCall> calls = uni_g(a.calls);
    const Gptr<u32> cold = uni_g(a.cold);
    u32 warm = 0u, away = 0u, bare = 0u, pairs = 0u;
    const u32 below = (1u << lane) - 1u;
    const auto scan_j = [&](int j) __attribute__((always_inline)) {
        const int x = j * 32 + lane;
        const u32 want = lds[x];
        const bool used = want != 0u;
        u32 sa = kNotHeld, sb = kNotHeld;
        if (used) {
            const u32x2 wh = *(const Gptr<const u32x2>) (where + x * 2);
            sa = wh.x;
            sb = wh.y;
        }
        const bool held = used && sa != kNotHeld, both = held && (want & kBothPlanes) && sb != kNotHeld;
        const u32 h = ballot(held), c = ballot(used && !held);
        bare += (u32) __builtin_popcount(ballot(held && (want & kBothPlanes) && !both));
        const u32 n = held ? warm + (u32) __builtin_popcount(h & below) : kNotHeld;
        if (held) {
            *(Gptr<u32x4>) (calls + n) = u32x4{(u32) x, sa, both ? sb : kNotHeld, want & 0xffffu};
        } else if (used) {
            const u32 m = away + (u32) __builtin_popcount(c & below);
            *(Gptr<u32x2>) (cold + m * 2) = u32x2{(u32) x, want};
        }
        at[x] = n;
        warm += (u32) __builtin_popcount(h);
        away += (u32) __builtin_popcount(c);
    };
    if constexpr (N <= 4) {
#pragma unroll
        for (int j = 0; j < N; ++j) scan_j(j);
    } else {
#pragma nounroll
        for (int j = 0; j < N; ++j) scan_j(j);
    }
    wave_fence();
    const Gptr<float> gain = uni_g(a.gain);
#pragma unroll
    for (int i = 0; i < E; ++i) {
        const int n = i * 32 + lane;
        u32 to = kNotHeld;
        if (n < B * K) to = at[e[i]];
        if (to != kNotHeld) gain[to * B + n / K] = g[i];
        pairs += (u32) __builtin_popcount(ballot(to != kNotHeld));
    }
    const Gptr<PlanHead> head = uni_g(a.head);
    if (lane == 0) {
        head->calls = warm;
        head->cold = away;
        head->short_b = bare;
        head->pairs = pairs;
    }
}

struct Flat {
    const u32* X;
    u32* XF;
    float* sums;
};
template <int COLS, int B> constexpr int flat_jobs() { return B * COLS / 256; }
template <int COLS, int B> FORGE_JOB void flat_job(const Flat& a, int j_) {
    const int j = rfl(j_), lane = lane_id(), b = j % B, g = j / B;
    const Gptr<const u32> X = uni_g(a.X) + b;
    const u32 at = (u32) (g * 64 + lane / 8 * 16 + (lane % 8) * 2);
    const u32 even = X[(size_t) at * B], odd = X[(size_t) (at + 1) * B], w[2] = {perm(odd, even, 0x05010400u), perm(odd, even, 0x07030602u)};
    const Gptr<u32> to = uni_g(a.XF) + b;
    to[(size_t) at * B] = w[0];
    to[(size_t) (at + 1) * B] = w[1];
    int s = dot4(w[1], 0x01010101u, dot4(w[0], 0x01010101u, 0));
    s += xlane<1>(s);
    s += xlane<2>(s);
    const Gptr<float> sums = uni_g(a.sums);
    if (lane % 4 == 0) sums[(size_t) (g * 8 + lane / 4) * B + b] = (float) s;
}

template <Codec C> struct RawAux;
template <> struct RawAux<Codec::Mxfp4> { u32 v; };
template <> struct RawAux<Codec::Q4_0> { u32x2 v; };
template <> struct RawAux<Codec::Iq4Xs> { u32x2 v; };
template <> struct RawAux<Codec::Q4_K> { u32x4 v; };

template <Codec C> FORGE_FI RawAux<C> load_aux(Gptr<const u32> aux, u32 stripe) {
    if constexpr (C == Codec::Mxfp4) return {aux[stripe]};
    else if constexpr (C == Codec::Q4_0) return {*(Gptr<const u32x2>) (aux + stripe * 2)};
    else if constexpr (C == Codec::Iq4Xs) return {*(Gptr<const u32x2>) (aux + (stripe >> 1) * 2)};
    else return {*(Gptr<const u32x4>) (aux + (stripe >> 1) * 4)};
}
template <Codec C> FORGE_FI void unpack_scale_k(const RawAux<C>& r, u32 stripe, int k, float& sc, float& sh) {
    sh = 0.f;
    if constexpr (C == Codec::Mxfp4) {
        sc = __builtin_bit_cast(float, ((r.v >> (8 * k)) & 255u) << 23);
    } else if constexpr (C == Codec::Q4_0) {
        const u32 w = k < 2 ? r.v.x : r.v.y;
        sc = wide_half(w >> (16 * (k & 1)));
    } else if constexpr (C == Codec::Iq4Xs) {
        const u32 half = stripe & 1u, low = r.v.y >> (16 * half), up = r.v.x >> (16 + 8 * half);
        sc = wide_half(r.v.x) * (float) ((int) (((low >> (4 * k)) & 15u) | ((up >> (2 * k)) & 3u) << 4) - 32);
    } else {
        const u32 e_w = r.v.w, w0 = r.v.y, w1 = r.v.z;
        const u32 mask = -(stripe & 1u);
        const u32 o0 = (e_w & 0x0f0f0f0fu) | (((w0 >> 6) & 0x03030303u) << 4);
        const u32 o1 = ((e_w >> 4) & 0x0f0f0f0fu) | (((w1 >> 6) & 0x03030303u) << 4);
        const u32 six0 = ((w0 & 0x3f3f3f3fu) & ~mask) | (o0 & mask);
        const u32 six1 = ((w1 & 0x3f3f3f3fu) & ~mask) | (o1 & mask);
        sc = wide_half(r.v.x) * (float) ((six0 >> (8 * k)) & 255u);
        sh = -(float) Book<C>::unit * wide_half(r.v.x >> 16) * (float) ((six1 >> (8 * k)) & 255u);
    }
}

template <Codec C, int COLS, int T, bool BOTH, int BT = 0, int CH = 0>
FORGE_FI void plane_rows_range(Gptr<const u32> pa, Gptr<const u32> pb, Gptr<const u32> aux, u32 level, int row, const u32 FORGE_AS4* X, const float FORGE_AS4* sums, int B_rt, const int (&who)[T], float (&y)[T], int s0_, int s1_) {
    constexpr int STRIPES = COLS / 128;
    constexpr Swizzle Z = swizzle_of(Book<C>::v);
    static_assert(COLS % 256 == 0);
    const int B = BT > 0 ? BT : B_rt;
    const int s0 = rfl(s0_), s1 = rfl(s1_);
#pragma unroll
    for (int t = 0; t < T; ++t) y[t] = 0.f;
    if (s0 >= s1) return;
    const auto load_stripe = [&](int s, u32 (&a)[8], u32 (&b)[8]) __attribute__((always_inline)) {
        const size_t off = (size_t) (row * STRIPES + s) * 8;
        const u32x4 a0 = *(Gptr<const u32x4>) (pa + off), a1 = *(Gptr<const u32x4>) (pa + off + 4);
        a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
        a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
        if constexpr (BOTH) {
            const u32x4 b0 = *(Gptr<const u32x4>) (pb + off), b1 = *(Gptr<const u32x4>) (pb + off + 4);
            b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
        }
    };
    const auto run_stripe = [&](int s, const u32 (&a_use)[8], const u32 (&b_use)[8], const RawAux<C>& r_use) __attribute__((always_inline)) {
        const u32 stripe = (u32) (row * STRIPES + s);
#ifndef FORGE_LANES
        int s_k = s;
        asm volatile("" : "+s"(s_k));
#else
        const int s_k = s;
#endif
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int acc[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                u32 xh[4][T];
                if constexpr (BT == 4 && T == 4) {
                    typedef u32 u32x16_u __attribute__((ext_vector_type(16), aligned(4)));
                    const u32x16_u xv = *(const u32x16_u FORGE_AS4*) (X + (size_t) (s_k * 32 + k * 8 + half * 4) * 4);
#pragma unroll
                    for (int d = 0; d < 4; ++d)
#pragma unroll
                        for (int t = 0; t < 4; ++t) xh[d][t] = xv[d * 4 + t];
                } else if constexpr (BT == 8 && T == 8) {
                    typedef u32 u32x16_u __attribute__((ext_vector_type(16), aligned(4)));
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const u32x16_u xv = *(const u32x16_u FORGE_AS4*) (X + (size_t) (s_k * 32 + k * 8 + half * 4 + g * 2) * 8);
#pragma unroll
                        for (int i = 0; i < 16; ++i) xh[g * 2 + i / 8][i % 8] = xv[i];
                    }
                } else {
#pragma unroll
                    for (int d = 0; d < 4; ++d)
#pragma unroll
                        for (int t = 0; t < T; ++t) xh[d][t] = X[(size_t) (s_k * 32 + k * 8 + half * 4 + d) * B + who[t]];
                }
                FORGE_PIN();
#pragma unroll
                for (int d0 = 0; d0 < 4; ++d0) {
                    const int d = half * 4 + d0;
                    u32 w;
                    if constexpr (BOTH) {
                        const u32 code = ((k ? a_use[d] >> (2 * k - 2 + (k == 0) * 2) : a_use[d] << 2) & 0x0c0c0c0cu) | ((b_use[d] >> (2 * k)) & 0x03030303u);
                        w = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u);
                    } else w = perm(0u, level, (a_use[d] >> (2 * k)) & 0x03030303u);
#pragma unroll
                    for (int t = 0; t < T; ++t) acc[t] = dot4(w, xh[d0][t], acc[t]);
                }
                FORGE_PIN();
            }
            float sc, sh;
            unpack_scale_k<C>(r_use, stripe, k, sc, sh);
            if constexpr (C == Codec::Q4_K && BT == 4 && T == 4) {
                typedef float f32x4_u __attribute__((ext_vector_type(4), aligned(4)));
                const f32x4_u sv = *(const f32x4_u FORGE_AS4*) (sums + (size_t) (s_k * 4 + k) * 4);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    y[t] = fmaf(sc, (float) acc[t], y[t]);
                    y[t] = fmaf(sh, sv[t], y[t]);
                }
            } else if constexpr (C == Codec::Q4_K && BT == 8 && T == 8) {
                typedef float f32x8_u __attribute__((ext_vector_type(8), aligned(4)));
                const f32x8_u sv = *(const f32x8_u FORGE_AS4*) (sums + (size_t) (s_k * 4 + k) * 8);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    y[t] = fmaf(sc, (float) acc[t], y[t]);
                    y[t] = fmaf(sh, sv[t], y[t]);
                }
            } else {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    y[t] = fmaf(sc, (float) acc[t], y[t]);
                    if constexpr (C == Codec::Q4_K) y[t] = fmaf(sh, sums[(size_t) (s_k * 4 + k) * B + who[t]], y[t]);
                }
            }
        }
    };
    if constexpr (CH == 1) {
        u32 a_cur[8], b_cur[8];
        load_stripe(s0, a_cur, b_cur);
        const RawAux<C> raw_cur = load_aux<C>(aux, (u32) (row * STRIPES + s0));
        FORGE_PIN();
        run_stripe(s0, a_cur, b_cur, raw_cur);
        return;
    }
    u32 a_cur[8], b_cur[8], a_nxt[8], b_nxt[8];
    load_stripe(s0, a_cur, b_cur);
    RawAux<C> raw_cur{};
    if constexpr (C == Codec::Iq4Xs) {
        if (s0 & 1) raw_cur = load_aux<C>(aux, (u32) (row * STRIPES + s0));
    }
#pragma nounroll
    for (int s = s0; s < s1 - 1; ++s) {
        if constexpr (C == Codec::Iq4Xs) {
            if ((s & 1) == 0) raw_cur = load_aux<C>(aux, (u32) (row * STRIPES + s));
        } else {
            raw_cur = load_aux<C>(aux, (u32) (row * STRIPES + s));
        }
        load_stripe(s + 1, a_nxt, b_nxt);
        FORGE_PIN();
        run_stripe(s, a_cur, b_cur, raw_cur);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a_cur[i] = a_nxt[i];
            if constexpr (BOTH) b_cur[i] = b_nxt[i];
        }
    }
    if constexpr (C == Codec::Iq4Xs) {
        if (((s1 - 1) & 1) == 0) raw_cur = load_aux<C>(aux, (u32) (row * STRIPES + s1 - 1));
    } else {
        raw_cur = load_aux<C>(aux, (u32) (row * STRIPES + s1 - 1));
    }
    run_stripe(s1 - 1, a_cur, b_cur, raw_cur);
}
template <Codec C, int COLS, int T, bool BOTH, int BT = 0>
FORGE_FI void plane_rows(Gptr<const u32> pa, Gptr<const u32> pb, Gptr<const u32> aux, u32 level, int row, const u32 FORGE_AS4* X, const float FORGE_AS4* sums, int B_rt, const int (&who)[T], float (&y)[T]) {
    plane_rows_range<C, COLS, T, BOTH, BT>(pa, pb, aux, level, row, X, sums, B_rt, who, y, 0, COLS / 128);
}
template <int T, class F> FORGE_FI void in_teams(u32& rows, F&& run) {
#pragma nounroll
    while (__builtin_popcount(rows) >= T) {
        int who[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            who[t] = __builtin_ctz(rows);
            rows &= rows - 1u;
        }
        run(who);
    }
}
template <int MAX_T = 4, class F> FORGE_FI void by_rows(u32 rows, F&& run) {
    if constexpr (MAX_T >= 4) in_teams<4>(rows, run);
    if constexpr (MAX_T >= 2) in_teams<2>(rows, run);
    in_teams<1>(rows, run);
}

struct PlaneUp {
    const PlanHead* head;
    const PlaneCall* calls;
    const u32 *poolA, *poolB, *XF;
    const float *sums, *xn;
    float* hid;
};
template <class S, int MAXC> constexpr int plane_up_jobs() { return MAXC * (S::UP / 32); }
template <class S, int B>
FORGE_JOB void plane_up_job(const PlaneUp& a, int j_) {
    constexpr int BLOCKS = S::UP / 32;
    const int j = rfl(j_), lane = lane_id(), n = j / BLOCKS, row = j % BLOCKS * 32 + lane;
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(a.head))[0]) return;
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*) uni(a.calls) + n * 4;
    const u32 sa = c[1], sb = c[2], rows = c[3];
    const Gptr<const u32> pa = uni_g(a.poolA) + (size_t) sa * (S::A_BYTES / 4);
    const Gptr<const u32> pb = uni_g(a.poolB) + (size_t) (sb == kNotHeld ? 0u : sb) * (S::B_BYTES / 4);
    const u32 FORGE_AS4* XF = (const u32 FORGE_AS4*) uni(a.XF);
    const float FORGE_AS4 *sums = (const float FORGE_AS4*) uni(a.sums), *xn = (const float FORGE_AS4*) uni(a.xn);
    const Gptr<float> hid = uni_g(a.hid) + (size_t) n * B * S::UP;
    const u32 level = ((const u32 FORGE_AS4*) pa)[S::LEVELS_AT / 4];
    by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
        float y[T];
        if (sb != kNotHeld) plane_rows<S::CODEC, S::DIM, T, true, B>(pa, pb, pa + S::AUX_AT / 4, level, row, XF, sums, B, who, y);
        else plane_rows<S::CODEC, S::DIM, T, false, B>(pa, pb, pa + S::AUX_AT / 4, level, row, XF, sums, B, who, y);
#pragma unroll
        for (int t = 0; t < T; ++t) hid[(size_t) who[t] * S::UP + row] = y[t] * xn[who[t]] * (1.f / (float) Book<S::CODEC>::unit);
    });
}

struct PlaneMid {
    const PlanHead* head;
    const PlaneCall* calls;
    const float* hid;
    u32* HF;
    float *sums, *hn;
    float clamp;
};
template <class S, int B, Act A>
FORGE_JOB void plane_mid_job(const PlaneMid& a, int j_) {
    constexpr int N = S::HID / 128;
    const int j = rfl(j_), lane = lane_id(), n = j / B, b = j % B;
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(a.head))[0]) return;
    if (!((((const u32 FORGE_AS4*) uni(a.calls))[n * 4 + 3] >> b) & 1u)) return;
    const Gptr<const float> hid = uni_g(a.hid) + (size_t) (n * B + b) * S::UP;
    const Gptr<u32> HF = uni_g(a.HF) + (size_t) n * B * (S::HID / 4) + b;
    const Gptr<float> sums = uni_g(a.sums) + (size_t) n * B * (S::HID / 32) + b;
    const float clamp = a.clamp;
    const bool clamped = A == Act::Relu2 && clamp > 0.f;
    const float inv_clamp = clamped ? rcpn(clamp) : 0.f;
    const auto eval = [&](float g, float u) __attribute__((always_inline)) {
        if constexpr (A == Act::Relu2) {
            const float v = fmaxf(g, 0.f);
            const float t = clamped ? clamp * (1.f - 2.f * rcpn(1.f + expn(2.f * v * inv_clamp))) : v;
            return (t * t) * u;
        } else return act<A>(g, 0.f) * u;
    };
    const auto emit = [&](int i, const float (&z)[4], float k) __attribute__((always_inline)) {
        u32 w = 0u;
#pragma unroll
        for (int t = 0; t < 4; ++t) w = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(fmaf(z[t], k, 128.f)), (u32) t, w);
        w ^= 0x80808080u;
        HF[(size_t) (i * 32 + lane) * B] = w;
        int s = dot4(w, 0x01010101u, 0);
        s += xlane<1>(s);
        s += xlane<2>(s);
        s += xlane<4>(s);
        if ((lane & 7) == 0) sums[(size_t) (i * 4 + (lane >> 3)) * B] = (float) s;
    };
    float z[N][4], m = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const f32x4 g = *(Gptr<const f32x4>) (hid + i * 128 + lane * 4);
        f32x4 u = {1.f, 1.f, 1.f, 1.f};
        if constexpr (S::GATED) u = *(Gptr<const f32x4>) (hid + S::HID + i * 128 + lane * 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            z[i][k] = eval(g[k], u[k]);
            m = fmaxf(m, fabsf(z[i][k]));
        }
    }
    const float sc = act_scale(wmax32(m)), k = rcpn(sc);
#pragma unroll
    for (int i = 0; i < N; ++i) emit(i, z[i], k);
    const Gptr<float> hn = uni_g(a.hn);
    if (lane == 0) hn[n * B + b] = sc;
}

struct PlaneDown {
    const PlanHead* head;
    const PlaneCall* calls;
    const u32 *poolA, *poolB, *HF;
    const float *sums, *hn, *gain;
    float* out;
};
template <class S, int B>
FORGE_JOB void plane_down_job(const PlaneDown& a, int j_) {
    const int j = rfl(j_), lane = lane_id(), row = j * 32 + lane, calls = (int) ((const u32 FORGE_AS4*) uni(a.head))[0];
    const u32 FORGE_AS4* list = (const u32 FORGE_AS4*) uni(a.calls);
    const Gptr<const u32> poolA = uni_g(a.poolA), poolB = uni_g(a.poolB);
    const u32* HF = uni(a.HF);
    const float *sums = uni(a.sums), *hn = uni(a.hn), *gain = uni(a.gain);
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;
#pragma nounroll
    for (int n = 0; n < calls; ++n) {
        const u32 sa = list[n * 4 + 1], sb = list[n * 4 + 2], rows = list[n * 4 + 3];
        const Gptr<const u32> pa = poolA + (size_t) sa * (S::A_BYTES / 4), pb = poolB + (size_t) (sb == kNotHeld ? 0u : sb) * (S::B_BYTES / 4);
        const u32 level = ((const u32 FORGE_AS4*) pa)[S::LEVELS_AT / 4 + 1];
        const Gptr<const u32> codes = pa + S::UP_CODES / 4, rest = pb + S::UP_CODES / 4, aux = pa + (S::AUX_AT + S::pad(S::UP_AUX)) / 4;
        const u32 FORGE_AS4* X = (const u32 FORGE_AS4*) HF + (size_t) n * B * (S::HID / 4);
        const float FORGE_AS4 *gs = (const float FORGE_AS4*) sums + (size_t) n * B * (S::HID / 32), *h = (const float FORGE_AS4*) hn + n * B, *g = (const float FORGE_AS4*) gain + n * B;
        by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
            float y[T];
            if (sb != kNotHeld) plane_rows<S::DOWN_CODEC, S::HID, T, true, B>(codes, rest, aux, level, row, X, gs, B, who, y);
            else plane_rows<S::DOWN_CODEC, S::HID, T, false, B>(codes, rest, aux, level, row, X, gs, B, who, y);
#pragma unroll
            for (int b = 0; b < B; ++b)
#pragma unroll
                for (int t = 0; t < T; ++t) acc[b] = who[t] == b ? fmaf(y[t], h[b] * g[b] * (1.f / (float) Book<S::DOWN_CODEC>::unit), acc[b]) : acc[b];
        });
    }
    const Gptr<float> out = uni_g(a.out);
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t) b * S::DIM + row] = acc[b];
}

template <int B, int WV> constexpr int plane_down_coop_lds() { return WV * B * 32; }
template <class S, int B, int WV, bool ALWAYS_BOTH = false>
FORGE_JOB void plane_down_coop_job(const PlaneDown& a, int j_, int w_, LdsReal* red) {
    constexpr int STRIPES = S::HID / 128;
    constexpr int G = (STRIPES >= WV && STRIPES % WV == 0) ? WV : (STRIPES >= 4 && WV % 4 == 0 && STRIPES % 4 == 0 ? 4 : (STRIPES >= 2 && WV % 2 == 0 && STRIPES % 2 == 0 ? 2 : 1));
    static_assert(WV >= 1 && WV % G == 0 && STRIPES % G == 0);
    constexpr int NS = WV / G, CH = STRIPES / G;
    const int wg = rfl(j_), w = rfl(w_), lane = lane_id(), row = wg * 32 + lane;
    const int calls = (int) ((const u32 FORGE_AS4*) uni(a.head))[0];
    const u32 FORGE_AS4* list = (const u32 FORGE_AS4*) uni(a.calls);
    const Gptr<const u32> poolA = uni_g(a.poolA), poolB = uni_g(a.poolB);
    const u32* HF = uni(a.HF);
    const float *sums = uni(a.sums), *hn = uni(a.hn), *gain = uni(a.gain);
    const int n0 = rfl(w / G), s0 = rfl((w % G) * CH), s1 = rfl(s0 + CH);
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;
#pragma nounroll
    for (int n = n0; n < calls; n += NS) {
        const u32 sa = list[n * 4 + 1], sb = list[n * 4 + 2], rows = list[n * 4 + 3];
        const Gptr<const u32> pa = poolA + (size_t) sa * (S::A_BYTES / 4), pb = poolB + (size_t) (sb == kNotHeld ? 0u : sb) * (S::B_BYTES / 4);
        const u32 level = ((const u32 FORGE_AS4*) pa)[S::LEVELS_AT / 4 + 1];
        const Gptr<const u32> codes = pa + S::UP_CODES / 4, rest = pb + S::UP_CODES / 4, aux = pa + (S::AUX_AT + S::pad(S::UP_AUX)) / 4;
        const u32 FORGE_AS4* X = (const u32 FORGE_AS4*) HF + (size_t) n * B * (S::HID / 4);
        const float FORGE_AS4 *gs = (const float FORGE_AS4*) sums + (size_t) n * B * (S::HID / 32), *h = (const float FORGE_AS4*) hn + n * B, *g = (const float FORGE_AS4*) gain + n * B;
        by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
            float y[T];
            if constexpr (ALWAYS_BOTH) plane_rows_range<S::DOWN_CODEC, S::HID, T, true, B, CH>(codes, rest, aux, level, row, X, gs, B, who, y, s0, s1);
            else if (sb != kNotHeld) plane_rows_range<S::DOWN_CODEC, S::HID, T, true, B, CH>(codes, rest, aux, level, row, X, gs, B, who, y, s0, s1);
            else plane_rows_range<S::DOWN_CODEC, S::HID, T, false, B, CH>(codes, rest, aux, level, row, X, gs, B, who, y, s0, s1);
#pragma unroll
            for (int b = 0; b < B; ++b)
#pragma unroll
                for (int t = 0; t < T; ++t) acc[b] = who[t] == b ? fmaf(y[t], h[b] * g[b] * (1.f / (float) Book<S::DOWN_CODEC>::unit), acc[b]) : acc[b];
        });
    }
#pragma unroll
    for (int b = 0; b < B; ++b) red[(w * B + b) * 32 + lane] = acc[b];
    lds_barrier();
    const Gptr<float> out = uni_g(a.out);
#pragma unroll
    for (int b = 0; b < B; ++b)
        if (w == (b % WV)) {
            float sum = red[b * 32 + lane];
#pragma unroll
            for (int i = 1; i < WV; ++i) sum += red[(i * B + b) * 32 + lane];
            out[(size_t) b * S::DIM + row] = sum;
        }
}

template <int NE, int K, int P, int B, Score SC>
__global__ void __launch_bounds__(32) k_route(const float* part, const float* xs, const float* bias, u32* pick, float* weight) {
    route_job<NE, K, P, B, SC>({part, xs, bias, pick, weight}, (int) blockIdx.x);
}
template <int NE, int K, int B>
__global__ void __launch_bounds__(32) k_plan(const u32* pick, const u32* where, const float* weight, PlanHead* head, PlaneCall* calls, u32* cold, float* gain, float cut) {
    __shared__ u32 lds[plan_lds<NE>()];
    plan_job<NE, K, B>({pick, where, weight, head, calls, cold, gain, cut}, (LdsWord*) lds);
}
template <int COLS, int B> __global__ void __launch_bounds__(32) k_flat(const u32* X, u32* XF, float* sums) {
    flat_job<COLS, B>({X, XF, sums}, (int) blockIdx.x);
}
template <class S, int B>
__global__ void __launch_bounds__(32) k_plane_up(const PlanHead* head, const PlaneCall* calls, const u32* poolA, const u32* poolB, const u32* XF, const float* sums, const float* xn, float* hid) {
    plane_up_job<S, B>({head, calls, poolA, poolB, XF, sums, xn, hid}, (int) blockIdx.x);
}
template <class S, int B, Act A>
__global__ void __launch_bounds__(32) k_plane_mid(const PlanHead* head, const PlaneCall* calls, const float* hid, u32* HF, float* sums, float* hn, float clamp) {
    plane_mid_job<S, B, A>({head, calls, hid, HF, sums, hn, clamp}, (int) blockIdx.x);
}
template <class S, int B>
__global__ void __launch_bounds__(32) k_plane_down(const PlanHead* head, const PlaneCall* calls, const u32* poolA, const u32* poolB, const u32* HF, const float* sums, const float* hn, const float* gain, float* out) {
    plane_down_job<S, B>({head, calls, poolA, poolB, HF, sums, hn, gain, out}, (int) blockIdx.x);
}
template <class S, int B, int WV = 8>
__global__ void __launch_bounds__(WV * 32) k_plane_down_coop(const PlanHead* head, const PlaneCall* calls, const u32* poolA, const u32* poolB, const u32* HF, const float* sums, const float* hn, const float* gain, float* out) {
    __shared__ float red[plane_down_coop_lds<B, WV>()];
    plane_down_coop_job<S, B, WV>({head, calls, poolA, poolB, HF, sums, hn, gain, out}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}

constexpr int coal_sp2(int stripes) {
    return stripes <= 2 ? 2 : stripes <= 4 ? 4 : stripes <= 8 ? 8 : stripes <= 16 ? 16 : 32;
}
constexpr int coal_log2(int p2) {
    return p2 == 2 ? 1 : p2 == 4 ? 2 : p2 == 8 ? 3 : p2 == 16 ? 4 : 5;
}
template <class S> constexpr int plane_up_coal_rows_per_wg() {
    constexpr int RPW = 32 / coal_sp2(S::DIM / 128);
    constexpr int ONE = 8 * RPW;
    return (64 >= ONE && 64 % ONE == 0 && S::UP % 64 == 0) ? 64 : ONE;
}
template <class S, int MAXC> constexpr int plane_up_coal_jobs() {
    return MAXC * (S::UP / plane_up_coal_rows_per_wg<S>());
}
template <class S, int B> constexpr int plane_up_coal_stride_w() {
    constexpr int W = 32 * B;
    return W + (W % 32 == 0 ? 4 : 0);
}
template <class S, int B> constexpr int plane_up_coal_lds() {
    return (S::DIM / 128) * plane_up_coal_stride_w<S, B>();
}

template <class S, int B, bool ALWAYS_BOTH = false>
FORGE_JOB void plane_up_coal_job(const PlaneUp& a, int wg_, int tid_, LdsWord* xs_lds, bool load = true) {
    constexpr int STRIPES = S::DIM / 128;
    constexpr int SP2 = coal_sp2(STRIPES);
    constexpr int LOG2_SP2 = coal_log2(SP2);
    constexpr int RPW = 32 / SP2;
    constexpr int ROWS_PER_WG = plane_up_coal_rows_per_wg<S>();
    constexpr int PASSES = ROWS_PER_WG / (8 * RPW);
    constexpr int WGS_PER_EXP = S::UP / ROWS_PER_WG;
    constexpr int WORDS_PER_STRIPE = 32 * B;
    constexpr int STRIDE_W = plane_up_coal_stride_w<S, B>();
    constexpr Swizzle Z = swizzle_of(Book<S::CODEC>::v);
    static_assert(STRIPES <= 32 && S::UP % ROWS_PER_WG == 0 && ROWS_PER_WG % (8 * RPW) == 0);
    const int wg = rfl(wg_);
    const int n = wg / WGS_PER_EXP;
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(a.head))[0]) return;
    const int tid = tid_;
    if (load) {
        if constexpr (B == 4) {
            const Gptr<const u32x4> xg4 = (Gptr<const u32x4>) uni_g(a.XF);
            constexpr int TOTAL_W4 = STRIPES * 32;
#pragma unroll
            for (int idx4 = tid; idx4 < TOTAL_W4; idx4 += 256) {
                const int st = idx4 >> 5, rem4 = idx4 & 31;
                const u32x4 v = xg4[idx4];
                LdsWord* dst = xs_lds + st * STRIDE_W + rem4 * 4;
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
        } else {
            const Gptr<const u32> xg = uni_g(a.XF);
            constexpr int TOTAL_W = STRIPES * WORDS_PER_STRIPE;
            for (int idx = tid; idx < TOTAL_W; idx += 256) {
                const int st = idx / WORDS_PER_STRIPE;
                const int rem = idx - st * WORDS_PER_STRIPE;
                xs_lds[st * STRIDE_W + rem] = xg[idx];
            }
        }
        lds_barrier();
    }
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*) uni(a.calls) + n * 4;
    const u32 sa = c[1], sb = c[2], rows = c[3];
    const Gptr<const u32> pa = uni_g(a.poolA) + (size_t) sa * (S::A_BYTES / 4);
    const Gptr<const u32> pb = uni_g(a.poolB) + (size_t) (sb == kNotHeld ? 0u : sb) * (S::B_BYTES / 4);
    const Gptr<const u32> aux = pa + S::AUX_AT / 4;
    const u32 level = ((const u32 FORGE_AS4*) pa)[S::LEVELS_AT / 4];
    const Gptr<const float> sums = uni_g(a.sums);
    const float FORGE_AS4* xn = (const float FORGE_AS4*) uni(a.xn);
    const Gptr<float> hid = uni_g(a.hid) + (size_t) n * B * S::UP;
    const int wave = rfl(tid >> 5), lane = lane_id();
    const int s = lane & (SP2 - 1), r_off = lane >> LOG2_SP2;
    const int r_base = (wg % WGS_PER_EXP) * ROWS_PER_WG + wave * (PASSES * RPW);
    const bool active_s = (STRIPES == SP2) ? true : (s < STRIPES);
    const LdsWord* x_s = xs_lds + (active_s ? s : 0) * STRIDE_W;
    const bool both = ALWAYS_BOTH ? true : (sb != kNotHeld);
    const auto run_both = [&](auto tag_both) __attribute__((always_inline)) {
        constexpr bool BOTH = decltype(tag_both)::value;
        by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
#pragma nounroll
            for (int p = 0; p < PASSES; ++p) {
                const int r = r_base + p * RPW + r_off;
                const u32 stripe = (u32) (r * STRIPES + s);
                u32 aw[8], bw[8];
                RawAux<S::CODEC> ax{};
                if (active_s) {
                    const size_t off = (size_t) stripe * 8;
                    const u32x4 a0 = *(Gptr<const u32x4>) (pa + off);
                    const u32x4 a1 = *(Gptr<const u32x4>) (pa + off + 4);
                    aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
                    aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
                    if constexpr (BOTH) {
                        const u32x4 b0 = *(Gptr<const u32x4>) (pb + off);
                        const u32x4 b1 = *(Gptr<const u32x4>) (pb + off + 4);
                        bw[0] = b0.x; bw[1] = b0.y; bw[2] = b0.z; bw[3] = b0.w;
                        bw[4] = b1.x; bw[5] = b1.y; bw[6] = b1.z; bw[7] = b1.w;
                    }
                    ax = load_aux<S::CODEC>(aux, stripe);
                }
                FORGE_PIN();
                float y[T];
#pragma unroll
                for (int t = 0; t < T; ++t) y[t] = 0.f;
                if (active_s) {
#pragma nounroll
                    for (int k = 0; k < 4; ++k) {
                        int acc[T];
#pragma unroll
                        for (int t = 0; t < T; ++t) acc[t] = 0;
                        const u32 k2 = (u32) (2 * k);
                        const u32 ash = k ? (k2 - 2u) : 0u;
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            u32 xh[4][T];
                            if constexpr (B == 4 && T == 4) {
#pragma unroll
                                for (int d0 = 0; d0 < 4; ++d0) {
                                    const LdsWord* xp = x_s + (k * 8 + half * 4 + d0) * 4;
                                    xh[d0][0] = xp[0]; xh[d0][1] = xp[1]; xh[d0][2] = xp[2]; xh[d0][3] = xp[3];
                                }
                            } else {
#pragma unroll
                                for (int d0 = 0; d0 < 4; ++d0) {
                                    const LdsWord* xp = x_s + (k * 8 + half * 4 + d0) * B;
#pragma unroll
                                    for (int t = 0; t < T; ++t) xh[d0][t] = xp[who[t]];
                                }
                            }
                            FORGE_PIN();
#pragma unroll
                            for (int d0 = 0; d0 < 4; ++d0) {
                                const int d = half * 4 + d0;
                                u32 w;
                                if constexpr (BOTH) {
                                    const u32 av = k ? (aw[d] >> ash) : (aw[d] << 2);
                                    const u32 code = (av & 0x0c0c0c0cu) | ((bw[d] >> k2) & 0x03030303u);
                                    w = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u);
                                } else {
                                    w = perm(0u, level, (aw[d] >> k2) & 0x03030303u);
                                }
#pragma unroll
                                for (int t = 0; t < T; ++t) acc[t] = dot4(w, xh[d0][t], acc[t]);
                            }
                            FORGE_PIN();
                        }
                        float sc, sh;
                        unpack_scale_k<S::CODEC>(ax, stripe, k, sc, sh);
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            y[t] = fmaf(sc, (float) acc[t], y[t]);
                            if constexpr (S::CODEC == Codec::Q4_K)
                                y[t] = fmaf(sh, sums[(size_t) (s * 4 + k) * B + who[t]], y[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float v = y[t];
                    if constexpr (SP2 >= 32) v += xlanef<16>(v);
                    if constexpr (SP2 >= 16) v += xlanef<8>(v);
                    if constexpr (SP2 >= 8) v += xlanef<4>(v);
                    if constexpr (SP2 >= 4) v += xlanef<2>(v);
                    v += xlanef<1>(v);
                    if (s == 0) hid[(size_t) who[t] * S::UP + r] = v * xn[who[t]] * (1.f / (float) Book<S::CODEC>::unit);
                }
            }
        });
    };
    if constexpr (ALWAYS_BOTH) run_both(std::true_type{});
    else if (both) run_both(std::true_type{});
    else run_both(std::false_type{});
}

template <class S, int B, int WV = 8> constexpr bool plane_down_use_lds() {
    constexpr int STRIPES = S::HID / 128;
    return WV == 8 && (STRIPES == 32 || STRIPES == 16) && B >= 1 && B <= 4;
}
template <class S, int WV = 8> constexpr int plane_down_coal_rows_per_wg() {
    static_assert(WV == 8);
    constexpr int RPW = 32 / coal_sp2(S::HID / 128);
    return 4 * RPW;
}
template <class S, int WV = 8> constexpr int plane_down_coop_coal_jobs() {
    return S::DIM / plane_down_coal_rows_per_wg<S, WV>();
}
template <class S, int B, int WV = 8, bool ACROSS = false> constexpr int plane_down_coop_coal_lds() {
    constexpr int RED = 2 * B * plane_down_coal_rows_per_wg<S, WV>();
    if constexpr (!ACROSS && plane_down_use_lds<S, B, WV>()) {
        constexpr int XS = B * (S::HID / 4);
        return XS > RED ? XS : RED;
    }
    return RED;
}

template <class S, int B, int WV = 8, bool ALWAYS_BOTH = false, bool ACROSS = false>
FORGE_JOB void plane_down_coop_coal_job(const PlaneDown& a, int wg_, int w_, LdsReal* red) {
    constexpr int STRIPES = S::HID / 128;
    constexpr int SP2 = coal_sp2(STRIPES);
    constexpr int LOG2_SP2 = coal_log2(SP2);
    constexpr int RPW = 32 / SP2;
    constexpr int ROWS_PER_WG = 4 * RPW;
    constexpr Swizzle Z = swizzle_of(Book<S::DOWN_CODEC>::v);
    static_assert(WV == 8 && STRIPES <= 32 && S::DIM % ROWS_PER_WG == 0 && (!ACROSS || STRIPES == 32));
    constexpr int WORD = ACROSS ? 32 * B : B;
    if constexpr (!ACROSS && plane_down_use_lds<S, B, WV>()) {
        constexpr int WPR = STRIPES / 16;
        constexpr int TOK_WORDS = S::HID / 4;
        constexpr int LOAD_ITERS = TOK_WORDS / 256;
        const int wg = rfl(wg_), w = rfl(w_), lane = lane_id();
        const int tid = w * 32 + lane;
        const int r_chunk = rfl(WPR == 2 ? (w >> 1) : w);
        const int w_half = rfl(WPR == 2 ? (w & 1) : 0);
        const int half = lane >> 4;
        const int s = (WPR == 2 ? (w_half << 4) : 0) + (lane & 15);
        const int row = wg * ROWS_PER_WG + r_chunk;
        const u32 stripe = (u32) (row * STRIPES + s);
        const size_t w_off = (size_t) stripe * 8 + (size_t) half * 4;
        const int count = (int) ((const u32 FORGE_AS4*) uni(a.head))[0];
        const u32 FORGE_AS4* list = (const u32 FORGE_AS4*) uni(a.calls);
        const Gptr<const u32> poolA = uni_g(a.poolA), poolB = uni_g(a.poolB);
        const Gptr<const u32> hf_base = uni_g(a.HF);
        const Gptr<const float> hs_base = uni_g(a.sums);
        const float FORGE_AS4* hn_base = (const float FORGE_AS4*) uni(a.hn);
        const float FORGE_AS4* gain_base = (const float FORGE_AS4*) uni(a.gain);
        LdsWord* xs_lds = (LdsWord*) red;
        const int sw_lane32 = (lane & 0x0B) | ((lane & 4) << 2) | ((lane & 16) >> 2);
        const int row16_lane = (lane & 3) | ((lane & 24) >> 1);
        const int s_half = s ^ (half << 4);
        float acc_out[B];
#pragma unroll
        for (int b_idx = 0; b_idx < B; ++b_idx) acc_out[b_idx] = 0.f;
#pragma nounroll
        for (int n = 0; n < count; ++n) {
            if (n > 0) lds_barrier();
            const u32 sa = list[n * 4 + 1], sb = list[n * 4 + 2], rows = list[n * 4 + 3];
            const Gptr<const u32> pa = poolA + (size_t) sa * (S::A_BYTES / 4);
            const Gptr<const u32> pb = poolB + (size_t) (sb == kNotHeld ? 0u : sb) * (S::B_BYTES / 4);
            const u32 level = ((const u32 FORGE_AS4*) pa)[S::LEVELS_AT / 4 + 1];
            const Gptr<const u32> codes = pa + S::UP_CODES / 4;
            const Gptr<const u32> rest = pb + S::UP_CODES / 4;
            const Gptr<const u32> aux = pa + (S::AUX_AT + S::pad(S::UP_AUX)) / 4;
            const Gptr<const u32> hf_n = hf_base + (size_t) n * B * TOK_WORDS;
            const Gptr<const float> gsn = hs_base + (size_t) n * B * (S::HID / 32) + (size_t) s * (4 * B);
            const float FORGE_AS4* h = hn_base + n * B;
            const float FORGE_AS4* g = gain_base + n * B;
            const bool both = ALWAYS_BOTH ? true : (sb != kNotHeld);
            const u32x4 ah = *(Gptr<const u32x4>) (codes + w_off);
            u32x4 bh{};
            if (both) bh = *(Gptr<const u32x4>) (rest + w_off);
            RawAux<S::DOWN_CODEC> raw_aux{};
            if (half == 0) raw_aux = load_aux<S::DOWN_CODEC>(aux, stripe);
            if constexpr (B == 4) {
                u32x4 xv[LOAD_ITERS];
#pragma unroll
                for (int it = 0; it < LOAD_ITERS; ++it) {
                    const int idx = it * 256 + tid;
                    xv[it] = *(Gptr<const u32x4>) (hf_n + idx * 4);
                }
                int offs[LOAD_ITERS];
#pragma unroll
                for (int it = 0; it < LOAD_ITERS; ++it) {
                    const int st = w + it * 8;
                    offs[it] = STRIPES == 32
                        ? ((lane << 5) | (st ^ sw_lane32))
                        : ((row16_lane << 5) | ((((lane & 4) << 2) | st) ^ row16_lane));
                }
                if (rows & 1u) {
#pragma unroll
                    for (int it = 0; it < LOAD_ITERS; ++it) xs_lds[0 * TOK_WORDS + offs[it]] = xv[it].x;
                }
                if (rows & 2u) {
#pragma unroll
                    for (int it = 0; it < LOAD_ITERS; ++it) xs_lds[1 * TOK_WORDS + offs[it]] = xv[it].y;
                }
                if (rows & 4u) {
#pragma unroll
                    for (int it = 0; it < LOAD_ITERS; ++it) xs_lds[2 * TOK_WORDS + offs[it]] = xv[it].z;
                }
                if (rows & 8u) {
#pragma unroll
                    for (int it = 0; it < LOAD_ITERS; ++it) xs_lds[3 * TOK_WORDS + offs[it]] = xv[it].w;
                }
            } else if constexpr (B == 1) {
                u32 xv[LOAD_ITERS];
#pragma unroll
                for (int it = 0; it < LOAD_ITERS; ++it) {
                    const int idx = it * 256 + tid;
                    xv[it] = hf_n[idx];
                }
#pragma unroll
                for (int it = 0; it < LOAD_ITERS; ++it) {
                    const int st = w + it * 8;
                    const int off = STRIPES == 32
                        ? ((lane << 5) | (st ^ sw_lane32))
                        : ((row16_lane << 5) | ((((lane & 4) << 2) | st) ^ row16_lane));
                    xs_lds[off] = xv[it];
                }
            } else {
                for (int it = 0; it < LOAD_ITERS; ++it) {
                    const int idx = it * 256 + tid;
                    const int st = w + it * 8;
                    const int off = STRIPES == 32
                        ? ((lane << 5) | (st ^ sw_lane32))
                        : ((row16_lane << 5) | ((((lane & 4) << 2) | st) ^ row16_lane));
#pragma unroll
                    for (int b_idx = 0; b_idx < B; ++b_idx) {
                        if (rows & (1u << b_idx)) xs_lds[b_idx * TOK_WORDS + off] = hf_n[idx * B + b_idx];
                    }
                }
            }
            lds_barrier();
            const u32 av4[4] = {ah.x, ah.y, ah.z, ah.w};
            const u32 bv4[4] = {bh.x, bh.y, bh.z, bh.w};
            const auto run_both = [&](auto tag_both) __attribute__((always_inline)) {
                constexpr bool BOTH = decltype(tag_both)::value;
                by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
                    float y[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) y[t] = 0.f;
#pragma nounroll
                    for (int k = 0; k < 4; ++k) {
                        int dot_acc[T];
#pragma unroll
                        for (int t = 0; t < T; ++t) dot_acc[t] = 0;
                        const u32 k2 = (u32) (2 * k);
                        const u32 ash = k ? (k2 - 2u) : 0u;
                        const int s_k = STRIPES == 32
                            ? (s_half ^ ((k & 1) << 3) ^ ((k & 2) << 1))
                            : (s_half ^ (k << 2));
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
                            const int off = STRIPES == 32
                                ? (((k * 8 + half * 4 + d0) << 5) | (s_k ^ d0))
                                : ((((k << 2) | d0) << 5) | (s_k ^ d0));
                            u32 xt[T];
                            if constexpr (B == 4 && T == 4) {
                                xt[0] = xs_lds[0 * TOK_WORDS + off];
                                xt[1] = xs_lds[1 * TOK_WORDS + off];
                                xt[2] = xs_lds[2 * TOK_WORDS + off];
                                xt[3] = xs_lds[3 * TOK_WORDS + off];
                            } else {
#pragma unroll
                                for (int t = 0; t < T; ++t) xt[t] = xs_lds[who[t] * TOK_WORDS + off];
                            }
                            u32 wv;
                            if constexpr (BOTH) {
                                const u32 av = k ? (av4[d0] >> ash) : (av4[d0] << 2);
                                const u32 code = (av & 0x0c0c0c0cu) | ((bv4[d0] >> k2) & 0x03030303u);
                                wv = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u);
                            } else {
                                wv = perm(0u, level, (av4[d0] >> k2) & 0x03030303u);
                            }
#pragma unroll
                            for (int t = 0; t < T; ++t) dot_acc[t] = dot4(wv, xt[t], dot_acc[t]);
                        }
#pragma unroll
                        for (int t = 0; t < T; ++t) dot_acc[t] += xlane<16>(dot_acc[t]);
                        if (half == 0) {
                            float sc, sh;
                            unpack_scale_k<S::DOWN_CODEC>(raw_aux, stripe, k, sc, sh);
#pragma unroll
                            for (int t = 0; t < T; ++t) {
                                y[t] = fmaf(sc, (float) dot_acc[t], y[t]);
                                if constexpr (S::DOWN_CODEC == Codec::Q4_K)
                                    y[t] = fmaf(sh, gsn[k * B + who[t]], y[t]);
                            }
                        }
                    }
                    if (half == 0) {
#pragma unroll
                        for (int b_idx = 0; b_idx < B; ++b_idx)
#pragma unroll
                            for (int t = 0; t < T; ++t)
                                acc_out[b_idx] = who[t] == b_idx ? fmaf(y[t], h[b_idx] * g[b_idx] * (1.f / (float) Book<S::DOWN_CODEC>::unit), acc_out[b_idx]) : acc_out[b_idx];
                    }
                });
            };
            if constexpr (ALWAYS_BOTH) run_both(std::true_type{});
            else if (both) run_both(std::true_type{});
            else run_both(std::false_type{});
        }
        const Gptr<float> dst = uni_g(a.out);
        if constexpr (WPR == 1) {
#pragma unroll
            for (int b_idx = 0; b_idx < B; ++b_idx) {
                float v = acc_out[b_idx];
                v += xlanef<8>(v);
                v += xlanef<4>(v);
                v += xlanef<2>(v);
                v += xlanef<1>(v);
                if (lane == 0) dst[(size_t) b_idx * S::DIM + row] = v;
            }
        } else {
            lds_barrier();
#pragma unroll
            for (int b_idx = 0; b_idx < B; ++b_idx) {
                float v = acc_out[b_idx];
                v += xlanef<8>(v);
                v += xlanef<4>(v);
                v += xlanef<2>(v);
                v += xlanef<1>(v);
                if (lane == 0) red[(w_half * B + b_idx) * ROWS_PER_WG + r_chunk] = v;
            }
            lds_barrier();
            for (int b_idx = w; b_idx < B; b_idx += WV) {
                if (lane < ROWS_PER_WG) {
                    dst[(size_t) b_idx * S::DIM + wg * ROWS_PER_WG + lane] =
                        red[b_idx * ROWS_PER_WG + lane] + red[(B + b_idx) * ROWS_PER_WG + lane];
                }
            }
        }
        return;
    }
    constexpr int NS = 2;
    const int wg = rfl(wg_), w = rfl(w_), lane = lane_id();
    const int w_grp = rfl(w >> 2), r_chunk = rfl(w & 3);
    const int s = lane & (SP2 - 1), r_off = lane >> LOG2_SP2;
    const int row = wg * ROWS_PER_WG + r_chunk * RPW + r_off;
    const bool active_s = (STRIPES == SP2) ? true : (s < STRIPES);
    const u32 stripe = (u32) (row * STRIPES + s);
    const size_t w_off = (size_t) stripe * 8;
    const int count = (int) ((const u32 FORGE_AS4*) uni(a.head))[0];
    const u32 FORGE_AS4* list = (const u32 FORGE_AS4*) uni(a.calls);
    const Gptr<const u32> poolA = uni_g(a.poolA), poolB = uni_g(a.poolB);
    const Gptr<const u32> hf_base = uni_g(a.HF);
    const Gptr<const float> hs_base = uni_g(a.sums);
    const float FORGE_AS4* hn_base = (const float FORGE_AS4*) uni(a.hn);
    const float FORGE_AS4* gain_base = (const float FORGE_AS4*) uni(a.gain);
    float acc_out[B];
#pragma unroll
    for (int b_idx = 0; b_idx < B; ++b_idx) acc_out[b_idx] = 0.f;
#pragma nounroll
    for (int n = w_grp; n < count; n += NS) {
        const u32 sa = list[n * 4 + 1], sb = list[n * 4 + 2], rows = list[n * 4 + 3];
        const Gptr<const u32> pa = poolA + (size_t) sa * (S::A_BYTES / 4);
        const Gptr<const u32> pb = poolB + (size_t) (sb == kNotHeld ? 0u : sb) * (S::B_BYTES / 4);
        const u32 level = ((const u32 FORGE_AS4*) pa)[S::LEVELS_AT / 4 + 1];
        const Gptr<const u32> codes = pa + S::UP_CODES / 4;
        const Gptr<const u32> rest = pb + S::UP_CODES / 4;
        const Gptr<const u32> aux = pa + (S::AUX_AT + S::pad(S::UP_AUX)) / 4;
        const Gptr<const u32> xn = hf_base + (size_t) n * B * (S::HID / 4) + (size_t) (active_s ? s : 0) * (ACROSS ? B : 32 * B);
        const Gptr<const float> gsn = hs_base + (size_t) n * B * (S::HID / 32) + (size_t) (active_s ? s : 0) * (4 * B);
        const float FORGE_AS4* h = hn_base + n * B;
        const float FORGE_AS4* g = gain_base + n * B;
        const auto run_both = [&](auto tag_both) __attribute__((always_inline)) {
            constexpr bool BOTH = decltype(tag_both)::value;
            u32x4 a0{}, a1{}, b0{}, b1{};
            RawAux<S::DOWN_CODEC> raw_aux{};
            if (active_s) {
                a0 = *(Gptr<const u32x4>) (codes + w_off);
                a1 = *(Gptr<const u32x4>) (codes + w_off + 4);
                if constexpr (BOTH) {
                    b0 = *(Gptr<const u32x4>) (rest + w_off);
                    b1 = *(Gptr<const u32x4>) (rest + w_off + 4);
                }
                raw_aux = load_aux<S::DOWN_CODEC>(aux, stripe);
            }
            FORGE_PIN();
            if (!active_s) return;
            by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
                float y[T];
#pragma unroll
                for (int t = 0; t < T; ++t) y[t] = 0.f;
#pragma nounroll
                for (int k = 0; k < 4; ++k) {
                    int dot_acc[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) dot_acc[t] = 0;
                    const u32 k2 = (u32) (2 * k);
                    const u32 ash = k ? (k2 - 2u) : 0u;
#pragma nounroll
                    for (int half = 0; half < 2; ++half) {
                        const u32x4 ah = half ? a1 : a0;
                        const u32x4 bh = half ? b1 : b0;
                        const u32 av4[4] = {ah.x, ah.y, ah.z, ah.w};
                        const u32 bv4[4] = {bh.x, bh.y, bh.z, bh.w};
                        u32 xh[4][T];
                        if constexpr (B == 4 && T == 4) {
#pragma unroll
                            for (int d0 = 0; d0 < 4; ++d0) {
                                const u32x4 xv = *(Gptr<const u32x4>) (xn + (k * 8 + half * 4 + d0) * WORD);
                                xh[d0][0] = xv.x; xh[d0][1] = xv.y; xh[d0][2] = xv.z; xh[d0][3] = xv.w;
                            }
                        } else {
#pragma unroll
                            for (int d0 = 0; d0 < 4; ++d0) {
#pragma unroll
                                for (int t = 0; t < T; ++t) xh[d0][t] = xn[(k * 8 + half * 4 + d0) * WORD + who[t]];
                            }
                        }
                        FORGE_PIN();
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
                            u32 wv;
                            if constexpr (BOTH) {
                                const u32 av = k ? (av4[d0] >> ash) : (av4[d0] << 2);
                                const u32 code = (av & 0x0c0c0c0cu) | ((bv4[d0] >> k2) & 0x03030303u);
                                wv = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u);
                            } else {
                                wv = perm(0u, level, (av4[d0] >> k2) & 0x03030303u);
                            }
#pragma unroll
                            for (int t = 0; t < T; ++t) dot_acc[t] = dot4(wv, xh[d0][t], dot_acc[t]);
                        }
                        FORGE_PIN();
                    }
                    float sc, sh;
                    unpack_scale_k<S::DOWN_CODEC>(raw_aux, stripe, k, sc, sh);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        y[t] = fmaf(sc, (float) dot_acc[t], y[t]);
                        if constexpr (S::DOWN_CODEC == Codec::Q4_K)
                            y[t] = fmaf(sh, gsn[k * B + who[t]], y[t]);
                    }
                }
#pragma unroll
                for (int b_idx = 0; b_idx < B; ++b_idx)
#pragma unroll
                    for (int t = 0; t < T; ++t)
                        acc_out[b_idx] = who[t] == b_idx ? fmaf(y[t], h[b_idx] * g[b_idx] * (1.f / (float) Book<S::DOWN_CODEC>::unit), acc_out[b_idx]) : acc_out[b_idx];
            });
        };
        if constexpr (ALWAYS_BOTH) run_both(std::true_type{});
        else if (sb != kNotHeld) run_both(std::true_type{});
        else run_both(std::false_type{});
    }
#pragma unroll
    for (int b_idx = 0; b_idx < B; ++b_idx) {
        float v = acc_out[b_idx];
        if constexpr (SP2 >= 32) v += xlanef<16>(v);
        if constexpr (SP2 >= 16) v += xlanef<8>(v);
        if constexpr (SP2 >= 8) v += xlanef<4>(v);
        if constexpr (SP2 >= 4) v += xlanef<2>(v);
        v += xlanef<1>(v);
        if (s == 0) red[(w_grp * B + b_idx) * ROWS_PER_WG + r_chunk * RPW + r_off] = v;
    }
    lds_barrier();
    const Gptr<float> dst = uni_g(a.out);
    for (int b_idx = w; b_idx < B; b_idx += WV) {
        for (int r = lane; r < ROWS_PER_WG; r += 32) {
            dst[(size_t) b_idx * S::DIM + wg * ROWS_PER_WG + r] = red[b_idx * ROWS_PER_WG + r] + red[(B + b_idx) * ROWS_PER_WG + r];
        }
    }
}

template <class S, int B, bool ALWAYS_BOTH = false>
__global__ void __launch_bounds__(256) k_plane_up_coal(const PlanHead* head, const PlaneCall* calls, const u32* poolA, const u32* poolB, const u32* XF, const float* sums, const float* xn, float* hid) {
    __shared__ u32 xs_lds[plane_up_coal_lds<S, B>()];
    plane_up_coal_job<S, B, ALWAYS_BOTH>({head, calls, poolA, poolB, XF, sums, xn, hid}, (int) blockIdx.x, (int) threadIdx.x, (LdsWord*) xs_lds);
}
template <class S, int B, int WV = 8, bool ALWAYS_BOTH = false, bool ACROSS = false>
__global__ void __launch_bounds__(WV * 32) k_plane_down_coop_coal(const PlanHead* head, const PlaneCall* calls, const u32* poolA, const u32* poolB, const u32* HF, const float* sums, const float* hn, const float* gain, float* out) {
    __shared__ float red[plane_down_coop_coal_lds<S, B, WV, ACROSS>()];
    plane_down_coop_coal_job<S, B, WV, ALWAYS_BOTH, ACROSS>({head, calls, poolA, poolB, HF, sums, hn, gain, out}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}

}  // namespace forge::ops
