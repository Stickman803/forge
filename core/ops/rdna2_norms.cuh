#pragma once
#include "../rdna2_gemv.cuh"

#define FORGE_AS3 __attribute__((address_space(3)))

namespace forge::ops {

typedef _Float16 half2 __attribute__((ext_vector_type(2)));
typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef FORGE_AS3 u32 LdsWord;
typedef FORGE_AS3 float LdsReal;

struct Spot {
    int job, tid;
    LdsWord* lds;
};

template <class T> FORGE_FI Gptr<T> uni_g(T* p) { return (Gptr<T>) uni(p); }

constexpr int kLdsGroup = 65536, kLdsWgp = 131072, kLdsBlock = 1024, kSimdsPerWgp = 4;

constexpr int lds_round(int bytes) { return (bytes + kLdsBlock - 1) / kLdsBlock * kLdsBlock; }
constexpr int teams_per_wgp(int lds_bytes, int waves, int vgprs) {
    const int by_wave = kSimdsPerWgp * waves_per_simd(vgprs) / waves;
    const int by_lds = lds_bytes <= 0 ? by_wave : kLdsWgp / lds_round(lds_bytes);
    return by_wave < by_lds ? by_wave : by_lds;
}
static_assert(teams_per_wgp(18 * 1024, 8, 128) == 4 && teams_per_wgp(65536, 8, 64) == 2 && teams_per_wgp(0, 1, 64) == 64);

#ifndef FORGE_LANES
FORGE_FI void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}
FORGE_FI void hold(u32 v) { asm volatile("" :: "v"(v)); }
template <int N> FORGE_FI void dot2c_share(float& a, u32 k, u32 s) {
    asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(k), "v"(s), "n"(N));
}
#endif

FORGE_FI int imin(int a, int b) { return a < b ? a : b; }
FORGE_FI int imax(int a, int b) { return a > b ? a : b; }
#if defined(FORGE_WHOLE_PASS) && !defined(FORGE_LANES)
FORGE_FI int lane_id() {
    int v = (int) threadIdx.x;
    asm volatile("" : "+v"(v));
    return v & 31;
}
#else
FORGE_FI int lane_id() { return (int) (threadIdx.x & 31u); }
#endif
FORGE_FI u32 ballot(bool c) { return __builtin_amdgcn_ballot_w32(c); }
template <int N> FORGE_FI float share(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x150 + N, 0xf, 0xf, true));
}
FORGE_FI float fdot2(u32 a, u32 b, float acc) { return __builtin_amdgcn_fdot2(__builtin_bit_cast(half2, a), __builtin_bit_cast(half2, b), acc, false); }
FORGE_FI int dot8(u32 a, u32 b, int acc) { return __builtin_amdgcn_sdot8((int) a, (int) b, acc, false); }
FORGE_FI u32 perm(u32 hi, u32 lo, u32 sel) { return (u32) __builtin_amdgcn_perm(hi, lo, sel); }
FORGE_FI u32 pack_half(float lo, float hi) {
    const half2 h = {(_Float16) lo, (_Float16) hi};
    return __builtin_bit_cast(u32, h);
}
FORGE_FI u32 mul_hi(u32 a, u32 b) { return (u32) (((u64) a * b) >> 32); }

constexpr float kLog2e = 1.44269504f;
FORGE_FI float exp2n(float x) { return __builtin_amdgcn_exp2f(x); }
FORGE_FI float expn(float x) { return __builtin_amdgcn_exp2f(x * kLog2e); }
FORGE_FI float log2n(float x) { return __builtin_amdgcn_logf(x); }
FORGE_FI float rcpn(float x) { return __builtin_amdgcn_rcpf(x); }
FORGE_FI float rsqn(float x) { return __builtin_amdgcn_rsqf(x); }
FORGE_FI float sigmn(float x) { return rcpn(1.f + expn(-x)); }
FORGE_FI float softplusn(float x) {
    const float t = log2n(1.f + expn(x)) * (1.f / kLog2e);
    return x > 20.f ? x : x < -16.f ? expn(x) : t;
}

enum class Act : int { None, Silu, GeluTanh, Relu2, Sigmoid };
template <Act A> FORGE_FI float act(float x, float clamp) {
    if constexpr (A == Act::Silu) return x * sigmn(x);
    else if constexpr (A == Act::GeluTanh) return x * sigmn(1.5957691f * fmaf(0.044715f * x, x * x, x));
    else if constexpr (A == Act::Sigmoid) return sigmn(x);
    else if constexpr (A == Act::Relu2) {
        const float v = fmaxf(x, 0.f), t = clamp > 0.f ? clamp * (1.f - 2.f * rcpn(1.f + expn(2.f * v * rcpn(clamp)))) : v;
        return t * t;
    } else return x;
}

FORGE_FI float softcapn(float x, float cap, float twice_log2e_over_cap) { return cap * (1.f - 2.f * rcpn(1.f + exp2n(x * twice_log2e_over_cap))); }

enum class Gain : int { Weight, OnePlus };
template <Gain G> FORGE_FI float gained(float x, float w) {
    if constexpr (G == Gain::OnePlus) return fmaf(x, w, x);
    else return x * w;
}

template <int DIM, int WV> struct Cols {
    static constexpr int G = DIM / 256, NG = (G + WV - 1) / WV;
    static_assert(DIM % 256 == 0 && NG * 8 <= 64, "a lane holds at most 64 columns: use more waves a team");
    FORGE_FI static bool on(int i, int w) { return i * WV + w < G; }
    FORGE_FI static int group(int i, int w) { return i * WV + w; }
};

FORGE_FI void load8(Gptr<const float> p, float (&v)[8]) {
    const f32x4 a = *(Gptr<const f32x4>) p, b = *(Gptr<const f32x4>) (p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
FORGE_FI void store8(Gptr<float> p, const float (&v)[8]) {
    *(Gptr<f32x4>) p = f32x4{v[0], v[1], v[2], v[3]};
    *(Gptr<f32x4>) (p + 4) = f32x4{v[4], v[5], v[6], v[7]};
}
template <int P> FORGE_FI void load_parts(Gptr<const float> p, size_t stride, float xs, float (&v)[8]) {
    load8(p, v);
#pragma unroll
    for (int q = 1; q < P; ++q) {
        float t[8];
        load8(p + (size_t) q * stride, t);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] += t[i];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= xs;
}
template <int B> FORGE_FI int emit8(Gptr<u32> X, int b, u32 c0, const float (&v)[8], float k) {
    u32 w[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i & 1] = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(v[i] * k) + 128.f, (u32) (i >> 1), w[i & 1]);
    w[0] ^= 0x80808080u;
    w[1] ^= 0x80808080u;
    const u32 at = c0 / 4 * B + b;
    X[at] = w[0];
    X[at + B] = w[1];
    return dot4(w[1], 0x01010101u, dot4(w[0], 0x01010101u, 0));
}

template <int WV> FORGE_FI float team_sum(float v, int w, LdsReal* red) {
    v = wsum32(v);
    if constexpr (WV > 1) {
        if (lane_id() == 0) red[w] = v;
        lds_barrier();
        v = red[0];
#pragma unroll
        for (int i = 1; i < WV; ++i) v += red[i];
    }
    return v;
}
template <int WV> FORGE_FI float team_max(float v, int w, LdsReal* red) {
    v = wmax32(v);
    if constexpr (WV > 1) {
        if (lane_id() == 0) red[w] = v;
        lds_barrier();
        v = red[0];
#pragma unroll
        for (int i = 1; i < WV; ++i) v = fmaxf(v, red[i]);
    }
    return v;
}
template <int WV> FORGE_FI void team_sum_max(float& s, float& m, int w, LdsReal* red) {
    s = wsum32(s);
    m = wmax32(m);
    if constexpr (WV > 1) {
        if (lane_id() == 0) {
            red[w] = s;
            red[WV + w] = m;
        }
        lds_barrier();
        s = red[0];
        m = red[WV];
#pragma unroll
        for (int i = 1; i < WV; ++i) {
            s += red[i];
            m = fmaxf(m, red[WV + i]);
        }
    }
}
template <int DIM, int B, int WV> FORGE_FI void quant_cols(const float (&z)[Cols<DIM, WV>::NG][8], float k, Gptr<u32> X, Gptr<float> GS, int b, int w) {
    typedef Cols<DIM, WV> C;
    const int lane = lane_id();
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int g = C::group(i, w), s = wsum32i(emit8<B>(X, b, (u32) (g * 256 + lane * 8), z[i], k));
            if (lane == 0) GS[(size_t) g * B + b] = (float) s;
        }
}

struct ResidNorm {
    const float *part, *xs, *post, *pre, *wr, *mix;
    float *res, *xf, *xn, *GS;
    u32* X;
    float eps_post, eps_pre;
};
constexpr int resid_norm_lds(int waves) { return 3 * waves; }

template <bool HALF> FORGE_FI float input_scale(float peak) {
    const float s = act_scale(peak);
    return HALF ? (float) (_Float16) s : s;
}

struct NoPeer {
    template <class Y> FORGE_FI void operator()(Y&, int) const {}
};
struct Alone {
    FORGE_FI float operator()(float top) const { return top; }
};

template <int DIM, int P, int B, int WV, int S, int FAN, bool POST, bool HALF = false, class Peer = NoPeer, Gain GAIN = Gain::Weight>
FORGE_JOB void resid_norm_job(const ResidNorm& a, int b_, int w_, LdsReal* red, const Peer& peer = {}) {
    typedef Cols<DIM, WV> C;
    static_assert(P >= 0 && S >= 1 && FAN >= 1 && B % FAN == 0 && (P > 0 || !POST));
    constexpr int YB = B / FAN;
    const int b = rfl(b_), w = rfl(w_), lane = lane_id();
    const Gptr<float> res = uni_g(a.res) + (size_t) b * S * DIM;
    const Gptr<const float> pre = uni_g(a.pre);
    float z[C::NG][8], y[C::NG][8];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = y[i][j] = 0.f;
    if constexpr (P > 0) {
        const Gptr<const float> part = uni_g(a.part) + (size_t) (b / FAN) * DIM;
        const float FORGE_AS4* wr = (const float FORGE_AS4*) uni(a.wr);
        float f = ((const float FORGE_AS4*) uni(a.xs))[b / FAN];
        if (wr) f *= wr[b];
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) load_parts<P>(part + C::group(i, w) * 256 + lane * 8, (size_t) YB * DIM, f, y[i]);
        peer(y, w);
        if constexpr (POST) {
            const Gptr<const float> post = uni_g(a.post);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < C::NG; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) ss = fmaf(y[i][j], y[i][j], ss);
            const float n = rsqn(fmaf(team_sum<WV>(ss, w, red), 1.f / (float) DIM, a.eps_post));
#pragma unroll
            for (int i = 0; i < C::NG; ++i)
                if (C::on(i, w)) {
                    float g[8];
                    load8(post + C::group(i, w) * 256 + lane * 8, g);
#pragma unroll
                    for (int j = 0; j < 8; ++j) y[i][j] *= gained<GAIN>(n, g[j]);
                }
        }
    }
    float ss = 0.f, am = 0.f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        float keep = 1.f, put = 1.f, take = 1.f;
        if constexpr (S > 1) {
            const float FORGE_AS4* mix = (const float FORGE_AS4*) uni(a.mix) + s * 3;
            keep = mix[0];
            put = mix[1];
            take = mix[2];
        }
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
                const Gptr<float> at = res + (size_t) s * DIM + C::group(i, w) * 256 + lane * 8;
                float x[8];
                load8(at, x);
                if constexpr (P > 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) x[j] = S > 1 ? fmaf(put, y[i][j], keep * x[j]) : x[j] + y[i][j];
                    store8(at, x);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) z[i][j] = S > 1 ? fmaf(take, x[j], z[i][j]) : x[j];
            }
    }
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            float g[8];
            load8(pre + C::group(i, w) * 256 + lane * 8, g);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss = fmaf(z[i][j], z[i][j], ss);
                z[i][j] = gained<GAIN>(z[i][j], g[j]);
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    team_sum_max<WV>(ss, am, w, red + WV);
    const float n = rsqn(fmaf(ss, 1.f / (float) DIM, a.eps_pre)), sc = input_scale<HALF>(am * n);
    quant_cols<DIM, B, WV>(z, n * rcpn(sc), uni_g(a.X), uni_g(a.GS), b, w);
    const Gptr<float> xn = uni_g(a.xn);
    if (w == 0 && lane == 0) xn[b] = sc;
    if (const Gptr<float> xf = uni_g(a.xf))
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) z[i][j] *= n;
                store8(xf + (size_t) b * DIM + C::group(i, w) * 256 + lane * 8, z[i]);
            }
}

struct GluQuant {
    const float *part, *xs;
    float *xn, *GS;
    u32* X;
    float clamp;
};
constexpr int glu_quant_lds(int waves) { return waves; }

template <int HID, int P, int B, int WV, Act A, bool GATED, bool HALF = false, class Meet = Alone>
FORGE_JOB void glu_quant_job(const GluQuant& a, int b_, int w_, LdsReal* red, const Meet& meet = {}) {
    typedef Cols<HID, WV> C;
    constexpr int ROWS = GATED ? 2 * HID : HID;
    const int b = rfl(b_), w = rfl(w_), lane = lane_id();
    const Gptr<const float> part = uni_g(a.part) + (size_t) b * ROWS;
    const float f = ((const float FORGE_AS4*) uni(a.xs))[b];
    const float clamp = a.clamp;
    const bool clamped = A == Act::Relu2 && clamp > 0.f;
    const float inv_clamp = clamped ? rcpn(clamp) : 0.f;
    const auto body = [&](bool is_clamped) __attribute__((always_inline)) {
        const auto run_act = [&](float v) __attribute__((always_inline)) {
            if constexpr (A == Act::Relu2) {
                const float p = fmaxf(v, 0.f);
                if (!is_clamped) return p * p;
                const float t = clamp * (1.f - 2.f * rcpn(1.f + expn(2.f * p * inv_clamp)));
                return t * t;
            } else return act<A>(v, 0.f);
        };
        if constexpr (C::NG > 6) {
            float am = 0.f;
#pragma nounroll
            for (int i = 0; i < C::NG; ++i)
                if (C::on(i, w)) {
                    const Gptr<const float> at = part + C::group(i, w) * 256 + lane * 8;
                    float zv[8];
                    load_parts<P>(at, (size_t) B * ROWS, f, zv);
                    if constexpr (GATED) {
                        float u[8];
                        load_parts<P>(at + HID, (size_t) B * ROWS, f, u);
#pragma unroll
                        for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(run_act(zv[j]) * u[j]));
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(run_act(zv[j])));
                    }
                }
            const float sc = input_scale<HALF>(meet(team_max<WV>(am, w, red))), k = rcpn(sc);
            const Gptr<u32> X = uni_g(a.X);
            const Gptr<float> GS = uni_g(a.GS);
#pragma nounroll
            for (int i = 0; i < C::NG; ++i)
                if (C::on(i, w)) {
                    const Gptr<const float> at = part + C::group(i, w) * 256 + lane * 8;
                    float zv[8];
                    load_parts<P>(at, (size_t) B * ROWS, f, zv);
                    if constexpr (GATED) {
                        float u[8];
                        load_parts<P>(at + HID, (size_t) B * ROWS, f, u);
#pragma unroll
                        for (int j = 0; j < 8; ++j) zv[j] = run_act(zv[j]) * u[j];
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) zv[j] = run_act(zv[j]);
                    }
                    const int g = C::group(i, w), s = wsum32i(emit8<B>(X, b, (u32) (g * 256 + lane * 8), zv, k));
                    if (lane == 0) GS[(size_t) g * B + b] = (float) s;
                }
            const Gptr<float> xn = uni_g(a.xn);
            if (w == 0 && lane == 0) xn[b] = sc;
        } else {
            float z[C::NG][8], am = 0.f;
#pragma unroll
            for (int i = 0; i < C::NG; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
                if (C::on(i, w)) {
                    const Gptr<const float> at = part + C::group(i, w) * 256 + lane * 8;
                    load_parts<P>(at, (size_t) B * ROWS, f, z[i]);
                    if constexpr (GATED) {
                        float u[8];
                        load_parts<P>(at + HID, (size_t) B * ROWS, f, u);
#pragma unroll
                        for (int j = 0; j < 8; ++j) z[i][j] = run_act(z[i][j]) * u[j];
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) z[i][j] = run_act(z[i][j]);
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
                }
            }
            const float sc = input_scale<HALF>(meet(team_max<WV>(am, w, red)));
            quant_cols<HID, B, WV>(z, rcpn(sc), uni_g(a.X), uni_g(a.GS), b, w);
            const Gptr<float> xn = uni_g(a.xn);
            if (w == 0 && lane == 0) xn[b] = sc;
        }
    };
    if constexpr (A == Act::Relu2) {
        if (clamped) body(true);
        else body(false);
    } else body(false);
}

struct StreamMix {
    const float *xf, *part, *xs;
    float *xn, *GS;
    u32* X;
};
constexpr int stream_mix_lds(int waves) { return waves; }

template <int DIM, int S, int P, int B, int WV>
FORGE_JOB void stream_mix_job(const StreamMix& a, int b_, int w_, LdsReal* red) {
    typedef Cols<DIM, WV> C;
    const int b = rfl(b_), w = rfl(w_), lane = lane_id();
    const Gptr<const float> xf = uni_g(a.xf) + (size_t) b * S * DIM, part = uni_g(a.part) + (size_t) b * S * DIM;
    const float f = ((const float FORGE_AS4*) uni(a.xs))[b];
    float z[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
#pragma nounroll
            for (int s = 0; s < S; ++s) {
                const size_t at = (size_t) s * DIM + C::group(i, w) * 256 + lane * 8;
                float x[8], g[8];
                load8(xf + at, x);
                load_parts<P>(part + at, (size_t) B * S * DIM, f, g);
#pragma unroll
                for (int j = 0; j < 8; ++j) z[i][j] = fmaf(x[j] * (1.f / (float) S), sigmn(g[j]), z[i][j]);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    const float sc = act_scale(team_max<WV>(am, w, red));
    quant_cols<DIM, B, WV>(z, rcpn(sc), uni_g(a.X), uni_g(a.GS), b, w);
    const Gptr<float> xn = uni_g(a.xn);
    if (w == 0 && lane == 0) xn[b] = sc;
}

struct Turn {
    float c, s;
};
FORGE_FI Turn rope_turn(u32 pos, u64 inc) {
    const u32 p = pos * (u32) (inc >> 32) + mul_hi(pos, (u32) inc);
    const float f = (float) (int) p * (1.f / 4294967296.f);
    return {__builtin_amdgcn_cosf(f), __builtin_amdgcn_sinf(f)};
}
FORGE_FI void rope_pair(float& x, float& y, Turn t) {
    const float u = fmaf(x, t.c, -(y * t.s));
    y = fmaf(x, t.s, y * t.c);
    x = u;
}
inline void rope_table(u64* inc, int dims, double theta) {
    for (int i = 0; i < dims / 2; ++i) {
        const double turns = pow(theta, -2.0 * i / dims) / 6.283185307179586476925286766559;
        const u64 hi = (u64) (turns * 4294967296.0);
        inc[i] = (hi << 32) | (u64) ((turns * 4294967296.0 - (double) hi) * 4294967296.0);
    }
}

template <int DIM, int P, int B, int WV, int S, int FAN, bool POST>
__global__ void __launch_bounds__(WV * 32) k_resid_norm_plus(const float* part, const float* xs, const float* post, const float* pre, const float* wr, const float* mix,
                                                            float* res, float* xf, float* xn, float* GS, u32* X, float eps_post, float eps_pre) {
    __shared__ float red[resid_norm_lds(WV)];
    resid_norm_job<DIM, P, B, WV, S, FAN, POST, false, NoPeer, Gain::OnePlus>({part, xs, post, pre, wr, mix, res, xf, xn, GS, X, eps_post, eps_pre}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}
template <int DIM, int P, int B, int WV, int S, int FAN, bool POST>
__global__ void __launch_bounds__(WV * 32) k_resid_norm(const float* part, const float* xs, const float* post, const float* pre, const float* wr, const float* mix,
                                                       float* res, float* xf, float* xn, float* GS, u32* X, float eps_post, float eps_pre) {
    __shared__ float red[resid_norm_lds(WV)];
    resid_norm_job<DIM, P, B, WV, S, FAN, POST>({part, xs, post, pre, wr, mix, res, xf, xn, GS, X, eps_post, eps_pre}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}
template <int HID, int P, int B, int WV, Act A, bool GATED>
__global__ void __launch_bounds__(WV * 32)
#ifndef FORGE_LANES
__attribute__((amdgpu_waves_per_eu(16)))
#endif
k_glu_quant(const float* part, const float* xs, float* xn, float* GS, u32* X, float clamp) {
    __shared__ float red[glu_quant_lds(WV)];
    glu_quant_job<HID, P, B, WV, A, GATED>({part, xs, xn, GS, X, clamp}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}
template <int DIM, int S, int P, int B, int WV>
__global__ void __launch_bounds__(WV * 32) k_stream_mix(const float* xf, const float* part, const float* xs, float* xn, float* GS, u32* X) {
    __shared__ float red[stream_mix_lds(WV)];
    stream_mix_job<DIM, S, P, B, WV>({xf, part, xs, xn, GS, X}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}

}  // namespace forge::ops
