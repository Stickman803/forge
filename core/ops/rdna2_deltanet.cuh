#pragma once
#include "rdna2_norms.cuh"

namespace forge::ops {

enum class KeyMap : int { Blocks, Cycle };
constexpr int kTaps = 4, kHistory = kTaps - 1;
constexpr u32 kFromWindow = 64u, kNoLog = ~0u;

template <int VH_, int KH_, int S_, int LOG_, KeyMap MAP_ = KeyMap::Blocks> struct DeltaShape {
    static constexpr int VH = VH_, KH = KH_, S = S_, LOG = LOG_;
    static constexpr KeyMap MAP = MAP_;
    static constexpr int WV = S / 16, CW = WV / 2, PAIRS = S / 2, HP = PAIRS / 2, SHARES = HP / 16, WORDS = PAIRS / 32, ROW = (2 * KH + VH) * S;
    static_assert((S == 64 || S == 128) && VH % KH == 0 && LOG % 2 == 0 && LOG >= 2 && LOG <= 32 && kHistory + LOG <= (int) kFromWindow);
    static constexpr int key_head(int h) { return MAP == KeyMap::Blocks ? h / (VH / KH) : h % KH; }
    static constexpr bool leads(int h) { return MAP == KeyMap::Blocks ? h % (VH / KH) == 0 : h < KH; }
    static constexpr size_t state_words() { return (size_t) VH * S * S; }
    static constexpr size_t half_words() { return (size_t) VH * S * PAIRS; }
    static constexpr size_t past_words() { return (size_t) (kHistory + LOG) * ROW; }
    static constexpr size_t log_key_words() { return (size_t) LOG * KH * PAIRS; }
    static constexpr size_t log_delta_words() { return (size_t) LOG * VH * S; }
};
template <class D> constexpr int delta_row_words() { return 2 * D::PAIRS + 4 * D::CW; }
template <class D> constexpr int delta_lds(int rows) { return rows * delta_row_words<D>() + (D::LOG + rows) * 2 * rows + rows; }
static_assert(delta_lds<DeltaShape<32, 16, 128, 24>>(4) * 4 <= 18 * 1024 && delta_lds<DeltaShape<32, 16, 128, 24>>(8) * 4 <= 18 * 1024 && delta_lds<DeltaShape<32, 16, 128, 24>>(16) * 4 <= 32 * 1024);

struct Delta {
    const float *part, *xs, *zpart, *zxs, *ab, *taps, *dt, *rate, *gamma;
    const u32 *half, *prev, *seen, *anc, *slot;
    float *past, *logd, *logc, *out;
    u32* logk;
    float eps, gain;
};

template <int N> FORGE_FI float lane_sums(float (&v)[N], int lane) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0);
    const auto level = [&](auto bit) __attribute__((always_inline)) {
        constexpr int L = decltype(bit)::value;
        if constexpr (N > L) {
            const bool odd = (lane & L) != 0;
#pragma unroll
            for (int i = 0; i < N; i += 2 * L) {
                const float a = v[i], b = v[i + L];
                v[i] = (odd ? b : a) + xlanef<L>(odd ? a : b);
            }
        } else v[0] += xlanef<L>(v[0]);
    };
    level(std::integral_constant<int, 1>{});
    level(std::integral_constant<int, 2>{});
    level(std::integral_constant<int, 4>{});
    level(std::integral_constant<int, 8>{});
    level(std::integral_constant<int, 16>{});
    return v[0];
}
constexpr int pow2_over(int n) {
    int k = 1;
    while (k < n) k *= 2;
    return k;
}
FORGE_FI int top_bit(u32 m) { return 31 - __builtin_clz(m); }
FORGE_FI float low_half(u32 w) { return (float) __builtin_bit_cast(half2, w).x; }
FORGE_FI float high_half(u32 w) { return (float) __builtin_bit_cast(half2, w).y; }

template <int N> FORGE_FI void share_dots(float& a, u32 k, const u32* s) {
    if constexpr (N < 16) {
        dot2c_share<N>(a, k, s[N]);
        share_dots<N + 1>(a, k, s);
    }
}

template <class D, int B, int P, int ZP, Act GATE>
FORGE_JOB void delta_job(const Delta& a, int h_, int w_, LdsReal* lds) {
    constexpr int S = D::S, CW = D::CW, HP = D::HP, LOG = D::LOG, ROW = D::ROW, L = delta_row_words<D>(), RED = 2 * D::PAIRS, NS = pow2_over(2 * B);
    static_assert(B >= 1 && B <= 16);
    const int h = rfl(h_), w = rfl(w_), lane = lane_id(), half = lane >> 4, col = w * 16 + (lane & 15), kh = D::key_head(h);
    const int qhalf = w / CW, qcol = w % CW * 32 + lane;
    const bool lead = D::leads(h);
    const Gptr<const float> part = uni_g(a.part), taps = uni_g(a.taps);
    const Gptr<float> past = uni_g(a.past);
    const float FORGE_AS4 *xs = (const float FORGE_AS4*) uni(a.xs), *ab = (const float FORGE_AS4*) uni(a.ab), *lc = (const float FORGE_AS4*) uni(a.logc) + h * LOG;
    const u32 FORGE_AS4 *prev = (const u32 FORGE_AS4*) uni(a.prev), *seen = (const u32 FORGE_AS4*) uni(a.seen), *anc = (const u32 FORGE_AS4*) uni(a.anc), *slot = (const u32 FORGE_AS4*) uni(a.slot);
    LdsReal* W = lds + B * L;
    LdsReal* ct_s = W + (LOG + B) * 2 * B;
    LdsWord* bits = (LdsWord*) lds;

    u32 any = 0u;
#pragma unroll
    for (int b = 0; b < B; ++b) any |= seen[b];

    const auto swz = [](int idx) __attribute__((always_inline)) {
        if constexpr (D::PAIRS >= 64) return idx ^ ((idx >> 5) << 4);
        else return idx;
    };
    const auto raw = [&](int b, int ch) __attribute__((always_inline)) {
        float v = part[(size_t) b * ROW + ch];
#pragma unroll
        for (int p = 1; p < P; ++p) v += part[(size_t) (p * B + b) * ROW + ch];
        return v * xs[b];
    };
    const int ch_qk = ((qhalf ? D::KH : 0) + kh) * S + qcol;
    const int ch_v = (2 * D::KH + h) * S + col;
    const f32x4 t_qk = *(Gptr<const f32x4>) (taps + ch_qk * kTaps);
    const float tap_qk[kTaps] = {t_qk.x, t_qk.y, t_qk.z, t_qk.w};
    constexpr int BV = B <= 4 ? 4 : B <= 8 ? 8 : 16;
    typedef float f32xB __attribute__((ext_vector_type(BV)));
    f32xB x_buf{};
#pragma unroll
    for (int b = 0; b < B; ++b) {
        x_buf[b] = raw(b, ch_qk);
        const u32 to = slot[b];
        if (lead && to != kNoLog) past[(size_t) (kHistory + to) * ROW + ch_qk] = x_buf[b];
    }
    const auto conv_from_buf = [&](int b, int ch, const float (&tap)[kTaps]) __attribute__((always_inline)) {
        const u32 pb = prev[b];
        float o[kHistory];
#pragma unroll
        for (int i = 0; i < kHistory; ++i) {
            const u32 from = (pb >> (8 * i)) & 255u;
            if (from >= kFromWindow) o[i] = x_buf[(int) (from - kFromWindow)];
            else o[i] = past[(size_t) from * ROW + ch];
        }
        float y = x_buf[b] * tap[kHistory];
#pragma unroll
        for (int i = 0; i < kHistory; ++i) y = fmaf(o[i], tap[i], y);
        return act<Act::Silu>(y, 0.f);
    };
    f32xB qk{}, val{};
    if constexpr (B <= 4) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            qk[b] = conv_from_buf(b, ch_qk, tap_qk);
            const float ss = wsum32(qk[b] * qk[b]);
            if (lane == 0) lds[b * L + RED + w] = ss;
        }
    } else {
#pragma nounroll
        for (int b = 0; b < B; ++b) {
            const float qv = conv_from_buf(b, ch_qk, tap_qk);
            qk[b] = qv;
            const float ss = wsum32(qv * qv);
            if (lane == 0) lds[b * L + RED + w] = ss;
        }
    }
    if (!half) {
        const f32x4 t_v = *(Gptr<const f32x4>) (taps + ch_v * kTaps);
        const float tap_v[kTaps] = {t_v.x, t_v.y, t_v.z, t_v.w};
#pragma unroll
        for (int b = 0; b < B; ++b) {
            x_buf[b] = raw(b, ch_v);
            const u32 to = slot[b];
            if (to != kNoLog) past[(size_t) (kHistory + to) * ROW + ch_v] = x_buf[b];
        }
        if constexpr (B <= 4) {
#pragma unroll
            for (int b = 0; b < B; ++b) val[b] = conv_from_buf(b, ch_v, tap_v);
        } else {
#pragma nounroll
            for (int b = 0; b < B; ++b) val[b] = conv_from_buf(b, ch_v, tap_v);
        }
    }
    lds_barrier();
    if constexpr (B <= 4) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float ss = lds[b * L + RED + qhalf * CW];
#pragma unroll
            for (int i = 1; i < CW; ++i) ss += lds[b * L + RED + qhalf * CW + i];
            const float v = qk[b] * rsqn(ss + a.eps), o = xlanef<1>(v);
            if (!(lane & 1)) bits[b * L + qhalf * D::PAIRS + swz(qcol >> 1)] = pack_half(v, o);
        }
    } else {
#pragma nounroll
        for (int b = 0; b < B; ++b) {
            float ss = lds[b * L + RED + qhalf * CW];
#pragma unroll
            for (int i = 1; i < CW; ++i) ss += lds[b * L + RED + qhalf * CW + i];
            const float v = qk[b] * rsqn(ss + a.eps), o = xlanef<1>(v);
            if (!(lane & 1)) bits[b * L + qhalf * D::PAIRS + swz(qcol >> 1)] = pack_half(v, o);
        }
    }
    const float FORGE_AS4 *dt = (const float FORGE_AS4*) uni(a.dt), *rate = (const float FORGE_AS4*) uni(a.rate);
    if (w == 0 && lane == 0) {
        float ctt[B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const u32 sb = seen[b], ancb = anc[b];
            float c = sb ? lc[top_bit(sb)] : 0.f;
#pragma unroll
            for (int j = 0; j < b; ++j) c = (ancb >> j) & 1u ? ctt[j] : c;
            ctt[b] = c + softplusn(ab[b * 2 * D::VH + h] + dt[h]) * rate[h];
            ct_s[b] = ctt[b];
        }
    }
    lds_barrier();

    u32 s16[HP];
    const Gptr<const u32> hs = uni_g(a.half) + (size_t) ((h * 2 + half) * S + col) * HP;
#pragma unroll
    for (int i = 0; i < HP; i += 4) {
        const u32x4 t = *(Gptr<const u32x4>) (hs + i);
        s16[i] = t.x;
        s16[i + 1] = t.y;
        s16[i + 2] = t.z;
        s16[i + 3] = t.w;
    }
    const Gptr<const float> ld = uni_g(a.logd);
    float pd[LOG / 2];
    if (any) {
#pragma unroll
        for (int i = 0; i < LOG / 2; ++i) {
            const int s = half + 2 * i;
            pd[i] = 0.f;
            if ((any >> s) & 1u) pd[i] = ld[(size_t) (s * D::VH + h) * S + col];
        }
    }

    const auto key_of = [&](int b, int i) __attribute__((always_inline)) { return (u32) bits[b * L + D::PAIRS + swz(i)]; };
    const auto ask_of = [&](int b, int i) __attribute__((always_inline)) { return (u32) bits[b * L + swz(i)]; };
    const Gptr<const u32> lk = uni_g(a.logk);
    const int row = imin(lane >> 1, B - 1);
    const u32 sees = uni_g(a.seen)[row], after = uni_g(a.anc)[row];
    const float mine = ct_s[row];
#pragma nounroll
    for (int e = (any ? w : LOG + w); e < LOG + B; e += D::WV) {
        const bool old = e < LOG;
        if (old && !((any >> e) & 1u)) {
            if (lane < 2 * B) W[e * 2 * B + lane] = 0.f;
            continue;
        }
        u32 k[D::WORDS];
        float from;
        if (old) {
            from = lc[e];
#pragma unroll
            for (int i = 0; i < D::WORDS; ++i) k[i] = lk[(size_t) (e * D::KH + kh) * D::PAIRS + i * 32 + lane];
        } else {
            from = ct_s[e - LOG];
#pragma unroll
            for (int i = 0; i < D::WORDS; ++i) k[i] = key_of(e - LOG, i * 32 + lane);
        }
        float v[NS];
#pragma unroll
        for (int i = 0; i < NS; ++i) v[i] = 0.f;
#pragma unroll
        for (int b = 0; b < B; ++b)
#pragma unroll
            for (int i = 0; i < D::WORDS; ++i) {
                v[2 * b] = fdot2(k[i], key_of(b, i * 32 + lane), v[2 * b]);
                v[2 * b + 1] = fdot2(k[i], ask_of(b, i * 32 + lane), v[2 * b + 1]);
            }
        const float r = lane_sums<NS>(v, lane);
        const bool on = old ? (sees >> e) & 1u : e - LOG == row || ((after >> (e - LOG)) & 1u);
        if (lane < 2 * B) W[e * 2 * B + lane] = on ? r * expn(mine - from) : 0.f;
    }
    lds_barrier();

    f32xB y{};
    const Gptr<float> to = uni_g(a.logd), c = uni_g(a.logc);
    const Gptr<u32> keys = uni_g(a.logk);
    const auto step_b = [&](int b) __attribute__((always_inline)) {
        float x = 0.f, yb = 0.f;
#pragma unroll
        for (int u = 0; u < D::SHARES; ++u) {
            const int i = half * HP + u * 16 + (lane & 15);
            share_dots<0>(x, key_of(b, i), s16 + u * 16);
            share_dots<0>(yb, ask_of(b, i), s16 + u * 16);
        }
        const float ctb = ct_s[b], fade = expn(ctb);
        x *= fade;
        yb *= fade;
        if (any) {
#pragma unroll
            for (int i = 0; i < LOG / 2; ++i) {
                x = fmaf(W[((half + 2 * i) * B + b) * 2], pd[i], x);
                yb = fmaf(W[((half + 2 * i) * B + b) * 2 + 1], pd[i], yb);
            }
        }
        x += xlanef<16>(x);
        yb += xlanef<16>(yb);
        if constexpr (B <= 4) {
#pragma unroll
            for (int j = 0; j < b; ++j) {
                x = fmaf(W[((LOG + j) * B + b) * 2], val[j], x);
                yb = fmaf(W[((LOG + j) * B + b) * 2 + 1], val[j], yb);
            }
        } else {
#pragma nounroll
            for (int j = 0; j < b; ++j) {
                x = fmaf(W[((LOG + j) * B + b) * 2], val[j], x);
                yb = fmaf(W[((LOG + j) * B + b) * 2 + 1], val[j], yb);
            }
        }
        const float FORGE_AS4* abb = ab + (b * 2 + 1) * D::VH;
#ifndef FORGE_LANES
        asm volatile("" : "+s"(abb));
#endif
        const float db = (val[b] - x) * sigmn(abb[h]);
        val[b] = db;
        yb = fmaf(W[((LOG + b) * B + b) * 2 + 1], db, yb) * a.gain;
        y[b] = yb;
        const u32 FORGE_AS4* slb = slot + b;
#ifndef FORGE_LANES
        asm volatile("" : "+s"(slb));
#endif
        const u32 sl = *slb;
        if (sl != kNoLog) {
            if (!half) to[(size_t) (sl * D::VH + h) * S + col] = db;
            if (qhalf && lead && !(lane & 1)) keys[(size_t) (sl * D::KH + kh) * D::PAIRS + (qcol >> 1)] = key_of(b, qcol >> 1);
            if (w == 0 && lane == 0) c[h * LOG + sl] = ctb;
        }
        float ss = yb * yb;
        ss += xlanef<1>(ss);
        ss += xlanef<2>(ss);
        ss += xlanef<4>(ss);
        ss += xlanef<8>(ss);
        if (lane == 0) lds[b * L + RED + 2 * CW + w] = ss;
    };
    if constexpr (B <= 4) {
#pragma unroll
        for (int b = 0; b < B; ++b) step_b(b);
    } else {
#pragma nounroll
        for (int b = 0; b < B; ++b) step_b(b);
    }
    lds_barrier();
    const Gptr<const float> zpart = uni_g(a.zpart);
    const float FORGE_AS4* zxs = (const float FORGE_AS4*) uni(a.zxs);
    const Gptr<float> out = uni_g(a.out);
    const Gptr<const float> gamma = uni_g(a.gamma);
    if (!half) {
        const float gm = gamma[col];
        const auto emit_out = [&](int b) __attribute__((always_inline)) {
            float z = zpart[(size_t) (b * D::VH + h) * S + col];
#pragma unroll
            for (int p = 1; p < ZP; ++p) z += zpart[(size_t) ((p * B + b) * D::VH + h) * S + col];
            const LdsReal* p = lds + b * L + RED + 2 * CW;
            float ss = p[0] + p[1];
#pragma unroll
            for (int i = 1; i < CW; ++i) ss += p[2 * i] + p[2 * i + 1];
            out[(size_t) (b * D::VH + h) * S + col] = y[b] * rsqn(fmaf(ss, 1.f / (float) S, a.eps)) * gm * act<GATE>(z * zxs[b], 0.f);
        };
        if constexpr (B <= 4) {
#pragma unroll
            for (int b = 0; b < B; ++b) emit_out(b);
        } else {
#pragma nounroll
            for (int b = 0; b < B; ++b) emit_out(b);
        }
    }
}

struct DeltaFold {
    float *state, *past, *logc;
    u32* half;
    const u32* logk;
    const float* logd;
    u32 path, prev;
};
template <class D> FORGE_JOB void delta_fold_job(const DeltaFold& a, int h_, int w_) {
    constexpr int S = D::S, LOG = D::LOG, ROW = D::ROW;
    const int h = rfl(h_), w = rfl(w_), lane = lane_id(), col = w * 32 + lane, kh = D::key_head(h);
    const u32 path = (u32) rfl((int) a.path), prev = (u32) rfl((int) a.prev);
    if (path == 0u) return;
    const Gptr<const float> c = uni_g(a.logc) + h * LOG;
    float held[LOG];
#pragma unroll
    for (int s = 0; s < LOG; ++s) held[s] = c[s];
    float end = held[0];
#pragma unroll
    for (int s = 1; s < LOG; ++s) end = s == top_bit(path) ? held[s] : end;
    typedef float f32x32 __attribute__((ext_vector_type(32)));
    f32x32 d{};
#pragma unroll
    for (int s = 0; s < LOG; ++s)
        if ((path >> s) & 1u) d[s] = uni_g(a.logd)[(size_t) (s * D::VH + h) * S + col] * expn(end - held[s]);
    const float fade = expn(end);
    const Gptr<float> st = uni_g(a.state) + (size_t) (h * S + col) * S;
    const u32 FORGE_AS4* lk = (const u32 FORGE_AS4*) uni(a.logk) + kh * D::PAIRS;
    f32x4 o_cur = *(Gptr<const f32x4>) st;
#pragma nounroll
    for (int i = 0; i < S; i += 4) {
        f32x4 o_nxt{};
        if (i + 4 < S) o_nxt = *(Gptr<const f32x4>) (st + i + 4);
        float n[4] = {o_cur.x * fade, o_cur.y * fade, o_cur.z * fade, o_cur.w * fade};
#pragma nounroll
        for (u32 left = path; left; left &= left - 1u) {
            const int s = __builtin_ctz(left);
            const u32 FORGE_AS4* k = lk + s * D::KH * D::PAIRS + i / 2;
            const u32 k0 = k[0], k1 = k[1];
            const float ds = d[s];
            n[0] = fmaf(low_half(k0), ds, n[0]);
            n[1] = fmaf(high_half(k0), ds, n[1]);
            n[2] = fmaf(low_half(k1), ds, n[2]);
            n[3] = fmaf(high_half(k1), ds, n[3]);
        }
        *(Gptr<f32x4>) (st + i) = f32x4{n[0], n[1], n[2], n[3]};
        const Gptr<u32> hs = uni_g(a.half) + (size_t) ((h * 2 + i / (S / 2)) * S + col) * D::HP + i % (S / 2) / 2;
        const auto cap = [](float v) __attribute__((always_inline)) { return fminf(fmaxf(v, -65504.f), 65504.f); };
        hs[0] = pack_half(cap(n[0]), cap(n[1]));
        hs[1] = pack_half(cap(n[2]), cap(n[3]));
        o_cur = o_nxt;
    }
    const Gptr<float> past = uni_g(a.past);
    const auto move = [&](int ch) __attribute__((always_inline)) {
        float v[kHistory];
#pragma unroll
        for (int i = 0; i < kHistory; ++i) v[i] = past[(size_t) ((prev >> (8 * i)) & 255u) * ROW + ch];
#pragma unroll
        for (int i = 0; i < kHistory; ++i) past[(size_t) i * ROW + ch] = v[i];
    };
    move((2 * D::KH + h) * S + col);
    if (D::leads(h)) {
        move(kh * S + col);
        move((D::KH + kh) * S + col);
    }
}
template <class D> FORGE_JOB void delta_rebase_job(const DeltaFold& a, int h_) {
    const int h = rfl(h_), lane = lane_id();
    const u32 path = (u32) rfl((int) a.path);
    if (path == 0u) return;
    const Gptr<float> c = uni_g(a.logc) + h * D::LOG;
    const float mine = c[imin(lane, D::LOG - 1)], end = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, mine), top_bit(path)));
    if (lane < D::LOG) c[lane] = mine - end;
}

template <class D, int B, int P, int ZP, Act GATE>
__global__ void __launch_bounds__(D::WV * 32) k_delta(const float* part, const float* xs, const float* zpart, const float* zxs, const float* ab, const float* taps, const float* dt,
                                                     const float* rate, const float* gamma, const u32* half, const u32* prev, const u32* seen, const u32* anc,
                                                     const u32* slot, float* past, float* logd, float* logc, float* out, u32* logk, float eps, float gain) {
    __shared__ float lds[delta_lds<D>(B)];
    delta_job<D, B, P, ZP, GATE>({part, xs, zpart, zxs, ab, taps, dt, rate, gamma, half, prev, seen, anc, slot, past, logd, logc, out, logk, eps, gain}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) lds);
}
template <class D>
__global__ void __launch_bounds__(D::S) k_delta_fold(float* state, float* past, float* logc, u32* half, const u32* logk, const float* logd, u32 path, u32 prev) {
    delta_fold_job<D>({state, past, logc, half, logk, logd, path, prev}, (int) blockIdx.x, (int) (threadIdx.x >> 5));
}

template <class D> constexpr int delta_fold_coal_jobs() { return D::VH * (D::S / 16); }

template <class D> FORGE_JOB void delta_fold_coal_job(const DeltaFold& a, int wg_, int w_) {
    constexpr int S = D::S, LOG = D::LOG, ROW = D::ROW;
    constexpr int WGS_PER_HEAD = S / 16;
    constexpr int LPR = S / 4;
    constexpr int PASSES = 2 / (32 / LPR);
    static_assert((S == 64 || S == 128) && (PASSES == 1 || PASSES == 2));
    const u32 path = (u32) rfl((int) a.path), prev = (u32) rfl((int) a.prev);
    if (path == 0u) return;
    const int wg = rfl(wg_), w = rfl(w_), lane = lane_id();
    const int h = rfl(wg / WGS_PER_HEAD), col_blk = rfl(wg % WGS_PER_HEAD);
    const int kh = D::key_head(h);
    const int i = (lane & (LPR - 1)) * 4;
    const int r_off = (LPR == 32) ? 0 : (lane >> 4);
    const int col0 = col_blk * 16 + w * 2 + r_off;
    const Gptr<const float> c = uni_g(a.logc) + h * LOG;
    const float end = c[top_bit(path)];
    const float fade = expn(end);
    const Gptr<float> st_base = uni_g(a.state) + (size_t) (h * S + col0) * S;
    const Gptr<const float> ld = uni_g(a.logd);
    const Gptr<const u32> lk = uni_g(a.logk);
    float n[PASSES][4];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const f32x4 o = *(Gptr<const f32x4>) (st_base + (size_t) p * S + i);
        n[p][0] = o.x * fade;
        n[p][1] = o.y * fade;
        n[p][2] = o.z * fade;
        n[p][3] = o.w * fade;
    }
#pragma nounroll
    for (u32 left = path; left; left &= left - 1u) {
        const int s = __builtin_ctz(left);
        const float ef = expn(end - c[s]);
        const Gptr<const u32> kp = lk + (size_t) (s * D::KH + kh) * D::PAIRS + (i >> 1);
        const u32 k0 = kp[0], k1 = kp[1];
        const float k0l = low_half(k0), k0h = high_half(k0), k1l = low_half(k1), k1h = high_half(k1);
        const size_t db = (size_t) (s * D::VH + h) * S + col0;
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const float ds = ld[db + p] * ef;
            n[p][0] = fmaf(k0l, ds, n[p][0]);
            n[p][1] = fmaf(k0h, ds, n[p][1]);
            n[p][2] = fmaf(k1l, ds, n[p][2]);
            n[p][3] = fmaf(k1h, ds, n[p][3]);
        }
    }
    const int hi_half = i >= (S / 2) ? 1 : 0;
    const int sub = (i % (S / 2)) >> 1;
    const Gptr<u32> hs_base = uni_g(a.half) + (size_t) ((h * 2 + hi_half) * S + col0) * D::HP + sub;
    const auto cap = [](float v) __attribute__((always_inline)) { return fminf(fmaxf(v, -65504.f), 65504.f); };
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        *(Gptr<f32x4>) (st_base + (size_t) p * S + i) = f32x4{n[p][0], n[p][1], n[p][2], n[p][3]};
        *(Gptr<u32x2>) (hs_base + (size_t) p * D::HP) = u32x2{pack_half(cap(n[p][0]), cap(n[p][1])), pack_half(cap(n[p][2]), cap(n[p][3]))};
    }
    const Gptr<float> past = uni_g(a.past);
    if (lane < 2) {
        const int col = col_blk * 16 + w * 2 + lane;
        const auto move = [&](int ch) __attribute__((always_inline)) {
            float v[kHistory];
#pragma unroll
            for (int t = 0; t < kHistory; ++t) v[t] = past[(size_t) ((prev >> (8 * t)) & 255u) * ROW + ch];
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

template <class D>
__global__ void __launch_bounds__(256) k_delta_fold_coal(float* state, float* past, float* logc, u32* half, const u32* logk, const float* logd, u32 path, u32 prev) {
    delta_fold_coal_job<D>({state, past, logc, half, logk, logd, path, prev}, (int) blockIdx.x, (int) (threadIdx.x >> 5));
}
template <class D> __global__ void __launch_bounds__(32) k_delta_rebase(float* logc, u32 path) {
    delta_rebase_job<D>({nullptr, nullptr, logc, nullptr, nullptr, nullptr, path, 0u}, (int) blockIdx.x);
}

}  // namespace forge::ops
