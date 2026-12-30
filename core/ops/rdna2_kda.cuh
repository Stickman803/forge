#pragma once
#include "rdna2_deltanet.cuh"

namespace forge::ops {

enum class Decay : int { Softplus, Bounded };

template <int VH_, int KH_, int K_, int V_, int LOG_, Decay DECAY_ = Decay::Softplus> struct KdaShape {
    static constexpr int VH = VH_, KH = KH_, K = K_, V = V_, LOG = LOG_;
    static constexpr Decay DECAY = DECAY_;
    static constexpr int WV = V / 16, CW = K / 32, PAIRS = K / 2, HP = PAIRS / 2, SHARES = HP / 16, WORDS = PAIRS / 32, ROW = 2 * KH * K + VH * V;
    static constexpr int VEC = K / 128, VVEC = V / 128, BLOCKS = V / 128;
    static_assert(K % 128 == 0 && V % 128 == 0 && 2 * CW <= WV && WV <= 32 && VH % KH == 0 && LOG >= 2 && LOG % 2 == 0 && LOG <= 32 && kHistory + LOG <= (int) kFromWindow);
    static constexpr int key_head(int h) { return h / (VH / KH); }
    static constexpr bool leads(int h) { return h % (VH / KH) == 0; }
    static constexpr size_t state_words() { return (size_t) VH * V * K; }
    static constexpr size_t half_words() { return (size_t) VH * V * PAIRS; }
    static constexpr size_t past_words() { return (size_t) (kHistory + LOG) * ROW; }
    static constexpr size_t log_key_words() { return (size_t) LOG * KH * PAIRS; }
    static constexpr size_t log_delta_words() { return (size_t) LOG * VH * V; }
    static constexpr size_t log_decay_words() { return (size_t) LOG * VH * K; }
};
template <class D> constexpr int kda_row_words() { return 4 * D::PAIRS + D::K + 2 * D::CW + D::WV; }
template <class D> constexpr int kda_lds(int rows) { return rows * kda_row_words<D>() + (D::LOG + rows) * 2 * rows; }

typedef KdaShape<32, 32, 128, 128, 24> KimiKda;
static_assert(KimiKda::ROW == 12288 && KimiKda::state_words() * 4 == 2097152 && KimiKda::half_words() * 4 == 1048576);
static_assert(kda_lds<KimiKda>(16) * 4 <= 32 * 1024);

template <int B, class Fn> FORGE_FI void each_row(Fn&& fn) {
    if constexpr (B <= 4) {
#pragma unroll
        for (int b = 0; b < B; ++b) fn(b);
    } else {
#pragma nounroll
        for (int b = 0; b < B; ++b) fn(b);
    }
}
template <Decay A> FORGE_FI float decay_log(float f, float rate, float bound) {
    if constexpr (A == Decay::Softplus) return softplusn(f) * rate;
    else return bound * sigmn(f * rate);
}
FORGE_FI float capped(float v) { return fminf(fmaxf(v, -65504.f), 65504.f); }

struct Kda {
    const float *part, *fpart, *zpart, *scale, *beta, *taps, *dt, *rate, *gamma;
    const u32 *half, *links;
    float *past, *logd, *logc, *out;
    u32* logk;
    float eps_key, eps_out, gain, bound;
};

template <class D, int B, int P, int FP, int ZP>
FORGE_JOB void kda_job(const Kda& a, int h_, int w_, LdsReal* lds) {
    constexpr int K = D::K, V = D::V, CW = D::CW, HP = D::HP, LOG = D::LOG, ROW = D::ROW, PAIRS = D::PAIRS, WV = D::WV, L = kda_row_words<D>(), NS = pow2_over(2 * B);
    constexpr int ASK = 0, KEY = PAIRS, FASK = 2 * PAIRS, FKEY = 3 * PAIRS, SUM = 4 * PAIRS, RED = SUM + K, ORED = RED + 2 * CW;
    static_assert(B >= 1 && B <= 16);
    const int h = rfl(h_), w = rfl(w_), lane = lane_id(), half = lane >> 4, col = w * 16 + (lane & 15), kh = D::key_head(h);
    const bool lead = D::leads(h), keyed = w < 2 * CW;
    const int side = w / CW, ch = w % CW * 32 + lane;
    const Gptr<const float> part = uni_g(a.part), taps = uni_g(a.taps), fpart = uni_g(a.fpart);
    const Gptr<float> past = uni_g(a.past);
    const Gptr<u32> keys = uni_g(a.logk);
    const float FORGE_AS4 *xs = (const float FORGE_AS4*) uni(a.scale), *beta = (const float FORGE_AS4*) uni(a.beta);
    const u32 FORGE_AS4 *prev = (const u32 FORGE_AS4*) uni(a.links), *seen = prev + B, *anc = prev + 2 * B, *slot = prev + 3 * B;
    LdsReal* W = lds + B * L;
    LdsWord* bits = (LdsWord*) lds;

    u32 any = 0u;
#pragma unroll
    for (int b = 0; b < B; ++b) any |= seen[b];

    const auto swz = [](int idx) __attribute__((always_inline)) { return idx ^ ((idx >> 5) << 4); };
    const auto raw = [&](int b, int c) __attribute__((always_inline)) {
        float v = part[(size_t) b * ROW + c];
#pragma unroll
        for (int p = 1; p < P; ++p) v += part[(size_t) (p * B + b) * ROW + c];
        return v * xs[b];
    };
    constexpr int BV = B <= 4 ? 4 : B <= 8 ? 8 : 16;
    typedef float f32xB __attribute__((ext_vector_type(BV)));
    f32xB x_buf{}, val{};
    const auto take = [&](int c, bool mine) __attribute__((always_inline)) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            x_buf[b] = raw(b, c);
            const u32 to = slot[b];
            if (mine && to != kNoLog) past[(size_t) (kHistory + to) * ROW + c] = x_buf[b];
        }
    };
    const auto conv = [&](int b, int c, f32x4 tap) __attribute__((always_inline)) {
        const u32 pb = prev[b];
        float o[kHistory];
#pragma unroll
        for (int i = 0; i < kHistory; ++i) {
            const u32 from = (pb >> (8 * i)) & 255u;
            if (from >= kFromWindow) o[i] = x_buf[(int) (from - kFromWindow)];
            else o[i] = past[(size_t) from * ROW + c];
        }
        return act<Act::Silu>(fmaf(o[0], tap.x, fmaf(o[1], tap.y, fmaf(o[2], tap.z, x_buf[b] * tap.w))), 0.f);
    };
    f32xB qk{};
    if (keyed) {
        const int c = ((side ? D::KH : 0) + kh) * K + ch;
        take(c, lead);
        const f32x4 tap = *(Gptr<const f32x4>) (taps + c * kTaps);
        each_row<B>([&](int b) __attribute__((always_inline)) {
            const float v = conv(b, c, tap), ss = wsum32(v * v);
            qk[b] = v;
            if (lane == 0) lds[b * L + RED + w] = ss;
        });
    }
    if (w < CW) {
        const float FORGE_AS4* rate = (const float FORGE_AS4*) uni(a.rate);
        const float dt = uni_g(a.dt)[h * K + ch];
        const Gptr<float> lc = uni_g(a.logc);
        each_row<B>([&](int b) __attribute__((always_inline)) {
            float f = fpart[(size_t) (b * D::VH + h) * K + ch];
#pragma unroll
            for (int p = 1; p < FP; ++p) f += fpart[(size_t) ((p * B + b) * D::VH + h) * K + ch];
            const u32 inside = anc[b], old = seen[b];
            float from = 0.f;
            if (inside) from = lds[top_bit(inside) * L + SUM + ch];
            else if (old) from = lc[(size_t) (top_bit(old) * D::VH + h) * K + ch];
            const float c = from + decay_log<D::DECAY>(f * xs[B + b] + dt, rate[h], a.bound);
            lds[b * L + SUM + ch] = c;
            const u32 to = slot[b];
            if (to != kNoLog) lc[(size_t) (to * D::VH + h) * K + ch] = c;
        });
    }
    if (!half) {
        const int c = 2 * D::KH * K + h * V + col;
        take(c, true);
        const f32x4 tap = *(Gptr<const f32x4>) (taps + c * kTaps);
        each_row<B>([&](int b) __attribute__((always_inline)) { val[b] = conv(b, c, tap); });
    }
    lds_barrier();
    if (keyed) {
        each_row<B>([&](int b) __attribute__((always_inline)) {
            float ss = lds[b * L + RED + side * CW];
#pragma unroll
            for (int i = 1; i < CW; ++i) ss += lds[b * L + RED + side * CW + i];
            const float v = qk[b] * rsqn(ss + a.eps_key), o = xlanef<1>(v), f = v * expn(lds[b * L + SUM + ch]), g = xlanef<1>(f);
            if (!(lane & 1)) {
                const int at = b * L + side * PAIRS + swz(ch >> 1);
                const u32 kv = pack_half(v, o);
                bits[at + ASK] = kv;
                bits[at + FASK] = pack_half(f, g);
                const u32 to = slot[b];
                if (side && lead && to != kNoLog) keys[(size_t) (to * D::KH + kh) * PAIRS + (ch >> 1)] = kv;
            }
        });
    }
    lds_barrier();

    const auto pair_at = [&](int b, int which, int i) __attribute__((always_inline)) { return (u32) bits[b * L + which + swz(i)]; };
    const Gptr<const u32> lk = keys;
    const Gptr<const float> lc = uni_g(a.logc);
    const int row = imin(lane >> 1, B - 1);
    const u32 sees = uni_g(a.links)[B + row], after = uni_g(a.links)[2 * B + row];
#pragma nounroll
    for (int e = (any ? w : LOG + w); e < LOG + B; e += WV) {
        const bool old = e < LOG;
        if (old && !((any >> e) & 1u)) {
            if (lane < 2 * B) W[e * 2 * B + lane] = 0.f;
            continue;
        }
        u32 k[D::WORDS];
        f32x2 from[D::WORDS];
#pragma unroll
        for (int i = 0; i < D::WORDS; ++i) {
            const int at = i * 32 + lane;
            if (old) {
                k[i] = lk[(size_t) (e * D::KH + kh) * PAIRS + at];
                from[i] = *(Gptr<const f32x2>) (lc + (size_t) (e * D::VH + h) * K + 2 * at);
            } else {
                k[i] = pair_at(e - LOG, KEY, at);
                from[i] = f32x2{lds[(e - LOG) * L + SUM + 2 * at], lds[(e - LOG) * L + SUM + 2 * at + 1]};
            }
        }
        float v[NS];
#pragma unroll
        for (int i = 0; i < NS; ++i) v[i] = 0.f;
#pragma unroll
        for (int b = 0; b < B; ++b)
#pragma unroll
            for (int i = 0; i < D::WORDS; ++i) {
                const int at = i * 32 + lane;
                const float x = low_half(k[i]) * expn(lds[b * L + SUM + 2 * at] - from[i].x), y = high_half(k[i]) * expn(lds[b * L + SUM + 2 * at + 1] - from[i].y);
                const u32 kb = pair_at(b, KEY, at), qb = pair_at(b, ASK, at);
                v[2 * b] = fmaf(y, high_half(kb), fmaf(x, low_half(kb), v[2 * b]));
                v[2 * b + 1] = fmaf(y, high_half(qb), fmaf(x, low_half(qb), v[2 * b + 1]));
            }
        const float r = lane_sums<NS>(v, lane);
        const bool on = old ? (sees >> e) & 1u : e - LOG == row || ((after >> (e - LOG)) & 1u);
        if (lane < 2 * B) W[e * 2 * B + lane] = on ? r : 0.f;
    }
    lds_barrier();

    u32 s16[HP];
    const Gptr<const u32> hs = uni_g(a.half) + (size_t) ((h * 2 + half) * V + col) * HP;
#pragma unroll
    for (int i = 0; i < HP; i += 4) {
        const u32x4 t = *(Gptr<const u32x4>) (hs + i);
        s16[i] = t.x;
        s16[i + 1] = t.y;
        s16[i + 2] = t.z;
        s16[i + 3] = t.w;
    }
    float pd[LOG / 2];
#pragma unroll
    for (int i = 0; i < LOG / 2; ++i) pd[i] = 0.f;
    if (any) {
        const Gptr<const float> ld = uni_g(a.logd);
#pragma unroll
        for (int i = 0; i < LOG / 2; ++i) {
            const int s = half + 2 * i;
            if ((any >> s) & 1u) pd[i] = ld[(size_t) (s * D::VH + h) * V + col];
        }
    }
    f32xB y{};
    const Gptr<float> to = uni_g(a.logd);
    each_row<B>([&](int b) __attribute__((always_inline)) {
        float x = 0.f, yb = 0.f;
#pragma unroll
        for (int u = 0; u < D::SHARES; ++u) {
            const int i = half * HP + u * 16 + (lane & 15);
            share_dots<0>(x, pair_at(b, FKEY, i), s16 + u * 16);
            share_dots<0>(yb, pair_at(b, FASK, i), s16 + u * 16);
        }
        if (any) {
#pragma unroll
            for (int i = 0; i < LOG / 2; ++i) {
                x = fmaf(W[((half + 2 * i) * B + b) * 2], pd[i], x);
                yb = fmaf(W[((half + 2 * i) * B + b) * 2 + 1], pd[i], yb);
            }
        }
        x += xlanef<16>(x);
        yb += xlanef<16>(yb);
        const auto inner = [&](int j) __attribute__((always_inline)) {
            x = fmaf(W[((LOG + j) * B + b) * 2], val[j], x);
            yb = fmaf(W[((LOG + j) * B + b) * 2 + 1], val[j], yb);
        };
        if constexpr (B <= 4) {
#pragma unroll
            for (int j = 0; j < b; ++j) inner(j);
        } else {
#pragma nounroll
            for (int j = 0; j < b; ++j) inner(j);
        }
        const float FORGE_AS4* bb = beta + b * D::VH;
        const u32 FORGE_AS4* sb = slot + b;
#ifndef FORGE_LANES
        asm volatile("" : "+s"(bb));
        asm volatile("" : "+s"(sb));
#endif
        const float db = (val[b] - x) * sigmn(bb[h]);
        val[b] = db;
        yb = fmaf(W[((LOG + b) * B + b) * 2 + 1], db, yb) * a.gain;
        y[b] = yb;
        const u32 sl = *sb;
        if (sl != kNoLog && !half) to[(size_t) (sl * D::VH + h) * V + col] = db;
        float ss = yb * yb;
        ss += xlanef<1>(ss);
        ss += xlanef<2>(ss);
        ss += xlanef<4>(ss);
        ss += xlanef<8>(ss);
        if (lane == 0) lds[b * L + ORED + w] = ss;
    });
    lds_barrier();
    const Gptr<const float> zpart = uni_g(a.zpart), gamma = uni_g(a.gamma);
    const Gptr<float> out = uni_g(a.out);
    if (!half) {
        const float gm = gamma[col];
        each_row<B>([&](int b) __attribute__((always_inline)) {
            float z = zpart[(size_t) (b * D::VH + h) * V + col];
#pragma unroll
            for (int p = 1; p < ZP; ++p) z += zpart[(size_t) ((p * B + b) * D::VH + h) * V + col];
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < WV; ++i) ss += lds[b * L + ORED + i];
            out[(size_t) (b * D::VH + h) * V + col] = y[b] * rsqn(fmaf(ss, 1.f / (float) V, a.eps_out)) * gm * sigmn(z * xs[2 * B + b]);
        });
    }
}

struct KdaFold {
    float *state, *past, *logc;
    u32* half;
    const u32* logk;
    const float* logd;
    u32 path, prev;
};
template <class D> constexpr int kda_fold_jobs() { return D::VH * (D::V / 16); }
template <class D> FORGE_FI size_t kda_half_at(int h, int col, int c) { return (size_t) ((h * 2 + (c >= D::K / 2 ? 1 : 0)) * D::V + col) * D::HP + (c % (D::K / 2) >> 1); }

template <class D> FORGE_JOB void kda_fold_job(const KdaFold& a, int job_, int w_) {
    constexpr int K = D::K, V = D::V, ROW = D::ROW, N = D::VEC;
    const u32 path = (u32) rfl((int) a.path), prev = (u32) rfl((int) a.prev);
    if (path == 0u) return;
    const int job = rfl(job_), w = rfl(w_), lane = lane_id(), h = rfl(job / (V / 16)), kh = D::key_head(h), col0 = rfl(job % (V / 16)) * 16 + w * 2, c0 = lane * 4 * N;
    const Gptr<float> st = uni_g(a.state) + (size_t) (h * V + col0) * K + c0;
    const Gptr<const float> ld = uni_g(a.logd) + h * V + col0, lc = uni_g(a.logc) + (size_t) h * K + c0;
    const Gptr<const u32> lk = uni_g(a.logk) + (size_t) kh * D::PAIRS + (c0 >> 1);
    f32x4 end[N], n[2][N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        end[i] = *(Gptr<const f32x4>) (lc + (size_t) top_bit(path) * D::VH * K + 4 * i);
        const f32x4 fade = {expn(end[i].x), expn(end[i].y), expn(end[i].z), expn(end[i].w)};
#pragma unroll
        for (int p = 0; p < 2; ++p) n[p][i] = *(Gptr<const f32x4>) (st + p * K + 4 * i) * fade;
    }
#pragma nounroll
    for (u32 left = path; left; left &= left - 1u) {
        const int s = __builtin_ctz(left);
        const f32x2 d = *(Gptr<const f32x2>) (ld + (size_t) s * D::VH * V);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const f32x4 from = end[i] - *(Gptr<const f32x4>) (lc + (size_t) s * D::VH * K + 4 * i);
            const u32x2 kp = *(Gptr<const u32x2>) (lk + (size_t) s * D::KH * D::PAIRS + 2 * i);
            const f32x4 k = {low_half(kp.x) * expn(from.x), high_half(kp.x) * expn(from.y), low_half(kp.y) * expn(from.z), high_half(kp.y) * expn(from.w)};
            n[0][i] += k * d.x;
            n[1][i] += k * d.y;
        }
    }
    const Gptr<u32> hs = uni_g(a.half);
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const f32x4 v = n[p][i];
            *(Gptr<f32x4>) (st + p * K + 4 * i) = v;
            *(Gptr<u32x2>) (hs + kda_half_at<D>(h, col0 + p, c0 + 4 * i)) = u32x2{pack_half(capped(v.x), capped(v.y)), pack_half(capped(v.z), capped(v.w))};
        }
    const Gptr<float> past = uni_g(a.past);
    if (lane < 2) {
        const int col = col0 + lane;
        const auto move = [&](int c) __attribute__((always_inline)) {
            float v[kHistory];
#pragma unroll
            for (int t = 0; t < kHistory; ++t) v[t] = past[(size_t) ((prev >> (8 * t)) & 255u) * ROW + c];
#pragma unroll
            for (int t = 0; t < kHistory; ++t) past[(size_t) t * ROW + c] = v[t];
        };
        move(2 * D::KH * K + h * V + col);
        if (D::leads(h) && col < K) {
            move(kh * K + col);
            move((D::KH + kh) * K + col);
        }
    }
}
template <class D> FORGE_JOB void kda_rebase_job(float* logc, u32 path_, int h_, int w_) {
    const u32 path = (u32) rfl((int) path_);
    if (path == 0u) return;
    const int h = rfl(h_), at = rfl(w_) * 32 + lane_id();
    const Gptr<float> c = uni_g(logc) + (size_t) h * D::K + at;
    const float end = c[(size_t) top_bit(path) * D::VH * D::K];
#pragma nounroll
    for (int s = 0; s < D::LOG; ++s) c[(size_t) s * D::VH * D::K] -= end;
}

struct KdaPrep {
    const float *part, *fpart, *scale, *beta, *taps, *dt, *rate;
    float *past, *ask, *key, *fade, *val, *meta;
    int rows;
    float eps_key, gain, bound;
};
template <class D, int P, int FP> FORGE_JOB void kda_prep_job(const KdaPrep& a, int h_, int w_, int waves) {
    constexpr int K = D::K, V = D::V, ROW = D::ROW, N = D::VEC, M = D::VVEC, C = 2 * N + M;
    constexpr bool HELD = C <= 4;
    const int h = rfl(h_), w = rfl(w_), T = rfl(a.rows), kh = D::key_head(h);
    const u32 lane = lane_id();
    const bool lead = D::leads(h);
    const Gptr<const float> part = uni_g(a.part), fpart = uni_g(a.fpart), taps = uni_g(a.taps), dtp = uni_g(a.dt) + h * K;
    const Gptr<float> past = uni_g(a.past), meta = uni_g(a.meta), ask = uni_g(a.ask) + kh * K, key = uni_g(a.key) + kh * K, fade = uni_g(a.fade) + h * K, val = uni_g(a.val) + h * V;
    const float FORGE_AS4 *xs = (const float FORGE_AS4*) uni(a.scale), *beta = (const float FORGE_AS4*) uni(a.beta), *rate = (const float FORGE_AS4*) uni(a.rate);
    const auto get = [&](Gptr<const float> p) __attribute__((always_inline)) { return *((Gptr<const f32x4>) p + lane); };
    const auto put = [&](Gptr<float> p, f32x4 v) __attribute__((always_inline)) { *((Gptr<f32x4>) p + lane) = v; };
    const auto base = [&](int i) __attribute__((always_inline)) { return i < N ? kh * K + i * 128 : i < 2 * N ? (D::KH + kh) * K + (i - N) * 128 : 2 * D::KH * K + h * V + (i - 2 * N) * 128; };
    const auto tap_of = [&](int i, int j) __attribute__((always_inline)) { return *((Gptr<const f32x4>) (taps + base(i) * kTaps) + (4u * lane + (u32) j)); };
    f32x4 tap[HELD ? C : 1][4], dt[N];
#pragma unroll
    for (int i = 0; i < C; ++i)
#pragma unroll
        for (int j = 0; HELD && j < 4; ++j) tap[HELD ? i : 0][j] = tap_of(i, j);
#pragma unroll
    for (int i = 0; i < N; ++i) dt[i] = get(dtp + i * 128);
    const auto raw = [&](int t, int c) __attribute__((always_inline)) {
        f32x4 v;
        if (t < 0) v = get(past + (size_t) (kHistory + t) * ROW + c);
        else {
            v = get(part + (size_t) t * ROW + c);
#pragma unroll
            for (int p = 1; p < P; ++p) v += get(part + (size_t) (p * T + t) * ROW + c);
            v *= xs[t];
        }
        return v;
    };
#pragma nounroll
    for (int t = w; t < T; t += waves) {
        const auto conv = [&](int i) __attribute__((always_inline)) {
            f32x4 y;
            const f32x4 r0 = raw(t - 3, base(i)), r1 = raw(t - 2, base(i)), r2 = raw(t - 1, base(i)), r3 = raw(t, base(i));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const f32x4 g = HELD ? tap[HELD ? i : 0][j] : tap_of(i, j);
                y[j] = act<Act::Silu>(fmaf(r0[j], g.x, fmaf(r1[j], g.y, fmaf(r2[j], g.z, r3[j] * g.w))), 0.f);
            }
            return y;
        };
        if constexpr (M == 1) put(val + (size_t) t * D::VH * V, conv(2 * N));
        else
#pragma nounroll
            for (int i = 0; i < M; ++i) put(val + (size_t) t * D::VH * V + i * 128, conv(2 * N + i));
        f32x4 y[2 * N];
#pragma unroll
        for (int i = 0; i < 2 * N; ++i) {
            if constexpr (!HELD) FORGE_PIN();
            y[i] = conv(i);
        }
        float qq = 0.f, kk = 0.f, qk = 0.f;
#pragma unroll
        for (int i = 0; i < N; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qq = fmaf(y[i][j], y[i][j], qq);
                kk = fmaf(y[N + i][j], y[N + i][j], kk);
                qk = fmaf(y[i][j], y[N + i][j], qk);
            }
        const float qn = rsqn(wsum32(qq) + a.eps_key) * a.gain, kn = rsqn(wsum32(kk) + a.eps_key), both = wsum32(qk) * qn * kn;
        const float FORGE_AS4* bt = beta + t * D::VH;
        const float open = sigmn(bt[h]);
        const Gptr<float> mt = meta + (size_t) (t * D::VH + h) * 2;
        if (lane == 0) mt[0] = open;
        if (lead && lane < (u32) (D::VH / D::KH)) mt[2 * lane + 1] = both;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            if (lead) {
                put(ask + (size_t) t * D::KH * K + i * 128, y[i] * qn);
                put(key + (size_t) t * D::KH * K + i * 128, y[N + i] * kn);
            }
            f32x4 f = get(fpart + (size_t) (t * D::VH + h) * K + i * 128);
#pragma unroll
            for (int p = 1; p < FP; ++p) f += get(fpart + (size_t) ((p * T + t) * D::VH + h) * K + i * 128);
            f = f * xs[T + t] + dt[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = expn(decay_log<D::DECAY>(f[j], rate[h], a.bound));
            put(fade + (size_t) t * D::VH * K + i * 128, f);
        }
    }
    lds_barrier();
    if (w == 0) {
#pragma nounroll
        for (int i = 0; i < C; ++i) {
            const int c = base(i);
            const f32x4 r0 = raw(T - 3, c), r1 = raw(T - 2, c), r2 = raw(T - 1, c);
            if (i >= 2 * N || lead) {
                put(past + c, r0);
                put(past + ROW + c, r1);
                put(past + 2 * ROW + c, r2);
            }
        }
    }
}

struct KdaSweep {
    const float *ask, *key, *fade, *val, *meta;
    float *state, *mid;
    u32* half;
    int rows;
};
template <class D> FORGE_JOB void kda_sweep_job(const KdaSweep& a, int job_, int w_) {
    constexpr int K = D::K, V = D::V, N = D::VEC, R = 16;
    const int job = rfl(job_), w = rfl(w_), T = rfl(a.rows), lane = lane_id(), h = rfl(job / D::BLOCKS), kh = D::key_head(h), col0 = rfl(job % D::BLOCKS) * 128 + w * R, col = col0 + (lane & 15), c0 = lane * 4 * N;
    const Gptr<float> st = uni_g(a.state) + (size_t) (h * V + col0) * K + c0;
    const Gptr<const float> ask = uni_g(a.ask) + kh * K + c0, key = uni_g(a.key) + kh * K + c0, fade = uni_g(a.fade) + h * K + c0, val = uni_g(a.val) + h * V + col;
    const Gptr<float> mid = uni_g(a.mid) + h * V + col;
    const f32x2 FORGE_AS4* meta = (const f32x2 FORGE_AS4*) uni(a.meta);
    f32x4 s[R][N];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < N; ++i) s[r][i] = *(Gptr<const f32x4>) (st + r * K + 4 * i);
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        f32x4 q[N], k[N], f[N];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            q[i] = *(Gptr<const f32x4>) (ask + (size_t) t * D::KH * K + 4 * i);
            k[i] = *(Gptr<const f32x4>) (key + (size_t) t * D::KH * K + 4 * i);
            f[i] = *(Gptr<const f32x4>) (fade + (size_t) t * D::VH * K + 4 * i);
        }
        const float x = val[(size_t) t * D::VH * V];
        const f32x2 m = meta[t * D::VH + h];
        float v[2 * R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float sk = 0.f, sq = 0.f;
#pragma unroll
            for (int i = 0; i < N; ++i) {
                s[r][i] *= f[i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sk = fmaf(s[r][i][j], k[i][j], sk);
                    sq = fmaf(s[r][i][j], q[i][j], sq);
                }
            }
            v[r] = sk;
            v[R + r] = sq;
        }
        const float dot = lane_sums<2 * R>(v, lane), d = (x - dot) * m.x, o = fmaf(m.y, xlanef<16>(d), dot);
        if (lane >= R) mid[(size_t) t * D::VH * V] = o;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float dr = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, d), r));
#pragma unroll
            for (int i = 0; i < N; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[r][i][j] = fmaf(k[i][j], dr, s[r][i][j]);
        }
    }
    const Gptr<u32> hs = uni_g(a.half);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const f32x4 v = s[r][i];
            *(Gptr<f32x4>) (st + r * K + 4 * i) = v;
            *(Gptr<u32x2>) (hs + kda_half_at<D>(h, col0 + r, c0 + 4 * i)) = u32x2{pack_half(capped(v.x), capped(v.y)), pack_half(capped(v.z), capped(v.w))};
        }
}
template <class D, int ZP> FORGE_JOB void kda_out_job(const float* mid_, const float* zpart_, const float* zscale_, const float* gamma_, float* out_, int rows, float eps, int job_) {
    constexpr int V = D::V, M = D::VVEC;
    const int T = rfl(rows), job = rfl(job_);
    if (job >= T * D::VH) return;
    const int t = job / D::VH, c0 = lane_id() * 4 * M;
    const float FORGE_AS4* zxs = (const float FORGE_AS4*) uni(zscale_);
    const Gptr<const float> mid = uni_g(mid_) + (size_t) job * V + c0, gamma = uni_g(gamma_) + c0, zpart = uni_g(zpart_) + (size_t) job * V + c0;
    f32x4 y[M];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        y[i] = *(Gptr<const f32x4>) (mid + 4 * i);
#pragma unroll
        for (int j = 0; j < 4; ++j) ss = fmaf(y[i][j], y[i][j], ss);
    }
    const float n = rsqn(fmaf(wsum32(ss), 1.f / (float) V, eps));
#pragma unroll
    for (int i = 0; i < M; ++i) {
        f32x4 z = *(Gptr<const f32x4>) (zpart + 4 * i);
#pragma unroll
        for (int p = 1; p < ZP; ++p) z += *(Gptr<const f32x4>) (zpart + (size_t) p * T * D::VH * V + 4 * i);
        z *= zxs[t];
#pragma unroll
        for (int j = 0; j < 4; ++j) z[j] = sigmn(z[j]);
        *(Gptr<f32x4>) (uni_g(out_) + (size_t) job * V + c0 + 4 * i) = y[i] * n * *(Gptr<const f32x4>) (gamma + 4 * i) * z;
    }
}

template <class D, int B, int P, int FP, int ZP>
__global__ void __launch_bounds__(D::WV * 32) k_kda(const float* part, const float* fpart, const float* zpart, const float* scale, const float* beta, const float* taps, const float* dt, const float* rate,
                                                   const float* gamma, const u32* half, const u32* links, float* past, float* logd, float* logc, float* out, u32* logk, float eps_key, float eps_out, float gain,
                                                   float bound) {
    __shared__ float lds[kda_lds<D>(B)];
    kda_job<D, B, P, FP, ZP>({part, fpart, zpart, scale, beta, taps, dt, rate, gamma, half, links, past, logd, logc, out, logk, eps_key, eps_out, gain, bound}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) lds);
}
template <class D> __global__ void __launch_bounds__(256) k_kda_fold(float* state, float* past, float* logc, u32* half, const u32* logk, const float* logd, u32 path, u32 prev) {
    kda_fold_job<D>({state, past, logc, half, logk, logd, path, prev}, (int) blockIdx.x, (int) (threadIdx.x >> 5));
}
template <class D> __global__ void __launch_bounds__(D::K) k_kda_rebase(float* logc, u32 path) { kda_rebase_job<D>(logc, path, (int) blockIdx.x, (int) (threadIdx.x >> 5)); }
template <class D, int P, int FP>
__global__ void __launch_bounds__(256) k_kda_prep(const float* part, const float* fpart, const float* scale, const float* beta, const float* taps, const float* dt, const float* rate, float* past, float* ask,
                                                 float* key, float* fade, float* val, float* meta, int rows, float eps_key, float gain, float bound) {
    kda_prep_job<D, P, FP>({part, fpart, scale, beta, taps, dt, rate, past, ask, key, fade, val, meta, rows, eps_key, gain, bound}, (int) blockIdx.x, (int) (threadIdx.x >> 5), 8);
}
template <class D> __global__ void __launch_bounds__(256) k_kda_sweep(const float* ask, const float* key, const float* fade, const float* val, const float* meta, float* state, float* mid, u32* half, int rows) {
    kda_sweep_job<D>({ask, key, fade, val, meta, state, mid, half, rows}, (int) blockIdx.x, (int) (threadIdx.x >> 5));
}
template <class D, int ZP>
__global__ void __launch_bounds__(256) k_kda_out(const float* mid, const float* zpart, const float* zscale, const float* gamma, float* out, int rows, float eps) {
    kda_out_job<D, ZP>(mid, zpart, zscale, gamma, out, rows, eps, (int) (blockIdx.x * 8 + (threadIdx.x >> 5)));
}

}
