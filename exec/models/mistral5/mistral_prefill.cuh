#pragma once
#include "../../../core/ops/rdna2_chunk.cuh"
#include "mistral_kernels.cuh"

namespace forge::mistral::ops {

using forge::ops::f32x4;
using forge::ops::fdot2;
using forge::ops::imax;
using forge::ops::imin;
using forge::ops::pack_half;
using forge::ops::u32x2;

FORGE_FI float lane_read(float v, int from) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), from)); }
FORGE_FI float silu_fast(float x) {
    const float e = expn(-fabsf(x));
    return x * ((x >= 0.f ? 1.f : e) * rcpn(1.f + e));
}
FORGE_FI float sigm_fast(float x) {
    const float e = expn(-fabsf(x));
    return (x >= 0.f ? 1.f : e) * rcpn(1.f + e);
}

constexpr int log2_of(int r) { return r >= 16 ? 4 : r >= 8 ? 3 : r >= 4 ? 2 : r >= 2 ? 1 : 0; }
template <int M> FORGE_FI void fold(float& keep, float& send_, u32 lane) {
    const u32 mk = (lane & (u32) M) ? 0xffffffffu : 0u, lo = m5_f2u(keep), hi = m5_f2u(send_);
    const float send = m5_u2f((lo & mk) | (hi & ~mk)), mine = m5_u2f((hi & mk) | (lo & ~mk));
    keep = mine + xlanef<M>(send);
}
template <int R> FORGE_FI float fold_sum(float (&p)[R], u32 lane) {
    if constexpr (R == 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) fold<16>(p[k], p[k + 8], lane);
    }
    if constexpr (R >= 16) {
#pragma unroll
        for (int k = 0; k < 4; ++k) fold<8>(p[k], p[k + 4], lane);
#pragma unroll
        for (int k = 0; k < 2; ++k) fold<4>(p[k], p[k + 2], lane);
        fold<2>(p[0], p[1], lane);
        return p[0] + xlanef<1>(p[0]);
    } else {
        static_assert(R == 4);
#pragma unroll
        for (int k = 0; k < 2; ++k) fold<16>(p[k], p[k + 2], lane);
        fold<8>(p[0], p[1], lane);
        float v = p[0];
        v += xlanef<4>(v);
        v += xlanef<2>(v);
        return v + xlanef<1>(v);
    }
}
template <int R> FORGE_FI int fold_row(int lane) {
    constexpr int K = log2_of(R);
    int r = 0;
#pragma unroll
    for (int s = 0; s < K; ++s) r |= ((lane >> (4 - s)) & 1) << (K - 1 - s);
    return r;
}
template <int R> constexpr int fold_lane(int row) {
    constexpr int K = log2_of(R);
    int l = 0;
    for (int s = 0; s < K; ++s) l |= ((row >> (K - 1 - s)) & 1) << (4 - s);
    return l;
}

struct GdpPlan {
    const float *proj, *cw, *Hin, *Sin;
    float *Hout, *Sout;
    const float *alog, *dtb;
    float* out;
    int nh, T, os;
};
constexpr int kGdpRowsAWave = 16, kGdpWaves = kGdpVDim / kGdpRowsAWave;

__global__ void __launch_bounds__(32) k_gdp_chunk(const float* proj_, const float* cw_, const float* Hin_, const float* Sin_, float* Hout_, float* Sout_,
                                                  const float* alog_, const float* dtb_, float* out_, int nh_, int T_, int os_) {
    constexpr int R = kGdpRowsAWave, C = kGdpQkDim / 32, QK = C * (1 + kGdpSteps), E = QK + kGdpSteps;
    static_assert(C == 4 && kGdpSteps == 3 && kGdpVDim == 64);
    __shared__ float4 taps[E][32];
    const int lane = lane_id(), job = rfl((int) blockIdx.x), h = job / kGdpWaves, j0 = job % kGdpWaves * R, nh = rfl(nh_), nt = rfl(T_), ld = rfl(os_);
    if (h >= nh) return;
    const int jr = j0 + fold_row<R>(lane), ps = nh * kGdpRows;
    const Gptr<const float> proj = uni_g(proj_), cw = uni_g(cw_), Hin = uni_g(Hin_), Sin = uni_g(Sin_);
    float M[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) M[r][c] = Sin[(size_t) (h * kGdpVDim + j0 + r) * kGdpQkDim + lane + 32 * c];
    float h0[E], h1[E], h2[E];
#pragma unroll
    for (int c = 0; c < E; ++c) {
        const int e = c < QK ? lane + 32 * c : 32 * QK + (c - QK) * kGdpVDim + jr;
        const f32x4 w = *(Gptr<const f32x4>) (cw + (size_t) (h * kGdpElems + e) * 4), v = *(Gptr<const f32x4>) (Hin + (size_t) (h * kGdpElems + e) * 4);
        taps[c][lane] = make_float4(w.x, w.y, w.z, w.w);
        h0[c] = v.x;
        h1[c] = v.y;
        h2[c] = v.z;
    }
    const float rate = -expn(uni_g(alog_)[h]), dtb = uni_g(dtb_)[h];
    const Gptr<const float> pq = proj + h * kGdpQkDim + lane, pk = proj + nh * kGdpQkDim + h * kGdpSteps * kGdpQkDim + lane,
                            pv = proj + nh * (1 + kGdpSteps) * kGdpQkDim + h * kGdpSteps * kGdpVDim + jr, pg = proj + nh * kGdpElems + h * kGdpVDim + jr;
    const float FORGE_AS4 *pb = (const float FORGE_AS4*) uni(proj_) + nh * (kGdpElems + kGdpVDim) + h * kGdpSteps, *pd = (const float FORGE_AS4*) uni(proj_) + nh * (kGdpRows - 1) + h;
    float x[E], gate;
    const auto fetch = [&](int t) __attribute__((always_inline)) {
        const size_t at = (size_t) t * (size_t) ps;
#pragma unroll
        for (int c = 0; c < C; ++c) x[c] = pq[at + 32 * c];
#pragma unroll
        for (int c = 0; c < QK - C; ++c) x[C + c] = pk[at + 32 * c];
#pragma unroll
        for (int u = 0; u < kGdpSteps; ++u) x[QK + u] = pv[at + kGdpVDim * u];
        gate = pg[at];
    };
    const bool first = (lane & (32 / R - 1)) == 0;
    const Gptr<float> out = uni_g(out_) + h * kGdpVDim + jr;
    fetch(0);
#pragma nounroll
    for (int t = 0; t < nt; ++t) {
        int here = lane;
        asm volatile("" : "+v"(here));
        const float now = gate;
        float y[E];
#pragma unroll
        for (int c = 0; c < E; ++c) {
            const float4 w = taps[c][here];
            y[c] = silu_fast(fmaf(w.w, x[c], fmaf(w.z, h2[c], fmaf(w.y, h1[c], w.x * h0[c]))));
            h0[c] = h1[c];
            h1[c] = h2[c];
            h2[c] = x[c];
            asm volatile("" : "+v"(here), "+v"(y[c]));
        }
        if (t + 1 < nt) fetch(t + 1);
        float ss[1 + kGdpSteps];
#pragma unroll
        for (int n = 0; n < 1 + kGdpSteps; ++n) {
            ss[n] = 0.f;
#pragma unroll
            for (int c = 0; c < C; ++c) ss[n] = fmaf(y[n * C + c], y[n * C + c], ss[n]);
        }
        const float inv = rsqn(fold_sum<1 + kGdpSteps>(ss, (u32) lane) + 1.0e-6f);
        const float iq = lane_read(inv, fold_lane<4>(0)) * kGdpQScale;
        const size_t at = (size_t) t * (size_t) ps;
        const float g = expn(rate * softplusn(pd[at] + dtb));
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < C; ++c) M[r][c] *= g;
        const auto delta = [&](int u, int from) __attribute__((always_inline)) {
            const float ik = lane_read(inv, from);
            float k[C], p[R];
#pragma unroll
            for (int c = 0; c < C; ++c) k[c] = y[C + u * C + c] * ik;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                p[r] = 0.f;
#pragma unroll
                for (int c = 0; c < C; ++c) p[r] = fmaf(M[r][c], k[c], p[r]);
            }
            const float diff = (y[QK + u] - fold_sum<R>(p, (u32) lane)) * sigm_fast(pb[at + (size_t) u]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = lane_read(diff, fold_lane<R>(r));
#pragma unroll
                for (int c = 0; c < C; ++c) M[r][c] = fmaf(k[c], d, M[r][c]);
            }
        };
        delta(0, fold_lane<4>(1));
        delta(1, fold_lane<4>(2));
        delta(2, fold_lane<4>(3));
        float o[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            o[r] = 0.f;
#pragma unroll
            for (int c = 0; c < C; ++c) o[r] = fmaf(M[r][c], y[c] * iq, o[r]);
        }
        const float ov = fold_sum<R>(o, (u32) lane);
        if (first) out[(size_t) t * (size_t) ld] = ov * silu_fast(now);
    }
    const Gptr<float> Hout = uni_g(Hout_), Sout = uni_g(Sout_);
    const auto keep = [&](int c, int e) __attribute__((always_inline)) { *(Gptr<f32x4>) (Hout + (size_t) (h * kGdpElems + e) * 4) = f32x4{h0[c], h1[c], h2[c], 0.f}; };
    if (j0 == 0) {
#pragma unroll
        for (int c = 0; c < QK; ++c) keep(c, lane + 32 * c);
    }
    if (first) {
#pragma unroll
        for (int u = 0; u < kGdpSteps; ++u) keep(QK + u, 32 * QK + u * kGdpVDim + jr);
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) Sout[(size_t) (h * kGdpVDim + j0 + r) * kGdpQkDim + lane + 32 * c] = M[r][c];
}

__global__ void __launch_bounds__(64) k_gdp_norm(float* out_, const float* onorm_, int nh_, int T_, int os_, float eps) {
    __shared__ float red[2];
    const int job = rfl((int) blockIdx.x), nh = rfl(nh_), t = job / nh, h = job % nh, tid = (int) threadIdx.x;
    if (t >= rfl(T_)) return;
    const Gptr<float> o = uni_g(out_) + (size_t) t * (size_t) rfl(os_) + h * kGdpVDim;
    const float v = o[tid], s = forge::ops::team_sum<2>(v * v, tid >> 5, (LdsReal*) red);
    o[tid] = v * rsqn(s * (1.f / (float) kGdpVDim) + eps) * uni_g(onorm_)[h * kGdpVDim + tid];
}

constexpr int kPageRows = 64;
FORGE_FI size_t paged(Gptr<const u32> pt, int pos) { return (size_t) pt[pos / kPageRows] * (size_t) kPageRows + (size_t) (pos % kPageRows); }

#if FORGE_M5_KV8
__global__ void __launch_bounds__(256) k_kv_chunk(const float* kv_, const float* ik_, u32* K_, u32* V_, u32* IK_, const u32* pt_, int T, int pos0) {
    const int tid = (int) threadIdx.x, t = rfl((int) blockIdx.x);
    if (t >= rfl(T)) return;
    const size_t at = paged(uni_g(pt_), rfl(pos0) + t);
    const Gptr<const float> kv = uni_g(kv_) + (size_t) t * (2 * kHeadDim) + tid * 2, ik = uni_g(ik_) + (size_t) t * kIdxDim + tid * 2;
    const bool kh = tid < kHeadDim / 2, ih = tid < kIdxDim / 2;
    const M5Kv8 kp = m5_kv8_pair(kh ? kv[0] : 0.f, kh ? kv[1] : 0.f);
    const M5Kv8 vp = m5_kv8_pair(kh ? kv[kHeadDim] : 0.f, kh ? kv[kHeadDim + 1] : 0.f);
    const M5Kv8 ip = m5_kv8_pair(ih ? ik[0] : 0.f, ih ? ik[1] : 0.f);
    if (kh) {
        m5_kv8_put(uni_g(K_) + at * kKRow, tid, kp, kHeadDim);
        m5_kv8_put(uni_g(V_) + at * kKRow, tid, vp, kHeadDim);
    }
    if (ih) m5_ik_page_put(uni_g(IK_), at, tid, ip);
}

constexpr int kScoreRows = 32;
__global__ void __launch_bounds__(256) k_score_chunk(const float* q_, const float* wp_, const u32* IK_, const u32* pt_, float* scores_,
                                                     int n_tok, int first, int pos0, int wps, int cap, int gx) {
    static_assert(kIdxHeads == 4 && kIdxDim == 128);
    __shared__ __attribute__((aligned(16))) u32 q[kScoreRows][kIdxHeads * kIdxDim / 2];
    __shared__ float w[kScoreRows][kIdxHeads];
    const int job = rfl((int) blockIdx.x), g = rfl(gx), bx = job % g, y0 = job / g * kScoreRows, tid = (int) threadIdx.x;
    const int nr = imin(kScoreRows, rfl(n_tok) - y0), t0 = rfl(first) + y0, n0 = rfl(pos0) + t0 + 1;
    if (nr <= 0 || bx * 256 >= n0 + nr - 1) return;
    const Gptr<const float> qin = uni_g(q_) + (size_t) t0 * (kIdxHeads * kIdxDim) + tid * 2, wpbase = uni_g(wp_);
    const int wpstr = rfl(wps);
    for (int r = 0; r < nr; ++r) q[r][tid] = pack_half(qin[(size_t) r * (kIdxHeads * kIdxDim)], qin[(size_t) r * (kIdxHeads * kIdxDim) + 1]);
    if (tid < nr * kIdxHeads) w[tid >> 2][tid & 3] = wpbase[(size_t) (t0 + (tid >> 2)) * (size_t) wpstr + (tid & 3)] * kIdxWScale;
    lds_barrier();
    const int jp = bx * 256 + tid;
    const Gptr<const u32> IK = uni_g(IK_), pages = uni_g(pt_);
    const Gptr<float> out = uni_g(scores_) + jp;
    const size_t cp = (size_t) rfl(cap);
    if (jp >= n0 + nr - 1) return;
    const size_t phys = paged(pages, jp), pg = phys >> 6, key = phys & 63u;
    const Gptr<const u32> kp = IK + pg * kIKPage;
    const u32 sw = kp[2048u + key];
    const int e0 = (int) (sw & 255u), e1 = (int) ((sw >> 8) & 255u), e2 = (int) ((sw >> 16) & 255u), e3 = (int) (sw >> 24);
    const int top = imax(imax(e0, e1), imax(e2, e3));
    const u32 mul[4] = {m5_kv8_half(e0 - top), m5_kv8_half(e1 - top), m5_kv8_half(e2 - top), m5_kv8_half(e3 - top)};
    u32 k[kIdxDim / 2];
#pragma unroll
    for (int c = 0; c < kIdxDim / 16; ++c) {
        const forge::u32x4 v = ((Gptr<const forge::u32x4>) kp)[c * 64 + key];
        const u32 m = mul[c >> 1], wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u32 lo, hi;
            forge::ops::e4m3_pairs(wv[i], lo, hi);
            k[c * 8 + i * 2] = forge::ops::half_mul(lo, m);
            k[c * 8 + i * 2 + 1] = forge::ops::half_mul(hi, m);
        }
    }
    const float f = m5_kv8_unit((u32) top);
    typedef FORGE_AS3 forge::u32x4 LdsQ;
#pragma nounroll
    for (int r = 0; r < nr; ++r) {
        if (jp >= n0 + r) continue;
        float s = 0.f;
#pragma nounroll
        for (int hh = 0; hh < kIdxHeads; ++hh) {
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < kIdxDim / 8; ++c) {
                const forge::u32x4 qv = *(LdsQ*) &q[r][hh * (kIdxDim / 2) + c * 4];
                dot = fdot2(qv.x, k[c * 4], dot);
                dot = fdot2(qv.y, k[c * 4 + 1], dot);
                dot = fdot2(qv.z, k[c * 4 + 2], dot);
                dot = fdot2(qv.w, k[c * 4 + 3], dot);
            }
            s = dot > 0.f ? fmaf(w[r][hh], dot, s) : s;
        }
        out[(size_t) (y0 + r) * cp] = s * f;
    }
}
#else
__global__ void __launch_bounds__(256) k_kv_chunk(const float* kv_, const float* ik_, u32* K_, u32* V_, u32* IK_, const u32* pt_, int T, int pos0) {
    const int tid = (int) threadIdx.x, t = rfl((int) blockIdx.x);
    if (t >= rfl(T)) return;
    const size_t at = paged(uni_g(pt_), rfl(pos0) + t);
    const Gptr<const float> kv = uni_g(kv_) + (size_t) t * (2 * kHeadDim), ik = uni_g(ik_) + (size_t) t * kIdxDim;
    const auto two = [&](Gptr<const float> p) __attribute__((always_inline)) { return m5_f32_to_bf16(p[0]) | (m5_f32_to_bf16(p[1]) << 16); };
    if (tid < kHeadDim / 2) {
        uni_g(K_)[at * (kHeadDim / 2) + tid] = two(kv + tid * 2);
        uni_g(V_)[at * (kHeadDim / 2) + tid] = two(kv + kHeadDim + tid * 2);
    }
    if (tid < kIdxDim / 2) uni_g(IK_)[at * (kIdxDim / 2) + tid] = two(ik + tid * 2);
}

__global__ void __launch_bounds__(256) k_score_chunk(const float* q_, const float* wp_, const u32* IK_, const u32* pt_, float* scores_,
                                                     int n_tok, int first, int pos0, int wps, int cap, int gx) {
    __shared__ u32 q[kIdxHeads * kIdxDim / 2];
    __shared__ float w[kIdxHeads];
    const int job = rfl((int) blockIdx.x), g = rfl(gx), y = job / g, tid = (int) threadIdx.x, t = rfl(first) + y, n = rfl(pos0) + t + 1;
    if (y >= rfl(n_tok) || job % g * 256 >= n) return;
    const Gptr<const float> qin = uni_g(q_) + (size_t) t * (kIdxHeads * kIdxDim) + tid * 2, wpbase = uni_g(wp_);
    const Gptr<const u32> IK = uni_g(IK_), pt = uni_g(pt_);
    const Gptr<float> scores = uni_g(scores_);
    const int wpstr = rfl(wps), sc_cap = rfl(cap);
    q[tid] = pack_half(qin[0], qin[1]);
    if (tid < kIdxHeads) w[tid] = wpbase[(size_t) t * (size_t) wpstr + tid] * kIdxWScale;
    lds_barrier();
    const int jp = job % g * 256 + tid;
    if (jp >= n) return;
    const Gptr<const f32x4> kp = (Gptr<const f32x4>) (IK + paged(pt, jp) * (kIdxDim / 2));
    float dot[kIdxHeads] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int c = 0; c < kIdxDim / 8; ++c) {
        const forge::u32x4 v = __builtin_bit_cast(forge::u32x4, kp[c]);
        const u32 k[4] = {forge::ops::bf16_pair(v.x), forge::ops::bf16_pair(v.y), forge::ops::bf16_pair(v.z), forge::ops::bf16_pair(v.w)};
#pragma unroll
        for (int hh = 0; hh < kIdxHeads; ++hh)
#pragma unroll
            for (int i = 0; i < 4; ++i) dot[hh] = fdot2(q[hh * kIdxDim / 2 + c * 4 + i], k[i], dot[hh]);
    }
    float s = 0.f;
#pragma unroll
    for (int hh = 0; hh < kIdxHeads; ++hh) s = dot[hh] > 0.f ? fmaf(w[hh], dot[hh] * (1.f / (float) (1 << forge::ops::kBf16Shift)), s) : s;
    scores[(size_t) y * (size_t) sc_cap + jp] = s;
}
#endif

constexpr int kWideTile = 128;

template <forge::ops::Grid G, Act A>
FORGE_JOB void chunk_wide_job(int job_, forge::u32x4 (&slab)[16][64], float (&scale)[64], const u32* W, const u32* S, const u32* X, const float* inv_, float* Y_,
                              int cols, int stride, int col0, int T, int ys, int yoff, int add, float clamp) {
    const int wave = rfl((int) threadIdx.x >> 5), lane = lane_id(), nt = rfl(T), tiles = nt / kWideTile;
    const int job = rfl(job_), set = job / tiles, t0 = job % tiles * kWideTile + wave * 32;
    const int own = (wave & 1) * 32 + lane;
    const forge::ops::LaneReader<G> rows(W, S, stride, col0, cols);
    const auto row = rows.open(set * 64 + own);
    if (wave < 2) scale[own] = rows.scale(row);
    const u32 FORGE_AS4* const input = (const u32 FORGE_AS4*) uni(X) + (size_t) t0 * 64;
    float a[32]{}, b[32]{};
#pragma nounroll
    for (int j = 0; j < rows.cols / 128; ++j) {
        u32 w[32];
        rows.step(row, 2 * j + (wave >> 1), w);
        if (j) lds_barrier();
#pragma unroll
        for (int v = 0; v < 8; ++v)
            slab[(wave >> 1) * 8 + v][own] = forge::u32x4{w[4 * v], w[4 * v + 1], w[4 * v + 2], w[4 * v + 3]};
        lds_barrier();
#pragma nounroll
        for (int s = 0; s < 2; ++s) {
            u32 lo[32], hi[32];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const auto x = slab[s * 8 + v][lane], z = slab[s * 8 + v][32 + lane];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lo[4 * v + i] = x[i];
                    hi[4 * v + i] = z[i];
                }
            }
            const u32 FORGE_AS4* const xs = input + (size_t) j * (size_t) nt * 64 + s * 32;
#ifndef FORGE_LANES
            forge::ops::tile_step(xs, 32, lo, hi, a, b);
#else
            for (int t = 0; t < 32; ++t)
                for (int i = 0; i < 32; ++i) {
                    a[t] = fdot2(lo[i], xs[t * 64 + i], a[t]);
                    b[t] = fdot2(hi[i], xs[t * 64 + i], b[t]);
                }
#endif
        }
    }
    const float s0 = scale[lane], s1 = scale[32 + lane];
    const int ld = rfl(ys), more = rfl(add);
    const Gptr<float> output = uni_g(Y_) + rfl(yoff) + (size_t) t0 * (size_t) ld + set * 64 + lane;
    const Gptr<const float> inv = uni_g(inv_) + t0;
#pragma unroll
    for (int t = 0; t < 32; ++t) {
        const Gptr<float> y = output + (size_t) t * (size_t) ld;
        float u = a[t] * s0 * inv[t], v = b[t] * s1 * inv[t];
        if (more) { u += y[0]; v += y[32]; }
        y[0] = act<A>(u, clamp);
        y[32] = act<A>(v, clamp);
    }
}
template <forge::ops::Grid G, Act A>
__global__ void __launch_bounds__(128) k_chunk_wide(const u32* W, const u32* S, const u32* X, const float* inv_, float* Y_,
                                                  int cols, int stride, int col0, int T, int ys, int yoff, int add, float clamp) {
    __shared__ __attribute__((aligned(16))) forge::u32x4 slab[16][64];
    __shared__ float scale[64];
    chunk_wide_job<G, A>((int) blockIdx.x, slab, scale, W, S, X, inv_, Y_, cols, stride, col0, T, ys, yoff, add, clamp);
}

template <bool Two>
__global__ void __launch_bounds__(256) k_turn_chunk(float* R_, const float* u_, const float* more_, const float* g0_, u32* x0_, float* inv0_, const float* g1_, u32* x1_, float* inv1_,
                                                  float w0, float w1, float w2, float keep0, float keep1, float keep2,
                                                  float a00, float a01, float a02, float a10, float a11, float a12, int T, int add, float eps) {
    static_assert(kDim == 3072 && kStreams == 3);
    constexpr int D4 = kDim / 4, N = D4 / 256, Outs = Two ? 2 : 1;
    __shared__ float red[8];
    LdsReal* const lds = (LdsReal*) red;
    const int t = rfl((int) blockIdx.x), nt = rfl(T), tid = (int) threadIdx.x, w = tid >> 5, more = rfl(add);
    if (t >= nt) return;
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(R_) + (size_t) t * (kDim * kStreams));
    const Gptr<const f32x4> u = (Gptr<const f32x4>) (uni_g(u_) + (size_t) t * kDim), v = (Gptr<const f32x4>) (uni_g(more_) + (size_t) t * kDim);
    f32x4 c[Outs][N];
    float ss[Outs] = {};
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const int i = tid + k * 256;
        f32x4 x = u[i];
        if (more) x = x + v[i];
        f32x4 s0 = R[i], s1 = R[D4 + i], s2 = R[2 * D4 + i];
        s0 = f32x4{fmaf(keep0, s0.x, w0 * x.x), fmaf(keep0, s0.y, w0 * x.y), fmaf(keep0, s0.z, w0 * x.z), fmaf(keep0, s0.w, w0 * x.w)};
        s1 = f32x4{fmaf(keep1, s1.x, w1 * x.x), fmaf(keep1, s1.y, w1 * x.y), fmaf(keep1, s1.z, w1 * x.z), fmaf(keep1, s1.w, w1 * x.w)};
        s2 = f32x4{fmaf(keep2, s2.x, w2 * x.x), fmaf(keep2, s2.y, w2 * x.y), fmaf(keep2, s2.z, w2 * x.z), fmaf(keep2, s2.w, w2 * x.w)};
        R[i] = s0;
        R[D4 + i] = s1;
        R[2 * D4 + i] = s2;
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
            const float a = o ? a10 : a00, b = o ? a11 : a01, d = o ? a12 : a02;
            const f32x4 y = {fmaf(d, s2.x, fmaf(b, s1.x, a * s0.x)), fmaf(d, s2.y, fmaf(b, s1.y, a * s0.y)),
                             fmaf(d, s2.z, fmaf(b, s1.z, a * s0.z)), fmaf(d, s2.w, fmaf(b, s1.w, a * s0.w))};
            c[o][k] = y;
            ss[o] = fmaf(y.w, y.w, fmaf(y.z, y.z, fmaf(y.y, y.y, fmaf(y.x, y.x, ss[o]))));
        }
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
        const float size = rsqn(forge::ops::team_sum<8>(ss[o], w, lds) * (1.0f / (float) kDim) + eps);
        lds_barrier();
        const Gptr<const f32x4> g = (Gptr<const f32x4>) uni_g(o ? g1_ : g0_);
        float m = 0.f;
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const f32x4 q = g[tid + k * 256], y = c[o][k];
            c[o][k] = f32x4{y.x * size * q.x, y.y * size * q.y, y.z * size * q.z, y.w * size * q.w};
            m = fmaxf(m, fmaxf(fmaxf(fabsf(c[o][k].x), fabsf(c[o][k].y)), fmaxf(fabsf(c[o][k].z), fabsf(c[o][k].w))));
        }
        m = forge::ops::team_max<8>(m, w, lds);
        lds_barrier();
        const int e = imax(-100, imin(100, 14 + 126 - (int) (__builtin_bit_cast(u32, m) >> 23)));
        const float s = __builtin_ldexpf(1.f, e);
        const Gptr<float> back = uni_g(o ? inv1_ : inv0_);
        if (tid == 0) back[t] = __builtin_ldexpf(1.f, -e);
        const Gptr<u32> out = uni_g(o ? x1_ : x0_);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const int at = (tid + k * 256) * 4;
            const f32x4 y = c[o][k];
            *(Gptr<u32x2>) (out + ((size_t) (at >> 7) * (size_t) nt + (size_t) t) * 64u + (size_t) ((at & 127) >> 1)) = u32x2{pack_half(y.x * s, y.y * s), pack_half(y.z * s, y.w * s)};
        }
    }
}

constexpr int kIndexTile = 8;

#if FORGE_M5_KV8
struct IndexPageFp8 {
    using Row = int;
    Gptr<const forge::u32x4> codes;
    u32 sw0, sw1;
    FORGE_FI void step(int r, int s, u32 (&o)[32]) const {
        const u32 sw = r < 32 ? sw0 : sw1;
        const int e0 = (int) (sw & 255u), e1 = (int) ((sw >> 8) & 255u), e2 = (int) ((sw >> 16) & 255u), e3 = (int) (sw >> 24);
        const int top = imax(imax(e0, e1), imax(e2, e3));
        const u32 es = s == 0 ? sw : (sw >> 16);
        const u32 ma = m5_kv8_half((int) (es & 255u) - top);
        const u32 mb = m5_kv8_half((int) ((es >> 8) & 255u) - top);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v = codes[(s * 4 + i) * 64 + r];
            const u32 mm = i < 2 ? ma : mb;
            u32 a0, b0, a1, b1, a2, b2, a3, b3;
            forge::ops::e4m3_pairs(v.x, a0, b0);
            forge::ops::e4m3_pairs(v.y, a1, b1);
            forge::ops::e4m3_pairs(v.z, a2, b2);
            forge::ops::e4m3_pairs(v.w, a3, b3);
            o[i * 8 + 0] = forge::ops::half_mul(a0, mm);
            o[i * 8 + 1] = forge::ops::half_mul(b0, mm);
            o[i * 8 + 2] = forge::ops::half_mul(a1, mm);
            o[i * 8 + 3] = forge::ops::half_mul(b1, mm);
            o[i * 8 + 4] = forge::ops::half_mul(a2, mm);
            o[i * 8 + 5] = forge::ops::half_mul(b2, mm);
            o[i * 8 + 6] = forge::ops::half_mul(a3, mm);
            o[i * 8 + 7] = forge::ops::half_mul(b3, mm);
        }
    }
};
#else
__global__ void __launch_bounds__(256) k_idx_page_pack(const u32* IK_, const u32* pt_, u32* packed_, int count) {
    const int page = rfl((int) blockIdx.x), tid = (int) threadIdx.x;
    const int n = rfl(count), at = page * kPageRows;
    if (at >= n) return;
    const Gptr<const forge::u32x4> src = (Gptr<const forge::u32x4>) uni_g(IK_) + (size_t) uni_g(pt_)[page] * 1024;
    const Gptr<forge::u32x4> dst = (Gptr<forge::u32x4>) uni_g(packed_) + (size_t) page * 1024;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pos = i * 256 + tid, key = pos >> 4;
        const auto k = at + key < n ? src[pos] : forge::u32x4{};
        dst[(pos & 15) * 64 + key] = forge::u32x4{forge::ops::bf16_pair(k.x), forge::ops::bf16_pair(k.y),
                                                forge::ops::bf16_pair(k.z), forge::ops::bf16_pair(k.w)};
    }
}
#endif

__global__ void __launch_bounds__(256) k_idx_pack_q(const float* q_, u32* out_) {
    const int at = rfl((int) blockIdx.x) * 256 + (int) threadIdx.x;
    const Gptr<const float> q = uni_g(q_) + (size_t) at * 2;
    uni_g(out_)[at] = pack_half(q[0], q[1]);
}

struct IndexPage {
    using Row = int;
    Gptr<const forge::u32x4> data;
    FORGE_FI void step(int r, int s, u32 (&o)[32]) const {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto v = data[(s * 8 + i) * 64 + r];
#pragma unroll
            for (int j = 0; j < 4; ++j) o[i * 4 + j] = v[j];
        }
    }
};

#if FORGE_M5_KV8
__global__ void __launch_bounds__(32) k_idx_page_score(const u32* q_, const float* wp_, const u32* IK_, const u32* pt_, float* scores_,
                                                      int n_tok, int first, int pos0, int cap, int tiles) {
    static_assert(kIdxHeads * kIndexTile == forge::ops::kChunkTile && kIdxDim == 128 && kPageRows == 64);
    const int job = rfl((int) blockIdx.x), steps = rfl(tiles), page = job / steps, y = (job % steps) * kIndexTile;
    const int f = rfl(first), p = rfl(pos0) + f, stride = rfl(cap), n = rfl(n_tok), lane = lane_id();
    const int t = f + y, valid = imin(kIndexTile, n - y), col = page * 64 + lane;
    const Gptr<const u32> base = uni_g(IK_) + (size_t) uni_g(pt_)[page] * kIKPage;
    const u32 sw0 = base[2048u + lane], sw1 = base[2048u + lane + 32];
    const IndexPageFp8 keys{(Gptr<const forge::u32x4>) base, sw0, sw1};
    const u32 FORGE_AS4* const query = (const u32 FORGE_AS4*) uni(q_) + (size_t) t * 256;
    float a[32], b[32];
    forge::ops::chunk_tile(keys, lane, lane + 32, 0, 2, 1, query, 32, valid * 4, a, b);
    const auto unit_of = [&](u32 sw) __attribute__((always_inline)) {
        const int e0 = (int) (sw & 255u), e1 = (int) ((sw >> 8) & 255u), e2 = (int) ((sw >> 16) & 255u), e3 = (int) (sw >> 24);
        return m5_kv8_unit((u32) imax(imax(e0, e1), imax(e2, e3)));
    };
    const float ks0 = unit_of(sw0), ks1 = unit_of(sw1);
    const float FORGE_AS4* const wp = (const float FORGE_AS4*) uni(wp_) + (size_t) t * 132;
    const Gptr<float> scores = uni_g(scores_) + (size_t) y * (size_t) stride + col;
#pragma unroll
    for (int r = 0; r < kIndexTile; ++r) {
        if (r < valid) {
            float x = 0.f, z = 0.f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float w = wp[r * 132 + h] * kIdxWScale;
                x = fmaf(w, fmaxf(0.f, a[r * 4 + h]), x);
                z = fmaf(w, fmaxf(0.f, b[r * 4 + h]), z);
            }
            const int end = p + y + r;
            scores[(size_t) r * (size_t) stride] = col <= end ? x * ks0 : -__builtin_inff();
            scores[(size_t) r * (size_t) stride + 32] = col + 32 <= end ? z * ks1 : -__builtin_inff();
        }
    }
}
#else
__global__ void __launch_bounds__(32) k_idx_page_score(const u32* q_, const float* wp_, const u32* packed_, float* scores_,
                                                      int n_tok, int first, int pos0, int cap, int tiles) {
    static_assert(kIdxHeads * kIndexTile == forge::ops::kChunkTile && kIdxDim == 128 && kPageRows == 64);
    const int job = rfl((int) blockIdx.x), steps = rfl(tiles), page = job / steps, y = (job % steps) * kIndexTile;
    const int f = rfl(first), p = rfl(pos0) + f, stride = rfl(cap), n = rfl(n_tok), lane = lane_id();
    const int t = f + y, valid = imin(kIndexTile, n - y), col = page * 64 + lane;
    const IndexPage keys{(Gptr<const forge::u32x4>) uni_g(packed_) + (size_t) page * 1024};
    const u32 FORGE_AS4* const query = (const u32 FORGE_AS4*) uni(q_) + (size_t) t * 256;
    float a[32], b[32];
    forge::ops::chunk_tile(keys, lane, lane + 32, 0, 2, 1, query, 32, valid * 4, a, b);
    const float FORGE_AS4* const wp = (const float FORGE_AS4*) uni(wp_) + (size_t) t * 132;
    const Gptr<float> scores = uni_g(scores_) + (size_t) y * (size_t) stride + col;
#pragma unroll
    for (int r = 0; r < kIndexTile; ++r) {
        if (r < valid) {
            float x = 0.f, z = 0.f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float w = wp[r * 132 + h] * (kIdxWScale * (1.f / (float) (1 << forge::ops::kBf16Shift)));
                x = fmaf(w, fmaxf(0.f, a[r * 4 + h]), x);
                z = fmaf(w, fmaxf(0.f, b[r * 4 + h]), z);
            }
            const int end = p + y + r;
            scores[(size_t) r * (size_t) stride] = col <= end ? x : -__builtin_inff();
            scores[(size_t) r * (size_t) stride + 32] = col + 32 <= end ? z : -__builtin_inff();
        }
    }
}
#endif

constexpr int kScoreChunkRows = 16;
__global__ void __launch_bounds__(256) k_score_chunk_multi(const float* q_, const float* wp_, const u32* IK_, const u32* pt_,
                                                           float* scores_, u32* hist_, int n_tok, int first, int pos0, int wps, int cap, int gx) {
    __shared__ __attribute__((aligned(16))) u32 lq[kScoreChunkRows][kIdxHeads * kIdxDim / 2];
    __shared__ float lw[kScoreChunkRows][kIdxHeads];
    __shared__ u32 lhist[(kScoreChunkRows / 2) * 256];
    const int job = rfl((int) blockIdx.x), g = rfl(gx), ty = job / g, bx = job % g, tid = (int) threadIdx.x;
    const int nt = rfl(n_tok), y0 = ty * kScoreChunkRows, nr = imin(kScoreChunkRows, nt - y0);
    const int f0 = rfl(first), p0 = rfl(pos0), n_max = p0 + f0 + nt, tile_n = p0 + f0 + y0 + nr, sc_cap = rfl(cap);
    if (nr <= 0 || bx * 256 >= n_max) return;
    const Gptr<float> scores = uni_g(scores_);
    const bool do_hist = hist_ != nullptr;
    if (bx * 256 >= tile_n) {
        const int jp = bx * 256 + tid;
        if (jp < n_max) {
            for (int r = 0; r < nr; ++r) scores[(size_t) (y0 + r) * (size_t) sc_cap + (size_t) jp] = -__builtin_inff();
        }
        if (do_hist && tid < nr) {
            const u32 cnt = (u32) imin(256, n_max - bx * 256);
            (void) atomicAdd(hist_ + (y0 + tid) * 256, cnt);
        }
        return;
    }
    const Gptr<const float> qbase = uni_g(q_), wpbase = uni_g(wp_);
    const int wpstr = rfl(wps);
    for (int r = 0; r < nr; ++r) {
        const Gptr<const float> qin = qbase + (size_t) (f0 + y0 + r) * (kIdxHeads * kIdxDim) + tid * 2;
        lq[r][tid] = pack_half(qin[0], qin[1]);
    }
    if (tid < nr * kIdxHeads) {
        const int r = tid >> 2, hh = tid & 3;
#if FORGE_M5_KV8
        lw[r][hh] = wpbase[(size_t) (f0 + y0 + r) * (size_t) wpstr + (size_t) hh] * kIdxWScale;
#else
        lw[r][hh] = wpbase[(size_t) (f0 + y0 + r) * (size_t) wpstr + (size_t) hh] * (kIdxWScale * (1.f / (float) (1 << forge::ops::kBf16Shift)));
#endif
    }
    if (do_hist) {
        for (int i = tid; i < (kScoreChunkRows / 2) * 256; i += 256) lhist[i] = 0u;
    }
    lds_barrier();

    const Gptr<const u32> IK = uni_g(IK_), pt = uni_g(pt_);
    const int warp = tid >> 5, lane = lane_id();
    const int half = lane >> 4, sub = lane & 15, slot = warp * 2 + half;
    constexpr int U = 4;
#pragma nounroll
    for (int m0 = 0; m0 < 16; m0 += U) {
        if (bx * 256 + m0 * 16 >= n_max) break;
        const size_t page_base = bx * 256 + m0 * 16 < tile_n ? (size_t) pt[bx * 4 + (m0 >> 2)] : 0u;
        u32 k[U][4];
#if FORGE_M5_KV8
        float kf[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int jp = bx * 256 + (m0 + u) * 16 + slot;
            u32x2 kv = {0u, 0u};
            u32 m = 0u;
            kf[u] = 0.f;
            if (jp < tile_n) {
                const size_t key = (size_t) (jp & 63);
                const Gptr<const u32> kp = IK + page_base * kIKPage;
                const u32 sw = kp[2048u + key];
                const int e0 = (int) (sw & 255u), e1 = (int) ((sw >> 8) & 255u), e2 = (int) ((sw >> 16) & 255u), e3 = (int) (sw >> 24);
                const int top = imax(imax(e0, e1), imax(e2, e3));
                m = m5_kv8_half((int) ((sw >> ((sub >> 2) * 8)) & 255u) - top);
                kf[u] = m5_kv8_unit((u32) top);
                kv = *(Gptr<const u32x2>) (kp + (size_t) (sub >> 1) * 256u + key * 4u + (size_t) ((sub & 1) * 2));
            }
            u32 a0, a1, b0, b1;
            forge::ops::e4m3_pairs(kv.x, a0, a1);
            forge::ops::e4m3_pairs(kv.y, b0, b1);
            k[u][0] = forge::ops::half_mul(a0, m);
            k[u][1] = forge::ops::half_mul(a1, m);
            k[u][2] = forge::ops::half_mul(b0, m);
            k[u][3] = forge::ops::half_mul(b1, m);
        }
#else
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int jp = bx * 256 + (m0 + u) * 16 + slot;
            forge::u32x4 kv = {0u, 0u, 0u, 0u};
            if (jp < tile_n) {
                const Gptr<const u32> kp = IK + (page_base * (size_t) kPageRows + (size_t) (jp & 63)) * (kIdxDim / 2);
                kv = *(Gptr<const forge::u32x4>) (kp + (size_t) (sub * 4));
            }
            k[u][0] = forge::ops::bf16_pair(kv.x);
            k[u][1] = forge::ops::bf16_pair(kv.y);
            k[u][2] = forge::ops::bf16_pair(kv.z);
            k[u][3] = forge::ops::bf16_pair(kv.w);
        }
#endif
        typedef FORGE_AS3 forge::u32x4 LdsQ4;
#pragma nounroll
        for (int r = 0; r < nr; ++r) {
            const int n_r = p0 + f0 + y0 + r + 1;
            forge::u32x4 qv[kIdxHeads];
            float w[kIdxHeads];
#pragma unroll
            for (int hh = 0; hh < kIdxHeads; ++hh) {
                w[hh] = lw[r][hh];
                qv[hh] = *(LdsQ4*) &lq[r][hh * (kIdxDim / 2) + sub * 4];
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int jp = bx * 256 + (m0 + u) * 16 + slot;
                float sc = 0.f;
#pragma unroll
                for (int hh = 0; hh < kIdxHeads; ++hh) {
                    float d = 0.f;
                    d = fdot2(qv[hh].x, k[u][0], d);
                    d = fdot2(qv[hh].y, k[u][1], d);
                    d = fdot2(qv[hh].z, k[u][2], d);
                    d = fdot2(qv[hh].w, k[u][3], d);
                    d = m5_sum16(d);
                    if (d > 0.f) sc = fmaf(w[hh], d, sc);
                }
                if (sub == 0 && jp < n_max) {
#if FORGE_M5_KV8
                    const float out_sc = jp < n_r ? sc * kf[u] : -__builtin_inff();
#else
                    const float out_sc = jp < n_r ? sc : -__builtin_inff();
#endif
                    scores[(size_t) (y0 + r) * (size_t) sc_cap + (size_t) jp] = out_sc;
                    if (do_hist) {
                        const u32 b = m5_ordk(out_sc) >> 24;
                        (void) __hip_atomic_fetch_add((LdsWord*) &lhist[(r >> 1) * 256 + (int) b], (r & 1) ? 0x10000u : 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
                    }
                }
            }
        }
    }
    if (do_hist) {
        lds_barrier();
        for (int p = 0; p < (nr + 1) >> 1; ++p) {
            const u32 pair = lhist[p * 256 + tid];
            const u32 lo = pair & 0xffffu, hi = pair >> 16;
            if (lo) (void) atomicAdd(hist_ + (y0 + p * 2) * 256 + tid, lo);
            if (hi && p * 2 + 1 < nr) (void) atomicAdd(hist_ + (y0 + p * 2 + 1) * 256 + tid, hi);
        }
    }
}

constexpr int kAttnTile = 32;
FORGE_FI int attn_lds_col(int row, int idx4) { return ((idx4 ^ ((idx4 >> 3) & 1)) ^ (row & 3)) * 4; }
__global__ void __launch_bounds__(256) k_attn_chunk(const float* q_, const u32* K_, const u32* V_, const u32* pt_, const int* sel_, const int* nsel_, float* out_,
                                                    int n_tok, int first) {
    __shared__ __attribute__((aligned(16))) u32 kt[kAttnTile][kHeadDim / 2];
    __shared__ __attribute__((aligned(16))) u32 vt[kAttnTile][kHeadDim / 2];
    static_assert(kAttnHeads == 16 && kHeadDim == 256);
    const int tid = (int) threadIdx.x, h = tid >> 4, d = tid & 15, y = rfl((int) blockIdx.x), t = rfl(first) + y;
    if (y >= rfl(n_tok)) return;
    const Gptr<const u32> pages = uni_g(pt_), K = uni_g(K_), V = uni_g(V_);
    const int nr = rfl(uni_g(nsel_)[y]), ns = nr < 0 ? -nr : nr;
    const bool all = nr < 0;
    const Gptr<const int> sel = uni_g(sel_) + (size_t) y * kIdxTopK;
    u32 q[8];
    float o[16];
    const Gptr<const f32x4> qp = (Gptr<const f32x4>) (uni_g(q_) + (size_t) t * (kAttnHeads * kHeadDim) + h * kHeadDim + d * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const f32x4 v = qp[i];
        q[2 * i] = pack_half(v.x * kAttnScale, v.y * kAttnScale);
        q[2 * i + 1] = pack_half(v.z * kAttnScale, v.w * kAttnScale);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    const int lk = tid >> 3, lp = tid & 7;
#if FORGE_M5_KV8
    forge::u32x4 rk[2], rv[2];
    u32 sk = 0u, sv = 0u;
    const auto fetch = [&](int s0) __attribute__((always_inline)) {
        const bool on = s0 + lk < ns;
        size_t at = 0;
        if (on) at = paged(pages, all ? s0 + lk : sel[s0 + lk]) * kKRow;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            rk[i] = forge::u32x4{0u, 0u, 0u, 0u};
            rv[i] = forge::u32x4{0u, 0u, 0u, 0u};
            if (on) {
                rk[i] = *(Gptr<const forge::u32x4>) (K + at + lp * 8 + i * 4);
                rv[i] = *(Gptr<const forge::u32x4>) (V + at + lp * 8 + i * 4);
            }
        }
        sk = on ? K[at + kHeadDim / 4 + (lp >> 2)] : 0u;
        sv = on ? V[at + kHeadDim / 4 + (lp >> 2)] : 0u;
    };
    const auto halves = [&](const forge::u32x4 (&r)[2], u32 sw, int i) __attribute__((always_inline)) {
        const u32 m = m5_kv8_half((int) ((sw >> ((lp & 3) * 8)) & 255u) - 119);
        const forge::u32x4 v = r[i >> 1];
        const u32 a = (i & 1) ? v.z : v.x, b = (i & 1) ? v.w : v.y;
        u32 a0, a1, b0, b1;
        forge::ops::e4m3_pairs(a, a0, a1);
        forge::ops::e4m3_pairs(b, b0, b1);
        return forge::u32x4{forge::ops::half_mul(a0, m), forge::ops::half_mul(a1, m), forge::ops::half_mul(b0, m), forge::ops::half_mul(b1, m)};
    };
#else
    forge::u32x4 rk[4], rv[4];
    const auto fetch = [&](int s0) __attribute__((always_inline)) {
        const bool on = s0 + lk < ns;
        size_t at = 0;
        if (on) at = paged(pages, all ? s0 + lk : sel[s0 + lk]) * (kHeadDim / 2) + (size_t) lp * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            rk[i] = forge::u32x4{0u, 0u, 0u, 0u};
            rv[i] = forge::u32x4{0u, 0u, 0u, 0u};
            if (on) {
                rk[i] = *(Gptr<const forge::u32x4>) (K + at + i * 4);
                rv[i] = *(Gptr<const forge::u32x4>) (V + at + i * 4);
            }
        }
    };
    const auto halves = [&](forge::u32x4 v) __attribute__((always_inline)) {
        const auto two = [](u32 w) __attribute__((always_inline)) { return pack_half(m5_u2f(w << 16), m5_u2f(w & 0xffff0000u)); };
        return forge::u32x4{two(v.x), two(v.y), two(v.z), two(v.w)};
    };
#endif
    typedef FORGE_AS3 forge::u32x4 LdsCell;
    float m = -3.0e38f, l = 0.f;
    const int kb = ((d >> 3) & 1) << 4 | ((d >> 2) & 1) << 3 | ((d >> 1) & 1) << 2 | (d & 1) << 1;
    fetch(0);
#pragma nounroll
    for (int s0 = 0; s0 < ns; s0 += kAttnTile) {
        const int nk = imin(kAttnTile, ns - s0);
        lds_barrier();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c4 = attn_lds_col(lk, lp * 4 + i);
#if FORGE_M5_KV8
            *(LdsCell*) &kt[lk][c4] = halves(rk, sk, i);
            *(LdsCell*) &vt[lk][c4] = halves(rv, sv, i);
#else
            *(LdsCell*) &kt[lk][c4] = halves(rk[i]);
            *(LdsCell*) &vt[lk][c4] = halves(rv[i]);
#endif
        }
        lds_barrier();
        if (s0 + kAttnTile < ns) fetch(s0 + kAttnTile);
        float p[kAttnTile];
#pragma unroll
        for (int k = 0; k < kAttnTile; ++k) {
            const forge::u32x4 w0 = *(LdsCell*) &kt[k][attn_lds_col(k, d * 2)], w1 = *(LdsCell*) &kt[k][attn_lds_col(k, d * 2 + 1)];
            const u32 w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            p[k] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) p[k] = fdot2(q[i], w[i], p[k]);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) fold<8>(p[k], p[k + 16], (u32) d);
#pragma unroll
        for (int k = 0; k < 8; ++k) fold<4>(p[k], p[k + 8], (u32) d);
#pragma unroll
        for (int k = 0; k < 4; ++k) fold<2>(p[k], p[k + 4], (u32) d);
#pragma unroll
        for (int k = 0; k < 2; ++k) fold<1>(p[k], p[k + 2], (u32) d);
        const float l0 = kb < nk ? p[0] : -3.0e38f, l1 = kb + 1 < nk ? p[1] : -3.0e38f;
        float top = fmaxf(l0, l1);
        top = fmaxf(top, xlanef<8>(top));
        top = fmaxf(top, xlanef<4>(top));
        top = fmaxf(top, xlanef<2>(top));
        top = fmaxf(top, xlanef<1>(top));
        const float mn = fmaxf(m, top), al = expn(m - mn), e0 = kb < nk ? expn(l0 - mn) : 0.f, e1 = kb + 1 < nk ? expn(l1 - mn) : 0.f;
        float ts = e0 + e1;
        ts += xlanef<8>(ts);
        ts += xlanef<4>(ts);
        ts += xlanef<2>(ts);
        ts += xlanef<1>(ts);
        l = l * al + ts;
        m = mn;
        lds_barrier();
        LdsReal* const pt16 = (LdsReal*) &kt[0][0];
        pt16[h * (kAttnTile + 1) + kb] = e0;
        pt16[h * (kAttnTile + 1) + kb + 1] = e1;
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] *= al;
        lds_barrier();
#pragma unroll 4
        for (int k = 0; k < kAttnTile; ++k) {
            const float pk = pt16[h * (kAttnTile + 1) + k];
            const forge::u32x4 w0 = *(LdsCell*) &vt[k][attn_lds_col(k, d * 2)], w1 = *(LdsCell*) &vt[k][attn_lds_col(k, d * 2 + 1)];
            const u32 w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const forge::ops::half2 v = __builtin_bit_cast(forge::ops::half2, w[e]);
                o[2 * e] = fmaf(pk, (float) v.x, o[2 * e]);
                o[2 * e + 1] = fmaf(pk, (float) v.y, o[2 * e + 1]);
            }
        }
    }
    const float il = l > 0.f ? rcpn(l) : 0.f;
    const Gptr<f32x4> op = (Gptr<f32x4>) (uni_g(out_) + (size_t) t * (kAttnHeads * kHeadDim) + h * kHeadDim + d * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = f32x4{o[4 * i] * il, o[4 * i + 1] * il, o[4 * i + 2] * il, o[4 * i + 3] * il};
}

__global__ void __launch_bounds__(256) k_attn_chunk_v19(const float* q_, const u32* K_, const u32* V_, const u32* pt_, const int* sel_, const int* nsel_, float* out_,
                                                        int n_tok, int first) {
    __shared__ __attribute__((aligned(16))) u32 kt[kAttnTile][kHeadDim / 2 + 4];
    __shared__ __attribute__((aligned(16))) u32 vt[kAttnTile][kHeadDim / 2 + 4];
    __shared__ float pt16[kAttnHeads][kAttnTile + 1];
    static_assert(kAttnHeads == 16 && kHeadDim == 256);
    const int tid = (int) threadIdx.x, h = tid >> 4, d = tid & 15, y = rfl((int) blockIdx.x), t = rfl(first) + y;
    if (y >= rfl(n_tok)) return;
    const Gptr<const u32> pages = uni_g(pt_), K = uni_g(K_), V = uni_g(V_);
    const int nr = rfl(uni_g(nsel_)[y]), ns = nr < 0 ? -nr : nr;
    const bool all = nr < 0;
    const Gptr<const int> sel = uni_g(sel_) + (size_t) y * kIdxTopK;
    u32 q[8];
    float o[16];
    const Gptr<const f32x4> qp = (Gptr<const f32x4>) (uni_g(q_) + (size_t) t * (kAttnHeads * kHeadDim) + h * kHeadDim + d * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const f32x4 v = qp[i];
        q[2 * i] = pack_half(v.x * kAttnScale, v.y * kAttnScale);
        q[2 * i + 1] = pack_half(v.z * kAttnScale, v.w * kAttnScale);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    const int lk = tid >> 3, lp = tid & 7;
#if FORGE_M5_KV8
    forge::u32x4 rk[2], rv[2];
    u32 sk = 0u, sv = 0u;
    const auto fetch = [&](int s0) __attribute__((always_inline)) {
        const bool on = s0 + lk < ns;
        size_t at = 0;
        if (on) at = paged(pages, all ? s0 + lk : sel[s0 + lk]) * kKRow;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            rk[i] = forge::u32x4{0u, 0u, 0u, 0u};
            rv[i] = forge::u32x4{0u, 0u, 0u, 0u};
            if (on) {
                rk[i] = *(Gptr<const forge::u32x4>) (K + at + lp * 8 + i * 4);
                rv[i] = *(Gptr<const forge::u32x4>) (V + at + lp * 8 + i * 4);
            }
        }
        sk = on ? K[at + kHeadDim / 4 + (lp >> 2)] : 0u;
        sv = on ? V[at + kHeadDim / 4 + (lp >> 2)] : 0u;
    };
    const auto halves = [&](const forge::u32x4 (&r)[2], u32 sw, int i) __attribute__((always_inline)) {
        const u32 m = m5_kv8_half((int) ((sw >> ((lp & 3) * 8)) & 255u) - 119);
        const forge::u32x4 v = r[i >> 1];
        const u32 a = (i & 1) ? v.z : v.x, b = (i & 1) ? v.w : v.y;
        u32 a0, a1, b0, b1;
        forge::ops::e4m3_pairs(a, a0, a1);
        forge::ops::e4m3_pairs(b, b0, b1);
        return forge::u32x4{forge::ops::half_mul(a0, m), forge::ops::half_mul(a1, m), forge::ops::half_mul(b0, m), forge::ops::half_mul(b1, m)};
    };
#else
    forge::u32x4 rk[4], rv[4];
    const auto fetch = [&](int s0) __attribute__((always_inline)) {
        const bool on = s0 + lk < ns;
        size_t at = 0;
        if (on) at = paged(pages, all ? s0 + lk : sel[s0 + lk]) * (kHeadDim / 2) + (size_t) lp * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            rk[i] = forge::u32x4{0u, 0u, 0u, 0u};
            rv[i] = forge::u32x4{0u, 0u, 0u, 0u};
            if (on) {
                rk[i] = *(Gptr<const forge::u32x4>) (K + at + i * 4);
                rv[i] = *(Gptr<const forge::u32x4>) (V + at + i * 4);
            }
        }
    };
    const auto halves = [&](forge::u32x4 v) __attribute__((always_inline)) {
        const auto two = [](u32 w) __attribute__((always_inline)) { return pack_half(m5_u2f(w << 16), m5_u2f(w & 0xffff0000u)); };
        return forge::u32x4{two(v.x), two(v.y), two(v.z), two(v.w)};
    };
#endif
    typedef FORGE_AS3 forge::u32x4 LdsCell;
    float m = -3.0e38f, l = 0.f;
    const int kb = ((d >> 3) & 1) << 4 | ((d >> 2) & 1) << 3 | ((d >> 1) & 1) << 2 | (d & 1) << 1;
    fetch(0);
#pragma nounroll
    for (int s0 = 0; s0 < ns; s0 += kAttnTile) {
        const int nk = imin(kAttnTile, ns - s0);
        lds_barrier();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if FORGE_M5_KV8
            *(LdsCell*) &kt[lk][lp * 16 + 4 * i] = halves(rk, sk, i);
            *(LdsCell*) &vt[lk][lp * 16 + 4 * i] = halves(rv, sv, i);
#else
            *(LdsCell*) &kt[lk][lp * 16 + 4 * i] = halves(rk[i]);
            *(LdsCell*) &vt[lk][lp * 16 + 4 * i] = halves(rv[i]);
#endif
        }
        lds_barrier();
        if (s0 + kAttnTile < ns) fetch(s0 + kAttnTile);
        float p[kAttnTile];
#pragma unroll
        for (int k = 0; k < kAttnTile; ++k) {
            const forge::u32x4 w0 = *(LdsCell*) &kt[k][d * 8], w1 = *(LdsCell*) &kt[k][d * 8 + 4];
            const u32 w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            p[k] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) p[k] = fdot2(q[i], w[i], p[k]);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) fold<8>(p[k], p[k + 16], (u32) d);
#pragma unroll
        for (int k = 0; k < 8; ++k) fold<4>(p[k], p[k + 8], (u32) d);
#pragma unroll
        for (int k = 0; k < 4; ++k) fold<2>(p[k], p[k + 4], (u32) d);
#pragma unroll
        for (int k = 0; k < 2; ++k) fold<1>(p[k], p[k + 2], (u32) d);
        const float l0 = kb < nk ? p[0] : -3.0e38f, l1 = kb + 1 < nk ? p[1] : -3.0e38f;
        float top = fmaxf(l0, l1);
        top = fmaxf(top, xlanef<8>(top));
        top = fmaxf(top, xlanef<4>(top));
        top = fmaxf(top, xlanef<2>(top));
        top = fmaxf(top, xlanef<1>(top));
        const float mn = fmaxf(m, top), al = expn(m - mn), e0 = kb < nk ? expn(l0 - mn) : 0.f, e1 = kb + 1 < nk ? expn(l1 - mn) : 0.f;
        float ts = e0 + e1;
        ts += xlanef<8>(ts);
        ts += xlanef<4>(ts);
        ts += xlanef<2>(ts);
        ts += xlanef<1>(ts);
        l = l * al + ts;
        m = mn;
        pt16[h][kb] = e0;
        pt16[h][kb + 1] = e1;
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] *= al;
        lds_barrier();
#pragma unroll 4
        for (int k = 0; k < kAttnTile; ++k) {
            const float pk = pt16[h][k];
            const forge::u32x4 w0 = *(LdsCell*) &vt[k][d * 8], w1 = *(LdsCell*) &vt[k][d * 8 + 4];
            const u32 w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const forge::ops::half2 v = __builtin_bit_cast(forge::ops::half2, w[e]);
                o[2 * e] = fmaf(pk, (float) v.x, o[2 * e]);
                o[2 * e + 1] = fmaf(pk, (float) v.y, o[2 * e + 1]);
            }
        }
    }
    const float il = l > 0.f ? rcpn(l) : 0.f;
    const Gptr<f32x4> op = (Gptr<f32x4>) (uni_g(out_) + (size_t) t * (kAttnHeads * kHeadDim) + h * kHeadDim + d * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = f32x4{o[4 * i] * il, o[4 * i + 1] * il, o[4 * i + 2] * il, o[4 * i + 3] * il};
}

}
