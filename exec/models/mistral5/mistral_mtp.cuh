#pragma once
#include "mistral_kernels.cuh"

namespace forge::mistral::ops {

FORGE_FI float m5_gumbel(u64 seed, u32 pos, u32 id) {
    u64 x = seed + 0x9E3779B97F4A7C15ull * (u64) (pos + 1u);
    x ^= (u64) id * 0xC2B2AE3D27D4EB4Full;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    x += 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    const u64 m = x >> 11;
    const float t = m < (1ull << 52) ? -logf(((float) m + 0.5f) * 1.1102230246251565e-16f)
                                     : -log1pf(-(((float) ((1ull << 53) - 1ull - m) + 0.5f) * 1.1102230246251565e-16f));
    return -logf(t);
}

__global__ void __launch_bounds__(256)
k_hot_head_m5(const u32* W_, const float* S_, const float* x_, float* y_, int rows) {
    __shared__ float wred[8];
    const Gptr<const f32x4> x = (Gptr<const f32x4>) uni_g(x_);
    const int tid = (int) threadIdx.x, wave = tid >> 5, lane = lane_id();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const f32x4 v = x[tid + i * 256];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    sum = forge::ops::team_sum<8>(sum, wave, (LdsReal*) wred);
    const int r = rfl((int) blockIdx.x) * 8 + wave;
    if (r >= rfl(rows)) return;
    const Gptr<const forge::u32x4> w = (Gptr<const forge::u32x4>) uni_g(W_) + (size_t) r * (size_t) (kDim / 16);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kDim / 512; ++i) {
        const int p = lane + i * 32;
        const forge::u32x4 v = w[p];
        const u32 d[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const f32x4 a = x[p * 4 + q];
            acc = fmaf((float) (d[q] & 255u), a.x, acc);
            acc = fmaf((float) ((d[q] >> 8) & 255u), a.y, acc);
            acc = fmaf((float) ((d[q] >> 16) & 255u), a.z, acc);
            acc = fmaf((float) (d[q] >> 24), a.w, acc);
        }
    }
    acc = wsum32(acc);
    if (lane == 0) uni_g(y_)[r] = fmaf(-128.f, sum, acc) * uni_g(S_)[r];
}

FORGE_FI void m5_take_best(float v, u32 s, float& v1, u32& s1, float& v2) {
    if (v > v1) {
        v2 = v1;
        v1 = v;
        s1 = s;
    } else if (v > v2) {
        v2 = v;
    }
}

FORGE_FI void m5_fold_best(LdsReal* a1, LdsReal* a2, LdsWord* as, int tid) {
#pragma nounroll
    for (int w = 128; w > 0; w >>= 1) {
        if (tid < w) {
            const float p = a1[tid], q = a1[tid + w], p2 = a2[tid], q2 = a2[tid + w];
            const float lo = q > p ? p : q, up = p2 > q2 ? p2 : q2;
            if (q > p) {
                a1[tid] = q;
                as[tid] = as[tid + w];
            }
            a2[tid] = lo > up ? lo : up;
        }
        lds_barrier();
    }
}

constexpr int kPickLds = 768;
constexpr u32 kPickOver = 2u;
FORGE_JOB void hot_pick_job(const Spot& spot, const float* L_, const u32* ids_, const u32* E_, float* xe_, u32* res_, int n_, u32 seed_lo, u32 seed_hi, u32 pos, float inv_t, float cut, int noise,
                            u32* told_, u32 serial, u32* stop_, float bar) {
    LdsReal* const best1 = (LdsReal*) spot.lds;
    LdsReal* const best2 = best1 + 256;
    LdsWord* const bests = spot.lds + 512;
    const Gptr<const float> L = uni_g(L_);
    const Gptr<const u32> ids = uni_g(ids_);
    const int tid = spot.tid, n = rfl(n_);
    float v1 = -3.0e38f, v2 = -3.0e38f;
    u32 s1 = 0u;
    for (int i = tid; i < n; i += 256) m5_take_best(L[i], (u32) i, v1, s1, v2);
    best1[tid] = v1;
    best2[tid] = v2;
    bests[tid] = s1;
    lds_barrier();
    m5_fold_best(best1, best2, bests, tid);
    if (rfl(noise)) {
        const u64 seed = (u64) seed_hi << 32 | seed_lo;
        const float floor = best1[0] * inv_t + cut;
        lds_barrier();
        v1 = v2 = -3.0e38f;
        s1 = 0u;
        for (int i = tid; i < n; i += 256) {
            const float v = L[i] * inv_t;
            if (v >= floor) m5_take_best(v + m5_gumbel(seed, pos, ids[i]), (u32) i, v1, s1, v2);
        }
        best1[tid] = v1;
        best2[tid] = v2;
        bests[tid] = s1;
        lds_barrier();
        m5_fold_best(best1, best2, bests, tid);
    }
    const u32 slot = bests[0];
    const Gptr<u32> res = uni_g(res_), stop = uni_g(stop_), told = uni_g(told_);
    if (tid == 0) {
        const float lead = best1[0] - best2[0];
        const u32 token = ids[slot], gap = m5_f2u(lead);
        const bool over = !stop_ || !(lead >= bar);
#ifndef FORGE_LANES
        forge::tp::stv((forge::tp::V*) res, token);
        forge::tp::stv((forge::tp::V*) (res + 1), gap);
        FENCE;
        if (over && stop_) (void) atomicCAS((u32*) stop, 0u, kPickOver);
        if (over && told_) forge::tp::stv((forge::tp::V*) told, serial);
        FENCE;
#else
        res[0] = token;
        res[1] = gap;
        if (over && stop_) (void) atomicCAS((u32*) stop, 0u, kPickOver);
        if (over && told_) told[0] = serial;
#endif
    }
    const Gptr<const forge::u32x4> e = (Gptr<const forge::u32x4>) uni_g(E_) + (size_t) slot * (size_t) (kDim / 8);
    const Gptr<f32x4> xe = (Gptr<f32x4>) uni_g(xe_);
    for (int i = tid; i < kDim / 8; i += 256) {
        const forge::u32x4 v = e[i];
        xe[2 * i] = f32x4{m5_u2f(v.x << 16), m5_u2f(v.x & 0xFFFF0000u), m5_u2f(v.y << 16), m5_u2f(v.y & 0xFFFF0000u)};
        xe[2 * i + 1] = f32x4{m5_u2f(v.z << 16), m5_u2f(v.z & 0xFFFF0000u), m5_u2f(v.w << 16), m5_u2f(v.w & 0xFFFF0000u)};
    }
}

__global__ void __launch_bounds__(256)
k_hot_pick_m5(const float* L_, const u32* ids_, const u32* E_, float* xe_, u32* res_, int n_, u32 seed_lo, u32 seed_hi, u32 pos, float inv_t, float cut, int noise, u32* told, u32 serial, u32* stop, float bar) {
    __shared__ u32 lds[kPickLds];
    hot_pick_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, L_, ids_, E_, xe_, res_, n_, seed_lo, seed_hi, pos, inv_t, cut, noise, told, serial, stop, bar);
}

constexpr int kPickScoutLds = 784;
constexpr int kPickScoutMost = 1024;

FORGE_FI float m5_holds_t1(float gap, float share, float most, float spread) {
    const float g = gap < 0.f ? 0.f : (gap > 6.f ? 6.f : gap);
    return m5_sigm(-0.55f + 0.90f * g + 0.12f * share + 0.45f * most - 0.22f * spread);
}

FORGE_JOB void hot_pick_scout_job(const Spot& spot, const float* vals_, const int* cand_ids_, const int* cand_cnt_,
                                  const u32* hot_ids_, const u32* E_, float* xe_, u32* res_,
                                  u32 seed_lo, u32 seed_hi, u32 pos, float inv_t, float cut, float lean,
                                  int noise, int surv, int depth_at, u32* told_, u32 serial, u32* stop_, float bar) {
    LdsReal* const best1 = (LdsReal*) spot.lds;
    LdsReal* const best2 = best1 + 256;
    LdsWord* const bests = spot.lds + 512;
    const Gptr<const float> vals = uni_g(vals_);
    const Gptr<const int> cids = uni_g(cand_ids_), ccnt = uni_g(cand_cnt_);
    const Gptr<const u32> hids = uni_g(hot_ids_);
    const int tid = spot.tid, wave = tid >> 5;
    const int raw_n = cand_cnt_ ? rfl(ccnt[0]) : 0;
    const int n = raw_n < 0 ? 0 : (raw_n > kPickScoutMost ? kPickScoutMost : raw_n);
    float v1 = -3.0e38f, v2 = -3.0e38f;
    u32 s1 = 0u;
    for (int i = tid; i < n; i += 256) m5_take_best(vals[i], (u32) i, v1, s1, v2);
    best1[tid] = v1;
    best2[tid] = v2;
    bests[tid] = s1;
    lds_barrier();
    m5_fold_best(best1, best2, bests, tid);
    const float max_l = best1[0];
    const float raw_lead = best2[0] > -1.0e30f ? (max_l - best2[0]) : 20.f;
    float tot_w = 1.f, tot_wv = 0.f;
    const int noisy = rfl(noise);
    const int use_surv = rfl(surv);
    const int dep_at = rfl(depth_at);
    if (noisy && n > 0) {
        const u64 seed = (u64) seed_hi << 32 | seed_lo;
        const float floor = max_l * inv_t + cut;
        lds_barrier();
        v1 = v2 = -3.0e38f;
        s1 = 0u;
        float sw = 0.f, swv = 0.f;
        for (int i = tid; i < n; i += 256) {
            const float lv = vals[i];
            if (lv * inv_t >= floor) {
                const u32 slot_i = (u32) cids[i];
                const float v = lean * (lv - max_l) * inv_t;
                const float w = expn(v);
                sw += w;
                swv = fmaf(w, v, swv);
                m5_take_best(v + m5_gumbel(seed, pos, hids[slot_i]), (u32) i, v1, s1, v2);
            }
        }
        best1[tid] = v1;
        best2[tid] = v2;
        bests[tid] = s1;
        lds_barrier();
        m5_fold_best(best1, best2, bests, tid);
        tot_w = forge::ops::team_sum<8>(sw, wave, (LdsReal*) (spot.lds + 768));
        tot_wv = forge::ops::team_sum<8>(swv, wave, (LdsReal*) (spot.lds + 776));
    }
    const u32 win_i = n > 0 && bests[0] < (u32) n ? bests[0] : 0u;
    const u32 slot = n > 0 ? (u32) cids[win_i] : 0u;
    const Gptr<u32> res = uni_g(res_), stop = uni_g(stop_), told = uni_g(told_);
    if (tid == 0) {
        const u32 token = hids[slot];
        float metric = -1.f, cum = 0.f, step_p = 0.f;
        if (n > 0) {
            if (!noisy) {
                metric = cum = step_p = raw_lead;
            } else {
                const float g_gap = best2[0] > -1.0e30f ? (best1[0] - best2[0]) : 20.f;
                if (!use_surv) {
                    metric = cum = step_p = g_gap;
                } else {
                    const float z_safe = fmaxf(tot_w, 1e-30f);
                    const float log_z = logf(z_safe);
                    const float most = rcpn(z_safe);
                    const float v_win = lean * (vals[win_i] - max_l) * inv_t;
                    const float share = v_win - log_z;
                    const float spread = fmaxf(0.f, log_z - tot_wv * most);
                    step_p = m5_holds_t1(g_gap, share, most, spread);
                    float prev_c = 1.f;
                    if (dep_at > 0) {
#ifndef FORGE_LANES
                        prev_c = m5_u2f(forge::tp::ldv((forge::tp::V*) (res - 2)));
#else
                        prev_c = m5_u2f(res[-2]);
#endif
                    }
                    cum = prev_c * step_p;
                    metric = cum;
                }
            }
        }
        const bool over = !stop_ || !(metric >= bar);
#ifndef FORGE_LANES
        forge::tp::stv((forge::tp::V*) res, token);
        forge::tp::stv((forge::tp::V*) (res + 1), m5_f2u(metric));
        forge::tp::stv((forge::tp::V*) (res + 2), m5_f2u(cum));
        forge::tp::stv((forge::tp::V*) (res + 3), m5_f2u(step_p));
        FENCE;
        if (over && stop_) (void) atomicCAS((u32*) stop, 0u, kPickOver);
        if (over && told_) forge::tp::stv((forge::tp::V*) told, serial);
        FENCE;
#else
        res[0] = token;
        res[1] = m5_f2u(metric);
        res[2] = m5_f2u(cum);
        res[3] = m5_f2u(step_p);
        if (over && stop_) (void) atomicCAS((u32*) stop, 0u, kPickOver);
        if (over && told_) told[0] = serial;
#endif
    }
    const Gptr<const forge::u32x4> e = (Gptr<const forge::u32x4>) uni_g(E_) + (size_t) slot * (size_t) (kDim / 8);
    const Gptr<f32x4> xe = (Gptr<f32x4>) uni_g(xe_);
    for (int i = tid; i < kDim / 8; i += 256) {
        const forge::u32x4 v = e[i];
        xe[2 * i] = f32x4{m5_u2f(v.x << 16), m5_u2f(v.x & 0xFFFF0000u), m5_u2f(v.y << 16), m5_u2f(v.y & 0xFFFF0000u)};
        xe[2 * i + 1] = f32x4{m5_u2f(v.z << 16), m5_u2f(v.z & 0xFFFF0000u), m5_u2f(v.w << 16), m5_u2f(v.w & 0xFFFF0000u)};
    }
}

__global__ void __launch_bounds__(256)
k_hot_pick_scout_m5(const float* vals_, const int* cand_ids_, const int* cand_cnt_, const u32* hot_ids_, const u32* E_, float* xe_, u32* res_,
                    u32 seed_lo, u32 seed_hi, u32 pos, float inv_t, float cut, float lean, int noise, int surv, int depth_at, u32* told, u32 serial, u32* stop, float bar) {
    __shared__ u32 lds[kPickScoutLds];
    hot_pick_scout_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, vals_, cand_ids_, cand_cnt_, hot_ids_, E_, xe_, res_,
                       seed_lo, seed_hi, pos, inv_t, cut, lean, noise, surv, depth_at, told, serial, stop, bar);
}

FORGE_JOB void add_job(const Spot& spot, float* x_, const float* a_, const float* b_, int n) {
    const Gptr<f32x4> x = (Gptr<f32x4>) uni_g(x_);
    const Gptr<const f32x4> a = (Gptr<const f32x4>) uni_g(a_), b = (Gptr<const f32x4>) uni_g(b_);
    const int i = rfl(spot.job) * 256 + spot.tid;
    if (i >= (rfl(n) >> 2)) return;
    const f32x4 v = x[i], p = a[i], q = b_ ? b[i] : f32x4{0.f, 0.f, 0.f, 0.f};
    x[i] = f32x4{v.x + p.x + q.x, v.y + p.y + q.y, v.z + p.z + q.z, v.w + p.w + q.w};
}
__global__ void __launch_bounds__(256)
k_add_m5(float* x_, const float* a_, const float* b_, int n) {
    add_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, x_, a_, b_, n);
}

}
