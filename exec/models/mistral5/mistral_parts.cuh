#pragma once
#include "mistral_kernels.cuh"

namespace forge::mistral::ops {

FORGE_FI u32 host_word(const u32* p) {
#ifndef FORGE_LANES
    return forge::tp::ldv((forge::tp::V*) uni_g(p));
#else
    return *p;
#endif
}
FORGE_FI u32 host_word_each(const u32* p) {
#ifndef FORGE_LANES
    return forge::tp::ldv(const_cast<u32*>(p));
#else
    return *p;
#endif
}
FORGE_JOB bool wait_part_job(const Spot&, const u32* flag, u32 want, u32 max_ticks, const u32* late) {
    if (lane_id() != 0) return true;
#ifndef FORGE_LANES
    const u64 t0 = forge::tp::rtc();
    for (u32 i = 1u; (int32_t) (host_word(flag) - want) < 0; ++i) {
        if ((i & 63u) == 0u && (forge::tp::rtc() - t0 > (u64) max_ticks || host_word(late) != 0u)) return false;
        __builtin_amdgcn_s_sleep(1);
    }
    return true;
#else
    (void) max_ticks;
    (void) late;
    return (int32_t) (host_word(flag) - want) >= 0;
#endif
}

__global__ void __launch_bounds__(32)
k_wait_part_m5(const u32* flag_, u32 want, u32 max_ticks, u32* late_) {
    if (!wait_part_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, flag_, want, max_ticks, late_) && !host_word(late_)) uni_g(late_)[0] = want;
}

enum Order : int { kOrderRows, kOrderMains, kOrderEager, kOrderSteps, kOrderRound, kOrderWords, kOrderFrom, kOrderSize = 8 };

__global__ void __launch_bounds__(32)
k_gate_m5(const u32* go, u32 key, u32 max_ticks, const u32* told_, u32* order_) {
    const int i = (int) threadIdx.x;
    bool open = true;
#ifndef FORGE_LANES
    if (i == 0) {
        const u64 from = forge::tp::rtc();
        while (host_word(go) != key) {
            if (forge::tp::rtc() - from > (u64) max_ticks) {
                open = false;
                break;
            }
            __builtin_amdgcn_s_sleep(127);
        }
    }
    open = forge::ops::ballot(!open) == 0u;
#else
    open = *go == key;
    (void) max_ticks;
#endif
    if (i < 2 * kOrderSize) uni_g(order_)[i] = open ? host_word_each(told_ + i) : 0u;
}

__global__ void __launch_bounds__(256)
k_fetch_m5(const u32* order_, const u32* from_, u32* to_, int apart) {
    const Gptr<const u32> order = uni_g(order_), from = uni_g(from_);
    const Gptr<u32> to = uni_g(to_);
    const u32 at = blockIdx.x * 256u + threadIdx.x;
#pragma unroll
    for (u32 part = 0; part < 2u; ++part)
        if (at < order[part * kOrderSize + kOrderWords]) to[part * (u32) apart + at] = from[order[part * kOrderSize + kOrderFrom] + at];
}

__global__ void __launch_bounds__(256)
k_ring_table_m5(const u32* table_, const u32* late_, u32* out_, int words) {
    const Gptr<const u32> table = uni_g(table_);
    const Gptr<u32> out = uni_g(out_);
    const bool here = host_word(late_) == 0u;
    for (int i = (int) (blockIdx.x * 256u + threadIdx.x), n = rfl(words); i < n; i += (int) gridDim.x * 256) out[i] = here ? table[i] : forge::ops::kNotHeld;
}

constexpr int kNumTaps = 5;

FORGE_JOB void capture_tap_job(const Spot& spot, const float* R_, float* taps_, int tap_idx, int active_rows, float a0, float a1, float a2) {
    const int b = rfl(spot.job);
    const int ar = rfl(active_rows);
    const int ti = rfl(tap_idx);
    if (b >= ar) return;
    constexpr int kDim4 = kDim / 4;
    const Gptr<const f32x4> R = (Gptr<const f32x4>)uni_g(R_);
    const Gptr<f32x4> dst = (Gptr<f32x4>)uni_g(taps_) + ((size_t)b * (size_t)kNumTaps + (size_t)ti) * (size_t)kDim4;
    const size_t base = (size_t)(b * kStreams) * (size_t)kDim4;
    for (int i = spot.tid; i < kDim4; i += 256) {
        const f32x4 s0 = R[base + (size_t)i];
        const f32x4 s1 = R[base + (size_t)kDim4 + (size_t)i];
        const f32x4 s2 = R[base + (size_t)(2 * kDim4) + (size_t)i];
        dst[i] = f32x4{
            fmaf(a2, s2.x, fmaf(a1, s1.x, a0 * s0.x)),
            fmaf(a2, s2.y, fmaf(a1, s1.y, a0 * s0.y)),
            fmaf(a2, s2.z, fmaf(a1, s1.z, a0 * s0.z)),
            fmaf(a2, s2.w, fmaf(a1, s1.w, a0 * s0.w))};
    }
}

__global__ void __launch_bounds__(256)
k_capture_tap_m5(const float* R_, float* taps_, int tap_idx, int active_rows, float a0, float a1, float a2) {
    capture_tap_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, R_, taps_, tap_idx, active_rows, a0, a1, a2);
}

#if FORGE_M5_KV8
FORGE_JOB void kvstore_paged_job(const Spot& spot, const float* kv_, const float* ik_, u32* curK_, u32* curV_, u32* curIK_, u32* poolK_, u32* poolV_, u32* poolIK_, const int* write_slots_, int T, int ks, int iks, int hd, int idxd) {
    const int d2 = spot.tid, t = rfl(spot.job);
    if (t >= rfl(T)) return;
    const int slot = uni_g(write_slots_)[t], hdim = rfl(hd), idim = rfl(idxd);
    const Gptr<const float> kv = uni_g(kv_) + (size_t) t * (size_t) rfl(ks) + (size_t) (d2 * 2), ik = uni_g(ik_) + (size_t) t * (size_t) rfl(iks) + (size_t) (d2 * 2);
    const bool kh = d2 * 2 < hdim, ih = d2 * 2 < idim;
    const M5Kv8 kp = m5_kv8_pair(kh ? kv[0] : 0.f, kh ? kv[1] : 0.f);
    const M5Kv8 vp = m5_kv8_pair(kh ? kv[hdim] : 0.f, kh ? kv[hdim + 1] : 0.f);
    const M5Kv8 ip = m5_kv8_pair(ih ? ik[0] : 0.f, ih ? ik[1] : 0.f);
    if (kh) {
        m5_kv8_put(uni_g(curK_) + (size_t) t * kKRow, d2, kp, kHeadDim);
        m5_kv8_put(uni_g(curV_) + (size_t) t * kKRow, d2, vp, kHeadDim);
        if (slot >= 0) {
            m5_kv8_put(uni_g(poolK_) + (size_t) slot * kKRow, d2, kp, kHeadDim);
            m5_kv8_put(uni_g(poolV_) + (size_t) slot * kKRow, d2, vp, kHeadDim);
        }
    }
    if (ih) {
        m5_kv8_put(uni_g(curIK_) + (size_t) t * kIKRow, d2, ip, kIdxDim);
        if (slot >= 0) m5_ik_page_put(uni_g(poolIK_), (size_t) slot, d2, ip);
    }
}
#else
FORGE_JOB void kvstore_paged_job(const Spot& spot, const float* kv_, const float* ik_, u32* curK_, u32* curV_, u32* curIK_, u32* poolK_, u32* poolV_, u32* poolIK_, const int* write_slots_, int T, int ks, int iks, int hd, int idxd) {
    const Gptr<const float> kv = uni_g(kv_), ik = uni_g(ik_);
    const Gptr<u32> curK = uni_g(curK_), curV = uni_g(curV_), curIK = uni_g(curIK_);
    const Gptr<u32> poolK = uni_g(poolK_), poolV = uni_g(poolV_), poolIK = uni_g(poolIK_);
    const Gptr<const int> ws = uni_g(write_slots_);
    const int d2 = spot.tid, t = rfl(spot.job);
    const int nt = rfl(T), kstr = rfl(ks), ikstr = rfl(iks), hdim = rfl(hd), idim = rfl(idxd);
    if (t >= nt) return;
    const int slot = ws[t];
    if (d2 * 2 < hdim) {
        const size_t kbase = (size_t)t * (size_t)kstr + (size_t)(d2 * 2);
        const u32 kp = m5_f32_to_bf16(kv[kbase]) | (m5_f32_to_bf16(kv[kbase + 1]) << 16);
        const u32 vp = m5_f32_to_bf16(kv[kbase + hdim]) | (m5_f32_to_bf16(kv[kbase + hdim + 1]) << 16);
        const size_t row_off = (size_t)t * (size_t)(hdim / 2) + (size_t)d2;
        curK[row_off] = kp;
        curV[row_off] = vp;
        if (slot >= 0) {
            const size_t p_off = (size_t)slot * (size_t)(hdim / 2) + (size_t)d2;
            poolK[p_off] = kp;
            poolV[p_off] = vp;
        }
    }
    if (d2 * 2 < idim) {
        const size_t ibase = (size_t)t * (size_t)ikstr + (size_t)(d2 * 2);
        const u32 ip = m5_f32_to_bf16(ik[ibase]) | (m5_f32_to_bf16(ik[ibase + 1]) << 16);
        curIK[(size_t)t * (size_t)(idim / 2) + (size_t)d2] = ip;
        if (slot >= 0) {
            poolIK[(size_t)slot * (size_t)(idim / 2) + (size_t)d2] = ip;
        }
    }
}
#endif

__global__ void __launch_bounds__(256)
k_kvstore_paged_m5(const float* kv_, const float* ik_, u32* curK_, u32* curV_, u32* curIK_,
                   u32* poolK_, u32* poolV_, u32* poolIK_, const int* write_slots_,
                   int T, int ks, int iks, int hd, int idxd) {
    kvstore_paged_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, kv_, ik_, curK_, curV_, curIK_, poolK_, poolV_, poolIK_, write_slots_, T, ks, iks, hd, idxd);
}

FORGE_JOB void idx_score_paged_job(const Spot& spot, const float* q_, const float* wp_, const u32* poolIK_, const u32* curIK_, const u32* page_table_, const u32* anc_, float* scores_, int active_rows, int committed_len, int qs, int wps, int cap, int gx, float wscale) {
    const Gptr<const float> qin = uni_g(q_), wp = uni_g(wp_);
    const Gptr<const u32> poolIK = uni_g(poolIK_), curIK = uni_g(curIK_);
    const Gptr<const u32> pt = uni_g(page_table_), anc = uni_g(anc_);
    const Gptr<float> scores = uni_g(scores_);
    const int job = rfl(spot.job), gxc = rfl(gx);
    const int y = job / gxc, bx = job % gxc;
    const int tid = spot.tid;
    const int ar = rfl(active_rows), cl = rfl(committed_len);
    if (y >= ar) return;
    const int warp = tid >> 5, lane = lane_id();
    const int half = lane >> 4, sub = lane & 15;
    const int slot = warp * 2 + half;

    const Gptr<const float> wr = wp + (size_t)y * (size_t)wps;
    const float rw0 = wr[0] * wscale, rw1 = wr[1] * wscale, rw2 = wr[2] * wscale, rw3 = wr[3] * wscale;

    const Gptr<const float> qr = qin + (size_t)y * (size_t)qs + (size_t)(sub * 8);
    f32x4 rq0[kIdxHeads], rq1[kIdxHeads];
#pragma unroll
    for (int hh = 0; hh < kIdxHeads; ++hh) {
        const Gptr<const f32x4> qh4 = (Gptr<const f32x4>)(qr + hh * kIdxDim);
        rq0[hh] = qh4[0];
        rq1[hh] = qh4[1];
    }

    const int n_total = cl + ar;
    const u32 ym = anc[y];
    const Gptr<float> out_row = scores + (size_t)y * (size_t)cap;
    for (int m = 0; m < 16; ++m) {
        if (bx * 256 + m * 16 + warp * 2 >= n_total) break;
        const int jp = bx * 256 + m * 16 + slot;
        bool valid = jp < n_total;
        Gptr<const u32> kp = poolIK;
        if (valid) {
            if (jp < cl) {
                const size_t phys = (size_t)pt[jp >> 6] * 64u + (size_t)(jp & 63);
                kp = poolIK + phys * kIKRow;
            } else {
                const int j = jp - cl;
                if (((ym >> j) & 1u) == 0u) {
                    if (sub == 0) out_row[jp] = -__builtin_inff();
                    valid = false;
                } else {
                    kp = curIK + (size_t)j * kIKRow;
                }
            }
        }
#if FORGE_M5_KV8
        f32x4 k0 = {0.f, 0.f, 0.f, 0.f}, k1 = k0;
        if (valid) {
            if (jp < cl) m5_eight_page(poolIK, (size_t) pt[jp >> 6] * 64u + (size_t) (jp & 63), sub, k0, k1);
            else m5_eight(kp, sub, kIdxDim, k0, k1);
        }
#else
        const forge::u32x4 kv = valid
            ? *(Gptr<const forge::u32x4>)(kp + (size_t)(sub * 4))
            : forge::u32x4{0u, 0u, 0u, 0u};
        const f32x4 k0 = {m5_u2f(kv.x << 16), m5_u2f(kv.x & 0xFFFF0000u), m5_u2f(kv.y << 16), m5_u2f(kv.y & 0xFFFF0000u)};
        const f32x4 k1 = {m5_u2f(kv.z << 16), m5_u2f(kv.z & 0xFFFF0000u), m5_u2f(kv.w << 16), m5_u2f(kv.w & 0xFFFF0000u)};
#endif
        float d0 = fmaf(rq1[0].w, k1.w, fmaf(rq1[0].z, k1.z, fmaf(rq1[0].y, k1.y, fmaf(rq1[0].x, k1.x,
                   fmaf(rq0[0].w, k0.w, fmaf(rq0[0].z, k0.z, fmaf(rq0[0].y, k0.y, rq0[0].x * k0.x)))))));
        float d1 = fmaf(rq1[1].w, k1.w, fmaf(rq1[1].z, k1.z, fmaf(rq1[1].y, k1.y, fmaf(rq1[1].x, k1.x,
                   fmaf(rq0[1].w, k0.w, fmaf(rq0[1].z, k0.z, fmaf(rq0[1].y, k0.y, rq0[1].x * k0.x)))))));
        float d2 = fmaf(rq1[2].w, k1.w, fmaf(rq1[2].z, k1.z, fmaf(rq1[2].y, k1.y, fmaf(rq1[2].x, k1.x,
                   fmaf(rq0[2].w, k0.w, fmaf(rq0[2].z, k0.z, fmaf(rq0[2].y, k0.y, rq0[2].x * k0.x)))))));
        float d3 = fmaf(rq1[3].w, k1.w, fmaf(rq1[3].z, k1.z, fmaf(rq1[3].y, k1.y, fmaf(rq1[3].x, k1.x,
                   fmaf(rq0[3].w, k0.w, fmaf(rq0[3].z, k0.z, fmaf(rq0[3].y, k0.y, rq0[3].x * k0.x)))))));
        d0 = m5_sum16(d0);
        d1 = m5_sum16(d1);
        d2 = m5_sum16(d2);
        d3 = m5_sum16(d3);
        if (sub == 0 && valid) {
            float sc = 0.f;
            if (d0 > 0.f) sc = fmaf(rw0, d0, sc);
            if (d1 > 0.f) sc = fmaf(rw1, d1, sc);
            if (d2 > 0.f) sc = fmaf(rw2, d2, sc);
            if (d3 > 0.f) sc = fmaf(rw3, d3, sc);
            out_row[jp] = sc;
        }
    }
}

__global__ void __launch_bounds__(256)
k_idx_score_paged_m5(const float* q_, const float* wp_, const u32* poolIK_, const u32* curIK_,
                     const u32* page_table_, const u32* anc_, float* scores_,
                     int active_rows, int committed_len, int qs, int wps, int cap, int gx, float wscale) {
    idx_score_paged_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, q_, wp_, poolIK_, curIK_, page_table_, anc_, scores_, active_rows, committed_len, qs, wps, cap, gx, wscale);
}

FORGE_JOB void idx_select_paged_job(const Spot& spot, const float* scores_, const u32* anc_, int* sel_, int* nsel_, int active_rows, int committed_len, int cap, int topk) {
    LdsWord* const hist = (LdsWord*) (spot.lds);
    LdsWord* const cgt = (LdsWord*) (spot.lds + 256);
    LdsWord* const ceq = (LdsWord*) (spot.lds + 256 + 256);
    LdsWord& prefix = *(LdsWord*) (spot.lds + 256 + 256 + 256);
    LdsWord& mask = *(LdsWord*) (spot.lds + 256 + 256 + 256 + 1);
    LdsWord& want = *(LdsWord*) (spot.lds + 256 + 256 + 256 + 1 + 1);
    LdsWord& total_gt = *(LdsWord*) (spot.lds + 256 + 256 + 256 + 1 + 1 + 1);
    const Gptr<const float> scores = uni_g(scores_);
    const Gptr<const u32> anc = uni_g(anc_);
    const Gptr<int> sel = uni_g(sel_), nsel = uni_g(nsel_);
    const int tid = spot.tid, y = rfl(spot.job);
    const int ar = rfl(active_rows), cl = rfl(committed_len), tk = rfl(topk);
    if (y >= ar) return;
    const u32 amask = anc[y] & ((ar >= 32) ? 0xFFFFFFFFu : ((1u << ar) - 1u));
    const int n_valid = cl + (int)__builtin_popcount(amask);
    Gptr<int> out = sel + (size_t)y * (size_t)tk;
    if (n_valid <= tk) {
        for (int i = tid; i < cl; i += 256) out[i] = i;
        if (tid == 0) {
            int pos = cl;
            for (int j = 0; j < ar; ++j) {
                if ((amask >> j) & 1u) out[pos++] = cl + j;
            }
            nsel[y] = pos;
        }
        return;
    }
    const int n = cl + ar;
    const Gptr<const float> sc = scores + (size_t)y * (size_t)cap;
    if (tid == 0) {
        prefix = 0u;
        mask = 0u;
        want = (u32)tk;
    }
    lds_barrier();
    for (int pass = 3; pass >= 0; --pass) {
        hist[tid] = 0u;
        lds_barrier();
        const u32 pf = prefix, mk = mask;
        for (int i = tid; i < n; i += 256) {
            const u32 k = m5_ordk(sc[i]);
            if ((k & mk) == pf) (void)__hip_atomic_fetch_add((LdsWord*)&hist[(k >> (pass * 8)) & 255u], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        lds_barrier();
        m5_radix_step((LdsWord*)hist, (LdsWord*)&prefix, (LdsWord*)&mask, (LdsWord*)&want, pass, tid);
        lds_barrier();
    }
    const u32 thr = prefix, need_eq = want;
    const int len = (n + 255) / 256;
    const int lo = tid * len, hi = (lo + len < n) ? lo + len : n;
    u32 g = 0u, q = 0u;
    for (int i = lo; i < hi; ++i) {
        const u32 k = m5_ordk(sc[i]);
        g += k > thr ? 1u : 0u;
        q += k == thr ? 1u : 0u;
    }
    cgt[tid] = g;
    ceq[tid] = q;
    lds_barrier();
    m5_scan256_pair((LdsWord*)cgt, (LdsWord*)ceq, (LdsWord*)&total_gt, tid);
    lds_barrier();
    u32 og = cgt[tid], oq = ceq[tid];
    const u32 tg = total_gt;
    for (int i = lo; i < hi; ++i) {
        const u32 k = m5_ordk(sc[i]);
        if (k > thr) {
            if (og < (u32)tk) out[og] = i;
            ++og;
        } else if (k == thr) {
            if (oq < need_eq && tg + oq < (u32)tk) out[tg + oq] = i;
            ++oq;
        }
    }
    if (tid == 0) nsel[y] = tk;
}

__global__ void __launch_bounds__(256)
k_idx_select_paged_m5(const float* scores_, const u32* anc_, int* sel_, int* nsel_,
                      int active_rows, int committed_len, int cap, int topk) {
    __shared__ u32 lds[256 + 256 + 256 + 1 + 1 + 1 + 1];
    idx_select_paged_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, scores_, anc_, sel_, nsel_, active_rows, committed_len, cap, topk);
}

constexpr int kIdxBandCap = 16384;
constexpr int kIdxMultiLds = 4 * 512 + 4 * 4 + 4 * 256;

FORGE_JOB void idx_zero_job(const Spot& spot, u32* hist_, u32* state_, int active_rows, int topk) {
    const Gptr<u32> hist = uni_g(hist_), state = uni_g(state_);
    const int tid = spot.tid, ar = rfl(active_rows), tk = rfl(topk);
    for (int i = tid; i < ar * 256; i += 256) hist[i] = 0u;
    if (tid < ar * 8) {
        const int f = tid & 7;
        state[tid] = f == 2 ? (u32) tk : 0u;
    }
}

__global__ void __launch_bounds__(256)
k_idx_zero_m5(u32* hist_, u32* state_, int active_rows, int topk) {
    idx_zero_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, hist_, state_, active_rows, topk);
}

FORGE_JOB void idx_score_multi_job(const Spot& spot, const float* q_, const float* wp_, const u32* poolIK_, const u32* curIK_,
                                   const u32* page_table_, const u32* anc_, float* scores_, u32* hist_,
                                   int active_rows, int committed_len, int qs, int wps, int cap, float wscale) {
    LdsReal* const lq = (LdsReal*) spot.lds;
    LdsReal* const lrw = lq + 2048;
    LdsWord* const lhist = spot.lds + 2064;
    const Gptr<const float> qin = uni_g(q_), wp = uni_g(wp_);
    const Gptr<const u32> poolIK = uni_g(poolIK_), curIK = uni_g(curIK_);
    const Gptr<const u32> pt = uni_g(page_table_), anc = uni_g(anc_);
    const Gptr<float> scores = uni_g(scores_);
    const int bx = rfl(spot.job), tid = spot.tid;
    const int ar = rfl(active_rows), cl = rfl(committed_len), qstr = rfl(qs), wpstr = rfl(wps), sc_cap = rfl(cap);
    const bool do_hist = hist_ != nullptr;
    const int total_q = ar * 512;
    for (int i = tid; i < total_q; i += 256) lq[i] = qin[(size_t) (i >> 9) * (size_t) qstr + (size_t) (i & 511)];
    if (tid < ar * 4) lrw[tid] = wp[(size_t) (tid >> 2) * (size_t) wpstr + (size_t) (tid & 3)] * wscale;
    if (do_hist) {
        for (int y = 0; y < ar; ++y) lhist[y * 256 + tid] = 0u;
    }
    lds_barrier();

    const int warp = tid >> 5, lane = lane_id();
    const int half = lane >> 4, sub = lane & 15;
    const int slot = warp * 2 + half;
    const int n_total = cl + ar;
    constexpr int U = 4;
#pragma nounroll
    for (int m0 = 0; m0 < 16; m0 += U) {
        if (bx * 256 + m0 * 16 + warp * 2 >= n_total) break;
        const int pg = bx * 4 + (m0 >> 2);
        const size_t from = (size_t) pt[pg * 64 < cl ? pg : 0] * 64u;
#if FORGE_M5_KV8
        f32x4 key[U][2];
#else
        forge::u32x4 key[U];
#endif
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int jp = bx * 256 + (m0 + u) * 16 + slot, j = jp < n_total ? jp - cl : 0;
#if FORGE_M5_KV8
            if (jp < cl) m5_eight_page(poolIK, from + (size_t) (jp & 63), sub, key[u][0], key[u][1]);
            else m5_eight(curIK + (size_t) j * kIKRow, sub, kIdxDim, key[u][0], key[u][1]);
#else
            const Gptr<const u32> kp = jp < cl ? poolIK + (from + (size_t) (jp & 63)) * kIKRow : curIK + (size_t) j * kIKRow;
            key[u] = *(Gptr<const forge::u32x4>) (kp + (size_t) (sub * 4));
#endif
        }
#pragma nounroll
        for (int y = 0; y < ar; ++y) {
            float q[kIdxHeads][8], w[kIdxHeads];
#pragma unroll
            for (int hh = 0; hh < kIdxHeads; ++hh) {
                w[hh] = lrw[y * 4 + hh];
#pragma unroll
                for (int e = 0; e < 8; ++e) q[hh][e] = lq[y * 512 + hh * kIdxDim + sub * 8 + e];
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int jp = bx * 256 + (m0 + u) * 16 + slot;
#if FORGE_M5_KV8
                const f32x4 k0 = key[u][0], k1 = key[u][1];
#else
                const forge::u32x4 kv = key[u];
                const f32x4 k0 = {m5_u2f(kv.x << 16), m5_u2f(kv.x & 0xFFFF0000u), m5_u2f(kv.y << 16), m5_u2f(kv.y & 0xFFFF0000u)};
                const f32x4 k1 = {m5_u2f(kv.z << 16), m5_u2f(kv.z & 0xFFFF0000u), m5_u2f(kv.w << 16), m5_u2f(kv.w & 0xFFFF0000u)};
#endif
                float sc = 0.f;
#pragma unroll
                for (int hh = 0; hh < kIdxHeads; ++hh) {
                    const float d = m5_sum16(fmaf(q[hh][7], k1.w, fmaf(q[hh][6], k1.z, fmaf(q[hh][5], k1.y, fmaf(q[hh][4], k1.x,
                                    fmaf(q[hh][3], k0.w, fmaf(q[hh][2], k0.z, fmaf(q[hh][1], k0.y, q[hh][0] * k0.x))))))));
                    if (d > 0.f) sc = fmaf(w[hh], d, sc);
                }
                if (sub == 0 && jp < n_total) {
                    const bool masked = jp >= cl && (((anc[y] >> (jp - cl)) & 1u) == 0u);
                    const float out_sc = masked ? -__builtin_inff() : sc;
                    scores[(size_t) y * (size_t) sc_cap + (size_t) jp] = out_sc;
                    if (do_hist) (void) __hip_atomic_fetch_add((LdsWord*) &lhist[y * 256 + (int) (m5_ordk(out_sc) >> 24)], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
                }
            }
        }
    }
    if (do_hist) {
        lds_barrier();
        for (int y = 0; y < ar; ++y) {
            const u32 c = lhist[y * 256 + tid];
            if (c) (void) atomicAdd(hist_ + y * 256 + tid, c);
        }
    }
}

__global__ void __launch_bounds__(256)
k_idx_score_multi_m5(const float* q_, const float* wp_, const u32* poolIK_, const u32* curIK_,
                     const u32* page_table_, const u32* anc_, float* scores_, u32* hist_,
                     int active_rows, int committed_len, int qs, int wps, int cap, float wscale) {
    __shared__ u32 lds[kIdxMultiLds];
    idx_score_multi_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, q_, wp_, poolIK_, curIK_, page_table_, anc_, scores_, hist_, active_rows, committed_len, qs, wps, cap, wscale);
}

FORGE_JOB void idx_pick_byte_job(const Spot& spot, u32* hist_, u32* state_, int active_rows, int pass) {
    LdsWord* const lhist = spot.lds;
    LdsWord& prefix = *(spot.lds + 256);
    LdsWord& mask = *(spot.lds + 257);
    LdsWord& want = *(spot.lds + 258);
    const Gptr<u32> hist = uni_g(hist_), state = uni_g(state_);
    const int y = rfl(spot.job), tid = spot.tid, ar = rfl(active_rows), p = rfl(pass);
    if (y >= ar) return;
    lhist[tid] = hist[y * 256 + tid];
    hist[y * 256 + tid] = 0u;
    if (tid == 0) {
        prefix = state[y * 8 + 0];
        mask = state[y * 8 + 1];
        want = state[y * 8 + 2];
    }
    lds_barrier();
    m5_radix_step(lhist, &prefix, &mask, &want, p, tid);
    lds_barrier();
    if (tid == 0) {
        state[y * 8 + 0] = prefix;
        state[y * 8 + 1] = mask;
        state[y * 8 + 2] = want;
        if (p == 2) {
            state[y * 8 + 3] = 0u;
            state[y * 8 + 4] = 0u;
        }
    }
}

__global__ void __launch_bounds__(256)
k_idx_pick_byte_m5(u32* hist_, u32* state_, int active_rows, int pass) {
    __shared__ u32 lds[260];
    idx_pick_byte_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, hist_, state_, active_rows, pass);
}

FORGE_JOB void idx_hist_byte_job(const Spot& spot, const float* scores_, const u32* state_, u32* hist_, int active_rows, int n_total, int cap, int teams, int pass) {
    LdsWord* const lhist = spot.lds;
    const Gptr<const float> scores = uni_g(scores_);
    const Gptr<const u32> state = uni_g(state_);
    const int job = rfl(spot.job), tm = rfl(teams), ar = rfl(active_rows), n = rfl(n_total), sc_cap = rfl(cap), p = rfl(pass);
    const int y = job / tm, t = job % tm, tid = spot.tid;
    if (y >= ar) return;
    lhist[tid] = 0u;
    lds_barrier();
    const u32 pf = state[y * 8 + 0], mk = state[y * 8 + 1];
    const Gptr<const float> sc = scores + (size_t) y * (size_t) sc_cap;
    const int step = tm * 256;
    for (int i = t * 256 + tid; i < n; i += step) {
        const u32 k = m5_ordk(sc[i]);
        if ((k & mk) == pf) (void) __hip_atomic_fetch_add((LdsWord*) &lhist[(k >> (p * 8)) & 255u], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    lds_barrier();
    const u32 c = lhist[tid];
    if (c) (void) atomicAdd(hist_ + y * 256 + tid, c);
}

__global__ void __launch_bounds__(256)
k_idx_hist_byte_m5(const float* scores_, const u32* state_, u32* hist_, int active_rows, int n_total, int cap, int teams, int pass) {
    __shared__ u32 lds[256];
    idx_hist_byte_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, scores_, state_, hist_, active_rows, n_total, cap, teams, pass);
}

FORGE_JOB void idx_band_filter_job(const Spot& spot, const float* scores_, u32* state_, int* sel_, int* band_idx_, u32* band_key_,
                                   int active_rows, int n_total, int cap, int topk, int teams) {
    const Gptr<const float> scores = uni_g(scores_);
    const Gptr<u32> state = uni_g(state_);
    const Gptr<int> sel = uni_g(sel_), bidx = uni_g(band_idx_);
    const Gptr<u32> bkey = uni_g(band_key_);
    const int job = rfl(spot.job), tm = rfl(teams), ar = rfl(active_rows), n = rfl(n_total), sc_cap = rfl(cap), tk = rfl(topk);
    const int y = job / tm, t = job % tm, tid = spot.tid;
    if (y >= ar) return;
    const u32 pf = state[y * 8 + 0], mk = state[y * 8 + 1];
    const Gptr<const float> sc = scores + (size_t) y * (size_t) sc_cap;
    Gptr<int> out = sel + (size_t) y * (size_t) tk;
    Gptr<int> bi = bidx + (size_t) y * (size_t) kIdxBandCap;
    Gptr<u32> bk = bkey + (size_t) y * (size_t) kIdxBandCap;
    const int step = tm * 256;
    for (int i = t * 256 + tid; i < n; i += step) {
        const u32 k = m5_ordk(sc[i]);
        const u32 hi = k & mk;
        if (hi > pf) {
            const u32 pos = atomicAdd(state_ + y * 8 + 3, 1u);
            if (pos < (u32) tk) out[pos] = i;
        } else if (hi == pf) {
            const u32 pos = atomicAdd(state_ + y * 8 + 4, 1u);
            if (pos < (u32) kIdxBandCap) {
                bi[pos] = i;
                bk[pos] = k;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_idx_band_filter_m5(const float* scores_, u32* state_, int* sel_, int* band_idx_, u32* band_key_,
                     int active_rows, int n_total, int cap, int topk, int teams) {
    idx_band_filter_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, scores_, state_, sel_, band_idx_, band_key_, active_rows, n_total, cap, topk, teams);
}

FORGE_JOB void idx_finish_job(const Spot& spot, const float* scores_, const u32* state_, const int* band_idx_, const u32* band_key_,
                              int* sel_, int* nsel_, int active_rows, int n_total, int cap, int topk) {
    LdsWord* const hist = spot.lds;
    LdsWord* const cgt = spot.lds + 256;
    LdsWord* const ceq = spot.lds + 512;
    LdsWord& prefix = *(spot.lds + 768);
    LdsWord& mask = *(spot.lds + 769);
    LdsWord& want = *(spot.lds + 770);
    LdsWord& total_gt = *(spot.lds + 771);
    const Gptr<const float> scores = uni_g(scores_);
    const Gptr<const u32> state = uni_g(state_), bkey = uni_g(band_key_);
    const Gptr<const int> bidx = uni_g(band_idx_);
    const Gptr<int> sel = uni_g(sel_), nsel = uni_g(nsel_);
    const int tid = spot.tid, y = rfl(spot.job);
    const int ar = rfl(active_rows), n = rfl(n_total), sc_cap = rfl(cap), tk = rfl(topk);
    if (y >= ar) return;
    const u32 pf0 = state[y * 8 + 0], mk0 = state[y * 8 + 1];
    const u32 gt = state[y * 8 + 3], eq = state[y * 8 + 4];
    const u32 need = (u32) tk > gt ? (u32) tk - gt : 0u;
    if (need == 0u) {
        if (tid == 0) nsel[y] = tk;
        return;
    }
    Gptr<int> out = sel + (size_t) y * (size_t) tk;
    if (tid == 0) {
        prefix = pf0;
        mask = mk0;
        want = need;
    }
    lds_barrier();
    if (eq <= (u32) kIdxBandCap) {
        const Gptr<const int> bi = bidx + (size_t) y * (size_t) kIdxBandCap;
        const Gptr<const u32> bk = bkey + (size_t) y * (size_t) kIdxBandCap;
        const int neq = (int) eq;
        for (int pass = 1; pass >= 0; --pass) {
            hist[tid] = 0u;
            lds_barrier();
            const u32 pf = prefix, mk = mask;
            for (int i = tid; i < neq; i += 256) {
                const u32 k = bk[i];
                if ((k & mk) == pf) (void) __hip_atomic_fetch_add((LdsWord*) &hist[(k >> (pass * 8)) & 255u], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            }
            lds_barrier();
            m5_radix_step(hist, &prefix, &mask, &want, pass, tid);
            lds_barrier();
        }
        const u32 thr = prefix, need_eq = want;
        const int len = (neq + 255) / 256;
        const int lo = tid * len, hi = (lo + len < neq) ? lo + len : neq;
        u32 g = 0u, q = 0u;
        for (int i = lo; i < hi; ++i) {
            const u32 k = bk[i];
            g += k > thr ? 1u : 0u;
            q += k == thr ? 1u : 0u;
        }
        cgt[tid] = g;
        ceq[tid] = q;
        lds_barrier();
        m5_scan256_pair(cgt, ceq, &total_gt, tid);
        lds_barrier();
        const u32 tg = total_gt;
        const u32 total_eq = ceq[255] + (tid == 255 ? q : 0u);
        if (tid == 255) want = total_eq;
        lds_barrier();
        const bool tie_cut = want > need_eq;
        u32 og = cgt[tid], oq = ceq[tid];
        for (int i = lo; i < hi; ++i) {
            const u32 k = bk[i];
            if (k > thr) {
                if (gt + og < (u32) tk) out[gt + og] = bi[i];
                ++og;
            } else if (!tie_cut && k == thr) {
                if (oq < need_eq && gt + tg + oq < (u32) tk) out[gt + tg + oq] = bi[i];
                ++oq;
            }
        }
        if (tie_cut) {
            lds_barrier();
            const Gptr<const float> sc = scores + (size_t) y * (size_t) sc_cap;
            const int slen = (n + 255) / 256;
            const int slo = tid * slen, shi = (slo + slen < n) ? slo + slen : n;
            u32 sq = 0u;
            for (int i = slo; i < shi; ++i) sq += m5_ordk(sc[i]) == thr ? 1u : 0u;
            cgt[tid] = 0u;
            ceq[tid] = sq;
            lds_barrier();
            m5_scan256_pair(cgt, ceq, &total_gt, tid);
            lds_barrier();
            u32 soq = ceq[tid];
            for (int i = slo; i < shi; ++i) {
                if (m5_ordk(sc[i]) == thr) {
                    if (soq < need_eq && gt + tg + soq < (u32) tk) out[gt + tg + soq] = i;
                    ++soq;
                }
            }
        }
    } else {
        const Gptr<const float> sc = scores + (size_t) y * (size_t) sc_cap;
        for (int pass = 1; pass >= 0; --pass) {
            hist[tid] = 0u;
            lds_barrier();
            const u32 pf = prefix, mk = mask;
            for (int i = tid; i < n; i += 256) {
                const u32 k = m5_ordk(sc[i]);
                if ((k & mk) == pf) (void) __hip_atomic_fetch_add((LdsWord*) &hist[(k >> (pass * 8)) & 255u], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            }
            lds_barrier();
            m5_radix_step(hist, &prefix, &mask, &want, pass, tid);
            lds_barrier();
        }
        const u32 thr = prefix, need_eq = want;
        const int len = (n + 255) / 256;
        const int lo = tid * len, hi = (lo + len < n) ? lo + len : n;
        u32 g = 0u, q = 0u;
        for (int i = lo; i < hi; ++i) {
            const u32 k = m5_ordk(sc[i]);
            if ((k & mk0) == pf0) {
                g += k > thr ? 1u : 0u;
                q += k == thr ? 1u : 0u;
            }
        }
        cgt[tid] = g;
        ceq[tid] = q;
        lds_barrier();
        m5_scan256_pair(cgt, ceq, &total_gt, tid);
        lds_barrier();
        u32 og = cgt[tid], oq = ceq[tid];
        const u32 tg = total_gt;
        for (int i = lo; i < hi; ++i) {
            const u32 k = m5_ordk(sc[i]);
            if ((k & mk0) == pf0) {
                if (k > thr) {
                    if (gt + og < (u32) tk) out[gt + og] = i;
                    ++og;
                } else if (k == thr) {
                    if (oq < need_eq && gt + tg + oq < (u32) tk) out[gt + tg + oq] = i;
                    ++oq;
                }
            }
        }
    }
    if (tid == 0) nsel[y] = tk;
}

__global__ void __launch_bounds__(256)
k_idx_finish_m5(const float* scores_, const u32* state_, const int* band_idx_, const u32* band_key_,
                int* sel_, int* nsel_, int active_rows, int n_total, int cap, int topk) {
    __shared__ u32 lds[772];
    idx_finish_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, scores_, state_, band_idx_, band_key_, sel_, nsel_, active_rows, n_total, cap, topk);
}

constexpr int kAttnLds = 2 * kIdxTopK + 7 * kHeadDim + 16;
FORGE_JOB void attn_paged_job(const Spot& spot, const float* q_, const u32* poolK_, const u32* poolV_, const u32* curK_, const u32* curV_, const u32* page_table_, const int* sel_, const int* nsel_, float* out_, int active_rows, int committed_len, int qs, int os, int topk, int nheads, float scale) {
    constexpr int BLOCKS = kIdxTopK / 256, U = 8;
    constexpr u32 CUR = 0x80000000u;
    LdsWord* const where = spot.lds;
    LdsReal* const lg = (LdsReal*) (spot.lds + kIdxTopK);
    LdsReal* const po = (LdsReal*) (spot.lds + 2 * kIdxTopK);
    LdsReal* const wred = (LdsReal*) (spot.lds + 2 * kIdxTopK + 7 * kHeadDim);
    const int job = rfl(spot.job), nh = rfl(nheads);
    const int y = job / nh, h = job % nh;
    const int tid = spot.tid;
    const int cl = rfl(committed_len);
    if (y >= rfl(active_rows)) return;
    const int ns = uni_g(nsel_)[y];
    const Gptr<const int> row_sel = uni_g(sel_) + (size_t) y * (size_t) rfl(topk);
    const Gptr<const u32> pt = uni_g(page_table_);
    const int stripe = tid >> 5, chunk = tid & 31;
    const Gptr<const f32x4> q4 = (Gptr<const f32x4>) (uni_g(q_) + (size_t) y * (size_t) rfl(qs) + (size_t) (h * kHeadDim + chunk * 8));
    const f32x4 q0 = q4[0], q1 = q4[1];

    u32 at[BLOCKS];
#pragma unroll
    for (int b = 0; b < BLOCKS; ++b) {
        const int s = stripe + 8 * chunk + 256 * b;
        at[b] = (u32) row_sel[s];
        if (s >= ns) at[b] = 0u;
    }
#pragma unroll
    for (int b = 0; b < BLOCKS; ++b) {
        const bool kept = (int) at[b] < cl;
        const u32 page = pt[kept ? at[b] >> 6 : 0u];
        where[stripe * 256 + chunk + 32 * b] = kept ? page * 64u + (at[b] & 63u) : CUR | (at[b] - (u32) cl);
    }

    const int mine = rfl((ns - stripe + 7) >> 3);
#if FORGE_M5_KV8
    const auto seek = [&](int i, const u32* pool_, const u32* cur_, u32x2 (&v)[U], float (&f)[U]) {
        const Gptr<const u32> pool = uni_g(pool_), cur = uni_g(cur_);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const u32 w = (u32) rfl((int) where[stripe * 256 + (i + u < mine ? i + u : 0)]);
            const Gptr<const u32> from = (w & CUR ? cur : pool) + (size_t) (w & ~CUR) * kKRow;
            v[u] = *(Gptr<const u32x2>) (from + (size_t) (chunk * 2));
            f[u] = m5_kv8_unit((from[kHeadDim / 4 + (chunk >> 4)] >> (((chunk >> 2) & 3) * 8)) & 255u);
        }
    };
    float lmax = -3.0e38f;
#pragma nounroll
    for (int i = 0; i < mine; i += U) {
        u32x2 k[U];
        float kf[U];
        seek(i, poolK_, curK_, k, kf);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float e[8];
            m5_e4m3x4_raw(k[u].x, e[0], e[1], e[2], e[3]);
            m5_e4m3x4_raw(k[u].y, e[4], e[5], e[6], e[7]);
            float dot = q0.x * (e[0] * kf[u]);
            dot = fmaf(q0.y, e[1] * kf[u], dot);
            dot = fmaf(q0.z, e[2] * kf[u], dot);
            dot = fmaf(q0.w, e[3] * kf[u], dot);
            dot = fmaf(q1.x, e[4] * kf[u], dot);
            dot = fmaf(q1.y, e[5] * kf[u], dot);
            dot = fmaf(q1.z, e[6] * kf[u], dot);
            dot = fmaf(q1.w, e[7] * kf[u], dot);
            const float l = wsum32(dot) * scale;
            if (i + u < mine) {
                lmax = fmaxf(lmax, l);
                if (chunk == 0) lg[stripe + 8 * (i + u)] = l;
            }
        }
    }
#else
    const auto seek = [&](int i, const u32* pool_, const u32* cur_, forge::u32x4 (&v)[U]) {
        const Gptr<const u32> pool = uni_g(pool_), cur = uni_g(cur_);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const u32 w = (u32) rfl((int) where[stripe * 256 + (i + u < mine ? i + u : 0)]);
            const Gptr<const u32> from = (w & CUR ? cur : pool) + (size_t) (w & ~CUR) * (kHeadDim / 2);
            v[u] = *(Gptr<const forge::u32x4>) (from + (size_t) (chunk * 4));
        }
    };
    float lmax = -3.0e38f;
#pragma nounroll
    for (int i = 0; i < mine; i += U) {
        forge::u32x4 k[U];
        seek(i, poolK_, curK_, k);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float dot = q0.x * m5_u2f(k[u].x << 16);
            dot = fmaf(q0.y, m5_u2f(k[u].x & 0xFFFF0000u), dot);
            dot = fmaf(q0.z, m5_u2f(k[u].y << 16), dot);
            dot = fmaf(q0.w, m5_u2f(k[u].y & 0xFFFF0000u), dot);
            dot = fmaf(q1.x, m5_u2f(k[u].z << 16), dot);
            dot = fmaf(q1.y, m5_u2f(k[u].z & 0xFFFF0000u), dot);
            dot = fmaf(q1.z, m5_u2f(k[u].w << 16), dot);
            dot = fmaf(q1.w, m5_u2f(k[u].w & 0xFFFF0000u), dot);
            const float l = wsum32(dot) * scale;
            if (i + u < mine) {
                lmax = fmaxf(lmax, l);
                if (chunk == 0) lg[stripe + 8 * (i + u)] = l;
            }
        }
    }
#endif
    if (chunk == 0) wred[stripe] = lmax;
    lds_barrier();
    float m = wred[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, wred[i]);

    float sum = 0.f;
    for (int s = tid; s < ns; s += 256) {
        const float w = expn(lg[s] - m);
        lg[s] = w;
        sum += w;
    }
    sum = wsum32(sum);
    if (chunk == 0) wred[8 + stripe] = sum;
    lds_barrier();
    float den = wred[8];
#pragma unroll
    for (int i = 1; i < 8; ++i) den += wred[8 + i];
    const float inv_d = den > 0.f ? rcpn(den) : 0.f;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if FORGE_M5_KV8
#pragma nounroll
    for (int i = 0; i < mine; i += U) {
        u32x2 v[U];
        float vf[U];
        seek(i, poolV_, curV_, v, vf);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float p = i + u < mine ? (float) lg[stripe + 8 * (i + u)] : 0.f;
            float e[8];
            m5_e4m3x4_raw(v[u].x, e[0], e[1], e[2], e[3]);
            m5_e4m3x4_raw(v[u].y, e[4], e[5], e[6], e[7]);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(p, e[j] * vf[u], acc[j]);
        }
    }
#else
#pragma nounroll
    for (int i = 0; i < mine; i += U) {
        forge::u32x4 v[U];
        seek(i, poolV_, curV_, v);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float p = i + u < mine ? (float) lg[stripe + 8 * (i + u)] : 0.f;
            acc[0] = fmaf(p, m5_u2f(v[u].x << 16), acc[0]);
            acc[1] = fmaf(p, m5_u2f(v[u].x & 0xFFFF0000u), acc[1]);
            acc[2] = fmaf(p, m5_u2f(v[u].y << 16), acc[2]);
            acc[3] = fmaf(p, m5_u2f(v[u].y & 0xFFFF0000u), acc[3]);
            acc[4] = fmaf(p, m5_u2f(v[u].z << 16), acc[4]);
            acc[5] = fmaf(p, m5_u2f(v[u].z & 0xFFFF0000u), acc[5]);
            acc[6] = fmaf(p, m5_u2f(v[u].w << 16), acc[6]);
            acc[7] = fmaf(p, m5_u2f(v[u].w & 0xFFFF0000u), acc[7]);
        }
    }
#endif
    if (stripe > 0) {
        LdsReal* dst = (LdsReal*)&po[(stripe - 1) * kHeadDim + chunk * 8];
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = acc[e];
    }
    lds_barrier();
    if (stripe == 0) {
#pragma unroll
        for (int s = 0; s < 7; ++s) {
            const LdsReal* src = (const LdsReal*)&po[s * kHeadDim + chunk * 8];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += src[e];
        }
        Gptr<f32x4> out4 = (Gptr<f32x4>)(uni_g(out_) + (size_t)y * (size_t)rfl(os) + (size_t)(h * kHeadDim + chunk * 8));
        out4[0] = f32x4{acc[0] * inv_d, acc[1] * inv_d, acc[2] * inv_d, acc[3] * inv_d};
        out4[1] = f32x4{acc[4] * inv_d, acc[5] * inv_d, acc[6] * inv_d, acc[7] * inv_d};
    }
}

__global__ void __launch_bounds__(256)
k_attn_paged_m5(const float* q_, const u32* poolK_, const u32* poolV_, const u32* curK_, const u32* curV_,
                const u32* page_table_, const int* sel_, const int* nsel_, float* out_,
                int active_rows, int committed_len, int qs, int os, int topk, int nheads, float scale) {
    __shared__ u32 lds[kAttnLds];
    attn_paged_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, q_, poolK_, poolV_, curK_, curV_, page_table_, sel_, nsel_, out_, active_rows, committed_len, qs, os, topk, nheads, scale);
}

FORGE_FI f32x4 mad4(float a, f32x4 x, f32x4 y) { return f32x4{fmaf(a, x.x, y.x), fmaf(a, x.y, y.y), fmaf(a, x.z, y.z), fmaf(a, x.w, y.w)}; }
FORGE_FI float sq4(f32x4 x, float acc) { return fmaf(x.w, x.w, fmaf(x.z, x.z, fmaf(x.y, x.y, fmaf(x.x, x.x, acc)))); }

FORGE_JOB void turn_job(const Spot& spot, float* R_, const float* u_, const float* u2_, float* o0_, const float* g0_, float* o1_, const float* g1_, float w0, float w1, float w2, float k0, float k1, float k2, float a0, float a1, float a2, float b0, float b1, float b2, int T, int two_in, int two_out, float eps) {
    LdsReal* const red = (LdsReal*) (spot.lds);
    LdsReal* const red2 = (LdsReal*) (spot.lds + 8);
    constexpr int D4 = kDim / 4;
    static_assert(D4 == 3 * 256);
    const int t = rfl(spot.job), tid = spot.tid, w = tid >> 5;
    if (t >= rfl(T)) return;
    const bool in2 = rfl(two_in) != 0, out2 = rfl(two_out) != 0;
    const Gptr<f32x4> R = (Gptr<f32x4>) uni_g(R_) + (size_t) t * (kStreams * D4);
    const Gptr<const f32x4> u = (Gptr<const f32x4>) uni_g(u_) + (size_t) t * D4, v = (Gptr<const f32x4>) uni_g(u2_) + (size_t) t * D4;
    f32x4 x0[3], x1[3];
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        const f32x4 r0 = R[i], r1 = R[D4 + i], r2 = R[2 * D4 + i];
        f32x4 x = u[i];
        if (in2) x += v[i];
        const f32x4 n0 = mad4(k0, r0, w0 * x), n1 = mad4(k1, r1, w1 * x), n2 = mad4(k2, r2, w2 * x);
        R[i] = n0;
        R[D4 + i] = n1;
        R[2 * D4 + i] = n2;
        x0[k] = mad4(a2, n2, mad4(a1, n1, a0 * n0));
        s0 = sq4(x0[k], s0);
        x1[k] = x0[k];
        if (out2) {
            x1[k] = mad4(b2, n2, mad4(b1, n1, b0 * n0));
            s1 = sq4(x1[k], s1);
        }
    }
    s0 = rsqn(forge::ops::team_sum<8>(s0, w, (LdsReal*) red) * (1.f / (float) kDim) + eps);
    if (out2) s1 = rsqn(forge::ops::team_sum<8>(s1, w, (LdsReal*) red2) * (1.f / (float) kDim) + eps);
    const Gptr<const f32x4> g0 = (Gptr<const f32x4>) uni_g(g0_), g1 = (Gptr<const f32x4>) uni_g(g1_);
    const Gptr<f32x4> o0 = (Gptr<f32x4>) uni_g(o0_) + (size_t) t * D4, o1 = (Gptr<f32x4>) uni_g(o1_) + (size_t) t * D4;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        o0[i] = x0[k] * s0 * g0[i];
        if (out2) o1[i] = x1[k] * s1 * g1[i];
    }
}

__global__ void __launch_bounds__(256)
k_turn_m5(float* R_, const float* u_, const float* u2_, float* o0_, const float* g0_, float* o1_, const float* g1_,
          float w0, float w1, float w2, float k0, float k1, float k2, float a0, float a1, float a2, float b0, float b1, float b2,
          int T, int two_in, int two_out, float eps) {
    __shared__ u32 lds[8 + 8];
    turn_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, R_, u_, u2_, o0_, g0_, o1_, g1_, w0, w1, w2, k0, k1, k2, a0, a1, a2, b0, b1, b2, T, two_in, two_out, eps);
}

FORGE_JOB void take_route_job(const Spot& spot, const u32* pick_, const u32* weight_, const u32* lat_, u32* pick_to_, u32* weight_to_, u32* lat_to_, int n_pick, int n_lat) {
    const Gptr<const u32> pick = uni_g(pick_), weight = uni_g(weight_), lat = uni_g(lat_);
    const Gptr<u32> pick_to = uni_g(pick_to_), weight_to = uni_g(weight_to_), lat_to = uni_g(lat_to_);
    const int np = rfl(n_pick), nl = rfl(n_lat), i = rfl(spot.job) * 256 + spot.tid;
    if (i < np) {
        pick_to[i] = pick[i];
        weight_to[i] = weight[i];
    }
    if (i < nl) lat_to[i] = lat[i];
}

__global__ void __launch_bounds__(256)
k_take_route_m5(const u32* pick_, const u32* weight_, const u32* lat_, u32* pick_to_, u32* weight_to_, u32* lat_to_, int n_pick, int n_lat) {
    take_route_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, pick_, weight_, lat_, pick_to_, weight_to_, lat_to_, n_pick, n_lat);
}

__global__ void __launch_bounds__(256)
k_rows_from_columns_m5(const u32* src_, u32* dst_, int plane_a) {
    constexpr int kCodes = kExpHidden * kLatent / 16, kAux = kExpHidden * kLatent / 128, kGroups = kExpHidden / 32;
    const Gptr<const u32> src = uni_g(src_);
    const Gptr<u32> dst = uni_g(dst_);
    const int i = rfl((int) blockIdx.x) * 256 + (int) threadIdx.x;
    const auto byte = [&](int at) { return (src[at >> 2] >> ((at & 3) * 8)) & 255u; };
    if (i < kCodes) {
        dst[i] = src[i];
    } else if (i < 2 * kCodes) {
        const int n = i - kCodes, r = n / (kExpHidden / 16), q = n % (kExpHidden / 16);
        const int row = (r >> 5) * 8 + (r & 7), shift = ((r >> 3) & 3) * 2, c = (q >> 3) * 128 + (q & 7) * 4;
        u32 word = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int g = 0; g < 4; ++g)
                word |= ((byte(kCodes * 4 + (c + g * 32 + b) * (kLatent / 4) + row) >> shift) & 3u) << (b * 8 + g * 2);
        dst[i] = word;
    } else if (rfl(plane_a) && i < 2 * kCodes + 2 * kAux + 64) {
        const int n = i - 2 * kCodes - kAux;
        if (n < 0 || n >= kAux) {
            dst[i] = src[i];
            return;
        }
        const int r = n / (kGroups / 4), g = (n % (kGroups / 4)) * 4, at = (2 * kCodes + kAux) * 4;
        dst[i] = byte(at + g * kLatent + r) | byte(at + (g + 1) * kLatent + r) << 8 | byte(at + (g + 2) * kLatent + r) << 16 | byte(at + (g + 3) * kLatent + r) << 24;
    }
}

FORGE_JOB void patch_table_job(int i, const u32* list_, u32* table_, int n) {
    const Gptr<const u32> list = uni_g(list_);
    const Gptr<u32> table = uni_g(table_);
    if (i >= rfl(n)) return;
    const u32 key = list[i * 3], a = list[i * 3 + 1], b = list[i * 3 + 2];
    table[key * 2u] = a;
    table[key * 2u + 1u] = b;
}
__global__ void __launch_bounds__(32)
k_patch_table_m5(const u32* list_, u32* table_, int n) {
    patch_table_job(rfl((int) blockIdx.x) * 32 + (int) threadIdx.x, list_, table_, n);
}

__global__ void __launch_bounds__(256)
k_sum_parts_m5(const float* hub_, const float* twin_, const float* third_, const float* cpu_, float* out_, int n, float scale) {
    const Gptr<const float> h = uni_g(hub_), tw = uni_g(twin_), th = uni_g(third_), c = uni_g(cpu_);
    const Gptr<float> out = uni_g(out_);
    const int i = rfl((int) blockIdx.x) * 256 + (int) threadIdx.x;
    if (i < rfl(n)) out[i] = (h[i] + tw[i] + th[i] + c[i]) * scale;
}

FORGE_JOB void meet_parts_job(const Spot& spot, const float* hub_, const float* twin_, const float* third_, const float* cpu_, const float* g_, float* out_, int T, int three, float scale, float eps) {
    LdsReal* const red = (LdsReal*) (spot.lds);
    constexpr int D4 = kLatent / 4;
    static_assert(D4 <= 256);
    const int t = rfl(spot.job), i = spot.tid;
    if (t >= rfl(T)) return;
    const size_t at = (size_t) t * D4;
    f32x4 x = f32x4{0.f, 0.f, 0.f, 0.f};
    if (i < D4) {
        x = ((Gptr<const f32x4>) uni_g(hub_))[at + i] + ((Gptr<const f32x4>) uni_g(twin_))[at + i];
        if (rfl(three)) x += ((Gptr<const f32x4>) uni_g(third_))[at + i];
        x = scale * (x + ((Gptr<const f32x4>) uni_g(cpu_))[at + i]);
    }
    const float k = rsqn(forge::ops::team_sum<8>(sq4(x, 0.f), i >> 5, (LdsReal*) red) * (1.f / (float) kLatent) + eps);
    if (i < D4) ((Gptr<f32x4>) uni_g(out_))[at + i] = x * k * ((Gptr<const f32x4>) uni_g(g_))[i];
}

__global__ void __launch_bounds__(256)
k_meet_parts_m5(const float* hub_, const float* twin_, const float* third_, const float* cpu_, const float* g_, float* out_, int T, int three, float scale, float eps) {
    __shared__ u32 lds[8];
    meet_parts_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, hub_, twin_, third_, cpu_, g_, out_, T, three, scale, eps);
}

}
