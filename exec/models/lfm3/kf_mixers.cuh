#pragma once
#include "kf_rdna2.cuh"

namespace kf {

enum MixerKind : int {
    KF_MIXER_ATTN_I8 = 0,
    KF_MIXER_ATTN_F16 = 1,
    KF_MIXER_DELTANET = 2,
    KF_MIXER_KDA = 3
};

constexpr float kLog2e = 1.44269504f;
constexpr float kNegInf = -1.0e30f;

KF_FI float kf_sigm(float x) { return kf_rcp(1.0f + kf_exp2(-x * kLog2e)); }
KF_FI float kf_softcap(float x, float cap) {
    const float two_over = 2.0f * kLog2e / cap;
    return cap * (1.0f - 2.0f * kf_rcp(1.0f + kf_exp2(x * two_over)));
}
KF_FI u32 kf_pack_f16x2(float a, float b) {
    const f16x2 h = {(_Float16)a, (_Float16)b};
    return __builtin_bit_cast(u32, h);
}

template <int HD, int QH, int KVH, int WV, bool SLIDING, bool SOFTCAP, int GH = 1>
__global__ void __launch_bounds__(WV * 32) KF_WAVES_PER_EU(8, 16) kf_attn_flash_i8(
    const i8* Q_i8_, const float* Q_scale_, const i8* K_i8_, const float* K_scale_,
    const i8* V_i8_, const float* V_scale_, float* out_,
    int seq_len, int q_pos, int window, float sm_scale, float cap_val,
    float* part_ml_ = nullptr, int splits = 1) {
    static_assert((HD == 64 || HD == 128 || HD == 256) && QH % KVH == 0 && (QH / KVH) % GH == 0 && (WV == 4 || WV == 8));
    constexpr int QWORDS = HD / 4;
    constexpr int QW_PER_LANE = (HD == 64) ? 1 : (QWORDS / 32);
    constexpr int QGROUPS = QH / GH;

    alignas(16) __shared__ float lds_m_[WV * GH];
    alignas(16) __shared__ float lds_l_[WV * GH];
    alignas(16) __shared__ float lds_o_[WV * HD];
    Lptr<float> lm = (Lptr<float>)lds_m_;
    Lptr<float> ll = (Lptr<float>)lds_l_;
    Lptr<float> lo = (Lptr<float>)lds_o_;

    const int sp_cnt = splits > 1 ? kf_rfl(splits) : 1;
    const int bid = kf_rfl((int)blockIdx.x);
    const int sp = kf_rfl(bid % sp_cnt);
    const int rem = kf_rfl(bid / sp_cnt);
    const int qg = kf_rfl(rem % QGROUPS);
    const int b = kf_rfl(rem / QGROUPS);
    const int qh0 = qg * GH;
    const int kvh = qh0 / (QH / KVH);
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();

    Gptr<const u32> Q4 = (Gptr<const u32>)kf_glob(Q_i8_);
    Gptr<const u32> K4 = (Gptr<const u32>)kf_glob(K_i8_);
    Gptr<const u32> V4 = (Gptr<const u32>)kf_glob(V_i8_);
    Gptr<const float> Qs = kf_glob(Q_scale_);
    Gptr<const float> Ks = kf_glob(K_scale_);
    Gptr<const float> Vs = kf_glob(V_scale_);
    Gptr<float> out = kf_glob(out_);
    Gptr<float> part_ml = kf_glob(part_ml_);

    const int cur_pos = q_pos + b;
    const int full_end = cur_pos + 1 < seq_len ? cur_pos + 1 : seq_len;
    const int full_start = (SLIDING && window > 0 && (full_end - window > 0)) ? (full_end - window) : 0;
    const int span = full_end > full_start ? (full_end - full_start) : 0;
    const int t_start = full_start + (int)(((u64)span * (u64)sp) / (u64)sp_cnt);
    const int t_end = full_start + (int)(((u64)span * (u64)(sp + 1)) / (u64)sp_cnt);

    float q_sc[GH];
    u32 q_reg[GH][QW_PER_LANE];
#pragma unroll
    for (int h = 0; h < GH; ++h) {
        const int qh = qh0 + h;
        q_sc[h] = Qs[b * QH + qh] * sm_scale;
        if constexpr (HD == 64) {
            q_reg[h][0] = Q4[(size_t)(b * QH + qh) * 16u + (size_t)(lane & 15)];
        } else {
#pragma unroll
            for (int i = 0; i < QW_PER_LANE; ++i) {
                q_reg[h][i] = Q4[(size_t)(b * QH + qh) * (size_t)QWORDS + (size_t)(i * 32 + lane)];
            }
        }
    }

    float m_run[GH];
    float l_run[GH];
    float acc[GH][QW_PER_LANE * 4];
#pragma unroll
    for (int h = 0; h < GH; ++h) {
        m_run[h] = kNegInf;
        l_run[h] = 0.0f;
#pragma unroll
        for (int d = 0; d < QW_PER_LANE * 4; ++d) acc[h][d] = 0.0f;
    }

#pragma nounroll
    for (int t = t_start + w; t < t_end; t += WV) {
        const size_t kv_idx = (size_t)t * (size_t)KVH + (size_t)kvh;
        const float k_sc = Ks[kv_idx];
        const float v_sc = Vs[kv_idx];
        u32 kw[QW_PER_LANE];
        u32 vw[QW_PER_LANE];
        if constexpr (HD == 64) {
            const int idx16 = lane & 15;
            kw[0] = (lane < 16) ? K4[kv_idx * 16u + (size_t)idx16] : 0u;
            vw[0] = (lane < 16) ? V4[kv_idx * 16u + (size_t)idx16] : 0u;
        } else {
#pragma unroll
            for (int i = 0; i < QW_PER_LANE; ++i) {
                kw[i] = K4[kv_idx * (size_t)QWORDS + (size_t)(i * 32 + lane)];
                vw[i] = V4[kv_idx * (size_t)QWORDS + (size_t)(i * 32 + lane)];
            }
        }

        float vf[QW_PER_LANE * 4];
#pragma unroll
        for (int i = 0; i < QW_PER_LANE; ++i) {
            vf[i * 4 + 0] = (float)(i8)(vw[i] & 255u);
            vf[i * 4 + 1] = (float)(i8)((vw[i] >> 8) & 255u);
            vf[i * 4 + 2] = (float)(i8)((vw[i] >> 16) & 255u);
            vf[i * 4 + 3] = (float)(i8)(vw[i] >> 24);
        }

#pragma unroll
        for (int h = 0; h < GH; ++h) {
            int dot = 0;
            if constexpr (HD == 64) {
                if (lane < 16) dot = kf_dot4(q_reg[h][0], kw[0], 0);
                dot = kf_wsum32i(dot);
            } else {
#pragma unroll
                for (int i = 0; i < QW_PER_LANE; ++i) dot = kf_dot4(q_reg[h][i], kw[i], dot);
                dot = kf_wsum32i(dot);
            }
            float score = (float)dot * (q_sc[h] * k_sc);
            if constexpr (SOFTCAP) score = kf_softcap(score, cap_val);
            const float m_new = fmaxf(m_run[h], score);
            const float alpha = m_run[h] > -1.0e20f ? kf_exp2((m_run[h] - m_new) * kLog2e) : 0.0f;
            const float p_wt = kf_exp2((score - m_new) * kLog2e);
            l_run[h] = l_run[h] * alpha + p_wt;
            m_run[h] = m_new;
            const float pv_scale = p_wt * v_sc;
#pragma unroll
            for (int d = 0; d < QW_PER_LANE * 4; ++d) {
                acc[h][d] = fmaf(pv_scale, vf[d], acc[h][d] * alpha);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < GH; ++h) {
            lm[h * WV + w] = m_run[h];
            ll[h * WV + w] = l_run[h];
        }
    }

    const int total_rows = gridDim.x / (u32)sp_cnt * QGROUPS / QGROUPS;
    (void)total_rows;

#pragma unroll
    for (int h = 0; h < GH; ++h) {
        if constexpr (HD == 64) {
            if (lane < 16) {
#pragma unroll
                for (int c = 0; c < 4; ++c) lo[w * 64 + lane * 4 + c] = acc[h][c];
            }
        } else {
#pragma unroll
            for (int i = 0; i < QW_PER_LANE; ++i) {
#pragma unroll
                for (int c = 0; c < 4; ++c) lo[w * HD + (i * 32 + lane) * 4 + c] = acc[h][i * 4 + c];
            }
        }
        kf_lds_barrier();

        if (w == 0) {
            const int qh = qh0 + h;
            float m_all = lm[h * WV + 0];
#pragma unroll
            for (int i = 1; i < WV; ++i) m_all = fmaxf(m_all, lm[h * WV + i]);
            float l_all = 0.0f;
            float out_d[QW_PER_LANE * 4];
#pragma unroll
            for (int d = 0; d < QW_PER_LANE * 4; ++d) out_d[d] = 0.0f;
#pragma unroll
            for (int i = 0; i < WV; ++i) {
                const float li = ll[h * WV + i];
                const float mi = lm[h * WV + i];
                const float wi = (li > 0.0f && mi > -1.0e20f) ? kf_exp2((mi - m_all) * kLog2e) : 0.0f;
                l_all = fmaf(li, wi, l_all);
                if constexpr (HD == 64) {
                    if (lane < 16) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) out_d[c] = fmaf(lo[i * 64 + lane * 4 + c], wi, out_d[c]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < QW_PER_LANE; ++q) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) out_d[q * 4 + c] = fmaf(lo[i * HD + (q * 32 + lane) * 4 + c], wi, out_d[q * 4 + c]);
                    }
                }
            }

            if (sp_cnt == 1) {
                const float inv_l = l_all > 0.0f ? kf_rcp(l_all) : 0.0f;
                Gptr<float> dst = out + ((size_t)b * (size_t)QH + (size_t)qh) * (size_t)HD;
                if constexpr (HD == 64) {
                    if (lane < 16) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) dst[lane * 4 + c] = out_d[c] * inv_l;
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < QW_PER_LANE; ++q) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) dst[(q * 32 + lane) * 4 + c] = out_d[q * 4 + c] * inv_l;
                    }
                }
            } else {
                const int m_total = (int)(gridDim.x / (u32)(sp_cnt * QGROUPS));
                const size_t slot = ((size_t)sp * (size_t)m_total + (size_t)b) * (size_t)QH + (size_t)qh;
                Gptr<float> dst = out + slot * (size_t)HD;
                if constexpr (HD == 64) {
                    if (lane < 16) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) dst[lane * 4 + c] = out_d[c];
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < QW_PER_LANE; ++q) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) dst[(q * 32 + lane) * 4 + c] = out_d[q * 4 + c];
                    }
                }
                if (lane == 0 && part_ml) {
                    part_ml[slot * 2u + 0u] = m_all;
                    part_ml[slot * 2u + 1u] = l_all;
                }
            }
        }
        if (h + 1 < GH) kf_lds_barrier();
    }
}

template <int HD>
__global__ void __launch_bounds__(32) KF_WAVES_PER_EU(12, 16) kf_attn_flash_join(
    const float* part_o_, const float* part_ml_, float* out_, int count, int splits) {
    static_assert(HD == 64 || HD == 128 || HD == 256);
    constexpr int D_PER_LANE = HD / 32;
    const int r = kf_rfl((int)blockIdx.x);
    if (r >= count) return;
    const int lane = kf_lane();
    Gptr<const float> part_o = kf_glob(part_o_);
    Sptr<float> part_ml = kf_scal(part_ml_);
    Gptr<float> out = kf_glob(out_) + (size_t)r * (size_t)HD;

    float m_run = kNegInf;
    float l_run = 0.0f;
    float acc[D_PER_LANE];
#pragma unroll
    for (int d = 0; d < D_PER_LANE; ++d) acc[d] = 0.0f;

#pragma nounroll
    for (int s = 0; s < splits; ++s) {
        const size_t slot = (size_t)s * (size_t)count + (size_t)r;
        const float ms = part_ml[slot * 2u + 0u];
        const float ls = part_ml[slot * 2u + 1u];
        if (ls <= 0.0f) continue;
        const float m_top = fmaxf(m_run, ms);
        const float wa = m_run > -1.0e20f ? kf_exp2((m_run - m_top) * kLog2e) : 0.0f;
        const float wb = kf_exp2((ms - m_top) * kLog2e);
        l_run = fmaf(l_run, wa, ls * wb);
        m_run = m_top;
        Gptr<const float> ps = part_o + slot * (size_t)HD;
#pragma unroll
        for (int d = 0; d < D_PER_LANE; ++d) {
            acc[d] = fmaf(ps[d * 32 + lane], wb, acc[d] * wa);
        }
    }
    const float inv_l = l_run > 0.0f ? kf_rcp(l_run) : 0.0f;
#pragma unroll
    for (int d = 0; d < D_PER_LANE; ++d) out[d * 32 + lane] = acc[d] * inv_l;
}

template <int HD, int QH, int KVH, int WV, bool SLIDING, bool SOFTCAP>
__global__ void __launch_bounds__(WV * 32) KF_WAVES_PER_EU(8, 16) kf_attn_flash_f16(
    const u32* Q_f16x2_, const u32* K_f16x2_, const u32* V_f16x2_, float* out_,
    int seq_len, int q_pos, int window, float sm_scale, float cap_val) {
    static_assert((HD == 64 || HD == 128 || HD == 256) && QH % KVH == 0 && (WV == 4 || WV == 8));
    constexpr int PAIRS = HD / 2;
    constexpr int P_PER_LANE = PAIRS / 32;

    alignas(16) __shared__ float lds_m_[WV];
    alignas(16) __shared__ float lds_l_[WV];
    alignas(16) __shared__ float lds_o_[WV * HD];
    Lptr<float> lm = (Lptr<float>)lds_m_;
    Lptr<float> ll = (Lptr<float>)lds_l_;
    Lptr<float> lo = (Lptr<float>)lds_o_;

    const int bid = kf_rfl((int)blockIdx.x);
    const int qh = kf_rfl(bid % QH);
    const int b = kf_rfl(bid / QH);
    const int kvh = qh / (QH / KVH);
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();

    Gptr<const u32> Qp = kf_glob(Q_f16x2_);
    Gptr<const u32> Kp = kf_glob(K_f16x2_);
    Gptr<const u32> Vp = kf_glob(V_f16x2_);
    Gptr<float> out = kf_glob(out_);

    const int cur_pos = q_pos + b;
    const int t_end = cur_pos + 1 < seq_len ? cur_pos + 1 : seq_len;
    const int t_start = (SLIDING && window > 0 && (t_end - window > 0)) ? (t_end - window) : 0;

    u32 q_reg[P_PER_LANE];
#pragma unroll
    for (int i = 0; i < P_PER_LANE; ++i) {
        q_reg[i] = Qp[(size_t)(b * QH + qh) * (size_t)PAIRS + (size_t)(i * 32 + lane)];
    }

    float m_run = kNegInf;
    float l_run = 0.0f;
    float acc_lo[P_PER_LANE];
    float acc_hi[P_PER_LANE];
#pragma unroll
    for (int i = 0; i < P_PER_LANE; ++i) {
        acc_lo[i] = 0.0f;
        acc_hi[i] = 0.0f;
    }

#pragma nounroll
    for (int t = t_start + w; t < t_end; t += WV) {
        const size_t kv_base = ((size_t)t * (size_t)KVH + (size_t)kvh) * (size_t)PAIRS;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < P_PER_LANE; ++i) {
            dot = kf_fdot2(q_reg[i], Kp[kv_base + (size_t)(i * 32 + lane)], dot);
        }
        dot = kf_wsum32(dot) * sm_scale;
        if constexpr (SOFTCAP) dot = kf_softcap(dot, cap_val);
        const float m_new = fmaxf(m_run, dot);
        const float alpha = m_run > -1.0e20f ? kf_exp2((m_run - m_new) * kLog2e) : 0.0f;
        const float p_wt = kf_exp2((dot - m_new) * kLog2e);
        l_run = l_run * alpha + p_wt;
        m_run = m_new;
#pragma unroll
        for (int i = 0; i < P_PER_LANE; ++i) {
            const f16x2 vh = __builtin_bit_cast(f16x2, Vp[kv_base + (size_t)(i * 32 + lane)]);
            acc_lo[i] = fmaf(p_wt, (float)vh.x, acc_lo[i] * alpha);
            acc_hi[i] = fmaf(p_wt, (float)vh.y, acc_hi[i] * alpha);
        }
    }

    if (lane == 0) {
        lm[w] = m_run;
        ll[w] = l_run;
    }
#pragma unroll
    for (int i = 0; i < P_PER_LANE; ++i) {
        const int pair_idx = i * 32 + lane;
        lo[w * HD + pair_idx * 2 + 0] = acc_lo[i];
        lo[w * HD + pair_idx * 2 + 1] = acc_hi[i];
    }
    kf_lds_barrier();

    if (w == 0) {
        float m_all = lm[0];
#pragma unroll
        for (int i = 1; i < WV; ++i) m_all = fmaxf(m_all, lm[i]);
        float l_all = 0.0f;
        float o0[P_PER_LANE], o1[P_PER_LANE];
#pragma unroll
        for (int p = 0; p < P_PER_LANE; ++p) {
            o0[p] = 0.0f;
            o1[p] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < WV; ++i) {
            const float wi = (ll[i] > 0.0f && lm[i] > -1.0e20f) ? kf_exp2((lm[i] - m_all) * kLog2e) : 0.0f;
            l_all = fmaf(ll[i], wi, l_all);
#pragma unroll
            for (int p = 0; p < P_PER_LANE; ++p) {
                const int pair_idx = p * 32 + lane;
                o0[p] = fmaf(lo[i * HD + pair_idx * 2 + 0], wi, o0[p]);
                o1[p] = fmaf(lo[i * HD + pair_idx * 2 + 1], wi, o1[p]);
            }
        }
        const float inv_l = l_all > 0.0f ? kf_rcp(l_all) : 0.0f;
        Gptr<float> dst = out + ((size_t)b * (size_t)QH + (size_t)qh) * (size_t)HD;
#pragma unroll
        for (int p = 0; p < P_PER_LANE; ++p) {
            const int pair_idx = p * 32 + lane;
            dst[pair_idx * 2 + 0] = o0[p] * inv_l;
            dst[pair_idx * 2 + 1] = o1[p] * inv_l;
        }
    }
}

template <int KDIM, int VDIM, int VH, int KH, bool VECTOR_DECAY, bool STATE_F16 = false>
__global__ void __launch_bounds__(256) KF_WAVES_PER_EU(8, 16) kf_linear_recurrence(
    const float* q_in_, const float* k_in_, const float* v_in_, const float* z_in_,
    const float* decay_in_, const float* beta_in_, const float* gamma_,
    float* state_, float* out_, int n_tokens, float eps) {
    static_assert((KDIM == 64 || KDIM == 128 || KDIM == 256) && (VDIM == 64 || VDIM == 128 || VDIM == 256) && VH % KH == 0);
    constexpr int K_PER_LANE = KDIM / 32;
    constexpr int ROWS_PER_WAVE = VDIM / 8;
    constexpr bool FIT_REG = (ROWS_PER_WAVE * K_PER_LANE <= 64);

    alignas(16) __shared__ float lds_y_[VDIM];
    alignas(16) __shared__ float lds_ss_[8];
    Lptr<float> ly = (Lptr<float>)lds_y_;
    Lptr<float> lss = (Lptr<float>)lds_ss_;

    const int h = kf_rfl((int)blockIdx.x);
    if (h >= VH) return;
    const int kh = h / (VH / KH);
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    const int v_base = w * ROWS_PER_WAVE;

    Gptr<const float> Q = kf_glob(q_in_);
    Gptr<const float> K = kf_glob(k_in_);
    Gptr<const float> V = kf_glob(v_in_);
    Gptr<const float> Z = kf_glob(z_in_);
    Gptr<const float> dec = kf_glob(decay_in_);
    Gptr<const float> bet = kf_glob(beta_in_);
    Gptr<const float> gam = kf_glob(gamma_);
    Gptr<float> S32 = kf_glob(state_) + (size_t)h * (size_t)(VDIM * KDIM);
    Gptr<u32> S16 = (Gptr<u32>)kf_glob(state_) + (size_t)h * (size_t)(VDIM * (KDIM / 2));
    Gptr<float> out = kf_glob(out_);

    const auto load_state = [&](int r_idx, int c_idx) __attribute__((always_inline)) -> float {
        if constexpr (STATE_F16) {
            const int kc = c_idx * 32 + lane;
            const u32 pk = S16[(size_t)r_idx * (size_t)(KDIM / 2) + (size_t)(kc >> 1)];
            const f16x2 hv = __builtin_bit_cast(f16x2, pk);
            return (kc & 1) ? (float)hv.y : (float)hv.x;
        } else {
            return S32[(size_t)r_idx * (size_t)KDIM + (size_t)(c_idx * 32 + lane)];
        }
    };

    const auto store_state_row = [&](int r_idx, const float (&row_v)[K_PER_LANE]) __attribute__((always_inline)) {
        if constexpr (STATE_F16) {
#pragma unroll
            for (int c = 0; c < K_PER_LANE; ++c) {
                const float my_v = row_v[c];
                const float nbr_v = kf_xlanef<1>(my_v);
                if ((lane & 1) == 0) {
                    const int kc = c * 32 + lane;
                    S16[(size_t)r_idx * (size_t)(KDIM / 2) + (size_t)(kc >> 1)] = kf_pack_f16x2(my_v, nbr_v);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < K_PER_LANE; ++c) {
                S32[(size_t)r_idx * (size_t)KDIM + (size_t)(c * 32 + lane)] = row_v[c];
            }
        }
    };

    float s_reg[FIT_REG ? ROWS_PER_WAVE : 1][K_PER_LANE];
    if constexpr (FIT_REG) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
#pragma unroll
            for (int c = 0; c < K_PER_LANE; ++c) s_reg[r][c] = load_state(v_base + r, c);
        }
    }

#pragma nounroll
    for (int t = 0; t < n_tokens; ++t) {
        float qv[K_PER_LANE], kv[K_PER_LANE], av[K_PER_LANE];
        const size_t qk_off = ((size_t)t * (size_t)KH + (size_t)kh) * (size_t)KDIM;
#pragma unroll
        for (int c = 0; c < K_PER_LANE; ++c) {
            const int kc = c * 32 + lane;
            qv[c] = Q[qk_off + (size_t)kc];
            kv[c] = K[qk_off + (size_t)kc];
            if constexpr (VECTOR_DECAY) {
                av[c] = dec[((size_t)t * (size_t)VH + (size_t)h) * (size_t)KDIM + (size_t)kc];
            } else {
                av[c] = dec[(size_t)t * (size_t)VH + (size_t)h];
            }
        }
        const float beta = kf_sigm(bet[(size_t)t * (size_t)VH + (size_t)h]);
        const size_t vh_off = ((size_t)t * (size_t)VH + (size_t)h) * (size_t)VDIM;

        float wave_ss = 0.0f;
        if constexpr (FIT_REG) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                float sk = 0.0f;
#pragma unroll
                for (int c = 0; c < K_PER_LANE; ++c) {
                    s_reg[r][c] *= av[c];
                    sk = fmaf(s_reg[r][c], kv[c], sk);
                }
                sk = kf_wsum32(sk);
                const float delta = (V[vh_off + (size_t)(v_base + r)] - sk) * beta;
                float sq = 0.0f;
#pragma unroll
                for (int c = 0; c < K_PER_LANE; ++c) {
                    s_reg[r][c] = fmaf(delta, kv[c], s_reg[r][c]);
                    sq = fmaf(s_reg[r][c], qv[c], sq);
                }
                sq = kf_wsum32(sq);
                if (lane == 0) {
                    ly[v_base + r] = sq;
                    wave_ss = fmaf(sq, sq, wave_ss);
                }
            }
        } else {
#pragma nounroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int r_idx = v_base + r;
                float s_row[K_PER_LANE];
                float sk = 0.0f;
#pragma unroll
                for (int c = 0; c < K_PER_LANE; ++c) {
                    s_row[c] = load_state(r_idx, c) * av[c];
                    sk = fmaf(s_row[c], kv[c], sk);
                }
                sk = kf_wsum32(sk);
                const float delta = (V[vh_off + (size_t)r_idx] - sk) * beta;
                float sq = 0.0f;
#pragma unroll
                for (int c = 0; c < K_PER_LANE; ++c) {
                    s_row[c] = fmaf(delta, kv[c], s_row[c]);
                    sq = fmaf(s_row[c], qv[c], sq);
                }
                store_state_row(r_idx, s_row);
                sq = kf_wsum32(sq);
                if (lane == 0) {
                    ly[r_idx] = sq;
                    wave_ss = fmaf(sq, sq, wave_ss);
                }
            }
        }
        if (lane == 0) lss[w] = wave_ss;
        kf_lds_barrier();

        const float total_ss = lss[0] + lss[1] + lss[2] + lss[3] + lss[4] + lss[5] + lss[6] + lss[7];
        const float norm = kf_rsq(fmaf(total_ss, 1.0f / (float)VDIM, eps));
        for (int idx = w * 32 + lane; idx < VDIM; idx += 256) {
            const float gate = Z ? kf_silu(Z[vh_off + (size_t)idx]) : 1.0f;
            const float gm = gam ? gam[idx] : 1.0f;
            out[vh_off + (size_t)idx] = ly[idx] * norm * gm * gate;
        }
        kf_lds_barrier();
    }

    if constexpr (FIT_REG) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) store_state_row(v_base + r, s_reg[r]);
    }
}

struct MixerDispatchEntry {
    int kind;
    int head_dim;
    int val_dim;
    int waves_per_wg;
    int max_coop_wgs;
    const char* symbol;
};

constexpr MixerDispatchEntry kMixerTableGfx1031[13] = {
    {KF_MIXER_ATTN_I8, 64, 64, 4, 40, "kf_attn_flash_i8<64>"},
    {KF_MIXER_ATTN_I8, 128, 128, 4, 40, "kf_attn_flash_i8<128>"},
    {KF_MIXER_ATTN_I8, 256, 256, 8, 40, "kf_attn_flash_i8<256>"},
    {KF_MIXER_ATTN_F16, 64, 64, 4, 40, "kf_attn_flash_f16<64>"},
    {KF_MIXER_ATTN_F16, 128, 128, 8, 40, "kf_attn_flash_f16<128>"},
    {KF_MIXER_ATTN_F16, 256, 256, 8, 40, "kf_attn_flash_f16<256>"},
    {KF_MIXER_DELTANET, 64, 64, 8, 40, "kf_linear_recurrence<64,64,scalar>"},
    {KF_MIXER_DELTANET, 128, 128, 8, 40, "kf_linear_recurrence<128,128,scalar>"},
    {KF_MIXER_DELTANET, 256, 256, 8, 40, "kf_linear_recurrence<256,256,scalar>"},
    {KF_MIXER_KDA, 64, 64, 8, 40, "kf_linear_recurrence<64,64,vec>"},
    {KF_MIXER_KDA, 128, 64, 8, 40, "kf_linear_recurrence<128,64,vec>"},
    {KF_MIXER_KDA, 128, 128, 8, 40, "kf_linear_recurrence<128,128,vec>"},
    {KF_MIXER_KDA, 256, 256, 8, 40, "kf_linear_recurrence<256,256,vec>"}
};

constexpr MixerDispatchEntry kMixerTableGfx1032[13] = {
    {KF_MIXER_ATTN_I8, 64, 64, 4, 28, "kf_attn_flash_i8<64>"},
    {KF_MIXER_ATTN_I8, 128, 128, 4, 28, "kf_attn_flash_i8<128>"},
    {KF_MIXER_ATTN_I8, 256, 256, 8, 28, "kf_attn_flash_i8<256>"},
    {KF_MIXER_ATTN_F16, 64, 64, 4, 28, "kf_attn_flash_f16<64>"},
    {KF_MIXER_ATTN_F16, 128, 128, 8, 28, "kf_attn_flash_f16<128>"},
    {KF_MIXER_ATTN_F16, 256, 256, 8, 28, "kf_attn_flash_f16<256>"},
    {KF_MIXER_DELTANET, 64, 64, 8, 28, "kf_linear_recurrence<64,64,scalar>"},
    {KF_MIXER_DELTANET, 128, 128, 8, 28, "kf_linear_recurrence<128,128,scalar>"},
    {KF_MIXER_DELTANET, 256, 256, 8, 28, "kf_linear_recurrence<256,256,scalar>"},
    {KF_MIXER_KDA, 64, 64, 8, 28, "kf_linear_recurrence<64,64,vec>"},
    {KF_MIXER_KDA, 128, 64, 8, 28, "kf_linear_recurrence<128,64,vec>"},
    {KF_MIXER_KDA, 128, 128, 8, 28, "kf_linear_recurrence<128,128,vec>"},
    {KF_MIXER_KDA, 256, 256, 8, 28, "kf_linear_recurrence<256,256,vec>"}
};

__host__ __device__ constexpr MixerDispatchEntry kf_lookup_mixer(bool is_gfx1032, int kind, int head_dim, int val_dim = 0) {
    const int vd = val_dim > 0 ? val_dim : head_dim;
    const MixerDispatchEntry* tab = is_gfx1032 ? kMixerTableGfx1032 : kMixerTableGfx1031;
    for (int i = 0; i < 13; ++i) {
        if (tab[i].kind == kind && tab[i].head_dim == head_dim && tab[i].val_dim == vd) return tab[i];
    }
    return tab[1];
}

}
