#pragma once
#include "kf_rdna2.cuh"
#include "kf_mixers.cuh"

namespace kf::lfm3 {

KF_FI void lfm_sincos_turns(float turns, float& s, float& c) {
#ifdef FORGE_LANES
    const float rad = turns * 6.28318530717958647692f;
    s = std::sin(rad);
    c = std::cos(rad);
#else
    s = __builtin_amdgcn_sinf(turns);
    c = __builtin_amdgcn_cosf(turns);
#endif
}

KF_FI float lfm_floor(float x) {
#ifdef FORGE_LANES
    return std::floor(x);
#else
    return __builtin_floorf(x);
#endif
}

KF_FI void lfm_emit_q81_wave(Gptr<KF_Q81> dst, float xv, bool valid) {
    const int lane = kf_lane();
    if (!valid) {
        if (lane < 8) dst->q[lane] = 0u;
        if (lane == 0) {
            dst->d = 0.0f;
            dst->s0 = 0.0f;
            dst->s1 = 0.0f;
            dst->s_all = 0.0f;
        }
        return;
    }
    const float amax = kf_wmax32(fabsf(xv));
    const float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f * kf_rcp(amax)) : 0.0f;
    int q = (int)__builtin_rintf(xv * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    const int q_lo = lane < 16 ? q : 0;
    const int q_hi = lane >= 16 ? q : 0;
    const int sum_lo = kf_wsum32i(q_lo);
    const int sum_hi = kf_wsum32i(q_hi);
    u32 packed = (u32)q & 255u;
    packed |= ((u32)kf_xlane<1>((int)packed) & 255u) << 8;
    packed |= ((u32)kf_xlane<2>((int)packed) & 0xFFFFu) << 16;
    if ((lane & 3) == 0) dst->q[lane >> 2] = packed;
    if (lane == 0) {
        const float s0 = d * (float)sum_lo;
        const float s1 = d * (float)sum_hi;
        dst->d = d;
        dst->s0 = s0;
        dst->s1 = s1;
        dst->s_all = s0 + s1;
    }
}

__global__ void __launch_bounds__(256) k_embed_q6k_2048(
    const u8* w_q6k_, const int32_t* tok_ids_, float* x_out_, int n_valid) {
    const int b = kf_rfl((int)blockIdx.x);
    if (b >= n_valid) return;
    Gptr<const u8> w_q6k = kf_glob(w_q6k_);
    Gptr<const int32_t> tok_ids = kf_glob(tok_ids_);
    Gptr<float> x_out = kf_glob(x_out_) + (size_t)b * 2048u;
    const int tok = kf_rfl(tok_ids[b]);
    Gptr<const u8> row_p = w_q6k + (size_t)tok * 1680u;
    const int tid = (int)threadIdx.x;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int col = it * 256 + tid;
        const int sb = col >> 8;
        const int in_sb = col & 255;
        const int j = in_sb >> 5;
        const int i = in_sb & 31;
        const int half_id = j >> 2;
        const int sub4 = j & 3;
        Gptr<const u8> blk = row_p + (size_t)sb * 210u;
        const float d = kf_half_to_f32(kf_u16(blk, 208u));
        const u32 lo4 = ((u32)blk[half_id * 64 + (sub4 & 1) * 32 + i] >> (4 * (sub4 >> 1))) & 15u;
        const u32 hi2 = ((u32)blk[128 + half_id * 32 + i] >> (2 * sub4)) & 3u;
        const int q6 = (int)(lo4 | (hi2 << 4)) - 32;
        const int sc = (int)(i8)blk[192 + half_id * 8 + sub4 * 2 + (i >> 4)];
        x_out[col] = d * (float)sc * (float)q6;
    }
}

template <int M>
__global__ void __launch_bounds__(256) k_rmsnorm_q81_2048(
    const float* x_in_, const float* norm_w_, u32* q81_out_, float eps, int n_valid) {
    alignas(16) __shared__ float lds_ss_[8];
    Lptr<float> lds_ss = (Lptr<float>)lds_ss_;
    const int b = kf_rfl((int)blockIdx.x);
    if (b >= M) return;
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    Gptr<KF_Q81> Xq = (Gptr<KF_Q81>)kf_glob(q81_out_) + (size_t)b * 64u;
    if (b >= n_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lfm_emit_q81_wave(Xq + (size_t)(w + 8 * i), 0.0f, false);
        }
        return;
    }
    Gptr<const float> x_in = kf_glob(x_in_) + (size_t)b * 2048u;
    Gptr<const float> nw = kf_glob(norm_w_);
    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = (w + 8 * i) * 32 + lane;
        const float v = x_in[col];
        xv[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = kf_wsum32(ss);
    if (lane == 0) lds_ss[w] = ss;
    kf_lds_barrier();
    const float tot = lds_ss[0] + lds_ss[1] + lds_ss[2] + lds_ss[3] +
                      lds_ss[4] + lds_ss[5] + lds_ss[6] + lds_ss[7];
    const float inv_rms = kf_rsq(tot * (1.0f / 2048.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = w + 8 * i;
        const int col = sb * 32 + lane;
        lfm_emit_q81_wave(Xq + (size_t)sb, xv[i] * inv_rms * nw[col], true);
    }
}

template <int M>
__global__ void __launch_bounds__(256) k_post_resid_prenorm_q81_2048(
    const float* sub_out_, const float* post_w_, float* cur_inout_,
    const float* pre_w_, u32* q81_out_, float eps, int n_valid) {
    alignas(16) __shared__ float lds_ss_[8];
    Lptr<float> lds_ss = (Lptr<float>)lds_ss_;
    const int b = kf_rfl((int)blockIdx.x);
    if (b >= M) return;
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    Gptr<KF_Q81> Xq = (Gptr<KF_Q81>)kf_glob(q81_out_) + (size_t)b * 64u;
    if (b >= n_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lfm_emit_q81_wave(Xq + (size_t)(w + 8 * i), 0.0f, false);
        }
        return;
    }
    Gptr<const float> sub = kf_glob(sub_out_) + (size_t)b * 2048u;
    Gptr<const float> pw = kf_glob(post_w_);
    Gptr<float> cur = kf_glob(cur_inout_) + (size_t)b * 2048u;
    Gptr<const float> nw = kf_glob(pre_w_);

    float sv[8];
    float ss_post = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = (w + 8 * i) * 32 + lane;
        const float v = sub[col];
        sv[i] = v;
        ss_post = fmaf(v, v, ss_post);
    }
    ss_post = kf_wsum32(ss_post);
    if (lane == 0) lds_ss[w] = ss_post;
    kf_lds_barrier();
    const float tot_post = lds_ss[0] + lds_ss[1] + lds_ss[2] + lds_ss[3] +
                           lds_ss[4] + lds_ss[5] + lds_ss[6] + lds_ss[7];
    const float inv_post = kf_rsq(tot_post * (1.0f / 2048.0f) + eps);

    float cv[8];
    float ss_pre = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = (w + 8 * i) * 32 + lane;
        const float c = fmaf(sv[i] * inv_post, pw[col], cur[col]);
        cur[col] = c;
        cv[i] = c;
        ss_pre = fmaf(c, c, ss_pre);
    }
    kf_lds_barrier();
    ss_pre = kf_wsum32(ss_pre);
    if (lane == 0) lds_ss[w] = ss_pre;
    kf_lds_barrier();
    const float tot_pre = lds_ss[0] + lds_ss[1] + lds_ss[2] + lds_ss[3] +
                          lds_ss[4] + lds_ss[5] + lds_ss[6] + lds_ss[7];
    const float inv_pre = kf_rsq(tot_pre * (1.0f / 2048.0f) + eps);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = w + 8 * i;
        const int col = sb * 32 + lane;
        lfm_emit_q81_wave(Xq + (size_t)sb, cv[i] * inv_pre * nw[col], true);
    }
}

__global__ void __launch_bounds__(256) k_post_resid_2048(
    const float* sub_out_, const float* post_w_, float* cur_inout_, float eps, int n_valid) {
    alignas(16) __shared__ float lds_ss_[8];
    Lptr<float> lds_ss = (Lptr<float>)lds_ss_;
    const int b = kf_rfl((int)blockIdx.x);
    if (b >= n_valid) return;
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    Gptr<const float> sub = kf_glob(sub_out_) + (size_t)b * 2048u;
    Gptr<const float> pw = kf_glob(post_w_);
    Gptr<float> cur = kf_glob(cur_inout_) + (size_t)b * 2048u;

    float sv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = (w + 8 * i) * 32 + lane;
        const float v = sub[col];
        sv[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = kf_wsum32(ss);
    if (lane == 0) lds_ss[w] = ss;
    kf_lds_barrier();
    const float tot = lds_ss[0] + lds_ss[1] + lds_ss[2] + lds_ss[3] +
                      lds_ss[4] + lds_ss[5] + lds_ss[6] + lds_ss[7];
    const float inv = kf_rsq(tot * (1.0f / 2048.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = (w + 8 * i) * 32 + lane;
        cur[col] = fmaf(sv[i] * inv, pw[col], cur[col]);
    }
}

template <int M>
__global__ void __launch_bounds__(256) k_silu_mul_q81_7680(
    const float* gate_in_, const float* up_in_, u32* q81_out_, int n_valid) {
    const int bid = kf_rfl((int)blockIdx.x);
    const int grp = bid % 30;
    const int b = bid / 30;
    if (b >= M) return;
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    const int sb = grp * 8 + w;
    const int col = sb * 32 + lane;
    Gptr<KF_Q81> Xq = (Gptr<KF_Q81>)kf_glob(q81_out_) + (size_t)b * 240u + (size_t)sb;
    if (b >= n_valid) {
        lfm_emit_q81_wave(Xq, 0.0f, false);
        return;
    }
    Gptr<const float> gate = kf_glob(gate_in_) + (size_t)b * 7680u;
    Gptr<const float> up = kf_glob(up_in_) + (size_t)b * 7680u;
    const float val = kf_silu(gate[col]) * up[col];
    lfm_emit_q81_wave(Xq, val, true);
}

template <int M>
__global__ void __launch_bounds__(256) k_shortconv_q81_2048(
    const float* bcx_in_, const float* conv_w_, float* conv_state_, u32* q81_out_, int n_valid) {
    static_assert(M >= 1 && M <= 16);
    const int blk_id = kf_rfl((int)blockIdx.x);
    if (blk_id >= 8) return;
    const int tid = (int)threadIdx.x;
    const int w = kf_rfl(tid >> 5);
    const int ch = blk_id * 256 + tid;
    const int sb = blk_id * 8 + w;

    Gptr<const float> bcx = kf_glob(bcx_in_);
    Gptr<const float> cw = kf_glob(conv_w_) + (size_t)ch * 7u;
    Gptr<float> st = kf_glob(conv_state_) + (size_t)ch * 6u;
    Gptr<KF_Q81> Xq = (Gptr<KF_Q81>)kf_glob(q81_out_);

    float kw[7];
#pragma unroll
    for (int k = 0; k < 7; ++k) kw[k] = cw[k];

    float hist[6 + M];
#pragma unroll
    for (int s = 0; s < 6; ++s) hist[s] = st[s];
    for (int t = 0; t < M; ++t) {
        if (t < n_valid) {
            const size_t base = (size_t)t * 6144u;
            hist[6 + t] = bcx[base + (size_t)ch] * bcx[base + 4096u + (size_t)ch];
        } else {
            hist[6 + t] = 0.0f;
        }
    }

    for (int t = 0; t < M; ++t) {
        if (t < n_valid) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 7; ++k) acc = fmaf(hist[t + k], kw[k], acc);
            const float y = bcx[(size_t)t * 6144u + 2048u + (size_t)ch] * acc;
            lfm_emit_q81_wave(Xq + (size_t)t * 64u + (size_t)sb, y, true);
        } else {
            lfm_emit_q81_wave(Xq + (size_t)t * 64u + (size_t)sb, 0.0f, false);
        }
    }

    if (n_valid > 0) {
#pragma unroll
        for (int s = 0; s < 6; ++s) st[s] = hist[n_valid + s];
    }
}

__global__ void __launch_bounds__(256) k_qknorm_rope_kv_f16_128(
    const float* q_in_, const float* k_in_, const float* v_in_,
    const float* q_norm_w_, const float* k_norm_w_, const float* rope_turns_hl_,
    u32* q_f16x2_, u32* k_cache_f16x2_, u32* v_cache_f16x2_,
    int pos0, float eps, int n_valid) {
    const int bid = kf_rfl((int)blockIdx.x);
    const int grp = bid % 3;
    const int b = bid / 3;
    if (b >= n_valid) return;
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    const int hjob = grp * 8 + w;
    if (hjob >= 24) return;

    const int i0 = 2 * lane;
    const int i1 = i0 + 1;

    if (hjob < 20) {
        const bool is_q = (hjob < 16);
        const int hidx = is_q ? hjob : (hjob - 16);
        Gptr<const float> src = is_q
            ? (kf_glob(q_in_) + ((size_t)b * 16u + (size_t)hidx) * 128u)
            : (kf_glob(k_in_) + ((size_t)b * 4u + (size_t)hidx) * 128u);
        Gptr<const float> nw = is_q ? kf_glob(q_norm_w_) : kf_glob(k_norm_w_);
        Gptr<const float> rt = kf_glob(rope_turns_hl_);

        float x0 = src[i0];
        float x1 = src[i1];
        float y0 = src[i0 + 64];
        float y1 = src[i1 + 64];

        const float ss = x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1;
        const float inv = kf_rsq(kf_wsum32(ss) * (1.0f / 128.0f) + eps);
        x0 *= inv * nw[i0];
        x1 *= inv * nw[i1];
        y0 *= inv * nw[i0 + 64];
        y1 *= inv * nw[i1 + 64];

        const float p = (float)(pos0 + b);
        const float th0 = p * rt[i0 * 2 + 0];
        const float tr0 = (th0 - lfm_floor(th0)) + p * rt[i0 * 2 + 1];
        float s0 = 0.0f, c0 = 1.0f;
        lfm_sincos_turns(tr0, s0, c0);

        const float th1 = p * rt[i1 * 2 + 0];
        const float tr1 = (th1 - lfm_floor(th1)) + p * rt[i1 * 2 + 1];
        float s1 = 0.0f, c1 = 1.0f;
        lfm_sincos_turns(tr1, s1, c1);

        const float rx0 = fmaf(x0, c0, -(y0 * s0));
        const float ry0 = fmaf(x0, s0, y0 * c0);
        const float rx1 = fmaf(x1, c1, -(y1 * s1));
        const float ry1 = fmaf(x1, s1, y1 * c1);

        Gptr<u32> dst = is_q
            ? (kf_glob(q_f16x2_) + ((size_t)b * 16u + (size_t)hidx) * 64u)
            : (kf_glob(k_cache_f16x2_) + ((size_t)(pos0 + b) * 4u + (size_t)hidx) * 64u);
        dst[lane] = kf_pack_f16x2(rx0, rx1);
        dst[32 + lane] = kf_pack_f16x2(ry0, ry1);
    } else {
        const int vidx = hjob - 20;
        Gptr<const float> src = kf_glob(v_in_) + ((size_t)b * 4u + (size_t)vidx) * 128u;
        Gptr<u32> dst = kf_glob(v_cache_f16x2_) + ((size_t)(pos0 + b) * 4u + (size_t)vidx) * 64u;
        dst[lane] = kf_pack_f16x2(src[i0], src[i1]);
        dst[32 + lane] = kf_pack_f16x2(src[i0 + 64], src[i1 + 64]);
    }
}

template <int M>
__global__ void __launch_bounds__(256) k_attn_gate_q81_2048(
    const float* attn_out_, const float* gate16_in_, u32* q81_out_, int n_valid) {
    const int b = kf_rfl((int)blockIdx.x);
    if (b >= M) return;
    const int w = kf_rfl((int)(threadIdx.x >> 5));
    const int lane = kf_lane();
    Gptr<KF_Q81> Xq = (Gptr<KF_Q81>)kf_glob(q81_out_) + (size_t)b * 64u;
    if (b >= n_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lfm_emit_q81_wave(Xq + (size_t)(w + 8 * i), 0.0f, false);
        }
        return;
    }
    Gptr<const float> ao = kf_glob(attn_out_) + (size_t)b * 2048u;
    Gptr<const float> gt = kf_glob(gate16_in_) + (size_t)b * 16u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = w + 8 * i;
        const int qh = sb >> 2;
        const int col = sb * 32 + lane;
        const float g = kf_sigm(gt[qh]);
        lfm_emit_q81_wave(Xq + (size_t)sb, ao[col] * g, true);
    }
}

__global__ void __launch_bounds__(256) k_argmax_vocab(
    const float* logits_, int32_t* out_id_, float* out_top10_vals_, int32_t* out_top10_ids_, int n_vocab, int want_top10) {
    alignas(16) __shared__ float lds_v_[256];
    alignas(16) __shared__ int32_t lds_i_[256];
    Lptr<float> lv = (Lptr<float>)lds_v_;
    Lptr<int32_t> li = (Lptr<int32_t>)lds_i_;
    if (blockIdx.x > 0) return;
    const int tid = (int)threadIdx.x;
    Gptr<const float> logits = kf_glob(logits_);
    Gptr<int32_t> out_id = kf_glob(out_id_);

    float best_v = -1.0e30f;
    int32_t best_i = 0;
    for (int idx = tid; idx < n_vocab; idx += 256) {
        const float v = logits[idx];
        if (v > best_v) {
            best_v = v;
            best_i = idx;
        }
    }
    lv[tid] = best_v;
    li[tid] = best_i;
    kf_lds_barrier();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = lv[tid + stride];
            const int32_t oi = li[tid + stride];
            const float cv = lv[tid];
            const int32_t ci = li[tid];
            if (ov > cv || (ov == cv && oi < ci)) {
                lv[tid] = ov;
                li[tid] = oi;
            }
        }
        kf_lds_barrier();
    }

    if (tid == 0) {
        out_id[0] = li[0];
    }

    if (want_top10 != 0) {
        Gptr<float> tvals = kf_glob(out_top10_vals_);
        Gptr<int32_t> tids = kf_glob(out_top10_ids_);
        float ceil_v = 1.0e30f;
        int32_t ceil_i = -1;
        for (int rank = 0; rank < 10; ++rank) {
            float rv = -1.0e30f;
            int32_t ri = 0;
            for (int idx = tid; idx < n_vocab; idx += 256) {
                const float v = logits[idx];
                const bool allowed = (rank == 0) ? true : ((v < ceil_v) || (v == ceil_v && idx > ceil_i));
                if (allowed && v > rv) {
                    rv = v;
                    ri = idx;
                }
            }
            lv[tid] = rv;
            li[tid] = ri;
            kf_lds_barrier();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const float ov = lv[tid + stride];
                    const int32_t oi = li[tid + stride];
                    const float cv = lv[tid];
                    const int32_t ci = li[tid];
                    if (ov > cv || (ov == cv && oi < ci)) {
                        lv[tid] = ov;
                        li[tid] = oi;
                    }
                }
                kf_lds_barrier();
            }
            ceil_v = lv[0];
            ceil_i = li[0];
            if (tid == 0) {
                tvals[rank] = ceil_v;
                tids[rank] = ceil_i;
            }
            kf_lds_barrier();
        }
    }
}

}
