#include "../core/ops/rdna2_norms.cuh"
#ifndef FORGE_LANES
#include "../core/transport.cuh"
#ifndef __HIP_DEVICE_COMPILE__
#include "../mem/card_memory.hpp"
#include "forge_drafter.hpp"
#include "door.hpp"
#include <fcntl.h>
#include <io.h>
#include <immintrin.h>
#endif
#endif
#include "forge_engine_hip_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::mistral5_drafter {

using namespace forge::ops;
using forge::u32;
using forge::u64;

constexpr int H = 3072;
[[maybe_unused]] constexpr int FF = 12288;
constexpr int NH = 24;
constexpr int NKV = 8;
constexpr int HD = 128;
constexpr int NQ = NH * HD;
constexpr int NKV_DIM = NKV * HD;
constexpr int QKV = NQ + 2 * NKV_DIM;
[[maybe_unused]] constexpr int NL = 5;
[[maybe_unused]] constexpr int BLK = 16;
[[maybe_unused]] constexpr int WIN = 4096;
constexpr int CONV_K = 4;
constexpr int CONV_G = 16;
constexpr int NG = H / CONV_G;
constexpr int KPR = 2 * CONV_K * NG;
[[maybe_unused]] constexpr int NV = 262144;
constexpr int TAPS = 5;
[[maybe_unused]] constexpr int FEAT = TAPS * H;
[[maybe_unused]] constexpr int SEL = 256;
constexpr int TOPK = 32;
[[maybe_unused]] constexpr int ABI_TOPK = 16;
constexpr int CM = 512;
[[maybe_unused]] constexpr int MASK_ID_DEF = 999;
[[maybe_unused]] constexpr int FULL_LAYER_IDX = 4;
[[maybe_unused]] constexpr int FULL_CTX_DEF = 16384;
[[maybe_unused]] constexpr float ROPE_THETA_DEF = 10000.0f;
[[maybe_unused]] constexpr float EPS = 1.0e-6f;
constexpr float kAttnScale = 0.08838834764831845f;
[[maybe_unused]] constexpr int kTapIds[TAPS] = {0, 10, 19, 29, 39};

FORGE_FI float u2f(u32 u) { return __builtin_bit_cast(float, u); }

FORGE_FI float bf16_to_f32_dev(u32 h) { return u2f(h << 16); }

FORGE_FI float kv_read(Gptr<const u32> base, size_t idx, int fp16) {
    if (fp16) return (float)((Gptr<const _Float16>)base)[idx];
    return ((Gptr<const float>)base)[idx];
}

FORGE_FI void kv_write(Gptr<u32> base, size_t idx, float val, int fp16) {
    if (fp16) ((Gptr<_Float16>)base)[idx] = (_Float16)val;
    else ((Gptr<float>)base)[idx] = val;
}

FORGE_FI float silu_safe(float x) {
    if (x >= 0.0f) return x * rcpn(1.0f + expn(-x));
    const float e = expn(x);
    return x * e * rcpn(1.0f + e);
}

template <int NB>
__global__ void __launch_bounds__(128)
k_q4_gemm_df2n(const uint4* Wq_, const unsigned short* Wd_, const float* X_, float* Y_,
               int rows, int cols, int nt, int xstride, int ystride, int yoff) {
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = lane_id();
    const int r = rfl((int)blockIdx.x) * 4 + wave;
    const int nr = rfl(rows);
    const int nc = rfl(cols);
    const int ntok = rfl(nt);
    const int xs = rfl(xstride);
    const int ys = rfl(ystride);
    const int yo = rfl(yoff);
    if (r >= nr) return;
    const int nblk = nc >> 5;
    const Gptr<const u32x4> Wq = (Gptr<const u32x4>)uni_g(Wq_) + (size_t)r * (size_t)nblk;
    const Gptr<const _Float16> Wd = (Gptr<const _Float16>)uni_g(Wd_) + (size_t)r * (size_t)nblk;
    const Gptr<const float> X = uni_g(X_);
    const Gptr<float> Y = uni_g(Y_);
    float acc[NB];
#pragma unroll
    for (int t = 0; t < NB; ++t) acc[t] = 0.0f;
    for (int blk = lane; blk < nblk; blk += 32) {
        const u32x4 qv = Wq[blk];
        const float d = (float)Wd[blk];
        const u32 ww[4] = {qv.x, qv.y, qv.z, qv.w};
        const int c0 = blk << 5;
        float bacc[NB];
#pragma unroll
        for (int t = 0; t < NB; ++t) bacc[t] = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const u32 pk = ww[w];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const u32 by = (pk >> (8 * e)) & 0xFFu;
                const float w_lo = (float)((int)(by & 0x0Fu) - 8);
                const float w_hi = (float)((int)((by >> 4) & 0x0Fu) - 8);
                const int col_lo = c0 + w * 4 + e;
                const int col_hi = col_lo + 16;
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < ntok) {
                        const Gptr<const float> xt = X + (size_t)t * (size_t)xs;
                        bacc[t] = fmaf(w_lo, xt[col_lo], bacc[t]);
                        bacc[t] = fmaf(w_hi, xt[col_hi], bacc[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < ntok) acc[t] = fmaf(bacc[t], d, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NB; ++t) {
        const float s = wsum32(acc[t]);
        if (lane == 0 && t < ntok) Y[(size_t)t * (size_t)ys + (size_t)(yo + r)] = s;
    }
}

template <int NB>
__global__ void __launch_bounds__(128)
k_bf16_gemm_df2n(const u32* W_, const float* X_, float* Y_,
                 int rows, int cols, int nt, int xstride, int ystride, int yoff) {
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = lane_id();
    const int r = rfl((int)blockIdx.x) * 4 + wave;
    const int nr = rfl(rows);
    const int nc = rfl(cols);
    const int ntok = rfl(nt);
    const int xs = rfl(xstride);
    const int ys = rfl(ystride);
    const int yo = rfl(yoff);
    if (r >= nr) return;
    const Gptr<const u32> W = uni_g(W_) + (size_t)r * (size_t)(nc >> 1);
    const Gptr<const float> X = uni_g(X_);
    const Gptr<float> Y = uni_g(Y_);
    const int nvec = nc >> 3;
    float acc[NB];
#pragma unroll
    for (int t = 0; t < NB; ++t) acc[t] = 0.0f;
    for (int c = lane; c < nvec; c += 32) {
        const u32x4 wv = *(Gptr<const u32x4>)(W + (size_t)c * 4u);
        const u32 ww[4] = {wv.x, wv.y, wv.z, wv.w};
        const int base = c << 3;
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[i * 2] = bf16_to_f32_dev(ww[i] & 0xFFFFu);
            wf[i * 2 + 1] = bf16_to_f32_dev(ww[i] >> 16);
        }
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < ntok) {
                const Gptr<const float> xt = X + (size_t)t * (size_t)xs + (size_t)base;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[t] = fmaf(wf[i], xt[i], acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NB; ++t) {
        const float s = wsum32(acc[t]);
        if (lane == 0 && t < ntok) Y[(size_t)t * (size_t)ys + (size_t)(yo + r)] = s;
    }
}

__global__ void __launch_bounds__(256)
k_seth_df2n(const float* din_, const float* memb_, float* h_, int nt) {
    const int b = rfl((int)blockIdx.x);
    if (b >= rfl(nt)) return;
    const Gptr<const float> src = b ? uni_g(memb_) : uni_g(din_);
    const Gptr<float> dst = uni_g(h_) + (size_t)b * (size_t)H;
    for (int c = (int)threadIdx.x; c < H; c += 256) dst[c] = src[c];
}

__global__ void __launch_bounds__(256)
k_rms_df2n(const float* in_, const float* w_, float* out_, int cols, int nt, float eps) {
    __shared__ float red[8];
    const int b = rfl((int)blockIdx.x);
    const int ntok = rfl(nt);
    const int nc = rfl(cols);
    if (b >= ntok) return;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> in = uni_g(in_) + (size_t)b * (size_t)nc;
    const Gptr<const float> w = uni_g(w_);
    const Gptr<float> out = uni_g(out_) + (size_t)b * (size_t)nc;
    float ss = 0.0f;
    for (int c = tid; c < nc; c += 256) {
        const float v = in[c];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqn(fmaf(team_sum<8>(ss, tid >> 5, (LdsReal*)red), 1.0f / (float)nc, eps));
    for (int c = tid; c < nc; c += 256) {
        out[c] = in[c] * inv * w[c];
    }
}

__global__ void __launch_bounds__(256)
k_conv4_df2n(const float* x_, const float* dyn_, const float* base_, const float* resid_,
             float* out_, int phase, int has_resid, int nt) {
    const int b = rfl((int)blockIdx.x);
    if (b >= rfl(nt)) return;
    const int ph = rfl(phase);
    const int hr = rfl(has_resid);
    const Gptr<const float> x = uni_g(x_);
    const Gptr<const float> dyn = uni_g(dyn_);
    const Gptr<const float> base = uni_g(base_);
    const Gptr<const float> resid = uni_g(resid_);
    const Gptr<float> out = uni_g(out_) + (size_t)b * (size_t)H;
    const size_t b_dyn = (size_t)b * (size_t)KPR + (size_t)(ph * CONV_K * NG);
    const size_t b_base = (size_t)(ph * CONV_K * H);
    for (int c = (int)threadIdx.x; c < H; c += 256) {
        const int g = c >> 4;
        float acc = hr ? resid[(size_t)b * (size_t)H + (size_t)c] : 0.0f;
#pragma unroll
        for (int t = 0; t < CONV_K; ++t) {
            if (b >= t) {
                const float kw = base[b_base + (size_t)t * (size_t)H + (size_t)c] +
                                 dyn[b_dyn + (size_t)t * (size_t)NG + (size_t)g];
                acc = fmaf(kw, x[(size_t)(b - t) * (size_t)H + (size_t)c], acc);
            }
        }
        out[c] = acc;
    }
}

__global__ void __launch_bounds__(128)
k_qknorm_rope_df2n(const float* qkv_, const float* nwq_, const float* nwk_, const float* rope_,
                   float* Q_, float* Kblk_, float* Vblk_, int apply_rope, int nt, float eps) {
    __shared__ float red[128];
    __shared__ float wred[4];
    const int per_row = NH + NKV;
    const int b = rfl((int)(blockIdx.x / (u32)per_row));
    const int hq = rfl((int)(blockIdx.x % (u32)per_row));
    if (b >= rfl(nt)) return;
    const int d = (int)threadIdx.x;
    const int isq = hq < NH;
    const int g = isq ? hq : (hq - NH);
    const Gptr<const float> qkv = uni_g(qkv_) + (size_t)b * (size_t)QKV;
    float v = isq ? qkv[(size_t)g * (size_t)HD + (size_t)d]
                  : qkv[(size_t)NQ + (size_t)g * (size_t)HD + (size_t)d];
    const float ss_w = wsum32(fmaf(v, v, 0.0f));
    if (lane_id() == 0) wred[d >> 5] = ss_w;
    lds_barrier();
    const float ss = wred[0] + wred[1] + wred[2] + wred[3];
    const Gptr<const float> nw = isq ? uni_g(nwq_) : uni_g(nwk_);
    v = v * rsqn(fmaf(ss, 1.0f / (float)HD, eps)) * nw[d];
    if (rfl(apply_rope)) {
        red[d] = v;
        lds_barrier();
        const float pr = d < 64 ? -red[d + 64] : red[d - 64];
        const Gptr<const float> cs = uni_g(rope_) + (size_t)b * (size_t)HD;
        v = fmaf(v, cs[d & 63], pr * cs[64 + (d & 63)]);
    }
    if (isq) {
        uni_g(Q_) [((size_t)b * (size_t)NH + (size_t)g) * (size_t)HD + (size_t)d] = v;
    } else {
        const size_t dst = ((size_t)b * (size_t)NKV + (size_t)g) * (size_t)HD + (size_t)d;
        uni_g(Kblk_)[dst] = v;
        uni_g(Vblk_)[dst] = qkv[(size_t)(NQ + NKV_DIM) + (size_t)g * (size_t)HD + (size_t)d];
    }
}

__global__ void __launch_bounds__(128)
k_ctxkv_df2n(const float* kin_, const float* vin_, const float* nwk_, const float* rope_,
             u32* Kc_, u32* Vc_, int ring_slots, int pos0, int nt, int apply_rope, int kv_fp16, float eps) {
    __shared__ float red[128];
    __shared__ float wred[4];
    const int b = rfl((int)(blockIdx.x / (u32)NKV));
    const int g = rfl((int)(blockIdx.x % (u32)NKV));
    if (b >= rfl(nt)) return;
    const int d = (int)threadIdx.x;
    const int rs = rfl(ring_slots);
    const int slot = (rfl(pos0) + b) % rs;
    const size_t in_off = ((size_t)b * (size_t)NKV + (size_t)g) * (size_t)HD + (size_t)d;
    float v = uni_g(kin_)[in_off];
    const float ss_w = wsum32(fmaf(v, v, 0.0f));
    if (lane_id() == 0) wred[d >> 5] = ss_w;
    lds_barrier();
    const float ss = wred[0] + wred[1] + wred[2] + wred[3];
    v = v * rsqn(fmaf(ss, 1.0f / (float)HD, eps)) * uni_g(nwk_)[d];
    if (rfl(apply_rope)) {
        red[d] = v;
        lds_barrier();
        const float pr = d < 64 ? -red[d + 64] : red[d - 64];
        const Gptr<const float> cs = uni_g(rope_) + (size_t)b * (size_t)HD;
        v = fmaf(v, cs[d & 63], pr * cs[64 + (d & 63)]);
    }
    const size_t kv_off = ((size_t)g * (size_t)rs + (size_t)slot) * (size_t)HD + (size_t)d;
    const int fp16 = rfl(kv_fp16);
    kv_write(uni_g(Kc_), kv_off, v, fp16);
    kv_write(uni_g(Vc_), kv_off, uni_g(vin_)[in_off], fp16);
}

__global__ void __launch_bounds__(128)
k_attn_df2n(const float* Q_, const u32* Kc_, const u32* Vc_, const float* Kblk_, const float* Vblk_,
            float* out_, int ring_slots, int window, int is_full, int anchor, int jmin, int nt, int kv_fp16) {
    __shared__ float wred[4];
    const int b = rfl((int)(blockIdx.x / (u32)NH));
    const int qh = rfl((int)(blockIdx.x % (u32)NH));
    const int ntok = rfl(nt);
    if (b >= ntok) return;
    const int d = (int)threadIdx.x;
    const int kvh = qh / (NH / NKV);
    const int rs = rfl(ring_slots);
    const int anc = rfl(anchor);
    const int jm = rfl(jmin);
    const int fp16 = rfl(kv_fp16);
    const float qd = uni_g(Q_)[((size_t)b * (size_t)NH + (size_t)qh) * (size_t)HD + (size_t)d];
    const Gptr<const u32> Kc = uni_g(Kc_);
    const Gptr<const u32> Vc = uni_g(Vc_);
    const Gptr<const float> Kb = uni_g(Kblk_);
    const Gptr<const float> Vb = uni_g(Vblk_);
    int j_start = jm;
    if (!rfl(is_full)) {
        const int ws = anc + b - rfl(window) + 1;
        if (ws > j_start) j_start = ws;
        if (j_start < 0) j_start = 0;
    }
    const int j_end = anc;
    float m = -3.0e38f;
    float l = 0.0f;
    float acc = 0.0f;
    const size_t kvh_ring = (size_t)kvh * (size_t)rs;
    for (int j = j_start; j < j_end; ++j) {
        const int slot = j % rs;
        const size_t off = (kvh_ring + (size_t)slot) * (size_t)HD + (size_t)d;
        const float kd = kv_read(Kc, off, fp16);
        const float vd = kv_read(Vc, off, fp16);
        const float dw = wsum32(fmaf(qd, kd, 0.0f));
        if (lane_id() == 0) wred[d >> 5] = dw;
        lds_barrier();
        const float s = (wred[0] + wred[1] + wred[2] + wred[3]) * kAttnScale;
        if (l == 0.0f) {
            m = s;
            l = 1.0f;
            acc = vd;
        } else {
            const float mn = fmaxf(m, s);
            const float a = expn(m - mn);
            const float e = expn(s - mn);
            acc = fmaf(acc, a, e * vd);
            l = fmaf(l, a, e);
            m = mn;
        }
        lds_barrier();
    }
    for (int bk = 0; bk < ntok; ++bk) {
        const size_t off = ((size_t)bk * (size_t)NKV + (size_t)kvh) * (size_t)HD + (size_t)d;
        const float kd = Kb[off];
        const float vd = Vb[off];
        const float dw = wsum32(fmaf(qd, kd, 0.0f));
        if (lane_id() == 0) wred[d >> 5] = dw;
        lds_barrier();
        const float s = (wred[0] + wred[1] + wred[2] + wred[3]) * kAttnScale;
        if (l == 0.0f) {
            m = s;
            l = 1.0f;
            acc = vd;
        } else {
            const float mn = fmaxf(m, s);
            const float a = expn(m - mn);
            const float e = expn(s - mn);
            acc = fmaf(acc, a, e * vd);
            l = fmaf(l, a, e);
            m = mn;
        }
        lds_barrier();
    }
    uni_g(out_)[((size_t)b * (size_t)NH + (size_t)qh) * (size_t)HD + (size_t)d] = l > 0.0f ? acc * rcpn(l) : 0.0f;
}

__global__ void __launch_bounds__(256)
k_swiglu_df2n(const float* gate_, const float* up_, float* act_, int n) {
    const Gptr<const float> gate = uni_g(gate_);
    const Gptr<const float> up = uni_g(up_);
    const Gptr<float> act = uni_g(act_);
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= rfl(n)) return;
    const float g = gate[i];
    const float u = up[i];
    act[i] = silu_safe(g) * u;
}

__global__ void __launch_bounds__(32)
k_gmax_df2n(const float* logits_, float* gm_, int nv, int hwg) {
    const int hw = rfl(hwg);
    const int nvoc = rfl(nv);
    const int b = rfl((int)(blockIdx.x / (u32)hw));
    const int wg = rfl((int)(blockIdx.x % (u32)hw));
    const int ln = lane_id();
    const Gptr<const float> row = uni_g(logits_) + (size_t)b * (size_t)nvoc;
    const Gptr<float> gm = uni_g(gm_);
    float m = -3.0e38f;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r < nvoc) m = fmaxf(m, row[r]);
    }
    m = wmax32(m);
    if (ln == 0) gm[(size_t)b * 512u + (size_t)wg] = m;
}

__global__ void __launch_bounds__(256)
k_thr_df2n(const float* gm_, float* thr_, int* cnt_, int hwg) {
    __shared__ float v[512];
    const int b = rfl((int)blockIdx.x);
    const int hw = rfl(hwg);
    const int tid = (int)threadIdx.x;
    const Gptr<const float> gm = uni_g(gm_);
    const Gptr<float> thr = uni_g(thr_);
    const Gptr<int> cnt = uni_g(cnt_);
    for (int i = tid; i < 512; i += 256) v[i] = i < hw ? gm[(size_t)b * 512u + (size_t)i] : -3.0e38f;
    lds_barrier();
    const int target_rank = (hw < TOPK ? hw : TOPK) - 1;
    for (int i = tid; i < hw; i += 256) {
        int rank = 0;
        const float me = v[i];
        for (int j = 0; j < hw; ++j) rank += (v[j] > me || (v[j] == me && j < i)) ? 1 : 0;
        if (rank == target_rank) thr[b] = me;
    }
    if (tid == 0) cnt[b] = 0;
}

__global__ void __launch_bounds__(32)
k_cand_df2n(const float* logits_, const float* thr_, int* cnt_, int* ids_, float* vals_, int nv, int hwg) {
    const int hw = rfl(hwg);
    const int nvoc = rfl(nv);
    const int b = rfl((int)(blockIdx.x / (u32)hw));
    const int wg = rfl((int)(blockIdx.x % (u32)hw));
    const int ln = lane_id();
    const float th = uni_g(thr_)[b];
    const Gptr<const float> row = uni_g(logits_) + (size_t)b * (size_t)nvoc;
    const Gptr<int> ids = uni_g(ids_);
    const Gptr<float> vals = uni_g(vals_);
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r >= nvoc) break;
        const float val = row[r];
        if (val >= th) {
            const int n = atomicAdd(&cnt_[b], 1);
            if (n < CM) {
                ids[(size_t)b * (size_t)CM + (size_t)n] = r;
                vals[(size_t)b * (size_t)CM + (size_t)n] = val;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_dcopy_df2n(const u32* src_, u32* dst_, int n) {
    const Gptr<const u32> src = uni_g(src_);
    const Gptr<u32> dst = uni_g(dst_);
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < rfl(n)) dst[i] = src[i];
}

__global__ void __launch_bounds__(32)
k_dflag_df2n(u32* f_, u32 v) {
#ifdef FORGE_LANES
    if (threadIdx.x == 0) *f_ = v;
#else
    if (threadIdx.x == 0) {
        FENCE;
        forge::tp::stv((forge::tp::V*)f_, v);
    }
#endif
}

__global__ void __launch_bounds__(32)
k_spin_df2n(const u32* f_, u32 v, u32* err_, u32 code) {
#ifdef FORGE_LANES
    (void)f_;
    (void)v;
    (void)err_;
    (void)code;
#else
    if (threadIdx.x == 0) {
        const u64 t0 = forge::tp::rtc();
        while (forge::tp::ldv((forge::tp::V*)const_cast<u32*>(f_)) < v) {
            if (forge::tp::rtc() - t0 > 100000000ull) {
                forge::tp::stv((forge::tp::V*)err_, code);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
#endif
}

#ifdef __HIP_DEVICE_COMPILE__
template __global__ void k_q4_gemm_df2n<4>(const uint4*, const unsigned short*, const float*, float*, int, int, int, int, int, int);
template __global__ void k_q4_gemm_df2n<16>(const uint4*, const unsigned short*, const float*, float*, int, int, int, int, int, int);
template __global__ void k_bf16_gemm_df2n<4>(const u32*, const float*, float*, int, int, int, int, int, int);
template __global__ void k_bf16_gemm_df2n<16>(const u32*, const float*, float*, int, int, int, int, int, int);
#endif

#if !defined(FORGE_LANES) && !defined(__HIP_DEVICE_COMPILE__)

[[maybe_unused]] static const bool unpacked = (forge::arena::habit = {0, 0}, true);

inline float bf16_fast(uint16_t h) {
    const u32 u = u32(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct Df2nTensor {
    std::string name;
    std::string dtype;
    int64_t rows = 0;
    int64_t cols = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct Df2nPack {
    int fd = -1;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::map<std::string, std::string> cfg;
    std::map<std::string, Df2nTensor> tensors;

    Df2nPack() = default;
    Df2nPack(const Df2nPack&) = delete;
    Df2nPack& operator=(const Df2nPack&) = delete;
    ~Df2nPack() { close(); }

    void close() {
        if (fd >= 0) {
            _close(fd);
            fd = -1;
        }
    }

    static std::string resolve_path(const std::string& p) {
        std::filesystem::path fp(p);
        if (std::filesystem::is_regular_file(fp)) return fp.string();
        if (std::filesystem::is_directory(fp)) {
            const auto def = fp / "nano-dflash2-code-q4-bf16sel-fc.df2n";
            if (std::filesystem::is_regular_file(def)) return def.string();
            for (const auto& ent : std::filesystem::directory_iterator(fp)) {
                if (ent.is_regular_file() && ent.path().extension() == ".df2n") {
                    return ent.path().string();
                }
            }
        }
        return p;
    }

    void read_exact(uint64_t abs_off, void* dst, size_t nbytes) const {
        if (fd < 0 || abs_off + nbytes > file_size) {
            throw std::runtime_error("DF2N read out of bounds");
        }
        forge::read_span(fd, abs_off, dst, nbytes, "DF2N pack");
    }

    void open_and_validate(const std::string& path_in) {
        close();
        const std::string path = resolve_path(path_in);
        if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0)) {
            throw std::runtime_error("cannot open DF2N pack: " + path);
        }
        file_size = static_cast<uint64_t>(_filelengthi64(fd));
        if (file_size < 12) throw std::runtime_error("DF2N pack too small: " + path);
        unsigned char hdr[12] = {};
        read_exact(0, hdr, 12);
        if (std::memcmp(hdr, "DF2N", 4) != 0) throw std::runtime_error("bad DF2N magic: " + path);
        uint32_t ver = 0, idx_len = 0;
        std::memcpy(&ver, hdr + 4, 4);
        std::memcpy(&idx_len, hdr + 8, 4);
        if (ver != 1u || idx_len == 0u || 12ull + idx_len > file_size) {
            throw std::runtime_error("bad DF2N header version or index length");
        }
        data_base = 12ull + idx_len;
        std::string idx(idx_len, '\0');
        read_exact(12, idx.data(), idx_len);
        std::istringstream iss(idx);
        std::string line;
        bool saw_end = false;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "end") {
                saw_end = true;
                break;
            }
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "cfg") {
                std::string k, v;
                ls >> k >> v;
                cfg[k] = v;
            } else if (tag == "t") {
                Df2nTensor t;
                ls >> t.name >> t.dtype >> t.rows >> t.cols >> t.offset >> t.bytes;
                if (t.name.empty() || t.rows <= 0 || t.cols <= 0 || data_base + t.offset + t.bytes > file_size) {
                    throw std::runtime_error("invalid DF2N tensor entry: " + t.name);
                }
                tensors[t.name] = t;
            }
        }
        if (!saw_end) throw std::runtime_error("DF2N index missing end marker");
        auto req_eq = [&](const char* k, const char* want) {
            const auto it = cfg.find(k);
            if (it == cfg.end() || it->second != want) {
                throw std::runtime_error(std::string("DF2N cfg mismatch for ") + k);
            }
        };
        req_eq("hidden", "3072");
        req_eq("layers", "5");
        req_eq("heads", "24");
        req_eq("kv_heads", "8");
        req_eq("head_dim", "128");
        req_eq("inter", "12288");
        req_eq("window", "4096");
        req_eq("layer_types", "sliding_attention,sliding_attention,sliding_attention,sliding_attention,full_attention");
        req_eq("no_rope_layers", "4");
        req_eq("block", "16");
        req_eq("conv_kernel", "4");
        req_eq("conv_group", "16");
        req_eq("mask_token", "999");
        req_eq("rank", "256");
        req_eq("top_k", "32");
        req_eq("tap_mode", "block_readout");
        req_eq("taps", "0,10,19,29,39");
        req_eq("vocab", "262144");
        req_eq("draft_vocab", "262144");
        if (tensors.size() != 81u) throw std::runtime_error("DF2N tensor count must be 81");
    }

    const Df2nTensor& get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing DF2N tensor: " + name);
        return it->second;
    }

    std::vector<uint8_t> read_tensor(const std::string& name) const {
        const Df2nTensor& t = get(name);
        std::vector<uint8_t> buf(static_cast<size_t>(t.bytes));
        read_exact(data_base + t.offset, buf.data(), buf.size());
        return buf;
    }
};

struct Q4Mat {
    uint4* q = nullptr;
    unsigned short* d = nullptr;
    int rows = 0;
    int cols = 0;
};

struct Bf16Mat {
    u32* w = nullptr;
    int rows = 0;
    int cols = 0;
};

struct LayerWeights {
    Q4Mat q_proj{}, k_proj{}, v_proj{}, o_proj{};
    Q4Mat gate_proj{}, up_proj{}, down_proj{};
    Bf16Mat attn_kp{}, mlp_kp{};
    float* attn_base = nullptr;
    float* mlp_base = nullptr;
    float* input_norm = nullptr;
    float* post_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    u32* Kc = nullptr;
    u32* Vc = nullptr;
    int ring_slots = WIN;
    int is_full = 0;
    int apply_rope = 1;
};

struct HipMistral5Drafter {
    int dev = -1;
    hipStream_t st = nullptr;
    bool owns_st = true;
    size_t vram_bytes = 0;
    forge::CardMemory<forge::MemoryRules{SIZE_MAX}> mem;

    Df2nPack pack;
    ForgeEmbedRawFn embed_fn = nullptr;
    void* embed_ctx = nullptr;
    int embed_fd = -1;
    uint64_t embed_size = 0;

    Bf16Mat fc{}, head{}, hproj{};
    float* hidden_norm = nullptr;
    float* final_norm = nullptr;
    LayerWeights ly[NL]{};

    float* memb = nullptr;
    float* h = nullptr;
    float* xn = nullptr;
    float* xc = nullptr;
    float* dyn = nullptr;
    float* qkv = nullptr;
    float* Q = nullptr;
    float* Kblk = nullptr;
    float* Vblk = nullptr;
    float* attn_out = nullptr;
    float* proj_out = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* act = nullptr;
    float* ctx_h = nullptr;
    float* ctx_hn = nullptr;
    float* ctx_k = nullptr;
    float* ctx_v = nullptr;
    float* logits = nullptr;
    float* gm = nullptr;
    float* thr = nullptr;
    int* res_i = nullptr;
    float* res_f = nullptr;
    float* din = nullptr;
    float* cin = nullptr;
    float* d_ctx_feats = nullptr;

    unsigned char* zh = nullptr;
    unsigned char* zd = nullptr;
    u32 zseq = 0;
    int zcsn = 0;
    int anchor_tok = 0;
    bool in_flight = false;

    std::vector<uint16_t> bookp;
    std::vector<uint16_t> books;
    double inv_freq[64]{};

    int kv_fp16 = 1;
    int mask_id = MASK_ID_DEF;
    int full_ctx_cap = FULL_CTX_DEF;
    int hwg = (NV + 511) / 512;
    float rope_theta = ROPE_THETA_DEF;
    float rms_eps = EPS;
    double load_seconds = 0.0;
    forge::exec::WindowTracker win_slide{WIN};
    forge::exec::WindowTracker win_full{FULL_CTX_DEF};
    ForgeDrafterStats stats{};

    static constexpr size_t ZI = 64;
    static constexpr size_t ZF = ZI + size_t(BLK + BLK * CM) * 4u;
    static constexpr size_t ZIN = ZF + size_t(BLK * CM + BLK * SEL) * 4u;
    static constexpr size_t ZCS = ZIN + size_t(H + BLK * HD) * 4u;
    static constexpr size_t Z_TAP_FLAG = ZCS + 16u * size_t(BLK * HD) * 4u;
    static constexpr size_t Z_TAP_ERR = Z_TAP_FLAG + 64u;
    static constexpr size_t ZEND = Z_TAP_ERR + 64u;

    template <class T>
    T* da(size_t count) {
        vram_bytes += std::max<size_t>(16u, count * sizeof(T));
        return mem.get<T>(count);
    }

    Q4Mat load_q4(const std::string& name, int rows, int cols) {
        const Df2nTensor& t = pack.get(name);
        if (t.dtype != "q4_0" || t.rows != rows || t.cols != cols || (cols % 32) != 0) {
            throw std::runtime_error("unexpected q4_0 tensor metadata: " + name);
        }
        const std::vector<uint8_t> raw = pack.read_tensor(name);
        const size_t nblk = static_cast<size_t>(rows) * static_cast<size_t>(cols / 32);
        if (raw.size() != nblk * 18u) throw std::runtime_error("q4_0 byte mismatch: " + name);
        std::vector<uint4> qbuf(nblk);
        std::vector<unsigned short> dbuf(nblk);
        for (size_t i = 0; i < nblk; ++i) {
            const uint8_t* src = raw.data() + i * 18u;
            std::memcpy(&dbuf[i], src, 2u);
            std::memcpy(&qbuf[i], src + 2u, 16u);
        }
        Q4Mat m{};
        m.rows = rows;
        m.cols = cols;
        m.q = da<uint4>(nblk);
        m.d = da<unsigned short>(nblk);
        check_hip(hipMemcpy(m.q, qbuf.data(), nblk * 16u, hipMemcpyHostToDevice), "hipMemcpy q4 q");
        check_hip(hipMemcpy(m.d, dbuf.data(), nblk * 2u, hipMemcpyHostToDevice), "hipMemcpy q4 d");
        return m;
    }

    Bf16Mat load_bf16(const std::string& name, int rows, int cols) {
        const Df2nTensor& t = pack.get(name);
        if (t.dtype != "bf16" || t.rows != rows || t.cols != cols || (cols % 8) != 0) {
            throw std::runtime_error("unexpected bf16 tensor metadata: " + name);
        }
        const std::vector<uint8_t> raw = pack.read_tensor(name);
        Bf16Mat m{};
        m.rows = rows;
        m.cols = cols;
        m.w = da<u32>(raw.size() / 4u);
        check_hip(hipMemcpy(m.w, raw.data(), raw.size(), hipMemcpyHostToDevice), "hipMemcpy bf16");
        return m;
    }

    float* load_f32(const std::string& name, size_t elems) {
        const Df2nTensor& t = pack.get(name);
        if (t.dtype != "f32" || static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols) != elems) {
            throw std::runtime_error("unexpected f32 tensor metadata: " + name);
        }
        const std::vector<uint8_t> raw = pack.read_tensor(name);
        float* d = da<float>(elems);
        check_hip(hipMemcpy(d, raw.data(), raw.size(), hipMemcpyHostToDevice), "hipMemcpy f32");
        return d;
    }

    Bf16Mat load_head_bin(const std::string& path) {
        int fd = -1;
        if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) {
            throw std::runtime_error("cannot open head.bin: " + path);
        }
        constexpr size_t kBytes = static_cast<size_t>(NV) * static_cast<size_t>(H) * 2u;
        const int64_t len = _filelengthi64(fd);
        if (len != static_cast<int64_t>(kBytes)) {
            _close(fd);
            throw std::runtime_error("head.bin size mismatch: " + path);
        }
        Bf16Mat m{};
        m.rows = NV;
        m.cols = H;
        m.w = da<u32>(kBytes / 4u);
        std::vector<uint8_t> buf(32u << 20);
        for (size_t off = 0, n = 0; off < kBytes; off += n) {
            n = std::min(buf.size(), kBytes - off);
            forge::read_span(fd, off, buf.data(), n, "head.bin");
            mem.put(reinterpret_cast<uint8_t*>(m.w) + off, buf.data(), n);
        }
        _close(fd);
        return m;
    }

    void embed_raw(int tok, float* dst) const {
        if (embed_fn) {
            if (embed_fn(embed_ctx, tok, dst) != 0) throw std::runtime_error("embed callback failed");
            return;
        }
        if (tok < 0 || tok >= NV) throw std::out_of_range("token id out of range in embed_raw");
        if (embed_fd < 0) throw std::logic_error("embed.bin not open");
        constexpr size_t kRowBytes = static_cast<size_t>(H) * 2u;
        const uint64_t off = static_cast<uint64_t>(tok) * kRowBytes;
        if (off + kRowBytes > embed_size) throw std::runtime_error("embed.bin read out of bounds");
        uint16_t raw[H];
        if (_lseeki64(embed_fd, static_cast<int64_t>(off), SEEK_SET) < 0) {
            throw std::runtime_error("embed.bin seek failed");
        }
        size_t done = 0;
        while (done < kRowBytes) {
            const int got = _read(embed_fd, reinterpret_cast<uint8_t*>(raw) + done, static_cast<unsigned>(kRowBytes - done));
            if (got <= 0) throw std::runtime_error("embed.bin short read");
            done += static_cast<size_t>(got);
        }
        for (int i = 0; i < H; ++i) dst[i] = bf16_fast(raw[i]);
    }

    void fill_rope(int pos, float* cs) const {
        for (int i = 0; i < 64; ++i) {
            const double a = static_cast<double>(pos) * inv_freq[i];
            cs[i] = static_cast<float>(std::cos(a));
            cs[64 + i] = static_cast<float>(std::sin(a));
        }
    }

    void launch_q4(const Q4Mat& m, const float* X, float* Y, int nt, int xstride, int ystride, int yoff) {
        const dim3 grid(static_cast<u32>((m.rows + 3) / 4));
        const dim3 blk(128u);
        if (nt <= 4) {
            k_q4_gemm_df2n<4><<<grid, blk, 0, st>>>(m.q, m.d, X, Y, m.rows, m.cols, nt, xstride, ystride, yoff);
        } else {
            k_q4_gemm_df2n<BLK><<<grid, blk, 0, st>>>(m.q, m.d, X, Y, m.rows, m.cols, nt, xstride, ystride, yoff);
        }
    }

    void launch_bf16(const Bf16Mat& m, const float* X, float* Y, int nt, int xstride, int ystride, int yoff) {
        const dim3 grid(static_cast<u32>((m.rows + 3) / 4));
        const dim3 blk(128u);
        if (nt <= 4) {
            k_bf16_gemm_df2n<4><<<grid, blk, 0, st>>>(m.w, X, Y, m.rows, m.cols, nt, xstride, ystride, yoff);
        } else {
            k_bf16_gemm_df2n<BLK><<<grid, blk, 0, st>>>(m.w, X, Y, m.rows, m.cols, nt, xstride, ystride, yoff);
        }
    }

    explicit HipMistral5Drafter(const ForgeHipDrafterConfig& cfg) {
        if (!cfg.drafter_dir || !cfg.model_dir) {
            throw std::invalid_argument("drafter_dir and model_dir are required");
        }
        const double t0 = now_seconds();
        pack.open_and_validate(cfg.drafter_dir);
        rope_theta = cfg.rope_theta > 0.0f ? cfg.rope_theta : ROPE_THETA_DEF;
        mask_id = cfg.mask_id > 0 ? cfg.mask_id : MASK_ID_DEF;
        kv_fp16 = cfg.kv_fp16 ? 1 : 0;
        if (const char* fenv = std::getenv("FORGE_M5_DF2N_FULL_CTX"); fenv && fenv[0]) {
            full_ctx_cap = std::max(WIN, std::atoi(fenv));
        } else {
            full_ctx_cap = FULL_CTX_DEF;
        }
        win_full = forge::exec::WindowTracker(full_ctx_cap);
        for (int i = 0; i < 64; ++i) {
            inv_freq[i] = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / static_cast<double>(HD));
        }

        const std::string model_dir(cfg.model_dir);
        const std::string head_path = model_dir + "/head.bin";
        const std::string embed_path = model_dir + "/embed.bin";
        if (!std::filesystem::is_regular_file(head_path)) {
            throw std::runtime_error("missing head.bin: " + head_path);
        }
        embed_fn = cfg.embed_fn;
        embed_ctx = cfg.embed_ctx;
        if (!embed_fn) {
            if (_sopen_s(&embed_fd, embed_path.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0)) {
                throw std::runtime_error("cannot open embed.bin: " + embed_path);
            }
            embed_size = static_cast<uint64_t>(_filelengthi64(embed_fd));
            if (embed_size != static_cast<uint64_t>(NV) * static_cast<uint64_t>(H) * 2ull) {
                throw std::runtime_error("embed.bin size mismatch: " + embed_path);
            }
        }

        mem.card = forge::bus::pick(cfg.bus > 0 ? cfg.bus : 6);
        dev = mem.card.dev;
        check_hip(hipSetDevice(dev), "hipSetDevice");
        check_hip(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "hipStreamCreateWithFlags");

        fc = load_bf16("fc.weight", H, FEAT);
        hidden_norm = load_f32("hidden_norm.weight", H);
        final_norm = load_f32("norm.weight", H);
        hproj = load_bf16("candidate_selector.hidden_projection.weight", SEL, H);
        {
            const std::vector<uint8_t> bp = pack.read_tensor("candidate_selector.predecessor_codebook");
            const std::vector<uint8_t> bs = pack.read_tensor("candidate_selector.successor_codebook");
            if (bp.size() != static_cast<size_t>(NV) * SEL * 2u || bs.size() != static_cast<size_t>(NV) * SEL * 2u) {
                throw std::runtime_error("DF2N codebook size mismatch");
            }
            bookp.resize(bp.size() / 2u);
            books.resize(bs.size() / 2u);
            std::memcpy(bookp.data(), bp.data(), bp.size());
            std::memcpy(books.data(), bs.data(), bs.size());
        }

        for (int l = 0; l < NL; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            LayerWeights& lw = ly[l];
            lw.is_full = (l == FULL_LAYER_IDX) ? 1 : 0;
            lw.apply_rope = (l == FULL_LAYER_IDX) ? 0 : 1;
            lw.ring_slots = lw.is_full ? full_ctx_cap : WIN;
            lw.q_proj = load_q4(p + "self_attn.q_proj.weight", NQ, H);
            lw.k_proj = load_q4(p + "self_attn.k_proj.weight", NKV_DIM, H);
            lw.v_proj = load_q4(p + "self_attn.v_proj.weight", NKV_DIM, H);
            lw.o_proj = load_q4(p + "self_attn.o_proj.weight", H, NQ);
            lw.gate_proj = load_q4(p + "mlp.gate_proj.weight", FF, H);
            lw.up_proj = load_q4(p + "mlp.up_proj.weight", FF, H);
            lw.down_proj = load_q4(p + "mlp.down_proj.weight", H, FF);
            lw.attn_kp = load_bf16(p + "attention_conv.kernel_projection.weight", KPR, H);
            lw.mlp_kp = load_bf16(p + "mlp_conv.kernel_projection.weight", KPR, H);
            lw.attn_base = load_f32(p + "attention_conv.base_kernel", 2u * CONV_K * H);
            lw.mlp_base = load_f32(p + "mlp_conv.base_kernel", 2u * CONV_K * H);
            lw.input_norm = load_f32(p + "input_layernorm.weight", H);
            lw.post_norm = load_f32(p + "post_attention_layernorm.weight", H);
            lw.q_norm = load_f32(p + "self_attn.q_norm.weight", HD);
            lw.k_norm = load_f32(p + "self_attn.k_norm.weight", HD);
            const size_t kv_elems = static_cast<size_t>(NKV) * static_cast<size_t>(lw.ring_slots) * static_cast<size_t>(HD);
            const size_t kv_words = kv_fp16 ? ((kv_elems + 1u) / 2u) : kv_elems;
            lw.Kc = da<u32>(kv_words);
            lw.Vc = da<u32>(kv_words);
        }

        head = load_head_bin(head_path);
        memb = da<float>(H);
        {
            std::vector<float> e(H);
            embed_raw(mask_id, e.data());
            check_hip(hipMemcpy(memb, e.data(), size_t(H) * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy memb");
        }

        h = da<float>(size_t(BLK) * H);
        xn = da<float>(size_t(BLK) * H);
        xc = da<float>(size_t(BLK) * H);
        dyn = da<float>(size_t(BLK) * KPR);
        qkv = da<float>(size_t(BLK) * QKV);
        Q = da<float>(size_t(BLK) * NQ);
        Kblk = da<float>(size_t(BLK) * NKV_DIM);
        Vblk = da<float>(size_t(BLK) * NKV_DIM);
        attn_out = da<float>(size_t(BLK) * NQ);
        proj_out = da<float>(size_t(BLK) * H);
        gate = da<float>(size_t(BLK) * FF);
        up = da<float>(size_t(BLK) * FF);
        act = da<float>(size_t(BLK) * FF);
        ctx_h = da<float>(size_t(BLK) * H);
        ctx_hn = da<float>(size_t(BLK) * H);
        ctx_k = da<float>(size_t(BLK) * NKV_DIM);
        ctx_v = da<float>(size_t(BLK) * NKV_DIM);
        logits = da<float>(size_t(BLK) * NV);
        gm = da<float>(size_t(BLK) * 512u);
        thr = da<float>(64u);
        res_i = da<int>(size_t(BLK + BLK * CM));
        res_f = da<float>(size_t(BLK * CM + BLK * SEL));
        din = da<float>(size_t(H + BLK * HD));
        cin = da<float>(size_t(BLK * HD));
        d_ctx_feats = da<float>(size_t(BLK) * FEAT);

        zh = mem.shared<unsigned char>(ZEND);
        zd = mem.shared_dev(zh);
        check_hip(hipDeviceSynchronize(), "df2n load sync");
        load_seconds = now_seconds() - t0;
    }

    ~HipMistral5Drafter() {
        if (dev >= 0) (void)hipSetDevice(dev);
        if (st) {
            (void)hipStreamSynchronize(st);
            if (owns_st) (void)hipStreamDestroy(st);
        }
        if (embed_fd >= 0) _close(embed_fd);
    }

    void bind_runtime(void* drafter_stream, void* helper_stream, int direct_p2p,
                      float** out_ctx_feats, uint32_t** out_tap_flag_dev, uint32_t* out_has_helper) {
        (void)helper_stream;
        (void)direct_p2p;
        if (drafter_stream) {
            check_hip(hipSetDevice(dev), "hipSetDevice bind");
            check_hip(hipStreamSynchronize(st), "sync old drafter stream");
            if (owns_st) (void)hipStreamDestroy(st);
            st = static_cast<hipStream_t>(drafter_stream);
            owns_st = false;
        }
        if (out_ctx_feats) *out_ctx_feats = d_ctx_feats;
        if (out_tap_flag_dev) *out_tap_flag_dev = reinterpret_cast<uint32_t*>(zh + Z_TAP_FLAG);
        if (out_has_helper) *out_has_helper = 0u;
    }

    void reset() {
        win_slide.reset();
        win_full.reset();
    }

    void rewind(int new_len) {
        win_slide.rewind(new_len);
        win_full.rewind(new_len);
    }

    void ctx_put_core(int pos0, int n, const float* d_feats, uint32_t wait_seq, bool nosync) {
        const int slot = (zcsn = (zcsn + 1) & 15);
        const size_t zo = ZCS + size_t(slot) * size_t(BLK * HD) * 4u;
        float* cs = reinterpret_cast<float*>(zh + zo);
        for (int b = 0; b < n; ++b) fill_rope(pos0 + b, cs + b * HD);
#ifdef _WIN32
        _mm_sfence();
#endif
        if (wait_seq != 0u) {
            k_spin_df2n<<<1, 32, 0, st>>>(reinterpret_cast<const u32*>(zd + Z_TAP_FLAG), wait_seq,
                                          reinterpret_cast<u32*>(zd + Z_TAP_ERR), 5u);
        }
        k_dcopy_df2n<<<(n * HD + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(zd + zo), reinterpret_cast<u32*>(cin), n * HD);
        launch_bf16(fc, d_feats, ctx_h, n, FEAT, H, 0);
        k_rms_df2n<<<n, 256, 0, st>>>(ctx_h, hidden_norm, ctx_hn, H, n, rms_eps);
        for (int l = 0; l < NL; ++l) {
            const LayerWeights& lw = ly[l];
            launch_q4(lw.k_proj, ctx_hn, ctx_k, n, H, NKV_DIM, 0);
            launch_q4(lw.v_proj, ctx_hn, ctx_v, n, H, NKV_DIM, 0);
            k_ctxkv_df2n<<<n * NKV, 128, 0, st>>>(
                ctx_k, ctx_v, lw.k_norm, cin, lw.Kc, lw.Vc, lw.ring_slots, pos0, n, lw.apply_rope, kv_fp16, rms_eps);
        }
        if (!nosync) check_hip(hipStreamSynchronize(st), "ctx_put sync");
        else (void)hipStreamQuery(st);
        win_slide.record_put(pos0, n);
        win_full.record_put(pos0, n);
    }

    void ctx_put(int pos0, int n, const float* taps) {
        if (n <= 0) return;
        if (n > BLK) throw std::invalid_argument("ctx_put count exceeds BLK=16");
        const double t0 = now_seconds();
        check_hip(hipSetDevice(dev), "hipSetDevice");
        check_hip(hipMemcpyAsync(d_ctx_feats, taps, size_t(n) * FEAT * sizeof(float), hipMemcpyHostToDevice, st), "hipMemcpy ctx taps");
        ctx_put_core(pos0, n, d_ctx_feats, 0u, false);
        ++stats.ctx_put_calls;
        stats.ctx_put_ms += (now_seconds() - t0) * 1000.0;
    }

    void ctx_put_peer(int pos0, int n, uint32_t seq, bool nosync) {
        if (n <= 0) return;
        if (n > BLK) throw std::invalid_argument("ctx_put_peer count exceeds BLK=16");
        const double t0 = now_seconds();
        check_hip(hipSetDevice(dev), "hipSetDevice");
        ctx_put_core(pos0, n, d_ctx_feats, seq, nosync);
        ++stats.ctx_put_calls;
        stats.ctx_put_ms += (now_seconds() - t0) * 1000.0;
    }

    void submit(int a, int tok) {
        const double t0 = now_seconds();
        anchor_tok = tok;
        check_hip(hipSetDevice(dev), "hipSetDevice");
        float* hin = reinterpret_cast<float*>(zh + ZIN);
        embed_raw(tok, hin);
        for (int b = 0; b < BLK; ++b) fill_rope(a + b, hin + H + b * HD);
#ifdef _WIN32
        _mm_sfence();
#endif
        const double te = now_seconds();
        stats.draft_embed_ms += (te - t0) * 1000.0;

        k_dcopy_df2n<<<(H + BLK * HD + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(zd + ZIN), reinterpret_cast<u32*>(din), H + BLK * HD);
        k_seth_df2n<<<BLK, 256, 0, st>>>(din, memb, h, BLK);
        for (int l = 0; l < NL; ++l) {
            const LayerWeights& lw = ly[l];
            k_rms_df2n<<<BLK, 256, 0, st>>>(h, lw.input_norm, xn, H, BLK, rms_eps);
            launch_bf16(lw.attn_kp, xn, dyn, BLK, H, KPR, 0);
            k_conv4_df2n<<<BLK, 256, 0, st>>>(xn, dyn, lw.attn_base, nullptr, xc, 0, 0, BLK);
            launch_q4(lw.q_proj, xc, qkv, BLK, H, QKV, 0);
            launch_q4(lw.k_proj, xc, qkv, BLK, H, QKV, NQ);
            launch_q4(lw.v_proj, xc, qkv, BLK, H, QKV, NQ + NKV_DIM);
            k_qknorm_rope_df2n<<<BLK * (NH + NKV), 128, 0, st>>>(
                qkv, lw.q_norm, lw.k_norm, din + H, Q, Kblk, Vblk, lw.apply_rope, BLK, rms_eps);
            const int jm = lw.is_full ? win_full.jmin() : win_slide.jmin();
            k_attn_df2n<<<BLK * NH, 128, 0, st>>>(
                Q, lw.Kc, lw.Vc, Kblk, Vblk, attn_out, lw.ring_slots, lw.is_full ? full_ctx_cap : WIN, lw.is_full, a, jm, BLK, kv_fp16);
            launch_q4(lw.o_proj, attn_out, proj_out, BLK, NQ, H, 0);
            k_conv4_df2n<<<BLK, 256, 0, st>>>(proj_out, dyn, lw.attn_base, h, h, 1, 1, BLK);

            k_rms_df2n<<<BLK, 256, 0, st>>>(h, lw.post_norm, xn, H, BLK, rms_eps);
            launch_bf16(lw.mlp_kp, xn, dyn, BLK, H, KPR, 0);
            k_conv4_df2n<<<BLK, 256, 0, st>>>(xn, dyn, lw.mlp_base, nullptr, xc, 0, 0, BLK);
            launch_q4(lw.gate_proj, xc, gate, BLK, H, FF, 0);
            launch_q4(lw.up_proj, xc, up, BLK, H, FF, 0);
            k_swiglu_df2n<<<(BLK * FF + 255) / 256, 256, 0, st>>>(gate, up, act, BLK * FF);
            launch_q4(lw.down_proj, act, proj_out, BLK, FF, H, 0);
            k_conv4_df2n<<<BLK, 256, 0, st>>>(proj_out, dyn, lw.mlp_base, h, h, 1, 1, BLK);
        }

        k_rms_df2n<<<BLK, 256, 0, st>>>(h, final_norm, xn, H, BLK, rms_eps);
        launch_bf16(hproj, xn, res_f + BLK * CM, BLK, H, SEL, 0);
        launch_bf16(head, xn, logits, BLK, H, NV, 0);
        k_gmax_df2n<<<BLK * hwg, 32, 0, st>>>(logits, gm, NV, hwg);
        k_thr_df2n<<<BLK, 256, 0, st>>>(gm, thr, res_i, hwg);
        k_cand_df2n<<<BLK * hwg, 32, 0, st>>>(logits, thr, res_i, res_i + BLK, res_f, NV, hwg);
        const int ni = BLK + BLK * CM;
        const int nf = BLK * CM + BLK * SEL;
        k_dcopy_df2n<<<(ni + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(res_i), reinterpret_cast<u32*>(zd + ZI), ni);
        k_dcopy_df2n<<<(nf + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(res_f), reinterpret_cast<u32*>(zd + ZF), nf);
        k_dflag_df2n<<<1, 32, 0, st>>>(reinterpret_cast<u32*>(zd), ++zseq);
        (void)hipStreamQuery(st);
        in_flight = true;
        stats.draft_launch_ms += (now_seconds() - te) * 1000.0;
    }

    void collect(ForgeHipDraftOut& r) {
        if (!in_flight) throw std::logic_error("collect called without submit");
        in_flight = false;
        const double tw0 = now_seconds();
        const volatile u32* f = reinterpret_cast<const volatile u32*>(zh);
        while (*f != zseq) {
            if (now_seconds() - tw0 > 8.0) throw std::runtime_error("df2n drafter timed out waiting for result flag");
#ifdef _WIN32
            _mm_pause();
#endif
        }
        const u32 tap_err = *reinterpret_cast<const volatile u32*>(zh + Z_TAP_ERR);
        if (tap_err) {
            *reinterpret_cast<volatile u32*>(zh + Z_TAP_ERR) = 0u;
            throw std::runtime_error("df2n drafter timed out waiting for peer taps");
        }
        const double tw1 = now_seconds();
        stats.draft_wait_ms += (tw1 - tw0) * 1000.0;

        const int* ri = reinterpret_cast<const int*>(zh + ZI);
        const float* rf = reinterpret_cast<const float*>(zh + ZF);
        std::memset(&r, 0, sizeof(r));
        r.top_k = ABI_TOPK;
        r.rows = BLK;
        int pred = anchor_tok;
        r.path[0] = anchor_tok;
        for (int b = 1; b < BLK; ++b) {
            const int n1 = std::min(ri[b], CM);
            const int* i1 = ri + BLK + b * CM;
            const float* v1 = rf + b * CM;
            int ord[CM];
            for (int i = 0; i < n1; ++i) ord[i] = i;
            const int take = std::min(n1, TOPK);
            std::partial_sort(ord, ord + take, ord + n1, [&](int x, int y) {
                return v1[x] > v1[y] || (v1[x] == v1[y] && i1[x] < i1[y]);
            });
            const float* hp = rf + BLK * CM + b * SEL;
            std::memcpy(r.hp[b], hp, SEL * sizeof(float));
            float cv[SEL];
            const uint16_t* pb = bookp.data() + size_t(std::clamp(pred, 0, NV - 1)) * SEL;
            for (int k = 0; k < SEL; ++k) cv[k] = bf16_fast(pb[k]) * hp[k];
            int cand32[TOPK]{};
            float unary32[TOPK]{};
            float score32[TOPK]{};
            int best = 0;
            for (int i = 0; i < TOPK; ++i) {
                const int t = i < n1 ? i1[ord[i]] : 0;
                const float u = i < n1 ? v1[ord[i]] : -1.0e30f;
                float s = u;
                if (i < n1) {
                    float d = 0.0f;
                    const uint16_t* sb = books.data() + size_t(std::clamp(t, 0, NV - 1)) * SEL;
                    for (int k = 0; k < SEL; ++k) d = std::fmaf(cv[k], bf16_fast(sb[k]), d);
                    s += d;
                }
                cand32[i] = t;
                unary32[i] = u;
                score32[i] = s;
                if (s > score32[best]) best = i;
            }
            for (int i = 0; i < ABI_TOPK; ++i) {
                r.cand[b][i] = cand32[i];
                r.unary[b][i] = unary32[i];
                r.score[b][i] = score32[i];
            }
            int pick_idx = best;
            if (best >= ABI_TOPK) {
                r.cand[b][ABI_TOPK - 1] = cand32[best];
                r.unary[b][ABI_TOPK - 1] = unary32[best];
                r.score[b][ABI_TOPK - 1] = score32[best];
                pick_idx = ABI_TOPK - 1;
            }
            r.pick[b] = pick_idx;
            r.path[b] = pred = cand32[best];
        }
        ++stats.draft_calls;
        stats.draft_host_ms += (now_seconds() - tw1) * 1000.0;
    }

    void draft(int a, int tok, ForgeHipDraftOut& r) {
        submit(a, tok);
        collect(r);
    }

    void pair(int pred_tok, const int* cand, const float* hp, float* out_pair) {
        const double t0 = now_seconds();
        float cv[SEL];
        const uint16_t* pb = bookp.data() + size_t(std::clamp(pred_tok, 0, NV - 1)) * SEL;
        for (int k = 0; k < SEL; ++k) cv[k] = bf16_fast(pb[k]) * hp[k];
        for (int i = 0; i < ABI_TOPK; ++i) {
            float d = 0.0f;
            const int cid = std::clamp(cand[i], 0, NV - 1);
            const uint16_t* sb = books.data() + size_t(cid) * SEL;
            for (int k = 0; k < SEL; ++k) d = std::fmaf(cv[k], bf16_fast(sb[k]), d);
            out_pair[i] = d;
        }
        stats.pair_ms += (now_seconds() - t0) * 1000.0;
    }
};

#endif

}

#if !defined(FORGE_LANES) && !defined(__HIP_DEVICE_COMPILE__)

namespace forge::mistral5_drafter {
struct Door : HipMistral5Drafter, forge::door::Quiet {
    using HipMistral5Drafter::HipMistral5Drafter;
    void draft(int at, int token, ForgeHipDraftOut* out) { HipMistral5Drafter::draft(at, token, *out); }
    void collect(ForgeHipDraftOut* out) { HipMistral5Drafter::collect(*out); }
    void head_add(const int32_t*, int) {}
    void tell(ForgeDrafterInfo& to) const {
        to.vocab = to.head_n = NV;
        to.hidden = H;
        to.layers = NL;
        to.window = WIN;
        to.block_size = BLK;
        to.top_k = TOPK;
        to.dend = win_slide.dend();
        to.jmin = win_slide.jmin();
        to.kv_fp16 = kv_fp16;
        to.vram_bytes = vram_bytes;
        to.load_seconds = load_seconds;
    }
};
}

FORGE_DOOR_DRAFTER(forge::mistral5_drafter::Door)

#endif
