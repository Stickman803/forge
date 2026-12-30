#include "../core/ops/rdna2_norms.cuh"
#ifndef FORGE_LANES
#include "../core/bus_select.hpp"
#include "../core/transport.cuh"
#include "forge_drafter.hpp"
#include "hip_glimmer_embed.hpp"
#include <immintrin.h>
#endif
#include "forge_engine_hip_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::hip_drafter {

using namespace forge::ops;
using forge::SO;
using forge::u32;
using forge::u64;

constexpr int H = 6656;
constexpr int FF = 19968;
constexpr int NKV = 8;
constexpr int HD = 128;
constexpr int NQ = 4096;
constexpr int QKV = 6144;
constexpr int NL = 5;
constexpr int BLK = 16;
constexpr int WIN = 2048;
constexpr int NS = 2304;
constexpr int NG = H / 16;
constexpr int KPR = 4 * NG;
constexpr int KPP = 8;
constexpr int NV = 202048;
constexpr int TAPS = 5;
constexpr int FEAT = TAPS * H;
constexpr int SEL = 256;
constexpr int TOPK = 16;
constexpr int CM = 512;
constexpr int NT = 1024;
constexpr int NW = NT / 32;
constexpr int QS = 4;
constexpr int QN = 64 / QS;
constexpr int NPH = 52;
constexpr int NWL = 2 * H + 256;
constexpr int KST = NKV * HD * NS;
constexpr int VST = NKV * NS * HD;
constexpr int XCAP_MAX = 2048;
constexpr float EPS = 1e-5f;
constexpr float kAttnScale = 0.08838834764831845f;

FORGE_FI size_t w_index(int L, int nblk, int S, int tb, int rb, int st, int lane) {
    return L == 2 ? ((size_t)st * (size_t)nblk + (size_t)rb) * 32u + (size_t)lane
         : L == 1 ? (((size_t)(rb / tb) * (size_t)S + (size_t)st) * (size_t)tb + (size_t)(rb % tb)) * 32u + (size_t)lane
                  : ((size_t)rb * (size_t)S + (size_t)st) * 32u + (size_t)lane;
}

typedef u32 u32x16_dr __attribute__((ext_vector_type(16)));

template <int B, int R, int L>
__global__ void __launch_bounds__(256, (B == 16 && R == 2) ? 6 : 1) k16(
    const uint4* W_, const SO* so_, const u32* X_, const float* GS_, float* out_,
    int nblk, int S, int GP, int nrt, int wpg) {
    const int lane = lane_id();
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int tile = rfl((int)(blockIdx.x % (u32)nrt));
    const int p = rfl((int)(blockIdx.x / (u32)nrt));
    const int rb0 = rfl((tile * wpg + wv) * R);
    if (rb0 >= nblk) return;

    const Gptr<const u32x4> W = (Gptr<const u32x4>)W_;
    const Gptr<const u32> so = (Gptr<const u32>)so_;
    const Gptr<float> out = (Gptr<float>)out_;
    const u32 FORGE_AS4* X = (const u32 FORGE_AS4*)uni(X_);
    const float FORGE_AS4* GS = (const float FORGE_AS4*)uni(GS_);
    const int G = rfl(S / 8);
    const int rows = rfl(nblk * 32);
    const size_t stride = L == 2 ? (size_t)rfl(nblk * 32) : L == 1 ? (size_t)rfl(wpg * R * 32) : 32u;
    const u32 at16 = (u32)lane * 16u;

    Gptr<const u32x4> w[R];
    Gptr<const u32> q[R];
    float y[R][B];
    const int g0 = rfl(p * GP), g1 = rfl((p + 1) * GP);
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        w[rr] = W + w_index(L, nblk, S, wpg * R, rb0 + rr, g0 * 8, 0);
        q[rr] = so + (size_t)(rb0 + rr) * (size_t)G * 32u;
#pragma unroll
        for (int b = 0; b < B; ++b) y[rr][b] = 0.0f;
    }
#pragma nounroll
    for (int g = g0; g < g1; ++g) {
        int acc[R][B];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
#pragma unroll
            for (int b = 0; b < B; ++b) acc[rr][b] = 0;
        }
#pragma nounroll
        for (int j = 0; j < 8; ++j) {
            const int st = g * 8 + j;
            u32x4 v[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                v[rr] = *(Gptr<const u32x4>)((Gptr<const char>)w[rr] + at16);
                w[rr] += stride;
            }
            if constexpr (B == 16) {
                const u32x16_dr FORGE_AS4* const x16 = (const u32x16_dr FORGE_AS4*)(X + (size_t)st * 8u * 16u);
                u32x16_dr x0 = x16[0];
                u32x16_dr x1 = x16[1];
                u32x16_dr x2 = x16[2];
                u32x16_dr x3;
                auto step16 = [&](int c, const u32x16_dr& xv, u32x16_dr& nxt, bool do_load) __attribute__((always_inline)) {
                    u32 nb[R];
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const u32 wd = v[rr][c >> 1];
                        nb[rr] = ((c & 1) ? (wd >> 4) : wd) & 0x0F0F0F0Fu;
                        acc[rr][0] = dot4(nb[rr], xv[0], acc[rr][0]);
                    }
                    FORGE_PIN();
                    if (do_load) nxt = x16[c + 3];
                    FORGE_PIN();
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
                        for (int b = 1; b < 16; ++b) acc[rr][b] = dot4(nb[rr], xv[b], acc[rr][b]);
                    }
                    FORGE_PIN();
                };
                step16(0, x0, x3, true);
                step16(1, x1, x0, true);
                step16(2, x2, x1, true);
                step16(3, x3, x2, true);
                step16(4, x0, x3, true);
                step16(5, x1, x0, false);
                step16(6, x2, x0, false);
                step16(7, x3, x0, false);
            } else {
                const u32 FORGE_AS4* x = X + (size_t)st * 8u * (size_t)B;
                u32 xa[B], xb[B];
#pragma unroll
                for (int b = 0; b < B; ++b) xa[b] = x[b];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const u32 lo = v[rr][d] & 0x0F0F0F0Fu;
#pragma unroll
                        for (int b = 0; b < B; ++b) acc[rr][b] = dot4(lo, xa[b], acc[rr][b]);
                    }
                    FORGE_PIN();
#pragma unroll
                    for (int b = 0; b < B; ++b) xb[b] = x[(2 * d + 1) * B + b];
                    if (d < 3) {
#pragma unroll
                        for (int b = 0; b < B; ++b) xa[b] = x[(2 * d + 2) * B + b];
                    }
                    FORGE_PIN();
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const u32 hi = (v[rr][d] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                        for (int b = 0; b < B; ++b) acc[rr][b] = dot4(hi, xb[b], acc[rr][b]);
                    }
                }
            }
        }
        const u32 at4 = quarter(at16);
        float gs[B];
#pragma unroll
        for (int b = 0; b < B; ++b) gs[b] = GS[(size_t)g * (size_t)B + (size_t)b];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const SO s = __builtin_bit_cast(SO, *(Gptr<const u32>)((Gptr<const char>)(q[rr] + (size_t)g * 32u) + at4));
            const float sc = (float)s.s;
            const float of = (float)s.o;
#pragma unroll
            for (int b = 0; b < B; ++b) y[rr][b] += sc * ((float)acc[rr][b] + of * gs[b]);
        }
    }
    const size_t lane_out = (size_t)(at16 >> 4);
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            out[((size_t)p * (size_t)B + (size_t)b) * (size_t)rows + (size_t)(rb0 + rr) * 32u + lane_out] = y[rr][b];
        }
    }
}

__global__ void __launch_bounds__(256) k16_repack(
    const unsigned char* src_, int rowbytes, int c0bytes, int S, int nrows, uint4* dst_, int L, int nblk, int tb, int row0) {
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const int r = (int)(idx / (size_t)S);
    const int st = (int)(idx % (size_t)S);
    if (r >= nrows) return;
    const Gptr<const unsigned char> src = (Gptr<const unsigned char>)src_;
    const Gptr<u32x4> dst = (Gptr<u32x4>)dst_;
    const int rr = row0 + r;
    const Gptr<const unsigned char> p = src + (size_t)r * (size_t)rowbytes + (size_t)c0bytes + (size_t)st * 16u;
    dst[w_index(L, nblk, S, tb, rr / 32, st, rr % 32)] = *(Gptr<const u32x4>)p;
}

__global__ void __launch_bounds__(256) k16_repack_so(
    const unsigned char* sc_, const unsigned char* of_, int Gfile, int g0, int G, int nrows, SO* dst_, int row0) {
    const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const int r = (int)(idx / (size_t)G);
    const int g = (int)(idx % (size_t)G);
    if (r >= nrows) return;
    const Gptr<const _Float16> sc = (Gptr<const _Float16>)sc_;
    const Gptr<const _Float16> of = (Gptr<const _Float16>)of_;
    const Gptr<u32> dst = (Gptr<u32>)dst_;
    const int rr = row0 + r;
    SO e;
    e.s = sc[(size_t)r * (size_t)Gfile + (size_t)(g0 + g)];
    e.o = of[(size_t)r * (size_t)Gfile + (size_t)(g0 + g)];
    dst[((size_t)(rr / 32) * (size_t)G + (size_t)g) * 32u + (size_t)(rr % 32)] = __builtin_bit_cast(u32, e);
}

template <int PL>
FORGE_FI float psum_g(Gptr<const float> out, int P, int Bp, int rows, int b, int r) {
    float a = 0.0f;
    for (int p = 0; p < P; ++p) {
        const Gptr<const float> o = out + ((size_t)p * (size_t)Bp + (size_t)(b * PL)) * (size_t)rows + (size_t)r;
        a += PL == 2 ? o[0] * 256.0f + o[rows] : o[0];
    }
    return a;
}

FORGE_FI void psum8_g1(Gptr<const float> out, int P, int Bp, int rows, int b, int col, float (&acc)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
#pragma nounroll
    for (int p = 0; p < P; ++p) {
        float t[8];
        load8(out + ((size_t)p * (size_t)Bp + (size_t)b) * (size_t)rows + (size_t)col, t);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += t[k];
    }
}

FORGE_FI void add_f16x8(Gptr<const _Float16> base, float (&acc)[8]) {
    const u32x4 pk = *(Gptr<const u32x4>)base;
    const u32 w[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const _Float16 lo = __builtin_bit_cast(_Float16, (unsigned short)(w[m] & 0xFFFFu));
        const _Float16 hi = __builtin_bit_cast(_Float16, (unsigned short)(w[m] >> 16));
        acc[2 * m + 0] += (float)lo;
        acc[2 * m + 1] += (float)hi;
    }
}

FORGE_FI float kv_read(Gptr<const u32> base, size_t idx, int fp16) {
    if (fp16) return (float)((Gptr<const _Float16>)base)[idx];
    return ((Gptr<const float>)base)[idx];
}

FORGE_FI void kv_write(Gptr<u32> base, size_t idx, float val, int fp16) {
    if (fp16) ((Gptr<_Float16>)base)[idx] = (_Float16)val;
    else ((Gptr<float>)base)[idx] = val;
}

FORGE_FI float block_sum(float v, LdsReal* red) {
    return team_sum<NW>(v, (int)(threadIdx.x >> 5), red);
}

FORGE_FI float block_max(float v, LdsReal* red) {
    return team_max<NW>(v, (int)(threadIdx.x >> 5), red);
}

template <int PL>
FORGE_FI void kq8_body(Gptr<const float> s, int n, Gptr<u32> X, Gptr<float> xs, int b, LdsReal* red) {
    const int tid = (int)threadIdx.x;
    const int Bp = BLK * PL;
    float m = 0.0f;
    for (int c = tid; c < n; c += NT) m = fmaxf(m, fabsf(s[c]));
    m = block_max(m, red);
    const int qmax = PL == 2 ? 32639 : 127;
    const float sc = fmaxf(m / (float)qmax, 5.9604645e-8f);
    if (tid == 0) xs[b] = sc;
    const float inv = rcpn(sc);
    for (int j = tid; j < n / 4; j += NT) {
        const f32x4 v4 = *(Gptr<const f32x4>)(s + j * 4);
        const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
        u32 w0 = 0u;
        u32 w1 = 0u;
        for (int k = 0; k < 4; ++k) {
            int q = (int)rintf(vv[k] * inv);
            q = q > qmax ? qmax : q < -qmax ? -qmax : q;
            if constexpr (PL == 2) {
                const int hi = (q + 128) >> 8;
                const int lo = q - hi * 256;
                w0 |= (u32)(hi & 255) << (8 * k);
                w1 |= (u32)(lo & 255) << (8 * k);
            } else {
                w0 |= (u32)(q & 255) << (8 * k);
            }
        }
        X[(size_t)j * (size_t)Bp + (size_t)(b * PL)] = w0;
        if constexpr (PL == 2) X[(size_t)j * (size_t)Bp + (size_t)(b * PL + 1)] = w1;
    }
}

template <int PL>
FORGE_FI void kq_body(Gptr<const float> s, int n, int Bp, Gptr<u32> X, Gptr<float> GS, Gptr<float> xs, int nseg, int b, LdsReal* red, int* gs_lds, float* scs_lds) {
    const int tid = (int)threadIdx.x;
    const int seg = n / nseg;
    const int qmax = PL == 2 ? 32639 : 127;
    if (tid < 160) {
        for (int p = 0; p < PL; ++p) gs_lds[p * 160 + tid] = 0;
    }
    lds_barrier();
    for (int sg = 0; sg < nseg; ++sg) {
        float m = 0.0f;
        for (int c = sg * seg + tid; c < (sg + 1) * seg; c += NT) m = fmaxf(m, fabsf(s[c]));
        m = block_max(m, red);
        if (tid == 0) {
            const float sc = fmaxf(m / (float)qmax, 5.9604645e-8f);
            scs_lds[sg] = sc;
            xs[b * nseg + sg] = sc;
        }
        lds_barrier();
    }
    for (int j0 = 0; j0 < n / 4; j0 += NT) {
        const int j = j0 + tid;
        int s0 = 0;
        int s1 = 0;
        int gidx = 0;
        if (j < n / 4) {
            const int c0 = (j / 8) * 32 + ((j % 8) / 2) * 8 + (j & 1);
            gidx = c0 / 256;
            const float inv = rcpn(scs_lds[c0 / seg]);
            u32 w0 = 0u;
            u32 w1 = 0u;
            for (int k = 0; k < 4; ++k) {
                int q = (int)rintf(s[c0 + 2 * k] * inv);
                q = q > qmax ? qmax : q < -qmax ? -qmax : q;
                if constexpr (PL == 2) {
                    const int hi = (q + 128) >> 8;
                    const int lo = q - hi * 256;
                    w0 |= (u32)(hi & 255) << (8 * k);
                    w1 |= (u32)(lo & 255) << (8 * k);
                    s0 += hi;
                    s1 += lo;
                } else {
                    w0 |= (u32)(q & 255) << (8 * k);
                    s0 += q;
                }
            }
            X[(size_t)j * (size_t)Bp + (size_t)(b * PL)] = w0;
            if constexpr (PL == 2) X[(size_t)j * (size_t)Bp + (size_t)(b * PL + 1)] = w1;
        }
        s0 = wsum32i(s0);
        if constexpr (PL == 2) s1 = wsum32i(s1);
        if (lane_id() == 0 && j < n / 4) {
            atomicAdd(&gs_lds[gidx], s0);
            if constexpr (PL == 2) atomicAdd(&gs_lds[160 + gidx], s1);
        }
    }
    lds_barrier();
    for (int i = tid; i < n / 256; i += NT) {
        for (int p = 0; p < PL; ++p) GS[(size_t)i * (size_t)Bp + (size_t)(b * PL + p)] = (float)gs_lds[p * 160 + i];
    }
}

template <int PL>
__global__ void __launch_bounds__(NT) kq_kern(const float* src_, int stride, int n, int Bp, u32* X_, float* GS_, float* xs_, int nseg) {
    __shared__ float red[NW];
    __shared__ int gs_lds[PL * 160];
    __shared__ float scs_lds[8];
    const int b = (int)blockIdx.x;
    kq_body<PL>((Gptr<const float>)src_ + (size_t)b * (size_t)stride, n, Bp, (Gptr<u32>)X_, (Gptr<float>)GS_, (Gptr<float>)xs_, nseg, b, (LdsReal*)red, gs_lds, scs_lds);
}

template <int PL>
__global__ void __launch_bounds__(256) k8(const uint4* W_, const u32* Xg_, int* dst_, int rows, int S, int nwg) {
    constexpr int B = BLK * PL;
    const int lane = lane_id();
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int part = rfl((int)(blockIdx.x / (u32)nwg));
    const int rb = rfl((int)(blockIdx.x % (u32)nwg) * 8 + wv);
    if (rb * 32 >= rows) return;
    const int SP = rfl(S / KPP);
    const u32 FORGE_AS4* X = (const u32 FORGE_AS4*)uni(Xg_) + (size_t)part * (size_t)SP * 4u * (size_t)B;
    Gptr<const u32x4> w = (Gptr<const u32x4>)W_ + ((size_t)rb * (size_t)S + (size_t)part * (size_t)SP) * 32u;
    const u32 at16 = (u32)lane * 16u;
    const Gptr<int> dst = (Gptr<int>)dst_;
    int acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0;
    if constexpr (PL == 1) {
        u32x4 t_pre = *(Gptr<const u32x4>)((Gptr<const char>)w + at16);
#pragma nounroll
        for (int s8 = 0; s8 < SP; ++s8) {
            const u32x16_dr FORGE_AS4* const x16 = (const u32x16_dr FORGE_AS4*)(X + (size_t)s8 * 4u * 16u);
            u32x16_dr buf0 = x16[0];
            u32x16_dr buf1 = x16[1];
            FORGE_PIN();
            const u32x4 t = t_pre;
            if (s8 + 1 < SP) w += 32;
            t_pre = *(Gptr<const u32x4>)((Gptr<const char>)w + at16);
            FORGE_PIN();
#pragma unroll
            for (int b = 0; b < 16; ++b) acc[b] = dot4(t.x, buf0[b], acc[b]);
            FORGE_PIN();
            buf0 = x16[2];
            FORGE_PIN();
#pragma unroll
            for (int b = 0; b < 16; ++b) acc[b] = dot4(t.y, buf1[b], acc[b]);
            FORGE_PIN();
            acc[0] = dot4(t.z, buf0[0], acc[0]);
            FORGE_PIN();
            buf1 = x16[3];
            FORGE_PIN();
#pragma unroll
            for (int b = 1; b < 16; ++b) acc[b] = dot4(t.z, buf0[b], acc[b]);
            FORGE_PIN();
#pragma unroll
            for (int b = 0; b < 16; ++b) acc[b] = dot4(t.w, buf1[b], acc[b]);
            FORGE_PIN();
        }
    } else {
        for (int s8 = 0; s8 < SP; s8 += 4) {
            u32x4 t[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) t[j] = *(Gptr<const u32x4>)((Gptr<const char>)(w + (size_t)(s8 + j) * 32u) + at16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 v[4] = {t[j].x, t[j].y, t[j].z, t[j].w};
                const u32 FORGE_AS4* x = X + (size_t)(s8 + j) * 4u * (size_t)B;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
#pragma unroll
                    for (int b = 0; b < B; ++b) acc[b] = dot4(v[d], x[d * B + b], acc[b]);
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) dst[((size_t)part * (size_t)B + (size_t)b) * (size_t)rows + (size_t)(rb * 32 + lane)] = acc[b];
}

template <int PL>
__global__ void __launch_bounds__(256) k8sum(const int* part_, const float* rs_, const float* xs_, float* dst_, int rows) {
    constexpr int B = BLK * PL;
    const int nw = (rows + 255) / 256;
    const int b = (int)(blockIdx.x / (u32)nw);
    const int r = (int)(blockIdx.x % (u32)nw) * 256 + (int)threadIdx.x;
    if (r >= rows) return;
    const Gptr<const int> part = (Gptr<const int>)part_;
    const Gptr<const float> rs = (Gptr<const float>)rs_;
    const Gptr<const float> xs = (Gptr<const float>)xs_;
    const Gptr<float> dst = (Gptr<float>)dst_;
    int hi = 0;
    int lo = 0;
    for (int p = 0; p < KPP; ++p) {
        hi += part[((size_t)p * (size_t)B + (size_t)(b * PL)) * (size_t)rows + (size_t)r];
        if constexpr (PL == 2) lo += part[((size_t)p * (size_t)B + (size_t)(b * PL + 1)) * (size_t)rows + (size_t)r];
    }
    dst[(size_t)b * (size_t)rows + (size_t)r] = rs[r] * xs[b] * (PL == 2 ? (float)hi * 256.0f + (float)lo : (float)hi);
}

__global__ void __launch_bounds__(256) k_seth(const float* din_, const float* memb_, float* h_) {
    const int b = (int)blockIdx.x;
    const Gptr<const float> src = b ? (Gptr<const float>)memb_ : (Gptr<const float>)din_;
    const Gptr<float> dst = (Gptr<float>)h_ + (size_t)b * (size_t)H;
    for (int c = (int)threadIdx.x; c < H; c += 256) dst[c] = src[c];
}

template <int PL>
__global__ void __launch_bounds__(NT) k_normN(const float* h_, const float* w_, float* xn_, float* xt_, u32* X8_, float* xs8_, int wxt) {
    __shared__ float red[NW];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> h = (Gptr<const float>)h_ + (size_t)b * (size_t)H;
    const Gptr<const float> w = (Gptr<const float>)w_;
    const Gptr<float> xn = (Gptr<float>)xn_ + (size_t)b * (size_t)H;
    const Gptr<float> xt = (Gptr<float>)xt_;
    float ss = 0.0f;
    for (int c = tid; c < H; c += NT) {
        const float v = h[c];
        ss = fmaf(v, v, ss);
    }
    const float r = rsqn(block_sum(ss, (LdsReal*)red) * (1.0f / (float)H) + EPS);
    for (int c = tid; c < H; c += NT) {
        const float v = h[c] * r * w[c];
        xn[c] = v;
        if (wxt) xt[(size_t)c * (size_t)BLK + (size_t)b] = v;
    }
    lds_barrier();
    kq8_body<PL>(xn, H, (Gptr<u32>)X8_, (Gptr<float>)xs8_, b, (LdsReal*)red);
}

__global__ void __launch_bounds__(256) k_fgemm(const float* W_, const float* Xt_, float* out_, int rows, int K, int CP, int nwg) {
    const int lane = lane_id();
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int p = rfl((int)(blockIdx.x / (u32)nwg));
    const int rb = (rfl((int)(blockIdx.x % (u32)nwg))) * 8 + wv;
    if (rb * 32 >= rows) return;
    const float FORGE_AS4* x = (const float FORGE_AS4*)uni(Xt_) + (size_t)p * (size_t)CP * (size_t)BLK;
    const Gptr<const float> w = (Gptr<const float>)W_ + ((size_t)rb * (size_t)K + (size_t)p * (size_t)CP) * 32u + (size_t)lane;
    const Gptr<float> out = (Gptr<float>)out_;
    float y[BLK];
#pragma unroll
    for (int b = 0; b < BLK; ++b) y[b] = 0.0f;
    for (int c = 0; c < CP; ++c) {
        const float v = w[(size_t)c * 32u];
#pragma unroll
        for (int b = 0; b < BLK; ++b) y[b] = fmaf(v, x[c * BLK + b], y[b]);
    }
#pragma unroll
    for (int b = 0; b < BLK; ++b) out[((size_t)p * (size_t)BLK + (size_t)b) * (size_t)rows + (size_t)(rb * 32 + lane)] = y[b];
}

template <int PL>
__global__ void __launch_bounds__(NT) k_convpreN(const float* xn_, const float* dyn_, const float* base_, float* xc_, u32* X_, float* GS_, float* xs_) {
    __shared__ float red[NW];
    __shared__ int gs_lds[PL * 160];
    __shared__ float scs_lds[8];
    const int b = (int)blockIdx.x;
    const Gptr<const float> xn = (Gptr<const float>)xn_;
    const Gptr<const float> dyn = (Gptr<const float>)dyn_;
    const Gptr<const float> base = (Gptr<const float>)base_;
    const Gptr<float> xc = (Gptr<float>)xc_ + (size_t)b * (size_t)H;
    for (int c = (int)threadIdx.x; c < H; c += NT) {
        const int g = c / 16;
        float v = (base[c] + dyn[(size_t)b * (size_t)KPR + (size_t)g]) * xn[(size_t)b * (size_t)H + (size_t)c];
        if (b) {
            v += (base[H + c] + dyn[(size_t)b * (size_t)KPR + (size_t)NG + (size_t)g]) * xn[(size_t)(b - 1) * (size_t)H + (size_t)c];
        }
        xc[c] = v;
    }
    lds_barrier();
    kq_body<PL>(xc, H, BLK * PL, (Gptr<u32>)X_, (Gptr<float>)GS_, (Gptr<float>)xs_, 1, b, (LdsReal*)red, gs_lds, scs_lds);
}

template <int PL>
__global__ void __launch_bounds__(128) k_attn_prep(
    const float* out_, int P, const float* xs_, const float* nwq_, const float* nwk_, const float* rope_,
    float* Q_, u32* Kc_, u32* Vc_, int kv_fp16) {
    __shared__ float red[128];
    const int b = (int)(blockIdx.x / 40u);
    const int hq = (int)(blockIdx.x % 40u);
    const int d = (int)threadIdx.x;
    const bool isq = hq < 32;
    const int g = isq ? hq / 4 : hq - 32;
    const Gptr<const float> out = (Gptr<const float>)out_;
    const float s = ((Gptr<const float>)xs_)[b];
    float v = s * psum_g<PL>(out, P, BLK * PL, QKV, b, isq ? hq * HD + d : NQ + g * HD + d);
    red[d] = v * v;
    lds_barrier();
    float ss = wsum32(red[d]);
    __shared__ float wred[4];
    if (lane_id() == 0) wred[d >> 5] = ss;
    lds_barrier();
    ss = wred[0] + wred[1] + wred[2] + wred[3];
    const Gptr<const float> nw = isq ? (Gptr<const float>)nwq_ : (Gptr<const float>)nwk_;
    v = v * rsqn(ss * (1.0f / (float)HD) + EPS) * nw[d];
    red[d] = v;
    lds_barrier();
    const float pr = d < 64 ? -red[d + 64] : red[d - 64];
    const Gptr<const float> cs = (Gptr<const float>)rope_ + (size_t)b * (size_t)HD;
    v = fmaf(v, cs[d & 63], pr * cs[64 + (d & 63)]);
    if (isq) {
        ((Gptr<float>)Q_)[((size_t)g * (size_t)HD + (size_t)d) * 64u + (size_t)(b * 4 + (hq & 3))] = v;
    } else {
        kv_write((Gptr<u32>)Kc_, ((size_t)g * (size_t)HD + (size_t)d) * (size_t)NS + (size_t)(WIN + b), v, kv_fp16);
        const float vv = s * psum_g<PL>(out, P, BLK * PL, QKV, b, NQ + 1024 + g * HD + d);
        kv_write((Gptr<u32>)Vc_, ((size_t)g * (size_t)NS + (size_t)(WIN + b)) * (size_t)HD + (size_t)d, vv, kv_fp16);
    }
}

__global__ void __launch_bounds__(256) k_score3(const u32* Kc_, const float* Qg_, float* S_, int anchor, int jmin, int kv_fp16) {
    __shared__ f32x4 ql[HD * QN / 4];
    const int qg = (int)(blockIdx.x % (u32)QS);
    const int cb = (int)(blockIdx.x / (u32)QS);
    const int g = cb / 9;
    const int slot = (cb % 9) * 256 + (int)threadIdx.x;
    const Gptr<const float> qs = (Gptr<const float>)Qg_ + (size_t)g * (size_t)HD * 64u + (size_t)(qg * QN);
    for (int i = (int)threadIdx.x; i < HD * QN / 4; i += 256) {
        const int dd = i / (QN / 4);
        const int q4 = i % (QN / 4);
        ql[i] = *(Gptr<const f32x4>)(qs + (size_t)dd * 64u + (size_t)(q4 * 4));
    }
    lds_barrier();
    const Gptr<const u32> kc = (Gptr<const u32>)Kc_;
    const size_t kbase = (size_t)g * (size_t)HD * (size_t)NS + (size_t)slot;
    float acc[QN];
#pragma unroll
    for (int i = 0; i < QN; ++i) acc[i] = 0.0f;
    for (int d0 = 0; d0 < HD; d0 += 8) {
        float kv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) kv[u] = kv_read(kc, kbase + (size_t)(d0 + u) * (size_t)NS, kv_fp16);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const f32x4* qq = &ql[(d0 + u) * (QN / 4)];
#pragma unroll
            for (int i4 = 0; i4 < QN / 4; ++i4) {
                const f32x4 t = qq[i4];
                acc[i4 * 4 + 0] = fmaf(kv[u], t.x, acc[i4 * 4 + 0]);
                acc[i4 * 4 + 1] = fmaf(kv[u], t.y, acc[i4 * 4 + 1]);
                acc[i4 * 4 + 2] = fmaf(kv[u], t.z, acc[i4 * 4 + 2]);
                acc[i4 * 4 + 3] = fmaf(kv[u], t.w, acc[i4 * 4 + 3]);
            }
        }
    }
    const int back = slot < WIN ? ((anchor - 1 - slot) % WIN + WIN) % WIN : 0;
    const int j = anchor - 1 - back;
#pragma unroll
    for (int i = 0; i < QN; ++i) {
        const int ig = qg * QN + i;
        const int b = ig / 4;
        const bool vis = slot < WIN ? (anchor > 0 && j >= jmin && (anchor + b - j) < WIN) : (slot < WIN + BLK);
        acc[i] = vis ? expn(acc[i] * kAttnScale) : 0.0f;
    }
    Gptr<f32x4> so = (Gptr<f32x4>)((Gptr<float>)S_ + (((size_t)g * (size_t)QS + (size_t)qg) * (size_t)NS + (size_t)slot) * (size_t)QN);
#pragma unroll
    for (int i4 = 0; i4 < QN / 4; ++i4) {
        so[i4] = f32x4{acc[i4 * 4], acc[i4 * 4 + 1], acc[i4 * 4 + 2], acc[i4 * 4 + 3]};
    }
}

__global__ void __launch_bounds__(160) k_vsum3(const u32* Vc_, const float* Eg_, float* opart_, float* zpart_, int kv_fp16) {
    __shared__ f32x4 pl[256 * QN / 4];
    const int qg = (int)(blockIdx.x % (u32)QS);
    const int cb = (int)(blockIdx.x / (u32)QS);
    const int g = cb / 9;
    const int part = cb % 9;
    const int d = (int)threadIdx.x;
    const Gptr<const f32x4> pg = (Gptr<const f32x4>)((Gptr<const float>)Eg_ + (((size_t)g * (size_t)QS + (size_t)qg) * (size_t)NS + (size_t)(part * 256)) * (size_t)QN);
    for (int i = d; i < 256 * QN / 4; i += 160) pl[i] = pg[i];
    lds_barrier();
    const Gptr<const u32> vc = (Gptr<const u32>)Vc_;
    const size_t vbase = ((size_t)g * (size_t)NS + (size_t)(part * 256)) * (size_t)HD + (size_t)(d & 127);
    float acc[QN];
#pragma unroll
    for (int i = 0; i < QN; ++i) acc[i] = 0.0f;
    for (int s0 = 0; s0 < 256; s0 += 8) {
        float vv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) vv[u] = d < HD ? kv_read(vc, vbase + (size_t)(s0 + u) * (size_t)HD, kv_fp16) : 1.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const f32x4* pp = &pl[(s0 + u) * (QN / 4)];
#pragma unroll
            for (int i4 = 0; i4 < QN / 4; ++i4) {
                const f32x4 t = pp[i4];
                acc[i4 * 4 + 0] = fmaf(vv[u], t.x, acc[i4 * 4 + 0]);
                acc[i4 * 4 + 1] = fmaf(vv[u], t.y, acc[i4 * 4 + 1]);
                acc[i4 * 4 + 2] = fmaf(vv[u], t.z, acc[i4 * 4 + 2]);
                acc[i4 * 4 + 3] = fmaf(vv[u], t.w, acc[i4 * 4 + 3]);
            }
        }
    }
    const Gptr<float> opart = (Gptr<float>)opart_;
    const Gptr<float> zpart = (Gptr<float>)zpart_;
#pragma unroll
    for (int i = 0; i < QN; ++i) {
        const int ig = qg * QN + i;
        if (d < HD) {
            opart[((size_t)part * (size_t)BLK + (size_t)(ig / 4)) * (size_t)NQ + (size_t)((g * 4 + (ig & 3)) * HD + d)] = acc[i];
        } else if (d == HD) {
            zpart[((size_t)part * (size_t)NKV + (size_t)g) * 64u + (size_t)ig] = acc[i];
        }
    }
}

template <int PL>
__global__ void __launch_bounds__(NT) k_ofinN(const float* opart_, const float* zpart_, float* o_, u32* X_, float* GS_, float* xs_) {
    __shared__ float red[NW];
    __shared__ int gs_lds[PL * 160];
    __shared__ float scs_lds[8];
    const int b = (int)blockIdx.x;
    const Gptr<const float> opart = (Gptr<const float>)opart_;
    const Gptr<const float> zpart = (Gptr<const float>)zpart_;
    const Gptr<float> o = (Gptr<float>)o_ + (size_t)b * (size_t)NQ;
    for (int r = (int)threadIdx.x; r < NQ; r += NT) {
        const int hd = r / HD;
        const int g = hd / 4;
        const int i = b * 4 + (hd & 3);
        float a = 0.0f;
        float z = 0.0f;
        for (int p = 0; p < 9; ++p) {
            a += opart[((size_t)p * (size_t)BLK + (size_t)b) * (size_t)NQ + (size_t)r];
            z += zpart[((size_t)p * (size_t)NKV + (size_t)g) * 64u + (size_t)i];
        }
        o[r] = z > 0.0f ? a * rcpn(z) : 0.0f;
    }
    lds_barrier();
    kq_body<PL>(o, NQ, BLK * PL, (Gptr<u32>)X_, (Gptr<float>)GS_, (Gptr<float>)xs_, 1, b, (LdsReal*)red, gs_lds, scs_lds);
}

template <int PL>
__global__ void __launch_bounds__(256) k_psum(const float* out_, int P, int rows, const float* xs_, float* dst_, int stride) {
    const int nw = (rows + 255) / 256;
    const int b = (int)(blockIdx.x / (u32)nw);
    const int r = (int)(blockIdx.x % (u32)nw) * 256 + (int)threadIdx.x;
    if (r >= rows) return;
    const Gptr<const float> xs = (Gptr<const float>)xs_;
    const float sc = xs ? xs[b] : 1.0f;
    ((Gptr<float>)dst_)[(size_t)b * (size_t)stride + (size_t)r] = sc * psum_g<PL>((Gptr<const float>)out_, P, BLK * PL, rows, b, r);
}

template <int PL>
__global__ void __launch_bounds__(NT) k_postN(
    const float* out_, int P, const float* xs_, const float* dyn_, const float* base_,
    float* h_, const float* w_, float* xn_, float* xt_, u32* X8_, float* xs8_, int wxt, const unsigned char* add_) {
    __shared__ float red[NW];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> out = (Gptr<const float>)out_;
    const Gptr<const float> xs = (Gptr<const float>)xs_;
    const Gptr<const float> dyn = (Gptr<const float>)dyn_;
    const Gptr<const float> base = (Gptr<const float>)base_;
    const Gptr<const _Float16> add = (Gptr<const _Float16>)add_;
    const Gptr<float> h = (Gptr<float>)h_ + (size_t)b * (size_t)H;
    const Gptr<const float> w = (Gptr<const float>)w_;
    const Gptr<float> xn = (Gptr<float>)xn_ + (size_t)b * (size_t)H;
    const Gptr<float> xt = (Gptr<float>)xt_;
    float ss = 0.0f;
    for (int c = tid; c < H; c += NT) {
        const int g = c / 16;
        float v = xs[b] * psum_g<PL>(out, P, BLK * PL, H, b, c);
        float pv = b ? xs[b - 1] * psum_g<PL>(out, P, BLK * PL, H, b - 1, c) : 0.0f;
        if (add_) {
            v += (float)add[(size_t)b * (size_t)H + (size_t)c];
            if (b) pv += (float)add[(size_t)(b - 1) * (size_t)H + (size_t)c];
        }
        const float hv = h[c] + (base[2 * H + c] + dyn[(size_t)b * (size_t)KPR + 2u * (size_t)NG + (size_t)g]) * v +
                         (base[3 * H + c] + dyn[(size_t)b * (size_t)KPR + 3u * (size_t)NG + (size_t)g]) * pv;
        h[c] = hv;
        ss = fmaf(hv, hv, ss);
    }
    const float r = rsqn(block_sum(ss, (LdsReal*)red) * (1.0f / (float)H) + EPS);
    for (int c = tid; c < H; c += NT) {
        const float v = h[c] * r * w[c];
        xn[c] = v;
        if (wxt) xt[(size_t)c * (size_t)BLK + (size_t)b] = v;
    }
    lds_barrier();
    kq8_body<PL>(xn, H, (Gptr<u32>)X8_, (Gptr<float>)xs8_, b, (LdsReal*)red);
}

template <int PL>
__global__ void __launch_bounds__(NT) k_swigluN(
    const float* out_, int P, const float* xs_, float* act_, u32* X_, float* GS_, float* xs2_, int nf) {
    __shared__ float red[NW];
    __shared__ int gs_lds[PL * 160];
    __shared__ float scs_lds[8];
    const int b = (int)blockIdx.x;
    const Gptr<const float> out = (Gptr<const float>)out_;
    const float s = ((Gptr<const float>)xs_)[b];
    const Gptr<float> act = (Gptr<float>)act_ + (size_t)b * (size_t)nf;
    for (int r = (int)threadIdx.x; r < nf; r += NT) {
        const float g = s * psum_g<PL>(out, P, BLK * PL, 2 * nf, b, r);
        const float u = s * psum_g<PL>(out, P, BLK * PL, 2 * nf, b, nf + r);
        act[r] = g * sigmn(g) * u;
    }
    lds_barrier();
    kq_body<PL>(act, nf, BLK * PL, (Gptr<u32>)X_, (Gptr<float>)GS_, (Gptr<float>)xs2_, 1, b, (LdsReal*)red, gs_lds, scs_lds);
}

FORGE_FI int clamp_q8_dr(float x) {
    const int q = (int)rintf(x);
    return q > 127 ? 127 : (q < -127 ? -127 : q);
}

FORGE_FI void pack_x8_pair(const float (&v)[8], float inv, Gptr<u32> X8, int Bp, int b, int g, int lane) {
    u32 w0 = 0u, w1 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w0 |= (u32)(clamp_q8_dr(v[k] * inv) & 255) << (8 * k);
        w1 |= (u32)(clamp_q8_dr(v[4 + k] * inv) & 255) << (8 * k);
    }
    const size_t j = (size_t)(g * 64 + lane * 2);
    X8[j * (size_t)Bp + (size_t)b] = w0;
    X8[(j + 1u) * (size_t)Bp + (size_t)b] = w1;
}

FORGE_FI void pack_xq_pair(const float (&v)[8], float inv, Gptr<u32> X, Gptr<float> GS, int Bp, int b, int g, int lane) {
    u32 w0 = 0u, w1 = 0u;
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = clamp_q8_dr(v[2 * k] * inv);
        const int q1 = clamp_q8_dr(v[2 * k + 1] * inv);
        w0 |= (u32)(q0 & 255) << (8 * k);
        w1 |= (u32)(q1 & 255) << (8 * k);
        s += q0 + q1;
    }
    const size_t j = (size_t)(g * 64 + lane * 2);
    X[j * (size_t)Bp + (size_t)b] = w0;
    X[(j + 1u) * (size_t)Bp + (size_t)b] = w1;
    s = wsum32i(s);
    if (lane == 0) GS[(size_t)g * (size_t)Bp + (size_t)b] = (float)s;
}

__global__ void __launch_bounds__(256) kq_kern1_fast(const float* src_, int stride, int Bp, u32* X_, float* GS_, float* xs_) {
    typedef Cols<H, 8> C;
    __shared__ float red[8];
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<const float> src = (Gptr<const float>)src_ + (size_t)b * (size_t)stride;
    float v[C::NG][8];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[i][k] = 0.0f;
        if (C::on(i, w)) {
            load8(src + (size_t)(C::group(i, w) * 256 + lane * 8), v[i]);
#pragma unroll
            for (int k = 0; k < 8; ++k) am = fmaxf(am, fabsf(v[i][k]));
        }
    }
    const float m = team_max<8>(am, w, (LdsReal*)red);
    const float sc = fmaxf(m * (1.0f / 127.0f), 5.9604645e-8f);
    if (threadIdx.x == 0) ((Gptr<float>)xs_)[b] = sc;
    const float inv = rcpn(sc);
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, w)) pack_xq_pair(v[i], inv, (Gptr<u32>)X_, (Gptr<float>)GS_, Bp, b, C::group(i, w), lane);
    }
}

__global__ void __launch_bounds__(256) k_normN_fast(const float* h_, const float* w_, float* xn_, float* xt_, u32* X8_, float* xs8_, int wxt) {
    typedef Cols<H, 8> C;
    __shared__ float red[16];
    const int b = (int)blockIdx.x;
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<const float> h = (Gptr<const float>)h_ + (size_t)b * (size_t)H;
    const Gptr<const float> w = (Gptr<const float>)w_;
    const Gptr<float> xn = (Gptr<float>)xn_ + (size_t)b * (size_t)H;
    const Gptr<float> xt = (Gptr<float>)xt_;
    float hv[C::NG][8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[i][k] = 0.0f;
        if (C::on(i, wv)) {
            load8(h + (size_t)(C::group(i, wv) * 256 + lane * 8), hv[i]);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = fmaf(hv[i][k], hv[i][k], ss);
        }
    }
    const float r = rsqn(team_sum<8>(ss, wv, (LdsReal*)red) * (1.0f / (float)H) + EPS);
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, wv)) {
            const int col = C::group(i, wv) * 256 + lane * 8;
            float wg[8];
            load8(w + (size_t)col, wg);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float val = hv[i][k] * r * wg[k];
                hv[i][k] = val;
                am = fmaxf(am, fabsf(val));
                if (wxt) xt[(size_t)(col + k) * (size_t)BLK + (size_t)b] = val;
            }
            store8(xn + (size_t)col, hv[i]);
        }
    }
    const float m = team_max<8>(am, wv, (LdsReal*)(red + 8));
    const float sc = fmaxf(m * (1.0f / 127.0f), 5.9604645e-8f);
    if (threadIdx.x == 0) ((Gptr<float>)xs8_)[b] = sc;
    const float inv = rcpn(sc);
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, wv)) pack_x8_pair(hv[i], inv, (Gptr<u32>)X8_, BLK, b, C::group(i, wv), lane);
    }
}

__global__ void __launch_bounds__(256) k_convpreN_fast(const float* xn_, const float* dyn_, const float* base_, u32* X_, float* GS_, float* xs_) {
    typedef Cols<H, 8> C;
    __shared__ float red[8];
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<const float> xn_b = (Gptr<const float>)xn_ + (size_t)b * (size_t)H;
    const Gptr<const float> xn_p = b ? ((Gptr<const float>)xn_ + (size_t)(b - 1) * (size_t)H) : xn_b;
    const Gptr<const float> dyn = (Gptr<const float>)dyn_ + (size_t)b * (size_t)KPR;
    const Gptr<const float> base = (Gptr<const float>)base_;
    float v[C::NG][8];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[i][k] = 0.0f;
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            const int g16 = col >> 4;
            float x0[8], b0[8];
            load8(xn_b + (size_t)col, x0);
            load8(base + (size_t)col, b0);
            const float d0 = dyn[g16];
            if (b) {
                float x1[8], b1[8];
                load8(xn_p + (size_t)col, x1);
                load8(base + (size_t)(H + col), b1);
                const float d1 = dyn[NG + g16];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float val = (b0[k] + d0) * x0[k] + (b1[k] + d1) * x1[k];
                    v[i][k] = val;
                    am = fmaxf(am, fabsf(val));
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float val = (b0[k] + d0) * x0[k];
                    v[i][k] = val;
                    am = fmaxf(am, fabsf(val));
                }
            }
        }
    }
    const float m = team_max<8>(am, w, (LdsReal*)red);
    const float sc = fmaxf(m * (1.0f / 127.0f), 5.9604645e-8f);
    if (threadIdx.x == 0) ((Gptr<float>)xs_)[b] = sc;
    const float inv = rcpn(sc);
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, w)) pack_xq_pair(v[i], inv, (Gptr<u32>)X_, (Gptr<float>)GS_, BLK, b, C::group(i, w), lane);
    }
}

__global__ void __launch_bounds__(256) k_score_vsum3_fp16(
    const u32* Kc_, const float* Qg_, const u32* Vc_, float* opart_, float* zpart_,
    int anchor, int jmin) {
    __shared__ u32x4 lds_u_[128 * (QN / 4)];
    __shared__ float lds_sc_[QN];
    FORGE_AS3 u32x4* const lds_u = (FORGE_AS3 u32x4*)lds_u_;
    FORGE_AS3 float* const lds_f = (FORGE_AS3 float*)lds_u_;
    FORGE_AS3 f32x4* const lds_f4 = (FORGE_AS3 f32x4*)lds_u_;
    FORGE_AS3 float* const lds_sc = (FORGE_AS3 float*)lds_sc_;
    const int tid = (int)threadIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const int qg = rfl((int)(blockIdx.x % (u32)QS));
    const int cb = rfl((int)(blockIdx.x / (u32)QS));
    const int g = rfl(cb / 9);
    const int part = rfl(cb % 9);
    const int slot = part * 256 + tid;

    const Gptr<const float> qs = (Gptr<const float>)Qg_ + (size_t)g * (size_t)HD * 64u + (size_t)(qg * QN);
    {
        const int hp = tid >> 2;
        const int i4 = tid & 3;
        const f32x4 q_ev = *(Gptr<const f32x4>)(qs + (size_t)(2 * hp) * 64u + (size_t)(i4 * 4));
        const f32x4 q_od = *(Gptr<const f32x4>)(qs + (size_t)(2 * hp + 1) * 64u + (size_t)(i4 * 4));
        lds_u[tid] = u32x4{
            pack_half(q_ev.x, q_od.x),
            pack_half(q_ev.y, q_od.y),
            pack_half(q_ev.z, q_od.z),
            pack_half(q_ev.w, q_od.w)
        };
    }
    lds_barrier();

    const Gptr<const uint16_t> kc16 = (Gptr<const uint16_t>)Kc_ + (size_t)g * (size_t)HD * (size_t)NS + (size_t)slot;
    auto load_kp = [&](int d0, u32 (&kp)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const u32 lo = (u32)kc16[(size_t)(d0 + 2 * m) * (size_t)NS];
            const u32 hi = (u32)kc16[(size_t)(d0 + 2 * m + 1) * (size_t)NS];
            kp[m] = lo | (hi << 16);
        }
    };
    float acc[QN];
#pragma unroll
    for (int i = 0; i < QN; ++i) acc[i] = 0.0f;
    u32 kp_cur[4];
    load_kp(0, kp_cur);
#pragma nounroll
    for (int hp0 = 0; hp0 < 64; hp0 += 4) {
        u32 kp_nxt[4];
        if (hp0 + 4 < 64) load_kp((hp0 + 4) * 2, kp_nxt);
        FORGE_PIN();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const FORGE_AS3 u32x4* qq = &lds_u[(hp0 + m) * (QN / 4)];
#pragma unroll
            for (int i4 = 0; i4 < QN / 4; ++i4) {
                const u32x4 t = qq[i4];
                acc[i4 * 4 + 0] = fdot2(kp_cur[m], t.x, acc[i4 * 4 + 0]);
                acc[i4 * 4 + 1] = fdot2(kp_cur[m], t.y, acc[i4 * 4 + 1]);
                acc[i4 * 4 + 2] = fdot2(kp_cur[m], t.z, acc[i4 * 4 + 2]);
                acc[i4 * 4 + 3] = fdot2(kp_cur[m], t.w, acc[i4 * 4 + 3]);
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) kp_cur[m] = kp_nxt[m];
    }

    const int back = slot < WIN ? ((anchor - 1 - slot) % WIN + WIN) % WIN : 0;
    const int j = anchor - 1 - back;
#pragma unroll
    for (int i = 0; i < QN; ++i) {
        const int ig = qg * QN + i;
        const int b = ig / 4;
        const bool vis = slot < WIN ? (anchor > 0 && j >= jmin && (anchor + b - j) < WIN) : (slot < WIN + BLK);
        acc[i] = vis ? expn(acc[i] * kAttnScale) : 0.0f;
    }
    lds_barrier();

#pragma unroll
    for (int i = 0; i < QN; ++i) {
        const float ws = wsum32(acc[i]);
        const float wm = wmax32(acc[i]);
        if (lane == 0) {
            lds_f[i * 8 + w] = ws;
            lds_f[128 + i * 8 + w] = wm;
        }
    }
    lds_barrier();
    if (w == 0 && lane < QN) {
        float zs = 0.0f, zm = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
            zs += lds_f[lane * 8 + ww];
            zm = fmaxf(zm, lds_f[128 + lane * 8 + ww]);
        }
        ((Gptr<float>)zpart_)[((size_t)part * (size_t)NKV + (size_t)g) * 64u + (size_t)(qg * QN + lane)] = zs;
        const float sc = fmaxf(zm * (1.0f / 2048.0f), 1.0e-30f);
        lds_sc[lane] = sc;
        lds_f[272 + lane] = rcpn(sc);
    }
    lds_barrier();

    u32 p_packed[QN];
#pragma unroll
    for (int i = 0; i < QN; ++i) {
        const float ps = acc[i] * lds_f[272 + i];
        const float ps_odd = xlanef<1>(ps);
        p_packed[i] = pack_half(ps, ps_odd);
    }
    lds_barrier();
    if ((tid & 1) == 0) {
        const int sp = tid >> 1;
#pragma unroll
        for (int i4 = 0; i4 < QN / 4; ++i4) {
            lds_u[sp * (QN / 4) + i4] = u32x4{p_packed[i4 * 4], p_packed[i4 * 4 + 1], p_packed[i4 * 4 + 2], p_packed[i4 * 4 + 3]};
        }
    }
    lds_barrier();

    const int half = tid >> 7;
    const int d = tid & 127;
    const int sp_begin = half * 64;
    const int sp_end = sp_begin + 64;
    const Gptr<const uint16_t> vc16 = (Gptr<const uint16_t>)Vc_ + ((size_t)g * (size_t)NS + (size_t)(part * 256)) * (size_t)HD + (size_t)d;
    auto load_vp = [&](int sp0, u32 (&vp)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int s_ev = (sp0 + m) * 2;
            const u32 lo = (u32)vc16[(size_t)s_ev * (size_t)HD];
            const u32 hi = (u32)vc16[(size_t)(s_ev + 1) * (size_t)HD];
            vp[m] = lo | (hi << 16);
        }
    };
    float vacc[QN];
#pragma unroll
    for (int i = 0; i < QN; ++i) vacc[i] = 0.0f;
    u32 vp_cur[4];
    load_vp(sp_begin, vp_cur);
#pragma nounroll
    for (int sp0 = sp_begin; sp0 < sp_end; sp0 += 4) {
        u32 vp_nxt[4];
        if (sp0 + 4 < sp_end) load_vp(sp0 + 4, vp_nxt);
        FORGE_PIN();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const FORGE_AS3 u32x4* pp = &lds_u[(sp0 + m) * (QN / 4)];
#pragma unroll
            for (int i4 = 0; i4 < QN / 4; ++i4) {
                const u32x4 t = pp[i4];
                vacc[i4 * 4 + 0] = fdot2(vp_cur[m], t.x, vacc[i4 * 4 + 0]);
                vacc[i4 * 4 + 1] = fdot2(vp_cur[m], t.y, vacc[i4 * 4 + 1]);
                vacc[i4 * 4 + 2] = fdot2(vp_cur[m], t.z, vacc[i4 * 4 + 2]);
                vacc[i4 * 4 + 3] = fdot2(vp_cur[m], t.w, vacc[i4 * 4 + 3]);
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) vp_cur[m] = vp_nxt[m];
    }
    lds_barrier();
    if (half == 1) {
#pragma unroll
        for (int i4 = 0; i4 < QN / 4; ++i4) {
            lds_f4[d * (QN / 4) + i4] = f32x4{vacc[i4 * 4], vacc[i4 * 4 + 1], vacc[i4 * 4 + 2], vacc[i4 * 4 + 3]};
        }
    }
    lds_barrier();
    if (half == 0) {
        Gptr<float> opart = (Gptr<float>)opart_;
#pragma unroll
        for (int i4 = 0; i4 < QN / 4; ++i4) {
            const f32x4 h1 = lds_f4[d * (QN / 4) + i4];
            const f32x4 sq = *(const FORGE_AS3 f32x4*)(lds_sc + i4 * 4);
            vacc[i4 * 4 + 0] = (vacc[i4 * 4 + 0] + h1.x) * sq.x;
            vacc[i4 * 4 + 1] = (vacc[i4 * 4 + 1] + h1.y) * sq.y;
            vacc[i4 * 4 + 2] = (vacc[i4 * 4 + 2] + h1.z) * sq.z;
            vacc[i4 * 4 + 3] = (vacc[i4 * 4 + 3] + h1.w) * sq.w;
        }
#pragma unroll
        for (int i = 0; i < QN; ++i) {
            const int ig = qg * QN + i;
            opart[((size_t)part * (size_t)BLK + (size_t)(ig / 4)) * (size_t)NQ + (size_t)((g * 4 + (ig & 3)) * HD + d)] = vacc[i];
        }
    }
}

__global__ void __launch_bounds__(256) k_score_vsum3(
    const u32* Kc_, const float* Qg_, const u32* Vc_, float* opart_, float* zpart_,
    int anchor, int jmin, int kv_fp16) {
    __shared__ f32x4 lds[256 * (QN / 4)];
    const int tid = (int)threadIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const int qg = rfl((int)(blockIdx.x % (u32)QS));
    const int cb = rfl((int)(blockIdx.x / (u32)QS));
    const int g = rfl(cb / 9);
    const int part = rfl(cb % 9);
    const int slot = part * 256 + tid;

    const Gptr<const float> qs = (Gptr<const float>)Qg_ + (size_t)g * (size_t)HD * 64u + (size_t)(qg * QN);
    for (int i = tid; i < HD * (QN / 4); i += 256) {
        const int dd = i / (QN / 4);
        const int q4 = i % (QN / 4);
        lds[i] = *(Gptr<const f32x4>)(qs + (size_t)dd * 64u + (size_t)(q4 * 4));
    }
    lds_barrier();

    const Gptr<const u32> kc = (Gptr<const u32>)Kc_;
    const size_t kbase = (size_t)g * (size_t)HD * (size_t)NS + (size_t)slot;
    float acc[QN];
#pragma unroll
    for (int i = 0; i < QN; ++i) acc[i] = 0.0f;
    float kv_cur[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) kv_cur[u] = kv_read(kc, kbase + (size_t)u * (size_t)NS, kv_fp16);
#pragma nounroll
    for (int d0 = 0; d0 < HD; d0 += 8) {
        float kv_nxt[8];
        if (d0 + 8 < HD) {
#pragma unroll
            for (int u = 0; u < 8; ++u) kv_nxt[u] = kv_read(kc, kbase + (size_t)(d0 + 8 + u) * (size_t)NS, kv_fp16);
        }
        FORGE_PIN();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const f32x4* qq = &lds[(d0 + u) * (QN / 4)];
#pragma unroll
            for (int i4 = 0; i4 < QN / 4; ++i4) {
                const f32x4 t = qq[i4];
                acc[i4 * 4 + 0] = fmaf(kv_cur[u], t.x, acc[i4 * 4 + 0]);
                acc[i4 * 4 + 1] = fmaf(kv_cur[u], t.y, acc[i4 * 4 + 1]);
                acc[i4 * 4 + 2] = fmaf(kv_cur[u], t.z, acc[i4 * 4 + 2]);
                acc[i4 * 4 + 3] = fmaf(kv_cur[u], t.w, acc[i4 * 4 + 3]);
            }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) kv_cur[u] = kv_nxt[u];
    }
    const int back = slot < WIN ? ((anchor - 1 - slot) % WIN + WIN) % WIN : 0;
    const int j = anchor - 1 - back;
#pragma unroll
    for (int i = 0; i < QN; ++i) {
        const int ig = qg * QN + i;
        const int b = ig / 4;
        const bool vis = slot < WIN ? (anchor > 0 && j >= jmin && (anchor + b - j) < WIN) : (slot < WIN + BLK);
        acc[i] = vis ? expn(acc[i] * kAttnScale) : 0.0f;
    }
    lds_barrier();
#pragma unroll
    for (int i4 = 0; i4 < QN / 4; ++i4) {
        lds[tid * (QN / 4) + i4] = f32x4{acc[i4 * 4], acc[i4 * 4 + 1], acc[i4 * 4 + 2], acc[i4 * 4 + 3]};
    }
    lds_barrier();

    if (w < QN / 4) {
        float z4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = lane; s < 256; s += 32) {
            const f32x4 t = lds[s * (QN / 4) + w];
            z4[0] += t.x;
            z4[1] += t.y;
            z4[2] += t.z;
            z4[3] += t.w;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) z4[k] = wsum32(z4[k]);
        if (lane == 0) {
            Gptr<float> zpart = (Gptr<float>)zpart_;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                zpart[((size_t)part * (size_t)NKV + (size_t)g) * 64u + (size_t)(qg * QN + w * 4 + k)] = z4[k];
            }
        }
    }

    const int half = tid >> 7;
    const int d = tid & 127;
    const int s_begin = half * 128;
    const int s_end = s_begin + 128;
    const Gptr<const u32> vc = (Gptr<const u32>)Vc_;
    const size_t vbase = ((size_t)g * (size_t)NS + (size_t)(part * 256)) * (size_t)HD + (size_t)d;
    float vacc[QN];
#pragma unroll
    for (int i = 0; i < QN; ++i) vacc[i] = 0.0f;
    float vv_cur[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) vv_cur[u] = kv_read(vc, vbase + (size_t)(s_begin + u) * (size_t)HD, kv_fp16);
#pragma nounroll
    for (int s0 = s_begin; s0 < s_end; s0 += 8) {
        float vv_nxt[8];
        if (s0 + 8 < s_end) {
#pragma unroll
            for (int u = 0; u < 8; ++u) vv_nxt[u] = kv_read(vc, vbase + (size_t)(s0 + 8 + u) * (size_t)HD, kv_fp16);
        }
        FORGE_PIN();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const f32x4* pp = &lds[(s0 + u) * (QN / 4)];
#pragma unroll
            for (int i4 = 0; i4 < QN / 4; ++i4) {
                const f32x4 t = pp[i4];
                vacc[i4 * 4 + 0] = fmaf(vv_cur[u], t.x, vacc[i4 * 4 + 0]);
                vacc[i4 * 4 + 1] = fmaf(vv_cur[u], t.y, vacc[i4 * 4 + 1]);
                vacc[i4 * 4 + 2] = fmaf(vv_cur[u], t.z, vacc[i4 * 4 + 2]);
                vacc[i4 * 4 + 3] = fmaf(vv_cur[u], t.w, vacc[i4 * 4 + 3]);
            }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) vv_cur[u] = vv_nxt[u];
    }
    lds_barrier();
    if (half == 1) {
#pragma unroll
        for (int i4 = 0; i4 < QN / 4; ++i4) {
            lds[d * (QN / 4) + i4] = f32x4{vacc[i4 * 4], vacc[i4 * 4 + 1], vacc[i4 * 4 + 2], vacc[i4 * 4 + 3]};
        }
    }
    lds_barrier();
    if (half == 0) {
        Gptr<float> opart = (Gptr<float>)opart_;
#pragma unroll
        for (int i4 = 0; i4 < QN / 4; ++i4) {
            const f32x4 h1 = lds[d * (QN / 4) + i4];
            vacc[i4 * 4 + 0] += h1.x;
            vacc[i4 * 4 + 1] += h1.y;
            vacc[i4 * 4 + 2] += h1.z;
            vacc[i4 * 4 + 3] += h1.w;
        }
#pragma unroll
        for (int i = 0; i < QN; ++i) {
            const int ig = qg * QN + i;
            opart[((size_t)part * (size_t)BLK + (size_t)(ig / 4)) * (size_t)NQ + (size_t)((g * 4 + (ig & 3)) * HD + d)] = vacc[i];
        }
    }
}

__global__ void __launch_bounds__(256) k_ofinN_fast(const float* opart_, const float* zpart_, u32* X_, float* GS_, float* xs_) {
    typedef Cols<NQ, 8> C;
    __shared__ float red[8];
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<const float> opart = (Gptr<const float>)opart_;
    const Gptr<const float> zpart = (Gptr<const float>)zpart_;
    float v[C::NG][8];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        const int r0 = C::group(i, w) * 256 + lane * 8;
        const int hd = r0 / HD;
        const int g = hd / 4;
        const int qi = b * 4 + (hd & 3);
        float z = 0.0f;
#pragma unroll
        for (int p = 0; p < 9; ++p) z += zpart[((size_t)p * (size_t)NKV + (size_t)g) * 64u + (size_t)qi];
        const float inv_z = z > 0.0f ? rcpn(z) : 0.0f;
        float a[8] = {};
#pragma unroll 3
        for (int p = 0; p < 9; ++p) {
            float op[8];
            load8(opart + ((size_t)p * (size_t)BLK + (size_t)b) * (size_t)NQ + (size_t)r0, op);
#pragma unroll
            for (int k = 0; k < 8; ++k) a[k] += op[k];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float val = a[k] * inv_z;
            v[i][k] = val;
            am = fmaxf(am, fabsf(val));
        }
    }
    const float m = team_max<8>(am, w, (LdsReal*)red);
    const float sc = fmaxf(m * (1.0f / 127.0f), 5.9604645e-8f);
    if (threadIdx.x == 0) ((Gptr<float>)xs_)[b] = sc;
    const float inv = rcpn(sc);
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        pack_xq_pair(v[i], inv, (Gptr<u32>)X_, (Gptr<float>)GS_, BLK, b, C::group(i, w), lane);
    }
}

__global__ void __launch_bounds__(256) k_postN_fast(
    const float* out_, int P, const float* xs_, const float* dyn_, const float* base_,
    float* h_, const float* w_, float* xn_, float* xt_, u32* X8_, float* xs8_, int wxt, const unsigned char* add_) {
    typedef Cols<H, 8> C;
    __shared__ float red[16];
    const int b = (int)blockIdx.x;
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<const float> out = (Gptr<const float>)out_;
    const Gptr<const float> xs = (Gptr<const float>)xs_;
    const Gptr<const float> dyn = (Gptr<const float>)dyn_ + (size_t)b * (size_t)KPR;
    const Gptr<const float> base = (Gptr<const float>)base_;
    const Gptr<const _Float16> add = (Gptr<const _Float16>)add_;
    const Gptr<float> h = (Gptr<float>)h_ + (size_t)b * (size_t)H;
    const Gptr<const float> w = (Gptr<const float>)w_;
    const Gptr<float> xn = (Gptr<float>)xn_ + (size_t)b * (size_t)H;
    const Gptr<float> xt = (Gptr<float>)xt_;
    const float sb = xs[b];
    const float sp = b ? xs[b - 1] : 0.0f;
    float hv[C::NG][8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[i][k] = 0.0f;
        if (C::on(i, wv)) {
            const int col = C::group(i, wv) * 256 + lane * 8;
            const int g16 = col >> 4;
            float hc[8], b2[8], b3[8], vb[8], vp[8];
            load8(h + (size_t)col, hc);
            load8(base + (size_t)(2 * H + col), b2);
            load8(base + (size_t)(3 * H + col), b3);
            const float d2 = dyn[2 * NG + g16];
            const float d3 = dyn[3 * NG + g16];
            psum8_g1(out, P, BLK, H, b, col, vb);
#pragma unroll
            for (int k = 0; k < 8; ++k) vb[k] *= sb;
            if (b) {
                psum8_g1(out, P, BLK, H, b - 1, col, vp);
#pragma unroll
                for (int k = 0; k < 8; ++k) vp[k] *= sp;
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) vp[k] = 0.0f;
            }
            if (add_) {
                add_f16x8(add + (size_t)b * (size_t)H + (size_t)col, vb);
                if (b) add_f16x8(add + (size_t)(b - 1) * (size_t)H + (size_t)col, vp);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float nh = hc[k] + (b2[k] + d2) * vb[k] + (b3[k] + d3) * vp[k];
                hv[i][k] = nh;
                ss = fmaf(nh, nh, ss);
            }
            store8(h + (size_t)col, hv[i]);
        }
    }
    const float r = rsqn(team_sum<8>(ss, wv, (LdsReal*)red) * (1.0f / (float)H) + EPS);
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, wv)) {
            const int col = C::group(i, wv) * 256 + lane * 8;
            float wg[8];
            load8(w + (size_t)col, wg);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float val = hv[i][k] * r * wg[k];
                hv[i][k] = val;
                am = fmaxf(am, fabsf(val));
                if (wxt) xt[(size_t)(col + k) * (size_t)BLK + (size_t)b] = val;
            }
            store8(xn + (size_t)col, hv[i]);
        }
    }
    const float m = team_max<8>(am, wv, (LdsReal*)(red + 8));
    const float sc = fmaxf(m * (1.0f / 127.0f), 5.9604645e-8f);
    if (threadIdx.x == 0) ((Gptr<float>)xs8_)[b] = sc;
    const float inv = rcpn(sc);
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
        if (C::on(i, wv)) pack_x8_pair(hv[i], inv, (Gptr<u32>)X8_, BLK, b, C::group(i, wv), lane);
    }
}

__global__ void __launch_bounds__(512) k_swigluN_fast(
    const float* out_, int P, const float* xs_, u32* X_, float* GS_, float* xs2_, int nf) {
    __shared__ float red[16];
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<const float> out = (Gptr<const float>)out_;
    const float s = ((Gptr<const float>)xs_)[b];
    const int ng = nf >> 8;
    float v[5][8];
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[i][k] = 0.0f;
        const int g = i * 16 + w;
        if (g < ng) {
            const int r0 = g * 256 + lane * 8;
            float gv8[8], uv8[8];
            psum8_g1(out, P, BLK, 2 * nf, b, r0, gv8);
            psum8_g1(out, P, BLK, 2 * nf, b, nf + r0, uv8);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gv = s * gv8[k];
                const float uv = s * uv8[k];
                const float val = gv * sigmn(gv) * uv;
                v[i][k] = val;
                am = fmaxf(am, fabsf(val));
            }
        }
    }
    const float m = team_max<16>(am, w, (LdsReal*)red);
    const float sc = fmaxf(m * (1.0f / 127.0f), 5.9604645e-8f);
    if (threadIdx.x == 0) ((Gptr<float>)xs2_)[b] = sc;
    const float inv = rcpn(sc);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int g = i * 16 + w;
        if (g < ng) pack_xq_pair(v[i], inv, (Gptr<u32>)X_, (Gptr<float>)GS_, BLK, b, g, lane);
    }
}

template <int PL>
__global__ void __launch_bounds__(256) k_ctxnorm(const float* out_, const float* xs_, const float* w_, float* ch_, int Bp) {
    __shared__ float red[8];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> out = (Gptr<const float>)out_;
    const Gptr<const float> xs = (Gptr<const float>)xs_;
    const Gptr<const float> w = (Gptr<const float>)w_;
    const Gptr<float> ch = (Gptr<float>)ch_ + (size_t)b * (size_t)H;
    float ss = 0.0f;
    for (int k = 0; k < 26; ++k) {
        const int col = k * 256 + tid;
        float a = 0.0f;
        for (int p = 0; p < TAPS; ++p) {
            a += xs[b * TAPS + p] * psum_g<PL>(out + (size_t)p * (size_t)Bp * (size_t)H, 1, Bp, H, b, col);
        }
        ch[col] = a;
        ss = fmaf(a, a, ss);
    }
    const float r = rsqn(team_sum<8>(ss, tid >> 5, (LdsReal*)red) * (1.0f / (float)H) + EPS);
    for (int k = 0; k < 26; ++k) {
        const int col = k * 256 + tid;
        ch[col] = ch[col] * r * w[col];
    }
}

template <int PL>
__global__ void __launch_bounds__(128) k_ctxkv(
    const float* out_, int P, const float* xs_, const float* nwk_, int nwstride, const float* rope_,
    u32* Kc_, u32* Vc_, int kstride, int vstride, int pos0, int n, int Bp, int kv_fp16) {
    __shared__ float red[128];
    __shared__ float wred[4];
    const int b = (int)(blockIdx.x / (u32)(NL * NKV));
    const int l = (int)((blockIdx.x / (u32)NKV) % (u32)NL);
    const int g = (int)(blockIdx.x % (u32)NKV);
    const int d = (int)threadIdx.x;
    if (b >= n) return;
    const int slot = (pos0 + b) % WIN;
    const int rows = NL * 2048;
    const Gptr<const float> out = (Gptr<const float>)out_;
    const float s = ((Gptr<const float>)xs_)[b];
    float v = s * psum_g<PL>(out, P, Bp, rows, b, l * 2048 + g * HD + d);
    red[d] = v * v;
    lds_barrier();
    float ss = wsum32(red[d]);
    if (lane_id() == 0) wred[d >> 5] = ss;
    lds_barrier();
    ss = wred[0] + wred[1] + wred[2] + wred[3];
    const Gptr<const float> nwk = (Gptr<const float>)nwk_;
    v = v * rsqn(ss * (1.0f / (float)HD) + EPS) * nwk[(size_t)l * (size_t)nwstride + (size_t)d];
    red[d] = v;
    lds_barrier();
    const float pr = d < 64 ? -red[d + 64] : red[d - 64];
    const Gptr<const float> cs = (Gptr<const float>)rope_ + (size_t)b * (size_t)HD;
    v = fmaf(v, cs[d & 63], pr * cs[64 + (d & 63)]);
    kv_write((Gptr<u32>)Kc_, (size_t)l * (size_t)kstride + ((size_t)g * (size_t)HD + (size_t)d) * (size_t)NS + (size_t)slot, v, kv_fp16);
    const float vv = s * psum_g<PL>(out, P, Bp, rows, b, l * 2048 + 1024 + g * HD + d);
    kv_write((Gptr<u32>)Vc_, (size_t)l * (size_t)vstride + ((size_t)g * (size_t)NS + (size_t)slot) * (size_t)HD + (size_t)d, vv, kv_fp16);
}

template <int PL>
__global__ void __launch_bounds__(32) k_gmax(const float* out_, int P, float* gm_, int nv, int hwg, int rows) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = lane_id();
    const Gptr<const float> out = (Gptr<const float>)out_;
    float m = -3e38f;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r < nv) m = fmaxf(m, psum_g<PL>(out, P, BLK * PL, rows, b, r));
    }
    m = wmax32(m);
    if (ln == 0) ((Gptr<float>)gm_)[(size_t)b * 1024u + (size_t)wg] = m;
}

__global__ void __launch_bounds__(256) k_thr(const float* gm_, float* thr_, int* cnt_, int hwg) {
    __shared__ float v[1024];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> gm = (Gptr<const float>)gm_;
    for (int i = tid; i < 1024; i += 256) v[i] = i < hwg ? gm[(size_t)b * 1024u + (size_t)i] : -3e38f;
    lds_barrier();
    const int target_rank = (hwg < TOPK ? hwg : TOPK) - 1;
    for (int i = tid; i < hwg; i += 256) {
        int rank = 0;
        const float me = v[i];
        for (int j = 0; j < hwg; ++j) rank += (v[j] > me || (v[j] == me && j < i)) ? 1 : 0;
        if (rank == target_rank) ((Gptr<float>)thr_)[b] = me;
    }
    if (tid == 0) ((Gptr<int>)cnt_)[b] = 0;
}

template <int PL>
__global__ void __launch_bounds__(32) k_cand(
    const float* out_, int P, const float* xs_, const float* thr_, int* cnt_, int* ids_, float* vals_, int nv, int hwg, int rows) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = lane_id();
    const float th = ((Gptr<const float>)thr_)[b];
    const float xs = ((Gptr<const float>)xs_)[b];
    const Gptr<const float> out = (Gptr<const float>)out_;
    const Gptr<int> ids = (Gptr<int>)ids_;
    const Gptr<float> vals = (Gptr<float>)vals_;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r >= nv) break;
        const float v = psum_g<PL>(out, P, BLK * PL, rows, b, r);
        if (v >= th) {
            const int n = atomicAdd(&cnt_[b], 1);
            if (n < CM) {
                ids[(size_t)b * (size_t)CM + (size_t)n] = r;
                vals[(size_t)b * (size_t)CM + (size_t)n] = v * xs;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_dcopy(const u32* src_, u32* dst_, int n) {
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < n) ((Gptr<u32>)dst_)[i] = ((Gptr<const u32>)src_)[i];
}

__global__ void __launch_bounds__(32) k_dflag(u32* f_, u32 v) {
#ifdef FORGE_LANES
    if (threadIdx.x == 0) *f_ = v;
#else
    if (threadIdx.x == 0) {
        FENCE;
        tp::stv((tp::V*)f_, v);
    }
#endif
}

__global__ void __launch_bounds__(32) k_spin(const u32* f_, u32 v, u32* err_, u32 code) {
#ifdef FORGE_LANES
    (void)f_;
    (void)v;
    (void)err_;
    (void)code;
#else
    if (threadIdx.x == 0) {
        const u64 t0 = tp::rtc();
        while (tp::ldv((tp::V*)const_cast<u32*>(f_)) < v) {
            if (tp::rtc() - t0 > 100000000ull) {
                tp::stv((tp::V*)err_, code);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
#endif
}

__global__ void __launch_bounds__(256) k_cp3(
    const uint4* a_, int na, const uint4* b_, int nb, const uint4* c_, int nc, uint4* d_) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const Gptr<u32x4> d = (Gptr<u32x4>)d_;
    if (i < na) d[i] = ((Gptr<const u32x4>)a_)[i];
    else if ((i -= na) < nb) d[na + i] = ((Gptr<const u32x4>)b_)[i];
    else if ((i -= nb) < nc) d[na + nb + i] = ((Gptr<const u32x4>)c_)[i];
}

__global__ void __launch_bounds__(256) k_un3(
    const uint4* s_, uint4* a_, int na, uint4* b_, int nb, uint4* c_, int nc) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const Gptr<const u32x4> s = (Gptr<const u32x4>)s_;
    if (i < na) ((Gptr<u32x4>)a_)[i] = s[i];
    else if ((i -= na) < nb) ((Gptr<u32x4>)b_)[i] = s[na + i];
    else if ((i -= nb) < nc) ((Gptr<u32x4>)c_)[i] = s[na + nb + i];
}

__global__ void __launch_bounds__(256) k_cpy4(const uint4* s_, uint4* d_, int n) {
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < n) ((Gptr<u32x4>)d_)[i] = ((Gptr<const u32x4>)s_)[i];
}

template <int PL>
__global__ void __launch_bounds__(256) k_hpart(const float* out_, int P, const float* xs_, unsigned char* dst_) {
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= BLK * H / 8) return;
    const int b = i / (H / 8);
    const int c0 = (i % (H / 8)) * 8;
    const float s = ((Gptr<const float>)xs_)[b];
    const Gptr<const float> out = (Gptr<const float>)out_;
    float fv[8];
    psum8_g1(out, P, BLK * PL, H, b, c0, fv);
    _Float16 v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = (_Float16)(s * fv[k]);
    u32x4 packed;
    static_assert(sizeof(v) == sizeof(packed));
    __builtin_memcpy(&packed, v, sizeof(packed));
    ((Gptr<u32x4>)dst_)[i] = packed;
}

#ifndef FORGE_LANES

inline void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorName(e));
}

inline double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline int select_card_by_bus(int bus) {
    const char* vis = std::getenv("HIP_VISIBLE_DEVICES");
    if (!vis || vis[0] == '\0') {
        throw std::runtime_error("HIP_VISIBLE_DEVICES is unset or empty; name the cards in it");
    }
    int n = 0;
    const hipError_t e = hipGetDeviceCount(&n);
    if (e != hipSuccess || n <= 0) {
        throw std::runtime_error(std::string("no HIP device visible (") + hipGetErrorName(e) + "): set HIP_VISIBLE_DEVICES to the cards to use");
    }
    const forge::bus::CardSpec* spec = forge::bus::spec_for(bus);
    if (!spec) throw std::runtime_error("unknown PCI bus for drafter: " + std::to_string(bus));
    for (int i = 0; i < n; ++i) {
        char pci[64] = {};
        if (forge::bus::bus_of(i, pci) != bus) continue;
        hipDeviceProp_t p{};
        check_hip(hipGetDeviceProperties(&p, i), "hipGetDeviceProperties");
        if (std::strncmp(p.gcnArchName, spec->arch, std::strlen(spec->arch)) != 0) {
            throw std::runtime_error("drafter card arch mismatch on bus " + std::to_string(bus));
        }
        return i;
    }
    throw std::runtime_error("drafter card on PCI bus " + std::to_string(bus) + " is not visible");
}

struct Mat {
    uint4* W = nullptr;
    SO* so = nullptr;
    int rows = 0;
    int K = 0;
    int L = 2;
    int R = 1;
    int GP = 13;
    int wpg = 8;
    int nblk() const { return rows / 32; }
    int S() const { return K / 32; }
    int G() const { return K / 256; }
    int P() const { return K / 256 / GP; }
    size_t wbytes() const { return (size_t)rows * (size_t)K / 2u; }
    size_t sbytes() const { return (size_t)rows * (size_t)(K / 256) * sizeof(SO); }
};

struct Knobs {
    int L;
    int R;
    int GP;
    int wpg;
};

inline Knobs gpk(Knobs k, int G) {
    int g = std::min(k.GP, G);
    while (g > 1 && G % g != 0) --g;
    k.GP = g;
    return k;
}

inline float bf16_fast(uint16_t h) {
    const u32 u = u32(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

template <int B>
inline void run_k16(hipStream_t st, const Mat& m, const u32* X, const float* GS, float* out) {
    const int nblk = m.nblk();
    const int tb = m.wpg * m.R;
    const int nrt = (nblk + tb - 1) / tb;
    const dim3 grid((u32)(nrt * m.P()));
    const dim3 blk((u32)(m.wpg * 32));
    if (m.L == 2 && m.R == 1) k16<B, 1, 2><<<grid, blk, 0, st>>>(m.W, m.so, X, GS, out, nblk, m.S(), m.GP, nrt, m.wpg);
    else if (m.L == 2 && m.R == 2) k16<B, 2, 2><<<grid, blk, 0, st>>>(m.W, m.so, X, GS, out, nblk, m.S(), m.GP, nrt, m.wpg);
    else if (m.L == 1 && m.R == 1) k16<B, 1, 1><<<grid, blk, 0, st>>>(m.W, m.so, X, GS, out, nblk, m.S(), m.GP, nrt, m.wpg);
    else if (m.L == 1 && m.R == 2) k16<B, 2, 1><<<grid, blk, 0, st>>>(m.W, m.so, X, GS, out, nblk, m.S(), m.GP, nrt, m.wpg);
    else throw std::invalid_argument("unsupported k16 knobs L/R");
}

struct HipDrafter {
    int dev = -1;
    hipStream_t st = nullptr;
    bool owns_st = true;
    size_t vram_bytes = 0;
    std::vector<void*> allocs;

    forge::exec::BufferedSafetensors fa;
    forge::exec::BufferedSafetensors ft;
    forge::hip_bridge::EmbedTable own_embed;
    ForgeEmbedRawFn embed_fn = nullptr;
    void* embed_ctx = nullptr;
    bool use_own_embed = false;

    Mat fc{}, ckv{}, head{}, qkv[NL]{}, op[NL]{}, gu[NL]{}, dn[NL]{};
    uint4* kp8[NL][2]{};
    float* kps[NL][2]{};
    float* hproj = nullptr;
    float* base = nullptr;
    float* nw = nullptr;
    float* memb = nullptr;
    u32* Kc = nullptr;
    u32* Vc = nullptr;

    float *h = nullptr, *xn = nullptr, *xt = nullptr, *xc = nullptr, *dyn = nullptr, *dynp = nullptr;
    float *Q = nullptr, *S = nullptr, *Pm = nullptr, *opart = nullptr, *o = nullptr, *act = nullptr;
    float *out = nullptr, *GS = nullptr, *xs = nullptr, *xs8 = nullptr, *xs5 = nullptr;
    float *din = nullptr, *cin = nullptr, *ch = nullptr, *thr = nullptr, *gm = nullptr, *hpo = nullptr;
    float *res_f = nullptr;
    float* d_ctx_feats = nullptr;
    u32 *X = nullptr, *X8 = nullptr;
    int *res_i = nullptr;
    unsigned char *scratch = nullptr, *ssc = nullptr, *sof = nullptr;

    unsigned char *zh = nullptr, *zd = nullptr;
    u32 zseq = 0;
    int zcsn = 0;
    int anchor_tok = 0;
    bool zc = false;
    bool in_flight = false;
    double t_submit0 = 0.0;
    double t_submit1 = 0.0;

    int hdev = -1;
    int FS = 0;
    int HS = 0;
    hipStream_t hst = nullptr;
    bool owns_hst = false;
    Mat hgu[NL]{}, hdn[NL]{}, hhead{};
    float *hout = nullptr, *hact = nullptr, *hGS = nullptr, *hGS2 = nullptr, *hxs = nullptr;
    float *hgm = nullptr, *hthr = nullptr, *hres_f = nullptr;
    u32 *hX = nullptr, *hX2 = nullptr;
    int* hres_i = nullptr;
    unsigned char* hpd = nullptr;
    unsigned char *xh = nullptr, *xdv = nullptr, *xhv = nullptr;
    std::vector<void*> hallocs;
    u32 c_in = 0, c_part = 0, c_hin = 0, c_hres = 0;
    bool xbad = false;
    int nX4 = 0, nG4 = 0, nS4 = 0;
    size_t XHIN = 0, XPART = 0, XRES = 0, XEND = 0;
    static constexpr size_t XF_IN = 0, XF_PART = 64, XF_HIN = 128, XF_HRES = 192, XF_ERR = 256, XF_ERR2 = 320, XIN = 512;

    static constexpr size_t ZI = 64;
    static constexpr size_t ZF = ZI + size_t(BLK + BLK * CM) * 4u;
    static constexpr size_t ZIN = ZF + size_t(BLK * CM + BLK * SEL) * 4u;
    static constexpr size_t ZCS = ZIN + size_t(H + BLK * HD) * 4u;
    static constexpr size_t Z_TAP_FLAG = ZCS + 16u * size_t(BLK * HD) * 4u;
    static constexpr size_t Z_TAP_ERR = Z_TAP_FLAG + 64u;
    static constexpr size_t ZEND = Z_TAP_ERR + 64u;

    std::vector<uint16_t> bookp, books;
    std::vector<int> vorder, rowtok, tokrow;
    float inv_freq[64]{};
    std::vector<float> hdin;
    std::vector<int> riv;
    std::vector<float> rfv;
    std::vector<unsigned char> head_packed_cache, head_scale_cache, head_offset_cache;

    int head_n = 0;
    int nv = NV;
    int hwg = 0;
    int hx = 0;
    int xcap = XCAP_MAX;
    int kv_fp16 = 1;
    int mask_id = forge::exec::kDrafterMaskId;
    int chk = 8192;
    double load_seconds = 0.0;
    forge::exec::WindowTracker win{WIN};
    ForgeDrafterStats stats{};

    template <class T> T* da_on(int d, std::vector<void*>& lst, size_t count) {
        check_hip(hipSetDevice(d), "hipSetDevice");
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        check_hip(hipMalloc(&p, bytes), "hipMalloc drafter");
        check_hip(hipMemset(p, 0, bytes), "hipMemset drafter");
        lst.push_back(p);
        if (d == dev) vram_bytes += bytes;
        return static_cast<T*>(p);
    }

    template <class T> T* da(size_t count) { return da_on<T>(dev, allocs, count); }

    void alloc_mat(Mat& m, int rows, int K, Knobs k, int d = -1) {
        m.rows = rows;
        m.K = K;
        m.L = k.L;
        m.R = k.R;
        m.GP = k.GP;
        m.wpg = k.wpg;
        if (d < 0 || d == dev) {
            m.W = da<uint4>(m.wbytes() / sizeof(uint4));
            m.so = da<SO>(m.sbytes() / sizeof(SO));
        } else {
            m.W = da_on<uint4>(d, hallocs, m.wbytes() / sizeof(uint4));
            m.so = da_on<SO>(d, hallocs, m.sbytes() / sizeof(SO));
        }
    }

    void put_mat(const forge::exec::BufferedSafetensors& f, const std::string& name, Mat& m, int row0,
                 const int* rows = nullptr, int nrows = 0, int c0 = 0,
                 unsigned char* p_sc = nullptr, unsigned char* p_ssc = nullptr, unsigned char* p_sof = nullptr,
                 hipStream_t p_st = nullptr, int p_dev = -1) {
        const auto& tp = f.get(name + ".weight_packed");
        const auto& ts = f.get(name + ".weight_scale");
        (void)f.get(name + ".weight_offset");
        const int rowbytes = int(tp.cols());
        const int G = int(ts.cols());
        const int S = m.S();
        const int total = rows ? nrows : int(tp.rows());
        if (c0 % 256 != 0 || c0 + m.K > rowbytes * 2 || c0 / 256 + m.G() > G) {
            throw std::runtime_error("drafter matrix shape mismatch: " + name);
        }
        unsigned char* sc_buf = p_sc ? p_sc : scratch;
        unsigned char* ssc_buf = p_ssc ? p_ssc : ssc;
        unsigned char* sof_buf = p_sof ? p_sof : sof;
        hipStream_t pst = p_st ? p_st : st;
        if (p_dev >= 0) check_hip(hipSetDevice(p_dev), "hipSetDevice put_mat");

        const int chunk = std::max(1, std::min(p_sc ? 8192 : chk, total));
        std::vector<unsigned char> gb(size_t(chunk) * size_t(rowbytes));
        std::vector<unsigned char> gsb(size_t(chunk) * size_t(G) * 2u);
        std::vector<unsigned char> gob(size_t(chunk) * size_t(G) * 2u);

        const bool use_head_cache = (rows && name == "lm_head" && !head_packed_cache.empty());
        for (int a = 0; a < total; a += chunk) {
            const int n = std::min(chunk, total - a);
            if (rows) {
                for (int i = 0; i < n; ++i) {
                    const size_t r = size_t(rows[a + i]);
                    if (use_head_cache) {
                        std::memcpy(gb.data() + size_t(i) * size_t(rowbytes), head_packed_cache.data() + r * size_t(rowbytes), size_t(rowbytes));
                        std::memcpy(gsb.data() + size_t(i) * size_t(G) * 2u, head_scale_cache.data() + r * size_t(G) * 2u, size_t(G) * 2u);
                        std::memcpy(gob.data() + size_t(i) * size_t(G) * 2u, head_offset_cache.data() + r * size_t(G) * 2u, size_t(G) * 2u);
                    } else {
                        f.read_range(name + ".weight_packed", r * uint64_t(rowbytes), gb.data() + size_t(i) * size_t(rowbytes), uint64_t(rowbytes));
                        f.read_range(name + ".weight_scale", r * uint64_t(G) * 2u, gsb.data() + size_t(i) * size_t(G) * 2u, uint64_t(G) * 2u);
                        f.read_range(name + ".weight_offset", r * uint64_t(G) * 2u, gob.data() + size_t(i) * size_t(G) * 2u, uint64_t(G) * 2u);
                    }
                }
            } else {
                f.read_range(name + ".weight_packed", uint64_t(a) * uint64_t(rowbytes), gb.data(), uint64_t(n) * uint64_t(rowbytes));
                f.read_range(name + ".weight_scale", uint64_t(a) * uint64_t(G) * 2u, gsb.data(), uint64_t(n) * uint64_t(G) * 2u);
                f.read_range(name + ".weight_offset", uint64_t(a) * uint64_t(G) * 2u, gob.data(), uint64_t(n) * uint64_t(G) * 2u);
            }
            check_hip(hipMemcpy(sc_buf, gb.data(), size_t(n) * size_t(rowbytes), hipMemcpyHostToDevice), "hipMemcpy packed");
            check_hip(hipMemcpy(ssc_buf, gsb.data(), size_t(n) * size_t(G) * 2u, hipMemcpyHostToDevice), "hipMemcpy scale");
            check_hip(hipMemcpy(sof_buf, gob.data(), size_t(n) * size_t(G) * 2u, hipMemcpyHostToDevice), "hipMemcpy offset");
            k16_repack<<<(u32)(((size_t)n * (size_t)S + 255u) / 256u), 256, 0, pst>>>(
                sc_buf, rowbytes, c0 / 2, S, n, m.W, m.L, m.nblk(), m.wpg * m.R, row0 + a);
            k16_repack_so<<<(u32)(((size_t)n * (size_t)m.G() + 255u) / 256u), 256, 0, pst>>>(
                ssc_buf, sof_buf, G, c0 / 256, m.G(), n, m.so, row0 + a);
            check_hip(hipStreamSynchronize(pst), "repack sync");
        }
    }

    float* load_fmat(const forge::exec::BufferedSafetensors& f, const std::string& name) {
        const auto& e = f.get(name);
        const std::vector<float> w = f.read_floats(name);
        const int rows = int(e.rows());
        const int K = int(e.cols());
        std::vector<float> r(size_t(rows) * size_t(K));
        for (int rb = 0; rb < rows / 32; ++rb) {
            for (int c = 0; c < K; ++c) {
                for (int ln = 0; ln < 32; ++ln) {
                    r[((size_t)rb * (size_t)K + (size_t)c) * 32u + (size_t)ln] = w[(size_t)(rb * 32 + ln) * (size_t)K + (size_t)c];
                }
            }
        }
        float* d = da<float>(r.size());
        check_hip(hipMemcpy(d, r.data(), r.size() * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy fmat");
        return d;
    }

    void load_fmat8(const forge::exec::BufferedSafetensors& f, const std::string& name, uint4*& W, float*& rs) {
        const auto& e = f.get(name);
        const std::vector<float> w = f.read_floats(name);
        const int rows = int(e.rows());
        const int K = int(e.cols());
        const int S = K / 16;
        std::vector<int8_t> q(size_t(rows) * size_t(K));
        std::vector<float> sc(static_cast<size_t>(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            float m = 0.0f;
            for (int c = 0; c < K; ++c) m = std::max(m, std::fabs(w[size_t(r) * size_t(K) + size_t(c)]));
            const float s = std::max(m / 127.0f, 1e-30f);
            sc[size_t(r)] = s;
            for (int c = 0; c < K; ++c) {
                const int v = (int)std::lrintf(w[size_t(r) * size_t(K) + size_t(c)] / s);
                q[(((size_t)(r / 32) * (size_t)S + (size_t)(c / 16)) * 32u + (size_t)(r % 32)) * 16u + (size_t)(c % 16)] =
                    static_cast<int8_t>(std::max(-127, std::min(127, v)));
            }
        }
        W = da<uint4>(q.size() / sizeof(uint4));
        check_hip(hipMemcpy(W, q.data(), q.size(), hipMemcpyHostToDevice), "hipMemcpy fmat8 W");
        rs = da<float>(size_t(rows));
        check_hip(hipMemcpy(rs, sc.data(), size_t(rows) * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy fmat8 rs");
    }

    void embed_raw(int tok, float* dst) const {
        if (embed_fn) {
            if (embed_fn(embed_ctx, tok, dst) != 0) throw std::runtime_error("embed callback failed for drafter");
            return;
        }
        own_embed.embed_row_raw(tok, dst);
    }

    void fill_rope(int pos, float* cs) const {
        for (int i = 0; i < 64; ++i) {
            const float a = (float)pos * inv_freq[i];
            cs[i] = std::cos(a);
            cs[64 + i] = std::sin(a);
        }
    }

    static void create_high_prio_stream(hipStream_t* out_st) {
        int lo = 0, hi = 0;
        if (hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess && lo != hi) {
            if (hipStreamCreateWithPriority(out_st, hipStreamNonBlocking, hi) == hipSuccess) return;
        }
        check_hip(hipStreamCreateWithFlags(out_st, hipStreamNonBlocking), "hipStreamCreateWithFlags");
    }

    explicit HipDrafter(const ForgeHipDrafterConfig& cfg) {
        if (!cfg.drafter_dir || (!cfg.embed_fn && !cfg.model_dir)) {
            throw std::invalid_argument("drafter_dir and model_dir (or embed_fn) are required");
        }
        const double t0 = now_seconds();
        dev = select_card_by_bus(cfg.bus > 0 ? cfg.bus : 6);
        check_hip(hipSetDevice(dev), "hipSetDevice");
        create_high_prio_stream(&st);

        kv_fp16 = cfg.kv_fp16 ? 1 : 0;
        mask_id = cfg.mask_id > 0 ? cfg.mask_id : forge::exec::kDrafterMaskId;
        xcap = cfg.xcap > 0 ? std::min(cfg.xcap, XCAP_MAX) : XCAP_MAX;
        embed_fn = cfg.embed_fn;
        embed_ctx = cfg.embed_ctx;
        if (!embed_fn) {
            use_own_embed = true;
            own_embed.load(cfg.model_dir, NV, H);
        }

        fa.open(std::string(cfg.drafter_dir) + "/model.safetensors");
        ft.open(std::string(cfg.model_dir) + "/model-00001-of-00004.safetensors");
        const float theta = cfg.rope_theta > 0.0f ? cfg.rope_theta : 500000.0f;
        for (int i = 0; i < 64; ++i) inv_freq[i] = 1.0f / std::pow(theta, (float)(2 * i) / (float)HD);

        const Knobs kn[7] = {
            {2, 1, 26, 2},
            {2, 1, 13, 8},
            {2, 2, 26, 8},
            {2, 1, 13, 8},
            {2, 2, 4, 4},
            {2, 2, 26, 8},
            {2, 2, 13, 8},
        };

        check_hip(hipMalloc((void**)&scratch, size_t(8192) * 16640u), "hipMalloc scratch");
        check_hip(hipMalloc((void**)&ssc, size_t(8192) * 130u * 2u), "hipMalloc ssc");
        check_hip(hipMalloc((void**)&sof, size_t(8192) * 130u * 2u), "hipMalloc sof");

        alloc_mat(fc, H, FEAT, kn[0]);
        put_mat(fa, "fc", fc, 0);
        alloc_mat(ckv, NL * 2048, H, kn[1]);

        head_n = cfg.head_n;
        if (head_n > 0 && head_n < NV && cfg.vocab_order_file && cfg.vocab_order_file[0] != '\0') {
            FILE* vf = std::fopen(cfg.vocab_order_file, "rb");
            if (vf) {
                vorder.resize(NV);
                const size_t got = std::fread(vorder.data(), 4, NV, vf);
                std::fclose(vf);
                if (got == NV) {
                    head_n = ((head_n + 511) / 512) * 512;
                    head_packed_cache = ft.read_bytes("lm_head.weight_packed");
                    head_scale_cache = ft.read_bytes("lm_head.weight_scale");
                    head_offset_cache = ft.read_bytes("lm_head.weight_offset");
                } else {
                    head_n = 0;
                }
            } else {
                head_n = 0;
            }
        } else {
            head_n = 0;
        }
        nv = head_n ? head_n : NV;
        if (cfg.help_bus > 0 && cfg.help_bus != (cfg.bus > 0 ? cfg.bus : 6) && cfg.fs > 0 && cfg.fs < FF && cfg.fs % 256 == 0) {
            FS = cfg.fs;
            if (head_n > 0 && cfg.hs > 0 && cfg.hs < head_n) {
                HS = (cfg.hs / 512) * 512;
            }
            nv = head_n ? (head_n - HS) : NV;
        }
        hwg = (nv + 511) / 512;
        alloc_mat(head, nv + (head_n ? xcap : 0), H, kn[2]);
        if (head_n) {
            put_mat(ft, "lm_head", head, 0, vorder.data() + HS, nv);
            rowtok.assign(vorder.begin(), vorder.begin() + head_n);
            tokrow.assign(NV, -1);
            for (int i = 0; i < head_n; ++i) tokrow[size_t(vorder[size_t(i)])] = i;
        } else {
            put_mat(ft, "lm_head", head, 0);
        }

        std::vector<float> nwh(size_t(NL) * size_t(NWL) + size_t(2 * H), 0.0f);
        std::vector<float> bh(size_t(NL) * 2u * 4u * size_t(H), 0.0f);
        for (int l = 0; l < NL; ++l) {
            const std::string P = "layers." + std::to_string(l) + ".";
            alloc_mat(qkv[l], QKV, H, kn[3]);
            put_mat(fa, P + "self_attn.q_proj", qkv[l], 0);
            put_mat(fa, P + "self_attn.k_proj", qkv[l], NQ);
            put_mat(fa, P + "self_attn.v_proj", qkv[l], NQ + 1024);
            put_mat(fa, P + "self_attn.k_proj", ckv, l * 2048);
            put_mat(fa, P + "self_attn.v_proj", ckv, l * 2048 + 1024);
            alloc_mat(op[l], H, NQ, kn[4]);
            put_mat(fa, P + "self_attn.o_proj", op[l], 0);
            if (FS > 0) {
                std::vector<int> rw(size_t(FF - FS));
                for (int i = 0; i < FF - FS; ++i) rw[size_t(i)] = FS + i;
                alloc_mat(gu[l], 2 * (FF - FS), H, kn[5]);
                put_mat(fa, P + "mlp.gate_proj", gu[l], 0, rw.data(), FF - FS);
                put_mat(fa, P + "mlp.up_proj", gu[l], FF - FS, rw.data(), FF - FS);
                alloc_mat(dn[l], H, FF - FS, gpk(kn[6], (FF - FS) / 256));
                put_mat(fa, P + "mlp.down_proj", dn[l], 0, nullptr, 0, FS);
            } else {
                alloc_mat(gu[l], 2 * FF, H, kn[5]);
                put_mat(fa, P + "mlp.gate_proj", gu[l], 0);
                put_mat(fa, P + "mlp.up_proj", gu[l], FF);
                alloc_mat(dn[l], H, FF, kn[6]);
                put_mat(fa, P + "mlp.down_proj", dn[l], 0);
            }
            load_fmat8(fa, P + "attention_conv.kernel_projection.weight", kp8[l][0], kps[l][0]);
            load_fmat8(fa, P + "mlp_conv.kernel_projection.weight", kp8[l][1], kps[l][1]);
            auto cp = [&](const std::string& nm, float* dst) {
                const std::vector<float> v = fa.read_floats(nm);
                std::memcpy(dst, v.data(), v.size() * sizeof(float));
            };
            cp(P + "attention_conv.base_kernel", bh.data() + (size_t(l) * 2u) * 4u * size_t(H));
            cp(P + "mlp_conv.base_kernel", bh.data() + (size_t(l) * 2u + 1u) * 4u * size_t(H));
            cp(P + "input_layernorm.weight", nwh.data() + size_t(l) * size_t(NWL));
            cp(P + "post_attention_layernorm.weight", nwh.data() + size_t(l) * size_t(NWL) + size_t(H));
            cp(P + "self_attn.q_norm.weight", nwh.data() + size_t(l) * size_t(NWL) + size_t(2 * H));
            cp(P + "self_attn.k_norm.weight", nwh.data() + size_t(l) * size_t(NWL) + size_t(2 * H + 128));
        }
        {
            const std::vector<float> a = fa.read_floats("norm.weight");
            const std::vector<float> b = fa.read_floats("hidden_norm.weight");
            std::memcpy(nwh.data() + size_t(NL) * size_t(NWL), a.data(), size_t(H) * sizeof(float));
            std::memcpy(nwh.data() + size_t(NL) * size_t(NWL) + size_t(H), b.data(), size_t(H) * sizeof(float));
        }
        nw = da<float>(nwh.size());
        check_hip(hipMemcpy(nw, nwh.data(), nwh.size() * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy nw");
        base = da<float>(bh.size());
        check_hip(hipMemcpy(base, bh.data(), bh.size() * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy base");

        hproj = load_fmat(fa, "candidate_selector.hidden_projection.weight");
        {
            const std::vector<uint8_t> ap = fa.read_bytes("candidate_selector.predecessor_codebook");
            const std::vector<uint8_t> bs = fa.read_bytes("candidate_selector.successor_codebook");
            bookp.resize(ap.size() / 2u);
            books.resize(bs.size() / 2u);
            std::memcpy(bookp.data(), ap.data(), ap.size());
            std::memcpy(books.data(), bs.data(), bs.size());
        }

        const size_t kv_words = kv_fp16 ? ((size_t)NL * (size_t)KST / 2u) : ((size_t)NL * (size_t)KST);
        Kc = da<u32>(kv_words);
        Vc = da<u32>(kv_words);
        memb = da<float>(H);
        {
            std::vector<float> e(H);
            embed_raw(mask_id, e.data());
            check_hip(hipMemcpy(memb, e.data(), size_t(H) * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy memb");
        }

        h = da<float>(size_t(BLK) * size_t(H));
        xn = da<float>(size_t(BLK) * size_t(H));
        xt = da<float>(size_t(BLK) * size_t(H));
        xc = da<float>(size_t(BLK) * size_t(H));
        dyn = da<float>(size_t(KPP) * size_t(BLK) * size_t(KPR));
        dynp = da<float>(size_t(KPP) * size_t(BLK) * size_t(KPR));
        X8 = da<u32>(size_t(H / 4) * size_t(BLK));
        xs8 = da<float>(64);
        Q = da<float>(size_t(NKV) * size_t(HD) * 64u);
        S = da<float>(size_t(NKV) * 64u * size_t(NS));
        Pm = da<float>(size_t(NKV) * size_t(NS) * 64u);
        opart = da<float>(9u * size_t(BLK) * size_t(NQ));
        o = da<float>(size_t(BLK) * size_t(NQ));
        act = da<float>(size_t(BLK) * size_t(FF));
        X = da<u32>(size_t(FEAT / 4) * size_t(BLK) * 2u);
        GS = da<float>(160u * size_t(BLK) * 2u);
        xs = da<float>(64);
        xs5 = da<float>(size_t(BLK) * size_t(TAPS));

        size_t om = 0;
        for (const Mat* m : {&fc, &ckv, &head, &qkv[0], &op[0], &gu[0], &dn[0]}) {
            om = std::max(om, size_t(m->P()) * size_t(BLK) * 2u * size_t(m->rows));
        }
        out = da<float>(om);
        din = da<float>(size_t(H + BLK * HD));
        cin = da<float>(size_t(BLK * HD));
        ch = da<float>(size_t(BLK * H));
        thr = da<float>(64);
        gm = da<float>(size_t(BLK) * 1024u);
        hpo = da<float>(size_t(std::max(KPP, NPH)) * size_t(BLK) * size_t(SEL));
        res_i = da<int>(size_t(BLK + BLK * CM));
        res_f = da<float>(size_t(BLK * CM + BLK * SEL));
        hdin.resize(size_t(H + BLK * HD));
        riv.resize(size_t(BLK + BLK * CM));
        rfv.resize(size_t(BLK * CM + BLK * SEL));

        d_ctx_feats = da<float>(size_t(BLK) * size_t(FEAT));
        hdin.resize(size_t(H + BLK * HD));
        riv.resize(size_t(BLK + BLK * CM));
        rfv.resize(size_t(BLK * CM + BLK * SEL));

        check_hip(hipHostMalloc((void**)&zh, ZEND, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc zh");
        std::memset(zh, 0, ZEND);
        check_hip(hipHostGetDevicePointer((void**)&zd, zh, 0), "hipHostGetDevicePointer zd");
        zc = true;

        check_hip(hipDeviceSynchronize(), "drafter load sync");
        check_hip(hipFree(scratch), "hipFree scratch");
        check_hip(hipFree(ssc), "hipFree ssc");
        check_hip(hipFree(sof), "hipFree sof");
        scratch = ssc = sof = nullptr;
        if (head_n) {
            chk = 512;
            check_hip(hipMalloc((void**)&scratch, size_t(chk) * 16640u), "hipMalloc head scratch");
            check_hip(hipMalloc((void**)&ssc, size_t(chk) * 130u * 2u), "hipMalloc head ssc");
            check_hip(hipMalloc((void**)&sof, size_t(chk) * 130u * 2u), "hipMalloc head sof");
        }

        if (FS > 0) {
            load_helper(cfg.help_bus, kn);
        }

        load_seconds = now_seconds() - t0;
        std::fprintf(stderr, "hip_glimmer_drafter loaded on bus %d in %.2f s (kv=%s, head_n=%d, help_bus=%d, fs=%d, hs=%d, vram=%.1f MiB)\n",
                     cfg.bus > 0 ? cfg.bus : 6, load_seconds, kv_fp16 ? "fp16" : "fp32", head_n,
                     hdev >= 0 ? cfg.help_bus : -1, FS, HS, double(vram_bytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    void load_helper(int help_bus, const Knobs* kn) {
        hdev = select_card_by_bus(help_bus);
        check_hip(hipSetDevice(hdev), "hipSetDevice helper");
        create_high_prio_stream(&hst);
        owns_hst = true;

        unsigned char *h_sc = nullptr, *h_ssc = nullptr, *h_sof = nullptr;
        check_hip(hipMalloc((void**)&h_sc, size_t(8192) * 16640u), "hipMalloc h_sc");
        check_hip(hipMalloc((void**)&h_ssc, size_t(8192) * 130u * 2u), "hipMalloc h_ssc");
        check_hip(hipMalloc((void**)&h_sof, size_t(8192) * 130u * 2u), "hipMalloc h_sof");

        size_t om = 0;
        std::vector<int> rw(static_cast<size_t>(FS));
        for (int i = 0; i < FS; ++i) rw[size_t(i)] = i;
        for (int l = 0; l < NL; ++l) {
            const std::string P = "layers." + std::to_string(l) + ".";
            alloc_mat(hgu[l], 2 * FS, H, kn[5], hdev);
            put_mat(fa, P + "mlp.gate_proj", hgu[l], 0, rw.data(), FS, 0, h_sc, h_ssc, h_sof, hst, hdev);
            put_mat(fa, P + "mlp.up_proj", hgu[l], FS, rw.data(), FS, 0, h_sc, h_ssc, h_sof, hst, hdev);
            alloc_mat(hdn[l], H, FS, gpk(kn[6], FS / 256), hdev);
            put_mat(fa, P + "mlp.down_proj", hdn[l], 0, nullptr, 0, 0, h_sc, h_ssc, h_sof, hst, hdev);
        }
        om = std::max(size_t(hgu[0].P()) * BLK * size_t(hgu[0].rows), size_t(hdn[0].P()) * BLK * H);
        if (HS > 0) {
            alloc_mat(hhead, HS, H, kn[2], hdev);
            put_mat(ft, "lm_head", hhead, 0, vorder.data(), HS, 0, h_sc, h_ssc, h_sof, hst, hdev);
            om = std::max(om, size_t(hhead.P()) * BLK * size_t(HS));
        }
        check_hip(hipFree(h_sc), "hipFree h_sc");
        check_hip(hipFree(h_ssc), "hipFree h_ssc");
        check_hip(hipFree(h_sof), "hipFree h_sof");

        hout = da_on<float>(hdev, hallocs, om);
        hact = da_on<float>(hdev, hallocs, size_t(BLK) * size_t(std::max(FS, 256)));
        hX = da_on<u32>(hdev, hallocs, size_t(H / 4) * size_t(BLK));
        hGS = da_on<float>(hdev, hallocs, 160u * size_t(BLK));
        hxs = da_on<float>(hdev, hallocs, 64u);
        hX2 = da_on<u32>(hdev, hallocs, size_t(std::max(FS, 256) / 4) * size_t(BLK));
        hGS2 = da_on<float>(hdev, hallocs, 160u * size_t(BLK));
        hgm = da_on<float>(hdev, hallocs, size_t(BLK) * 1024u);
        hthr = da_on<float>(hdev, hallocs, 64u);
        hres_i = da_on<int>(hdev, hallocs, size_t(BLK + BLK * CM));
        hres_f = da_on<float>(hdev, hallocs, size_t(BLK * CM));

        nX4 = (H / 16) * BLK;
        nG4 = (H / 256) * BLK / 4;
        nS4 = BLK / 4;
        const size_t nin = size_t(nX4 + nG4 + nS4) * 16u;
        XHIN = XIN + nin;
        XPART = XHIN + nin;
        XRES = XPART + size_t(BLK) * size_t(H) * 2u;
        XEND = XRES + size_t(BLK + 2 * BLK * CM) * 4u;
        check_hip(hipHostMalloc((void**)&xh, XEND, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc xh");
        std::memset(xh, 0, XEND);
        check_hip(hipHostGetDevicePointer((void**)&xhv, xh, 0), "hipHostGetDevicePointer xhv");
        check_hip(hipDeviceSynchronize(), "helper load sync");
        check_hip(hipSetDevice(dev), "hipSetDevice back to dev");
        check_hip(hipHostGetDevicePointer((void**)&xdv, xh, 0), "hipHostGetDevicePointer xdv");
        hpd = da<unsigned char>(size_t(BLK) * size_t(H) * 2u);
        check_hip(hipDeviceSynchronize(), "helper pd sync");
    }

    ~HipDrafter() {
        if (dev >= 0) (void)hipSetDevice(dev);
        if (st) {
            (void)hipStreamSynchronize(st);
            if (owns_st) (void)hipStreamDestroy(st);
        }
        if (hdev >= 0) {
            (void)hipSetDevice(hdev);
            if (hst) {
                (void)hipStreamSynchronize(hst);
                if (owns_hst) (void)hipStreamDestroy(hst);
            }
            for (void* p : hallocs) (void)hipFree(p);
            (void)hipSetDevice(dev);
        }
        for (void* p : allocs) (void)hipFree(p);
        if (scratch) (void)hipFree(scratch);
        if (ssc) (void)hipFree(ssc);
        if (sof) (void)hipFree(sof);
        if (zh) (void)hipHostFree(zh);
        if (xh) (void)hipHostFree(xh);
    }

    void bind_runtime(void* drafter_stream, void* helper_stream, int direct_p2p,
                      float** out_ctx_feats, uint32_t** out_tap_flag_dev, uint32_t* out_has_helper) {
        (void)direct_p2p;
        if (drafter_stream) {
            check_hip(hipSetDevice(dev), "hipSetDevice bind");
            check_hip(hipStreamSynchronize(st), "sync old drafter stream");
            if (owns_st) (void)hipStreamDestroy(st);
            st = static_cast<hipStream_t>(drafter_stream);
            owns_st = false;
        }
        if (helper_stream && hdev >= 0) {
            check_hip(hipSetDevice(hdev), "hipSetDevice bind helper");
            check_hip(hipStreamSynchronize(hst), "sync old helper stream");
            if (owns_hst) (void)hipStreamDestroy(hst);
            hst = static_cast<hipStream_t>(helper_stream);
            owns_hst = false;
            check_hip(hipSetDevice(dev), "hipSetDevice back");
        }
        if (out_ctx_feats) *out_ctx_feats = d_ctx_feats;
        if (out_tap_flag_dev) *out_tap_flag_dev = reinterpret_cast<uint32_t*>(zh + Z_TAP_FLAG);
        if (out_has_helper) *out_has_helper = (hdev >= 0) ? 1u : 0u;
    }

    void reset() { win.reset(); }
    void rewind(int new_len) { win.rewind(new_len); }

    void ctx_put_core(int pos0, int n, const float* d_feats, uint32_t wait_seq, bool nosync) {
        const int NB = n <= 4 ? 4 : n <= 8 ? 8 : BLK;
        const int slot = (zcsn = (zcsn + 1) & 15);
        const size_t zo = ZCS + size_t(slot) * size_t(BLK * HD) * 4u;
        float* cs = reinterpret_cast<float*>(zh + zo);
        for (int b = 0; b < BLK; ++b) fill_rope(pos0 + b, cs + b * HD);
#ifdef _WIN32
        _mm_sfence();
#endif
        if (wait_seq != 0) {
            k_spin<<<1, 32, 0, st>>>(reinterpret_cast<const u32*>(zd + Z_TAP_FLAG), wait_seq,
                                     reinterpret_cast<u32*>(zd + Z_TAP_ERR), 5u);
        }
        k_dcopy<<<(BLK * HD + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(zd + zo), reinterpret_cast<u32*>(cin), BLK * HD);
        kq_kern<2><<<NB, NT, 0, st>>>(d_feats, FEAT, FEAT, NB * 2, X, GS, xs5, TAPS);
        if (NB == 4) run_k16<8>(st, fc, X, GS, out);
        else if (NB == 8) run_k16<16>(st, fc, X, GS, out);
        else run_k16<32>(st, fc, X, GS, out);
        k_ctxnorm<2><<<NB, 256, 0, st>>>(out, xs5, nw + size_t(NL) * size_t(NWL) + size_t(H), ch, NB * 2);
        kq_kern1_fast<<<NB, 256, 0, st>>>(ch, H, NB, X, GS, xs);
        if (NB == 4) run_k16<4>(st, ckv, X, GS, out);
        else if (NB == 8) run_k16<8>(st, ckv, X, GS, out);
        else run_k16<16>(st, ckv, X, GS, out);
        k_ctxkv<1><<<NB * NL * NKV, 128, 0, st>>>(
            out, ckv.P(), xs, nw + 2 * H + 128, NWL, cin, Kc, Vc, KST, VST, pos0, n, NB, kv_fp16);
        if (!nosync) check_hip(hipStreamSynchronize(st), "ctx_put sync");
        else (void)hipStreamQuery(st);
        win.record_put(pos0, n);
    }

    void ctx_put(int pos0, int n, const float* taps) {
        if (n <= 0) return;
        if (n > BLK) throw std::invalid_argument("ctx_put count exceeds BLK=16");
        const double t0 = now_seconds();
        check_hip(hipSetDevice(dev), "hipSetDevice");
        check_hip(hipMemcpyAsync(d_ctx_feats, taps, size_t(n) * size_t(FEAT) * sizeof(float), hipMemcpyHostToDevice, st), "hipMemcpy ctx taps");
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

    void head_add(const int* toks, int n) {
        if (!head_n || n <= 0) return;
        const double t0 = now_seconds();
        std::vector<int> add;
        for (int i = 0; i < n && hx + int(add.size()) < xcap; ++i) {
            const int t = toks[i];
            if (t < 0 || t >= NV || tokrow[size_t(t)] >= 0) continue;
            tokrow[size_t(t)] = head_n + hx + int(add.size());
            add.push_back(t);
        }
        if (add.empty()) return;
        check_hip(hipSetDevice(dev), "hipSetDevice");
        put_mat(ft, "lm_head", head, head_n - HS + hx, add.data(), int(add.size()));
        for (int t : add) rowtok.push_back(t);
        hx += int(add.size());
        nv = head_n - HS + hx;
        hwg = (nv + 511) / 512;
        ++stats.head_adds;
        stats.head_add_ms += (now_seconds() - t0) * 1000.0;
    }

    void kproj(int l, int j) {
        const int nwg = (KPR / 32 + 7) / 8;
        k8<1><<<KPP * nwg, 256, 0, st>>>(kp8[l][j], X8, (int*)dynp, KPR, H / 16, nwg);
        k8sum<1><<<BLK * ((KPR + 255) / 256), 256, 0, st>>>((const int*)dynp, kps[l][j], xs8, dyn, KPR);
    }

    void hsend(size_t off, size_t flag, u32 v) {
        k_cp3<<<(nX4 + nG4 + nS4 + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const uint4*>(X), nX4, reinterpret_cast<const uint4*>(GS), nG4,
            reinterpret_cast<const uint4*>(xs), nS4, reinterpret_cast<uint4*>(xdv + off));
        k_dflag<<<1, 32, 0, st>>>(reinterpret_cast<u32*>(xdv + flag), v);
        (void)hipStreamQuery(st);
    }

    void hffn(int l, u32 cin_v, u32 cpart_v) {
        check_hip(hipSetDevice(hdev), "hipSetDevice hffn");
        k_spin<<<1, 32, 0, hst>>>(reinterpret_cast<const u32*>(xhv + XF_IN), cin_v, reinterpret_cast<u32*>(xhv + XF_ERR2), 1u);
        k_un3<<<(nX4 + nG4 + nS4 + 255) / 256, 256, 0, hst>>>(
            reinterpret_cast<const uint4*>(xhv + XIN), reinterpret_cast<uint4*>(hX), nX4,
            reinterpret_cast<uint4*>(hGS), nG4, reinterpret_cast<uint4*>(hxs), nS4);
        run_k16<BLK>(hst, hgu[l], hX, hGS, hout);
        k_swigluN_fast<<<BLK, 512, 0, hst>>>(hout, hgu[l].P(), hxs, hX2, hGS2, hxs + 32, FS);
        run_k16<BLK>(hst, hdn[l], hX2, hGS2, hout);
        k_hpart<1><<<(BLK * H / 8 + 255) / 256, 256, 0, hst>>>(hout, hdn[l].P(), hxs + 32, xhv + XPART);
        k_dflag<<<1, 32, 0, hst>>>(reinterpret_cast<u32*>(xhv + XF_PART), cpart_v);
        (void)hipStreamQuery(hst);
        check_hip(hipSetDevice(dev), "hipSetDevice back");
    }

    void hhead_run(u32 chin_v, u32 chres_v) {
        check_hip(hipSetDevice(hdev), "hipSetDevice hhead");
        const int hw = HS / 512;
        const int ni = BLK + BLK * CM;
        const int nf = BLK * CM;
        k_spin<<<1, 32, 0, hst>>>(reinterpret_cast<const u32*>(xhv + XF_HIN), chin_v, reinterpret_cast<u32*>(xhv + XF_ERR2), 2u);
        k_un3<<<(nX4 + nG4 + nS4 + 255) / 256, 256, 0, hst>>>(
            reinterpret_cast<const uint4*>(xhv + XHIN), reinterpret_cast<uint4*>(hX), nX4,
            reinterpret_cast<uint4*>(hGS), nG4, reinterpret_cast<uint4*>(hxs), nS4);
        run_k16<BLK>(hst, hhead, hX, hGS, hout);
        k_gmax<1><<<BLK * hw, 32, 0, hst>>>(hout, hhead.P(), hgm, HS, hw, hhead.rows);
        k_thr<<<BLK, 256, 0, hst>>>(hgm, hthr, hres_i, hw);
        k_cand<1><<<BLK * hw, 32, 0, hst>>>(hout, hhead.P(), hxs, hthr, hres_i, hres_i + BLK, hres_f, HS, hw, hhead.rows);
        k_dcopy<<<(ni + 255) / 256, 256, 0, hst>>>(reinterpret_cast<const u32*>(hres_i), reinterpret_cast<u32*>(xhv + XRES), ni);
        k_dcopy<<<(nf + 255) / 256, 256, 0, hst>>>(reinterpret_cast<const u32*>(hres_f), reinterpret_cast<u32*>(xhv + XRES + size_t(ni) * 4u), nf);
        k_dflag<<<1, 32, 0, hst>>>(reinterpret_cast<u32*>(xhv + XF_HRES), chres_v);
        (void)hipStreamQuery(hst);
        check_hip(hipSetDevice(dev), "hipSetDevice back");
    }

    void hreset() {
        if (hdev >= 0) {
            check_hip(hipSetDevice(hdev), "hipSetDevice hreset");
            (void)hipStreamSynchronize(hst);
            check_hip(hipSetDevice(dev), "hipSetDevice hreset dev");
        }
        (void)hipStreamSynchronize(st);
        if (xh) std::memset(xh, 0, XIN);
        c_in = c_part = c_hin = c_hres = 0;
        xbad = false;
    }

    void submit(int a, int tok) {
        t_submit0 = now_seconds();
        anchor_tok = tok;
        check_hip(hipSetDevice(dev), "hipSetDevice");
        if (xbad) hreset();

        float* hin = reinterpret_cast<float*>(zh + ZIN);
        embed_raw(tok, hin);
        for (int b = 0; b < BLK; ++b) fill_rope(a + b, hin + H + b * HD);
#ifdef _WIN32
        _mm_sfence();
#endif
        const double te = now_seconds();
        stats.draft_embed_ms += (te - t_submit0) * 1000.0;

        k_dcopy<<<(H + BLK * HD + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(zd + ZIN), reinterpret_cast<u32*>(din), H + BLK * HD);
        k_seth<<<BLK, 256, 0, st>>>(din, memb, h);
        k_normN_fast<<<BLK, 256, 0, st>>>(h, nw, xn, xt, X8, xs8, 0);
        const size_t kv_stride_words = kv_fp16 ? size_t(KST) / 2u : size_t(KST);
        const size_t vv_stride_words = kv_fp16 ? size_t(VST) / 2u : size_t(VST);
        const bool hf = (hdev >= 0 && FS > 0);
        for (int l = 0; l < NL; ++l) {
            const float* w = nw + size_t(l) * size_t(NWL);
            const float* ba = base + (size_t(l) * 2u) * 4u * size_t(H);
            const float* bm = base + (size_t(l) * 2u + 1u) * 4u * size_t(H);
            u32* K = Kc + size_t(l) * kv_stride_words;
            u32* V = Vc + size_t(l) * vv_stride_words;
            kproj(l, 0);
            k_convpreN_fast<<<BLK, 256, 0, st>>>(xn, dyn, ba, X, GS, xs);
            run_k16<BLK>(st, qkv[l], X, GS, out);
            k_attn_prep<1><<<BLK * 40, 128, 0, st>>>(out, qkv[l].P(), xs, w + 2 * H, w + 2 * H + 128, din + H, Q, K, V, kv_fp16);
            if (kv_fp16) k_score_vsum3_fp16<<<NKV * 9 * QS, 256, 0, st>>>(K, Q, V, opart, Pm, a, win.jmin());
            else k_score_vsum3<<<NKV * 9 * QS, 256, 0, st>>>(K, Q, V, opart, Pm, a, win.jmin(), 0);
            k_ofinN_fast<<<BLK, 256, 0, st>>>(opart, Pm, X, GS, xs);
            run_k16<BLK>(st, op[l], X, GS, out);
            k_postN_fast<<<BLK, 256, 0, st>>>(out, op[l].P(), xs, dyn, ba, h, w + H, xn, xt, X8, xs8, 0, nullptr);
            kproj(l, 1);
            k_convpreN_fast<<<BLK, 256, 0, st>>>(xn, dyn, bm, X, GS, xs);
            if (hf) {
                hsend(XIN, XF_IN, ++c_in);
                hffn(l, c_in, ++c_part);
            }
            run_k16<BLK>(st, gu[l], X, GS, out);
            k_swigluN_fast<<<BLK, 512, 0, st>>>(out, gu[l].P(), xs, X, GS, xs + 32, FF - FS);
            run_k16<BLK>(st, dn[l], X, GS, out);
            if (hf) {
                k_spin<<<1, 32, 0, st>>>(reinterpret_cast<const u32*>(xdv + XF_PART), c_part, reinterpret_cast<u32*>(xdv + XF_ERR), 3u);
                k_cpy4<<<(BLK * H / 8 + 255) / 256, 256, 0, st>>>(reinterpret_cast<const uint4*>(xdv + XPART), reinterpret_cast<uint4*>(hpd), BLK * H / 8);
            }
            const bool last = (l + 1 == NL);
            const float* nxt = last ? (nw + size_t(NL) * size_t(NWL)) : (w + NWL);
            k_postN_fast<<<BLK, 256, 0, st>>>(out, dn[l].P(), xs + 32, dyn, bm, h, nxt, xn, xt, X8, xs8, last ? 1 : 0, hf ? hpd : nullptr);
        }
        k_fgemm<<<NPH, 256, 0, st>>>(hproj, xt, hpo, SEL, H, H / NPH, 1);
        k_psum<1><<<BLK, 256, 0, st>>>(hpo, NPH, SEL, nullptr, res_f + BLK * CM, SEL);
        kq_kern1_fast<<<BLK, 256, 0, st>>>(xn, H, BLK, X, GS, xs);
        if (hf && HS > 0) {
            hsend(XHIN, XF_HIN, ++c_hin);
            hhead_run(c_hin, ++c_hres);
        }
        run_k16<BLK>(st, head, X, GS, out);
        k_gmax<1><<<BLK * hwg, 32, 0, st>>>(out, head.P(), gm, nv, hwg, head.rows);
        k_thr<<<BLK, 256, 0, st>>>(gm, thr, res_i, hwg);
        k_cand<1><<<BLK * hwg, 32, 0, st>>>(out, head.P(), xs, thr, res_i, res_i + BLK, res_f, nv, hwg, head.rows);
        const int ni = BLK + BLK * CM;
        const int nf = BLK * CM + BLK * SEL;
        k_dcopy<<<(ni + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(res_i), reinterpret_cast<u32*>(zd + ZI), ni);
        k_dcopy<<<(nf + 255) / 256, 256, 0, st>>>(reinterpret_cast<const u32*>(res_f), reinterpret_cast<u32*>(zd + ZF), nf);
        k_dflag<<<1, 32, 0, st>>>(reinterpret_cast<u32*>(zd), ++zseq);
        (void)hipStreamQuery(st);
        in_flight = true;
        t_submit1 = now_seconds();
        stats.draft_launch_ms += (t_submit1 - te) * 1000.0;
    }

    void collect(ForgeHipDraftOut& r) {
        if (!in_flight) throw std::logic_error("collect called without submit");
        in_flight = false;
        const double tw0 = now_seconds();
        const volatile u32* f = reinterpret_cast<const volatile u32*>(zh);
        while (*f != zseq) {
            if (now_seconds() - tw0 > 8.0) {
                xbad = (hdev >= 0);
                throw std::runtime_error("drafter timed out waiting for result flag");
            }
#ifdef _WIN32
            _mm_pause();
#endif
        }
        if (hdev >= 0) {
            if (HS > 0) {
                const volatile u32* hf_done = reinterpret_cast<const volatile u32*>(xh + XF_HRES);
                while (*hf_done < c_hres) {
                    if (now_seconds() - tw0 > 8.0) {
                        xbad = true;
                        throw std::runtime_error("drafter timed out waiting for helper head");
                    }
#ifdef _WIN32
                    _mm_pause();
#endif
                }
            }
            const u32 e1 = *reinterpret_cast<const volatile u32*>(xh + XF_ERR);
            const u32 e2 = *reinterpret_cast<const volatile u32*>(xh + XF_ERR2);
            if (e1 || e2) {
                xbad = true;
                throw std::runtime_error("drafter helper exchange timed out (e1=" + std::to_string(e1) + ", e2=" + std::to_string(e2) + ")");
            }
        }
        const u32 tap_err = *reinterpret_cast<const volatile u32*>(zh + Z_TAP_ERR);
        if (tap_err) {
            *reinterpret_cast<volatile u32*>(zh + Z_TAP_ERR) = 0u;
            throw std::runtime_error("drafter timed out waiting for peer taps (err=" + std::to_string(tap_err) + ")");
        }
        const double tw1 = now_seconds();
        stats.draft_wait_ms += (tw1 - tw0) * 1000.0;

        const int* ri = reinterpret_cast<const int*>(zh + ZI);
        const float* rf = reinterpret_cast<const float*>(zh + ZF);
        const int* hri = (hdev >= 0 && HS > 0) ? reinterpret_cast<const int*>(xh + XRES) : nullptr;
        const float* hrf = hri ? reinterpret_cast<const float*>(xh + XRES + size_t(BLK + BLK * CM) * 4u) : nullptr;

        std::memset(&r, 0, sizeof(r));
        r.top_k = TOPK;
        r.rows = BLK;
        int pred = anchor_tok;
        r.path[0] = anchor_tok;
        for (int b = 1; b < BLK; ++b) {
            int mid[2 * CM];
            float mva[2 * CM];
            int n = 0;
            const int n1 = std::min(ri[b], CM);
            const int* i1 = ri + BLK + b * CM;
            const float* v1 = rf + b * CM;
            for (int i = 0; i < n1; ++i) {
                mid[n] = i1[i] + HS;
                mva[n++] = v1[i];
            }
            if (hri) {
                const int n2 = std::min(hri[b], CM);
                const int* i2 = hri + BLK + b * CM;
                const float* v2 = hrf + b * CM;
                for (int i = 0; i < n2; ++i) {
                    mid[n] = i2[i];
                    mva[n++] = v2[i];
                }
            }
            int ord[2 * CM];
            for (int i = 0; i < n; ++i) ord[i] = i;
            const int take = std::min(n, TOPK);
            std::partial_sort(ord, ord + take, ord + n, [&](int x, int y) {
                return mva[x] > mva[y] || (mva[x] == mva[y] && mid[x] < mid[y]);
            });
            const float* hp = rf + BLK * CM + b * SEL;
            std::memcpy(r.hp[b], hp, SEL * sizeof(float));
            float cv[SEL];
            const uint16_t* pb = bookp.data() + size_t(pred) * SEL;
            for (int k = 0; k < SEL; ++k) cv[k] = bf16_fast(pb[k]) * hp[k];
            int best = 0;
            for (int i = 0; i < TOPK; ++i) {
                const int t = i < n ? (head_n ? rowtok[size_t(mid[ord[i]])] : mid[ord[i]]) : 0;
                float s = i < n ? mva[ord[i]] : -1e30f;
                r.cand[b][i] = t;
                r.unary[b][i] = s;
                if (i < n) {
                    float d = 0.0f;
                    const uint16_t* sb = books.data() + size_t(t) * SEL;
                    for (int k = 0; k < SEL; ++k) d += cv[k] * bf16_fast(sb[k]);
                    s += d;
                }
                r.score[b][i] = s;
                if (s > r.score[b][best]) best = i;
            }
            r.pick[b] = best;
            r.path[b] = pred = r.cand[b][best];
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
        const uint16_t* pb = bookp.data() + size_t(pred_tok) * SEL;
        for (int k = 0; k < SEL; ++k) cv[k] = bf16_fast(pb[k]) * hp[k];
        for (int i = 0; i < TOPK; ++i) {
            float d = 0.0f;
            const int cid = std::clamp(cand[i], 0, NV - 1);
            const uint16_t* s = books.data() + size_t(cid) * SEL;
            for (int k = 0; k < SEL; ++k) d += cv[k] * bf16_fast(s[k]);
            out_pair[i] = d;
        }
        stats.pair_ms += (now_seconds() - t0) * 1000.0;
    }
};

#endif

}

#ifndef FORGE_LANES

namespace {
void write_derr(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}
}

extern "C" FORGE_HIP_API int forge_drafter_create(const ForgeHipDrafterConfig* cfg, void** out_handle, char* err_buf, size_t err_cap) {
    if (!cfg || !out_handle) {
        write_derr(err_buf, err_cap, "null arguments to forge_drafter_create");
        return 1;
    }
    *out_handle = nullptr;
    try {
        *out_handle = new forge::hip_drafter::HipDrafter(*cfg);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API void forge_drafter_destroy(void* handle) {
    delete static_cast<forge::hip_drafter::HipDrafter*>(handle);
}

extern "C" FORGE_HIP_API int forge_drafter_reset(void* handle, char* err_buf, size_t err_cap) {
    if (!handle) {
        write_derr(err_buf, err_cap, "null handle in forge_drafter_reset");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->reset();
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_rewind(void* handle, int32_t new_len, char* err_buf, size_t err_cap) {
    if (!handle) {
        write_derr(err_buf, err_cap, "null handle in forge_drafter_rewind");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->rewind(new_len);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_ctx_put(void* handle, int32_t pos0, int32_t count, const float* taps, char* err_buf, size_t err_cap) {
    if (!handle || (!taps && count > 0)) {
        write_derr(err_buf, err_cap, "null arguments in forge_drafter_ctx_put");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->ctx_put(pos0, count, taps);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_bind_runtime(void* handle, void* drafter_stream, void* helper_stream, int32_t direct_p2p, float** out_ctx_feats, uint32_t** out_tap_flag_dev, uint32_t* out_has_helper, char* err_buf, size_t err_cap) {
    if (!handle) {
        write_derr(err_buf, err_cap, "null handle in forge_drafter_bind_runtime");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->bind_runtime(drafter_stream, helper_stream, direct_p2p, out_ctx_feats, out_tap_flag_dev, out_has_helper);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_ctx_put_peer(void* handle, int32_t pos0, int32_t count, uint32_t seq, int32_t nosync, char* err_buf, size_t err_cap) {
    if (!handle) {
        write_derr(err_buf, err_cap, "null handle in forge_drafter_ctx_put_peer");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->ctx_put_peer(pos0, count, seq, nosync != 0);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_submit(void* handle, int32_t anchor_pos, int32_t anchor_tok, char* err_buf, size_t err_cap) {
    if (!handle) {
        write_derr(err_buf, err_cap, "null handle in forge_drafter_submit");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->submit(anchor_pos, anchor_tok);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_collect(void* handle, ForgeHipDraftOut* out, char* err_buf, size_t err_cap) {
    if (!handle || !out) {
        write_derr(err_buf, err_cap, "null arguments in forge_drafter_collect");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->collect(*out);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_stats(void* handle, ForgeDrafterStats* stats) {
    if (!handle || !stats) return 1;
    const auto* d = static_cast<const forge::hip_drafter::HipDrafter*>(handle);
    *stats = d->stats;
    return 0;
}

extern "C" FORGE_HIP_API int forge_drafter_draft(void* handle, int32_t anchor_pos, int32_t anchor_tok, ForgeHipDraftOut* out, char* err_buf, size_t err_cap) {
    if (!handle || !out) {
        write_derr(err_buf, err_cap, "null arguments in forge_drafter_draft");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->draft(anchor_pos, anchor_tok, *out);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_pair(void* handle, int32_t pred_tok, const int32_t* cand, const float* hp, float* out_pair, char* err_buf, size_t err_cap) {
    if (!handle || !cand || !hp || !out_pair) {
        write_derr(err_buf, err_cap, "null arguments in forge_drafter_pair");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->pair(pred_tok, cand, hp, out_pair);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_head_add(void* handle, const int32_t* toks, int32_t count, char* err_buf, size_t err_cap) {
    if (!handle || (!toks && count > 0)) {
        write_derr(err_buf, err_cap, "null arguments in forge_drafter_head_add");
        return 1;
    }
    try {
        static_cast<forge::hip_drafter::HipDrafter*>(handle)->head_add(toks, count);
        return 0;
    } catch (const std::exception& e) {
        write_derr(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_drafter_info(void* handle, ForgeDrafterInfo* info) {
    if (!handle || !info) return 1;
    const auto* d = static_cast<const forge::hip_drafter::HipDrafter*>(handle);
    info->vocab = forge::hip_drafter::NV;
    info->hidden = forge::hip_drafter::H;
    info->layers = forge::hip_drafter::NL;
    info->window = forge::hip_drafter::WIN;
    info->block_size = forge::hip_drafter::BLK;
    info->top_k = forge::hip_drafter::TOPK;
    info->head_n = d->head_n;
    info->head_extra = d->hx;
    info->dend = d->win.dend();
    info->jmin = d->win.jmin();
    info->kv_fp16 = d->kv_fp16;
    info->vram_bytes = d->vram_bytes;
    info->load_seconds = d->load_seconds;
    return 0;
}

#endif
