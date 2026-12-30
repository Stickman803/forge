#include "../core/pair_glimmer.cuh"
#ifndef FORGE_LANES
#include "../core/bus_select.hpp"
#endif
#include "forge_engine_hip_abi.h"
#include "hip_glimmer_embed.hpp"

#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <immintrin.h>
#endif

namespace forge::hip_engine {

using namespace forge::ops;
using forge::pair::B;
using forge::pair::H;
using forge::pair::HALF_A;
using forge::pair::HD;
using forge::pair::Input;
using forge::pair::Int4;
using forge::pair::Launch;
using forge::pair::QH;
using forge::pair::ROWS_A;
using forge::pair::SUMS_A;
using forge::pair::V;
using forge::pair::X_ROW;
using forge::pair::attend;
using forge::pair::copy4;
using forge::pair::fetch;
using forge::pair::give_down;
using forge::pair::join;
using forge::pair::kFlag;
using forge::pair::logits_out;
using forge::pair::product;
using forge::pair::quant_words;
using forge::pair::swiglu;
using forge::pair::take_down;

constexpr int V_ALL = 202048;
constexpr int F_HUB = 10752;
constexpr int F_TWIN = 9216;
constexpr int HEAD_HUB = 134144;
constexpr int HEAD_TWIN = V_ALL - HEAD_HUB;
constexpr u32 AT_XA = 0;
constexpr u32 AT_XF = AT_XA + B * X_ROW + B * kFlag;
constexpr u32 AT_ATT = AT_XF + B * X_ROW + B * kFlag;
constexpr u32 AT_DOWN = AT_ATT + B * HALF_A + B * kFlag;
constexpr u32 AT_TOP = AT_DOWN + B * H + B * kFlag;
constexpr u32 WIRE_WORDS = AT_TOP + B * kFlag;

constexpr int kPage = 64;
constexpr int kMaxLayers = 52;
constexpr int kNumTaps = 5;
constexpr int kTapLayers[kNumTaps] = {1, 13, 25, 37, 49};
constexpr float kScore = forge::pair::kScore;
constexpr float kBlind = ops::kBlind;

__global__ void __launch_bounds__(256) capture_tap(const float* res_, float* taps_, int tap_idx, int active_rows) {
    const int b = (int)(blockIdx.x / 7u);
    const int tile = (int)(blockIdx.x % 7u);
    if (b >= active_rows) return;
    const int i = (tile * 256 + (int)threadIdx.x) * 4;
    if (i >= H) return;
    const Gptr<const float> src = (Gptr<const float>)res_ + (size_t)b * (size_t)H + (size_t)i;
    const Gptr<float> dst = (Gptr<float>)taps_ + ((size_t)b * (size_t)kNumTaps + (size_t)tap_idx) * (size_t)H + (size_t)i;
    *(Gptr<ops::f32x4>)dst = *(Gptr<const ops::f32x4>)src;
}

inline double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <bool LOCAL>
__global__ void __launch_bounds__(256) heads_dyn(const float* raw, const float* scale, const u64* inc, const int* row_pos,
                                                 const int* write_slot, float* q, float* cur_kv, float* kv_pool, int active_rows) {
    const int j = rfl((int)(blockIdx.x * 8 + (threadIdx.x >> 5)));
    const int h = j % (QH + 2);
    const int b = j / (QH + 2);
    const int lane = ops::lane_id();
    if (b >= B || b >= active_rows) return;
    const int p = row_pos[b];
    const float f = scale[b];
    float x[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float* at = raw + (size_t)b * ROWS_A + h * HD + i * 32 + lane;
        x[i] = at[0];
#pragma unroll
        for (int s = 1; s < SUMS_A; ++s) x[i] += at[(size_t)s * B * ROWS_A];
        x[i] *= f;
        ss = fmaf(x[i], x[i], ss);
    }
    if (h <= QH) {
        const float n = rsqn(fmaf(wsum32(ss), 1.f / HD, 1e-5f));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= n;
        if constexpr (LOCAL) {
#pragma unroll
            for (int i = 0; i < 2; ++i) rope_pair(x[i], x[i + 2], rope_turn(p, inc[i * 32 + lane]));
        }
    }
    if (!LOCAL && h >= QH) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = wmax32(x[i]);
            const float lo = -wmax32(-x[i]);
            const float sc = (float)(_Float16)fmaxf((hi > lo ? hi - lo : fabsf(hi)) / 15.f, 0x1p-24f);
            const float of = (float)(_Float16)(lo / sc);
            x[i] = (fminf(15.f, fmaxf(0.f, __builtin_rintf(x[i] / sc - of))) + of) * sc;
        }
    }
    if (h < QH) {
        float* const to = q + (size_t)(b * QH + h) * HD;
#pragma unroll
        for (int i = 0; i < 4; ++i) to[i * 32 + lane] = x[i];
    } else {
        const int kv_h = h - QH;
        float* const cur = cur_kv + (size_t)(b * 2 + kv_h) * HD;
#pragma unroll
        for (int i = 0; i < 4; ++i) cur[i * 32 + lane] = x[i];
        const int slot = write_slot[b];
        if (slot >= 0) {
            float* const dst = kv_pool + (size_t)((size_t)slot * 2 + kv_h) * HD;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i * 32 + lane] = x[i];
        }
    }
}

__device__ __forceinline__ void attend_step(const f32x4& q, const float* kv_pool, size_t slot, int lane, f32x4& acc, float& z, float& top) {
    const float* at = kv_pool + slot * 2 * HD + lane * 4;
    const f32x4 k = *(const f32x4*)(at);
    const f32x4 v = *(const f32x4*)(at + HD);
    const float dot = wsum32(q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w) * kScore;
    const float m = fmaxf(top, dot);
    const float keep = expn(top - m);
    const float e = expn(dot - m);
    acc = acc * keep + e * v;
    z = fmaf(z, keep, e);
    top = m;
}

__device__ __forceinline__ void attend_contig(const f32x4& q, const float* kv_pool, size_t base_slot, int count, int lane,
                                              f32x4& acc, float& z, float& top) {
    int i0 = 0;
#pragma nounroll
    for (; i0 + 4 <= count; i0 += 4) {
        const float* at = kv_pool + (base_slot + (size_t)i0) * 2 * HD + lane * 4;
        f32x4 k[4], v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            k[i] = *(const f32x4*)(at + (size_t)i * 2 * HD);
            v[i] = *(const f32x4*)(at + (size_t)i * 2 * HD + HD);
        }
        float a[4], m = top;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = wsum32(q.x * k[i].x + q.y * k[i].y + q.z * k[i].z + q.w * k[i].w) * kScore;
            m = fmaxf(m, a[i]);
        }
        const float keep = expn(top - m);
        acc *= keep;
        z *= keep;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float e = expn(a[i] - m);
            acc += e * v[i];
            z += e;
        }
        top = m;
    }
    for (; i0 < count; ++i0) {
        attend_step(q, kv_pool, base_slot + (size_t)i0, lane, acc, z, top);
    }
}

template <class W, bool SEND, bool LOCAL>
__global__ void __launch_bounds__(512) attend_dyn(const float* q_, const float* kv_pool, const float* cur_kv, const float* raw,
                                                  const float* scale, const int* row_pos, const u32* anc, const u32* page_table,
                                                  float* out, V* tx, u32 tag, int committed_len, int capacity, int window, int active_rows) {
    const int b = blockIdx.x;
    const int h = threadIdx.x >> 5;
    const int lane = ops::lane_id();
    if (b >= active_rows) {
        if constexpr (SEND) {
            constexpr u32 ROW = forge::pair::wire_words<W>(HALF_A);
            const forge::pair::Tx row = forge::pair::Tx(tx) + (size_t)b * ROW;
            if constexpr (sizeof(W) == 2) {
                if (!(lane & 1)) (row + (h * HD / 2 + lane * 2)).store(forge::pair::v4{0u, 0u, 0u, 0u});
            } else {
                (row + (h * HD + lane * 4)).store(forge::pair::v4{0u, 0u, 0u, 0u});
            }
            forge::pair::seal_row(forge::pair::Tx(tx), ROW, B, b, tag);
        } else {
            *(ops::f32x4*)(out + (size_t)b * HALF_A + h * HD + lane * 4) = ops::f32x4{0.f, 0.f, 0.f, 0.f};
        }
        return;
    }

    const int p = row_pos[b];
    const int lo = LOCAL ? ops::imax(0, p - window + 1) : 0;
    const ops::f32x4 q = *(const ops::f32x4*)(q_ + (size_t)(b * QH + h) * HD + lane * 4);
    ops::f32x4 acc{0.f, 0.f, 0.f, 0.f};
    float z = 0.f;
    float top = kBlind;

    if (lo < committed_len) {
        if constexpr (LOCAL) {
            const int total = committed_len - lo;
            const int start_slot = lo % capacity;
            const int first = ops::imin(total, capacity - start_slot);
            attend_contig(q, kv_pool, (size_t)start_slot, first, lane, acc, z, top);
            if (first < total) {
                attend_contig(q, kv_pool, 0u, total - first, lane, acc, z, top);
            }
        } else {
            const int p0 = lo >> 6;
            const int p1 = (committed_len - 1) >> 6;
            for (int lp = p0; lp <= p1; ++lp) {
                const int s0 = lp << 6;
                const int from = ops::imax(lo, s0);
                const int to = ops::imin(committed_len, s0 + kPage);
                const size_t phys_page = (size_t)page_table[lp];
                attend_contig(q, kv_pool, phys_page * kPage + (size_t)(from - s0), to - from, lane, acc, z, top);
            }
        }
    }

    const u32 mask = anc[b];
    for (int j = 0; j < active_rows; ++j) {
        if (((mask >> j) & 1u) && (!LOCAL || row_pos[j] >= lo)) {
            attend_step(q, cur_kv, (size_t)j, lane, acc, z, top);
        }
    }

    const float* gate = raw + (size_t)b * ROWS_A + HALF_A + 2 * HD + h * HD + lane * 4;
    ops::f32x4 g = *(const ops::f32x4*)gate;
#pragma unroll
    for (int s = 1; s < SUMS_A; ++s) g += *(const ops::f32x4*)(gate + (size_t)s * B * ROWS_A);
    const float f = scale[b];
    const float r = z > 0.f ? ops::rcpn(z) : 0.f;
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = acc[i] * r * ops::sigmn(g[i] * f);
    if constexpr (SEND) {
        constexpr u32 ROW = forge::pair::wire_words<W>(HALF_A);
        const forge::pair::Tx row = forge::pair::Tx(tx) + (size_t)b * ROW;
        if constexpr (sizeof(W) == 2) {
            const u32 lo_w = pack_half(y[0], y[1]);
            const u32 hi_w = pack_half(y[2], y[3]);
            const u32 lo1 = (u32)xlane<1>((int)lo_w);
            const u32 hi1 = (u32)xlane<1>((int)hi_w);
            if (!(lane & 1)) (row + (h * HD / 2 + lane * 2)).store(forge::pair::v4{lo_w, hi_w, lo1, hi1});
        } else {
            (row + (h * HD + lane * 4)).store(__builtin_bit_cast(forge::pair::v4, ops::f32x4{y[0], y[1], y[2], y[3]}));
        }
        forge::pair::seal_row(forge::pair::Tx(tx), ROW, B, b, tag);
    } else {
        *(ops::f32x4*)(out + (size_t)b * HALF_A + h * HD + lane * 4) = ops::f32x4{y[0], y[1], y[2], y[3]};
    }
}

__global__ void __launch_bounds__(256) commit_kv(const float* cur_kv, float* kv_pool, const int* src_row, const int* dst_slot, int count) {
    const int i = blockIdx.x;
    if (i >= count) return;
    const int src = src_row[i];
    const int dst = dst_slot[i];
    if (src < 0 || src >= B || dst < 0) return;
    const int tid = threadIdx.x;
    kv_pool[(size_t)dst * (2 * HD) + tid] = cur_kv[(size_t)src * (2 * HD) + tid];
}

__global__ void __launch_bounds__(256) commit_kv_all(
    const unsigned long long* cur_ptrs_, const unsigned long long* pool_ptrs_,
    const int* layer_gidx_, const int* meta_, int layers, int count) {
    const int l = (int)(blockIdx.x / (u32)count);
    const int i = (int)(blockIdx.x % (u32)count);
    if (l >= layers) return;
    const Gptr<const int> meta = (Gptr<const int>)meta_;
    const int src = meta[64 + i];
    const int g = ((Gptr<const int>)layer_gidx_)[l];
    const int dst = g < 0 ? meta[80 + i] : meta[96 + g * 16 + i];
    if (src < 0 || src >= B || dst < 0) return;
    const Gptr<const float> cur = (Gptr<const float>)(uintptr_t)((Gptr<const unsigned long long>)cur_ptrs_)[l];
    const Gptr<float> pool = (Gptr<float>)(uintptr_t)((Gptr<const unsigned long long>)pool_ptrs_)[l];
    const int tid = (int)threadIdx.x;
    pool[(size_t)dst * (2 * HD) + (size_t)tid] = cur[(size_t)src * (2 * HD) + (size_t)tid];
}

__global__ void __launch_bounds__(256) k_tap_gather_peer(
    const float* src_taps_, const int* meta_, int n, float* dst_feats_) {
    constexpr int kFeat4 = kNumTaps * H / 4;
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n * kFeat4) return;
    const int b = i / kFeat4;
    const int e = i % kFeat4;
    const int r = ((Gptr<const int>)meta_)[320 + b];
    if (r < 0 || r >= B) return;
    const f32x4 v = ((Gptr<const f32x4>)src_taps_)[(size_t)r * (size_t)kFeat4 + (size_t)e];
#ifdef FORGE_LANES
    ((Gptr<f32x4>)dst_feats_)[(size_t)b * (size_t)kFeat4 + (size_t)e] = v;
#else
    tp::st4((tp::V*)((Gptr<f32x4>)dst_feats_ + (size_t)b * (size_t)kFeat4 + (size_t)e), __builtin_bit_cast(tp::v4, v));
#endif
}

__global__ void __launch_bounds__(32) k_signal_flag(unsigned int* flag_, unsigned int seq) {
#ifdef FORGE_LANES
    if (threadIdx.x == 0) *flag_ = seq;
#else
    if (threadIdx.x == 0) {
        FENCE;
        tp::stv((tp::V*)flag_, seq);
    }
#endif
}

__global__ void __launch_bounds__(256) k_head_argmax4(
    const float* oh_, const float* scale_, int rows, int active_rows, int id_offset,
    int* out_ids_, float* out_vals_) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int b = (int)(blockIdx.x / 4u);
    const int ch = (int)(blockIdx.x % 4u);
    if (b >= active_rows) return;
    const int rows4 = rows / 4;
    const int chunk4 = (rows4 + 3) / 4;
    const int c0 = ch * chunk4;
    const int c1 = ops::imin(rows4, c0 + chunk4);
    const Gptr<const f32x4> row = (Gptr<const f32x4>)oh_ + (size_t)b * (size_t)rows4;
    float bv = -3.4e38f;
    int bi = 0x7fffffff;
    for (int j = c0 + (int)threadIdx.x; j < c1; j += 256) {
        const f32x4 v = row[j];
        const int base = j * 4;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
        if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
        if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
    }
    const int lane = ops::lane_id();
    const int w = (int)(threadIdx.x >> 5);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        sv[w] = bv;
        si[w] = bi;
    }
    lds_barrier();
    if (w == 0) {
        bv = lane < 8 ? sv[lane] : -3.4e38f;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const float f = ((Gptr<const float>)scale_)[b] * (0.19611613513818404f / 20.f);
            ((Gptr<int>)out_ids_)[b * 4 + ch] = bi + id_offset;
            ((Gptr<float>)out_vals_)[b * 4 + ch] = 20.f * tanhf(bv * f);
        }
    }
}

__global__ void __launch_bounds__(32) k_head_gmax(
    const float* oh_, float* gm_, int rows, int hwg) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = ops::lane_id();
    const Gptr<const float> oh = (Gptr<const float>)oh_ + (size_t)b * (size_t)rows;
    float m = -3.4e38f;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r < rows) m = fmaxf(m, oh[r]);
    }
    m = wmax32(m);
    if (ln == 0) ((Gptr<float>)gm_)[(size_t)b * 512u + (size_t)wg] = m;
}

__global__ void __launch_bounds__(256) k_head_thr(
    const float* gm_, float* thr_, int* cnt_, int hwg, int want_k) {
    __shared__ float v[512];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> gm = (Gptr<const float>)gm_;
    for (int i = tid; i < 512; i += 256) v[i] = i < hwg ? gm[(size_t)b * 512u + (size_t)i] : -3.4e38f;
    lds_barrier();
    const int target_rank = (hwg < want_k ? hwg : want_k) - 1;
    for (int i = tid; i < hwg; i += 256) {
        int rank = 0;
        const float me = v[i];
        for (int j = 0; j < hwg; ++j) rank += (v[j] > me || (v[j] == me && j < i)) ? 1 : 0;
        if (rank == target_rank) ((Gptr<float>)thr_)[b] = me;
    }
    if (tid == 0) ((Gptr<int>)cnt_)[b] = 0;
}

__global__ void __launch_bounds__(32) k_head_cand(
    const float* oh_, const float* scale_, const float* thr_, int* cnt_,
    int* ids_, float* vals_, int rows, int hwg, int id_offset) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = ops::lane_id();
    const float th = ((Gptr<const float>)thr_)[b];
    const float f = ((Gptr<const float>)scale_)[b] * (0.19611613513818404f / 20.f);
    const Gptr<const float> oh = (Gptr<const float>)oh_ + (size_t)b * (size_t)rows;
    const Gptr<int> ids = (Gptr<int>)ids_;
    const Gptr<float> vals = (Gptr<float>)vals_;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r >= rows) break;
        const float raw_v = oh[r];
        if (raw_v >= th) {
            const int n = atomicAdd(&cnt_[b], 1);
            if (n < 1024) {
                ids[(size_t)b * 1024u + (size_t)n] = r + id_offset;
                vals[(size_t)b * 1024u + (size_t)n] = 20.f * tanhf(raw_v * f);
            }
        }
    }
}

#ifndef FORGE_LANES

inline void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorName(e));
}

inline void select_cards_or_throw(int bus_hub, int bus_twin, forge::bus::Card out[2]) {
    const char* vis = std::getenv("HIP_VISIBLE_DEVICES");
    if (!vis || vis[0] == '\0') {
        throw std::runtime_error("HIP_VISIBLE_DEVICES is unset or empty; name the cards in it");
    }
    int n = 0;
    const hipError_t e = hipGetDeviceCount(&n);
    if (e != hipSuccess || n <= 0) {
        throw std::runtime_error(std::string("no HIP device visible (") + hipGetErrorName(e) +
                                 ", HIP_VISIBLE_DEVICES=" + (vis ? vis : "unset") + "): set HIP_VISIBLE_DEVICES to the cards to use");
    }
    const int want[2] = {bus_hub, bus_twin};
    for (int k = 0; k < 2; ++k) {
        const forge::bus::CardSpec* s = forge::bus::spec_for(want[k]);
        if (!s) throw std::runtime_error("requested PCI bus is not a known card: " + std::to_string(want[k]));
        out[k] = forge::bus::Card{};
        out[k].spec = s;
    }
    for (int i = 0; i < n; ++i) {
        char pci[64] = {};
        const int bus = forge::bus::bus_of(i, pci);
        if (bus < 0) throw std::runtime_error("HIP device returned invalid PCI bus id");
        int hit = -1;
        for (int k = 0; k < 2; ++k) {
            if (out[k].spec->bus == bus) hit = k;
        }
        if (hit < 0) continue;
        if (out[hit].dev >= 0) throw std::runtime_error("duplicate PCI bus visible: " + std::to_string(bus));
        hipDeviceProp_t p{};
        check_hip(hipGetDeviceProperties(&p, i), "hipGetDeviceProperties");
        const char* arch = out[hit].spec->arch;
        if (std::strncmp(p.gcnArchName, arch, std::strlen(arch)) != 0) {
            throw std::runtime_error("PCI bus " + std::to_string(bus) + " arch mismatch: expected " + arch + ", got " + p.gcnArchName);
        }
        out[hit].dev = i;
        std::memcpy(out[hit].pci, pci, sizeof(pci));
        std::strncpy(out[hit].arch, p.gcnArchName, sizeof(out[hit].arch) - 1);
    }
    for (int k = 0; k < 2; ++k) {
        if (out[k].dev < 0) {
            throw std::runtime_error("required card on PCI bus " + std::to_string(want[k]) + " (" + out[k].spec->name +
                                     ") is not visible; add it to HIP_VISIBLE_DEVICES");
        }
    }
}

struct Memory {
    forge::bus::Card card;
    std::vector<void*> kept;
    std::vector<void*> pinned;
    size_t kv_bytes = 0;

    void here() const { check_hip(hipSetDevice(card.dev), "hipSetDevice"); }
    template <class T> T* get(size_t n) {
        here();
        void* p = nullptr;
        check_hip(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
        kept.push_back(p);
        if (n * sizeof(T) < (1u << 22)) check_hip(hipMemset(p, 0, n * sizeof(T)), "hipMemset");
        return static_cast<T*>(p);
    }
    template <class T> T* get_kv(size_t n) {
        kv_bytes += n * sizeof(T);
        return get<T>(n);
    }
    template <class T> T* shared(size_t n) {
        here();
        void* p = nullptr;
        check_hip(hipHostMalloc(&p, n * sizeof(T), hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable), "hipHostMalloc");
        std::memset(p, 0, n * sizeof(T));
        pinned.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T> T* shared_dev(T* host_ptr) {
        here();
        void* dp = nullptr;
        check_hip(hipHostGetDevicePointer(&dp, host_ptr, 0), "hipHostGetDevicePointer");
        return static_cast<T*>(dp);
    }
    void put(void* to, const void* from, size_t bytes) {
        here();
        check_hip(hipMemcpy(to, from, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    void take(void* to, const void* from, size_t bytes) {
        here();
        check_hip(hipMemcpy(to, from, bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
    }
    ~Memory() {
        if (card.dev >= 0) (void)hipSetDevice(card.dev);
        for (void* p : kept) (void)hipFree(p);
        for (void* p : pinned) (void)hipHostFree(p);
    }
};

struct SafePackFile {
    static constexpr size_t PART = 32u << 20;
    int file = -1;
    std::string path;
    std::vector<char> host[2];
    size_t left = 0;
    size_t at = 0;
    int now = 1;
    std::future<size_t> next;

    explicit SafePackFile(const std::string& p) : path(p), host{std::vector<char>(PART), std::vector<char>(PART)} {
        if (_sopen_s(&file, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) {
            throw std::runtime_error("missing weight pack: " + path);
        }
        fetch(0);
    }
    SafePackFile(const SafePackFile&) = delete;
    ~SafePackFile() {
        if (next.valid()) {
            try {
                (void)next.get();
            } catch (...) {
            }
        }
        if (file >= 0) _close(file);
    }
    void fetch(int i) {
        next = std::async(std::launch::async, [this, i] {
            size_t have = 0;
            for (int got; have < PART && (got = _read(file, host[i].data() + have, static_cast<unsigned>(PART - have))) != 0; have += size_t(got)) {
                if (got < 0) throw std::runtime_error("failed reading weight pack: " + path);
            }
            return have;
        });
    }
    bool more() {
        if (left) return true;
        if (!next.valid()) return false;
        left = next.get();
        now ^= 1;
        at = 0;
        if (left) fetch(now ^ 1);
        return left > 0;
    }
    template <class T> T* load(Memory& m, size_t n) {
        T* p = m.get<T>(n);
        for (size_t done = 0, bytes = n * sizeof(T); done < bytes;) {
            if (!more()) throw std::runtime_error("weight pack is truncated: " + path);
            const size_t part = std::min(left, bytes - done);
            m.put(reinterpret_cast<char*>(p) + done, host[now].data() + at, part);
            done += part;
            at += part;
            left -= part;
        }
        return p;
    }
};

struct LayerWeights {
    Int4 a, o, f, d;
    const float *pre = nullptr, *post_attn = nullptr, *ffn = nullptr, *post_ffn = nullptr;
    float* kv = nullptr;
    float* cur_kv = nullptr;
    bool local = true;
    int global_idx = -1;
};

struct Side {
    Memory mem;
    Launch run;
    std::vector<LayerWeights> layer;
    Int4 head{};
    const float* last_norm = nullptr;
    Input xa{}, xf{}, xo{}, xd{};
    float *raw = nullptr, *q = nullptr, *own = nullptr, *oo = nullptr, *of = nullptr, *od = nullptr, *res = nullptr, *oh = nullptr;
    u64* inc = nullptr;
    int* d_row_pos = nullptr;
    u32* d_anc = nullptr;
    int *d_write_local = nullptr, *d_write_global = nullptr;
    int *d_commit_src = nullptr, *d_commit_dst_local = nullptr;
    int* h_meta = nullptr;
    int* d_meta = nullptr;
    unsigned long long* d_cur_kv_ptrs = nullptr;
    unsigned long long* d_kv_pool_ptrs = nullptr;
    int* d_layer_gidx = nullptr;
    float* h_emb = nullptr;
    float* d_emb = nullptr;
    int* h_arg_ids = nullptr;
    int* d_arg_ids = nullptr;
    float* h_arg_vals = nullptr;
    float* d_arg_vals = nullptr;
    float* d_gm = nullptr;
    float* d_thr = nullptr;
    int* d_tk_cnt = nullptr;
    int* d_tk_ids = nullptr;
    float* d_tk_vals = nullptr;
    int* h_tk_cnt = nullptr;
    float* h_tk_vals = nullptr;
    int* h_tk_ids = nullptr;
    u32* h_ledger = nullptr;
    std::vector<int*> d_commit_dst_global;
    std::vector<u32*> d_page_tables;
    std::vector<std::vector<u32>> pt_shadow;
    V *rx = nullptr, *tx = nullptr, *rx_stop = nullptr, *tx_stop = nullptr;
    V* flag = nullptr;
    u32* h_flag = nullptr;
    u32* ledger = nullptr;
    int f_rows = 0;
    int head_rows = 0;
    int head_offset = 0;
    bool hub = false;

    template <class... A> void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        run(blocks, threads, kernel, args...);
    }
    ~Side() {
        if (run.stream && mem.card.dev >= 0) {
            (void)hipSetDevice(mem.card.dev);
            (void)hipStreamDestroy(run.stream);
        }
    }
};

inline Int4 load_matrix(SafePackFile& in, Memory& m, size_t rows, size_t cols) {
    const uint4* w = in.load<uint4>(m, rows * cols / 32);
    return {w, in.load<forge::SO>(m, rows * cols / 256)};
}

template <int M, int C, int P, int PER>
inline void multiply(Side& s, const Int4& w, const Input& x, float* out, V* tx = nullptr, u32 tag = 0) {
    s.go((M / 32 * (P / PER) + 7) / 8 + (tx ? B : 0), 256, product<M, C, P, PER>, w.codes, w.scales, x.x, x.sums, out, tx, tag);
}

inline void load_side(Side& s, const std::string& path, int layers, int ring, int pool_pages, int& global_count_out) {
    Memory& m = s.mem;
    SafePackFile in(path);
    const int F = s.f_rows;
    int global_count = 0;
    for (int l = 0; l < layers; ++l) {
        LayerWeights w{};
        w.a = load_matrix(in, m, ROWS_A, H);
        if (s.hub) w.o = load_matrix(in, m, H, 2 * HALF_A);
        w.f = load_matrix(in, m, 2 * F, H);
        w.d = load_matrix(in, m, H, F);
        if (s.hub) {
            w.pre = in.load<float>(m, H);
            w.post_attn = in.load<float>(m, H);
            w.ffn = in.load<float>(m, H);
            w.post_ffn = in.load<float>(m, H);
        }
        w.local = (l % 4) != 3;
        if (w.local) {
            w.kv = m.get_kv<float>((size_t)ring * 2 * HD);
        } else {
            w.global_idx = global_count++;
            w.kv = m.get_kv<float>((size_t)pool_pages * kPage * 2 * HD);
        }
        w.cur_kv = m.get<float>((size_t)B * 2 * HD);
        s.layer.push_back(w);
    }
    if (layers == kMaxLayers) {
        if (s.hub) s.last_norm = in.load<float>(m, H);
        s.head = load_matrix(in, m, s.head_rows, H);
        if (in.more()) throw std::runtime_error("weight pack is longer than expected: " + path);
        s.oh = m.get<float>((size_t)B * s.head_rows);
    }
    global_count_out = global_count;
    s.xa = Input(m.get<u32>(quant_words<H>), H);
    s.xf = Input(m.get<u32>(quant_words<H>), H);
    s.xo = Input(m.get<u32>(quant_words<2 * HALF_A>), 2 * HALF_A);
    s.xd = Input(m.get<u32>((F / 4 + F / 256 + 1) * B), F);
    s.raw = m.get<float>((size_t)SUMS_A * B * ROWS_A);
    s.q = m.get<float>((size_t)B * HALF_A);
    s.own = m.get<float>((size_t)B * HALF_A);
    s.oo = m.get<float>((size_t)4 * B * H);
    s.of = m.get<float>((size_t)B * 2 * F);
    s.od = m.get<float>((size_t)6 * B * H);
    s.res = m.get<float>((size_t)B * H);
    s.ledger = m.shared<u32>(4);
    s.h_ledger = s.ledger;
    s.ledger = m.shared_dev(s.h_ledger);
    s.h_flag = m.shared<u32>(16);
    s.flag = reinterpret_cast<V*>(m.shared_dev(s.h_flag));
    s.h_meta = m.shared<int>(384);
    s.d_meta = m.shared_dev(s.h_meta);
    s.d_row_pos = s.d_meta;
    s.d_anc = reinterpret_cast<u32*>(s.d_meta + 16);
    s.d_write_local = s.d_meta + 32;
    s.d_write_global = s.d_meta + 48;
    s.d_commit_src = s.d_meta + 64;
    s.d_commit_dst_local = s.d_meta + 80;
    if (s.hub) {
        s.h_emb = m.shared<float>(size_t(B) * H);
        s.d_emb = m.shared_dev(s.h_emb);
    }
    std::vector<unsigned long long> cur_ptrs(size_t(layers), 0ull), pool_ptrs(size_t(layers), 0ull);
    std::vector<int> lgidx(size_t(layers), -1);
    for (int l = 0; l < layers; ++l) {
        cur_ptrs[size_t(l)] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(s.layer[size_t(l)].cur_kv));
        pool_ptrs[size_t(l)] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(s.layer[size_t(l)].kv));
        lgidx[size_t(l)] = s.layer[size_t(l)].global_idx;
    }
    s.d_cur_kv_ptrs = m.get<unsigned long long>(size_t(layers));
    s.d_kv_pool_ptrs = m.get<unsigned long long>(size_t(layers));
    s.d_layer_gidx = m.get<int>(size_t(layers));
    m.put(s.d_cur_kv_ptrs, cur_ptrs.data(), size_t(layers) * sizeof(unsigned long long));
    m.put(s.d_kv_pool_ptrs, pool_ptrs.data(), size_t(layers) * sizeof(unsigned long long));
    m.put(s.d_layer_gidx, lgidx.data(), size_t(layers) * sizeof(int));
    s.h_arg_ids = m.shared<int>(size_t(B) * 4u);
    s.d_arg_ids = m.shared_dev(s.h_arg_ids);
    s.h_arg_vals = m.shared<float>(size_t(B) * 4u);
    s.d_arg_vals = m.shared_dev(s.h_arg_vals);
    s.d_gm = m.get<float>(size_t(B) * 512u);
    s.d_thr = m.get<float>(size_t(B));
    s.d_tk_cnt = m.get<int>(size_t(B));
    s.d_tk_ids = m.get<int>(size_t(B) * 1024u);
    s.d_tk_vals = m.get<float>(size_t(B) * 1024u);
    s.h_tk_cnt = m.shared<int>(size_t(B));
    s.h_tk_ids = m.shared<int>(size_t(B) * 1024u);
    s.h_tk_vals = m.shared<float>(size_t(B) * 1024u);
    s.d_commit_dst_global.resize(size_t(global_count));
    s.d_page_tables.resize(size_t(global_count));
    s.pt_shadow.resize(size_t(global_count));
    for (int g = 0; g < global_count; ++g) {
        s.d_commit_dst_global[size_t(g)] = s.d_meta + 96 + g * 16;
        s.d_page_tables[size_t(g)] = m.get<u32>(size_t(pool_pages));
    }
    u64 inc[HD / 2];
    rope_table(inc, HD, 500000);
    s.inc = m.get<u64>(HD / 2);
    m.put(s.inc, inc, sizeof(inc));
}

struct HipEngine {
    Side hub;
    Side twin;
    tp::PeerChannel link;
    forge::hip_bridge::EmbedTable embed;
    int layers = kMaxLayers;
    int window = 2048;
    int ring = 2176;
    int pool_pages = 1040;
    int global_layers = 13;
    bool fp16_wire = true;
    double load_seconds = 0.0;
    u32 tries = 0;
    u64 pass_count = 0;
    float* d_embeddings = nullptr;
    float* d_logits = nullptr;
    float* d_taps = nullptr;
    std::vector<float> h_embeddings;
    uint32_t* cached_flag_host = nullptr;
    uint32_t* cached_flag_dev = nullptr;
    ForgeHipStats stats{};
    bool queued = false;
    u32 q_epoch = 0;
    u32 q_key = 0;
    u64 q_pass_idx = 0;
    int q_committed = 0;
    int q_active_rows = 0;
    int q_need_logits = 0;
    int q_direct = 0;
    int q_logits_mode = 0;
    int q_max_k = 0;
    int last_emb_rows = B;

    explicit HipEngine(const ForgeHipConfig& cfg)
        : layers(cfg.layers > 0 ? cfg.layers : kMaxLayers),
          window(cfg.window > 0 ? cfg.window : 2048),
          ring(cfg.ring > 0 ? cfg.ring : 2176),
          pool_pages(cfg.pool_pages > 0 ? cfg.pool_pages : (cfg.ctx + kPage - 1) / kPage + 16),
          fp16_wire(cfg.use_fp16_wire != 0),
          h_embeddings(size_t(B) * H, 0.0f) {
        if (!cfg.hub_pack || !cfg.twin_pack || !cfg.model_dir) {
            throw std::invalid_argument("hub_pack, twin_pack, and model_dir are required");
        }
        if (layers < 1 || layers > kMaxLayers) {
            throw std::invalid_argument("layers must be in [1, 52]");
        }
        if (ring < window || window < 1 || pool_pages < 1) {
            throw std::invalid_argument("invalid ring/window/pool_pages");
        }
        if (_access(cfg.hub_pack, 0) != 0) throw std::runtime_error(std::string("missing hub pack: ") + cfg.hub_pack);
        if (_access(cfg.twin_pack, 0) != 0) throw std::runtime_error(std::string("missing twin pack: ") + cfg.twin_pack);

        const double t0 = now_seconds();
        forge::bus::Card cards[2];
        select_cards_or_throw(cfg.bus_hub > 0 ? cfg.bus_hub : 3, cfg.bus_twin > 0 ? cfg.bus_twin : 6, cards);

        hub.hub = true;
        hub.f_rows = F_HUB;
        hub.head_rows = HEAD_HUB;
        hub.head_offset = 0;
        hub.mem.card = cards[0];
        twin.hub = false;
        twin.f_rows = F_TWIN;
        twin.head_rows = HEAD_TWIN;
        twin.head_offset = HEAD_HUB;
        twin.mem.card = cards[1];

        embed.load(cfg.model_dir);

        int hg = 0, tg = 0;
        load_side(hub, cfg.hub_pack, layers, ring, pool_pages, hg);
        load_side(twin, cfg.twin_pack, layers, ring, pool_pages, tg);
        global_layers = hg;
        if (hg != tg) throw std::logic_error("global layer count mismatch between hub and twin");

        d_embeddings = hub.d_emb;
        d_logits = hub.mem.get<float>((size_t)B * V_ALL);
        d_taps = hub.mem.get<float>((size_t)B * size_t(kNumTaps) * H);

        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize after load");
        }
        if (!link.open(cards[0].dev, cards[1].dev, WIRE_WORDS * 4)) {
            throw std::runtime_error("failed to open peer channel between hub and twin");
        }
        Side* sides[2] = {&hub, &twin};
        for (int i = 0; i < 2; ++i) {
            Side& s = *sides[i];
            s.mem.here();
            check_hip(hipStreamCreate(&s.run.stream), "hipStreamCreate");
            s.rx = link[i].rx;
            s.tx = link[i].tx.argument();
            s.rx_stop = link[i].rx_stop;
            s.tx_stop = link[i].tx_stop.argument();
            if (!link.keep(s.mem.card.dev, s.h_ledger, true)) throw std::runtime_error("the peer channel cannot keep another ledger");
        }
        load_seconds = now_seconds() - t0;
        std::fprintf(stderr, "hip_glimmer loaded %d layers in %.2f s (link=%s, wire=%s, hub_kv=%.1f MiB, twin_kv=%.1f MiB)\n",
                     layers, load_seconds, link.direct() ? "p2p" : "host", fp16_wire ? "fp16" : "fp32",
                     double(hub.mem.kv_bytes) / (1024.0 * 1024.0), double(twin.mem.kv_bytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    ~HipEngine() {
        for (Side* s : {&hub, &twin}) {
            if (s->run.stream && s->mem.card.dev >= 0) {
                (void)hipSetDevice(s->mem.card.dev);
                (void)hipStreamSynchronize(s->run.stream);
            }
        }
        link.close();
    }

    void update_page_tables(int num_global_layers, int num_global_pages, const uint32_t* const* pts, bool use_async) {
        if (num_global_pages <= 0) return;
        if (num_global_pages > pool_pages) throw std::out_of_range("num_global_pages exceeds allocated pool_pages");
        if (num_global_layers != global_layers) throw std::invalid_argument("global layer count mismatch in batch");
        for (Side* s : {&hub, &twin}) {
            bool set = false;
            for (int g = 0; g < global_layers; ++g) {
                auto& sh = s->pt_shadow[size_t(g)];
                const u32* src = pts[g];
                bool dirty = int(sh.size()) != num_global_pages;
                if (!dirty) {
                    if (std::memcmp(sh.data(), src, size_t(num_global_pages) * sizeof(u32)) != 0) dirty = true;
                }
                if (!dirty) continue;
                if (!set) {
                    s->mem.here();
                    set = true;
                }
                sh.assign(src, src + num_global_pages);
                if (use_async) {
                    check_hip(hipMemcpyAsync(s->d_page_tables[size_t(g)], sh.data(), size_t(num_global_pages) * sizeof(u32), hipMemcpyHostToDevice, s->run.stream), "hipMemcpyAsync pt");
                } else {
                    check_hip(hipMemcpy(s->d_page_tables[size_t(g)], sh.data(), size_t(num_global_pages) * sizeof(u32), hipMemcpyHostToDevice), "hipMemcpy pt");
                }
            }
        }
    }

    void attention_side(Side& s, int l, u32 tag, int committed_len, int active_rows, bool use_half) {
        const LayerWeights& w = s.layer[size_t(l)];
        const int* wslot = w.local ? s.d_write_local : s.d_write_global;
        const int cap = w.local ? ring : pool_pages * kPage;
        const u32* pt = w.local ? nullptr : s.d_page_tables[size_t(w.global_idx)];
        const u32* anc = s.d_anc;
        if (w.local) {
            s.go((B * (QH + 2) + 7) / 8, 256, heads_dyn<true>, s.raw, s.xa.scale, s.inc, s.d_row_pos, wslot, s.q, w.cur_kv, w.kv, active_rows);
            if (s.hub) {
                if (use_half) s.go(B, 512, attend_dyn<_Float16, false, true>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, s.own, nullptr, tag, committed_len, cap, window, active_rows);
                else s.go(B, 512, attend_dyn<float, false, true>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, s.own, nullptr, tag, committed_len, cap, window, active_rows);
            } else {
                if (use_half) s.go(B, 512, attend_dyn<_Float16, true, true>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, nullptr, s.tx + AT_ATT, tag, committed_len, cap, window, active_rows);
                else s.go(B, 512, attend_dyn<float, true, true>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, nullptr, s.tx + AT_ATT, tag, committed_len, cap, window, active_rows);
            }
        } else {
            s.go((B * (QH + 2) + 7) / 8, 256, heads_dyn<false>, s.raw, s.xa.scale, s.inc, s.d_row_pos, wslot, s.q, w.cur_kv, w.kv, active_rows);
            if (s.hub) {
                if (use_half) s.go(B, 512, attend_dyn<_Float16, false, false>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, s.own, nullptr, tag, committed_len, cap, window, active_rows);
                else s.go(B, 512, attend_dyn<float, false, false>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, s.own, nullptr, tag, committed_len, cap, window, active_rows);
            } else {
                if (use_half) s.go(B, 512, attend_dyn<_Float16, true, false>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, nullptr, s.tx + AT_ATT, tag, committed_len, cap, window, active_rows);
                else s.go(B, 512, attend_dyn<float, true, false>, s.q, w.kv, w.cur_kv, s.raw, s.xa.scale, s.d_row_pos, anc, pt, nullptr, s.tx + AT_ATT, tag, committed_len, cap, window, active_rows);
            }
        }
    }

    void launch_head_side(Side& s, int active_rows, int logits_mode, int want_k) {
        if (logits_mode == 1) {
            s.go(active_rows * 4, 256, k_head_argmax4, s.oh, s.xa.scale, s.head_rows, active_rows, s.head_offset, s.d_arg_ids, s.d_arg_vals);
        } else if (logits_mode == 2) {
            const int hwg = (s.head_rows + 511) / 512;
            s.go(active_rows * hwg, 32, k_head_gmax, s.oh, s.d_gm, s.head_rows, hwg);
            s.go(active_rows, 256, k_head_thr, s.d_gm, s.d_thr, s.d_tk_cnt, hwg, want_k);
            s.go(active_rows * hwg, 32, k_head_cand, s.oh, s.xa.scale, s.d_thr, s.d_tk_cnt, s.d_tk_ids, s.d_tk_vals, s.head_rows, hwg, s.head_offset);
            check_hip(hipMemcpyAsync(s.h_tk_cnt, s.d_tk_cnt, size_t(active_rows) * sizeof(int), hipMemcpyDeviceToHost, s.run.stream), "d2h tk_cnt");
            check_hip(hipMemcpyAsync(s.h_tk_ids, s.d_tk_ids, size_t(active_rows) * 1024u * sizeof(int), hipMemcpyDeviceToHost, s.run.stream), "d2h tk_ids");
            check_hip(hipMemcpyAsync(s.h_tk_vals, s.d_tk_vals, size_t(active_rows) * 1024u * sizeof(float), hipMemcpyDeviceToHost, s.run.stream), "d2h tk_vals");
        } else {
            if (s.hub) s.go(B * HEAD_HUB / 1024, 256, logits_out<HEAD_HUB, V_ALL>, s.oh, s.xa.scale, d_logits);
            else s.go((B * HEAD_TWIN + 1023) / 1024, 256, logits_out<HEAD_TWIN, V_ALL>, s.oh, s.xa.scale, d_logits + HEAD_HUB);
        }
    }

    template <class W> void run_pass(u32 epoch, int committed_len, int active_rows, bool need_logits, int logits_mode, int want_k) {
        Side& h = hub;
        Side& t = twin;
        h.mem.here();
        h.go(16, 256, copy4, d_embeddings, h.res, B * H);
        h.go(B, 256, layer::normalize<H, B, 0, false, true>, h.res, nullptr, nullptr, nullptr, h.layer[0].pre, nullptr, h.xa.x, h.xa.sums, h.xa.scale, 1e-5f);
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + u32(l);
            const LayerWeights& w = h.layer[size_t(l)];
            multiply<ROWS_A, H, SUMS_A, 1>(h, w.a, h.xa, h.raw, h.tx + AT_XA, tag);
            attention_side(h, l, tag, committed_len, active_rows, sizeof(W) == 2);
            h.go(B, 256, join<W>, h.own, h.rx + AT_ATT, h.rx_stop, h.tx_stop, h.ledger, epoch, tag, h.xo.x, h.xo.sums, h.xo.scale);
            multiply<H, 2 * HALF_A, 4, 1>(h, w.o, h.xo, h.oo);
            h.go(B, 256, layer::normalize<H, B, 4, true, true>, h.res, h.oo, h.xo.scale, w.post_attn, w.ffn, nullptr, h.xf.x, h.xf.sums, h.xf.scale, 1e-5f);
            multiply<2 * F_HUB, H, 2, 2>(h, w.f, h.xf, h.of, h.tx + AT_XF, tag);
            h.go(B, 512, swiglu<F_HUB, 1>, h.of, h.xf.scale, h.xd.x, h.xd.sums, h.xd.scale, h.tx + AT_TOP, h.rx + AT_TOP, h.rx_stop, h.tx_stop, h.ledger, epoch, tag);
            multiply<H, F_HUB, 6, 2>(h, w.d, h.xd, h.od);
            const float* next = l + 1 < layers ? h.layer[size_t(l + 1)].pre : (h.last_norm ? h.last_norm : w.pre);
            h.go(B, 256, take_down<6, W>, h.res, h.od, h.xd.scale, w.post_ffn, next, h.rx + AT_DOWN, h.rx_stop, h.tx_stop, h.ledger, epoch, tag, h.xa.x, h.xa.sums, h.xa.scale);
            for (int ti = 0; ti < kNumTaps; ++ti) {
                if (l == kTapLayers[ti]) {
                    h.go(B * 7, 256, capture_tap, h.res, d_taps, ti, active_rows);
                    break;
                }
            }
        }
        if (need_logits) {
            multiply<HEAD_HUB, H, 1, 1>(h, h.head, h.xa, h.oh, h.tx + AT_XA, epoch + u32(layers));
            launch_head_side(h, active_rows, logits_mode, want_k);
        }

        t.mem.here();
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + u32(l);
            const LayerWeights& v = t.layer[size_t(l)];
            t.go(B, 256, fetch, t.rx + AT_XA, t.rx_stop, t.tx_stop, t.ledger, epoch, tag, t.xa.x);
            multiply<ROWS_A, H, SUMS_A, 1>(t, v.a, t.xa, t.raw);
            attention_side(t, l, tag, committed_len, active_rows, sizeof(W) == 2);
            t.go(B, 256, fetch, t.rx + AT_XF, t.rx_stop, t.tx_stop, t.ledger, epoch, tag, t.xf.x);
            multiply<2 * F_TWIN, H, 2, 2>(t, v.f, t.xf, t.of);
            t.go(B, 512, swiglu<F_TWIN, 1>, t.of, t.xf.scale, t.xd.x, t.xd.sums, t.xd.scale, t.tx + AT_TOP, t.rx + AT_TOP, t.rx_stop, t.tx_stop, t.ledger, epoch, tag);
            multiply<H, F_TWIN, 4, 1>(t, v.d, t.xd, t.od);
            t.go(B, 256, give_down<4, W>, t.od, t.xd.scale, t.tx + AT_DOWN, tag);
        }
        if (need_logits) {
            t.go(B, 256, fetch, t.rx + AT_XA, t.rx_stop, t.tx_stop, t.ledger, epoch, epoch + u32(layers), t.xa.x);
            multiply<HEAD_TWIN, H, 1, 1>(t, t.head, t.xa, t.oh);
            launch_head_side(t, active_rows, logits_mode, want_k);
        }
    }

    void wait_streams(u32 epoch, u64 pass_idx, int committed_len, int active_rows, bool commit_direct, double from) {
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            for (;;) {
                const hipError_t e = hipStreamQuery(s->run.stream);
                if (e == hipSuccess) break;
                if (e != hipErrorNotReady) check_hip(e, "hipStreamQuery");
                if (now_seconds() - from > 20.0) throw std::runtime_error("HIP forward pass timed out after 20 s");
            }
        }
        const double ms = (now_seconds() - from) * 1000.0;
        std::string errs;
        for (Side* s : {&hub, &twin}) {
            const volatile u32* note = s->h_ledger;
            if (note[0] == epoch) {
                if (!errs.empty()) errs += "; ";
                errs += std::string(s->hub ? "hub" : "twin") +
                        " reason=" + std::to_string(note[1]) +
                        " layer=" + std::to_string(note[2] - epoch) +
                        " site=" + std::to_string(note[3]);
            }
        }
        if (!errs.empty()) {
            throw std::runtime_error("peer hand-off lost (" + errs +
                                     ") pass=" + std::to_string(pass_idx) +
                                     " epoch=" + std::to_string(epoch) +
                                     " committed=" + std::to_string(committed_len) +
                                     " rows=" + std::to_string(active_rows) +
                                     " direct=" + std::to_string(commit_direct ? 1 : 0) +
                                     " ms=" + std::to_string(ms));
        }
        if (pass_idx < 3 || ms > 200.0) {
            std::fprintf(stderr, "hip_glimmer pass=%llu committed=%d rows=%d direct=%d ms=%.2f\n",
                         static_cast<unsigned long long>(pass_idx), committed_len, active_rows, commit_direct ? 1 : 0, ms);
            std::fflush(stderr);
        }
    }

    void write_batch_inputs(const ForgeHipBatch& batch) {
        const double te0 = now_seconds();
        for (int r = 0; r < batch.active_rows; ++r) {
            embed.embed_row(batch.row_tokens[r], hub.h_emb + size_t(r) * H);
        }
        if (batch.active_rows < last_emb_rows) {
            std::memset(hub.h_emb + size_t(batch.active_rows) * H, 0, size_t(B - batch.active_rows) * H * sizeof(float));
        }
        last_emb_rows = batch.active_rows;

        int pos[B] = {};
        u32 anc[B] = {};
        int wl[B] = {};
        int wg[B] = {};
        for (int r = 0; r < B; ++r) {
            if (r < batch.active_rows) {
                pos[r] = batch.row_pos[r];
                anc[r] = batch.anc[r];
                wl[r] = batch.commit_direct ? batch.write_slots_local[r] : -1;
                wg[r] = batch.commit_direct ? batch.write_slots_global[r] : -1;
            } else {
                wl[r] = -1;
                wg[r] = -1;
            }
        }
        for (Side* s : {&hub, &twin}) {
            std::memcpy(s->h_meta, pos, sizeof(pos));
            std::memcpy(s->h_meta + 16, anc, sizeof(anc));
            std::memcpy(s->h_meta + 32, wl, sizeof(wl));
            std::memcpy(s->h_meta + 48, wg, sizeof(wg));
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        stats.embed_ms += (now_seconds() - te0) * 1000.0;
    }

    void collect_topk(int active_rows, int logits_mode, int max_k, ForgeHipTopKRow* out_topk) {
        const double tl0 = now_seconds();
        const int want_k = std::clamp(max_k, 1, 256);
        for (int r = 0; r < active_rows; ++r) {
            ForgeHipTopKRow& row = out_topk[r];
            if (logits_mode == 1) {
                int best_id = 0x7fffffff;
                float best_v = -3.4e38f;
                for (Side* s : {&hub, &twin}) {
                    for (int ch = 0; ch < 4; ++ch) {
                        const int id = s->h_arg_ids[r * 4 + ch];
                        const float v = s->h_arg_vals[r * 4 + ch];
                        if (v > best_v || (v == best_v && id < best_id)) {
                            best_v = v;
                            best_id = id;
                        }
                    }
                }
                row.count = 1;
                row.overflow = 0;
                row.ids[0] = best_id;
                row.logits[0] = best_v;
            } else {
                bool ovf = false;
                struct Pair {
                    float v;
                    int id;
                };
                Pair buf[2048];
                int n = 0;
                for (Side* s : {&hub, &twin}) {
                    const int c = s->h_tk_cnt[r];
                    if (c > 1024) {
                        ovf = true;
                        break;
                    }
                    const int* ids = s->h_tk_ids + r * 1024;
                    const float* vals = s->h_tk_vals + r * 1024;
                    for (int i = 0; i < c; ++i) buf[n++] = {vals[i], ids[i]};
                }
                if (ovf || n == 0) {
                    row.count = 0;
                    row.overflow = 1;
                    ++stats.topk_fallbacks;
                    continue;
                }
                const int take = std::min(n, want_k);
                std::partial_sort(buf, buf + take, buf + n, [](const Pair& a, const Pair& b) {
                    return a.v > b.v || (a.v == b.v && a.id < b.id);
                });
                row.count = take;
                row.overflow = 0;
                for (int i = 0; i < take; ++i) {
                    row.ids[i] = buf[i].id;
                    row.logits[i] = buf[i].v;
                }
            }
        }
        stats.logits_ms += (now_seconds() - tl0) * 1000.0;
    }

    void queue_ahead(int committed_len, int active_rows, int need_logits, int commit_direct,
                     int num_global_layers, int num_global_pages, const uint32_t* const* pts, int max_k) {
        if (queued) return;
        if (active_rows < 1 || active_rows > B) throw std::invalid_argument("active_rows must be in [1, 16]");
        if (need_logits && !hub.head.codes) throw std::logic_error("lm_head not loaded for layers < 52");
        const double tl0 = now_seconds();
        update_page_tables(num_global_layers, num_global_pages, pts, true);
        const u32 epoch = link.reserve(u32(layers + 1));
        if (!epoch) throw std::runtime_error("no peer tags left");
        const u32 key = ++tries;
        const u64 pass_idx = pass_count++;
        const int logits_mode = !need_logits ? 0 : (max_k == 1 ? 1 : (max_k >= 2 && max_k <= 256 ? 2 : 0));
        const int want_k = std::clamp(max_k, 1, 256);

        hub.run.status = hipSuccess;
        twin.run.status = hipSuccess;
        hub.mem.here();
        hub.go(1, 32, forge::pair::gate, hub.flag, key);
        twin.mem.here();
        twin.go(1, 32, forge::pair::gate, twin.flag, key);
        if (fp16_wire) run_pass<_Float16>(epoch, committed_len, active_rows, need_logits != 0, logits_mode, want_k);
        else run_pass<float>(epoch, committed_len, active_rows, need_logits != 0, logits_mode, want_k);
        for (Side* s : {&hub, &twin}) {
            check_hip(s->run.status, "queue_ahead launch");
            s->mem.here();
            (void)hipStreamQuery(s->run.stream);
        }
        queued = true;
        q_epoch = epoch;
        q_key = key;
        q_pass_idx = pass_idx;
        q_committed = committed_len;
        q_active_rows = active_rows;
        q_need_logits = need_logits;
        q_direct = commit_direct;
        q_logits_mode = logits_mode;
        q_max_k = max_k;
        ++stats.queue_aheads;
        stats.launch_ms += (now_seconds() - tl0) * 1000.0;
    }

    void fire_topk(const ForgeHipBatch& batch, ForgeHipTopKRow* out_topk, int max_k) {
        if (!queued || q_committed != batch.committed_len || q_active_rows != batch.active_rows ||
            q_need_logits != batch.need_logits || q_direct != batch.commit_direct || q_max_k != max_k) {
            throw std::logic_error("fire_topk called with mismatched queue_ahead batch");
        }
        queued = false;
        write_batch_inputs(batch);
        const double from = now_seconds();
        *hub.h_flag = q_key;
        *twin.h_flag = q_key;
#ifdef _WIN32
        _mm_sfence();
#endif
        wait_streams(q_epoch, q_pass_idx, q_committed, q_active_rows, q_direct != 0, from);
        stats.gpu_wait_ms += (now_seconds() - from) * 1000.0;
        ++stats.forwards;
        if (batch.need_logits && out_topk) {
            collect_topk(batch.active_rows, q_logits_mode, max_k, out_topk);
        }
    }

    void forward_impl(const ForgeHipBatch& batch, float* out_logits, ForgeHipTopKRow* out_topk, int max_k, float* out_taps) {
        if (batch.active_rows < 1 || batch.active_rows > B) {
            throw std::invalid_argument("active_rows must be in [1, 16]");
        }
        if (batch.need_logits && !hub.head.codes) {
            throw std::logic_error("lm_head not loaded for layers < 52");
        }
        const int logits_mode = (!batch.need_logits || !out_topk) ? 0 : (max_k == 1 ? 1 : (max_k >= 2 && max_k <= 256 ? 2 : 0));
        const int want_k = std::clamp(max_k, 1, 256);

        const double tl0 = now_seconds();
        write_batch_inputs(batch);
        update_page_tables(batch.num_global_layers, batch.num_global_pages, batch.global_page_tables, true);

        const u32 epoch = link.reserve(u32(layers + 1));
        if (!epoch) throw std::runtime_error("no peer tags left");
        const u32 key = ++tries;
        const u64 pass_idx = pass_count++;

        hub.run.status = hipSuccess;
        twin.run.status = hipSuccess;
        hub.mem.here();
        hub.go(1, 32, forge::pair::gate, hub.flag, key);
        twin.mem.here();
        twin.go(1, 32, forge::pair::gate, twin.flag, key);

        if (fp16_wire) run_pass<_Float16>(epoch, batch.committed_len, batch.active_rows, batch.need_logits != 0, logits_mode, want_k);
        else run_pass<float>(epoch, batch.committed_len, batch.active_rows, batch.need_logits != 0, logits_mode, want_k);

        for (Side* s : {&hub, &twin}) {
            check_hip(s->run.status, "kernel launch");
            s->mem.here();
            (void)hipStreamQuery(s->run.stream);
        }
        stats.launch_ms += (now_seconds() - tl0) * 1000.0;
        const double from = now_seconds();
        *hub.h_flag = key;
        *twin.h_flag = key;
#ifdef _WIN32
        _mm_sfence();
#endif

        wait_streams(epoch, pass_idx, batch.committed_len, batch.active_rows, batch.commit_direct != 0, from);
        stats.gpu_wait_ms += (now_seconds() - from) * 1000.0;
        ++stats.forwards;

        if (batch.need_logits) {
            if (out_topk && logits_mode != 0) {
                collect_topk(batch.active_rows, logits_mode, max_k, out_topk);
            } else if (out_logits) {
                const double tlg = now_seconds();
                hub.mem.take(out_logits, d_logits, size_t(batch.active_rows) * V_ALL * sizeof(float));
                stats.logits_ms += (now_seconds() - tlg) * 1000.0;
            }
        }
        if (out_taps) {
            const double tt = now_seconds();
            hub.mem.take(out_taps, d_taps, size_t(batch.active_rows) * size_t(kNumTaps) * H * sizeof(float));
            stats.tap_ms += (now_seconds() - tt) * 1000.0;
        }
    }

    void forward(const ForgeHipBatch& batch, float* out_logits, float* out_taps = nullptr) {
        forward_impl(batch, out_logits, nullptr, 0, out_taps);
    }

    void forward_topk(const ForgeHipBatch& batch, ForgeHipTopKRow* out_topk, int max_k, float* out_taps = nullptr) {
        forward_impl(batch, nullptr, out_topk, max_k, out_taps);
    }

    void push_taps(const int32_t* rows, int32_t count, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq) {
        if (count <= 0) return;
        if (count > B) throw std::invalid_argument("push_taps count exceeds B=16");
        const double tt0 = now_seconds();
        for (int i = 0; i < count; ++i) {
            const int r = rows[i];
            if (r < 0 || r >= B) throw std::out_of_range("tap row out of bounds");
            hub.h_meta[320 + i] = r;
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        constexpr int kFeat4 = kNumTaps * H / 4;
        hub.mem.here();
        if (cached_flag_host != dst_flag_dev) {
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, dst_flag_dev, 0) == hipSuccess && dp) {
                cached_flag_dev = static_cast<uint32_t*>(dp);
            } else {
                cached_flag_dev = dst_flag_dev;
            }
            cached_flag_host = dst_flag_dev;
        }
        hub.run.status = hipSuccess;
        hub.go((count * kFeat4 + 255) / 256, 256, k_tap_gather_peer, d_taps, hub.d_meta, count, dst_ctx_feats);
        hub.go(1, 32, k_signal_flag, cached_flag_dev, seq);
        check_hip(hub.run.status, "push_taps launch");
        (void)hipStreamQuery(hub.run.stream);
        ++stats.tap_pushes;
        stats.tap_ms += (now_seconds() - tt0) * 1000.0;
    }

    void read_taps(const int32_t* rows, int32_t count, float* out_taps) {
        if (count <= 0) return;
        if (!rows || !out_taps) throw std::invalid_argument("null args in read_taps");
        const double tt0 = now_seconds();
        constexpr size_t kFeat = size_t(kNumTaps) * size_t(H);
        for (int32_t i = 0; i < count; ++i) {
            const int32_t r = rows[i];
            if (r < 0 || r >= B) throw std::out_of_range("tap row out of bounds");
            hub.mem.take(out_taps + size_t(i) * kFeat, d_taps + size_t(r) * kFeat, kFeat * sizeof(float));
        }
        stats.tap_ms += (now_seconds() - tt0) * 1000.0;
    }

    void embed_raw(int32_t token_id, float* out_hidden) const {
        if (!out_hidden) throw std::invalid_argument("null out_hidden in embed_raw");
        embed.embed_row_raw(token_id, out_hidden);
    }

    void commit(const ForgeHipCommit& c) {
        if (c.count <= 0) return;
        if (c.count > B) throw std::invalid_argument("commit count exceeds batch size B=16");
        if (c.num_global_layers != global_layers) throw std::invalid_argument("commit global layer mismatch");
        const double tc0 = now_seconds();
        for (Side* s : {&hub, &twin}) {
            std::memcpy(s->h_meta + 64, c.src_rows, size_t(c.count) * sizeof(int));
            std::memcpy(s->h_meta + 80, c.dst_slots_local, size_t(c.count) * sizeof(int));
            for (int g = 0; g < global_layers; ++g) {
                std::memcpy(s->h_meta + 96 + g * 16, c.dst_slots_global[g], size_t(c.count) * sizeof(int));
            }
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            s->run.status = hipSuccess;
            s->go(layers * c.count, 256, commit_kv_all, s->d_cur_kv_ptrs, s->d_kv_pool_ptrs, s->d_layer_gidx, s->d_meta, layers, c.count);
            check_hip(s->run.status, "commit_kv_all launch");
            (void)hipStreamQuery(s->run.stream);
        }
        ++stats.commits;
        stats.commit_ms += (now_seconds() - tc0) * 1000.0;
    }
};

#endif

}

#ifndef FORGE_LANES

namespace {
void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}
}

extern "C" FORGE_HIP_API int forge_hip_create(const ForgeHipConfig* cfg, void** out_handle, char* err_buf, size_t err_cap) {
    if (!cfg || !out_handle) {
        write_err(err_buf, err_cap, "null arguments to forge_hip_create");
        return 1;
    }
    *out_handle = nullptr;
    try {
        *out_handle = new forge::hip_engine::HipEngine(*cfg);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API void forge_hip_destroy(void* handle) {
    delete static_cast<forge::hip_engine::HipEngine*>(handle);
}

extern "C" FORGE_HIP_API int forge_hip_forward(void* handle, const ForgeHipBatch* batch, float* out_logits, char* err_buf, size_t err_cap) {
    if (!handle || !batch) {
        write_err(err_buf, err_cap, "null arguments to forge_hip_forward");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->forward(*batch, out_logits, nullptr);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_forward_taps(void* handle, const ForgeHipBatch* batch, float* out_logits, float* out_taps, char* err_buf, size_t err_cap) {
    if (!handle || !batch) {
        write_err(err_buf, err_cap, "null arguments to forge_hip_forward_taps");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->forward(*batch, out_logits, out_taps);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_forward_topk(void* handle, const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk, int32_t max_k, float* out_taps, char* err_buf, size_t err_cap) {
    if (!handle || !batch) {
        write_err(err_buf, err_cap, "null arguments to forge_hip_forward_topk");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->forward_topk(*batch, out_topk, max_k, out_taps);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_queue_ahead(void* handle, int32_t committed_len, int32_t active_rows, int32_t need_logits, int32_t commit_direct, int32_t num_global_layers, int32_t num_global_pages, const uint32_t* const* global_page_tables, int32_t max_k, char* err_buf, size_t err_cap) {
    if (!handle) {
        write_err(err_buf, err_cap, "null handle in forge_hip_queue_ahead");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->queue_ahead(
            committed_len, active_rows, need_logits, commit_direct, num_global_layers, num_global_pages, global_page_tables, max_k);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_fire_topk(void* handle, const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk, int32_t max_k, char* err_buf, size_t err_cap) {
    if (!handle || !batch) {
        write_err(err_buf, err_cap, "null arguments in forge_hip_fire_topk");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->fire_topk(*batch, out_topk, max_k);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_push_taps(void* handle, const int32_t* rows, int32_t count, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq, char* err_buf, size_t err_cap) {
    if (!handle || (!rows && count > 0) || !dst_ctx_feats || !dst_flag_dev) {
        write_err(err_buf, err_cap, "null arguments in forge_hip_push_taps");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->push_taps(rows, count, dst_ctx_feats, dst_flag_dev, seq);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_get_streams(void* handle, void** out_hub_stream, void** out_twin_stream, int32_t* out_direct_p2p) {
    if (!handle) return 1;
    const auto* e = static_cast<const forge::hip_engine::HipEngine*>(handle);
    if (out_hub_stream) *out_hub_stream = e->hub.run.stream;
    if (out_twin_stream) *out_twin_stream = e->twin.run.stream;
    if (out_direct_p2p) *out_direct_p2p = e->link.direct() ? 1 : 0;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_stats(void* handle, ForgeHipStats* stats) {
    if (!handle || !stats) return 1;
    const auto* e = static_cast<const forge::hip_engine::HipEngine*>(handle);
    *stats = e->stats;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_read_taps(void* handle, const int32_t* rows, int32_t count, float* out_taps, char* err_buf, size_t err_cap) {
    if (!handle) {
        write_err(err_buf, err_cap, "null handle in forge_hip_read_taps");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->read_taps(rows, count, out_taps);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_embed_raw(void* handle, int32_t token_id, float* out_hidden, char* err_buf, size_t err_cap) {
    if (!handle || !out_hidden) {
        write_err(err_buf, err_cap, "null arguments to forge_hip_embed_raw");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->embed_raw(token_id, out_hidden);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_commit_kv(void* handle, const ForgeHipCommit* commit, char* err_buf, size_t err_cap) {
    if (!handle || !commit) {
        write_err(err_buf, err_cap, "null arguments to forge_hip_commit_kv");
        return 1;
    }
    try {
        static_cast<forge::hip_engine::HipEngine*>(handle)->commit(*commit);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 2;
    }
}

extern "C" FORGE_HIP_API int forge_hip_info(void* handle, ForgeHipInfo* info) {
    if (!handle || !info) return 1;
    const auto* e = static_cast<const forge::hip_engine::HipEngine*>(handle);
    info->layers = e->layers;
    info->vocab = forge::hip_engine::V_ALL;
    info->kv_heads = 2;
    info->head_dim = forge::pair::HD;
    info->rows = forge::pair::B;
    info->direct_p2p = e->link.direct() ? 1 : 0;
    info->fp16_wire = e->fp16_wire ? 1 : 0;
    info->hub_kv_bytes = e->hub.mem.kv_bytes;
    info->twin_kv_bytes = e->twin.mem.kv_bytes;
    info->load_seconds = e->load_seconds;
    return 0;
}

#endif
