#pragma once
#include "mistral_parts.cuh"

namespace forge::mistral::ops {

constexpr int kMostRows = 16;

template <int OFF>
FORGE_FI void argmax_reduce_step(float& bv, int& bi) {
    const float ov = xlanef<OFF>(bv);
    const int oi = xlane<OFF>(bi);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__global__ void __launch_bounds__(256)
k_commit_gdp_all_m5(const unsigned long long* stageH_ptrs_, const unsigned long long* stageS_ptrs_, const unsigned long long* liveH_ptrs_, const unsigned long long* liveS_ptrs_, int gdp_layers, int src_row, int h_elems, int s_elems) {
    const int g = rfl((int) blockIdx.x) / 32;
    const int part = rfl((int) blockIdx.x) % 32;
    if (g >= rfl(gdp_layers)) return;
    const int r = rfl(src_row), he = rfl(h_elems), se = rfl(s_elems);
    if (r < 0 || r >= kMostRows) return;
    const Gptr<const float> srcH = (Gptr<const float>)(uintptr_t)((Gptr<const unsigned long long>)stageH_ptrs_)[g] + (size_t)r * (size_t)he;
    const Gptr<const float> srcS = (Gptr<const float>)(uintptr_t)((Gptr<const unsigned long long>)stageS_ptrs_)[g] + (size_t)r * (size_t)se;
    const Gptr<float> dstH = (Gptr<float>)(uintptr_t)((Gptr<const unsigned long long>)liveH_ptrs_)[g];
    const Gptr<float> dstS = (Gptr<float>)(uintptr_t)((Gptr<const unsigned long long>)liveS_ptrs_)[g];
    const int base = part * 256 + (int) threadIdx.x;
    if (((he | se) & 3) == 0) {
        const int he4 = he >> 2, se4 = se >> 2;
        for (int idx = base; idx < he4; idx += 8192) ((Gptr<f32x4>)dstH)[idx] = ((Gptr<const f32x4>)srcH)[idx];
        for (int idx = base; idx < se4; idx += 8192) ((Gptr<f32x4>)dstS)[idx] = ((Gptr<const f32x4>)srcS)[idx];
    } else {
        for (int idx = base; idx < he; idx += 8192) dstH[idx] = srcH[idx];
        for (int idx = base; idx < se; idx += 8192) dstS[idx] = srcS[idx];
    }
}

FORGE_JOB void commit_dsa_all_job(const Spot& spot, const unsigned long long* curK_ptrs_, const unsigned long long* curV_ptrs_, const unsigned long long* curIK_ptrs_, const unsigned long long* poolK_ptrs_, const unsigned long long* poolV_ptrs_, const unsigned long long* poolIK_ptrs_, const int* meta_, int dsa_layers, int count) {
    const int nc = rfl(count);
    const int g = rfl(spot.job) / nc;
    const int i = rfl(spot.job) % nc;
    if (g >= rfl(dsa_layers)) return;
    const Gptr<const int> meta = uni_g(meta_);
    const int src = meta[64 + i];
    const int dst = meta[96 + g * 16 + i];
    if (src < 0 || src >= kMostRows || dst < 0) return;
    const Gptr<const u32> curK = (Gptr<const u32>)(uintptr_t)((Gptr<const unsigned long long>)curK_ptrs_)[g];
    const Gptr<const u32> curV = (Gptr<const u32>)(uintptr_t)((Gptr<const unsigned long long>)curV_ptrs_)[g];
    const Gptr<const u32> curIK = (Gptr<const u32>)(uintptr_t)((Gptr<const unsigned long long>)curIK_ptrs_)[g];
    const Gptr<u32> poolK = (Gptr<u32>)(uintptr_t)((Gptr<const unsigned long long>)poolK_ptrs_)[g];
    const Gptr<u32> poolV = (Gptr<u32>)(uintptr_t)((Gptr<const unsigned long long>)poolV_ptrs_)[g];
    const Gptr<u32> poolIK = (Gptr<u32>)(uintptr_t)((Gptr<const unsigned long long>)poolIK_ptrs_)[g];
    const int tid = spot.tid;
    if (tid < kKRow) {
        poolK[(size_t)dst * kKRow + (size_t)tid] = curK[(size_t)src * kKRow + (size_t)tid];
        poolV[(size_t)dst * kKRow + (size_t)tid] = curV[(size_t)src * kKRow + (size_t)tid];
    }
#if FORGE_M5_KV8
    if (tid < 8) {
        const size_t page = (size_t) dst >> 6, key = (size_t) dst & 63u;
        ((Gptr<forge::u32x4>) (poolIK + page * kIKPage))[tid * 64 + key] = ((Gptr<const forge::u32x4>) (curIK + (size_t) src * kIKRow))[tid];
    }
    if (tid == 0) {
        const size_t page = (size_t) dst >> 6, key = (size_t) dst & 63u;
        poolIK[page * kIKPage + 2048u + key] = curIK[(size_t) src * kIKRow + 32];
    }
#else
    if (tid < kIKRow) {
        poolIK[(size_t)dst * kIKRow + (size_t)tid] = curIK[(size_t)src * kIKRow + (size_t)tid];
    }
#endif
}

__global__ void __launch_bounds__(256)
k_commit_dsa_all_m5(const unsigned long long* curK_ptrs_, const unsigned long long* curV_ptrs_, const unsigned long long* curIK_ptrs_, const unsigned long long* poolK_ptrs_, const unsigned long long* poolV_ptrs_, const unsigned long long* poolIK_ptrs_, const int* meta_, int dsa_layers, int count) {
    commit_dsa_all_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, curK_ptrs_, curV_ptrs_, curIK_ptrs_, poolK_ptrs_, poolV_ptrs_, poolIK_ptrs_, meta_, dsa_layers, count);
}

FORGE_JOB void m5_head_argmax4_job(const Spot& spot, const float* oh_, int rows, int active_rows, int id_offset, int* out_ids_, float* out_vals_) {
    LdsReal* const sv = (LdsReal*) spot.lds;
    LdsWord* const si = spot.lds + 8;
    const int b = rfl((int)((u32) spot.job / 4u));
    const int ch = rfl((int)((u32) spot.job % 4u));
    if (b >= rfl(active_rows)) return;
    const int rows4 = rfl(rows) / 4;
    const int chunk4 = (rows4 + 3) / 4;
    const int c0 = ch * chunk4;
    const int c1 = forge::ops::imin(rows4, c0 + chunk4);
    const Gptr<const f32x4> row = (Gptr<const f32x4>)uni_g(oh_) + (size_t)b * (size_t)rows4;
    const Gptr<int> out_ids = uni_g(out_ids_);
    const Gptr<float> out_vals = uni_g(out_vals_);
    const int id_off = rfl(id_offset);
    float bv = -__builtin_inff();
    int bi = 0x7fffffff;
    for (int j = c0 + spot.tid; j < c1; j += 256) {
        const f32x4 v = row[j];
        const int base = j * 4;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
        if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
        if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
    }
    const int lane = lane_id();
    const int w = (int)((u32) spot.tid >> 5);
    argmax_reduce_step<16>(bv, bi);
    argmax_reduce_step<8>(bv, bi);
    argmax_reduce_step<4>(bv, bi);
    argmax_reduce_step<2>(bv, bi);
    argmax_reduce_step<1>(bv, bi);
    if (lane == 0) {
        sv[w] = bv;
        si[w] = (u32) bi;
    }
    lds_barrier();
    if (w == 0) {
        bv = lane < 8 ? sv[lane] : -__builtin_inff();
        bi = lane < 8 ? (int) si[lane] : 0x7fffffff;
        argmax_reduce_step<4>(bv, bi);
        argmax_reduce_step<2>(bv, bi);
        argmax_reduce_step<1>(bv, bi);
        if (lane == 0) {
            out_ids[b * 4 + ch] = bi + id_off;
            out_vals[b * 4 + ch] = bv;
        }
    }
}

__global__ void __launch_bounds__(256)
k_m5_head_argmax4(const float* oh_, int rows, int active_rows, int id_offset, int* out_ids_, float* out_vals_) {
    __shared__ u32 lds[16];
    m5_head_argmax4_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, oh_, rows, active_rows, id_offset, out_ids_, out_vals_);
}

FORGE_JOB void m5_head_gmax_job(const Spot& spot, const float* oh_, float* gm_, int rows, int hwg) {
    const int hw = rfl(hwg), nr = rfl(rows);
    const int b = rfl((int)((u32) spot.job / (u32)hw));
    const int wg = rfl((int)((u32) spot.job % (u32)hw));
    const int ln = lane_id();
    const Gptr<const float> oh = uni_g(oh_) + (size_t)b * (size_t)nr;
    const Gptr<float> gm = uni_g(gm_);
    float m = -__builtin_inff();
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r < nr) m = fmaxf(m, oh[r]);
    }
    m = wmax32(m);
    if (ln == 0) gm[(size_t)b * 512u + (size_t)wg] = m;
}

__global__ void __launch_bounds__(32)
k_m5_head_gmax(const float* oh_, float* gm_, int rows, int hwg) {
    m5_head_gmax_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, oh_, gm_, rows, hwg);
}

FORGE_JOB void m5_head_cand_job(const Spot& spot, const float* oh_, const float* thr_, int* cnt_, int* ids_, float* vals_, int rows, int hwg, int id_offset) {
    const int hw = rfl(hwg), nr = rfl(rows), off = rfl(id_offset);
    const int b = rfl((int)((u32) spot.job / (u32)hw));
    const int wg = rfl((int)((u32) spot.job % (u32)hw));
    const int ln = lane_id();
    const float th = uni_g(thr_)[b];
    const Gptr<const float> oh = uni_g(oh_) + (size_t)b * (size_t)nr;
    const Gptr<int> ids = uni_g(ids_);
    const Gptr<float> vals = uni_g(vals_);
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r >= nr) break;
        const float raw_v = oh[r];
        if (raw_v >= th) {
            const int n = atomicAdd(&cnt_[b], 1);
            if (n < 1024) {
                ids[(size_t)b * 1024u + (size_t)n] = r + off;
                vals[(size_t)b * 1024u + (size_t)n] = raw_v;
            }
        }
    }
}

__global__ void __launch_bounds__(32)
k_m5_head_cand(const float* oh_, const float* thr_, int* cnt_, int* ids_, float* vals_, int rows, int hwg, int id_offset) {
    m5_head_cand_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, oh_, thr_, cnt_, ids_, vals_, rows, hwg, id_offset);
}

}
