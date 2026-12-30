#pragma once
namespace forge::qwen4::whole::search {
using strata::kernels::side::Q81;
using u32 = uint32_t;
constexpr int CAP = 5120, NS = 2048, QL = 64, RC = 128, STEP = 32, DIMS = 512, TURN = 32;
struct Work {
    u32 claim[16];
    u32 cnt[8];
    float thr[8];
    float sc[8][32], off[8][32];
    int8_t x[8][DIMS];
    float est[8][NS];
    u32 list[8][CAP];
    float ex[8][CAP];
};
#define S_DPP(val, c) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, val), c, 0xf, 0xf, false))
__device__ __forceinline__ float x16(float v) { return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false)); }
__device__ __forceinline__ float wsum(float v) { v += S_DPP(v, 0x161); v += S_DPP(v, 0x162); v += S_DPP(v, 0x164); v += S_DPP(v, 0x168); return v + x16(v); }
__device__ __forceinline__ float wmax(float v) { v = fmaxf(v, S_DPP(v, 0x161)); v = fmaxf(v, S_DPP(v, 0x162)); v = fmaxf(v, S_DPP(v, 0x164)); v = fmaxf(v, S_DPP(v, 0x168)); return fmaxf(v, x16(v)); }
__device__ __forceinline__ int dot4(int w, int a, int acc) { return __builtin_amdgcn_sdot4(w, a, acc, false); }
__device__ __forceinline__ u32 first(u32 v) { return (u32) __builtin_amdgcn_readfirstlane((int) v); }
constexpr float INF = __builtin_inff();
template <int D> __device__ __forceinline__ void half(float* p, int lane) {
    const bool b = (lane & D) != 0;
#pragma unroll
    for (int j = 0; j < D; ++j) {
        const float keep = b ? p[j + D] : p[j], send = b ? p[j] : p[j + D];
        if constexpr (D == 16) p[j] = keep + x16(send);
        else p[j] = keep + S_DPP(send, 0x160 | D);
    }
}
__device__ __forceinline__ void turn_body(const float* mixed, const _Float16* turn, Work* w, int T) {
    const int t = (int) blockIdx.x >> 2, part = blockIdx.x & 3, i = threadIdx.x, lane = i & 31, wave = i >> 5, block = part * 8 + wave;
    if (!i && !part) {
        w->cnt[t] = 0;
        if (!t) w->claim[0] = 0;
    }
    if (t >= T) return;
    float4 x[16];
    const float4* from = reinterpret_cast<const float4*>(mixed + (size_t) t * 2048 + lane * 64);
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = from[j];
    float v[16];
    const uint4* rows = reinterpret_cast<const uint4*>(turn + (size_t) (part * 128 + wave * 16) * 2048 + lane * 64);
#pragma unroll 4
    for (int o = 0; o < 16; ++o) {
        float s = 0.f;
        uint4 r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = rows[o * 256 + j];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 h[4] = {r[j].x, r[j].y, r[j].z, r[j].w};
            const float f[8] = {x[2 * j].x, x[2 * j].y, x[2 * j].z, x[2 * j].w, x[2 * j + 1].x, x[2 * j + 1].y, x[2 * j + 1].z, x[2 * j + 1].w};
#pragma unroll
            for (int k = 0; k < 8; ++k) s = fmaf((float) __builtin_bit_cast(_Float16, (uint16_t) (h[k >> 1] >> (16 * (k & 1)))), f[k], s);
        }
        v[o] = s;
    }
    half<8>(v, lane); half<4>(v, lane); half<2>(v, lane); half<1>(v, lane);
    const float y = v[0] + x16(v[0]), top = wmax(fabsf(y)), s = top > 0.f ? top / 127.f : 0.f, inv = top > 0.f ? 127.f / top : 0.f;
    const int a = (int) rintf(y * inv);
    const float o = wsum(lane < 16 ? -3.f * s * (float) a : 0.f);
    if (lane < 16) w->x[t][block * 16 + lane] = (int8_t) a;
    if (!lane) {
        w->sc[t][block] = 2.f * s;
        w->off[t][block] = o;
    }
}
template <int TT> struct Xr { int x[TT][4]; float s[TT], off; };
template <int TT> __device__ __forceinline__ void loadx(const Work* w, int lane, Xr<TT>& o) {
    o.off = 0.f;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const uint4 a = reinterpret_cast<const uint4*>(w->x[t])[lane];
        o.x[t][0] = (int) a.x; o.x[t][1] = (int) a.y; o.x[t][2] = (int) a.z; o.x[t][3] = (int) a.w;
        o.s[t] = w->sc[t][lane];
        const float all = wsum(w->off[t][lane]);
        o.off = lane % TT == t ? all : o.off;
    }
}
template <int TT> struct Rows { uint4 d[STEP / 4]; float a[TT]; };
template <int TT> __device__ __forceinline__ void loadr(const uint8_t* plane, const float* rs, int row, int lane, Rows<TT>& o) {
    const uint4* p = reinterpret_cast<const uint4*>(plane + (size_t) row * TURN * 4) + lane;
#pragma unroll
    for (int g = 0; g < STEP / 4; ++g) o.d[g] = p[32 * g];
#pragma unroll
    for (int j = 0; j < TT; ++j) o.a[j] = rs[row + (32 / TT) * j + lane / TT];
}
template <int TT> __device__ __forceinline__ float batch(const Rows<TT>& D, int j, const Xr<TT>& X, int lane) {
    constexpr int R = 32 / TT;
    float p[32];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint4 q = D.d[j * (R / 4) + (r >> 2)];
        const u32 c = (r & 3) == 0 ? q.x : (r & 3) == 1 ? q.y : (r & 3) == 2 ? q.z : q.w;
        int acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int z = (int) ((c >> (2 * k)) & 0x03030303u);
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[t] = dot4(z, X.x[t][k], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) p[r * TT + t] = (float) acc[t] * X.s[t];
    }
    half<16>(p, lane); half<8>(p, lane); half<4>(p, lane); half<2>(p, lane); half<1>(p, lane);
    return (p[0] + X.off) * D.a[j];
}
template <int TT> __device__ __forceinline__ void sample_body(const uint8_t* plane, const float* rs, Work* w, int rows) {
    constexpr int R = 32 / TT;
    const int lane = threadIdx.x & 31, g = blockIdx.x * 8 + (threadIdx.x >> 5);
    Xr<TT> X;
    loadx<TT>(w, lane, X);
    const int gap = rows / NS * 4;
    const uint4* p = reinterpret_cast<const uint4*>(plane) + lane;
    Rows<TT> D;
#pragma unroll
    for (int k = 0; k < STEP / 4; ++k) D.d[k] = p[(size_t) ((g * (STEP / 4) + k) * gap) * (TURN / 4)];
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        const int q = j * R + lane / TT;
        D.a[j] = rs[(g * (STEP / 4) + (q >> 2)) * gap + (q & 3)];
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) w->est[lane % TT][g * STEP + j * R + lane / TT] = batch<TT>(D, j, X, lane);
}
__global__ void __launch_bounds__(256) k_search_sample(const uint8_t* __restrict__ plane, const float* __restrict__ rs, Work* __restrict__ w, int rows, int T, const int32_t* any) {
    if (any) T = (int) first((u32) *any);
    if (T > 4) sample_body<8>(plane, rs, w, rows);
    else if (T > 0) sample_body<4>(plane, rs, w, rows);
}
__global__ void __launch_bounds__(256) k_search_thr(Work* __restrict__ w, int T, int kth, const int32_t* any) {
    const int t = blockIdx.x, i = threadIdx.x, wv = i >> 5;
    if (any) T = (int) first((u32) *any);
    if (t >= T) {
        if (i == 0) w->thr[t] = INF;
        return;
    }
    __shared__ float g[8];
    float v[NS / 256];
    const float4* p = reinterpret_cast<const float4*>(w->est[t]) + (NS / 1024) * i;
#pragma unroll
    for (int j = 0; j < NS / 1024; ++j) { const float4 a = p[j]; v[4 * j] = a.x; v[4 * j + 1] = a.y; v[4 * j + 2] = a.z; v[4 * j + 3] = a.w; }
    float cur = INF;
    for (int k = 0; k < kth; ++k) {
        float m = -INF;
#pragma unroll
        for (int j = 0; j < NS / 256; ++j) m = fmaxf(m, v[j] < cur ? v[j] : -INF);
        m = wmax(m);
        if ((i & 31) == 0) g[wv] = m;
        __syncthreads();
        m = g[0];
#pragma unroll
        for (int q = 1; q < 8; ++q) m = fmaxf(m, g[q]);
        cur = m;
        __syncthreads();
    }
    if (i == 0) w->thr[t] = cur;
}
template <int TT> __device__ __forceinline__ void scan_body(const uint8_t* plane, const float* rs, Work* w, int nch, u32* bufs) {
    constexpr int R = 32 / TT;
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, tk = lane % TT;
    u32* const buf = bufs + wv * TT * QL;
    Xr<TT> X;
    loadx<TT>(w, lane, X);
    const float thr = w->thr[tk];
    int n[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) n[t] = 0;
    u32 nx = 0;
    if (lane == 0) nx = atomicAdd(&w->claim[0], 1u);
    int ch = (int) first(nx);
    if (lane == 0) nx = atomicAdd(&w->claim[0], 1u);
    int b = 0, r1 = ch < nch ? ch * RC : -1;
    Rows<TT> D1;
    if (r1 >= 0) loadr<TT>(plane, rs, r1, lane, D1);
    while (r1 >= 0) {
        Rows<TT> D0 = D1;
        const int r0 = r1;
        if (++b == RC / STEP) {
            b = 0;
            ch = (int) first(nx);
            if (ch < nch && lane == 0) nx = atomicAdd(&w->claim[0], 1u);
        }
        r1 = ch < nch ? ch * RC + b * STEP : -1;
        if (r1 >= 0) loadr<TT>(plane, rs, r1, lane, D1);
#pragma nounroll
        for (int j = 0; j < TT; ++j) {
            const bool hit = batch<TT>(D0, 0, X, lane) > thr;
#pragma unroll
            for (int k = 0; k + R / 4 < STEP / 4; ++k) D0.d[k] = D0.d[k + R / 4];
#pragma unroll
            for (int k = 0; k + 1 < TT; ++k) D0.a[k] = D0.a[k + 1];
            const u32 m = __builtin_amdgcn_ballot_w32(hit);
            int full = r1 < 0 && j == TT - 1;
            if (m != 0) {
                int pos = 0;
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const u32 mt = m & ((TT == 4 ? 0x11111111u : 0x01010101u) << t);
                    const int at = n[t] + (int) __builtin_amdgcn_mbcnt_lo(mt, 0);
                    pos = tk == t ? at : pos;
                    n[t] += __builtin_popcount(mt);
                    full |= n[t] > QL - R;
                }
                if (hit) buf[tk * QL + pos] = (u32) (r0 + j * R + lane / TT);
            }
            if (!full) continue;
            int a = 0;
            u32 bs = 0;
#pragma unroll
            for (int t = 0; t < TT; ++t) a = lane == t ? n[t] : a;
            if (lane < TT) bs = atomicAdd(&w->cnt[lane], (u32) a);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const u32 base = (u32) __builtin_amdgcn_readlane((int) bs, t);
                for (int e = lane; e < n[t]; e += 32) if (base + e < CAP) w->list[t][base + e] = buf[t * QL + e];
                n[t] = 0;
            }
        }
    }
}
__global__ void __launch_bounds__(256) k_search_turn(const float* __restrict__ mixed, const _Float16* __restrict__ turn, Work* __restrict__ w, const int32_t* any) { turn_body(mixed, turn, w, (int) first((u32) *any)); }
__global__ void __launch_bounds__(256) k_search_scan(const uint8_t* __restrict__ plane, const float* __restrict__ rs, Work* __restrict__ w, int nch, const int32_t* any) {
    __shared__ u32 buf[8 * 8 * QL];
    const int T = (int) first((u32) *any);
    if (T > 4) scan_body<8>(plane, rs, w, nch, buf);
    else if (T > 0) scan_body<4>(plane, rs, w, nch, buf);
}
struct Dq { int wa[4], wb[4]; float fa, fb; };
__device__ __forceinline__ float hf(u32 x) { return (float) __builtin_bit_cast(_Float16, (uint16_t) x); }
__global__ void __launch_bounds__(32) k_search_exact(const uint8_t* __restrict__ W, const Q81* __restrict__ xq, Work* __restrict__ w, int T, int G, u32 n_out, const int32_t* any) {
    if (any) T = (int) first((u32) *any);
    const int lane = threadIdx.x, g = blockIdx.x, sb = lane >> 3, sub = lane & 7, h = sub >> 2, i = (sub >> 1) & 1, l = sub & 1;
    u32 n[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) n[t] = first(w->cnt[t]);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= T) break;
        const u32 m = n[t] < CAP ? n[t] : CAP;
        for (u32 e = (u32) ((g + t * 211) % G); e < m; e += G) {
            const u32 row = first(w->list[t][e]);
            if (row >= n_out) { if (lane == 0) w->ex[t][e] = -INF; continue; }
            float s = 0.f;
            uint4 qa[2], qb[2], xa[2], xb[2]; uint2 sc[2]; u32 dd[2]; _Float16 da[2], db[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint8_t* p = W + (size_t) row * 1680 + (size_t) (sb + 4 * k) * 210;
                qa[k] = *reinterpret_cast<const uint4*>(p + 64 * h + 32 * i + 16 * l);
                qb[k] = *reinterpret_cast<const uint4*>(p + 128 + 32 * h + 16 * l);
                sc[k] = *reinterpret_cast<const uint2*>(p + 192 + 8 * h);
                dd[k] = *reinterpret_cast<const uint16_t*>(p + 208);
                const Q81* x = xq + t * 64 + (sb + 4 * k) * 8 + 4 * h + i;
                xa[k] = *reinterpret_cast<const uint4*>(x[0].qs + 16 * l); da[k] = x[0].d;
                xb[k] = *reinterpret_cast<const uint4*>(x[2].qs + 16 * l); db[k] = x[2].d;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const u32 a[4] = {qa[k].x, qa[k].y, qa[k].z, qa[k].w}, q[4] = {qb[k].x, qb[k].y, qb[k].z, qb[k].w};
                const u32 u[4] = {xa[k].x, xa[k].y, xa[k].z, xa[k].w}, v[4] = {xb[k].x, xb[k].y, xb[k].z, xb[k].w};
                int A = 0, B = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    A = dot4((int) ((a[j] & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000F0E0u, (q[j] >> (2 * i)) & 0x03030303u)), (int) u[j], A);
                    B = dot4((int) (((a[j] >> 4) & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000F0E0u, (q[j] >> (2 * i + 4)) & 0x03030303u)), (int) v[j], B);
                }
                const int sh = 8 * (2 * i + l);
                const float d = hf(dd[k]);
                s += d * ((float) (int) (int8_t) (sc[k].x >> sh) * (float) da[k] * (float) A + (float) (int) (int8_t) (sc[k].y >> sh) * (float) db[k] * (float) B);
            }
            const float y = wsum(s);
            if (lane == 0) w->ex[t][e] = y;
        }
    }
}
template <int C> __device__ __forceinline__ uint64_t kmax(uint64_t b) {
    const u32 h = (u32) __builtin_amdgcn_update_dpp(0, (int) (b >> 32), C, 0xf, 0xf, false), l = (u32) __builtin_amdgcn_update_dpp(0, (int) b, C, 0xf, 0xf, false);
    const uint64_t o = ((uint64_t) h << 32) | l;
    return o > b ? o : b;
}
__global__ void __launch_bounds__(256) k_search_pick(const Work* __restrict__ w, int most, int rows, int some, int* __restrict__ ids, float* __restrict__ values, const int32_t* any) {
    const int t = blockIdx.x, i = threadIdx.x, lane = i & 31, wv = i >> 5;
    __shared__ uint64_t wl[8];
    if (any && t >= (int) first((u32) *any)) {
        if (i == 0) ids[t] = 0;
        return;
    }
    const u32 n = first(w->cnt[t]);
    int found = some + 1;
    if (n != 0 && n <= CAP) {
        uint64_t key[CAP / 256];
        const int deep = (int) ((n + 255) >> 8);
#pragma unroll
        for (int j = 0; j < CAP / 256; ++j) {
            key[j] = 0;
            const u32 e = i + 256 * j;
            if (j < deep && e < n) {
                const u32 b = __builtin_bit_cast(u32, w->ex[t][e]);
                key[j] = ((uint64_t) ((b >> 31) ? ~b : (b | 0x80000000u)) << 32) | (u32) ~w->list[t][e];
            }
        }
        uint64_t pk = ~0ull;
        found = most;
        for (int k = 0; k < most; ++k) {
            uint64_t b = 0;
#pragma unroll
            for (int j = 0; j < CAP / 256; ++j) if (j < deep) b = key[j] < pk && key[j] > b ? key[j] : b;
            b = kmax<0x161>(b); b = kmax<0x162>(b); b = kmax<0x164>(b); b = kmax<0x168>(b);
            const u32 h = (u32) __builtin_amdgcn_permlanex16(0, (int) (b >> 32), 0x76543210, 0xfedcba98, false, false), l = (u32) __builtin_amdgcn_permlanex16(0, (int) b, 0x76543210, 0xfedcba98, false, false);
            const uint64_t o = ((uint64_t) h << 32) | l;
            b = o > b ? o : b;
            if (lane == 0) wl[wv] = b;
            __syncthreads();
            b = wl[lane & 7];
            b = kmax<0x161>(b); b = kmax<0x162>(b); b = kmax<0x164>(b);
            pk = ((uint64_t) first((u32) (b >> 32)) << 32) | first((u32) b);
            const u32 top = (u32) (pk >> 32);
            const float value = __builtin_bit_cast(float, (top >> 31) ? (top & 0x7fffffffu) : ~top);
            if (!(fabsf(value) < INF)) { found = k ? k : some + 1; break; }
            if (i == 0) { ids[rows + t * some + k] = (int) ~(u32) pk; values[t * some + k] = value; }
            __syncthreads();
        }
    }
    if (i == 0) { __threadfence_system(); ids[t] = found; }
}
#undef S_DPP
}
