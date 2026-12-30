#pragma once
#include <array>
#include <functional>
#include <map>
#include <sstream>
#include "qwen4_kernels.cuh"
#include "../../../sched/noise.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmisleading-indentation"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-parameter"
extern "C" { __device__ float __ocml_native_exp_f32(float); __device__ float __ocml_native_recip_f32(float); __device__ float __ocml_native_rsqrt_f32(float); }
namespace forge::qwen4::draft {
constexpr int N = 2048, I = 6144, TN = 10240, NL = 5, NG = 40, SLOT = 2064, KEYS = SLOT + 8, NCH = 17, PFW = 2, NPH = 3 + 8 * NL + 1, IN = NPH;
struct Ctl { u32 done, pad[15]; };
struct Seg { unsigned long long base; u32 at, bytes; };
struct Pf { u32 x, y; };
struct LW {
    const uint8_t *kp[2], *q, *k, *v, *o, *gate, *up, *down;
    const float *base[2], *g_in, *g_post, *g_next, *gq, *gk;
    float *kring, *vring;
    int8_t* k8; float4* kf; u32* v16;
};
struct Run {
    const LW* lw; Ctl* ctl; u32 *err, *bad;
    const int32_t* np;
    int8_t* c8; float* cd;
    int8_t* f8; float *fu, *fd;
    const uint8_t* fc; const float* g_hidden; const int32_t *pos_ctx, *anchor_pos, *epoch; const float *rt_ctx, *rt_blk; long long *tag, *mtag;
    float *h, *fn; int8_t *x8, *y8, *m8; float *xd, *yd, *md;
    float *ps, *pc;
    int8_t* q8; float4* qf; u32* po; float2* pm;
    const Seg* seg; const Pf* pfs; u32 look, pfe; float eps; int window, look_blk;
};
typedef const __attribute__((address_space(4))) Run KRun; typedef const __attribute__((address_space(4))) LW KLW; typedef const __attribute__((address_space(4))) Seg KSeg; typedef __attribute__((address_space(3))) float LF; typedef __attribute__((address_space(3))) int LI;
typedef u32 S16 __attribute__((ext_vector_type(16))); typedef const __attribute__((address_space(4))) S16 KS16; typedef u32 U4 __attribute__((ext_vector_type(4))); typedef float F4 __attribute__((ext_vector_type(4))); typedef const __attribute__((address_space(4))) F4 KF4; typedef const __attribute__((address_space(4))) Pf KPf;
typedef _Float16 H2 __attribute__((ext_vector_type(2))); typedef __attribute__((address_space(1))) char GM;
#define DQ_FN static __device__ __attribute__((noinline, not_tail_called))
#define DQ_I __device__ __forceinline__
DQ_I uint4 sld4(const void* p) { uint4 v; asm volatile("s_load_dwordx4 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory"); return v; }
DQ_I void inv() { asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory"); }
DQ_I void lbar() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
DQ_I void sbar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
DQ_I unsigned long long rtc() { unsigned long long v; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory"); return v; }
DQ_I int rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
template <class P> DQ_I unsigned long long rflp(P* p) { const unsigned long long v = (unsigned long long) p; return (unsigned long long) (u32) rfl((int) (u32) v) | (unsigned long long) (u32) rfl((int) (u32) (v >> 32)) << 32; }
template <int B> DQ_I float dx(float v) {
    const int i = __builtin_bit_cast(int, v);
    if constexpr (B == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, i, 0x76543210, 0xfedcba98, false, false)); else return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, i, 0x160 + B, 0xf, 0xf, false)); }
DQ_I float ws32(float v) { v += dx<1>(v); v += dx<2>(v); v += dx<4>(v); v += dx<8>(v); v += dx<16>(v); return v; }
DQ_I float wmax16(float v) { v = fmaxf(v, dx<1>(v)); v = fmaxf(v, dx<2>(v)); v = fmaxf(v, dx<4>(v)); return fmaxf(v, dx<8>(v)); }
DQ_I float wmax32(float v) { v = wmax16(v); return fmaxf(v, dx<16>(v)); }
template <int B, int M> DQ_I void lev(float* v, bool o) {
#pragma unroll
    for (int i = 0; i < M; i += 2 * B) { const float a = v[i], b = v[i + B]; v[i] = (o ? b : a) + dx<B>(o ? a : b); } }
template <int M> DQ_I float tsum(float* v, int lane) {
    if constexpr (M > 1) lev<1, M>(v, (lane & 1) != 0); if constexpr (M > 2) lev<2, M>(v, (lane & 2) != 0); if constexpr (M > 4) lev<4, M>(v, (lane & 4) != 0); if constexpr (M > 8) lev<8, M>(v, (lane & 8) != 0); if constexpr (M > 16) lev<16, M>(v, (lane & 16) != 0);
    float r = v[0]; if constexpr (M <= 8) r += dx<8>(r); if constexpr (M <= 16) r += dx<16>(r); return r; }
#ifdef __HIP_DEVICE_COMPILE__
template <class V> DQ_I V ld(const void* b, u32 o, int imm = 0) { return *reinterpret_cast<const __attribute__((address_space(1))) V*>((const GM*) b + (size_t) o + imm); }
template <class V> DQ_I void st(void* b, u32 o, V v, int imm = 0) { *reinterpret_cast<__attribute__((address_space(1))) V*>((GM*) b + (size_t) o + imm) = v; }
#else
template <class V> DQ_I V ld(const void* b, u32 o, int imm = 0) { return *reinterpret_cast<const V*>((const char*) (GM*) b + (size_t) o + imm); }
template <class V> DQ_I void st(void* b, u32 o, V v, int imm = 0) { *reinterpret_cast<V*>((char*) (GM*) b + (size_t) o + imm) = v; }
#endif
DQ_I u32 opq(u32 v) { asm("" : "+v"(v)); return v; }
DQ_I float hfl(u32 x) { return (float) __builtin_bit_cast(_Float16, (uint16_t) x); }
DQ_I u32 h2(float a, float b) { const H2 v = {(_Float16) a, (_Float16) b}; return __builtin_bit_cast(u32, v); }
DQ_I float fd2(u32 a, u32 b, float s) { return __builtin_amdgcn_fdot2(__builtin_bit_cast(H2, a), __builtin_bit_cast(H2, b), s, false); }
DQ_I float inv127(float m) { return m > 0.f ? 127.0f * __ocml_native_recip_f32(m) : 0.f; }
DQ_I int q1(float x, float id) { return (int) __builtin_rintf(x * id); }
DQ_I void qb(float v, int8_t* x, u32 at, float* d, u32 di, int lane) { const float m = wmax32(fabsf(v)); st<int8_t>(x, at + lane, (int8_t) q1(v, inv127(m))); if (lane == 0) st<float>(d, di * 4, m * (1.0f / 127.0f)); }
DQ_I int jobs(int ph) { if (ph >= 3 && ph < NPH - 1) return (int) (0x2028202020222820ull >> (8 * ((ph - 3) & 7))) & 255; return ph == 0 ? 40 : ph == 2 ? 21 : 32; }
DQ_FN void gate(int tid, int ph_, KRun* run_, LF* lds_) {
    const int ph = rfl(ph_); KRun& r = *(KRun*) rflp(run_); volatile LI* sd = (volatile LI*) lds_;
    if (tid < 32) {
        u32 k = 0; const int J = jobs(ph - 1);
#pragma nounroll
        while ((int) sld4(r.ctl + ph - 1).x < J) { if (k == 0u && tid == 0) sd[0] = ph * 4 + 1; if (++k > 3000000u || ((k & 1023u) == 0u && sld4(r.err).x)) { if (tid == 0) st<u32>(r.err, 0, 0x100u + ph); break; } }
        if (tid == 0) sd[0] = ph * 4 + 2;
    } else if (tid < 32 + 32 * PFW && r.seg) {
        const int w = rfl(tid >> 5) - 1, lane = tid & 31; const u32 k = rfl(sd[1]) * PFW + w; KPf& t0 = ((KPf*) r.pfs)[ph]; KSeg* g = (KSeg*) r.seg + t0.y; u32 pos = rfl(sd[4 + w]), end = t0.x + r.look, sink = 0; if (pos < t0.x) pos = t0.x; if (end > r.pfe) end = r.pfe; int f;
#pragma nounroll
        while ((f = rfl(sd[0])) < ph * 4 + 1) {}
#pragma nounroll
        while (f == ph * 4 + 1 && pos < end) {
            const u32 c = pos * (NG * PFW) + k;
#pragma nounroll
            while (c >= g[1].at) ++g;
            const u32 m = g->bytes - 4, o = (c - g->at) * 4096 + lane * 128; asm volatile("global_load_dword %0, %1, %2\n\ts_waitcnt vmcnt(1)" : "+v"(sink) : "v"(o < m ? o : m), "s"(g->base) : "memory");
            ++pos; f = rfl(sd[0]); }
        asm volatile("s_waitcnt vmcnt(0)" :: "v"(sink) : "memory"); if (lane == 0) sd[4 + w] = pos; }
    lbar(); inv();
}
struct T12 { float v[6][2]; };
__forceinline__ __device__ float max3(float a, float b, float c) { asm("v_max3_f32 %0, %0, %1, %2" : "+v"(a) : "v"(b), "v"(c)); return a; }
DQ_FN T12 strip(int tid, const uint8_t* w_, int rows_, const int8_t* x_, const float* d_, int K_, int slab_, int row_, int steps_, LF* out_, const float* t0, const float* t1, const float* t2, const float* t3, const float* t4, const float* t5) {
    const int lane = tid & 31, slab = rfl(slab_), steps = rfl(steps_); const uint8_t* w = (const uint8_t*) rflp(w_); const int8_t* x = (const int8_t*) rflp(x_); const float* d = (const float*) rflp(d_); const u32 K = rfl(K_); u32 row = rfl(row_), oo = (u32) lane * 4;
    const u32 s2 = slab * 2 + (lane >> 4), lo = opq(s2 * 2048 + (lane & 15) * 16), ls = opq((u32) rfl(rows_) * (K >> 1) + s2 * 256 + (lane & 15) * 2), xo = (slab * 32 + lane) * 32, xe = (slab * 32 + lane) * 4; char* out = (char*) (float*) out_;
    uint4 a[4], b[4]; u32 da[4], db[4], X[8][8]; float xs[8];
    auto get = [&](uint4* q, u32* e, u32 rw) { const u32 g = rw >> 3, o = opq(g * 4 * K + (rw & 4) * 256 + lo), p = opq(g * (K >> 1) + (rw & 4) * 32 + ls);
#pragma unroll
        for (int u = 0; u < 4; ++u) { q[u] = ld<uint4>(w, o, u * 256); e[u] = ld<uint16_t>(w, p, u * 32); } };
    get(a, da, row);
#pragma unroll
    for (int c = 0; c < 8; ++c) { const u32 o = opq(c * K + xo); const uint4 p = ld<uint4>(x, o), q = ld<uint4>(x, o, 16); xs[c] = ld<float>(d, c * (K >> 3) + xe); X[c][0] = p.x; X[c][1] = p.y; X[c][2] = p.z; X[c][3] = p.w; X[c][4] = q.x; X[c][5] = q.y; X[c][6] = q.z; X[c][7] = q.w; }
    T12 T; { const float* t[6] = {t0, t1, t2, t3, t4, t5};
#pragma unroll
        for (int i = 0; i < 6; ++i) { const float* p = (const float*) rflp(t[i]); T.v[i][0] = ld<float>(p, lane * 4); T.v[i][1] = ld<float>(p, lane * 4, 128); } }
#pragma nounroll
    for (int s = 0; s < steps; ++s) {
        if (s + 1 < steps) row += 4; get(b, db, row); float v[32];
#pragma unroll
        for (int u = 0; u < 4; ++u) { const float dw = hfl(da[u]) * 0.0625f; const u32 q[4] = {a[u].x, a[u].y, a[u].z, a[u].w}; int wl[4], wh[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) { const u32 t = q[k] ^ 0x88888888u; wl[k] = (int) ((t << 4) & 0xf0f0f0f0u); wh[k] = (int) (t & 0xf0f0f0f0u); }
#pragma unroll
            for (int c = 0; c < 8; ++c) { int i = dot4(wl[0], X[c][0], 0); i = dot4(wh[0], X[c][1], i); i = dot4(wl[1], X[c][2], i); i = dot4(wh[1], X[c][3], i); i = dot4(wl[2], X[c][4], i); i = dot4(wh[2], X[c][5], i); i = dot4(wl[3], X[c][6], i); i = dot4(wh[3], X[c][7], i); v[u * 8 + c] = (dw * xs[c]) * (float) i; } }
        *(float*) (out + oo) = tsum<32>(v, lane); oo += 128;
#pragma unroll
        for (int u = 0; u < 4; ++u) { a[u] = b[u]; da[u] = db[u]; }
    }
    return T;
}
template <class... A> DQ_I T12 march(int tid, int ph, KRun* run, LF* lds, A... a) { if (rfl(ph)) gate(tid, ph, run, lds); return strip(tid, a...); }
#define DQ_N6 r.ps, r.ps, r.ps, r.ps, r.ps, r.ps
DQ_I void key8(KLW& w, int kv, u32 slot, const float* o, float eps, int lane) {
    const u32 e = kv * KEYS + slot; float2 f[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { const float m = wmax32(fmaxf(fabsf(o[j]), fabsf(o[j + 2]))), id = inv127(m); st<int8_t>(w.k8, e * 128 + lane, (int8_t) q1(o[j], id), j * 64); st<int8_t>(w.k8, e * 128 + lane, (int8_t) q1(o[j + 2], id), j * 64 + 32); f[j] = make_float2(m * (1.0f / 127.0f), j ? 0.0f : 128.0f * (1.0f - eps)); }
    if (lane == 0) st<float4>(w.kf, e * 16, make_float4(f[0].x, f[0].y, f[1].x, f[1].y)); }
DQ_I void val16(KLW& w, int kv, u32 slot, const float* o, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) st<_Float16>(w.v16, ((kv * (KEYS / 2) + (slot >> 1)) * 128 + lane) * 4 + (slot & 1) * 2, (_Float16) o[i], i * 128); }
DQ_FN void mirror(int tid, int slot_, KRun* run_) {
    KRun& r = *(KRun*) rflp(run_); const int slot = rfl(slot_), lane = tid & 31;
#pragma nounroll
    for (int i = 0; i < 2 * NL; ++i) { KLW& w = ((KLW*) r.lw)[i >> 1]; const int kv = i & 1; const u32 o = ((kv * SLOT + slot) * 128 + lane) * 4; float k[4], v[4]; const float *kr = w.kring, *vr = w.vring;
#pragma unroll
        for (int j = 0; j < 4; ++j) { k[j] = ld<float>(kr, o, j * 128); v[j] = ld<float>(vr, o, j * 128); }
        key8(w, kv, slot, k, r.eps, lane); val16(w, kv, slot, v, lane); }
    if (lane == 0) st<long long>(r.mtag, slot * 8, ld<long long>(r.tag, slot * 8));
}
constexpr int L_FIN = 16, L_RS = 80, L_B = 96, L_S = L_B, L_P = L_S + 64 * 128, L_M = L_P + 64 * 64, LDSN = L_M + 256;
__global__ void __launch_bounds__(256) dq_kernel(const uint8_t* weights_, uint8_t* state_, const float* taps_, int nl) {
    __shared__ __align__(16) float lds[LDSN]; KRun* run = (KRun*) state_; KRun& r = *run; (void) weights_; LF* l3 = (LF*) lds; int* sd = (int*) lds; float* B = lds + L_B;
    const int tid = threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5), gi = blockIdx.x, n = rfl(*r.np); const float eps = r.eps; if (n < 0) return;
    if (tid < 16) sd[tid] = tid == 1 ? gi : 0; lbar();
    if (tid == 0) { u32* w = &r.ctl[IN].done; (void) __hip_atomic_fetch_add(w, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); const unsigned long long t0 = rtc(); int all = 0;
#pragma nounroll
        for (;;) { u32 v = __hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); if ((v & 0xffffu) >= (u32) NG || (v >> 16)) { all = v == (u32) NG; break; }
            if (rtc() - t0 > 50000ull) (void) __hip_atomic_compare_exchange_strong(w, &v, v | 0x10000u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        if (!all) st<u32>(r.bad, 0, 1u); sd[8] = all; }
    lbar(); if (!rfl(sd[8])) return;
    auto tell = [&](int ph) { sbar();
        if (tid == 0) (void) __hip_atomic_fetch_add(&r.ctl[ph].done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); };
    auto rms = [&](const float* p) { const u32 o = (wave * 64 + lane) * 4; return __ocml_native_rsqrt_f32(ws32(ld<float>(p, o) + ld<float>(p, o, 128)) * (1.0f / N) + eps); };
    auto sum2 = [&](int at, int half, int x, int b) { return B[at + x * 8 + b] + B[at + half + x * 8 + b]; };
    {
        const u32 bl = gi * 8 + wave; float v[8]; const float* tp = taps_;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = ld<float>(tp, (k * TN + bl * 32 + lane) * 4);
#pragma nounroll
        for (u32 j = bl; j < 512; j += 320) { const u32 b = j >> 6, c = (j & 63) * 32; const float x = ld<float>(r.h, (b * N + c + lane) * 4), g = ld<float>(((KLW*) r.lw)->g_in, (c + lane) * 4), s = ws32(x * x); if (lane == 0) st<float>(r.ps, j * 4, s); qb(x * g, r.x8, b * N + c, r.xd, j, lane); }
        int8_t* c8 = r.c8; float* cd = r.cd;
#pragma unroll
        for (int k = 0; k < 8; ++k) qb(v[k], c8, k * TN + bl * 32, cd, k * 320 + bl, lane);
        if (tid < 64) { const int sl = gi + NG * tid, s1 = sl < SLOT ? sl : 0; const long long a = ld<long long>(r.tag, s1 * 8), b = ld<long long>(r.mtag, s1 * 8); bool need = sl < SLOT && a != b;
#pragma nounroll
            for (u32 m; (m = __builtin_amdgcn_ballot_w32(need)) != 0u;) { const int f = __builtin_ctz(m); mirror(tid, gi + NG * (wave * 32 + f), run); if (lane == f) need = false; } }
        tell(0);
    }
    if (gi < 32) {
        const T12 T = march(tid, 1, run, l3, r.fc, N, r.c8, r.cd, TN, wave, 64 * gi, 16, (LF*) (B + wave * 512), r.g_hidden + 64 * gi, r.ps, r.ps, r.ps, r.ps, r.ps); (void) march(tid, 0, run, l3, r.fc, N, r.c8, r.cd, TN, 8 + (wave >> 2), 64 * gi + 16 * (wave & 3), 4, (LF*) (B + (8 + (wave >> 2)) * 512 + (wave & 3) * 128), DQ_N6); lbar();
#pragma unroll
        for (int k = 0; k < 2; ++k) { const u32 c = 64 * gi + 32 * k, bl = wave * 64 + 2 * gi + k; float y = 0.f;
#pragma nounroll
            for (int s = 0; s < 10; ++s) y += B[(s * 64 + 32 * k + lane) * 8 + wave];
            const float q = ws32(y * y); if (lane == 0) st<float>(r.pc, bl * 4, q); qb(y * T.v[0][k], r.f8, wave * N + c, r.fu, bl, lane); }
        tell(1);
    }
    if (gi < 21) {
        if (gi == 20) { gate(tid, 2, run, l3); const float rc = rms(r.pc); const u32 o = (wave * 64 + lane) * 4; st<float>(r.fd, o, ld<float>(r.fu, o) * rc); st<float>(r.fd, o + 128, ld<float>(r.fu, o + 128) * rc); }
        else { KLW& w = ((KLW*) r.lw)[gi >> 2]; const int kv = gi & 1; const bool isv = gi & 2; const T12 T = march(tid, 2, run, l3, isv ? w.v : w.k, 256, r.f8, r.fu, N, wave & 1, kv * 128 + (wave >> 1) * 32, 8, (LF*) (B + (wave & 1) * 1024 + (wave >> 1) * 256), r.pc + wave * 64, r.ps, r.ps, r.ps, r.ps, r.ps); lbar(); const float rc = __ocml_native_rsqrt_f32(ws32(T.v[0][0] + T.v[0][1]) * (1.0f / N) + eps);
            if (wave < n) { const int pos = rfl(ld<int>(r.pos_ctx, wave * 4)); const u32 slot = (u32) pos % SLOT, o = ((kv * SLOT + slot) * 128 + lane) * 4; float x[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) x[i] = sum2(0, 1024, lane + 32 * i, wave) * rc;
                float* ring = isv ? w.vring : w.kring;
                if (!isv) { const float* g = w.gk; const float rs = __ocml_native_rsqrt_f32(ws32(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.0f / 128.0f) + eps); const float* rt = r.rt_ctx; const u32 t = (wave * 128 + lane) * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) x[i] *= rs * ld<float>(g, lane * 4, i * 128);
#pragma unroll
                    for (int i = 0; i < 2; ++i) { const float cs = ld<float>(rt, t, i * 128), sn = ld<float>(rt, t, 256 + i * 128), a = x[i], b = x[i + 2]; x[i] = a * cs - b * sn; x[i + 2] = b * cs + a * sn; }
                    key8(w, kv, slot, x, eps, lane);
                } else val16(w, kv, slot, x, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) st<float>(ring, o, x[i], i * 128);
                if (gi == 0 && lane == 0) { const long long t = ((long long) ld<int>(r.epoch, 0) << 32) | (long long) pos; st<long long>(r.tag, slot * 8, t); st<long long>(r.mtag, slot * 8, t); } } }
        tell(2);
    }
    if (!nl) return;
#pragma nounroll
    for (int lm = 0; lm < 2 * nl; ++lm) { KLW& w = ((KLW*) r.lw)[lm >> 1]; const int m = lm & 1, p0 = 3 + 4 * (lm & ~1); const float* base = w.base[m]; T12 F;
        if (gi < 32) {
            const float *g = m ? w.g_post : w.g_in, *h0 = r.h + wave * N + 64 * gi; const T12 T = march(tid, p0 + 5 * m, run, l3, w.kp[m], 512, r.x8, r.xd, N, wave & 1, (wave >> 1) * 128 + 4 * gi, 1, (LF*) (B + (wave & 1) * 128 + (wave >> 1) * 32), r.ps + wave * 64, h0, wave ? h0 - N : h0, g + 64 * gi, base + 64 * gi, base + N + 64 * gi);
            const float rs = __ocml_native_rsqrt_f32(ws32(T.v[0][0] + T.v[0][1]) * (1.0f / N) + eps); if (lane == 0) lds[L_RS + wave] = rs; lbar();
            if (tid < 64) lds[L_FIN + tid] = (B[64 + tid] + B[192 + tid]) * lds[L_RS + (tid & 7)];
            const float rp = wave ? lds[L_RS + wave - 1] : 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) { const int u = k * 2 + (lane >> 4); const float D0 = sum2(0, 128, u, wave) * rs, D1 = sum2(32, 128, u, wave) * rs; qb(((T.v[4][k] + D0) * (T.v[1][k] * rs) + (T.v[5][k] + D1) * (T.v[2][k] * rp)) * T.v[3][k], r.y8, wave * N + 64 * gi + 32 * k, r.yd, wave * 64 + 2 * gi + k, lane); }
            tell(p0 + 5 * m);
        }
        if (m == 0) {
            {
                const int kd = gi < 32 ? 0 : gi < 36 ? 1 : 2, j = gi & 1, hd = (kd == 0 ? gi : kd == 1 ? gi - 32 : gi - 36) >> 1, t = wave >> 1;
                (void) march(tid, p0 + 1, run, l3, kd == 0 ? w.q : kd == 1 ? w.k : w.v, kd == 0 ? N : 256, r.y8, r.yd, N, wave & 1, kd == 2 ? (gi - 36) * 64 + 16 * t : hd * 128 + 32 * j + 16 * (t & 1) + 64 * (t >> 1), 4, (LF*) (B + (wave & 1) * 512 + t * 128), DQ_N6); lbar();
                float a = sum2(0, 512, lane, wave), b = sum2(0, 512, 32 + lane, wave);
                if (kd < 2) { const float sq = ws32(a * a + b * b), *g = kd ? w.gk : w.gq, *rt = r.rt_blk; const u32 d0 = (32 * j + lane) * 4, t0 = wave * 512 + d0, e = kd ? hd * KEYS + SLOT + wave : wave * 16 + hd; a *= ld<float>(g, d0); b *= ld<float>(g, d0, 256); const float cs = ld<float>(rt, t0), sn = ld<float>(rt, t0, 256), o0 = a * cs - b * sn, o1 = b * cs + a * sn, mx = wmax32(fmaxf(fabsf(o0), fabsf(o1))), id = inv127(mx);
                    int8_t* c8 = kd ? w.k8 : r.q8; float4* f = kd ? w.kf : r.qf; st<int8_t>(c8, e * 128 + j * 64 + lane, (int8_t) q1(o0, id)); st<int8_t>(c8, e * 128 + j * 64 + lane, (int8_t) q1(o1, id), 32); if (lane == 0) st<float2>(f, e * 16 + j * 8, make_float2(mx * (1.0f / 127.0f), sq));
                } else { const u32 o = ((hd * (KEYS / 2) + ((SLOT + wave) >> 1)) * 128 + j * 64 + lane) * 4 + (wave & 1) * 2; st<_Float16>(w.v16, o, (_Float16) a); st<_Float16>(w.v16, o, (_Float16) b, 128); }
                tell(p0 + 1);
            }
            if (gi < 34) {
                gate(tid, p0 + 2, run, l3); const int kv = gi & 1, ch = gi >> 1, kb = ch * 128, kk = (wave & 3) * 32 + lane, sl = kb + kk, qh = (wave >> 2) * 32, s = rfl(ld<int>(r.anchor_pos, 0)), ep = rfl(ld<int>(r.epoch, 0)); const u32 e = kv * KEYS + (sl < KEYS ? sl : 0); u32 K[32]; const int8_t* k8 = w.k8;
#pragma unroll
                for (int i = 0; i < 8; ++i) { const uint4 q = ld<uint4>(k8, e * 128, i * 16); K[i * 4] = q.x; K[i * 4 + 1] = q.y; K[i * 4 + 2] = q.z; K[i * 4 + 3] = q.w; }
                const float4 f = ld<float4>(w.kf, e * 16); const long long tg = ld<long long>(r.tag, (sl < SLOT ? sl : 0) * 8); int lo = 0, hi = -1;
                const char* q8 = (const char*) r.q8 + (wave >> 2) * 8192 + kv * 1024; const float4 qf = ld<float4>(r.qf, ((((wave >> 2) * 4 + (lane >> 3)) * 16 + kv * 8) + (lane & 7)) * 16);
                asm volatile("s_dcache_inv" ::: "memory");
#pragma nounroll
                for (u32 o = 0; o < 8192u; o += 2048u) { const char* p = q8 + o;
#pragma unroll
                    for (int i = 0; i < 16; ++i) asm volatile("s_load_dword s101, %0, %1" :: "s"(p), "i"(i * 64) : "s101", "memory"); }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if (sl < SLOT) { if ((int) (tg >> 32) == ep && (int) tg < s) hi = (int) tg - s + r.window - 1; } else if (sl < KEYS) { lo = sl - SLOT - r.look_blk; hi = 7; }
                const float rk = __builtin_amdgcn_rsqf((f.y + f.w) * (1.0f / 128.0f) + eps) * 0.08838834764831845f, f0 = f.x * rk, f1 = f.z * rk, rq = __builtin_amdgcn_rsqf((qf.y + qf.w) * (1.0f / 128.0f) + eps), g0 = qf.x * rq, g1 = qf.z * rq; float* LS = lds + L_S + qh * 128 + kk;
#pragma nounroll
                for (int b4 = 0; b4 < 4; ++b4) { const int b = (wave >> 2) * 4 + b4; const float no = b < lo || b > hi ? -1e30f : 0.f;
#pragma nounroll
                    for (int hd = 0; hd < 8; ++hd) { const char* p = q8 + b4 * 2048 + hd * 128; const S16 a0 = *(KS16*) p, a1 = *(KS16*) (p + 64); int s0 = 0, s1 = 0;
#pragma unroll
                        for (int i = 0; i < 16; ++i) { s0 = dot4((int) a0[i], (int) K[i], s0); s1 = dot4((int) a1[i], (int) K[16 + i], s1); }
                        const float u0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, g0), b4 * 8 + hd)), u1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, g1), b4 * 8 + hd));
                        LS[(b4 * 8 + hd) * 128] = fmaf(f0 * (float) s0, u0, fmaf(f1 * (float) s1, u1, no)); } }
                lbar();
                { const float4* q = (const float4*) (lds + L_S + (tid & 63) * 128 + (tid >> 6) * 32); float mx = -3e30f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) { const float4 v = q[i]; mx = max3(max3(mx, v.x, v.y), v.z, v.w); }
                    lds[L_M + (tid & 63) * 4 + (tid >> 6)] = mx; }
                lbar();
                if (tid < 64) { const float4 mm = *(const float4*) (lds + L_M + tid * 4); lds[L_M + tid * 4] = fmaxf(fmaxf(mm.x, mm.y), fmaxf(mm.z, mm.w)); }
                lbar();
#pragma nounroll
                for (int q = 0; q < 32; ++q) ((_Float16*) (lds + L_P))[(qh + q) * 128 + kk] = (_Float16) __ocml_native_exp_f32(LS[q * 128] - lds[L_M + (qh + q) * 4]);
                lbar();
                const u32* P = (const u32*) (lds + L_P) + wave * 512; float ac[8][4], l8[8]; const u32* v16 = w.v16; const u32 vo = ((kv * (KEYS / 2) + kb / 2) * 128 + lane * 4) * 4, vm = (kv * (KEYS / 2) + KEYS / 2 - 4) * 512 + lane * 16;
#pragma unroll
                for (int h = 0; h < 8; ++h) { l8[h] = fd2(P[h * 64 + lane], 0x3c003c00u, fd2(P[h * 64 + 32 + lane], 0x3c003c00u, 0.f)); ac[h][0] = ac[h][1] = ac[h][2] = ac[h][3] = 0.f; }
                const float l = tsum<8>(l8, lane); U4 v[2][4] = {};
                auto gv = [&](U4* q, int pr) { u32 o = vo + pr * 512; if (o > vm) o = vm; asm volatile("global_load_dwordx4 %0, %4, %5\n\tglobal_load_dwordx4 %1, %4, %5 offset:512\n\tglobal_load_dwordx4 %2, %4, %5 offset:1024\n\tglobal_load_dwordx4 %3, %4, %5 offset:1536" : "+&v"(q[0]), "+&v"(q[1]), "+&v"(q[2]), "+&v"(q[3]) : "v"(o), "s"(v16) : "memory"); };
                gv(v[0], 0);
#pragma nounroll
                for (int pr = 0; pr < 64; pr += 8) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) { const int p0_ = pr + 4 * i, p1 = p0_ + 4; U4* q = v[i]; gv(v[i ^ 1], p1 < 64 ? p1 : 60); asm volatile("s_waitcnt vmcnt(4)" : "+v"(q[0]), "+v"(q[1]), "+v"(q[2]), "+v"(q[3]) :: "memory");
#pragma unroll
                        for (int h = 0; h < 8; ++h) { const uint4 p = *(const uint4*) (P + h * 64 + p0_); const u32 pp[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
                            for (int u = 0; u < 4; ++u) { ac[h][0] = fd2(pp[u], q[u].x, ac[h][0]); ac[h][1] = fd2(pp[u], q[u].y, ac[h][1]); ac[h][2] = fd2(pp[u], q[u].z, ac[h][2]); ac[h][3] = fd2(pp[u], q[u].w, ac[h][3]); } } } }
                asm volatile("s_waitcnt vmcnt(0)" : "+v"(v[0][0]), "+v"(v[0][1]), "+v"(v[0][2]), "+v"(v[0][3]) :: "memory");
                const u32 c0 = (ch * 2 + kv) * 64 + wave * 8; u32* po = r.po;
#pragma unroll
                for (int h = 0; h < 8; ++h) st<uint2>(po, c0 * 256 + lane * 8, make_uint2(h2(ac[h][0], ac[h][1]), h2(ac[h][2], ac[h][3])), h * 256);
                if (lane < 8) st<float2>(r.pm, (c0 + lane) * 8, make_float2(lds[L_M + (wave * 8 + lane) * 4], l));
                tell(p0 + 2);
            }
            if (gi < 32) {
                gate(tid, p0 + 3, run, l3); const int qq = gi * 4 + (wave >> 1), kv = qq >> 6, qz = qq & 63, b = qz >> 3, hd = kv * 8 + (qz & 7), dw = (wave & 1) * 32 + lane; float2 ml[NCH]; u32 o[NCH]; const float2* pm = r.pm; const u32* po = r.po;
#pragma unroll
                for (int c = 0; c < NCH; ++c) { const u32 i = (c * 2 + kv) * 64 + qz; ml[c] = ld<float2>(pm, opq(i * 8)); o[c] = ld<u32>(po, opq(i * 256 + dw * 4)); }
                float M = -1e30f, L = 0.f, x = 0.f, y = 0.f;
#pragma unroll
                for (int c = 0; c < NCH; ++c) M = fmaxf(M, ml[c].x);
#pragma unroll
                for (int c = 0; c < NCH; ++c) { const float t = __ocml_native_exp_f32(ml[c].x - M); L += t * ml[c].y; x = fmaf(t, hfl(o[c]), x); y = fmaf(t, hfl(o[c] >> 16), y); }
                const float rl = L > 0.f ? __ocml_native_recip_f32(L) : 0.f; x *= rl; y *= rl; const float mx = wmax16(fmaxf(fabsf(x), fabsf(y))), id = inv127(mx);
                st<uint16_t>(r.y8, b * N + hd * 128 + dw * 2, (uint16_t) ((q1(x, id) & 255) | q1(y, id) << 8)); if ((lane & 15) == 0) st<float>(r.yd, (b * 64 + hd * 4 + (dw >> 4)) * 4, mx * (1.0f / 127.0f));
                tell(p0 + 3);
            }
            if (gi < 32) F = march(tid, p0 + 4, run, l3, w.o, N, r.y8, r.yd, N, wave & 1, 64 * gi + 16 * (wave >> 1), 4, (LF*) (B + (wave & 1) * 512 + (wave >> 1) * 128), w.g_post + 64 * gi, base + 2 * N + 64 * gi, base + 3 * N + 64 * gi, r.h + wave * N + 64 * gi, r.ps, r.ps);
        } else {
            {
                const int nb = gi < 32 ? 5 : 4, b0 = gi < 32 ? 5 * gi : 4 * gi + 32, t = wave >> 1;
                (void) march(tid, p0 + 6, run, l3, t & 2 ? w.up : w.gate, I, r.y8, r.yd, N, wave & 1, b0 * 32 + (t & 1) * nb * 16, nb * 4, (LF*) (B + (wave & 1) * 2560 + (t >> 1) * 1280 + (t & 1) * nb * 128), DQ_N6); lbar();
#pragma nounroll
                for (int k = 0; k < nb; ++k) { const float g = sum2(0, 2560, 32 * k + lane, wave), u = sum2(1280, 2560, 32 * k + lane, wave); qb(g * __ocml_native_recip_f32(1.0f + __ocml_native_exp_f32(-g)) * u, r.m8, wave * I + (b0 + k) * 32, r.md, wave * 192 + b0 + k, lane); }
                tell(p0 + 6);
            }
            if (gi < 32) {
                int sb = wave < 6 ? wave : wave * 3 - 18, ro = wave < 6 ? 0 : 48;
#pragma nounroll
                for (int k = 0; k < (wave < 6 ? 1 : 3); ++k, ++sb) F = march(tid, k ? 0 : p0 + 7, run, l3, w.down, N, r.m8, r.md, I, sb, 64 * gi + ro, wave < 6 ? 12 : 4, (LF*) (B + (sb * 64 + ro) * 8), w.g_next + 64 * gi, base + 2 * N + 64 * gi, base + 3 * N + 64 * gi, r.h + wave * N + 64 * gi, r.ps, r.ps); }
        }
        if (gi < 32) {
            lbar(); float* h = r.h;
#pragma unroll
            for (int k = 0; k < 2; ++k) { const int x = 32 * k + lane, u = x >> 4; float a = 0.f, p = 0.f;
#pragma nounroll
                for (int s = 0; s < (m ? 6 : 2); ++s) { a += B[(s * 64 + x) * 8 + wave]; p += wave ? B[(s * 64 + x) * 8 + wave - 1] : 0.f; }
                const float v = F.v[3][k] + (F.v[1][k] + lds[L_FIN + u * 8 + wave]) * a + (F.v[2][k] + lds[L_FIN + 32 + u * 8 + wave]) * p, q = ws32(v * v); st<float>(h, (wave * N + 64 * gi + x) * 4, v); if (lane == 0) st<float>(r.ps, (wave * 64 + 2 * gi + k) * 4, q);
                qb(v * F.v[0][k], r.x8, wave * N + 64 * gi + 32 * k, r.xd, wave * 64 + 2 * gi + k, lane); }
            tell(p0 + 4 + 3 * m);
        }
    }
    if (gi < 32) {
        gate(tid, 3 + 8 * nl, run, l3); const float rs = rms(r.ps), *g = ((KLW*) r.lw)[nl - 1].g_next; const u32 c = (64 * gi + lane) * 4, o = c + wave * N * 4; const float a = ld<float>(r.h, o) * ld<float>(g, c), b = ld<float>(r.h, o, 128) * ld<float>(g, c, 128);
        st<float>(r.fn, o, a * rs); st<float>(r.fn, o, b * rs, 128); tell(3 + 8 * nl);
    }
}
__global__ void __launch_bounds__(256) dq_reset_kernel(uint8_t* state_) {
    KRun& r = *(KRun*) state_;
    const u32 t = threadIdx.x, bad = ld<u32>(r.bad, 0);
    if (bad) for (u32 s = t; s < (u32) SLOT; s += 256u) st<long long>(r.mtag, s * 8, -1);
    if (t <= (u32) IN) st<u32>(r.ctl, t * sizeof(Ctl), 0u);
    __syncthreads();
    if (t == 0u) {
        if (bad) st<u32>(r.bad, 4, ld<u32>(r.bad, 4) + 1u);
        st<u32>(r.bad, 0, 0u);
    }
}
inline u32 segments(const LW* lw, const uint8_t* fc, Seg* seg, Pf* pfs) {
    int n = 0; u32 at = 0; auto q4 = [](int rows, int cols) { return (size_t) rows * cols / 2 + (size_t) rows * cols / 16; }; auto ph = [&](int p) { pfs[p] = Pf{at / (NG * PFW), (u32) n}; }; auto add = [&](const uint8_t* w, size_t b) { seg[n++] = {(unsigned long long) w, at, (u32) b}; at += (u32) ((b + 4095) / 4096); };
    ph(0); ph(1); add(fc, q4(N, TN)); ph(2); for (int l = 0; l < NL; ++l) { add(lw[l].k, q4(256, N)); add(lw[l].v, q4(256, N)); }
    for (int l = 0; l < NL; ++l) { const LW& w = lw[l]; const int p = 3 + 8 * l; ph(p); add(w.kp[0], q4(512, N)); ph(p + 1); add(w.q, q4(N, N)); add(w.k, q4(256, N)); add(w.v, q4(256, N)); ph(p + 2); add((const uint8_t*) w.k8, 2 * KEYS * 128); add((const uint8_t*) w.kf, 2 * KEYS * 16); add((const uint8_t*) w.v16, KEYS * 512); ph(p + 3); ph(p + 4); add(w.o, q4(N, N)); ph(p + 5); add(w.kp[1], q4(512, N)); ph(p + 6); add(w.gate, q4(I, N)); add(w.up, q4(I, N)); ph(p + 7); add(w.down, q4(N, I)); }
    ph(NPH - 1); ph(NPH); seg[n] = {0, ~0u, 0}; return at / (NG * PFW);
}

#ifdef __HIP_DEVICE_COMPILE__
#define HOST_WIDE
#else
#define HOST_WIDE __attribute__((target("avx2,fma,f16c")))
#endif
constexpr int NOTE_HEAD = 16, NOTE_ROPE = 2 * 8 * 128, NOTE = NOTE_HEAD + NOTE_ROPE + N, DRAFTS = 7, BEST = 16, RANK = 256;
constexpr size_t STATE = 40u << 20;

__global__ void __launch_bounds__(256) k_draft_open(const float* note_, float* here_, const float* mask_, float* h_) {
    const Gptr<const float> note = uni_g(note_), mask = uni_g(mask_);
    const Gptr<float> here = uni_g(here_), h = uni_g(h_);
    const int b = (int) blockIdx.x, t = (int) threadIdx.x;
    if (b < 8) {
        for (int c = t; c < N; c += 256) h[(size_t) b * N + c] = b ? mask[c] : note[NOTE_HEAD + NOTE_ROPE + c];
    } else {
        for (int c = (b - 8) * 256 + t; c < NOTE_HEAD + NOTE_ROPE; c += 256 * ((int) gridDim.x - 8)) here[c] = note[c];
    }
}

template <int D> __global__ void __launch_bounds__(256) k_draft_close(const float* fn_, const float* look_, const u32* err_, const float* logits_, float* out_, int rows, int words) {
    const int b = (int) blockIdx.x, t = (int) threadIdx.x, lane = t & 31, wave = rfl(t >> 5);
    if (!b && t < 16) st<u32>(out_, t * 4, ld<u32>(err_, t * 4));
    if (b < 8) {
        for (int k = 0; k < (rows ? 4 : 0); ++k) {
            const int rank = b * 32 + wave * 4 + k;
            float v[D] = {};
            for (u32 c = 0; c < N; c += 32) {
                const float w = ld<float>(look_, (rank * N + c + lane) * 4);
#pragma unroll
                for (int d = 0; d < D; ++d) v[d] = fmaf(w, ld<float>(fn_, ((d + 1) * N + c + lane) * 4), v[d]);
            }
            for (int d = 0; d < D; ++d) {
                const float s = ws32(v[d]);
                if (!lane) st<float>(out_, (16 + d * RANK + rank) * 4, s);
            }
        }
    } else {
        for (int at = (b - 8) * 256 + t; at < rows * words; at += 256 * ((int) gridDim.x - 8)) st<float>(out_, (16 + D * RANK + at) * 4, ld<float>(logits_, at * 4));
    }
}
#pragma clang diagnostic pop

struct DraftFile {
    const std::vector<char>& all;
    std::map<std::string, std::pair<uint64_t, uint64_t>> at;
    uint64_t base = 0;
    explicit DraftFile(const std::vector<char>& all_) : all(all_) {
        u32 size = 0, start = 0;
        if (all.size() >= 16) {
            std::memcpy(&size, all.data() + 8, 4);
            std::memcpy(&start, all.data() + 12, 4);
        }
        if (all.size() < 16 || std::memcmp(all.data(), "QWEN4D01", 8) || size > 1u << 20 || all.size() < 16 + (size_t) size) throw std::runtime_error("not a Qwen4 drafter file");
        std::istringstream lines(std::string(all.data() + 16, size));
        std::string name;
        uint64_t from, bytes;
        while (lines >> name >> from >> bytes) at[name] = {from, bytes};
        base = start;
    }
    const char* part(uint64_t from, uint64_t bytes) const {
        if (base + from + bytes > all.size()) throw std::runtime_error("the drafter file is short");
        return all.data() + base + from;
    }
    template <class T> std::vector<T> read(const std::string& name) const {
        const auto [from, bytes] = at.at(name);
        std::vector<T> v(bytes / sizeof(T));
        std::memcpy(v.data(), part(from, bytes), v.size() * sizeof(T));
        return v;
    }
};

struct Proposal {
    int count = 0;
    int token[DRAFTS]{};
    float prob[DRAFTS]{};
};

template <class M> struct Drafter {
    M& mem;
    hipStream_t stream;
    uint8_t* blob = nullptr;
    LW lw[NL]{};
    Run run{};
    float *note = nullptr, *here = nullptr, *back = nullptr, *mask = nullptr, *taps = nullptr, *logits = nullptr, *scale = nullptr;
    u32* codes = nullptr;
    const uint8_t* head = nullptr;
    std::vector<int> words;
    const float* look = nullptr;
    uint8_t *state = nullptr;
    size_t used = 0;
    std::vector<uint8_t> before, after;
    double inv[64];
    int epoch = 1, rows_per_round = B - 1;
    std::function<void(const float*, const float*, const u32*, int, int*, float*, float*)> find;
    int* found = nullptr;
    float* found_score = nullptr;
    u32 stood_back = 0, asked = 0;
    u32* done = nullptr;
    float* heads = nullptr;
    static constexpr int NOTES = 8;
    uint64_t noise_seed = 0;
    float noise_heat = 0;

    Drafter(M& m, hipStream_t s, const std::vector<char>& file, int rows = B - 1) : mem(m), stream(s), rows_per_round(rows) {
        const DraftFile f(file);
        const uint64_t own = f.at.at("host").first;
        blob = mem.template get<uint8_t>(own);
        mem.put(blob, f.part(0, own), own);
        words = f.template read<int>("words");
        before = f.template read<uint8_t>("before");
        after = f.template read<uint8_t>("after");
        const auto u8 = [&](const std::string& name) { return (const uint8_t*) blob + f.at.at(name).first; };
        const auto f32 = [&](const std::string& name) { return (const float*) u8(name); };
        state = mem.template get<uint8_t>(STATE);
        mem.zero(state, STATE);
        used = sizeof(Run);
        for (int l = 0; l < NL; ++l) {
            LW& w = lw[l];
            const std::string p = std::to_string(l) + ".";
            w.kp[0] = u8(p + "bend0");
            w.kp[1] = u8(p + "bend1");
            w.q = u8(p + "q");
            w.k = u8(p + "k");
            w.v = u8(p + "v");
            w.o = u8(p + "o");
            w.gate = u8(p + "gate");
            w.up = u8(p + "up");
            w.down = u8(p + "down");
            w.base[0] = f32(p + "base0");
            w.base[1] = f32(p + "base1");
            w.g_in = f32(p + "pre");
            w.g_post = f32(p + "post");
            w.g_next = l + 1 < NL ? f32(std::to_string(l + 1) + ".pre") : f32("norm");
            w.gq = f32(p + "qn");
            w.gk = f32(p + "kn");
            w.kring = zeros<float>(2 * SLOT * 128);
            w.vring = zeros<float>(2 * SLOT * 128);
            w.k8 = zeros<int8_t>(2 * KEYS * 128 + 4096);
            w.kf = zeros<float4>(2 * KEYS + 256);
            w.v16 = zeros<u32>(KEYS * 128 + 1024);
        }
        Seg seg[96]{};
        Pf pfs[NPH + 1]{};
        run.pfe = segments(lw, u8("fc"), seg, pfs);
        run.lw = keep(lw, NL);
        run.seg = keep(seg, 96);
        run.pfs = keep(pfs, NPH + 1);
        run.look = 48 * 256 / (NG * PFW);
        run.ctl = zeros<Ctl>(NPH + 4);
        run.err = zeros<u32>(16);
        run.bad = run.err + 4;
        run.fc = u8("fc");
        run.g_hidden = f32("hidden_norm");
        run.c8 = zeros<int8_t>(8 * TN);
        run.cd = zeros<float>(8 * 320);
        run.f8 = zeros<int8_t>(8 * N + 4096);
        run.fu = zeros<float>(8 * 64);
        run.fd = zeros<float>(8 * 64);
        run.h = zeros<float>(8 * N);
        run.fn = zeros<float>(8 * N);
        run.x8 = zeros<int8_t>(8 * N);
        run.y8 = zeros<int8_t>(8 * N);
        run.m8 = zeros<int8_t>(8 * I);
        run.xd = zeros<float>(8 * 64);
        run.yd = zeros<float>(8 * 64);
        run.md = zeros<float>(8 * 192);
        run.ps = zeros<float>(8 * 64);
        run.pc = zeros<float>(8 * 64);
        run.q8 = zeros<int8_t>(8 * N);
        run.qf = zeros<float4>(8 * 16);
        run.pm = zeros<float2>(NCH * 128);
        run.po = zeros<u32>(NCH * 128 * 64);
        const std::vector<long long> none(SLOT, -1);
        run.tag = keep(none.data(), SLOT);
        run.mtag = keep(none.data(), SLOT);
        run.eps = 1e-6f;
        run.window = 2048;
        note = mem.template shared<float>((size_t) NOTE * NOTES);
        heads = mem.template shared<float>(16 * NOTES);
        done = mem.template shared<u32>(8);
        back = mem.template shared<float>(16 + (size_t) rows * (RANK + words.size()));
        found = mem.template shared<int>(DRAFTS * (1 + BEST));
        found_score = mem.template shared<float>(DRAFTS * BEST);
        here = zeros<float>(NOTE);
        run.pos_ctx = (const int32_t*) here;
        run.np = (const int32_t*) here + 8;
        run.anchor_pos = (const int32_t*) here + 9;
        run.epoch = (const int32_t*) here + 10;
        run.rt_ctx = here + NOTE_HEAD;
        run.rt_blk = here + NOTE_HEAD + 8 * 128;
        mask = (float*) f32("mask");
        head = u8("head");
        logits = zeros<float>((size_t) B * words.size());
        codes = zeros<u32>(N / 4 * B);
        scale = zeros<float>(B);
        {
            const std::vector<float> v = f.template read<float>("look");
            look = keep(v.data(), v.size());
        }
        for (int i = 0; i < 64; ++i) inv[i] = std::pow(1e7, -(double) i / 64.);
        mem.put(state, &run, sizeof(run));
        mem.here();
        ok(hipDeviceSynchronize());
    }
    template <class T> T* zeros(size_t n) {
        used = (used + 255) / 256 * 256;
        T* p = (T*) (state + used);
        used += n * sizeof(T);
        if (used > STATE) throw std::runtime_error("the drafter's state is too small");
        return p;
    }
    template <class T> T* keep(const T* from, size_t n) {
        T* p = zeros<T>(n);
        mem.put(p, from, n * sizeof(T));
        return p;
    }
    void forget() { ++epoch; }
    std::array<std::pair<uint8_t*, size_t>, 2> rings() const {
        uint8_t *const first = (uint8_t*) lw[0].kring, *const tags = (uint8_t*) run.tag;
        return {{{first, (size_t) ((uint8_t*) run.lw - first)}, {tags, (size_t) ((uint8_t*) (run.mtag + SLOT) - tags)}}};
    }
    template <class... A> void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        kernel<<<blocks, threads, 0, stream>>>(args...);
    }
    static constexpr int STEP = 256;
    std::vector<double> near, far;
    void turns(std::vector<double>& to, int count, int step) const {
        to.resize((size_t) count * 128);
        for (int p = 0; p < count; ++p)
            for (int i = 0; i < 64; ++i) {
                double a = (double) p * step * inv[i];
                a -= 6.283185307179586476925286766559 * std::rint(a / 6.283185307179586476925286766559);
                to[(size_t) p * 128 + i] = std::cos(a);
                to[(size_t) p * 128 + 64 + i] = std::sin(a);
            }
    }
    HOST_WIDE void rope(int pos, float* to) {
        if (near.empty()) turns(near, STEP, 1);
        if ((size_t) (pos / STEP) * 128 >= far.size()) turns(far, pos / STEP + 257, STEP);
        const double *a = near.data() + (size_t) (pos % STEP) * 128, *b = far.data() + (size_t) (pos / STEP) * 128;
        for (int i = 0; i < 64; ++i) {
            to[i] = (float) (a[i] * b[i] - a[64 + i] * b[64 + i]);
            to[64 + i] = (float) (a[64 + i] * b[i] + a[i] * b[64 + i]);
        }
    }
    HOST_WIDE static float match(const std::vector<uint8_t>& from, int row, const float* seen) {
#ifndef __HIP_DEVICE_COMPILE__
        const uint8_t* p = from.data() + (size_t) row * (RANK / 32 * 18);
        const __m128i low = _mm_set1_epi8(15), eight = _mm_set1_epi8(8);
        __m256 sum = _mm256_setzero_ps();
        for (int k = 0; k < RANK / 32; ++k, p += 18, seen += 32) {
            uint16_t half;
            std::memcpy(&half, p, 2);
            const __m128i q = _mm_loadu_si128((const __m128i*) (p + 2)), a = _mm_sub_epi8(_mm_and_si128(q, low), eight), b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), low), eight);
            __m256 part = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), _mm256_loadu_ps(seen));
            part = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))), _mm256_loadu_ps(seen + 8), part);
            part = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), _mm256_loadu_ps(seen + 16), part);
            part = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))), _mm256_loadu_ps(seen + 24), part);
            sum = _mm256_fmadd_ps(part, _mm256_cvtph_ps(_mm_set1_epi16((short) half)), sum);
        }
        const __m128 four = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1)), two = _mm_add_ps(four, _mm_movehl_ps(four, four));
        return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 1)));
#else
        (void) from;
        (void) row;
        return seen[0];
#endif
    }
    void write(int slot, int pos0, int count, const float* anchor, bool draft) {
        float* const to = note + (size_t) slot * NOTE;
        int32_t* const w = (int32_t*) to;
        for (int i = 0; i < 8; ++i) {
            w[i] = pos0 + std::min(i, count - 1);
            rope(w[i], to + NOTE_HEAD + i * 128);
            if (draft) rope(pos0 + count + i, to + NOTE_HEAD + (8 + i) * 128);
        }
        w[8] = count;
        w[9] = pos0 + count;
        w[10] = epoch;
        if (anchor) std::memcpy(to + NOTE_HEAD + NOTE_ROPE, anchor, N * 4);
        _mm_sfence();
    }
    void clear() {
        mem.here();
        go(1, 256, dq_reset_kernel, state);
    }
    u32 launch(int slot, const float* taps_at, bool draft, bool cleared = false) {
        mem.here();
        go(17, 256, k_draft_open, note + (size_t) slot * NOTE, here, mask, run.h);
        if (!cleared) go(1, 256, dq_reset_kernel, state);
        go(NG, 256, dq_kernel, blob, state, taps_at, draft ? NL : 0);
        const int V = (int) words.size();
        if (draft && find) {
            find(run.fn, look, run.err, BEST, found, found_score, back);
        } else if (draft) {
            go(B, 8 * 32, k_quant_flat<N, B, 8, false>, run.fn + N, codes, (float*) nullptr, scale);
            go((V + 7) / 8, 256, k_proj_q6k<N, B>, head, codes, scale, logits, V);
        }
        if (find && !draft) go(1, 256, k_draft_close<DRAFTS>, run.fn, look, run.err, logits, heads + slot * 16, 0, 0);
        else if (!find) go(draft ? 8 + 64 : 1, 256, k_draft_close<B - 1>, run.fn, look, run.err, logits, draft ? back : heads + slot * 16, draft ? rows_per_round : 0, V);
        go(1, 32, relay::note_end, run.err, (tp::V*) done, ++asked);
        if (!cleared) (void) hipStreamQuery(stream);
        return asked;
    }
    bool settle(u32 ask, const float* first, int count = 1) {
        const double from = seconds();
        const volatile u32* const seen = done;
        for (u32 i = 1; (int) (seen[4] - ask) < 0; ++i) {
            _mm_pause();
            if (i % 65536) continue;
            mem.here();
            const hipError_t e = hipStreamQuery(stream);
            if (e != hipSuccess && e != hipErrorNotReady) ok(e);
            if (seconds() - from > 2. && (int) (seen[4] - ask) < 0) throw std::runtime_error("the drafter did not end in 2 s");
        }
        bool fine = true;
        for (int i = 0; i < count; ++i) {
            const u32* const e = (const u32*) (first + i * 16);
            if (e[0]) throw std::runtime_error("the drafter gave up at gate " + std::to_string(e[0] - 0x100u));
            if (e[4]) ++stood_back;
            fine &= !e[4];
        }
        return fine;
    }
    void context(const float* taps_at, int pos0, int count) {
        for (int i = std::max(0, count - 2048); i < count; i += 8 * NOTES)
            for (int tries = 0, wide = NOTES;; ++tries, wide = 1) {
                const int rings = (std::min(8 * NOTES, count - i) + 7) / 8;
                bool fine = true;
                for (int r = 0; r < rings; r += wide) {
                    const int n = std::min(wide, rings - r);
                    u32 ask = 0;
                    for (int s = 0; s < n; ++s) {
                        const int at = i + (r + s) * 8;
                        write(s, pos0 + at, std::min(8, count - at), nullptr, false);
                        ask = launch(s, taps_at + (size_t) at * TN, false);
                    }
                    fine &= settle(ask, heads, n);
                }
                if (fine) break;
                if (tries > 8) throw std::runtime_error("the drafter's groups never came in together");
            }
    }
    static void book(const std::vector<uint8_t>& from, int row, float* to) {
        const uint8_t* p = from.data() + (size_t) row * (RANK / 32 * 18);
        for (int k = 0; k < RANK / 32; ++k, p += 18) {
            _Float16 d;
            std::memcpy(&d, p, 2);
            for (int i = 0; i < 16; ++i) {
                to[k * 32 + i] = (float) d * (float) ((int) (p[2 + i] & 15) - 8);
                to[k * 32 + 16 + i] = (float) d * (float) ((int) (p[2 + i] >> 4) - 8);
            }
        }
    }
    static void best_of(const float* x, int count, int* id) {
        int n = 0, i = 0;
        const auto take = [&](int at) {
            if (n == BEST && x[at] <= x[id[n - 1]]) return;
            int k = n < BEST ? n++ : BEST - 1;
            for (; k && x[id[k - 1]] < x[at]; --k) id[k] = id[k - 1];
            id[k] = at;
        };
        for (; i < std::min(count, (int) BEST); ++i) take(i);
        for (; i + 32 <= count; i += 32) {
            float top = x[i];
            for (int j = 1; j < 32; ++j) top = std::max(top, x[i + j]);
            if (top > x[id[BEST - 1]])
                for (int j = 0; j < 32; ++j) take(i + j);
        }
        for (; i < count; ++i) take(i);
    }
    Proposal propose(const float* taps_at, int pos0, int count, int anchor, const float* anchor_emb) {
        for (int tries = 0;; ++tries) {
            write(0, pos0, count, anchor_emb, true);
            if (settle(launch(0, taps_at, true), back)) break;
            if (tries > 8) throw std::runtime_error("the drafter's groups never came in together");
        }
        return read(anchor, pos0 + count);
    }
    static constexpr float LEAN = 2.f;
    static float holds(float gap, float share, float most, float spread) {
        return 1.f / (1.f + std::exp(-(3.264f + .303f * std::min(gap, 20.f) + .112f * share - 3.411f * most - 2.159f * spread)));
    }
    static float settled(float sure) { return 1.f / (1.f + 1.297f * std::pow(std::max(1.f / sure - 1.f, 0.f), .86f)); }
    Proposal read(int anchor, int at) const {
        const int V = (int) words.size();
        Proposal r;
        r.count = rows_per_round;
        int last = anchor;
        for (int d = 0; d < r.count; ++d) {
            const float *all = back + 16 + (size_t) (B - 1) * RANK + (size_t) d * V, *view = back + 16 + (size_t) d * RANK;
            int id[BEST];
            float x[BEST];
            if (find) {
                const int n = found[d];
                if (n < 1 || n > BEST) {
                    r.count = d;
                    break;
                }
                for (int i = 0; i < BEST; ++i) {
                    id[i] = found[rows_per_round + d * BEST + std::min(i, n - 1)];
                    x[i] = i < n ? found_score[d * BEST + i] : -1e9f;
                }
            } else {
                best_of(all, V, id);
                for (int i = 0; i < BEST; ++i) x[i] = all[id[i]];
            }
            float seen[RANK], from[RANK], score[BEST];
            book(before, last, from);
            for (int k = 0; k < RANK; ++k) seen[k] = view[k] * from[k];
            int best = 0;
            for (int i = 0; i < BEST; ++i) {
                score[i] = x[i] + match(after, words[id[i]], seen);
                if (score[i] > score[best]) best = i;
            }
            if (noise_heat > 0) {
                const float top = score[best];
                float loudest = -INFINITY, second = -INFINITY, sum = 0, bend = 0;
                for (int i = 0; i < BEST; ++i) {
                    const float v = LEAN * noise_heat * (score[i] - top), w = std::exp(v);
                    if (w <= 0) continue;
                    sum += w;
                    bend += w * v;
                    const float loud = v + sched::gumbel(noise_seed, (uint32_t) (at + 1 + d), (uint32_t) words[id[i]]);
                    if (loud > loudest) {
                        second = loudest;
                        loudest = loud;
                        best = i;
                    } else second = std::max(second, loud);
                }
                const float all_of = std::log(sum);
                r.prob[d] = holds(loudest - second, LEAN * noise_heat * (score[best] - top) - all_of, 1 / sum, all_of - bend / sum);
            } else {
                float sum = 0;
                for (int i = 0; i < BEST; ++i) sum += std::exp(score[i] - score[best]);
                r.prob[d] = settled(1.f / sum);
            }
            r.token[d] = last = words[id[best]];
        }
        return r;
    }
};
}
