#pragma once
namespace strata::kernels::side::pp40 {
using namespace lp2;
enum { Q_ZB, Q_ZX, Q_ZG, Q_BELL, Q_XQ, Q_GU, Q_DN };
constexpr int HOTL = 8 + DP + 64 * 144, ZJ = 40, DJ = 40, NXT = HOTL + 10, TW = HOTL + 11;
 constexpr int XJ(int T) { return (9 * T + 3) / 4; }
struct Args {
    const int32_t* res;
    const uint8_t* base; const unsigned long long* slot_off; long long blob, up_off, down_off;
    const float* hx; const Q81* hxq; const int32_t* hids; const float* hw; const u32* seq;
    float* ymiss; u32* flag; u32* herr;
    const uint8_t* wz; const Q81* hzx; _Float16* hz; const u32* zseq; u32* zflag;
    u32 ring, zq8, zbytes, zj; const u32* hot;
    u32 vn;
    u32 zst, zof;
    u32 skip;
    const uint8_t* map;
};
struct Run {
    const Args* tab; Ctl* ctl; u32* err;
    Q81 *xq, *hq; uint4* rec; float* w; int32_t* lead;
    float* pl; u32* hotd; u32 tag; int hotn;
    unsigned long long timeout;
    int s0, s1, T, f16, groups;
    const u32* any; u32 hn[2];
    u32* dbg;
};
#ifdef PP_DBG
__device__ __forceinline__ u32 mtc() { unsigned long long v; asm volatile("s_memtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory"); return (u32) v; }
#define PP_ADD(k, v) (void) __hip_atomic_fetch_add(run.dbg + 144 + T * 8 + (k), (u32) (v), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
#endif
typedef const __attribute__((address_space(4))) Args PA;
typedef const __attribute__((address_space(4))) Run PRun;
__device__ __forceinline__ u32 sld1(const void* p) { u32 v; asm volatile("s_load_dword %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory"); return v; }
#define PP_SIG int tid, int s_, int job_, PRun* run_, LF* lds_
#define PP_ARG tid, s_, job_, run_, lds_
#define PP_FN static __device__ __attribute__((noinline, minsize, not_tail_called))
#define PP_PRO const int step = rfl(s_), job0 = rfl(job_), lane = tid & 31, wave = rfl(tid >> 5); PRun& run = *(PRun*) rflp(run_); PA& a = ((PA*) run.tab)[step >> 3]; const int T = rfl(((int*) lds_)[TW]); float* lds = (float*) lds_ + 8; (void) job0; (void) lane; (void) wave; (void) a; (void) T; (void) lds;
#define PP_XQ (run.xq + ((step >> 3) & 1) * 512)
#define PP_GATE { const int g_ = hop(&gate, PP_ARG); if (g_ != -1) return g_; }

PP_FN int gate(PP_SIG) {
    const int s = rfl(s_); int* sd = (int*) lds_;
    if (tid < 32) {
        PRun& r = *(PRun*) rflp(run_); Ctl* ctl = r.ctl; const int p = s & 7, back = p == Q_ZB ? 2 : p == Q_BELL && (r.s0 & 7) ? 5 : 1; const u32 need = (u32) XJ(rfl(sd[TW])); int dec = -1, J = 0; u32 spin = 0, since = 0; const u32 zj_ = ((PA*) r.tab)[(s - back) >> 3].zj, zjn = zj_ ? zj_ : (u32) ZJ;
#pragma nounroll
        for (;;) {
            const uint4 v = sld4(ctl + s - back); bool ok; const int bp = (s - back) & 7;
            if (p == Q_XQ || p == Q_ZX) ok = v.w != 0u;
            else if (p == Q_ZG) ok = v.y >= need;
            else if (p == Q_GU) ok = v.y >= need && sld4(ctl + s - 2).y != 0u;
            else if (p == Q_DN) ok = v.y >= v.z;
            else ok = v.y >= (back == 1 ? zjn : (u32) DJ);
            if (ok) break;
            if (spin > (p == Q_BELL || p == Q_ZB ? 8u : 300u) && v.x < (bp == Q_DN ? (u32) DJ : bp == Q_ZG ? zjn : bp == Q_GU ? v.z : bp == Q_XQ || bp == Q_ZX ? need : 1u)) { dec = s - back; break; }
            if (tid == 0 && spin == 0u) *(volatile LI*) ((LI*) lds_ + 4) = 2;
            if ((++spin & 255u) == 0u) { const u32 t = (u32) rtc(); if (spin == 256u) since = t; if (sld1(r.err) != 0u || t - since > 130000000u) { dec = -2; break; } }
        }
        if (p == Q_GU) J = (int) sld4(ctl + s).z;
        if (tid == 0) { sd[0] = dec; sd[2] = J; *(volatile LI*) ((LI*) lds_ + 4) = 1; }
    } else if (tid < 64 && (s & 7) != Q_DN && (s & 7) != Q_BELL && (s & 7) != Q_ZB) {
        PRun& r = *(PRun*) rflp(run_); const int p = s & 7, l = (s >> 3) - (p < Q_BELL), lane = tid & 31, G = r.groups; PA &a = ((PA*) r.tab)[l < 0 ? 0 : l], &b = ((PA*) r.tab)[l + 1]; const bool own = a.map != nullptr; const u32* hp = p > Q_BELL ? (own ? r.hotd + (l & 1) * 16 : a.hot) : nullptr; const uint8_t* wz = b.wz;
        int f = 0;
        if (hp != nullptr || wz != nullptr)
#pragma nounroll
            do f = rfl(*(volatile LI*) ((LI*) lds_ + 4)); while (f == 0);
        if (f == 2) { u32* hl = reinterpret_cast<u32*>(sd) + HOTL; int i = rfl(sd[5]), j = rfl(sd[3]), k = -1; const uint8_t* w = nullptr; const int g = rfl(sd[7]);
            int seen = l;
            if (rfl(sd[6]) != l) { i = j = 0; u32 x = 0; if (hp && own) { const u32 want = r.tag + (u32) l; u32 c = 0;
#pragma nounroll
                    do { c = (u32) rfl((int) *(const volatile u32*) hp); if (c >> 8 == want) break; } while (rfl(*(volatile LI*) ((LI*) lds_ + 4)) == 2);
                    if (c >> 8 != want) { seen = -3; hp = nullptr; } else { inv(); x = ld<u32>(hp, (lane < 9 ? lane : 0) * 4); if (lane == 0) x &= 255u; } }
                else if (hp) x = ld<u32>(hp, (lane < 9 ? lane : 0) * 4);
                if (lane < 9) hl[lane] = x; }
            if (hp) { const u32 h = *reinterpret_cast<volatile u32*>(hl + (lane < 9 ? lane : 0)); const int n = (int) __builtin_amdgcn_readlane(h, 0) * 16, C = (int) (a.blob >> 12);
#pragma nounroll
                for (; i < n && rfl(*(volatile LI*) ((LI*) lds_ + 4)) == 2; ++i) {
                    if (i >> 4 != k) { k = i >> 4; const u32 e = (__builtin_amdgcn_readlane(h, 1 + (k >> 2)) >> (8 * (k & 3))) & 255u; const int slot = rfl(ld<int>(a.res, e * 4)); w = slot < 0 ? nullptr : a.base + (a.slot_off ? ((const __attribute__((address_space(4))) unsigned long long*) a.slot_off)[slot] : (unsigned long long) slot * a.blob); }
                    const int c = g + (i & 15) * G; if (w == nullptr || c >= C) continue;
                    const u32 v = *reinterpret_cast<const volatile u32*>((const char*) (GM*) w + (size_t) (u32) (c * 4096 + lane * 128)); asm volatile("" :: "v"(v)); } }
            if (wz) { const int C = (int) (b.zbytes >> 12);
#pragma nounroll
                for (; g + j * G < C && rfl(*(volatile LI*) ((LI*) lds_ + 4)) == 2; ++j) { const u32 v = *reinterpret_cast<const volatile u32*>((const char*) (GM*) wz + (size_t) (u32) ((g + j * G) * 4096 + lane * 128)); asm volatile("" :: "v"(v)); } }

#ifdef PP_DBG
            if (lane == 0 && hp) (void) __hip_atomic_fetch_add(r.dbg + sd[TW] * 8 + 4, (u32) (i - (rfl(sd[6]) == l ? sd[5] : 0)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
            if (lane == 0) { sd[5] = i; sd[3] = j; sd[6] = seen; } } }
    lbar(); const int d = rfl(sd[0]); lbar(); if (tid == 0) sd[4] = 0;
    inv();
    return d;
}

PP_FN int bell(PP_SIG) {
    PP_PRO int* sd = (int*) lds_; const int i = tid, n = 8 * T; Ctl* ctl = run.ctl + step; const bool zb = (step & 7) == Q_ZB;
    if (step != run.s0) {
        PP_GATE
#ifdef PP_DBG
        if (i == 0 && (run.s0 & 7) == Q_ZB) { const int bk = zb ? 5 : 3, k4 = zb ? 4 : 6;
            (void) __hip_atomic_fetch_add(run.dbg + 72 + T * 8 + k4, (u32) rtc() - *(volatile u32*) &run.ctl[step - bk].pad[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); (void) __hip_atomic_fetch_add(run.dbg + 72 + T * 8 + k4 + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        if (i == 0 && !zb) { (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 3, (u32) rtc() - *(volatile u32*) &run.ctl[step - 8].pad[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); for (int k = 0; k < 4; ++k) (void) __hip_atomic_fetch_add(run.dbg + 72 + T * 8 + k, *(volatile u32*) &run.ctl[step - 8 + k].pad[2], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
#endif
        if (i == 0) { const int z = !zb && (run.s0 & 7) == Q_ZB; PA& b = ((PA*) run.tab)[(step >> 3) - 1 + z]; *(volatile u32*) (z ? b.zflag : b.flag) = b.ring; vsc(); }
    }
    if (step == run.s1) return -1;
    if (wave == 0) {
        const unsigned long long t0 = rtc(), lim = run.timeout; const u32 want = a.ring, *sq = zb ? a.zseq : a.seq; int dec = -1;
#pragma nounroll
        for (;;) { inv(); const u32 q = (u32) rfl((int) *(const volatile u32*) sq); if (q == 0xffffffffu) { dec = -2; break; } if (q >= want) break; if (rtc() - t0 > lim) { dec = -2; break; } }
#ifdef PP_DBG
        if (i == 0) { const u32 t1 = (u32) rtc(); *(volatile u32*) &ctl->pad[1] = t1; if (step != run.s0) (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 2, t1 - (u32) t0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 5, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
#endif
        if (i == 0) { sd[0] = dec; if (dec == -1) ctl->pad[0] = 1u; else { *(volatile u32*) run.err = 0x2000u + (u32) step; *(volatile u32*) a.herr = 1u; } }
    }
    lbar(); const int d = rfl(sd[0]); lbar();
    if (d != -1 || zb) return d;
    inv();
    float* sw = lds + 64; u32 *occ = reinterpret_cast<u32*>(lds) + 128, *led = reinterpret_cast<u32*>(lds) + 640;
    u32 e = 0; float w = 0.f; int slot = -1;
    if (i < n) { e = ld<u32>(a.hids, i * 4); w = ld<float>(a.hw, i * 4); const u32 no = a.skip ? ld<u32>(a.hids, (64 + i) * 4) & a.skip : 0u;     if (e >= 256u) e = 0; else if (!no) slot = ld<int>(a.res, e * 4); sw[i] = w; occ[e * 2] = 0; occ[e * 2 + 1] = 0; }
    if (i < 4) led[i] = 0;
    lbar();
    if (slot >= 0) (void) __hip_atomic_fetch_or(occ + e * 2 + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    lbar();
    unsigned long long m = 0; bool first = false;
    if (slot >= 0) { m = occ[e * 2] | (unsigned long long) occ[e * 2 + 1] << 32; first = __builtin_ctzll(m) == i;
        (void) __hip_atomic_fetch_or(led + 2 + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        if (first) { (void) __hip_atomic_fetch_or(led + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        } }
    lbar();
#ifdef PP_DBG
    { const int l = step >> 3; const u32* hp = a.map ? run.hotd + (l & 1) * 16 : a.hot; u32* q = reinterpret_cast<u32*>(lds) + 700; if (hp && i < 9) q[i] = *(const volatile u32*) (hp + i); lbar();
      if (hp && first) { u32 n = q[0]; if (a.map) n = n >> 8 == run.tag + (u32) l ? n & 255u : 0u; u32 hit = 0;
#pragma nounroll
          for (u32 k = 0; k < n; ++k) if (((q[1 + (k >> 2)] >> (8 * (k & 3))) & 255u) == e) hit = 1;
          (void) __hip_atomic_fetch_add(run.dbg + T * 8, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 1, hit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); } lbar(); }
#endif
    const unsigned long long L = led[0] | (unsigned long long) led[1] << 32, P = led[2] | (unsigned long long) led[3] << 32;
    if (first) { const unsigned long long q = (unsigned long long) a.base + (a.slot_off ? a.slot_off[slot] : (unsigned long long) slot * a.blob); run.rec[__builtin_popcountll(L & ((1ull << i) - 1))] = make_uint4((u32) q, (u32) (q >> 32), (u32) m, (u32) (m >> 32)); }
    if (slot >= 0) { const int ld0 = (i & ~7) + __builtin_ctz((u32) (P >> (i & ~7)) & 0xffu); run.w[i] = w / sw[ld0]; if (run.f16 & 2) {} else if (i != ld0) st<u32>(a.ymiss, (u32) i * 8192u, PEER_SKIP); else if (run.f16) st<u32>(a.ymiss, (u32) i * 8192u + 4096u, PEER_HALF); }
    if (i < 8) { const u32 tm = i < T ? (u32) (P >> (i * 8)) & 0xffu : 0u; run.lead[i] = tm ? i * 8 + __builtin_ctz(tm) : -1; }
    if (i == 0) { const u32 E = __builtin_popcountll(L); run.rec[64] = make_uint4(E, 0, (u32) P, (u32) (P >> 32)); ctl[2].J = 8 * E; }
    return -1;
}

PP_FN void pred(PP_SIG) {
    PP_PRO int* sd = (int*) lds_; const int l = step >> 3, r0 = job0 * 32 + wave * 4; const uint8_t* m = a.map; const Q81* x = run.xq + (~l & 1) * 512; float* P = run.pl;
    { uint4 w[4][4]; const float4 sc = ld<float4>(m, 256 * 2048 + r0 * 4), of = ld<float4>(m, 256 * 2048 + 1024 + r0 * 4);
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i >> 2][i & 3] = ld<uint4>(m, (u32) (r0 + (i >> 2)) * 2048 + lane * 64, (i & 3) * 16);
#pragma nounroll
        for (int t = 0; t < T; ++t) { const u32 o = (u32) (t * 64 + lane * 2) * 36; const uint4 a0 = ld<uint4>(x, o, 4), a1 = ld<uint4>(x, o, 20), b0 = ld<uint4>(x, o, 40), b1 = ld<uint4>(x, o, 56); const float da = (float) ld<_Float16>(x, o), db = (float) ld<_Float16>(x, o, 36); float v[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = ws32((float) dot32(w[r][0], w[r][1], a0, a1) * da + (float) dot32(w[r][2], w[r][3], b0, b1) * db);
            if (lane == 0) st<float4>(P, (u32) (t * 256 + r0) * 4, make_float4(v[0] * sc.x + of.x, v[1] * sc.y + of.y, v[2] * sc.z + of.z, v[3] * sc.w + of.w)); } }
    sbar();
    if (tid == 0) sd[0] = __hip_atomic_fetch_add(&run.ctl[step].pad[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 7u;
    lbar(); const int last = rfl(sd[0]); lbar(); if (!last) return;
    inv(); u32* hd = run.hotd + (l & 1) * 16;

    auto cut = [&](const float (&v)[8], float lo, float hi, int k) {
#pragma nounroll
        for (int it = 0; it < 12; ++it) { const float c = .5f * (lo + hi); int n = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) n += __builtin_popcount(__builtin_amdgcn_ballot_w32(v[i] > c));
            if (n > k) lo = c; else hi = c; }
        return hi; };
    if (wave < T) { float v[8], M = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = ld<float>(P, (u32) (wave * 256 + lane * 8) * 4, i * 4); M = fmaxf(M, v[i]); }
        M = wmax32(M); const float th = cut(v, M - 40.f, M, 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) lds[wave * 256 + lane * 8 + i] = v[i] - th; }
    lbar(); float s = -1e30f;
    if (ld<int>(a.res, tid * 4) >= 0)
#pragma nounroll
        for (int t = 0; t < T; ++t) s = fmaxf(s, lds[t * 256 + tid]);
    lbar(); lds[tid] = s; if (tid < 8) lds[256 + tid] = 0.f; lbar();
    if (wave == 0) { const int hn = (int) (run.hn[(T - 1) >> 2] >> (8 * ((T - 1) & 3))) & 255; float v[8], M = -1e30f, up = 1e30f; int n = 0; uint8_t* id = reinterpret_cast<uint8_t*>(lds + 256);
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = lds[lane * 8 + i]; M = fmaxf(M, v[i]); }
        M = wmax32(M);
#pragma nounroll
        for (int k = 1; k <= 3; ++k) { const float th = cut(v, M - 40.f, M + .001f, hn * k / 3);
#pragma unroll
            for (int i = 0; i < 8; ++i) { const u32 q = __builtin_amdgcn_ballot_w32(v[i] > th && v[i] <= up); const int at = n + __builtin_amdgcn_mbcnt_lo(q, 0u); if ((q >> lane) & 1u && at < 32) id[at] = (uint8_t) (lane * 8 + i); n += __builtin_popcount(q); }
            up = th; }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); if (lane < 8) st<u32>(hd, 4 + lane * 4, __float_as_uint(*reinterpret_cast<volatile float*>(lds + 256 + lane))); vsc();
        if (lane == 0) *(volatile u32*) hd = (run.tag + (u32) l) << 8 | (u32) (n < 32 ? n : 32); }
    lbar();
}

PP_FN int xq_job(PP_SIG) {
    PP_PRO PP_GATE
    const u32 i = (u32) job0 * 256 + tid; Q81* xq = PP_XQ; const Q81* h = (step & 7) == Q_ZX ? a.hzx : a.hxq; if (i < 576u * T) st<u32>(xq, i * 4, ld<u32>(h, i * 4));
    return -1;
}

__device__ __forceinline__ u32 zq0(u32 team, u32 k) { return (team * k * 52429u) >> 18; }
template <int FMT, int T> PP_FN int zg(PP_SIG) {
    const int step = rfl(s_), job = rfl(job_), lane = tid & 31, wave = rfl(tid >> 5); PRun& run = *(PRun*) rflp(run_); PA& a = ((PA*) run.tab)[step >> 3]; float* lds = (float*) lds_ + 8;
    if (a.zbytes == 0u) return -1;
    const u32 many = a.zj > (u32) ZJ ? a.zj : 0u, vn = a.vn, zk = 64u + (vn >> 6), zi = (1u << 22) / zk + 1u, zs = a.zst ? a.zst : many || vn ? 8192u : 4096u, zo = a.zof; if (many && (u32) job >= many) return -3;
    constexpr int U = 2, RR = 40; constexpr u32 SB = FMT == 13 ? 176 : 272, rb = 8 * SB;
    const int slab = wave & 1, grp = wave >> 1, q0 = rfl((int) zq0(job * 4 + grp, zk)), q1_ = rfl((int) zq0(job * 4 + grp + 1, zk)), sub = lane & 7, sb = slab * 4 + (lane >> 3); const uint8_t* w = a.wz;
    auto rows = [&](int q, Raw* raw) { const u32 o = (u32) (q * U) * rb + sb * SB; raw[0] = get<FMT>(w, o, sub); if constexpr (FMT == 13) raw[1] = get<FMT>(w, o, sub, rb); else raw[1] = get<FMT>(w, o + rb, sub); };
    Raw raw[U]; rows(q0, raw);
    PP_GATE
    int nj = 0; if (many && tid == 0) nj = (int) __hip_atomic_fetch_add(&run.ctl[step].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    XR<T> x; loadx<FMT>(x, PP_XQ, sub, [&](int t) { return (u32) (t * 64 + sb * 8) * 36; });
    walk<FMT, T, U>(raw, x, sub, lane, q0, q1_, rows, lds + wave * RR * T);
    lbar();
    const u32 R0 = rfl((int) zq0(job * 4, zk)) * 2, R1 = rfl((int) zq0(job * 4 + 4, zk)) * 2; _Float16* zh = a.hz;
#pragma nounroll
    for (u32 k = wave; k < 6u * T; k += 8) { const u32 t = (k * 43) >> 8, row = ((R0 >> 5) + k - 6 * t) * 32 + lane; if (row < R0 || row >= R1) continue;
        const u32 tm = (5 * (row >> 1) + 4) * zi >> 22, to = row < 4096u ? row : row + 4096u - vn; const float* l = lds + (tm - job * 4) * 2 * RR * T + (row - 2 * zq0(tm, zk)) * T + t; st<_Float16>(zh, (t * zs + zo + to) * 2, (_Float16) fin(l[0] + l[RR * T])); }
    if (many && tid == 0) ((int*) lds_)[NXT] = nj;
    return -1;
}

PP_FN int gu_job(PP_SIG) {
    PP_PRO PP_GATE if (job0 >= rfl(((int*) lds_)[2])) return -3;
#ifdef PP_DBG
    const u32 c0_ = mtc(), t0_ = (u32) rtc(); u32 t1_ = 0, t2_ = 0;
#endif
    const u32 job = job0; int nj = 0; if (tid == 0) nj = (int) __hip_atomic_fetch_add(&run.ctl[step].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    constexpr int U = 4, rb = 8 * 136; const int b = job & 7, grp = wave >> 2, sub = lane & 7, sb = (wave & 1) * 4 + (lane >> 3);
    const uint4 e4 = rfl4(ld<uint4>(run.rec, (job >> 3) * 16)); const uint8_t* w = (const uint8_t*) (e4.x | (unsigned long long) (e4.y & 0xffffu) << 32); const u32 w0 = ((wave & 2) ? (u32) a.up_off : 0u) + (b * 64 + grp * 32) * rb + sb * 136;
    const Q81* xq = PP_XQ; Q81* hq = run.hq; unsigned long long m = e4.z | (unsigned long long) e4.w << 32;
#pragma nounroll
    do {
        if (!(m & (m - 1))) {
            gu_single(xq, hq, w, w0, __builtin_ctzll(m), b, sb, wave, lane, lds);
            break;
        }
        if (T >= 3 && __builtin_popcountll(m) >= 3) {
            int e[4], n_act = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) { if (m) { e[k] = __builtin_ctzll(m); m &= m - 1; ++n_act; } else e[k] = e[n_act - 1]; }
#ifdef PP_DBG
            if (!t1_) t1_ = (u32) rtc();
#endif
            h_gu_walk23_3_nc4(xq, sub, sb, lane, e, w, w0, lds + wave * 128);
#ifdef PP_DBG
            if (!t2_) t2_ = (u32) rtc();
#endif
            lbar();
            const int k = wave >> 1, g = wave & 1;
            if (k < n_act) { const float* l = lds + g * 512 + lane * 4 + k; q81(hq, e[k] * 16 + b * 2 + g, nsilu(l[0] + l[128]) * (l[256] + l[384]), lane); }
            lbar();
            continue;
        }
        int e[2], n_act = 1;
        e[0] = __builtin_ctzll(m); m &= m - 1;
        if (m) { e[1] = __builtin_ctzll(m); m &= m - 1; n_act = 2; } else e[1] = e[0];
#ifdef PP_DBG
        if (!t1_) t1_ = (u32) rtc();
#endif
        h_gu_walk23_3_nc2(xq, sub, sb, lane, e, w, w0, lds + wave * 64);
#ifdef PP_DBG
        if (!t2_) t2_ = (u32) rtc();
#endif
        lbar();
        if (wave < 4) { const int k = wave >> 1, g = wave & 1; if (k < n_act) { const float* l = lds + g * 256 + lane * 2 + k; q81(hq, (k ? e[1] : e[0]) * 16 + b * 2 + g, nsilu(l[0] + l[64]) * (l[128] + l[192]), lane); } }
        lbar();
    } while (m);
    if (tid == 0) ((int*) lds_)[NXT] = nj;
#ifdef PP_DBG
    { const u32 t3 = (u32) rtc(), c3 = mtc(); if (tid == 0) { PP_ADD(0, 1); PP_ADD(1, t3 - t0_); PP_ADD(2, t1_ - t0_); PP_ADD(3, t2_ - t1_); PP_ADD(4, c3 - c0_); } }
#endif
    return -1;
}

PP_FN int down(PP_SIG) {
    PP_PRO const int job = job0;
    constexpr int U = 4, LS = 64; const int n = job < 16 ? 56 : 48, jb = job < 16 ? job * 56 : 128 + job * 48, wb = wave * 8; const bool on = wb < n;
    const int sub = lane & 7, sb = (lane >> 3) & 1, hi = lane >> 4, l15 = lane & 15, row = jb + wb + hi, dim = wb + 2 * l15 + hi; const bool wr = l15 < U; F8 ac = 0.f;
    float* lw = lds + LS * 8; int* ll = reinterpret_cast<int*>(lds) + LS * 8 + 64; uint4* lr = reinterpret_cast<uint4*>(lds + LS * 8 + 72); const uint4* rec = run.rec;

    const uint4 h4 = rfl4(ld<uint4>(rec, 64 * 16)), q64 = ld<uint4>(rec, (tid & 63) * 16); uint4 r3[3]; r3[0] = ld<uint4>(rec, 0); r3[1] = ld<uint4>(rec, 16); r3[2] = ld<uint4>(rec, 32); const int E = on ? (int) h4.x : 0; const u32 off = (u32) a.down_off + row * 288 + sb * 144; unsigned long long mk[3] = {0, 0, 0}; W12 w[3];
    if (E) {
#pragma unroll
        for (int g = 0; g < 3; ++g) { const uint4 q = rfl4(r3[g]); mk[g] = q.z | (unsigned long long) q.w << 32; } }
    if (tid < 64) lr[tid] = make_uint4(q64.x, q64.y & 0xffffu, q64.z, q64.w);
    if (tid < 8 * T) lw[tid] = ld<float>(run.w, tid * 4);
    if (tid < 8) ll[tid] = ld<int>(run.lead, tid * 4);
    PP_GATE
#ifdef PP_DBG
    const u32 t0_ = (u32) rtc();
#endif
    u32* hid = reinterpret_cast<u32*>(lds + DP); if (h4.x) hid_all(run.hq, h4.z | (unsigned long long) h4.w << 32, hid, lane, wave);
    lbar();
    if (E) { w12_first<U>(w, lr, E, off, opq(off + 16u * (u32) sub)); dn_walk3<U>(ac, E, mk[0], mk[1], mk[2], w, lr, hid, off, lane, [&](int i) { return lw[i]; }); }
#pragma nounroll
    for (int t = 0; t < T; ++t) { const float y = ac[t]; if (wr && on) lds[t * LS + dim] = y; }
    lbar();
    float* ym = a.ymiss; const bool half = run.f16 != 0;
#ifdef PP_DBG
    { const u32 t3 = (u32) rtc(); if (tid == 0) { PP_ADD(5, t3 - t0_); PP_ADD(7, 1); } }
#endif
#pragma nounroll
    for (u32 c = wave; c < 4u * T; c += 8) { const u32 t = c >> 2, d = ((jb >> 5) + (c & 3)) * 32 + lane; const int ld0 = ll[t]; if (ld0 < 0 || d < (u32) jb || d >= (u32) (jb + n)) continue; const float y = lds[t * LS + d - jb];
        if (half) st<_Float16>(ym, (u32) ld0 * 8192u + d * 2, (_Float16) fin(y)); else st<float>(ym, (u32) ld0 * 8192u + d * 4, y); }
    return -1;
}

__global__ void __launch_bounds__(256) __attribute__((minsize)) peer_kernel(Run) {
    __shared__ float lds[HOTL + 12]; int* sd = reinterpret_cast<int*>(lds); const int tid = threadIdx.x;
    PRun* run = (PRun*) __builtin_amdgcn_kernarg_segment_ptr(); PRun& r = *run; LF* l3 = (LF*) lds; Ctl* ctl = r.ctl; const int s0 = r.s0, s1 = r.s1, first = s0 & 7;
    auto claim = [&](int s) { int j = 0; if (tid == 0) j = (int) __hip_atomic_fetch_add(&ctl[s].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return j; };
    auto cast = [&](int v) { if (tid == 0) sd[1] = v; lbar(); v = rfl(sd[1]); lbar(); return v; };
    if (tid < 5) sd[3 + tid] = tid == 3 ? -2 : tid == 4 ? (int) blockIdx.x : 0;
    if (tid == 0) { sd[TW] = r.T; sd[0] = 0; } lbar();
    if (r.T == 0) {
        if (tid == 0) { u32 *w = &ctl[(s1 & ~7) + 7].next, v = 0; const unsigned long long t0 = rtc();
            if (blockIdx.x == 0) {
#pragma nounroll
                do { inv(); v = *(const volatile u32*) r.any; } while (v == 0u && rtc() - t0 < r.timeout); if (v == 0u) v = 255u; *(volatile u32*) w = v; }
            else
#pragma nounroll
                do { __builtin_amdgcn_s_sleep(1); v = __hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); } while (v == 0u && rtc() - t0 < 2 * r.timeout);
            if (v == 0u) v = 255u;
            sd[TW] = (int) v; *(volatile LI*) ((LI*) l3) = 1; }
        else if (tid >= 32 && tid < 64) { PA& a = ((PA*) r.tab)[0]; const uint8_t* wz = a.wz; const int C = wz ? (int) (a.zbytes >> 12) : 0, G = r.groups, lane = tid & 31;
#pragma nounroll
            for (int c = blockIdx.x; c < C && rfl(*(volatile LI*) ((LI*) l3)) == 0; c += G) { const u32 v = *reinterpret_cast<const volatile u32*>((const char*) (GM*) wz + (size_t) (u32) (c * 4096 + lane * 128)); asm volatile("" :: "v"(v)); } }
        lbar(); }
    const int T = rfl(sd[TW]); lbar(); if (T > 8) return;
    int s = s0, job = cast(claim(s)), held = -1, rs = -1, rj = 0, rh = -1; auto jobs = [T](int p) { return p == Q_BELL || p == Q_ZB ? 1 : p == Q_XQ || p == Q_ZX ? XJ(T) : p == Q_ZG ? ZJ : DJ; }; const bool zmany = ((PA*) r.tab)[0].zj > (u32) ZJ || ((PA*) r.tab)[1].zj > (u32) ZJ;
#pragma nounroll
    for (;;) {
        const int p = s & 7, after = s + (p == Q_DN ? 2 + first : 1); const bool mu = p == Q_GU || (zmany && p == Q_ZG && ((PA*) r.tab)[s >> 3].zj > (u32) ZJ);
        if (mu || job < jobs(p)) {
            int nx = held, c = -3; const int f = (int) opqs((u32) p); const bool ahead = held < 0 && !mu && p != Q_BELL && p != Q_ZB; if (ahead) nx = claim(after);
            if (f == Q_BELL || f == Q_ZB) c = bell(tid, s, job, run, l3);
            if (f == Q_XQ || f == Q_ZX) c = xq_job(tid, s, job, run, l3);
            if (f == Q_ZG) switch (T) {
#if LP_FP == 8
#define PP_Z(t) case t: if (((PA*) r.tab)[s >> 3].zq8) c = zg<8, t>(tid, s, job, run, l3); else c = zg<13, t>(tid, s, job, run, l3); break;
#else
#define PP_Z(t) case t: c = zg<13, t>(tid, s, job, run, l3); break;
#endif
                PP_Z(1) PP_Z(2) PP_Z(3) PP_Z(4) PP_Z(5) PP_Z(6) PP_Z(7) PP_Z(8) default: break;
#undef PP_Z
            }
            if (f == Q_GU) c = gu_job(tid, s, job, run, l3);
            if (f == Q_DN) c = down(tid, s, job, run, l3);
            c = rfl(c);
            if (c == -1) { sbar();
#ifdef PP_DBG
                { const u32 t = (u32) rtc(); if (tid == 0) (void) __hip_atomic_fetch_max(&ctl[s].pad[2], t - *(volatile u32*) &ctl[(s & ~7) + Q_BELL].pad[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
#endif
                if (tid == 0) (void) __hip_atomic_fetch_add(&ctl[s].done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
            if (ahead) held = cast(nx);
            if (c == -2) { if (tid == 0) (void) __hip_atomic_fetch_or(r.err, 0x10000u + (u32) s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return; }
            if (c >= 0) {
                const int j = cast(claim(c)); if (j < ((c & 7) == Q_GU || (zmany && (c & 7) == Q_ZG && ((PA*) r.tab)[c >> 3].zj > (u32) ZJ) ? 0x7fffffff : jobs(c & 7))) { rs = s; rj = job; rh = held; s = c; job = j; held = 0x7fffffff; }
                continue; }
            if (mu && c == -1) { job = rfl(*(volatile LI*) ((LI*) l3 + NXT)); lbar(); continue; }
            if (rs >= 0) { s = rs; job = rj; held = rh; rs = -1; continue; }
        }
        if (s == s1) return;
        s = after;
        if ((s & 7) == Q_XQ && ((PA*) r.tab)[s >> 3].map != nullptr) {
            int j = 0; if (tid == 0) j = (int) __hip_atomic_fetch_add(&ctl[s].J, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); j = cast(j); if (j < 8) pred(tid, s, j, run, l3); }
        job = held < 0 ? cast(claim(s)) : held; held = -1;
    }
}
template <int D> __global__ void peer_zero(u32* p, int n, u32* err) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) { reinterpret_cast<uint4*>(p)[i * 4] = make_uint4(0, 0, 0, 0);
#ifdef PP_DBG
        p[i * 16 + 5] = 0;
#endif
    } if (blockIdx.x == 0 && threadIdx.x == 0) *err = 0; }

inline void reset(Ctl* ctl, u32* err, int layers, hipStream_t s) { peer_zero<0><<<4, 256, 0, s>>>(reinterpret_cast<u32*>(ctl), layers * 8 + 8, err); }
inline void launch(const Run& r, int groups, hipStream_t s) { peer_kernel<<<groups, 256, 0, s>>>(r); }
}
