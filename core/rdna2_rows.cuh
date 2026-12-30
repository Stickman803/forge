#pragma once
#include "program.cuh"

extern "C" {
__device__ float __ocml_native_exp_f32(float);
__device__ float __ocml_native_recip_f32(float);
}

namespace forge::rows {

enum : int { Q8_0 = 8, Q4_K = 12, Q5_K = 13, IQ4_XS = 23 };
constexpr u32 block_bytes(int f) { return f == Q5_K ? 176u : f == Q8_0 ? 272u : f == IQ4_XS ? 136u : 144u; }
constexpr bool k_quant(int f) { return f == Q5_K || f == Q4_K; }
constexpr size_t matrix_bytes(int f, int rows, int cols) { return (size_t) rows * (cols / 256) * block_bytes(f); }
static_assert(matrix_bytes(IQ4_XS, 512, 2048) * 2 == 1114112 && matrix_bytes(Q4_K, 2048, 512) == 589824);

struct Q81 {
    _Float16 d, s;
    int8_t q[32];
};
static_assert(sizeof(Q81) == 36);
struct Raw {
    uint4 a, b, h;
};
struct Dec {
    int wa[4], wb[4];
    float fa, fb, ga;
};
struct Nibs {
    u32 a, m0, m2, sh, al, shl;
};
template <int NC> struct Acts {
    uint4 a[NC], b[NC];
    float da[NC], db[NC], ms[NC];
};
typedef float F8 __attribute__((ext_vector_type(8)));

template <class V> FORGE_FI V ld(const void* b, u32 o, int imm = 0) {
#ifdef __HIP_DEVICE_COMPILE__
    return *reinterpret_cast<const V FORGE_AS1*>((const char FORGE_AS1*) b + (size_t) o + imm);
#else
    return *reinterpret_cast<const V*>((const char*) b + (size_t) o + imm);
#endif
}
template <class V> FORGE_FI void st(void* b, u32 o, V v, int imm = 0) {
#ifdef __HIP_DEVICE_COMPILE__
    *reinterpret_cast<V FORGE_AS1*>((char FORGE_AS1*) b + (size_t) o + imm) = v;
#else
    *reinterpret_cast<V*>((char*) b + (size_t) o + imm) = v;
#endif
}
FORGE_FI u32 opqv(u32 v) {
    asm("" : "+v"(v));
    return v;
}
FORGE_FI u32 opqs(u32 v) {
    asm("" : "+s"(v));
    return v;
}
FORGE_FI uint4 rfl4(uint4 v) { return make_uint4(rfl(v.x), rfl(v.y), rfl(v.z), rfl(v.w)); }
FORGE_FI float half_of(u32 x) { return (float) __builtin_bit_cast(_Float16, (uint16_t) x); }
FORGE_FI float nsig(float x) { return __ocml_native_recip_f32(1.0f + __ocml_native_exp_f32(-x)); }
FORGE_FI float nsilu(float x) { return x * nsig(x); }
FORGE_FI float fin(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }

template <int B, int N> FORGE_FI void pair_level(float* v, bool odd) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B) {
        const float a = v[i], b = v[i + B];
        v[i] = (odd ? b : a) + xlanef<B>(odd ? a : b);
    }
}
template <int B, int N> FORGE_FI void pair_level_i(int* v, bool odd) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B) {
        const int a = v[i], b = v[i + B];
        v[i] = (odd ? b : a) + xlane<B>(odd ? a : b);
    }
}
template <int N> FORGE_FI float many_sums(float* v, int lane) {
    if constexpr (N > 1) pair_level<1, N>(v, (lane & 1) != 0);
    if constexpr (N > 2) pair_level<2, N>(v, (lane & 2) != 0);
    if constexpr (N > 4) pair_level<4, N>(v, (lane & 4) != 0);
    if constexpr (N > 8) pair_level<8, N>(v, (lane & 8) != 0);
    if constexpr (N > 16) pair_level<16, N>(v, (lane & 16) != 0);
    float r = v[0];
    if constexpr (N <= 1) r += xlanef<1>(r);
    if constexpr (N <= 2) r += xlanef<2>(r);
    if constexpr (N <= 4) r += xlanef<4>(r);
    if constexpr (N <= 8) r += xlanef<8>(r);
    if constexpr (N <= 16) r += xlanef<16>(r);
    return r;
}
FORGE_FI float four_sums(float* v, int lane) {
    pair_level<1, 4>(v, (lane & 1) != 0);
    pair_level<2, 4>(v, (lane & 2) != 0);
    float r = v[0];
    r += xlanef<4>(r);
    return r + xlanef<8>(r);
}
constexpr int pow2(int n) {
    int k = 1;
    while (k < n) k *= 2;
    return k;
}

template <int F> FORGE_FI void where(int sub, int& ba, int& la, int& bb, int& lb) {
    if constexpr (k_quant(F)) {
        ba = 2 * (sub >> 1);
        bb = ba + 1;
        la = lb = sub & 1;
    } else {
        ba = bb = sub;
        la = 0;
        lb = 1;
    }
}
FORGE_FI Nibs nibs(int sub) {
    const bool hi = sub > 3;
    const u32 sh = (sub & 2) * 8, l = (sub & 1) * 8;
    Nibs k;
    k.sh = opqv(sh);
    k.a = opqv(sh + (hi ? 2u : 0u));
    k.m0 = opqv(hi ? 0x30303030u : 0x3f3f3f3fu);
    k.m2 = opqv(hi ? 0x0f0f0f0fu : 0u);
    k.al = opqv(k.a + l);
    k.shl = opqv(sh + l + 4);
    return k;
}
FORGE_FI u32 iq4(u32 c) { return __builtin_amdgcn_perm(0x091522cfu, 0x40529881u, c) ^ __builtin_amdgcn_perm(0x8ea6ba35u, 0x26190dfeu, c ^ 0x08080808u); }

template <int F> FORGE_FI Raw get(const uint8_t* b, u32 o, int sub, int imm = 0) {
    Raw r;
    if constexpr (F == Q5_K) {
        r.a = ld<uint4>(b, o + 16 * sub, 48 + imm);
        r.b = ld<uint4>(b, o + 16 * (sub & 1), 16 + imm);
        r.h = ld<uint4>(b, o, imm);
    } else if constexpr (F == Q4_K) {
        r.a = ld<uint4>(b, o + 16 * sub, 16 + imm);
        r.h = ld<uint4>(b, o, imm);
    } else if constexpr (F == IQ4_XS) {
        r.a = ld<uint4>(b, o + 16 * sub, 8 + imm);
        const uint2 s = ld<uint2>(b, o, imm);
        r.h.x = s.x;
        r.h.y = s.y;
    } else {
        const u32 q = o + 34 * sub;
        r.a = ld<uint4>(b, q, 2 + imm);
        r.b = ld<uint4>(b, q, 18 + imm);
        r.h.x = ld<uint16_t>(b, q, imm);
    }
    return r;
}
template <int F> FORGE_FI Dec dec(const Raw& r, int sub, const Nibs& k) {
    Dec o;
    const u32 a[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, q[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (F == Q8_0) {
            o.wa[i] = (int) a[i];
            o.wb[i] = (int) q[i];
        } else {
            u32 va = a[i] & 0x0f0f0f0fu, vb = (a[i] >> 4) & 0x0f0f0f0fu;
            if constexpr (F == Q5_K) {
                const u32 t = q[i] >> (sub & 6);
                va |= (t << 4) & 0x10101010u;
                vb |= (t << 3) & 0x10101010u;
            }
            if constexpr (F == IQ4_XS) {
                va = iq4(va);
                vb = iq4(vb);
            }
            o.wa[i] = (int) va;
            o.wb[i] = (int) vb;
        }
    }
    o.ga = 0.f;
    if constexpr (k_quant(F)) {
        const u32 sc = ((r.h.y >> k.a) & k.m0) | ((r.h.w >> k.sh) & k.m2), mn = ((r.h.z >> k.al) & k.m0) | ((r.h.w >> k.shl) & k.m2);
        const float d = half_of(r.h.x), dm = half_of(r.h.x >> 16);
        o.fa = d * (float) (sc & 0xffu);
        o.fb = d * (float) ((sc >> 8) & 0xffu);
        o.ga = dm * (float) (mn & 0xffu);
    } else if constexpr (F == IQ4_XS) {
        const int ls = ((r.h.y >> (4 * sub)) & 0xf) | (((r.h.x >> (16 + 2 * sub)) & 3) << 4);
        o.fa = o.fb = half_of(r.h.x) * (float) (ls - 32);
    } else o.fa = o.fb = half_of(r.h.x);
    return o;
}
FORGE_FI int dot16(const int* w, uint4 x, int s) {
    s = dot4(w[0], x.x, s);
    s = dot4(w[1], x.y, s);
    s = dot4(w[2], x.z, s);
    return dot4(w[3], x.w, s);
}
FORGE_FI int dot32(uint4 a, uint4 b, uint4 x, uint4 y) {
    int s = dot4(a.x, x.x, 0);
    s = dot4(a.y, x.y, s);
    s = dot4(a.z, x.z, s);
    s = dot4(a.w, x.w, s);
    s = dot4(b.x, y.x, s);
    s = dot4(b.y, y.y, s);
    s = dot4(b.z, y.z, s);
    return dot4(b.w, y.w, s);
}
FORGE_FI void put_q81(Q81* y, u32 block, float x, int lane) {
    const u32 o = block * 36;
    const float m = wmax32(fabsf(x)), sum = wsum32(x), d = fin(m * (1.0f / 127.0f));
    const int q = (int) fminf(fmaxf(__builtin_rintf(x * (m > 0.f ? __ocml_native_recip_f32(d) : 0.f)), -127.f), 127.f);
    const u32 b0 = (u32) (q & 255);
    const u32 p16 = b0 | ((u32) xlane<1>((int) b0) << 8);
    const u32 p32 = p16 | ((u32) xlane<2>((int) p16) << 16);
    if ((lane & 3) == 0) st<u32>(y, o + lane, p32, 4);
    if (lane == 0) st<u32>(y, o, __builtin_bit_cast(uint16_t, (_Float16) d) | (u32) __builtin_bit_cast(uint16_t, (_Float16) fin(sum)) << 16);
}

template <int F, int NC, class At> FORGE_FI void load_acts(Acts<NC>& x, const Q81* q, int sub, At&& at) {
    constexpr bool KQ = k_quant(F);
    int ba, la, bb, lb;
    where<F>(sub, ba, la, bb, lb);
    const u32 oa = ba * 36 + la * 16, od = ba * 36;
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        const u32 o = at(t), pa = opqv(o + oa), pd = opqv(o + od);
        x.a[t] = ld<uint4>(q, pa, 4);
        x.b[t] = ld<uint4>(q, pa, KQ ? 40 : 20);
        x.da[t] = (float) ld<_Float16>(q, pd);
        x.db[t] = KQ ? (float) ld<_Float16>(q, pd, 36) : x.da[t];
    }
    if constexpr (KQ) {
        const bool odd = (sub & 1) != 0;
        const int i1 = (int) opqs(0x01010101u), ones[4] = {i1, i1, i1, i1};
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            int sm[2] = {dot16(ones, x.a[t], 0), dot16(ones, x.b[t], 0)};
            pair_level_i<1, 2>(sm, odd);
            x.ms[t] = (float) sm[0] * (odd ? x.db[t] : x.da[t]);
        }
    }
}
template <int F, int NC, int U, int NV> FORGE_FI void dots(const Raw* raw, const Acts<NC>& x, int sub, const Nibs& k, float (&v)[NV]) {
    constexpr bool KQ = k_quant(F);
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const Dec d = dec<F>(raw[u], sub, k);
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            const int sa = dot16(d.wa, x.a[t], 0), s2 = dot16(d.wb, x.b[t], KQ ? 0 : sa);
            float f;
            if constexpr (KQ) f = fmaf(-d.ga, x.ms[t], fmaf((float) s2, d.fb * x.db[t], (float) sa * (d.fa * x.da[t])));
            else f = (float) s2 * (d.fa * x.da[t]);
            v[u * NC + t] = f;
        }
    }
}
template <int F, int NC, int U, class Fetch>
FORGE_FI void walk_rows(Raw* raw, const Acts<NC>& x, int sub, int lane, int q, int q1, Fetch&& rows, float* o) {
    constexpr int NV = pow2(U * NC);
    Nibs k{};
    if constexpr (k_quant(F)) k = nibs(sub);
#pragma nounroll
    for (;;) {
        float v[NV];
        dots<F, NC, U>(raw, x, sub, k, v);
#pragma unroll
        for (int i = U * NC; i < NV; ++i) v[i] = 0.f;
        ++q;
        if (q < q1) rows(q, raw);
        const float r = many_sums<NV>(v, lane);
        if (lane < U * NC) o[lane] = r;
        o += U * NC;
        if (q >= q1) break;
    }
}
template <int F, int NC, int U, class Fetch>
FORGE_FI void walk_rows2(const Acts<NC>& x, int sub, int lane, int n, Fetch&& rows, Raw* A, Raw* B, float* o) {
    constexpr int NV = pow2(U * NC);
    Nibs k{};
    if constexpr (k_quant(F)) k = nibs(sub);
    int q = 2;
    const auto step = [&](Raw* w) __attribute__((always_inline)) {
        float v[NV];
        dots<F, NC, U>(w, x, sub, k, v);
#pragma unroll
        for (int i = U * NC; i < NV; ++i) v[i] = 0.f;
        if (q < n) rows(q, w);
        ++q;
        const float r = many_sums<NV>(v, lane);
        if (lane < U * NC) o[lane] = r;
        o += U * NC;
    };
#pragma nounroll
    do {
        step(A);
        step(B);
    } while (q < n + 2);
}

template <int F, int T, int N1, int N2, int COLS, int JOBS> struct Slabs {
    static constexpr int U = 2, SLABS = COLS / 1024, TEAMS_A_GROUP = 8 / SLABS, TEAMS = JOBS * TEAMS_A_GROUP, STEPS = (N1 + N2) / U;
    static constexpr int ROOM = (STEPS + TEAMS - 1) / TEAMS * U, LDS_WORDS = 8 * ROOM * T;
    static constexpr u32 BB = block_bytes(F), RB = COLS / 256 * BB;
    static_assert(COLS % 1024 == 0 && 8 % SLABS == 0 && N1 % U == 0 && N2 % U == 0);
};
template <int F, int T, int N1, int N2, int COLS, int JOBS, class Gate>
FORGE_FI int slab_rows_job(const uint8_t* w1, const uint8_t* w2, const Q81* xq, float* y1, float* y2, int job, float* lds, Gate&& gate) {
    typedef Slabs<F, T, N1, N2, COLS, JOBS> S;
    constexpr int U = S::U, SLABS = S::SLABS;
    constexpr u32 bb = S::BB, rb = S::RB;
    const int tid = threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5), slab = wave % SLABS, grp = wave / SLABS, team = job * S::TEAMS_A_GROUP + grp;
    const int sub = lane & 7, sb = slab * 4 + (lane >> 3), q0 = rfl(team * S::STEPS / S::TEAMS), q1 = rfl((team + 1) * S::STEPS / S::TEAMS);
    const auto rows = [&](int q, Raw* raw) __attribute__((always_inline)) {
        const bool second = N2 != 0 && q * U >= N1;
        const uint8_t* w = second ? w2 : w1;
        const u32 o = (u32) (q * U - (second ? N1 : 0)) * rb + sb * bb;
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = get<F>(w, o, sub, u * rb);
    };
    Raw raw[U];
    rows(q0, raw);
    if (const int c = gate(); c != G_PASS) return c;
    Acts<T> x;
    load_acts<F>(x, xq, sub, [&](int t) __attribute__((always_inline)) { return (u32) (t * (COLS / 32) + sb * 8) * 36; });
    walk_rows<F, T, U>(raw, x, sub, lane, q0, q1, rows, lds + wave * S::ROOM * T);
    group_fence();
    const int nr = (q1 - q0) * U;
    const float* l = lds + grp * SLABS * S::ROOM * T;
#pragma nounroll
    for (int i = slab * 32 + lane; i < nr * T; i += SLABS * 32) {
        const u32 r = (u32) i / T, t = i - r * T, row = q0 * U + r;
        float s = l[i];
#pragma unroll
        for (int k = 1; k < SLABS; ++k) s += l[k * S::ROOM * T + i];
        if (N2 == 0 || row < (u32) N1) st(y1, (t * N1 + row) * 4, s);
        else st(y2, (t * N2 + row - N1) * 4, s);
    }
    return G_PASS;
}

template <int F, int T, int HID, int COLS, class Gate>
FORGE_FI int shared_gate_up_job(const uint8_t* wg, const uint8_t* wu, const Q81* xq, Q81* hq, int job, float* lds, Gate&& gate) {
    static_assert(COLS == 2048 && HID % 64 == 0);
    constexpr int U = 2, ROOM = 32;
    constexpr u32 bb = block_bytes(F), rb = COLS / 256 * bb;
    const int tid = threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5), slab = wave & 1, grp = wave >> 2, sub = lane & 7, sb = slab * 4 + (lane >> 3);
    const int q0 = rfl((job * 64 + grp * 32) / U), q1 = q0 + 32 / U;
    const uint8_t* w = (wave & 2) ? wu : wg;
    const auto rows = [&](int q, Raw* raw) __attribute__((always_inline)) {
        const u32 o = (u32) (q * U) * rb + sb * bb;
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = get<F>(w, o + u * rb, sub);
    };
    Raw raw[U];
    rows(q0, raw);
    if (const int c = gate(); c != G_PASS) return c;
    Acts<T> x;
    load_acts<F>(x, xq, sub, [&](int t) __attribute__((always_inline)) { return (u32) (t * (COLS / 32) + sb * 8) * 36; });
    walk_rows<F, T, U>(raw, x, sub, lane, q0, q1, rows, lds + wave * ROOM * T);
    group_fence();
#pragma nounroll
    for (u32 k = wave; k < 2 * T; k += 8) {
        const u32 t = k >> 1, g = k & 1;
        const float* l = lds + g * 4 * ROOM * T + lane * T + t;
        put_q81(hq, t * (HID / 32) + job * 2 + g, nsilu(l[0] + l[ROOM * T]) * (l[2 * ROOM * T] + l[3 * ROOM * T]), lane);
    }
    return G_PASS;
}

template <int HID, int COLS>
FORGE_FI void expert_gate_up_job(const uint4* plan, u32 up_off, const Q81* xq, Q81* hq, int job, float* lds) {
    static_assert(COLS == 2048 && HID == 512);
    constexpr int U = 4;
    constexpr u32 bb = block_bytes(IQ4_XS), rb = COLS / 256 * bb;
    const int tid = threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5), b = job & 7, grp = wave >> 2, sub = lane & 7, sb = (wave & 1) * 4 + (lane >> 3);
    const uint4 e4 = rfl4(ld<uint4>(plan, (job >> 3) * 16));
    const uint8_t* w = (const uint8_t*) (e4.x | (u64) e4.y << 32);
    const u32 w0 = ((wave & 2) ? up_off : 0u) + (b * 64 + grp * 32) * rb + sb * bb;
    const auto rows = [&](int q, Raw* raw) __attribute__((always_inline)) {
        const u32 o = w0 + (u32) (q * U) * rb, o2 = opqv(o + 2 * rb);
        raw[0] = get<IQ4_XS>(w, o, sub);
        raw[1] = get<IQ4_XS>(w, o, sub, rb);
        raw[2] = get<IQ4_XS>(w, o2, sub);
        raw[3] = get<IQ4_XS>(w, o2, sub, rb);
    };
    u64 m = e4.z | (u64) e4.w << 32;
#pragma nounroll
    do {
        int e[2];
        e[0] = __builtin_ctzll(m);
        m &= m - 1;
        e[1] = m ? __builtin_ctzll(m) : e[0];
        if (m) m &= m - 1;
        Raw ra[U], rc[U];
        rows(0, ra);
        rows(1, rc);
        Acts<2> x;
        load_acts<IQ4_XS>(x, xq, sub, [&](int k) __attribute__((always_inline)) { return (u32) ((e[k] >> 3) * (COLS / 32) + sb * 8) * 36; });
        walk_rows2<IQ4_XS, 2, U>(x, sub, lane, 32 / U, rows, ra, rc, lds + wave * 64);
        group_fence();
        if (wave < 4) {
            const int k = wave >> 1, g = wave & 1;
            const float* l = lds + g * 256 + lane * 2 + k;
            put_q81(hq, (k ? e[1] : e[0]) * (HID / 32) + b * 2 + g, nsilu(l[0] + l[64]) * (l[128] + l[192]), lane);
        }
        group_fence();
    } while (m);
}

template <int U, class Plan, class Weight>
FORGE_FI void expert_down_walk(F8& ac, int E, uint4 r4, Raw* w, Plan&& plan, const Q81* hq, u32 off, int lane, Weight&& weight) {
    struct Half {
        uint4 a, b;
        _Float16 da, db;
    };
    const int sub = lane & 7, sb = (lane >> 3) & 1;
    const Nibs k = nibs(sub);
    const bool odd = (lane & 1) != 0;
    int ba, la, bb, lb;
    where<Q4_K>(sub, ba, la, bb, lb);
    const u32 oa = (sb * 8 + ba) * 36 + la * 16, od = (sb * 8 + ba) * 36;
    const int i1 = (int) opqs(0x01010101u), ones[4] = {i1, i1, i1, i1};
    const auto hidden = [&](int i) __attribute__((always_inline)) {
        Half p;
        const u32 pa = opqv(i * 576 + oa), pd = opqv(i * 576 + od);
        p.a = ld<uint4>(hq, pa, 4);
        p.b = ld<uint4>(hq, pa, 40);
        p.da = ld<_Float16>(hq, pd);
        p.db = ld<_Float16>(hq, pd, 36);
        return p;
    };
    const auto ask = [&](const uint4& q, Raw* o) __attribute__((always_inline)) {
        const uint8_t* p = (const uint8_t*) (q.x | (u64) q.y << 32);
#pragma unroll
        for (int u = 0; u < U; ++u) o[u] = get<Q4_K>(p, off, sub, u * 576);
    };
    uint4 rn = r4;
    if (E > 1) rn = plan(1);
    u64 m = r4.z | (u64) r4.w << 32;
    int g = 0, i = __builtin_ctzll(m);
    m &= m - 1;
    Half c = hidden(i), d = c;
    Dec e[U];
#pragma unroll
    for (int u = 0; u < U; ++u) e[u] = dec<Q4_K>(w[u], sub, k);
    if (E > 1) ask(rn, w);
#pragma nounroll
    for (;;) {
        const u64 mn = rn.z | (u64) rn.w << 32;
        const int j = m ? __builtin_ctzll(m) : g + 1 < E ? __builtin_ctzll(mn) : -1;
        if (j >= 0) d = hidden(j);
        const float da = (float) c.da, db = (float) c.db;
        int sm[2] = {dot16(ones, c.a, 0), dot16(ones, c.b, 0)};
        pair_level_i<1, 2>(sm, odd);
        const float ms = (float) sm[0] * (odd ? db : da);
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = fmaf(-e[u].ga, ms, fmaf((float) dot16(e[u].wb, c.b, 0), e[u].fb * db, (float) dot16(e[u].wa, c.a, 0) * (e[u].fa * da)));
        const float z = four_sums(v, lane);
        ac[i >> 3] += z * weight(i);
        if (j < 0) break;
        if (m) m &= m - 1;
        else {
            m = mn & (mn - 1);
            ++g;
#pragma unroll
            for (int u = 0; u < U; ++u) e[u] = dec<Q4_K>(w[u], sub, k);
            if (g + 1 < E) {
                rn = plan(g + 1);
                ask(rn, w);
            }
        }
        i = j;
        c = d;
    }
}
template <int FS, int T, int OUT, int HID, class Gate>
FORGE_FI int down_job(const uint8_t* shd, const uint4* plan, const float* w, const float* sg, const Q81* hqs, const Q81* hq, float* acc, u32 down_off, int job, float* lds, Gate&& gate) {
    static_assert(HID == 512 && T <= 8 && k_quant(FS));
    constexpr int U = 4;
    constexpr u32 sbb = block_bytes(FS);
    const int tid = threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5), sub = lane & 7, sb = (lane >> 3) & 1, hi = lane >> 4;
    const int row = job * 64 + wave * 8 + hi, dim = wave * 8 + 2 * (lane & 3) + hi;
    const bool wr = (lane & 12) == 0;
    float v[U];
    F8 ac;
    Raw s[U];
    const u32 so = row * 2 * sbb + sb * sbb;
#pragma unroll
    for (int u = 0; u < U; ++u) s[u] = get<FS>(shd, so, sub, u * 4 * sbb);
    uint4* lr = reinterpret_cast<uint4*>(lds + 512);
    float* lw = lds + 768;
    const int E = rfl((int) ld<u32>(plan, 64 * 16));
    const u32 off = down_off + row * 288 + sb * 144;
    if (tid < 64) lr[tid] = ld<uint4>(plan, tid * 16);
    if (tid < 8 * T) lw[tid] = ld<float>(w, tid * 4);
    if (const int c = gate(); c != G_PASS) return c;
    const Nibs k0 = nibs(sub);
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        Acts<1> x;
        load_acts<FS>(x, hqs, sub, [&](int) __attribute__((always_inline)) { return (u32) (t * (HID / 32) + sb * 8) * 36; });
        const float g = ld<float>(sg, t * 4);
        dots<FS, 1, U>(s, x, sub, k0, v);
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] *= g;
        ac[t] = four_sums(v, lane);
    }
    uint4 r4 = make_uint4(0, 0, 0, 0);
    Raw wd[U];
    if (E) {
        r4 = rfl4(ld<uint4>(plan, 0));
        const uint8_t* p = (const uint8_t*) (r4.x | (u64) r4.y << 32);
#pragma unroll
        for (int u = 0; u < U; ++u) wd[u] = get<Q4_K>(p, off, sub, u * 576);
    }
    group_fence();
    if (E) expert_down_walk<U>(ac, E, r4, wd, [&](int g) __attribute__((always_inline)) { return rfl4(lr[g]); }, hq, off, lane, [&](int i) __attribute__((always_inline)) { return lw[i]; });
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        const float y = ac[t];
        if (wr) lds[t * 64 + dim] = y;
    }
    group_fence();
#pragma nounroll
    for (u32 i = tid; i < 64 * T; i += 256) st(acc, ((i >> 6) * OUT + job * 64 + (i & 63)) * 4, lds[i]);
    return G_PASS;
}

}  // namespace forge::rows
