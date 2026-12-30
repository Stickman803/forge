#pragma once
#include "qwen4_kernels.cuh"
#include "expert.cuh"
#ifndef FORGE_LANES
#include "../../../core/program.cuh"
#else
namespace forge {
typedef float LF;
typedef volatile int LI;
constexpr int kGroupHead = 8;
}
#endif

#ifndef FORGE_LANES
#define PROG_KA(T) const FORGE_AS4 T*
#else
#define PROG_KA(T) const T*
#endif

namespace forge::qwen4 {

constexpr int kProgWgs = 40;
constexpr int kProgPhSlots = 2048;
constexpr int kProgBufWords = 16 + kProgPhSlots * 16;

namespace prog_detail {

enum : int { F_Q8_0 = 8, F_Q5_K = 13 };
constexpr u32 fmt_block_bytes(int f) { return f == F_Q5_K ? 176u : 272u; }

struct Raw {
    u32x4 a, b, h;
};
struct Nibs {
    u32 a, m0, m2, sh, al, shl;
};
struct Dec {
    u32 wa[4], wb[4];
    float fa, fb, ga;
};
struct FlatActs {
    u32x4 a[4], b[4];
    float ms[4];
};

template <class V> FORGE_FI V ld_g(const void* base, size_t byte_off) {
#ifdef __HIP_DEVICE_COMPILE__
    return *reinterpret_cast<const V FORGE_AS1*>((const uint8_t FORGE_AS1*) base + byte_off);
#else
    V v;
    __builtin_memcpy(&v, (const uint8_t*) base + byte_off, sizeof(V));
    return v;
#endif
}

FORGE_FI u32 opqv_u(u32 v) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("" : "+v"(v));
#endif
    return v;
}

FORGE_FI float half_f(u32 x) { return (float) __builtin_bit_cast(_Float16, (uint16_t) (x & 0xffffu)); }

template <int B_, int N> FORGE_FI void pair_level(float* v, bool odd) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B_) {
        const float a = v[i], b = v[i + B_];
        v[i] = (odd ? b : a) + xlanef<B_>(odd ? a : b);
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

FORGE_FI Nibs make_nibs(int sub) {
    const bool hi = sub > 3;
    const u32 sh = (u32) ((sub & 2) * 8), l = (u32) ((sub & 1) * 8);
    Nibs k;
    k.sh = opqv_u(sh);
    k.a = opqv_u(sh + (hi ? 2u : 0u));
    k.m0 = opqv_u(hi ? 0x30303030u : 0x3f3f3f3fu);
    k.m2 = opqv_u(hi ? 0x0f0f0f0fu : 0u);
    k.al = opqv_u(k.a + l);
    k.shl = opqv_u(sh + l + 4u);
    return k;
}

template <int FMT> FORGE_FI Raw get_raw(const uint8_t* w, size_t off, int sub) {
    Raw r{};
    if constexpr (FMT == F_Q5_K) {
        r.a = ld_g<u32x4>(w, off + 48u + (size_t) (16 * sub));
        r.b = ld_g<u32x4>(w, off + 16u + (size_t) (16 * (sub & 1)));
        r.h = ld_g<u32x4>(w, off);
    } else {
        const size_t q = off + (size_t) (34 * sub);
        r.a = ld_g<u32x4>(w, q + 2u);
        r.b = ld_g<u32x4>(w, q + 18u);
        r.h.x = (u32) ld_g<uint16_t>(w, q);
    }
    return r;
}

template <int FMT> FORGE_FI Dec dec_raw(const Raw& r, int sub, const Nibs& k) {
    Dec o{};
    const u32 a[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    const u32 q[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (FMT == F_Q8_0) {
            o.wa[i] = a[i];
            o.wb[i] = q[i];
        } else {
            const u32 t = q[i] >> (sub & 6);
            o.wa[i] = (a[i] & 0x0f0f0f0fu) | ((t << 4) & 0x10101010u);
            o.wb[i] = ((a[i] >> 4) & 0x0f0f0f0fu) | ((t << 3) & 0x10101010u);
        }
    }
    if constexpr (FMT == F_Q5_K) {
        const u32 sc = ((r.h.y >> k.a) & k.m0) | ((r.h.w >> k.sh) & k.m2);
        const u32 mn = ((r.h.z >> k.al) & k.m0) | ((r.h.w >> k.shl) & k.m2);
        const float d = half_f(r.h.x), dm = half_f(r.h.x >> 16);
        o.fa = d * (float) (sc & 0xffu);
        o.fb = d * (float) ((sc >> 8) & 0xffu);
        o.ga = dm * (float) (mn & 0xffu);
    } else {
        o.fa = o.fb = half_f(r.h.x);
        o.ga = 0.f;
    }
    return o;
}

FORGE_FI int dot16_u(const u32* w, u32x4 x, int s) {
    s = dot4(w[0], x.x, s);
    s = dot4(w[1], x.y, s);
    s = dot4(w[2], x.z, s);
    return dot4(w[3], x.w, s);
}

template <int FMT>
FORGE_FI void load_flat_acts(FlatActs& x, const u32* fx_, const float* fs_, int sb, int sub) {
    const Gptr<const u32x4> fx4 = (Gptr<const u32x4>) uni_g(fx_);
    int ba, bb, la;
    if constexpr (FMT == F_Q5_K) {
        ba = 2 * (sub >> 1);
        bb = ba + 1;
        la = sub & 1;
    } else {
        ba = bb = sub;
        la = 0;
    }
    const size_t base_a = (size_t) sb * 64u + (size_t) ba * 8u + (size_t) la * 4u;
    const u32x4 a0 = fx4[base_a + 0], a1 = fx4[base_a + 1], a2 = fx4[base_a + 2], a3 = fx4[base_a + 3];
    x.a[0] = u32x4{a0.x, a1.x, a2.x, a3.x};
    x.a[1] = u32x4{a0.y, a1.y, a2.y, a3.y};
    x.a[2] = u32x4{a0.z, a1.z, a2.z, a3.z};
    x.a[3] = u32x4{a0.w, a1.w, a2.w, a3.w};
    const size_t base_b = (FMT == F_Q5_K) ? ((size_t) sb * 64u + (size_t) bb * 8u + (size_t) la * 4u)
                                          : ((size_t) sb * 64u + (size_t) ba * 8u + 4u);
    const u32x4 b0 = fx4[base_b + 0], b1 = fx4[base_b + 1], b2 = fx4[base_b + 2], b3 = fx4[base_b + 3];
    x.b[0] = u32x4{b0.x, b1.x, b2.x, b3.x};
    x.b[1] = u32x4{b0.y, b1.y, b2.y, b3.y};
    x.b[2] = u32x4{b0.z, b1.z, b2.z, b3.z};
    x.b[3] = u32x4{b0.w, b1.w, b2.w, b3.w};
    if constexpr (FMT == F_Q5_K) {
        const Gptr<const f32x4> fs4 = (Gptr<const f32x4>) uni_g(fs_);
        const int blk_ms = (sub & 1) ? bb : ba;
        const f32x4 sv = fs4[(size_t) sb * 8u + (size_t) blk_ms];
        x.ms[0] = sv.x;
        x.ms[1] = sv.y;
        x.ms[2] = sv.z;
        x.ms[3] = sv.w;
    } else {
        x.ms[0] = x.ms[1] = x.ms[2] = x.ms[3] = 0.f;
    }
}

template <int FMT, int N1, int N2, int COLS, int JOBS, bool FUSE_HC_WRITE = false>
struct SlabCfg {
    static constexpr int U = 2;
    static constexpr int SLABS = COLS / 1024;
    static constexpr int TEAMS_A_GROUP = 8 / SLABS;
    static constexpr int TEAMS = JOBS * TEAMS_A_GROUP;
    static constexpr int STEPS = (N1 + N2) / U;
    static constexpr int ROOM = ((STEPS + TEAMS - 1) / TEAMS) * U;
    static constexpr int LDS_WORDS = 8 * ROOM * 4;
    static constexpr size_t BB = fmt_block_bytes(FMT);
    static constexpr size_t RB = (size_t) (COLS / 256) * BB;
    static_assert(COLS % 1024 == 0 && 8 % SLABS == 0 && N1 % U == 0 && N2 % U == 0);
};

template <int FMT, int N1, int N2, int COLS, int JOBS, bool FUSE_HC_WRITE = false>
FORGE_FI void slab_flat_rows_job(const uint8_t* w1, const uint8_t* w2, const u32* fx, const float* fs,
                                 const float* xs, float* y1, float* y2, float* res_out, const float* inj_out,
                                 int job, float* lds) {
    using S = SlabCfg<FMT, N1, N2, COLS, JOBS, FUSE_HC_WRITE>;
    constexpr int U = S::U, SLABS = S::SLABS;
    const int tid = (int) threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5);
    const int slab = wave % SLABS, grp = wave / SLABS, team = job * S::TEAMS_A_GROUP + grp;
    const int sub = lane & 7, sb = slab * 4 + (lane >> 3);
    const int q0 = rfl(team * S::STEPS / S::TEAMS), q1 = rfl((team + 1) * S::STEPS / S::TEAMS);
    if (q0 < q1) {
        const auto fetch_rows = [&](int q, Raw (&raw)[U]) __attribute__((always_inline)) {
            const bool second = (N2 != 0) && (q * U >= N1);
            const uint8_t* w = second ? w2 : w1;
            const size_t base_r = (size_t) (q * U - (second ? N1 : 0));
            const size_t off0 = base_r * S::RB + (size_t) sb * S::BB;
#pragma unroll
            for (int u = 0; u < U; ++u) raw[u] = get_raw<FMT>(w, off0 + (size_t) u * S::RB, sub);
        };
        Raw raw[U];
        fetch_rows(q0, raw);
        FlatActs x;
        load_flat_acts<FMT>(x, fx, fs, sb, sub);
        Nibs k{};
        if constexpr (FMT == F_Q5_K) k = make_nibs(sub);
        float* o = lds + wave * S::ROOM * 4;
        int q = q0;
#pragma nounroll
        for (;;) {
            float v[8];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const Dec d = dec_raw<FMT>(raw[u], sub, k);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int sa = dot16_u(d.wa, x.a[t], 0);
                    const int s2 = dot16_u(d.wb, x.b[t], (FMT == F_Q5_K) ? 0 : sa);
                    if constexpr (FMT == F_Q5_K)
                        v[u * 4 + t] = fmaf(-d.ga, x.ms[t], fmaf((float) s2, d.fb, (float) sa * d.fa));
                    else
                        v[u * 4 + t] = (float) s2 * d.fa;
                }
            }
            ++q;
            if (q < q1) fetch_rows(q, raw);
            const float r = many_sums<8>(v, lane);
            if (lane < 8) o[lane] = r;
            o += 8;
            if (q >= q1) break;
        }
    }
    lds_barrier();
    if (q0 >= q1) return;
    const int nr = (q1 - q0) * U;
    const float* l = lds + grp * SLABS * S::ROOM * 4;
    const float FORGE_AS4* xsp = (const float FORGE_AS4*) uni(xs);
    const Gptr<float> g1 = uni_g(y1);
    const Gptr<float> g2 = N2 ? uni_g(y2) : Gptr<float>(nullptr);
    const Gptr<float> res = FUSE_HC_WRITE ? uni_g(res_out) : Gptr<float>(nullptr);
    const float FORGE_AS4* inj = FUSE_HC_WRITE ? (const float FORGE_AS4*) uni(inj_out) : nullptr;
#pragma nounroll
    for (int i = slab * 32 + lane; i < nr * 4; i += SLABS * 32) {
        const u32 r = (u32) i >> 2, t = (u32) i & 3u, row = (u32) (q0 * U) + r;
        float s = l[i];
#pragma unroll
        for (int k = 1; k < SLABS; ++k) s += l[k * S::ROOM * 4 + i];
        if (xsp) s *= xsp[t];
        if constexpr (FUSE_HC_WRITE) {
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float wt = 2.f * sigmn(inj[(size_t) t * HC + c] * (1.f / (float) HC));
                res[((size_t) t * HC + c) * H + row] += s * wt;
            }
        } else {
            if (N2 == 0 || row < (u32) N1) g1[(size_t) t * N1 + row] = s;
            else g2[(size_t) t * N2 + (row - (u32) N1)] = s;
        }
    }
}

template <int FMT, int N1, int N2, int N3, int COLS, int JOBS>
struct SlabCfg3 {
    static constexpr int U = 2;
    static constexpr int SLABS = COLS / 1024;
    static constexpr int TEAMS_A_GROUP = 8 / SLABS;
    static constexpr int TEAMS = JOBS * TEAMS_A_GROUP;
    static constexpr int STEPS = (N1 + N2 + N3) / U;
    static constexpr int ROOM = ((STEPS + TEAMS - 1) / TEAMS) * U;
    static constexpr int LDS_WORDS = 8 * ROOM * 4;
    static constexpr size_t BB = fmt_block_bytes(FMT);
    static constexpr size_t RB = (size_t) (COLS / 256) * BB;
    static_assert(COLS % 1024 == 0 && 8 % SLABS == 0 && N1 % U == 0 && N2 % U == 0 && N3 % U == 0);
};

template <int FMT, int N1, int N2, int N3, int COLS, int JOBS>
FORGE_FI void slab_flat_rows3_job(const uint8_t* w1, const uint8_t* w2, const uint8_t* w3, const u32* fx,
                                  const float* xs, float* y1, float* y2, float* y3, int job, float* lds) {
    using S = SlabCfg3<FMT, N1, N2, N3, COLS, JOBS>;
    constexpr int U = S::U, SLABS = S::SLABS;
    const int tid = (int) threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5);
    const int slab = wave % SLABS, grp = wave / SLABS, team = job * S::TEAMS_A_GROUP + grp;
    const int sub = lane & 7, sb = slab * 4 + (lane >> 3);
    const int q0 = rfl(team * S::STEPS / S::TEAMS), q1 = rfl((team + 1) * S::STEPS / S::TEAMS);
    if (q0 < q1) {
        const auto fetch_rows = [&](int q, Raw (&raw)[U]) __attribute__((always_inline)) {
            const int row0 = q * U;
            const uint8_t* w = row0 < N1 ? w1 : (row0 < N1 + N2 ? w2 : w3);
            const size_t base_r = (size_t) (row0 < N1 ? row0 : (row0 < N1 + N2 ? row0 - N1 : row0 - N1 - N2));
            const size_t off0 = base_r * S::RB + (size_t) sb * S::BB;
#pragma unroll
            for (int u = 0; u < U; ++u) raw[u] = get_raw<FMT>(w, off0 + (size_t) u * S::RB, sub);
        };
        Raw raw[U];
        fetch_rows(q0, raw);
        FlatActs x;
        load_flat_acts<FMT>(x, fx, nullptr, sb, sub);
        float* o = lds + wave * S::ROOM * 4;
        int q = q0;
#pragma nounroll
        for (;;) {
            float v[8];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const Dec d = dec_raw<FMT>(raw[u], sub, Nibs{});
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int s2 = dot16_u(d.wb, x.b[t], dot16_u(d.wa, x.a[t], 0));
                    v[u * 4 + t] = (float) s2 * d.fa;
                }
            }
            ++q;
            if (q < q1) fetch_rows(q, raw);
            const float r = many_sums<8>(v, lane);
            if (lane < 8) o[lane] = r;
            o += 8;
            if (q >= q1) break;
        }
    }
    lds_barrier();
    if (q0 >= q1) return;
    const int nr = (q1 - q0) * U;
    const float* l = lds + grp * SLABS * S::ROOM * 4;
    const float FORGE_AS4* xsp = (const float FORGE_AS4*) uni(xs);
    const Gptr<float> g1 = uni_g(y1), g2 = uni_g(y2), g3 = uni_g(y3);
#pragma nounroll
    for (int i = slab * 32 + lane; i < nr * 4; i += SLABS * 32) {
        const u32 r = (u32) i >> 2, t = (u32) i & 3u, row = (u32) (q0 * U) + r;
        float s = l[i];
#pragma unroll
        for (int k = 1; k < SLABS; ++k) s += l[k * S::ROOM * 4 + i];
        if (xsp) s *= xsp[t];
        if (row < (u32) N1) g1[(size_t) t * N1 + row] = s;
        else if (row < (u32) (N1 + N2)) g2[(size_t) t * N2 + (row - (u32) N1)] = s;
        else g3[(size_t) t * N3 + (row - (u32) (N1 + N2))] = s;
    }
}

#ifndef FORGE_LANES
template <int NAP, class K> FORGE_FI int team_gate_dyn(K* ka, int step, u32 want, LI* sd) {
    if (want == 0u) return G_PASS;
    if (threadIdx.x < 32) {
        const K& a = *opqs_ptr(ka);
        ProgHead* const head = (ProgHead*) a.head;
        const PhaseWord* const q = (const PhaseWord*) a.ph + step;
        const u32 t0 = (u32) now64();
        int r = G_PASS;
#pragma nounroll
        for (;;) {
            const uint2 v = sld2(&q->next);
            if (v.y >= want) break;
            const u32 waited = (u32) now64() - t0;
            if (v.x < want && waited > kOrphanTicks) {
                r = G_ORPHANS;
                break;
            }
            if (waited > 10000u && (peek(head) != 0u || now64() - sld64(&head->start) > kBudgetTicks)) {
                if (threadIdx.x == 0) {
                    (void) atomicCAS(&head->why, 0u, (u32) step + 1u);
                    atomicExch(&head->dead, 1u);
                }
                release_stores();
                r = G_DEAD;
                break;
            }
        }
        if (threadIdx.x == 0) sd[0] = r;
    }
    group_fence();
    const int r = rfl(sd[0]);
    group_fence();
    return r;
}

template <u32 STEP, class K> FORGE_FI u32 claim_slot_u32(K* ka, int step, LI* sd, int slot) {
    if (threadIdx.x == 0) sd[1 + slot] = (int) atomicAdd(&((PhaseWord*) opqs_ptr(ka)->ph)[step].next, STEP);
    group_fence();
    return (u32) rfl(sd[1 + slot]);
}

template <u32 STEP, class K> FORGE_FI u32 claim_u32(K* ka, int step, LI* sd) {
    const u32 base = claim_slot_u32<STEP>(ka, step, sd, 0);
    group_fence();
    return base;
}

template <class K> FORGE_FI void done_wave_u32(K* ka, int step) {
    release_stores();
    if ((threadIdx.x & 31) == 0) (void) atomicAdd(&((PhaseWord*) opqs_ptr(ka)->ph)[step].done, 1u);
}

template <u32 STEP, class K, class Run>
FORGE_FI void team_work_dyn(K* ka, int step, u32 jobs, LI* sd, u32 base, Run&& run) {
    static_assert(STEP == 1 || STEP == 8);
    const u32 wave = (u32) rfl((int) (threadIdx.x >> 5));
    int slot = 1;
#pragma nounroll
    while (base < jobs) {
        if constexpr (STEP == 1) {
            run((int) base);
            group_release();
            if (wave == 0 && (threadIdx.x & 31) == 0)
                (void) atomicAdd(&((PhaseWord*) opqs_ptr(ka)->ph)[step].done, 1u);
        } else if (base + wave < jobs) {
            run((int) (base + wave));
            done_wave_u32(ka, step);
        }
        if (base + STEP >= jobs) break;
        base = claim_slot_u32<STEP>(ka, step, sd, slot);
        slot ^= 1;
    }
    group_fence();
}

template <u32 STEP, int NAP, class K, class Prev>
FORGE_FI bool team_pass_dyn(K* ka, int step, u32 want, LI* sd, Prev&& prev) {
    if (want == 0u) {
        acquire_all();
        return true;
    }
#pragma nounroll
    for (;;) {
        const int g = team_gate_dyn<NAP>(ka, step, want, sd);
        if (g == G_DEAD) return false;
        acquire_all();
        if (g == G_PASS) return true;
        team_work_dyn<STEP>(ka, step, want, sd, claim_u32<STEP>(ka, step, sd), prev);
    }
}

template <class K> FORGE_FI void stamp_start(K* ka) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ProgHead* const head = (ProgHead*) opqs_ptr(ka)->head;
        (void) atomicCAS((unsigned long long*) &head->start, 0ull, (unsigned long long) now64());
        release_stores();
    }
}
#endif

struct GdnKArgs {
    u32* ph;
    u32* head;
    const uint8_t* w_qkv;
    const uint8_t* w_z;
    const uint8_t* w_alpha;
    const uint8_t* w_beta;
    const uint8_t* w_out;
    const float* gdn_taps;
    const float* gdn_dt;
    const float* gdn_rate;
    const float* gdn_gamma;
    const u32* h_fx;
    const float* h_fs;
    const float* h_sc;
    const Chain<B>* chain;
    float* gdn_raw;
    float* gdn_z;
    float* gdn_ab;
    float* gdn_state;
    float* gdn_past;
    u32* gdn_half;
    float* gdn_logd;
    float* gdn_logc;
    u32* gdn_logk;
    float* gdn_mixer;
    u32* a_fx;
    float* a_sc;
    float* gdn_y;
    float* res;
    const float* inject;
};
static_assert(sizeof(GdnKArgs) == 30 * 8);

#ifndef FORGE_LANES
#define PROG_PHASE_FN static __device__ __attribute__((noinline, minsize, not_tail_called))
#else
#define PROG_PHASE_FN static inline
#endif

template <class D, int GDN_A_DIM>
PROG_PHASE_FN void p_gdn_qzab(PROG_KA(GdnKArgs) ka_, int job_, LF* l3) {
    PROG_KA(GdnKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    float* const lds = (float*) l3 + kGroupHead;
    slab_flat_rows_job<F_Q5_K, D::ROW, GDN_A_DIM, H, kProgWgs, false>(
        ka->w_qkv, ka->w_z, ka->h_fx, ka->h_fs, nullptr, ka->gdn_raw, ka->gdn_z, nullptr, nullptr, job, lds);
    if (job < D::VH) {
        lds_barrier();
        const int tid = (int) threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5);
        const int slab = wave & 1, grp = wave >> 1;
        if (grp < 2) {
            const int sub = lane & 7, sb = slab * 4 + (lane >> 3);
            const uint8_t* wab = grp ? ka->w_beta : ka->w_alpha;
            constexpr size_t RB = (size_t) (H / 256) * 272u;
            const Raw rw = get_raw<F_Q8_0>(wab, (size_t) job * RB + (size_t) sb * 272u, sub);
            FlatActs x;
            load_flat_acts<F_Q8_0>(x, ka->h_fx, nullptr, sb, sub);
            const Dec d = dec_raw<F_Q8_0>(rw, sub, Nibs{});
            float v[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = dot16_u(d.wb, x.b[t], dot16_u(d.wa, x.a[t], 0));
                v[t] = (float) s * d.fa;
            }
            const float r = many_sums<4>(v, lane);
            if (lane < 4) lds[grp * 8 + slab * 4 + lane] = r;
        }
        lds_barrier();
        const float FORGE_AS4* sc = (const float FORGE_AS4*) uni(ka->h_sc);
        const Gptr<float> ab_out = uni_g(ka->gdn_ab);
        if (wave < 2 && lane < 4) {
            const float y = (lds[wave * 8 + lane] + lds[wave * 8 + 4 + lane]) * sc[lane];
            ab_out[(size_t) (lane * 2 + wave) * D::VH + job] = y;
        }
    }
}

template <class D, int GDN_A_DIM>
FORGE_FI void p_gdn_rec(PROG_KA(GdnKArgs) ka_, int job_, LF* l3) {
    PROG_KA(GdnKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    LdsReal* const lds = (LdsReal*) l3 + kGroupHead;
    const Chain<B>* ch = ka->chain;
    delta_job<D, B, 1, 1, kOutGate>(
        {ka->gdn_raw, ka->h_sc, ka->gdn_z, ka->h_sc, ka->gdn_ab, ka->gdn_taps, ka->gdn_dt, ka->gdn_rate, ka->gdn_gamma,
         ka->gdn_half, ch->prev, ch->seen, ch->anc, ch->slot, ka->gdn_past, ka->gdn_logd, ka->gdn_logc, ka->gdn_mixer,
         ka->gdn_logk, 1e-6f, 1.f / sqrtf((float) D::S)},
        job, (int) (threadIdx.x >> 5), lds);
}

template <class D, int GDN_A_DIM>
PROG_PHASE_FN void p_gdn_fold_pack(PROG_KA(GdnKArgs) ka_, int job_, LF* l3) {
    PROG_KA(GdnKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    constexpr int HALF_VH = D::VH / 2;
    const int w = rfl((int) (threadIdx.x >> 5));
    if (job < HALF_VH) {
        const int h = job * 2 + (w >= 4 ? 1 : 0);
        const int ww = w & 3;
        delta_fold_job<D>({ka->gdn_state, ka->gdn_past, ka->gdn_logc, ka->gdn_half, ka->gdn_logk, ka->gdn_logd,
                           (1u << B) - 1u, Chain<B>::tail()},
                          h, ww);
    } else {
        const int b = job - HALF_VH;
        LdsReal* const red = (LdsReal*) l3 + kGroupHead;
        float z[Cols<GDN_A_DIM, 8>::NG][8], am = 0.f;
#pragma unroll
        for (int i = 0; i < Cols<GDN_A_DIM, 8>::NG; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
            if (Cols<GDN_A_DIM, 8>::on(i, w)) {
                load8(uni_g(ka->gdn_mixer) + (size_t) b * GDN_A_DIM + Cols<GDN_A_DIM, 8>::group(i, w) * 256 + lane_id() * 8, z[i]);
#pragma unroll
                for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
            }
        }
        const float sc = act_scale(team_max<8>(am, w, red));
        const float k = rcpn(sc);
        const Gptr<u32> fx = uni_g(ka->a_fx);
#pragma unroll
        for (int i = 0; i < Cols<GDN_A_DIM, 8>::NG; ++i)
            if (Cols<GDN_A_DIM, 8>::on(i, w)) emit8_flat<B, false>(fx, Gptr<float>(nullptr), b, Cols<GDN_A_DIM, 8>::group(i, w), z[i], k);
        const Gptr<float> scale = uni_g(ka->a_sc);
        if (!threadIdx.x) scale[b] = sc;
    }
}

template <class D, int GDN_A_DIM, bool FUSE_HC_WRITE>
PROG_PHASE_FN void p_gdn_out(PROG_KA(GdnKArgs) ka_, int job_, LF* l3) {
    PROG_KA(GdnKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    float* const lds = (float*) l3 + kGroupHead;
    slab_flat_rows_job<F_Q8_0, H, 0, GDN_A_DIM, kProgWgs, FUSE_HC_WRITE>(
        ka->w_out, nullptr, ka->a_fx, nullptr, ka->a_sc, ka->gdn_y, nullptr, ka->res, ka->inject, job, lds);
}

template <class D, int GDN_A_DIM, bool FUSE_HC_WRITE>
__global__ void __launch_bounds__(256)
k_prog_gdn(u32* ph, u32* head, const uint8_t* w_qkv, const uint8_t* w_z, const uint8_t* w_alpha, const uint8_t* w_beta,
           const uint8_t* w_out, const float* gdn_taps, const float* gdn_dt, const float* gdn_rate, const float* gdn_gamma,
           const u32* h_fx, const float* h_fs, const float* h_sc, const Chain<B>* chain, float* gdn_raw, float* gdn_z,
           float* gdn_ab, float* gdn_state, float* gdn_past, u32* gdn_half, float* gdn_logd, float* gdn_logc,
           u32* gdn_logk, float* gdn_mixer, u32* a_fx, float* a_sc, float* gdn_y, float* res, const float* inject) {
    (void) ph; (void) head; (void) w_qkv; (void) w_z; (void) w_alpha; (void) w_beta; (void) w_out;
    (void) gdn_taps; (void) gdn_dt; (void) gdn_rate; (void) gdn_gamma; (void) h_fx; (void) h_fs; (void) h_sc;
    (void) chain; (void) gdn_raw; (void) gdn_z; (void) gdn_ab; (void) gdn_state; (void) gdn_past; (void) gdn_half;
    (void) gdn_logd; (void) gdn_logc; (void) gdn_logk; (void) gdn_mixer; (void) a_fx; (void) a_sc; (void) gdn_y;
    (void) res; (void) inject;
    constexpr int QZ_W = SlabCfg<F_Q5_K, D::ROW, GDN_A_DIM, H, kProgWgs, false>::LDS_WORDS;
    constexpr int RC_W = delta_lds<D>(B);
    constexpr int OUT_W = SlabCfg<F_Q8_0, H, 0, GDN_A_DIM, kProgWgs, FUSE_HC_WRITE>::LDS_WORDS;
    constexpr int MAX_W = (QZ_W > RC_W ? (QZ_W > OUT_W ? QZ_W : OUT_W) : (RC_W > OUT_W ? RC_W : OUT_W));
    alignas(16) __shared__ float lds_buf[kGroupHead + MAX_W];
#ifndef FORGE_LANES
    const FORGE_AS4 GdnKArgs* const ka = (const FORGE_AS4 GdnKArgs*) __builtin_amdgcn_kernarg_segment_ptr();
    LF* const l3 = (LF*) lds_buf;
    LI* const sd = (LI*) lds_buf;
    stamp_start(ka);
    const auto fn0 = [&](int j) __attribute__((always_inline)) { p_gdn_qzab<D, GDN_A_DIM>(ka, j, l3); };
    const auto fn1 = [&](int j) __attribute__((always_inline)) { p_gdn_rec<D, GDN_A_DIM>(ka, j, l3); };
    const auto fn2 = [&](int j) __attribute__((always_inline)) { p_gdn_fold_pack<D, GDN_A_DIM>(ka, j, l3); };
    const auto fn3 = [&](int j) __attribute__((always_inline)) { p_gdn_out<D, GDN_A_DIM, FUSE_HC_WRITE>(ka, j, l3); };

    team_work_dyn<1>(ka, 0, (u32) kProgWgs, sd, claim_u32<1>(ka, 0, sd), fn0);
    if (!team_pass_dyn<1, 2>(ka, 0, (u32) kProgWgs, sd, fn0)) return;

#pragma nounroll
    for (;;) {
        const FORGE_AS4 GdnKArgs* const ka1 = (const FORGE_AS4 GdnKArgs*) __builtin_amdgcn_kernarg_segment_ptr();
        team_work_dyn<1>(ka1, 1, (u32) D::VH, (LI*) lds_buf, claim_u32<1>(ka1, 1, (LI*) lds_buf), fn1);
        const int g = team_gate_dyn<2>(ka1, 1, (u32) D::VH, (LI*) lds_buf);
        if (g == G_DEAD) return;
        acquire_all();
        if (g == G_PASS) break;
    }

    constexpr u32 J2 = (u32) (D::VH / 2 + B);
    team_work_dyn<1>(ka, 2, J2, sd, claim_u32<1>(ka, 2, sd), fn2);
    if (!team_pass_dyn<1, 2>(ka, 2, J2, sd, fn2)) return;

    team_work_dyn<1>(ka, 3, (u32) kProgWgs, sd, claim_u32<1>(ka, 3, sd), fn3);
#else
    (void) lds_buf;
#endif
}

struct HcKArgs {
    u32* ph;
    u32* head;
    const float* res;
    const float* norm_w;
    const uint8_t* down_w;
    const uint8_t* up_w;
    const uint8_t* inj_w;
    const float* router_w;
    const float* ones;
    float* xn;
    u32* hc_fx;
    float* hc_sc;
    float* lo;
    float* inject;
    u32* lo_fx;
    float* lo_sc;
    float* gate;
    float* mixed;
    u32* h_fx;
    float* h_fs;
    float* h_sc;
    float* logits;
    u32* pick;
    float* weight;
    u32* wire_tx;
};
static_assert(sizeof(HcKArgs) == 25 * 8);

PROG_PHASE_FN void p_hc_norm(PROG_KA(HcKArgs) ka_, int job_, LF* l3) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    const int idx = rfl(job_);
    const int b = idx / HC, c = idx % HC;
    const int w = (int) (threadIdx.x >> 5);
    LdsReal* const red = (LdsReal*) l3 + kGroupHead;
    const Gptr<const float> R = uni_g(ka->res) + ((size_t) b * HC + c) * H;
    const Gptr<const float> gamma = uni_g(ka->norm_w) + (size_t) c * H;
    const Gptr<float> xn = uni_g(ka->xn) + ((size_t) b * HC + c) * H;
    constexpr int N = H / 256;
    float rv[N], gv[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const int d = (int) threadIdx.x + k * 256;
        rv[k] = R[d];
        gv[k] = gamma[d];
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < N; ++k) ss = fmaf(rv[k], rv[k], ss);
    ss = team_sum<8>(ss, w, red);
    const float inv = rsqn(fmaf(ss, 1.f / (float) H, RMS_EPS));
#pragma unroll
    for (int k = 0; k < N; ++k) xn[(int) threadIdx.x + k * 256] = (rv[k] * inv) * gv[k];
}

PROG_PHASE_FN void p_hc_q8192(PROG_KA(HcKArgs) ka_, int job_, LF* l3) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    const int b = rfl(job_), w = (int) (threadIdx.x >> 5);
    LdsReal* const red = (LdsReal*) l3 + kGroupHead;
    float z[Cols<HC_DIM, 8>::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < Cols<HC_DIM, 8>::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (Cols<HC_DIM, 8>::on(i, w)) {
            load8(uni_g(ka->xn) + (size_t) b * HC_DIM + Cols<HC_DIM, 8>::group(i, w) * 256 + lane_id() * 8, z[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    const float sc = act_scale(team_max<8>(am, w, red));
    const float k = rcpn(sc);
    const Gptr<u32> fx = uni_g(ka->hc_fx);
#pragma unroll
    for (int i = 0; i < Cols<HC_DIM, 8>::NG; ++i)
        if (Cols<HC_DIM, 8>::on(i, w)) emit8_flat<B, false>(fx, Gptr<float>(nullptr), b, Cols<HC_DIM, 8>::group(i, w), z[i], k);
    const Gptr<float> scale = uni_g(ka->hc_sc);
    if (!threadIdx.x) scale[b] = sc;
}

template <bool HAS_INJ>
PROG_PHASE_FN void p_hc_down(PROG_KA(HcKArgs) ka_, int job_, LF* l3) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    float* const lds = (float*) l3 + kGroupHead;
    slab_flat_rows_job<F_Q8_0, HC_LR, HAS_INJ ? HC : 0, HC_DIM, kProgWgs, false>(
        ka->down_w, HAS_INJ ? ka->inj_w : nullptr, ka->hc_fx, nullptr, ka->hc_sc,
        ka->lo, HAS_INJ ? ka->inject : nullptr, nullptr, nullptr, job, lds);
}

PROG_PHASE_FN void p_hc_silu(PROG_KA(HcKArgs) ka_, int job_, LF*) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    (void) job_;
    const int b = rfl((int) (threadIdx.x >> 5));
    if (b >= B) return;
    const int lane = lane_id();
    float z[8], am = 0.f;
    load8(uni_g(ka->lo) + (size_t) b * HC_LR + lane * 8, z);
    const float inv_hc = 1.f / (float) HC;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        z[j] = act<Act::Silu>(z[j] * inv_hc, 0.f);
        am = fmaxf(am, fabsf(z[j]));
    }
    const float sc = act_scale(wmax32(am));
    emit8_flat<B, false>(uni_g(ka->lo_fx), Gptr<float>(nullptr), b, 0, z, rcpn(sc));
    const Gptr<float> scale = uni_g(ka->lo_sc);
    if (!lane) scale[b] = sc;
}

PROG_PHASE_FN void p_hc_up_q6k(PROG_KA(HcKArgs) ka_, int job_, LF*) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    const int wave = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const int team = job * 8 + wave;
    constexpr int TEAMS = kProgWgs * 8;
    const int r0 = rfl(team * HC_DIM / TEAMS), r1 = rfl((team + 1) * HC_DIM / TEAMS);
    if (r0 >= r1) return;
    const int half = lane >> 4;
    const int qgrp = (lane >> 2) & 3;
    const int sub4 = lane & 3;
    const int l0 = sub4 * 8;
    const int is = l0 >> 4;
    const int sc_idx = 8 * half + is + 2 * qgrp;
    const int shift_lo = (qgrp >= 2) ? 4 : 0;
    const int shift_hi = 2 * qgrp;
    const int ql_off = 64 * half + (qgrp & 1) * 32 + l0;
    const int qh_off = 128 + 32 * half + l0;
    const int x_sub = half * 32 + qgrp * 8 + sub4 * 2;
    const Gptr<const u32x4> x4 = (Gptr<const u32x4>) uni_g(ka->lo_fx);
    const u32x4 xv0 = x4[x_sub];
    const u32x4 xv1 = x4[x_sub + 1];
    const Gptr<const uint8_t> w_base = uni_g(ka->up_w);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(ka->lo_sc);
    const Gptr<float> out = uni_g(ka->gate);
    struct Blk {
        u32 ql0, ql1, qh0, qh1;
        unsigned short d_raw;
        int8_t sc_raw;
    };
    const auto load_row = [&](int r) __attribute__((always_inline)) {
        const Gptr<const uint8_t> p = w_base + (size_t) r * 210u;
        Blk bk;
        bk.ql0 = read_u32_unaligned(p + ql_off);
        bk.ql1 = read_u32_unaligned(p + ql_off + 4);
        bk.qh0 = read_u32_unaligned(p + qh_off);
        bk.qh1 = read_u32_unaligned(p + qh_off + 4);
        __builtin_memcpy(&bk.d_raw, p + 208, 2);
        bk.sc_raw = (int8_t) p[192 + sc_idx];
        return bk;
    };
    const auto run_row = [&](int r, const Blk& cur) __attribute__((always_inline)) {
        const float sc = (float) __builtin_bit_cast(_Float16, cur.d_raw) * (float) cur.sc_raw;
        const u32 ql[2] = {cur.ql0, cur.ql1}, qh[2] = {cur.qh0, cur.qh1};
        const u32x4 xv[2] = {xv0, xv1};
        int v[4] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32 raw = ((ql[j] >> shift_lo) & 0x0f0f0f0fu) | (((qh[j] >> shift_hi) & 0x03030303u) << 4);
            const u32 neg = (raw & 0x20202020u) ^ 0x20202020u;
            const u32 code = (raw & 0x1f1f1f1fu) | (neg * 7u);
            v[0] = dot4(code, xv[j].x, v[0]);
            v[1] = dot4(code, xv[j].y, v[1]);
            v[2] = dot4(code, xv[j].z, v[2]);
            v[3] = dot4(code, xv[j].w, v[3]);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float y = wsum32(sc * (float) v[b]);
            if (!lane) out[(size_t) b * HC_DIM + r] = y * xs[b];
        }
    };
    Blk cur = load_row(r0);
#pragma nounroll
    for (int r = r0; r < r1 - 1; ++r) {
        const Blk nxt = load_row(r + 1);
        FORGE_PIN();
        run_row(r, cur);
        cur = nxt;
    }
    run_row(r1 - 1, cur);
}

PROG_PHASE_FN void p_hc_up_q8(PROG_KA(HcKArgs) ka_, int job_, LF*) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    const int wave = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const int team = job * 8 + wave;
    constexpr int TEAMS = kProgWgs * 8;
    const int r0 = rfl(team * HC_DIM / TEAMS), r1 = rfl((team + 1) * HC_DIM / TEAMS);
    if (r0 >= r1) return;
    const int sub = lane & 7, slot = lane >> 3;
    FlatActs x;
    load_flat_acts<F_Q8_0>(x, ka->lo_fx, nullptr, 0, sub);
    const float FORGE_AS4* xs = (const float FORGE_AS4*) uni(ka->lo_sc);
    const Gptr<float> out = uni_g(ka->gate);
#pragma nounroll
    for (int rb = r0; rb < r1; rb += 4) {
        const int r = rb + slot;
        const bool alive = r < r1;
        const Raw rw = get_raw<F_Q8_0>(ka->up_w, (size_t) (alive ? r : r0) * 272u, sub);
        const Dec d = dec_raw<F_Q8_0>(rw, sub, Nibs{});
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float acc = (float) dot16_u(d.wb, x.b[t], dot16_u(d.wa, x.a[t], 0)) * d.fa;
            acc += xlanef<1>(acc);
            acc += xlanef<2>(acc);
            acc += xlanef<4>(acc);
            if (alive && sub == 0) out[(size_t) t * HC_DIM + r] = acc * xs[t];
        }
    }
}

PROG_PHASE_FN void p_hc_mean(PROG_KA(HcKArgs) ka_, int job_, LF* l3) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    const int b = rfl(job_), w = (int) (threadIdx.x >> 5), lane = lane_id();
    LdsReal* const red = (LdsReal*) l3 + kGroupHead;
    const Gptr<const f32x4> xn = (Gptr<const f32x4>) (uni_g(ka->xn) + (size_t) b * HC * H);
    const Gptr<const f32x4> gate = (Gptr<const f32x4>) (uni_g(ka->gate) + (size_t) b * HC * H);
    const Gptr<f32x4> mixed = (Gptr<f32x4>) (uni_g(ka->mixed) + (size_t) b * H);
    constexpr int H4 = H / 4;
    const int d0 = w * 64 + lane * 2;
    float v[8], am = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int d = d0 + p;
        f32x4 s = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const size_t idx = (size_t) c * H4 + d;
            const f32x4 xv = xn[idx], gv = gate[idx];
#pragma unroll
            for (int k = 0; k < 4; ++k) s[k] = fmaf(xv[k], sigmn(gv[k]), s[k]);
        }
        s = s * (1.f / (float) HC);
        mixed[d] = s;
        v[p * 4 + 0] = s[0];
        v[p * 4 + 1] = s[1];
        v[p * 4 + 2] = s[2];
        v[p * 4 + 3] = s[3];
#pragma unroll
        for (int k = 0; k < 4; ++k) am = fmaxf(am, fabsf(s[k]));
    }
    const float sc = act_scale(team_max<8>(am, w, red));
    emit8_flat<B, true>(uni_g(ka->h_fx), uni_g(ka->h_fs), b, w, v, rcpn(sc));
    const Gptr<float> scale = uni_g(ka->h_sc);
    if (!threadIdx.x) scale[b] = sc;
}

PROG_PHASE_FN void p_hc_pack_trunk(PROG_KA(HcKArgs) ka_, int job_, LF*) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    (void) job_;
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4, FS_W = B * H / 32;
    const Gptr<const u32x4> fx4 = (Gptr<const u32x4>) uni_g(ka->h_fx);
    const Gptr<u32x4> out4 = (Gptr<u32x4>) uni_g(ka->wire_tx);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) out4[i] = fx4[i];
    const Gptr<const float> fs = uni_g(ka->h_fs);
    const Gptr<const float> sc = uni_g(ka->h_sc);
    const Gptr<u32> out = uni_g(ka->wire_tx);
    if (tid < FS_W) out[FX_W + tid] = __builtin_bit_cast(u32, fs[tid]);
    if (tid < B) out[FX_W + FS_W + tid] = __builtin_bit_cast(u32, sc[tid]);
}

PROG_PHASE_FN void p_hc_route_proj_wave(PROG_KA(HcKArgs) ka_, int row_) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    const int row = rfl(row_), lane = lane_id();
    const Gptr<const float> w = uni_g(ka->router_w) + (size_t) row * H;
    const Gptr<const float> x = uni_g(ka->mixed);
    float acc[B] = {};
#pragma nounroll
    for (int c = lane; c < H; c += 128) {
        const float w0 = w[c], w1 = w[c + 32], w2 = w[c + 64], w3 = w[c + 96];
        float xv[4][B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const Gptr<const float> xb = x + (size_t) b * H + c;
            xv[0][b] = xb[0];
            xv[1][b] = xb[32];
            xv[2][b] = xb[64];
            xv[3][b] = xb[96];
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float a = acc[b];
            a = fmaf(w0, xv[0][b], a);
            a = fmaf(w1, xv[1][b], a);
            a = fmaf(w2, xv[2][b], a);
            a = fmaf(w3, xv[3][b], a);
            acc[b] = a;
        }
    }
    const Gptr<float> out = uni_g(ka->logits);
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * NE + row] = y;
    }
}

PROG_PHASE_FN void p_hc_route_wave(PROG_KA(HcKArgs) ka_, int b_) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    route_job<NE, K, 1, B, Score::Softmax>({ka->logits, ka->ones, nullptr, ka->pick, ka->weight}, b_);
}

PROG_PHASE_FN void p_hc_pack_hub(PROG_KA(HcKArgs) ka_, int job_, LF*) {
    PROG_KA(HcKArgs) const ka = uni(ka_);
    (void) job_;
    const int tid = (int) threadIdx.x;
    constexpr int FX_W = B * H / 4;
    const Gptr<const u32x4> fx4 = (Gptr<const u32x4>) uni_g(ka->h_fx);
    const Gptr<u32x4> out4 = (Gptr<u32x4>) uni_g(ka->wire_tx);
#pragma unroll
    for (int i = tid; i < FX_W / 4; i += 256) out4[i] = fx4[i];
    const Gptr<const float> sc = uni_g(ka->h_sc);
    const Gptr<const u32> pk = uni_g(ka->pick);
    const Gptr<const float> wt = uni_g(ka->weight);
    const Gptr<u32> out = uni_g(ka->wire_tx);
    if (tid < B) out[FX_W + tid] = __builtin_bit_cast(u32, sc[tid]);
    if (tid < N_PICKS) {
        out[FX_W + B + tid] = pk[tid];
        out[FX_W + B + N_PICKS + tid] = __builtin_bit_cast(u32, wt[tid]);
    }
}

template <bool UP_Q8, bool HAS_INJ, int TAIL_MODE>
__global__ void __launch_bounds__(256)
k_prog_hc(u32* ph, u32* head, const float* res, const float* norm_w, const uint8_t* down_w, const uint8_t* up_w,
          const uint8_t* inj_w, const float* router_w, const float* ones, float* xn, u32* hc_fx, float* hc_sc,
          float* lo, float* inject, u32* lo_fx, float* lo_sc, float* gate, float* mixed, u32* h_fx, float* h_fs,
          float* h_sc, float* logits, u32* pick, float* weight, u32* wire_tx) {
    (void) ph; (void) head; (void) res; (void) norm_w; (void) down_w; (void) up_w; (void) inj_w;
    (void) router_w; (void) ones; (void) xn; (void) hc_fx; (void) hc_sc; (void) lo; (void) inject;
    (void) lo_fx; (void) lo_sc; (void) gate; (void) mixed; (void) h_fx; (void) h_fs; (void) h_sc;
    (void) logits; (void) pick; (void) weight; (void) wire_tx;
    constexpr int DN_W = SlabCfg<F_Q8_0, HC_LR, HAS_INJ ? HC : 0, HC_DIM, kProgWgs, false>::LDS_WORDS;
    alignas(16) __shared__ float lds_buf[kGroupHead + (DN_W > 64 ? DN_W : 64)];
#ifndef FORGE_LANES
    const FORGE_AS4 HcKArgs* const ka = (const FORGE_AS4 HcKArgs*) __builtin_amdgcn_kernarg_segment_ptr();
    LF* const l3 = (LF*) lds_buf;
    LI* const sd = (LI*) lds_buf;
    stamp_start(ka);
    const auto fn0 = [&](int j) __attribute__((always_inline)) { p_hc_norm(ka, j, l3); };
    const auto fn1 = [&](int j) __attribute__((always_inline)) { p_hc_q8192(ka, j, l3); };
    const auto fn2 = [&](int j) __attribute__((always_inline)) { p_hc_down<HAS_INJ>(ka, j, l3); };
    const auto fn3 = [&](int j) __attribute__((always_inline)) { p_hc_silu(ka, j, l3); };
    const auto fn4 = [&](int j) __attribute__((always_inline)) {
        if constexpr (UP_Q8) p_hc_up_q8(ka, j, l3);
        else p_hc_up_q6k(ka, j, l3);
    };
    const auto fn5 = [&](int j) __attribute__((always_inline)) { p_hc_mean(ka, j, l3); };

    team_work_dyn<1>(ka, 0, (u32) (B * HC), sd, claim_u32<1>(ka, 0, sd), fn0);
    if (!team_pass_dyn<1, 2>(ka, 0, (u32) (B * HC), sd, fn0)) return;

    team_work_dyn<1>(ka, 1, (u32) B, sd, claim_u32<1>(ka, 1, sd), fn1);
    if (!team_pass_dyn<1, 2>(ka, 1, (u32) B, sd, fn1)) return;

    team_work_dyn<1>(ka, 2, (u32) kProgWgs, sd, claim_u32<1>(ka, 2, sd), fn2);
    if (!team_pass_dyn<1, 2>(ka, 2, (u32) kProgWgs, sd, fn2)) return;

    team_work_dyn<1>(ka, 3, 1u, sd, claim_u32<1>(ka, 3, sd), fn3);
    if (!team_pass_dyn<1, 2>(ka, 3, 1u, sd, fn3)) return;

    team_work_dyn<1>(ka, 4, (u32) kProgWgs, sd, claim_u32<1>(ka, 4, sd), fn4);
    if (!team_pass_dyn<1, 2>(ka, 4, (u32) kProgWgs, sd, fn4)) return;

    team_work_dyn<1>(ka, 5, (u32) B, sd, claim_u32<1>(ka, 5, sd), fn5);

    if constexpr (TAIL_MODE == 1) {
        if (!team_pass_dyn<1, 2>(ka, 5, (u32) B, sd, fn5)) return;
        const auto fn6 = [&](int j) __attribute__((always_inline)) { p_hc_pack_trunk(ka, j, l3); };
        team_work_dyn<1>(ka, 6, 1u, sd, claim_u32<1>(ka, 6, sd), fn6);
    } else if constexpr (TAIL_MODE == 2) {
        if (!team_pass_dyn<1, 2>(ka, 5, (u32) B, sd, fn5)) return;
        const auto fn6 = [&](int j) __attribute__((always_inline)) { p_hc_route_proj_wave(ka, j); };
        team_work_dyn<8>(ka, 6, (u32) NE, sd, claim_u32<8>(ka, 6, sd), fn6);
        if (!team_pass_dyn<8, 2>(ka, 6, (u32) NE, sd, fn6)) return;
        const auto fn7 = [&](int j) __attribute__((always_inline)) { p_hc_route_wave(ka, j); };
        team_work_dyn<8>(ka, 7, (u32) B, sd, claim_u32<8>(ka, 7, sd), fn7);
        if (!team_pass_dyn<8, 2>(ka, 7, (u32) B, sd, fn7)) return;
        const auto fn8 = [&](int j) __attribute__((always_inline)) { p_hc_pack_hub(ka, j, l3); };
        team_work_dyn<1>(ka, 8, 1u, sd, claim_u32<1>(ka, 8, sd), fn8);
    }
#else
    (void) lds_buf;
#endif
}

struct MoeKArgs {
    u32* ph;
    u32* head;
    const u32* pick;
    const u32* where;
    const float* weight;
    const u32* plane_a;
    const u32* plane_b;
    const u32* h_fx;
    const float* h_sc;
    const float* mixed;
    const float* shared_gate_w;
    const uint8_t* shared_up_w;
    const uint8_t* shared_down_w;
    const float* ones;
    PlanHead* plan_head;
    PlaneCall* plan_calls;
    u32* plan_cold;
    float* gain;
    float* hid;
    u32* hf;
    float* hs;
    float* hn;
    float* stage;
    float* partial;
    float* sg;
    float* gate_up;
    u32* f_fx;
    float* f_sc;
    float* sh_out;
};
static_assert(sizeof(MoeKArgs) == 29 * 8);

FORGE_FI void wave_lds_fence() {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    lds_barrier();
#endif
}

FORGE_FI void plan_wave_job(const Plan& a, LdsWord* lds) {
    constexpr int N = NE / 32, E = (B * K + 31) / 32;
    const int lane = lane_id();
    const Gptr<const u32> pick = uni_g(a.pick), where = uni_g(a.where);
    const Gptr<const float> weight = uni_g(a.weight);
    LdsWord* at = lds + NE;
#pragma unroll
    for (int j = 0; j < N; ++j) lds[j * 32 + lane] = 0u;
    wave_lds_fence();
    u32 e[E];
    float g[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        const int n = i * 32 + lane;
        e[i] = 0u;
        g[i] = 0.f;
        if (n < B * K) {
            e[i] = pick[n];
            g[i] = weight[n];
            const bool heavy = g[i] >= a.cut * weight[n / K * K];
            (void) __hip_atomic_fetch_or(lds + e[i], 1u << (n / K) | (heavy ? kBothPlanes : 0u), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
    }
    wave_lds_fence();
    const Gptr<PlaneCall> calls = uni_g(a.calls);
    const Gptr<u32> cold = uni_g(a.cold);
    u32 warm = 0u, away = 0u, bare = 0u, pairs = 0u;
    const u32 below = (1u << lane) - 1u;
#pragma nounroll
    for (int j = 0; j < N; ++j) {
        const int x = j * 32 + lane;
        const u32 want = lds[x];
        const bool used = want != 0u;
        u32 sa = kNotHeld, sb = kNotHeld;
        if (used) {
            const u32x2 wh = *(const Gptr<const u32x2>) (where + x * 2);
            sa = wh.x;
            sb = wh.y;
        }
        const bool held = used && sa != kNotHeld, both = held && (want & kBothPlanes) && sb != kNotHeld;
        const u32 h = ballot(held), c = ballot(used && !held);
        bare += (u32) __builtin_popcount(ballot(held && (want & kBothPlanes) && !both));
        const u32 n = held ? warm + (u32) __builtin_popcount(h & below) : kNotHeld;
        if (held) {
            *(Gptr<u32x4>) (calls + n) = u32x4{(u32) x, sa, both ? sb : kNotHeld, want & 0xffffu};
        } else if (used) {
            const u32 m = away + (u32) __builtin_popcount(c & below);
            *(Gptr<u32x2>) (cold + m * 2) = u32x2{(u32) x, want};
        }
        at[x] = n;
        warm += (u32) __builtin_popcount(h);
        away += (u32) __builtin_popcount(c);
    }
    wave_lds_fence();
    const Gptr<float> gain = uni_g(a.gain);
#pragma unroll
    for (int i = 0; i < E; ++i) {
        const int n = i * 32 + lane;
        u32 to = kNotHeld;
        if (n < B * K) to = at[e[i]];
        if (to != kNotHeld) gain[to * B + n / K] = g[i];
        pairs += (u32) __builtin_popcount(ballot(to != kNotHeld));
    }
    const Gptr<PlanHead> head = uni_g(a.head);
    if (lane == 0) {
        head->calls = warm;
        head->cold = away;
        head->short_b = bare;
        head->pairs = pairs;
    }
}

template <bool WITH_SHARED>
PROG_PHASE_FN void p_moe_p0(PROG_KA(MoeKArgs) ka_, int job_, LF* l3) {
    PROG_KA(MoeKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    if constexpr (WITH_SHARED) {
        if (job < 32) {
            float* const lds = (float*) l3 + kGroupHead;
            slab_flat_rows_job<F_Q8_0, 2 * F, 0, H, 32, false>(
                ka->shared_up_w, nullptr, ka->h_fx, nullptr, ka->h_sc, ka->gate_up, nullptr, nullptr, nullptr, job, lds);
            return;
        }
    }
    const int w = rfl((int) (threadIdx.x >> 5));
    if (w == 0) {
        LdsWord* const pl = (LdsWord*) l3 + kGroupHead;
        plan_wave_job({ka->pick, ka->where, ka->weight, ka->plan_head, ka->plan_calls, ka->plan_cold, ka->gain, 0.f}, pl);
    } else if constexpr (WITH_SHARED) {
        if (w == 1) {
            const int lane = lane_id();
            const Gptr<const float> gw = uni_g(ka->shared_gate_w);
            const Gptr<const float> x = uni_g(ka->mixed);
            float acc[B] = {};
#pragma nounroll
            for (int c = lane; c < H; c += 128) {
                const float w0 = gw[c], w1 = gw[c + 32], w2 = gw[c + 64], w3 = gw[c + 96];
                float xv[4][B];
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const Gptr<const float> xb = x + (size_t) b * H + c;
                    xv[0][b] = xb[0];
                    xv[1][b] = xb[32];
                    xv[2][b] = xb[64];
                    xv[3][b] = xb[96];
                }
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float a = acc[b];
                    a = fmaf(w0, xv[0][b], a);
                    a = fmaf(w1, xv[1][b], a);
                    a = fmaf(w2, xv[2][b], a);
                    a = fmaf(w3, xv[3][b], a);
                    acc[b] = a;
                }
            }
            const Gptr<float> out = uni_g(ka->sg);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float y = wsum32(acc[b]);
                if (!lane) out[b] = y;
            }
        }
    }
}

template <bool WITH_SHARED>
PROG_PHASE_FN void p_moe_up_wave(PROG_KA(MoeKArgs) ka_, int job_) {
    PROG_KA(MoeKArgs) const ka = uni(ka_);
    int job = rfl(job_);
    if constexpr (WITH_SHARED) {
        if (job < B) {
            const int b = job, lane = lane_id();
            const float f = ((const float FORGE_AS4*) uni(ka->ones))[b];
            const Gptr<const float> at0 = uni_g(ka->gate_up) + (size_t) b * (2 * F) + lane * 8;
            const Gptr<const float> at1 = at0 + 256;
            float g0[8], u0[8], z0[8], g1[8], u1[8], z1[8], am = 0.f;
            load8(at0, g0);
            load8(at0 + F, u0);
            load8(at1, g1);
            load8(at1 + F, u1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                z0[j] = act<Act::Silu>(g0[j] * f, 0.f) * (u0[j] * f);
                am = fmaxf(am, fabsf(z0[j]));
                z1[j] = act<Act::Silu>(g1[j] * f, 0.f) * (u1[j] * f);
                am = fmaxf(am, fabsf(z1[j]));
            }
            const float sc = act_scale(wmax32(am)), k = rcpn(sc);
            emit8_flat<B, false>(uni_g(ka->f_fx), Gptr<float>(nullptr), b, 0, z0, k);
            emit8_flat<B, false>(uni_g(ka->f_fx), Gptr<float>(nullptr), b, 1, z1, k);
            const Gptr<float> scale = uni_g(ka->f_sc);
            if (!lane) scale[b] = sc;
            return;
        }
        job -= B;
    }
    using E = QwenMoE;
    const int n = job / (E::UP / 32);
    const int row = (job % (E::UP / 32)) * 32 + lane_id();
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*) uni(ka->plan_calls + n);
    const auto pa = uni_g(ka->plane_a) + (size_t) c[1] * (E::A_BYTES / 4);
    const auto pb = uni_g(ka->plane_b) + (size_t) c[2] * (E::B_BYTES / 4);
    const auto x = (const u32 FORGE_AS4*) uni(ka->h_fx);
    const auto sc = (const float FORGE_AS4*) uni(ka->h_sc);
    const auto out = uni_g(ka->hid) + (size_t) n * B * E::UP;
    u32 rows = c[3];
    by_rows(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
        float y[T];
        plane_rows<E::CODEC, H, T, true, B>(pa, pb, pa + E::AUX_AT / 4, 0, row, x, nullptr, B, who, y);
#pragma unroll
        for (int t = 0; t < T; ++t) out[(size_t) who[t] * E::UP + row] = y[t] * sc[who[t]];
    });
}

template <bool WITH_SHARED>
PROG_PHASE_FN void p_moe_mid_wave(PROG_KA(MoeKArgs) ka_, int job_) {
    PROG_KA(MoeKArgs) const ka = uni(ka_);
    int job = rfl(job_);
    if constexpr (WITH_SHARED) {
        if (job < 128) {
            const int lane = lane_id(), half = lane >> 4, sub = lane & 7, sb = (lane >> 3) & 1;
            FlatActs x;
            load_flat_acts<F_Q8_0>(x, ka->f_fx, nullptr, sb, sub);
            const Gptr<float> out = uni_g(ka->sh_out);
            const int r_base = job * 16 + half;
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const int r = r_base + k * 2;
                const Raw rw = get_raw<F_Q8_0>(ka->shared_down_w, (size_t) r * 544u + (size_t) sb * 272u, sub);
                const Dec d = dec_raw<F_Q8_0>(rw, sub, Nibs{});
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float acc = (float) dot16_u(d.wb, x.b[t], dot16_u(d.wa, x.a[t], 0)) * d.fa;
                    acc += xlanef<1>(acc);
                    acc += xlanef<2>(acc);
                    acc += xlanef<4>(acc);
                    acc += xlanef<8>(acc);
                    if ((lane & 15) == 0) out[(size_t) t * H + r] = acc;
                }
            }
            return;
        }
        job -= 128;
    }
    plane_mid_job<QwenMoE, B, Act::Silu>({ka->plan_head, ka->plan_calls, ka->hid, ka->hf, ka->hs, ka->hn, 0.f}, job);
}

PROG_PHASE_FN void p_moe_down_wave(PROG_KA(MoeKArgs) ka_, int job_) {
    PROG_KA(MoeKArgs) const ka = uni(ka_);
    using E = QwenMoE;
    const int job = rfl(job_);
    const int n = job / (H / 32);
    const int row = (job % (H / 32)) * 32 + lane_id();
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*) uni(ka->plan_calls + n);
    const auto pa = uni_g(ka->plane_a) + (size_t) c[1] * (E::A_BYTES / 4);
    const auto pb = uni_g(ka->plane_b) + (size_t) c[2] * (E::B_BYTES / 4);
    const auto x = (const u32 FORGE_AS4*) uni(ka->hf + (size_t) n * B * (F / 4));
    const auto gs = (const float FORGE_AS4*) uni(ka->hs + (size_t) n * B * (F / 32));
    const auto out = uni_g(ka->stage) + (size_t) n * B * H;
    u32 rows = c[3];
    by_rows(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
        float y[T];
        plane_rows<E::DOWN_CODEC, F, T, true, B>(pa + E::UP_CODES / 4, pb + E::UP_CODES / 4,
            pa + (E::AUX_AT + E::pad(E::UP_AUX)) / 4, 0, row, x, gs, B, who, y);
#pragma unroll
        for (int t = 0; t < T; ++t) out[(size_t) who[t] * H + row] = y[t];
    });
}

PROG_PHASE_FN void p_moe_sum_wave(PROG_KA(MoeKArgs) ka_, int job_) {
    PROG_KA(MoeKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    const int b = job / (H / 32);
    const int row = (job % (H / 32)) * 32 + lane_id();
    const int count = (int) ((const u32 FORGE_AS4*) uni(ka->plan_head))[0];
    const auto list = (const u32 FORGE_AS4*) uni(ka->plan_calls);
    const auto y = uni_g(ka->stage) + (size_t) b * H + row;
    const auto sc = (const float FORGE_AS4*) uni(ka->hn + b);
    const auto wt = (const float FORGE_AS4*) uni(ka->gain + b);
    float acc = 0.f;
#pragma nounroll
    for (int n = 0; n < count; ++n)
        if (list[n * 4 + 3] & (1u << b))
            acc = fmaf(y[(size_t) n * B * H], sc[n * B] * wt[n * B] * (1.f / Book<QwenMoE::DOWN_CODEC>::unit), acc);
    uni_g(ka->partial)[(size_t) b * H + row] = acc;
}

template <bool WITH_SHARED>
__global__ void __launch_bounds__(256)
k_prog_moe(u32* ph, u32* head, const u32* pick, const u32* where, const float* weight, const u32* plane_a,
           const u32* plane_b, const u32* h_fx, const float* h_sc, const float* mixed, const float* shared_gate_w,
           const uint8_t* shared_up_w, const uint8_t* shared_down_w, const float* ones, PlanHead* plan_head,
           PlaneCall* plan_calls, u32* plan_cold, float* gain, float* hid, u32* hf, float* hs, float* hn,
           float* stage, float* partial, float* sg, float* gate_up, u32* f_fx, float* f_sc, float* sh_out) {
    (void) ph; (void) head; (void) pick; (void) where; (void) weight; (void) plane_a; (void) plane_b;
    (void) h_fx; (void) h_sc; (void) mixed; (void) shared_gate_w; (void) shared_up_w; (void) shared_down_w;
    (void) ones; (void) plan_head; (void) plan_calls; (void) plan_cold; (void) gain; (void) hid; (void) hf;
    (void) hs; (void) hn; (void) stage; (void) partial; (void) sg; (void) gate_up; (void) f_fx; (void) f_sc;
    (void) sh_out;
    constexpr int SHU_W = SlabCfg<F_Q8_0, 2 * F, 0, H, 32, false>::LDS_WORDS;
    constexpr int PL_W = plan_lds<NE>();
    constexpr int MAX_W = SHU_W > PL_W ? SHU_W : PL_W;
    alignas(16) __shared__ float lds_buf[kGroupHead + MAX_W];
#ifndef FORGE_LANES
    const FORGE_AS4 MoeKArgs* const ka = (const FORGE_AS4 MoeKArgs*) __builtin_amdgcn_kernarg_segment_ptr();
    LF* const l3 = (LF*) lds_buf;
    LI* const sd = (LI*) lds_buf;
    stamp_start(ka);
    constexpr u32 J0 = WITH_SHARED ? 33u : 1u;
    const auto fn0 = [&](int j) __attribute__((always_inline)) { p_moe_p0<WITH_SHARED>(ka, j, l3); };
    team_work_dyn<1>(ka, 0, J0, sd, claim_u32<1>(ka, 0, sd), fn0);
    if (!team_pass_dyn<1, 2>(ka, 0, J0, sd, fn0)) return;

    const u32 count = peek(&ka->plan_head->calls);
    const u32 j1 = count * (u32) (QwenMoE::UP / 32) + (WITH_SHARED ? (u32) B : 0u);
    const auto fn1 = [&](int j) __attribute__((always_inline)) { p_moe_up_wave<WITH_SHARED>(ka, j); };
    if (j1 > 0u) team_work_dyn<8>(ka, 1, j1, sd, claim_u32<8>(ka, 1, sd), fn1);
    if (!team_pass_dyn<8, 2>(ka, 1, j1, sd, fn1)) return;

    const u32 j2 = count * (u32) B + (WITH_SHARED ? 128u : 0u);
    const auto fn2 = [&](int j) __attribute__((always_inline)) { p_moe_mid_wave<WITH_SHARED>(ka, j); };
    if (j2 > 0u) team_work_dyn<8>(ka, 2, j2, sd, claim_u32<8>(ka, 2, sd), fn2);
    if (!team_pass_dyn<8, 2>(ka, 2, j2, sd, fn2)) return;

    const u32 j3 = count * (u32) (H / 32);
    const auto fn3 = [&](int j) __attribute__((always_inline)) { p_moe_down_wave(ka, j); };
    if (j3 > 0u) team_work_dyn<8>(ka, 3, j3, sd, claim_u32<8>(ka, 3, sd), fn3);
    if (!team_pass_dyn<8, 2>(ka, 3, j3, sd, fn3)) return;

    constexpr u32 J4 = (u32) (B * (H / 32));
    const auto fn4 = [&](int j) __attribute__((always_inline)) { p_moe_sum_wave(ka, j); };
    team_work_dyn<8>(ka, 4, J4, sd, claim_u32<8>(ka, 4, sd), fn4);
#else
    (void) lds_buf;
#endif
}

#ifdef FORGE_LANES
template <class D, int GDN_A_DIM>
__global__ void kl_gdn_p0(const GdnKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + SlabCfg<F_Q5_K, D::ROW, GDN_A_DIM, H, kProgWgs, false>::LDS_WORDS];
    p_gdn_qzab<D, GDN_A_DIM>(ka, (int) blockIdx.x, (LF*) lds);
}
template <class D, int GDN_A_DIM>
__global__ void kl_gdn_p1(const GdnKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + delta_lds<D>(B)];
    p_gdn_rec<D, GDN_A_DIM>(ka, (int) blockIdx.x, (LF*) lds);
}
template <class D, int GDN_A_DIM>
__global__ void kl_gdn_p2(const GdnKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + 64];
    p_gdn_fold_pack<D, GDN_A_DIM>(ka, (int) blockIdx.x, (LF*) lds);
}
template <class D, int GDN_A_DIM, bool FUSE_HC_WRITE>
__global__ void kl_gdn_p3(const GdnKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + SlabCfg<F_Q8_0, H, 0, GDN_A_DIM, kProgWgs, FUSE_HC_WRITE>::LDS_WORDS];
    p_gdn_out<D, GDN_A_DIM, FUSE_HC_WRITE>(ka, (int) blockIdx.x, (LF*) lds);
}

__global__ void kl_hc_p0(const HcKArgs* ka) { alignas(16) __shared__ float lds[kGroupHead + 64]; p_hc_norm(ka, (int) blockIdx.x, (LF*) lds); }
__global__ void kl_hc_p1(const HcKArgs* ka) { alignas(16) __shared__ float lds[kGroupHead + 64]; p_hc_q8192(ka, (int) blockIdx.x, (LF*) lds); }
template <bool HAS_INJ>
__global__ void kl_hc_p2(const HcKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + SlabCfg<F_Q8_0, HC_LR, HAS_INJ ? HC : 0, HC_DIM, kProgWgs, false>::LDS_WORDS];
    p_hc_down<HAS_INJ>(ka, (int) blockIdx.x, (LF*) lds);
}
__global__ void kl_hc_p3(const HcKArgs* ka) { p_hc_silu(ka, (int) blockIdx.x, nullptr); }
template <bool UP_Q8>
__global__ void kl_hc_p4(const HcKArgs* ka) {
    if constexpr (UP_Q8) p_hc_up_q8(ka, (int) blockIdx.x, nullptr);
    else p_hc_up_q6k(ka, (int) blockIdx.x, nullptr);
}
__global__ void kl_hc_p5(const HcKArgs* ka) { alignas(16) __shared__ float lds[kGroupHead + 64]; p_hc_mean(ka, (int) blockIdx.x, (LF*) lds); }
__global__ void kl_hc_trunk(const HcKArgs* ka) { p_hc_pack_trunk(ka, (int) blockIdx.x, nullptr); }
__global__ void kl_hc_rproj(const HcKArgs* ka) { p_hc_route_proj_wave(ka, (int) blockIdx.x); }
__global__ void kl_hc_route(const HcKArgs* ka) { p_hc_route_wave(ka, (int) blockIdx.x); }
__global__ void kl_hc_hub(const HcKArgs* ka) { p_hc_pack_hub(ka, (int) blockIdx.x, nullptr); }

template <bool WITH_SHARED>
__global__ void kl_moe_p0(const MoeKArgs* ka) {
    constexpr int SHU_W = SlabCfg<F_Q8_0, 2 * F, 0, H, 32, false>::LDS_WORDS;
    alignas(16) __shared__ float lds[kGroupHead + SHU_W];
    p_moe_p0<WITH_SHARED>(ka, (int) blockIdx.x, (LF*) lds);
}
__global__ void kl_moe_disp(const MoeKArgs* ka) {
    alignas(16) __shared__ u32 pl[plan_lds<NE>()];
    plan_wave_job({ka->pick, ka->where, ka->weight, ka->plan_head, ka->plan_calls, ka->plan_cold, ka->gain, 0.f}, (LdsWord*) pl);
}
__global__ void kl_moe_shgate(const MoeKArgs* ka) {
    const int lane = lane_id();
    const Gptr<const float> gw = uni_g(ka->shared_gate_w);
    const Gptr<const float> x = uni_g(ka->mixed);
    float acc[B] = {};
#pragma nounroll
    for (int c = lane; c < H; c += 128) {
        const float w0 = gw[c], w1 = gw[c + 32], w2 = gw[c + 64], w3 = gw[c + 96];
        float xv[4][B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const Gptr<const float> xb = x + (size_t) b * H + c;
            xv[0][b] = xb[0]; xv[1][b] = xb[32]; xv[2][b] = xb[64]; xv[3][b] = xb[96];
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float a = acc[b];
            a = fmaf(w0, xv[0][b], a); a = fmaf(w1, xv[1][b], a);
            a = fmaf(w2, xv[2][b], a); a = fmaf(w3, xv[3][b], a);
            acc[b] = a;
        }
    }
    const Gptr<float> out = uni_g(ka->sg);
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[b] = y;
    }
}
template <bool WITH_SHARED>
__global__ void kl_moe_p1(const MoeKArgs* ka) { p_moe_up_wave<WITH_SHARED>(ka, (int) blockIdx.x); }
template <bool WITH_SHARED>
__global__ void kl_moe_p2(const MoeKArgs* ka) { p_moe_mid_wave<WITH_SHARED>(ka, (int) blockIdx.x); }
__global__ void kl_moe_p3(const MoeKArgs* ka) { p_moe_down_wave(ka, (int) blockIdx.x); }
__global__ void kl_moe_p4(const MoeKArgs* ka) { p_moe_sum_wave(ka, (int) blockIdx.x); }
#endif

struct QsaKArgs {
    u32* ph;
    u32* head;
    const uint8_t* w_q;
    const uint8_t* w_k;
    const uint8_t* w_v;
    const uint8_t* w_o;
    const float* qsa_qn;
    const float* qsa_kn;
    const u64* rope_inc;
    const u32* h_fx;
    const float* h_sc;
    float* qsa_qfull;
    float* qsa_k;
    float* qsa_v;
    u32* qsa_q;
    u32* kv_k;
    u32* kv_v;
    float* qsa_qf;
    float* kv_meta;
    u32* qsa_pos;
    u32* qsa_slot;
    int* qsa_lo;
    int* qsa_hi;
    u32* qsa_anc;
    PageRef* qsa_refs;
    u32* qsa_list;
    float* qsa_part;
    float2* qsa_zr;
    u32* a_fx;
    float* a_sc;
    float* qsa_o;
    float* res;
    const float* inject;
    const u32* step;
    int first, span;
};
static_assert(offsetof(QsaKArgs, first) == 34 * 8 && offsetof(QsaKArgs, span) == 34 * 8 + 4);

FORGE_FI int qsa_runs(PROG_KA(QsaKArgs) ka) {
    const int cells = (int) ((const u32 FORGE_AS4*) uni(ka->step))[0] + rfl(ka->first) + B, pages = (cells + kPage - 1) / kPage, span = rfl(ka->span);
    return (pages + span - 1) / span;
}

template <int QSA_QFULL_DIM, int QSA_KV_DIM>
PROG_PHASE_FN void p_qsa_qkv_meta(PROG_KA(QsaKArgs) ka_, int job_, LF* l3) {
    PROG_KA(QsaKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    float* const lds = (float*) l3 + kGroupHead;
    slab_flat_rows3_job<F_Q8_0, QSA_QFULL_DIM, QSA_KV_DIM, QSA_KV_DIM, H, kProgWgs>(
        ka->w_q, ka->w_k, ka->w_v, ka->h_fx, ka->h_sc, ka->qsa_qfull, ka->qsa_k, ka->qsa_v, job, lds);
    if (job == 0) {
        const int wave = rfl((int) (threadIdx.x >> 5));
        if (wave == 0) {
            const int lane = lane_id();
            const int p0 = (int) ((const u32 FORGE_AS4*) uni(ka->step))[0] + rfl(ka->first);
            const int pages = (p0 + B + kPage - 1) / kPage;
            const Gptr<const u32> places = uni_g(ka->step) + STEP_HEAD + (size_t) rfl(ka->first) * AXES;
            const Gptr<u32> pos = uni_g(ka->qsa_pos);
            const Gptr<u32> slot = uni_g(ka->qsa_slot);
            const Gptr<int> lo = uni_g(ka->qsa_lo);
            const Gptr<int> hi = uni_g(ka->qsa_hi);
            const Gptr<u32> anc = uni_g(ka->qsa_anc);
            const Gptr<u32> refs = (Gptr<u32>) uni(ka->qsa_refs);
            const Gptr<u32> list = uni_g(ka->qsa_list);
            if (lane < B * AXES) pos[lane] = places[lane];
            if (lane < B) {
                slot[lane] = (u32) (p0 + lane);
                lo[lane] = 0;
                hi[lane] = p0 + lane;
                anc[lane] = 0u;
            }
            for (int pg = lane; pg < pages; pg += 32) {
                const Gptr<u32> rp = refs + (size_t) pg * 4;
                rp[0] = (u32) pg;
                rp[1] = (u32) (pg * kPage);
                rp[2] = (u32) ((1u << B) - 1u);
                rp[3] = (u32) kPage;
            }
            if (lane == 0) {
                list[0] = 0u;
                list[1] = (u32) pages;
            }
        }
    }
}

template <class S>
PROG_PHASE_FN void p_qsa_prep_wave(PROG_KA(QsaKArgs) ka_, int v_) {
    PROG_KA(QsaKArgs) const ka = uni(ka_);
    const int v = rfl(v_);
    constexpr int NQ = B * S::QH, N = S::HD / 32, HALF = QSA_ROT / 64;
    const int lane = lane_id();
    const int kind = v < NQ ? 0 : 1 + (v - NQ) % 2;
    const int i = v < NQ ? v : (v - NQ) / 2;
    const int b = kind ? i / S::KVH : i / S::QH;
    const int h = kind ? i % S::KVH : i % S::QH;
    const Gptr<const float> src = kind == 0 ? uni_g(ka->qsa_qfull) + (size_t) b * (S::QH * 2 * S::HD) + (size_t) h * (2 * S::HD)
                                : kind == 1 ? uni_g(ka->qsa_k) + ((size_t) b * S::KVH + h) * S::HD
                                            : uni_g(ka->qsa_v) + ((size_t) b * S::KVH + h) * S::HD;
    float x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) x[j] = src[j * 32 + lane];
    if (kind < 2) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < N; ++j) ss = fmaf(x[j], x[j], ss);
        const float n = rsqn(fmaf(wsum32(ss), 1.f / (float) S::HD, RMS_EPS));
        const Gptr<const float> g = kind ? uni_g(ka->qsa_kn) : uni_g(ka->qsa_qn);
#pragma unroll
        for (int j = 0; j < N; ++j) x[j] *= n * g[j * 32 + lane];
        const Gptr<const u32> pos = uni_g(ka->qsa_pos) + (size_t) b * AXES;
        const Gptr<const u64> inc = uni_g(ka->rope_inc);
#pragma unroll
        for (int j = 0; j < HALF; ++j) rope_pair(x[j], x[j + HALF], rope_turn(pos[(j * 32 + lane) % AXES], inc[j * 32 + lane]));
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j) m = fmaxf(m, fabsf(x[j]));
    m = fmaxf(wmax32(m), 1.0e-20f);
    const float k = 127.f * rcpn(m);
    if (kind == 0) {
        const Gptr<uint8_t> Q = (Gptr<uint8_t>) uni(ka->qsa_q) + (size_t) i * S::QD * 4;
        const Gptr<float> qf = uni_g(ka->qsa_qf);
#pragma unroll
        for (int j = 0; j < N; ++j) Q[j * 32 + lane] = (uint8_t) (int) __builtin_rintf(x[j] * k);
        if (!lane) qf[i] = m * (kLog2e / 127.f) * QSA_SCORE;
        return;
    }
    const u32 sl = uni_g(ka->qsa_slot)[b];
    const u32 sa = slot_at<S>(sl / kPage, h, (int) (sl % kPage));
    const Gptr<float> meta = uni_g(ka->kv_meta);
    if (kind == 1) {
        const Gptr<uint8_t> K = (Gptr<uint8_t>) uni(ka->kv_k) + (size_t) sa * S::HD;
#pragma unroll
        for (int j = 0; j < N; ++j) K[j * 32 + lane] = (uint8_t) (int) __builtin_rintf(x[j] * k);
        if (!lane) meta[meta_at(sa, 0)] = m * (1.f / 127.f);
    } else {
        const Gptr<uint8_t> V = (Gptr<uint8_t>) uni(ka->kv_v) + (size_t) (sa / 4) * S::HD * 4 + (sa % 4);
#pragma unroll
        for (int j = 0; j < N; ++j) V[(size_t) (j * 32 + lane) * 4] = (uint8_t) (int) __builtin_rintf(x[j] * k);
        if (!lane) {
            meta[meta_at(sa, 1)] = log2n(m);
            meta[meta_at(sa, 2)] = 127.f * rcpn(m);
        }
    }
}

template <class S>
FORGE_FI void p_qsa_attn(PROG_KA(QsaKArgs) ka_, int job_, LF* l3) {
    PROG_KA(QsaKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    LdsReal* const lds = (LdsReal*) l3 + kGroupHead;
    attn_job<S, B, false>({ka->kv_k, ka->kv_v, ka->qsa_q, ka->kv_meta, ka->qsa_qf, ka->qsa_refs,
                           (const u32*) nullptr, ka->qsa_list, ka->qsa_anc, ka->qsa_lo, ka->qsa_hi,
                           ka->qsa_part, ka->qsa_zr, ka->span, 1, 0.f},
                          job, (int) (threadIdx.x >> 5), lds);
}

template <class S, int QSA_QFULL_DIM, int QSA_A_DIM>
PROG_PHASE_FN void p_qsa_fin_flat(PROG_KA(QsaKArgs) ka_, int b_, LF* l3) {
    PROG_KA(QsaKArgs) const ka = uni(ka_);
    const int b = rfl(b_), w = (int) (threadIdx.x >> 5), lane = lane_id(), runs = qsa_runs(ka);
    LdsReal* const red = (LdsReal*) l3 + kGroupHead;
    using C = Cols<QSA_A_DIM, 8>;
    const Gptr<const float> part = uni_g(ka->qsa_part);
    const Gptr<const float> gate = uni_g(ka->qsa_qfull);
    const float2* zr = uni(ka->qsa_zr);
    float y[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) y[i][k] = 0.f;
        if (C::on(i, w)) {
            const int h = C::group(i, w), d0 = lane * 8;
            const float n = rcpn(fmaxf(meet_runs(part, zr, (u32) (b * S::QH + h), (u32) (B * S::QH), runs, S::HD, d0, y[i]), 1.0e-30f));
            float g[8];
            load8(gate + (size_t) b * QSA_QFULL_DIM + S::HD + (size_t) h * (2 * S::HD) + d0, g);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                y[i][k] = (y[i][k] * n) * sigmn(g[k]);
                am = fmaxf(am, fabsf(y[i][k]));
            }
        }
    }
    const float sc = act_scale(team_max<8>(am, w, red));
    const float k = rcpn(sc);
    const Gptr<u32> fx = uni_g(ka->a_fx);
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) emit8_flat<B, false>(fx, Gptr<float>(nullptr), b, C::group(i, w), y[i], k);
    const Gptr<float> scale = uni_g(ka->a_sc);
    if (!threadIdx.x) scale[b] = sc;
}

template <int QSA_A_DIM, bool FUSE_HC_WRITE>
PROG_PHASE_FN void p_qsa_o(PROG_KA(QsaKArgs) ka_, int job_, LF* l3) {
    PROG_KA(QsaKArgs) const ka = uni(ka_);
    const int job = rfl(job_);
    float* const lds = (float*) l3 + kGroupHead;
    slab_flat_rows_job<F_Q8_0, H, 0, QSA_A_DIM, kProgWgs, FUSE_HC_WRITE>(
        ka->w_o, nullptr, ka->a_fx, nullptr, ka->a_sc, ka->qsa_o, nullptr, ka->res, ka->inject, job, lds);
}

template <class S, int QSA_QFULL_DIM, int QSA_KV_DIM, int QSA_A_DIM, bool FUSE_HC_WRITE>
__global__ void __launch_bounds__(256)
k_prog_qsa(u32* ph, u32* head, const uint8_t* w_q, const uint8_t* w_k, const uint8_t* w_v, const uint8_t* w_o,
           const float* qsa_qn, const float* qsa_kn, const u64* rope_inc, const u32* h_fx, const float* h_sc,
           float* qsa_qfull, float* qsa_k, float* qsa_v, u32* qsa_q, u32* kv_k, u32* kv_v, float* qsa_qf,
           float* kv_meta, u32* qsa_pos, u32* qsa_slot, int* qsa_lo, int* qsa_hi, u32* qsa_anc, PageRef* qsa_refs,
           u32* qsa_list, float* qsa_part, float2* qsa_zr, u32* a_fx, float* a_sc, float* qsa_o, float* res,
           const float* inject, const u32* step, int first, int span) {
    (void) ph; (void) head; (void) w_q; (void) w_k; (void) w_v; (void) w_o; (void) qsa_qn; (void) qsa_kn;
    (void) rope_inc; (void) h_fx; (void) h_sc; (void) qsa_qfull; (void) qsa_k; (void) qsa_v; (void) qsa_q;
    (void) kv_k; (void) kv_v; (void) qsa_qf; (void) kv_meta; (void) qsa_pos; (void) qsa_slot; (void) qsa_lo;
    (void) qsa_hi; (void) qsa_anc; (void) qsa_refs; (void) qsa_list; (void) qsa_part; (void) qsa_zr;
    (void) a_fx; (void) a_sc; (void) qsa_o; (void) res; (void) inject; (void) step; (void) first; (void) span;
    constexpr int QKV_W = SlabCfg3<F_Q8_0, QSA_QFULL_DIM, QSA_KV_DIM, QSA_KV_DIM, H, kProgWgs>::LDS_WORDS;
    constexpr int AT_W = attn_lds(S::WV);
    constexpr int O_W = SlabCfg<F_Q8_0, H, 0, QSA_A_DIM, kProgWgs, FUSE_HC_WRITE>::LDS_WORDS;
    constexpr int MAX_W = (QKV_W > AT_W ? (QKV_W > O_W ? QKV_W : O_W) : (AT_W > O_W ? AT_W : O_W));
    alignas(16) __shared__ float lds_buf[kGroupHead + MAX_W];
#ifndef FORGE_LANES
    const FORGE_AS4 QsaKArgs* const ka = (const FORGE_AS4 QsaKArgs*) __builtin_amdgcn_kernarg_segment_ptr();
    LF* const l3 = (LF*) lds_buf;
    LI* const sd = (LI*) lds_buf;
    stamp_start(ka);
    const auto fn0 = [&](int j) __attribute__((always_inline)) { p_qsa_qkv_meta<QSA_QFULL_DIM, QSA_KV_DIM>(ka, j, l3); };
    const auto fn1 = [&](int j) __attribute__((always_inline)) { p_qsa_prep_wave<S>(ka, j); };
    const auto fn2 = [&](int j) __attribute__((always_inline)) { p_qsa_attn<S>(ka, j, l3); };
    const auto fn3 = [&](int j) __attribute__((always_inline)) { p_qsa_fin_flat<S, QSA_QFULL_DIM, QSA_A_DIM>(ka, j, l3); };
    const auto fn4 = [&](int j) __attribute__((always_inline)) { p_qsa_o<QSA_A_DIM, FUSE_HC_WRITE>(ka, j, l3); };

    team_work_dyn<1>(ka, 0, (u32) kProgWgs, sd, claim_u32<1>(ka, 0, sd), fn0);
    if (!team_pass_dyn<1, 2>(ka, 0, (u32) kProgWgs, sd, fn0)) return;

    constexpr u32 J1 = (u32) (B * (S::QH + 2 * S::KVH));
    team_work_dyn<8>(ka, 1, J1, sd, claim_u32<8>(ka, 1, sd), fn1);
    if (!team_pass_dyn<8, 2>(ka, 1, J1, sd, fn1)) return;

    const u32 J2 = (u32) S::jobs(B, qsa_runs(ka));
#pragma nounroll
    for (;;) {
        const FORGE_AS4 QsaKArgs* const ka2 = (const FORGE_AS4 QsaKArgs*) __builtin_amdgcn_kernarg_segment_ptr();
        team_work_dyn<1>(ka2, 2, J2, (LI*) lds_buf, claim_u32<1>(ka2, 2, (LI*) lds_buf), fn2);
        const int g = team_gate_dyn<2>(ka2, 2, J2, (LI*) lds_buf);
        if (g == G_DEAD) return;
        acquire_all();
        if (g == G_PASS) break;
    }

    team_work_dyn<1>(ka, 3, (u32) B, sd, claim_u32<1>(ka, 3, sd), fn3);
    if (!team_pass_dyn<1, 2>(ka, 3, (u32) B, sd, fn3)) return;

    team_work_dyn<1>(ka, 4, (u32) kProgWgs, sd, claim_u32<1>(ka, 4, sd), fn4);
#else
    (void) lds_buf;
#endif
}

#ifdef FORGE_LANES
template <int QSA_QFULL_DIM, int QSA_KV_DIM>
__global__ void kl_qsa_p0(const QsaKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + SlabCfg3<F_Q8_0, QSA_QFULL_DIM, QSA_KV_DIM, QSA_KV_DIM, H, kProgWgs>::LDS_WORDS];
    p_qsa_qkv_meta<QSA_QFULL_DIM, QSA_KV_DIM>(ka, (int) blockIdx.x, (LF*) lds);
}
template <class S>
__global__ void kl_qsa_p1(const QsaKArgs* ka) { p_qsa_prep_wave<S>(ka, (int) blockIdx.x); }
template <class S>
__global__ void kl_qsa_p2(const QsaKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + attn_lds(S::WV)];
    p_qsa_attn<S>(ka, (int) blockIdx.x, (LF*) lds);
}
template <class S, int QSA_QFULL_DIM, int QSA_A_DIM>
__global__ void kl_qsa_p3(const QsaKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + 64];
    p_qsa_fin_flat<S, QSA_QFULL_DIM, QSA_A_DIM>(ka, (int) blockIdx.x, (LF*) lds);
}
template <int QSA_A_DIM, bool FUSE_HC_WRITE>
__global__ void kl_qsa_p4(const QsaKArgs* ka) {
    alignas(16) __shared__ float lds[kGroupHead + SlabCfg<F_Q8_0, H, 0, QSA_A_DIM, kProgWgs, FUSE_HC_WRITE>::LDS_WORDS];
    p_qsa_o<QSA_A_DIM, FUSE_HC_WRITE>(ka, (int) blockIdx.x, (LF*) lds);
}
#endif

}
}
