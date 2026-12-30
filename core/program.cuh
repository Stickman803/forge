#pragma once
#include "rdna2_gemv.cuh"

namespace forge {

struct alignas(64) PhaseWord {
    u32 next, done, jobs, stamp;
    u32 pad[12];
};
struct alignas(64) ProgHead {
    u32 dead, why;
    u64 start;
    u32 pad[12];
    u32 seats[1024];
};
static_assert(sizeof(PhaseWord) == 64 && sizeof(ProgHead) == 64 + 4096);

constexpr u32 kBudgetTicks = 100000000u;
constexpr u32 kOrphanTicks = 300u;

FORGE_FI u64 now64() {
    u64 v;
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory");
    return v;
}
FORGE_FI u32 peek(const void* p) {
    u32 v;
    asm volatile("s_load_dword %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    return v;
}
FORGE_FI uint2 sld2(const void* p) {
    uint2 v;
    asm volatile("s_load_dwordx2 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    return v;
}
FORGE_FI u64 sld64(const void* p) {
    u64 v;
    asm volatile("s_load_dwordx2 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    return v;
}
FORGE_FI void acquire_all() {
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0x0\n\ts_dcache_inv" ::: "memory");
}
template <class P> FORGE_FI P opqs_ptr(P p) {
    asm volatile("" : "+s"(p));
    return p;
}
FORGE_FI void release_stores() { asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory"); }

enum : int { G_PASS = 0, G_ORPHANS = 1, G_DEAD = 2 };

template <int WG> __global__ void __launch_bounds__(WG) walk_reset(u32* p, u32 words) {
    for (u32 i = (u32) blockIdx.x * WG + threadIdx.x; i < words; i += (u32) gridDim.x * WG) p[i] = 0u;
}

typedef __attribute__((address_space(3))) float LF;
typedef __attribute__((address_space(3))) volatile int LI;
constexpr int kGroupHead = 8;

FORGE_FI uint4 sld4(const void* p) {
    uint4 v;
    asm volatile("s_load_dwordx4 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory");
    return v;
}
FORGE_FI void acquire_vector() { asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory"); }
FORGE_FI void group_fence() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}
FORGE_FI void group_release() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}
FORGE_FI int group_cast(int v, LI* sd) {
    if (threadIdx.x == 0) sd[1] = v;
    group_fence();
    v = rfl(sd[1]);
    group_fence();
    return v;
}
template <class K> FORGE_FI int group_ask(K* ka, int phase) {
    int j = 0;
    if (threadIdx.x == 0) j = (int) atomicAdd(&ka->ph[phase].next, 1u);
    return j;
}
template <bool PROF, class K> FORGE_FI void group_done(K* ka, int phase) {
    group_release();
    if (threadIdx.x == 0) {
        PhaseWord* const q = ka->ph + phase;
        if constexpr (PROF) (void) atomicMax(&q->stamp, (u32) now64());
        (void) atomicAdd(&q->done, 1u);
    }
}
template <int STOP, class K> FORGE_FI int group_gate(K* ka, int phase, u32 want, LI* sd) {
    if (phase >= 0) {
        if (threadIdx.x < 32) {
            PhaseWord* const base = ka->ph;
            const PhaseWord* const q = base + phase;
            int r = G_PASS;
            u32 k = 0;
#pragma nounroll
            for (;;) {
                const uint4 v = sld4(q);
                const u32 n = want ? want : v.z;
                if (n != 0u && v.y >= n) break;
                ++k;
                if (k > 100u && v.x < n) {
                    r = G_ORPHANS;
                    break;
                }
                if ((k & 1023u) == 0u) {
                    const uint4 s = sld4(base + STOP);
                    if (s.x != 0u || (u32) now64() - s.y > kBudgetTicks) {
                        if (threadIdx.x == 0) {
                            atomicExch(&base[STOP].stamp, (u32) phase + 1u);
                            atomicExch(&base[STOP].next, 1u);
                        }
                        r = G_DEAD;
                        break;
                    }
                }
            }
            if (threadIdx.x == 0) sd[0] = r;
        }
        group_fence();
        const int r = rfl(sd[0]);
        group_fence();
        if (r != G_PASS) return r;
    }
    acquire_vector();
    return G_PASS;
}

template <int ROWS, int COLS, int P, int B, bool SWIGLU, int WIDE>
FORGE_FI void row_job(const float* src_, const u32* in_, float* y_, u32* amax_, u32* X_, float* GS_, LI* red, int b_) {
    typedef float F4 __attribute__((ext_vector_type(4)));
    constexpr int G = COLS / 256, HALF = SWIGLU ? ROWS / 2 : ROWS;
    constexpr int WSTEP = (SWIGLU && WIDE == 4) ? 2 : WIDE;
    static_assert(COLS % 256 == 0 && COLS <= HALF && P % WIDE == 0 && P % WSTEP == 0);
    const int b = rfl(b_), lane = threadIdx.x & 31, wave = rfl((int) (threadIdx.x >> 5));
    const Gptr<const float> src = (Gptr<const float>) src_ + (size_t) b * ROWS + lane * 8;
    const Gptr<float> y = (Gptr<float>) y_ + (size_t) b * COLS + lane * 8, GS = (Gptr<float>) GS_ + b;
    const Gptr<u32> X = (Gptr<u32>) X_ + lane * 2 * B + b;
    const float xs = act_scale(__builtin_bit_cast(float, ((const u32 FORGE_AS4*) in_)[b]));
    float m = 0.f, keep[8];
    const auto compute_g = [&](int g, float (&out)[8]) __attribute__((always_inline)) {
        float r[8], u[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = u[i] = 0.f;
#pragma nounroll
        for (int p = 0; p < P; p += WSTEP) {
            F4 v0[WSTEP], v1[WSTEP], w0[WSTEP], w1[WSTEP];
#pragma unroll
            for (int q = 0; q < WSTEP; ++q) {
                const Gptr<const float> s = src + (size_t) (p + q) * B * ROWS + g * 256;
                v0[q] = *(Gptr<const F4>) s;
                v1[q] = *(Gptr<const F4>) (s + 4);
                if constexpr (SWIGLU) {
                    w0[q] = *(Gptr<const F4>) (s + HALF);
                    w1[q] = *(Gptr<const F4>) (s + HALF + 4);
                }
            }
#pragma unroll
            for (int q = 0; q < WSTEP; ++q) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    r[i] += v0[q][i];
                    r[4 + i] += v1[q][i];
                    if constexpr (SWIGLU) {
                        u[i] += w0[q][i];
                        u[4 + i] += w1[q][i];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float t = SWIGLU ? silu(r[i] * xs) * (u[i] * xs) : r[i] * xs;
            out[i] = t;
            m = fmaxf(m, fabsf(t));
        }
        *(Gptr<F4>) (y + g * 256) = F4{out[0], out[1], out[2], out[3]};
        *(Gptr<F4>) (y + g * 256 + 4) = F4{out[4], out[5], out[6], out[7]};
    };
    if constexpr (G <= 8) {
        if (wave < G) compute_g(wave, keep);
    } else {
#pragma nounroll
        for (int g = wave; g < G; g += 8) {
            float t[8];
            compute_g(g, t);
        }
    }
    m = wmax32(m);
    if (lane == 0) red[wave] = __builtin_bit_cast(int, m);
    group_fence();
    const float top = wmax32(__builtin_bit_cast(float, red[lane & 7])), sc = act_scale(top), inv_sc = fast_rcp(sc);
    if (threadIdx.x == 0) ((Gptr<u32>) amax_)[b] = __builtin_bit_cast(u32, top);
    const auto emit_g = [&](int g, const float (&r)[8]) __attribute__((always_inline)) {
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            u32 w = 0;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int q = quant8_rcp(r[k + 2 * n], inv_sc);
                sum += q;
                w |= (u32) (q & 255) << (8 * n);
            }
            X[((size_t) g * 64 + k) * B] = w;
            FORGE_PIN();
        }
        const int tot = wsum32i(sum);
        if (lane == 0) GS[(size_t) g * B] = (float) tot;
    };
    if constexpr (G <= 8) {
        if (wave < G) emit_g(wave, keep);
    } else {
        asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#pragma nounroll
        for (int g = wave; g < G; g += 8) {
            const F4 y0 = *(Gptr<const F4>) (y + g * 256), y1 = *(Gptr<const F4>) (y + g * 256 + 4);
            const float r[8] = {y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]};
            emit_g(g, r);
        }
    }
}

struct Seat {
    int n, rank;
    template <int GROUPS, int WGPS> FORGE_FI bool takes() const { return n < GROUPS / WGPS || (n == GROUPS / WGPS && rank < GROUPS % WGPS); }
};
template <class K> FORGE_FI Seat team_open(K* ka, LI* sd) {
    ProgHead* const head = opqs_ptr(ka)->head;
    const u64 t = now64();
    const u32 id = __builtin_amdgcn_s_getreg(23 | 10 << 6 | 9 << 11);
    if (threadIdx.x == 0) {
        (void) atomicCAS((unsigned long long*) &head->start, 0ull, (unsigned long long) t);
        sd[1] = (int) atomicAdd(&head->seats[id], 1u);
    }
    release_stores();
    group_fence();
    const int n = rfl(sd[1]);
    group_fence();
    return {n, (int) ((id & 15u) * 4u + (id >> 6 & 1u) * 2u + (id >> 8 & 1u))};
}
template <u32 WANT, int NAP, class K> FORGE_FI int team_gate(K* ka, int step, LI* sd) {
    if (threadIdx.x < 32) {
        const K& a = *opqs_ptr(ka);
        ProgHead* const head = a.head;
        const PhaseWord* const q = a.ph + step;
        const u32 t0 = (u32) now64();
        int r = G_PASS;
#pragma nounroll
        for (;;) {
            const uint2 v = sld2(&q->next);
            if (v.y >= WANT) break;
            const u32 waited = (u32) now64() - t0;
            if (v.x < WANT && waited > kOrphanTicks) {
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
            if (v.y == 0u) __builtin_amdgcn_s_sleep(NAP);
            else __builtin_amdgcn_s_sleep(2);
        }
        if (threadIdx.x == 0) sd[0] = r;
    }
    group_fence();
    const int r = rfl(sd[0]);
    group_fence();
    return r;
}
template <u32 STEP, class K> FORGE_FI u32 team_claim_slot(K* ka, int step, LI* sd, int slot) {
    if (threadIdx.x == 0) sd[1 + slot] = (int) atomicAdd(&opqs_ptr(ka)->ph[step].next, STEP);
    group_fence();
    return (u32) rfl(sd[1 + slot]);
}
template <u32 STEP, class K> FORGE_FI u32 team_claim(K* ka, int step, LI* sd) {
    const u32 base = team_claim_slot<STEP>(ka, step, sd, 0);
    group_fence();
    return base;
}
template <bool PROF, class K> FORGE_FI void team_done(K* ka, int step) {
    release_stores();
    if ((threadIdx.x & 31) == 0) {
        PhaseWord* const q = opqs_ptr(ka)->ph + step;
        if constexpr (PROF) (void) atomicMax(&q->stamp, (u32) now64());
        (void) atomicAdd(&q->done, 1u);
    }
}
template <bool PROF, u32 JOBS, u32 STEP, class K, class Run> FORGE_FI void team_work(K* ka, int step, LI* sd, u32 base, Run&& run) {
    static_assert(STEP == 1 || STEP == 8);
    const u32 wave = (u32) rfl((int) (threadIdx.x >> 5));
    int slot = 1;
#pragma nounroll
    while (base < JOBS) {
        if constexpr (STEP == 1) {
            run((int) base);
            group_release();
            if (wave == 0 && (threadIdx.x & 31) == 0) {
                PhaseWord* const q = opqs_ptr(ka)->ph + step;
                if constexpr (PROF) (void) atomicMax(&q->stamp, (u32) now64());
                (void) atomicAdd(&q->done, 1u);
            }
        } else if (base + wave < JOBS) {
            run((int) (base + wave));
            team_done<PROF>(ka, step);
        }
        if (base + STEP >= JOBS) break;
        base = team_claim_slot<STEP>(ka, step, sd, slot);
        slot ^= 1;
    }
    group_fence();
}
template <bool PROF, u32 WANT, u32 STEP, int NAP, class K, class Prev> FORGE_FI bool team_pass(K* ka, int step, LI* sd, Prev&& prev) {
#pragma nounroll
    for (;;) {
        const int g = team_gate<WANT, NAP>(ka, step, sd);
        if (g == G_DEAD) return false;
        acquire_all();
        if (g == G_PASS) return true;
        team_work<PROF, WANT, STEP>(ka, step, sd, team_claim<STEP>(ka, step, sd), prev);
    }
}

}  // namespace forge
