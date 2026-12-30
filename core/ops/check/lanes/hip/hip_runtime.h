#pragma once
#define FORGE_LANES 1
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define __device__
#define __host__
#define __global__ static
#define __shared__ static thread_local
#define __forceinline__ inline
#define __launch_bounds__(...)

struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct int2 { int32_t x, y; };
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct dim3 { uint32_t x = 1, y = 1, z = 1; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

namespace lanes {

struct Wave {
    uint32_t in[32], out[32];
    int arrived = 0, tag = 0;
    uint32_t epoch = 0;
};
struct Team {
    std::vector<Wave> wave;
    int size = 0, live = 0, at_barrier = 0;
    uint32_t epoch = 0;
    int kind = 0;
};
struct Lane {
    void* fiber = nullptr;
    bool done = false;
};
inline thread_local Team* team = nullptr;
inline thread_local std::vector<Lane>* all = nullptr;
inline thread_local int cur = 0;
inline thread_local void* home = nullptr;
inline thread_local const std::function<void()>* body = nullptr;
inline thread_local uint64_t moves = 0, gathers = 0, barriers = 0;
inline thread_local dim3 tid, bid, grid, size;

[[noreturn]] inline void fail(const char* what, int a = 0, int b = 0) {
    fprintf(stderr, "lanes: %s (%d, %d) lane %d\n", what, a, b, cur);
    fflush(stderr);
    ExitProcess(3);
}
inline void yield() { SwitchToFiber(home); }
inline const uint32_t* gather(uint32_t v, int tag) {
    Wave& w = team->wave[(size_t) (cur >> 5)];
    const uint32_t e = w.epoch;
    if (w.arrived == 0) w.tag = tag;
    else if (w.tag != tag) fail("lanes of a wave reached different cross-lane operations", w.tag, tag);
    w.in[cur & 31] = v;
    ++moves;
    if (++w.arrived == 32) {
        memcpy(w.out, w.in, sizeof(w.in));
        w.arrived = 0;
        ++w.epoch;
        ++gathers;
    } else
        while (w.epoch == e) yield();
    return w.out;
}
inline void barrier(int kind = 0) {
    const uint32_t e = team->epoch;
    if (team->at_barrier == 0) team->kind = kind;
    else if (team->kind != kind) fail("lanes of a group reached different barriers", team->kind, kind);
    ++moves;
    if (++team->at_barrier == team->live) {
        team->at_barrier = 0;
        ++team->epoch;
        ++barriers;
    } else
        while (team->epoch == e) yield();
}
inline void __stdcall entry(void*) {
    for (;;) {
        (*body)();
        (*all)[(size_t) cur].done = true;
        ++moves;
        if (--team->live && team->at_barrier == team->live) {
            team->at_barrier = 0;
            ++team->epoch;
            ++barriers;
        }
        yield();
    }
}
struct Rng {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};
inline bool one_wave_first = std::getenv("FORGE_ONE_WAVE") != nullptr;
inline void run(int blocks, int lanes_, const std::function<void()>& f, uint64_t seed = 1) {
    static thread_local std::vector<Lane> pool;
    if (!home) home = ConvertThreadToFiber(nullptr);
    if (lanes_ % 32) fail("a group must be whole waves", lanes_);
    while ((int) pool.size() < lanes_) pool.push_back({CreateFiberEx(1 << 16, 1 << 20, FIBER_FLAG_FLOAT_SWITCH, (LPFIBER_START_ROUTINE) entry, nullptr), false});
    all = &pool;
    body = &f;
    tid = {0, 0, 0};
    bid = {0, 0, 0};
    grid = {(uint32_t) blocks, 1, 1};
    size = {(uint32_t) lanes_, 1, 1};
    Rng rng{seed};
    std::vector<int> order((size_t) lanes_);
    for (int i = 0; i < lanes_; ++i) order[(size_t) i] = i;
    for (int b = 0; b < blocks; ++b) {
        Team t;
        t.wave.resize((size_t) lanes_ / 32);
        t.size = t.live = lanes_;
        team = &t;
        for (int i = 0; i < lanes_; ++i) pool[(size_t) i].done = false;
        int left = lanes_;
        while (left) {
            const uint64_t before = moves;
            for (int i = lanes_ - 1; i > 0; --i) std::swap(order[(size_t) i], order[rng.next() % (uint32_t) (i + 1)]);
            left = 0;
            for (int w = 0; one_wave_first && w < lanes_; w += 32)
                for (uint64_t was = moves - 1; was != moves;) {
                    was = moves;
                    for (int i = w; i < w + 32; ++i) {
                        if (pool[(size_t) i].done) continue;
                        cur = i;
                        tid.x = (uint32_t) i;
                        bid.x = (uint32_t) b;
                        SwitchToFiber(pool[(size_t) i].fiber);
                    }
                }
            for (int i : order) {
                if (pool[(size_t) i].done) continue;
                cur = i;
                tid.x = (uint32_t) i;
                bid.x = (uint32_t) b;
                SwitchToFiber(pool[(size_t) i].fiber);
                if (!pool[(size_t) i].done) ++left;
            }
            if (left && moves == before) fail("deadlock: lanes wait for each other", left, t.at_barrier);
        }
        if (t.at_barrier) fail("lanes left at a barrier", t.at_barrier);
    }
}

inline float as_f(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
inline uint32_t as_u(float f) { uint32_t v; memcpy(&v, &f, 4); return v; }
inline int rfl(int v) {
    const uint32_t* o = gather((uint32_t) v, 1);
    if (o[0] != (uint32_t) v) fail("a value taken as uniform differs between lanes", (int) o[0], v);
    return (int) o[0];
}
inline int readlane(int v, int l) { return (int) gather((uint32_t) v, 2)[l & 31]; }
inline int dpp(int v, int ctrl) {
    const int l = cur & 31;
    const uint32_t* o = gather((uint32_t) v, ctrl);
    if (ctrl >= 0x150 && ctrl < 0x160) return (int) o[(l & 16) + (ctrl & 15)];
    if (ctrl >= 0x160 && ctrl < 0x170) return (int) o[l ^ (ctrl & 15)];
    fail("unknown DPP control", ctrl);
}
inline int update_dpp(int, int v, int ctrl, int, int, bool) { return dpp(v, ctrl); }
inline int mov_dpp(int v, int ctrl, int, int, bool) { return dpp(v, ctrl); }
inline uint32_t mov_dpp8(uint32_t v, uint32_t sel) {
    const int l = cur & 31;
    const uint32_t* o = gather(v, 0x1000 + (int) sel);
    return o[(l & 24) + (int) ((sel >> (3 * (l & 7))) & 7u)];
}
inline int permlanex16(int, int v, uint32_t lo, uint32_t hi, bool, bool) {
    const int l = cur & 31, k = l & 15;
    const uint32_t* o = gather((uint32_t) v, 3);
    return (int) o[((l & 16) ^ 16) + (int) (((k < 8 ? lo : hi) >> (4 * (k & 7))) & 15u)];
}
inline uint32_t ballot(bool c) {
    const uint32_t* o = gather(c ? 1u : 0u, 4);
    uint32_t m = 0;
    for (int i = 0; i < 32; ++i) m |= (o[i] & 1u) << i;
    return m;
}
inline int sdot4(int a, int b, int acc, bool) {
    for (int i = 0; i < 4; ++i) acc += (int) (int8_t) (a >> (8 * i)) * (int) (int8_t) (b >> (8 * i));
    return acc;
}
inline int sdot8(int a, int b, int acc, bool) {
    for (int i = 0; i < 8; ++i) acc += ((int) ((uint32_t) a << (28 - 4 * i)) >> 28) * ((int) ((uint32_t) b << (28 - 4 * i)) >> 28);
    return acc;
}
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
inline float fdot2(h2 a, h2 b, float acc, bool) { return acc + ((float) a.x * (float) b.x + (float) a.y * (float) b.y); }
inline uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint64_t in = (uint64_t) hi << 32 | lo;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 255u;
        const uint32_t b = s >= 13 ? 255u : s == 12 ? 0u : s >= 8 ? ((in >> (16 * (s - 8) + 15)) & 1u) * 255u : (uint32_t) (in >> (8 * s)) & 255u;
        r |= b << (8 * i);
    }
    return r;
}
inline uint32_t cvt_pk_u8(float f, uint32_t at, uint32_t old) {
    const float r = std::nearbyintf(f);
    const uint32_t v = r > 255.f ? 255u : r > 0.f ? (uint32_t) r : 0u, s = 8 * (at & 3u);
    return (old & ~(255u << s)) | v << s;
}
template <class T> T add(T* p, T v) { const T o = *p; *p = o + v; return o; }
template <class T> T top(T* p, T v) { const T o = *p; *p = o > v ? o : v; return o; }
template <class T> T either(T* p, T v) { const T o = *p; *p = o | v; return o; }
template <class T> T cas(T* p, T want, T v) { const T o = *p; if (o == want) *p = v; return o; }

}

#define threadIdx lanes::tid
#define blockIdx lanes::bid
#define gridDim lanes::grid
#define blockDim lanes::size
#define __builtin_amdgcn_readfirstlane lanes::rfl
#define __builtin_amdgcn_readlane lanes::readlane
#define __builtin_amdgcn_update_dpp lanes::update_dpp
#define __builtin_amdgcn_mov_dpp lanes::mov_dpp
#define __builtin_amdgcn_mov_dpp8 lanes::mov_dpp8
#define __builtin_amdgcn_permlanex16 lanes::permlanex16
#define __builtin_amdgcn_ballot_w32 lanes::ballot
#define __builtin_amdgcn_sdot4 lanes::sdot4
#define __builtin_amdgcn_sdot8 lanes::sdot8
#define __builtin_amdgcn_fdot2 lanes::fdot2
#define __builtin_amdgcn_perm lanes::perm
#define __builtin_amdgcn_cvt_pk_u8_f32 lanes::cvt_pk_u8
#define __builtin_amdgcn_exp2f(x) std::exp2((float) (x))
#define __builtin_amdgcn_logf(x) std::log2((float) (x))
#define __builtin_amdgcn_rcpf(x) (1.f / (float) (x))
#define __builtin_amdgcn_rsqf(x) (1.f / std::sqrt((float) (x)))
#define __builtin_amdgcn_sinf(x) ((float) std::sin(6.283185307179586476925 * (double) (x)))
#define __builtin_amdgcn_cosf(x) ((float) std::cos(6.283185307179586476925 * (double) (x)))
#define __builtin_amdgcn_fmed3f(a, b, c) std::max(std::min(a, b), std::min(std::max(a, b), c))
#define atomicMax lanes::top
#define atomicAdd lanes::add
#define atomicOr lanes::either
#define atomicCAS lanes::cas
#define __builtin_amdgcn_sched_barrier(x) ((void) 0)
#define __HIP_MEMORY_SCOPE_AGENT 0
#define __hip_atomic_fetch_max(p, v, order, scope) lanes::top((uint32_t*) (p), (uint32_t) (v))
#define __hip_atomic_fetch_add(p, v, order, scope) lanes::add((uint32_t*) (p), (uint32_t) (v))
#define __hip_atomic_fetch_or(p, v, order, scope) lanes::either((uint32_t*) (p), (uint32_t) (v))

namespace forge::ops {
inline void lds_barrier() { lanes::barrier(); }
inline void hold(uint32_t) {}
inline void arrive(uint32_t) {}
template <class T> inline T* apart(T* p) { return p; }
inline int dot4_first(uint32_t a, uint32_t b) { return lanes::sdot4((int) a, (int) b, 0, false); }
inline int dot8_first(uint32_t a, uint32_t b) { return lanes::sdot8((int) a, (int) b, 0, false); }
template <int N> inline void dot2c_share(float& a, uint32_t k, uint32_t s) {
    const int l = lanes::cur & 31;
    const uint32_t v = lanes::gather(k, 0x150 + N)[(l & 16) + N];
    a = lanes::fdot2(__builtin_bit_cast(lanes::h2, v), __builtin_bit_cast(lanes::h2, s), a, false);
}
template <int GL, int L> inline void dot4c_share(int& a, uint32_t k, uint32_t q) {
    const int l = lanes::cur & 31;
    a = lanes::sdot4((int) lanes::gather(k, 0x2000 + GL * 32 + L)[(l & (32 - GL)) + L], (int) q, a, false);
}
}
