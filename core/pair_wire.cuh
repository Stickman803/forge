#pragma once
#include "full_layer.cuh"
#ifndef FORGE_LANES
#include "../exec/relay.hpp"
#endif

namespace forge::pair {
using namespace ops;

#ifdef FORGE_LANES
typedef volatile u32 V;
typedef u32x4 v4;
struct Tx {
    V* at;
    explicit Tx(V* p) : at(p) {}
    Tx operator+(size_t n) const { return Tx(at + n); }
    void store(u32 x) const { *at = x; }
    void store(v4 x) const {
        for (int i = 0; i < 4; ++i) at[i] = x[i];
    }
};
inline v4 fresh(V* p) { return {p[0], p[1], p[2], p[3]}; }
inline void fresh4(v4 (&x)[4], V* p, u32 step) {
    for (int i = 0; i < 4; ++i) x[i] = fresh(p + i * step);
}
inline void drain() {}
#else
using tp::V;
using tp::v4;
using tp::Tx;
FORGE_FI v4 fresh(V* p) { return tp::ld4(p); }
FORGE_FI void fresh4(v4 (&x)[4], V* p, u32 step) {
    asm volatile("global_load_dwordx4 %0, %4, off glc slc dlc\n\t"
                 "global_load_dwordx4 %1, %5, off glc slc dlc\n\t"
                 "global_load_dwordx4 %2, %6, off glc slc dlc\n\t"
                 "global_load_dwordx4 %3, %7, off glc slc dlc\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(x[0]), "=&v"(x[1]), "=&v"(x[2]), "=&v"(x[3])
                 : "v"(p), "v"(p + step), "v"(p + 2 * step), "v"(p + 3 * step) : "memory");
}
FORGE_FI void drain() { FENCE; }
#endif

constexpr u32 kFlag = 32, kNoWait = 0;

struct Post {
    V *rx, *rx_stop, *tx_stop;
    u32* ledger;
    u32 read, tag, site;

    template <class Ready> FORGE_FI bool until(Ready&& arrived) const {
#ifdef FORGE_LANES
        if (!arrived()) lanes::fail("a hand-off was read before it was sent", (int) tag, (int) site);
        return true;
#else
        const relay::CardPort p{rx, rx_stop, Tx(nullptr), Tx(tx_stop), ledger, nullptr, nullptr};
        const u64 start = tp::rtc();
        for (u32 i = 1; !arrived(); ++i) {
            if (i % relay::kLook == 0) {
                if (p.dead(read)) return false;
                const relay::Why why = p.halted(read) ? relay::kPeerStopped : tp::rtc() - start > relay::kMaxTicks ? relay::kLate : relay::kFine;
                if (why != relay::kFine) {
                    p.fail(read, why, tag, site);
                    p.halt(read);
                    return false;
                }
            }
            p.nap();
        }
        return true;
#endif
    }
    FORGE_FI void row(u32 words, int b) const {
        if (threadIdx.x == 0) {
            V* const flag = rx + words * gridDim.x + b * kFlag;
            (void) until([&]() __attribute__((always_inline)) { return fresh(flag).x == tag; });
        }
        lds_barrier();
    }
    FORGE_FI float highest(Tx tx, float top, int b) const {
        const u32 mine = __builtin_bit_cast(u32, top);
        (tx + b * kFlag).store(v4{mine, tag, mine ^ ~tag, 0u});
        drain();
        v4 x{};
        (void) until([&]() __attribute__((always_inline)) {
            x = fresh(rx + b * kFlag);
            return x.y == tag && x.z == (x.x ^ ~tag);
        });
        return fmaxf(top, __builtin_bit_cast(float, x.x));
    }
};
FORGE_FI void seal_row(Tx tx, u32 words, u32 rows, int b, u32 tag) {
    drain();
    lds_barrier();
    if (threadIdx.x == 0) (tx + (size_t) words * rows + b * kFlag).store(tag);
}

template <class W> constexpr u32 wire_words(int cols) { return cols * sizeof(W) / 4; }
template <class W> FORGE_FI void put8(Tx row, u32 col, const float (&y)[8]) {
    if constexpr (sizeof(W) == 2) (row + col / 2).store(v4{pack_half(y[0], y[1]), pack_half(y[2], y[3]), pack_half(y[4], y[5]), pack_half(y[6], y[7])});
    else {
        const auto word = [&](int i) __attribute__((always_inline)) { return __builtin_bit_cast(u32, y[i]); };
        (row + col).store(v4{word(0), word(1), word(2), word(3)});
        (row + (col + 4)).store(v4{word(4), word(5), word(6), word(7)});
    }
}
FORGE_FI void add_halves(v4 x, float (&y)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 h = __builtin_bit_cast(half2, (u32) x[i]);
        y[2 * i] += (float) h.x;
        y[2 * i + 1] += (float) h.y;
    }
}
FORGE_FI void add_words(v4 x, float (&y)[8], int at) {
#pragma unroll
    for (int i = 0; i < 4; ++i) y[at + i] += __builtin_bit_cast(float, (u32) x[i]);
}

}
