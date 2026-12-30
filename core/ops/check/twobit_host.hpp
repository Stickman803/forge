#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "../rdna2_twobit.cuh"

namespace twobit {
using namespace forge;
using namespace forge::ops;

struct Dice {
    uint64_t s = 88172645463325252ull;
    u32 u() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (u32) (s >> 16);
    }
    float f() { return (float) (u() & 0xffffffu) / 16777216.f; }
    float n() { return (float) (std::sqrt(-2.0 * std::log(f() + 1e-9)) * std::cos(6.283185307179586 * f())); }
};

struct BlockIq2K {
    uint16_t d, extra;
    uint8_t scales[8], qs[64];
};
static_assert(sizeof(BlockIq2K) == 76);

inline uint16_t half_bits(float v) { return __builtin_bit_cast(uint16_t, (_Float16) v); }
inline double half_value(uint16_t v) { return (double) __builtin_bit_cast(_Float16, v); }

template <class S> struct Expert {
    std::vector<u32> tile;
    std::vector<double> weight;
};

template <class S> Expert<S> made(Dice& dice) {
    Expert<S> e;
    e.tile.assign(S::WORDS, 0);
    e.weight.assign((size_t) S::ROWS * S::COLS, 0.0);
    typedef typename S::Fmt Fmt;
    const auto word = [&](int row, int step, int i) -> u32& {
        const size_t base = (size_t) (row / kTileRows) * S::TILE_WORDS + (size_t) step * S::STEP_WORDS;
        const int lane = row % kTileRows, quads = Fmt::QUADS * 4;
        return e.tile[base + (i < quads ? (size_t) (i / 4) * 128 + lane * 4 + i % 4 : (size_t) quads * 32 + lane * Fmt::TAIL + i - quads)];
    };
    for (int row = 0; row < S::ROWS; ++row)
        for (int step = 0; step < S::STEPS; ++step) {
            double* w = &e.weight[(size_t) row * S::COLS + (size_t) step * Fmt::COLS];
            if constexpr (S::F == TwoBit::Iq2K) {
                BlockIq2K b;
                b.d = half_bits((dice.u() & 1 ? 1.f : -1.f) * (0.5f + dice.f()) * 1e-3f);
                b.extra = (uint16_t) dice.u();
                for (uint8_t& v : b.scales) v = (uint8_t) dice.u();
                for (uint8_t& v : b.qs) v = (uint8_t) dice.u();
                const double d = half_value(b.d);
                const uint8_t* qs = b.qs;
                double* y = w;
                uint16_t extra = b.extra;
                int shift = 0;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const double dl1 = d * ((b.scales[ib32] & 0xf) - 8), dl2 = d * ((b.scales[ib32] >> 4) - 8);
                    const signed char *v1 = extra & 1 ? kIq2Book + 4 : kIq2Book, *v2 = extra & 2 ? kIq2Book + 4 : kIq2Book;
                    extra = (uint16_t) (extra >> 2);
                    for (int j = 0; j < 16; ++j) {
                        y[j] = dl1 * v1[(qs[j] >> shift) & 3];
                        y[j + 16] = dl2 * v2[(qs[j + 16] >> shift) & 3];
                    }
                    y += 32;
                    shift += 2;
                    if (shift == 8) {
                        qs += 32;
                        shift = 0;
                    }
                }
                word(row, step, 16) = (u32) b.d | (u32) b.extra << 16;
                u32 scales[2];
                memcpy(scales, b.scales, 8);
                word(row, step, 17) = scales[0] ^ 0x88888888u;
                word(row, step, 18) = scales[1] ^ 0x88888888u;
                for (int c = 0; c < 256; ++c) {
                    const u32 code = (u32) (b.qs[c / 128 * 32 + c % 32] >> (c % 128 / 32 * 2)) & 3u;
                    word(row, step, c / 16) |= code << (8 * (c % 4) + 2 * (c % 16 / 4));
                }
            } else {
                constexpr int HALF = S::F == TwoBit::Tern4 ? 16 : 13;
                u32 scales = 0;
                for (int h = 0; h < 2; ++h) {
                    const uint16_t d = half_bits((0.5f + dice.f()) * 1e-2f);
                    scales |= (u32) d << (16 * h);
                    int trit[260] = {};
                    for (int c = 0; c < 256; ++c) {
                        trit[c] = (int) (dice.u() % 3u);
                        w[h * 256 + c] = (trit[c] - 1) * half_value(d);
                    }
                    if constexpr (S::F == TwoBit::Tern4)
                        for (int c = 0; c < 256; ++c) word(row, step, h * HALF + c / 16) |= (u32) trit[c] << (8 * (c % 4) + 2 * (c % 16 / 4));
                    else
                        for (int i = 0; i < HALF; ++i)
                            for (int j = 0; j < 4; ++j) {
                                int v = 0;
                                for (int k = 0; k < 5; ++k) v = v * 3 + trit[std::min(i * 20 + k * 4 + j, 259)];
                                if (i == 12) {
                                    v = 0;
                                    for (int k = 0; k < 4; ++k) v = v * 3 + trit[240 + k * 4 + j];
                                    v *= 3;
                                }
                                word(row, step, h * HALF + i) |= (u32) ((v * 256 + 242) / 243) << (8 * j);
                            }
                }
                word(row, step, 2 * HALF) = scales;
            }
        }
    return e;
}

struct Input {
    std::vector<float> plain, sums, scale;
    std::vector<u32> packed;
    std::vector<int> whole;
};
inline Input drawn(Dice& dice, int cols, int rows) {
    Input in;
    in.plain.resize((size_t) rows * cols);
    in.whole.resize((size_t) rows * cols);
    in.packed.assign((size_t) rows * cols / 4, 0);
    in.sums.assign((size_t) rows * cols / 256, 0.f);
    for (int b = 0; b < rows; ++b) {
        float top = 0.f;
        for (int c = 0; c < cols; ++c) {
            const float v = dice.n();
            in.plain[(size_t) b * cols + c] = v;
            top = std::max(top, std::fabs(v));
        }
        const float s = top / 127.f;
        in.scale.push_back(s);
        for (int c = 0; c < cols; ++c) {
            const int q = std::clamp((int) std::lrint(in.plain[(size_t) b * cols + c] / s), -127, 127);
            in.whole[(size_t) b * cols + c] = q;
            in.packed[(size_t) (c / 4) * rows + b] |= (u32) (uint8_t) (int8_t) q << (8 * (c % 4));
            in.sums[(size_t) (c / 256) * rows + b] += (float) q;
        }
    }
    return in;
}
template <class S> std::vector<double> oracle(const Expert<S>& e, const Input& in, int rows, bool exact_input) {
    std::vector<double> y((size_t) rows * S::ROWS);
    for (int b = 0; b < rows; ++b)
        for (int r = 0; r < S::ROWS; ++r) {
            const double* w = &e.weight[(size_t) r * S::COLS];
            double v = 0;
            for (int c = 0; c < S::COLS; ++c) v += w[c] * (exact_input ? (double) in.plain[(size_t) b * S::COLS + c] : (double) in.whole[(size_t) b * S::COLS + c] * (double) in.scale[(size_t) b]);
            y[(size_t) b * S::ROWS + r] = v;
        }
    return y;
}
struct Off {
    double l2 = 0, top = 0;
};
template <class T> Off off(const T* got, const std::vector<double>& want) {
    double bad = 0, all = 0, worst = 0, most = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double g = (double) got[i], d = std::isfinite(g) ? g - want[i] : 1e30;
        bad += d * d;
        all += want[i] * want[i];
        worst = std::max(worst, std::fabs(d));
        most = std::max(most, std::fabs(want[i]));
    }
    return {std::sqrt(bad / all), worst / most};
}
inline const char* name_of(TwoBit f) { return f == TwoBit::Iq2K ? "IQ2_K" : f == TwoBit::Tern4 ? "TERN4_2.06" : "TERN5_1.69"; }

}
