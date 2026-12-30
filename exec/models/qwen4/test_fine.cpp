#include "qwen4_kernels.cuh"
#include "expert.cuh"
#include "reader.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace forge::qwen4;
using forge::u32;

int main() {
    constexpr int T = 12;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<Half> x((size_t) T * H), y((size_t) T * H, (Half) 7.f);
    std::vector<u32> packed((size_t) T * FINE + 16, 0xABABABABu);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < H; ++i) x[(size_t) t * H + i] = (Half) (t == 3 ? 0.f : nd(rng) * std::exp(2.f * std::sin((float) (i / 64 + t))) * (i % 701 == 0 ? 20.f : 1.f));
    Launch run;
    run(T, 256, k_fine_pack, x.data(), packed.data());
    run(T, 256, k_fine_open, packed.data(), y.data());
    double num = 0, den = 0, worst = 0;
    for (int t = 0; t < T; ++t)
        for (int g = 0; g < H / 64; ++g) {
            float most = 0;
            for (int i = 0; i < 64; ++i) most = std::max(most, std::fabs((float) x[(size_t) t * H + g * 64 + i]));
            for (int i = 0; i < 64; ++i) {
                const double a = (float) x[(size_t) t * H + g * 64 + i], b = (float) y[(size_t) t * H + g * 64 + i];
                num += (a - b) * (a - b), den += a * a;
                if (most > 0) worst = std::max(worst, std::fabs(a - b) / most * 511.);
                else if (b != 0) worst = 99;
            }
        }
    bool kept = true;
    for (int i = 0; i < 16; ++i) kept &= packed[(size_t) T * FINE + i] == 0xABABABABu;
    const bool fine = worst < 0.75 && kept;
    std::printf("FINE %s: %d bytes a word against %d, relative error %.2e, worst %.3f of a step, past the end %s\n", fine ? "OK" : "FAILED", FINE * 4, H * 2, std::sqrt(num / den), worst, kept ? "untouched" : "WRITTEN");
    return !fine;
}
