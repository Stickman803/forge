#pragma once
#include <cmath>
#include <cstdint>

namespace forge::sched {

inline float gumbel(uint64_t seed, uint32_t position, uint32_t id) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * uint64_t(position + 1u);
    z ^= uint64_t(id) * 0xC2B2AE3D27D4EB4Full;
    for (int round = 0; round < 2; ++round) {
        z ^= z >> 30;
        z *= 0xBF58476D1CE4E5B9ull;
        z ^= z >> 27;
        z *= 0x94D049BB133111EBull;
        z ^= z >> 31;
        if (round == 0) z += 0x9E3779B97F4A7C15ull;
    }
    const uint64_t m = z >> 11;
    constexpr float kUnit = 1.1102230246251565e-16f;
    const float t = m < (1ull << 52) ? -std::log((float(m) + 0.5f) * kUnit) : -std::log1p(-((float((1ull << 53) - 1ull - m) + 0.5f) * kUnit));
    return -std::log(t);
}

}
