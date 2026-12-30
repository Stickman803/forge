#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

namespace forge::exec {

struct Sight {
    int width;
    int32_t patch;
};
constexpr Sight sight_of(int vocab) {
    if (vocab == 248320) return {2048, 248056};
    if (vocab == 262144) return {3072, 10};
    return {6656, 200092};
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
__attribute__((target("avx2")))
inline void widen_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8));
        const __m256i f0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16);
        const __m256i f1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), f1);
    }
    for (; i < n; ++i) {
        const uint32_t bits = uint32_t(src[i]) << 16;
        std::memcpy(&dst[i], &bits, 4);
    }
}
#else
inline void widen_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t bits = uint32_t(src[i]) << 16;
        std::memcpy(&dst[i], &bits, 4);
    }
}
#endif

struct Picture {
    std::vector<float> rows;
    int32_t nx = 0, ny = 0;
};

inline Picture read_picture(const std::string& path, int count, int width) {
    constexpr uint32_t kGridMark = 0x31455653u;
    Picture out;
    FILE* f = count > 0 ? std::fopen(path.c_str(), "rb") : nullptr;
    if (!f) return out;
    const struct Closing {
        FILE* f;
        ~Closing() { std::fclose(f); }
    } closing{f};
    const long size = std::fseek(f, 0, SEEK_END) ? -1 : std::ftell(f);
    if (size <= 0 || std::fseek(f, 0, SEEK_SET)) return out;
    const size_t cells = size_t(count) * size_t(width);
    int32_t head[5] = {};
    const auto whole = [&] {
        out.rows.resize(cells);
        return std::fread(out.rows.data(), 4, cells, f) == cells;
    };
    if (size_t(size) == sizeof(head) + cells * 4) {
        if (std::fread(head, 1, sizeof(head), f) != sizeof(head)) return out;
        if (uint32_t(head[0]) != kGridMark || head[1] != count || head[4] != width || head[2] < 1 || head[3] < 1 || int64_t(head[2]) * head[3] != count) return out;
        if (!whole()) return {};
        out.nx = head[2];
        out.ny = head[3];
    } else if (size_t(size) == cells * 4) {
        if (!whole()) return {};
    } else if (size_t(size) == cells * 2) {
        auto half = std::make_unique_for_overwrite<uint16_t[]>(cells);
        if (std::fread(half.get(), 2, cells, f) != cells) return out;
        out.rows.resize(cells);
        widen_bf16_to_f32(half.get(), out.rows.data(), cells);
    }
    return out;
}

struct Spot {
    const float* row = nullptr;
    int32_t y = 0, x = 0, span = 0;
};

inline void rope_place(const Spot* spot, int32_t& next, uint32_t* thw) {
    if (!spot) {
        thw[0] = thw[1] = thw[2] = uint32_t(next++);
        return;
    }
    const int32_t from = spot->y || spot->x ? next - spot->span : next;
    next = from + spot->span;
    thw[0] = uint32_t(from);
    thw[1] = uint32_t(from + spot->y);
    thw[2] = uint32_t(from + spot->x);
}

}
