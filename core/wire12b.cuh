#pragma once

#include <cstdint>
#include <cmath>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define W12_HD __host__ __device__ __forceinline__
#else
#define W12_HD inline
#endif

namespace forge::wire12b {

constexpr int kGroup = 32;
constexpr int kPack = 8;
constexpr int kWordsPerPack = 3;
constexpr int kWordsPerGroup = 12;
constexpr float kMaxQ12 = 2047.0f;
constexpr uint64_t kEmptyWord64 = 0xFFFFFFFFFFFFFFFFull;
constexpr uint16_t kBf16QNaN = 0x7FC0u;

struct Wire12bPlane {
    uint32_t* codes;
    uint16_t* scales;
};

struct Wire12bConstPlane {
    const uint32_t* codes;
    const uint16_t* scales;
};

constexpr size_t code_words_for(size_t elems) {
    return (elems / kPack) * kWordsPerPack;
}

constexpr size_t scale_elems_for(size_t elems) {
    return elems / kGroup;
}

constexpr size_t wire_bytes_for(size_t elems) {
    return code_words_for(elems) * sizeof(uint32_t) + scale_elems_for(elems) * sizeof(uint16_t);
}

W12_HD uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return kBf16QNaN;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

W12_HD uint16_t f32_to_bf16_ceil_pos(float x) {
    if (x <= 0.0f) return 0u;
    uint32_t u = 0u;
    __builtin_memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return 0x7F7Fu;
    if ((u & 0xFFFFu) != 0u) {
        u = (u & 0xFFFF0000u) + 0x10000u;
        if (u >= 0x7F800000u) u = 0x7F7F0000u;
    }
    return static_cast<uint16_t>(u >> 16);
}

W12_HD float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

W12_HD uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1030__)
    return __builtin_amdgcn_alignbit(hi, lo, shift);
#else
    return (lo >> shift) | (hi << (32u - shift));
#endif
}

W12_HD int32_t sxt12(uint32_t v) {
    return static_cast<int32_t>(v << 20) >> 20;
}

W12_HD void join8(const int32_t q[8], uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    const uint32_t u0 = static_cast<uint32_t>(q[0]) & 0xFFFu;
    const uint32_t u1 = static_cast<uint32_t>(q[1]) & 0xFFFu;
    const uint32_t u2 = static_cast<uint32_t>(q[2]) & 0xFFFu;
    const uint32_t u3 = static_cast<uint32_t>(q[3]) & 0xFFFu;
    const uint32_t u4 = static_cast<uint32_t>(q[4]) & 0xFFFu;
    const uint32_t u5 = static_cast<uint32_t>(q[5]) & 0xFFFu;
    const uint32_t u6 = static_cast<uint32_t>(q[6]) & 0xFFFu;
    const uint32_t u7 = static_cast<uint32_t>(q[7]) & 0xFFFu;
    w0 = u0 | (u1 << 12) | ((u2 & 0xFFu) << 24);
    w1 = (u2 >> 8) | (u3 << 4) | (u4 << 16) | ((u5 & 0xFu) << 28);
    w2 = (u5 >> 4) | (u6 << 8) | (u7 << 20);
}

W12_HD void values8(uint32_t w0, uint32_t w1, uint32_t w2, int32_t q[8]) {
    const uint32_t m1 = funnel_r(w0, w1, 24u);
    const uint32_t m2 = funnel_r(w1, w2, 28u);
    q[0] = sxt12(w0);
    q[1] = sxt12(w0 >> 12);
    q[2] = sxt12(m1);
    q[3] = sxt12(w1 >> 4);
    q[4] = sxt12(w1 >> 16);
    q[5] = sxt12(m2);
    q[6] = sxt12(w2 >> 8);
    q[7] = sxt12(w2 >> 20);
}

W12_HD int32_t quant_q12(float x, float inv_scale) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float r = __builtin_rintf(x * inv_scale);
#else
    const float r = std::rintf(x * inv_scale);
#endif
    int32_t q = static_cast<int32_t>(r);
    if (q > 2047) q = 2047;
    if (q < -2047) q = -2047;
    return q;
}

W12_HD uint16_t group_scale_bf16(float amax, bool ceil_round) {
    const float raw = amax > 0.0f ? amax / kMaxQ12 : 0.0f;
    return ceil_round ? f32_to_bf16_ceil_pos(raw) : f32_to_bf16_rn(raw);
}

W12_HD uint64_t pack_self_flag_bf16x4(float a, float b, float c, float d) {
    uint16_t h0 = f32_to_bf16_rn(a);
    uint16_t h1 = f32_to_bf16_rn(b);
    uint16_t h2 = f32_to_bf16_rn(c);
    uint16_t h3 = f32_to_bf16_rn(d);
    if (h0 == 0xFFFFu) h0 = kBf16QNaN;
    if (h1 == 0xFFFFu) h1 = kBf16QNaN;
    if (h2 == 0xFFFFu) h2 = kBf16QNaN;
    if (h3 == 0xFFFFu) h3 = kBf16QNaN;
    uint64_t w = static_cast<uint64_t>(h0)
               | (static_cast<uint64_t>(h1) << 16)
               | (static_cast<uint64_t>(h2) << 32)
               | (static_cast<uint64_t>(h3) << 48);
    return w;
}

W12_HD void unpack_self_flag_bf16x4(uint64_t w, float& a, float& b, float& c, float& d) {
    a = bf16_to_f32(static_cast<uint16_t>(w));
    b = bf16_to_f32(static_cast<uint16_t>(w >> 16));
    c = bf16_to_f32(static_cast<uint16_t>(w >> 32));
    d = bf16_to_f32(static_cast<uint16_t>(w >> 48));
}

W12_HD bool is_valid_self_flag(uint64_t w) {
    return w != kEmptyWord64;
}

}
