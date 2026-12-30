#pragma once
#include "../core/split_glimmer.cuh"
#include "glimmer_read128/hip_glimmer_read128.cuh"

namespace forge::split::reading {
using namespace forge::split;

constexpr int CHUNK = read128::kChunk, TAPS_READ = 5;
static_assert(read128::kH == H && read128::kHD == HD && read128::kQHHalf == QH && read128::kAHalf == ROWS_A);

constexpr int SLOT_WORDS = HD / 2 + 4;

template <bool LOCAL>
__global__ void __launch_bounds__(256) take_heads(const float* raw0, u32* q0, u32* k0, u32* v0, float* qf0, float* meta0, const float* raw1, u32* q1, u32* k1, u32* v1, float* qf1, float* meta1, const u64* inc, const u32* at, const u32* pages, int rows, int ring) {
    constexpr int UNITS = QH + 2;
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (j >= rows * UNITS) return;
    const bool two = rfl((int) blockIdx.y) != 0;
    const int b = rfl(j / UNITS), h = rfl(j % UNITS), lane = lane_id();
    const Gptr<const float> raw = uni_g(two ? raw1 : raw0) + (size_t) b * ROWS_A + h * HD;
    float x[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = raw[i * 32 + lane];
        ss = fmaf(x[i], x[i], ss);
    }
    const u32 p = ((const u32 FORGE_AS4*) uni(at))[b];
    if (h <= QH) {
        const float n = rsqn(fmaf(wsum32(ss), 1.f / HD, 1e-5f));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= n;
        if constexpr (LOCAL)
#pragma unroll
            for (int i = 0; i < 2; ++i) rope_pair(x[i], x[i + 2], rope_turn(p, uni_g(inc)[i * 32 + lane]));
    }
    if (!LOCAL && h >= QH)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = wmax32(x[i]), lo = -wmax32(-x[i]);
            const float sc = (float) (_Float16) fmaxf((hi > lo ? hi - lo : fabsf(hi)) / 15.f, 0x1p-24f);
            const float of = (float) (_Float16) (lo / sc);
            x[i] = (fminf(15.f, fmaxf(0.f, __builtin_rintf(x[i] / sc - of))) + of) * sc;
        }
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(x[i]));
    m = fmaxf(wmax32(m), 1.0e-20f);
    const float k = 127.f * rcpn(m);
    const auto pack = [&](Gptr<u32> to) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 one = (u32) (int) __builtin_rintf(x[i] * k) & 255u;
            const u32 half = one | ((u32) xlane<1>((int) one) << 8);
            const u32 all = half | ((u32) xlane<2>((int) half) << 16);
            if ((lane & 3) == 0) to[i * 8 + (lane >> 2)] = all;
        }
    };
    if (h < QH) {
        pack(uni_g(two ? q1 : q0) + (size_t) (b * QH + h) * 32);
        if (lane == 0) uni_g(two ? qf1 : qf0)[b * QH + h] = m * (kLog2e / 127.f) * read128::kScore;
        return;
    }
    u32 slot;
    if constexpr (LOCAL) slot = p % (u32) ring;
    else slot = ((const u32 FORGE_AS4*) uni(pages))[p / PAGE] * PAGE + p % PAGE;
    const Gptr<float> meta = uni_g(two ? meta1 : meta0);
    if (h == QH) {
        pack(uni_g(two ? k1 : k0) + (size_t) slot * 32);
        if (lane == 0) meta[meta_at(slot, 0)] = m * (1.f / 127.f);
    } else {
        const Gptr<uint8_t> to = (Gptr<uint8_t>) uni(two ? v1 : v0) + (size_t) (slot / 4) * HD * 4 + slot % 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) to[(i * 32 + lane) * 4] = (uint8_t) (int) __builtin_rintf(x[i] * k);
        if (lane == 0) {
            meta[meta_at(slot, 1)] = log2n(m);
            meta[meta_at(slot, 2)] = 127.f * rcpn(m);
        }
    }
}

template <bool LOCAL> FORGE_FI u32 home_of(const u32* pages, u32 p, int ring) {
    if constexpr (LOCAL) return p % (u32) ring;
    else return ((const u32 FORGE_AS4*) uni(pages))[p / PAGE] * PAGE + p % PAGE;
}

template <bool LOCAL>
__global__ void __launch_bounds__(256) ship(const u32* keys, const u32* values, const float* meta, const u32* pages, u32* to, int from, int count, int ring) {
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    if (row >= count) return;
    const u32 slot = home_of<LOCAL>(pages, (u32) (from + row), ring);
    const u32x4 four = ((Gptr<const u32x4>) uni(values))[(size_t) (slot / 4) * (HD / 4) + lane];
    u32 value = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) value |= (four[i] >> (slot % 4 * 8) & 255u) << (8 * i);
    const Gptr<u32> out = uni_g(to) + (size_t) row * SLOT_WORDS + lane;
    out[0] = uni_g(keys)[(size_t) slot * (HD / 4) + lane];
    out[HD / 4] = value;
    if (lane < 3) out[HD / 2] = __builtin_bit_cast(u32, uni_g(meta)[meta_at(slot, lane)]);
}

template <bool LOCAL>
__global__ void __launch_bounds__(256) take_in(u32* keys, u32* values, float* meta, const u32* pages, const u32* from_, int from, int count, int ring) {
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    if (row >= count) return;
    const u32 slot = home_of<LOCAL>(pages, (u32) (from + row), ring);
    const Gptr<const u32> in = uni_g(from_) + (size_t) row * SLOT_WORDS + lane;
    const u32 key = in[0], value = in[HD / 4];
    uni_g(keys)[(size_t) slot * (HD / 4) + lane] = key;
    const Gptr<uint8_t> to = (Gptr<uint8_t>) uni(values) + ((size_t) (slot / 4) * HD + lane * 4) * 4 + slot % 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) to[i * 4] = (uint8_t) (value >> (8 * i));
    if (lane < 3) uni_g(meta)[meta_at(slot, lane)] = __builtin_bit_cast(float, in[HD / 2]);
}

constexpr int PART_DESC_WORDS = 8;

__global__ void __launch_bounds__(256) ship_batch(const u32* descs, const u32* books, u32* staged, u32 lane_off, u32 from, int count, int ring) {
    const Gptr<const u32> j = uni_g(descs) + (size_t) rfl((int) blockIdx.y) * PART_DESC_WORDS;
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    if (row >= count) return;
    const u32 p = from + (u32) row, bk = j[7];
    const u32* const pages = books + (bk & 0x7FFFFFFFu);
    const u32 slot = rfl((bk >> 31) != 0u) ? p % (u32) ring : uni_g(pages)[p / PAGE] * PAGE + p % PAGE;
    const u32* const keys = (const u32*) (uintptr_t) ((u64) j[0] | ((u64) j[1] << 32));
    const u32* const values = (const u32*) (uintptr_t) ((u64) j[2] | ((u64) j[3] << 32));
    const float* const meta = (const float*) (uintptr_t) ((u64) j[4] | ((u64) j[5] << 32));
    const Gptr<const float> gm = uni_g(meta);
    const u32x4 four = ((Gptr<const u32x4>) uni(values))[(size_t) (slot / 4) * (HD / 4) + lane];
    u32 value = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) value |= (four[i] >> (slot % 4 * 8) & 255u) << (8 * i);
    const Gptr<u32> out = uni_g(staged) + (size_t) (lane_off + j[6]) + (size_t) row * SLOT_WORDS + lane;
    out[0] = uni_g(keys)[(size_t) slot * (HD / 4) + lane];
    out[HD / 4] = value;
    if (lane < 3) out[HD / 2] = __builtin_bit_cast(u32, gm[meta_at(slot, lane)]);
}

__global__ void __launch_bounds__(256) take_in_batch(const u32* descs, const u32* books, const u32* staged, u32 lane_off, u32 from, int count, int ring) {
    const Gptr<const u32> j = uni_g(descs) + (size_t) rfl((int) blockIdx.y) * PART_DESC_WORDS;
    const int row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    if (row >= count) return;
    const u32 p = from + (u32) row, bk = j[7];
    const u32* const pages = books + (bk & 0x7FFFFFFFu);
    const u32 slot = rfl((bk >> 31) != 0u) ? p % (u32) ring : uni_g(pages)[p / PAGE] * PAGE + p % PAGE;
    u32* const keys = (u32*) (uintptr_t) ((u64) j[0] | ((u64) j[1] << 32));
    u32* const values = (u32*) (uintptr_t) ((u64) j[2] | ((u64) j[3] << 32));
    float* const meta = (float*) (uintptr_t) ((u64) j[4] | ((u64) j[5] << 32));
    const Gptr<float> gm = uni_g(meta);
    const Gptr<const u32> in = uni_g(staged) + (size_t) (lane_off + j[6]) + (size_t) row * SLOT_WORDS + lane;
    const u32 key = in[0], value = in[HD / 4];
    uni_g(keys)[(size_t) slot * (HD / 4) + lane] = key;
    const Gptr<uint8_t> to = (Gptr<uint8_t>) uni(values) + ((size_t) (slot / 4) * HD + lane * 4) * 4 + slot % 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) to[i * 4] = (uint8_t) (value >> (8 * i));
    if (lane < 3) gm[meta_at(slot, lane)] = __builtin_bit_cast(float, in[HD / 2]);
}

__global__ void __launch_bounds__(256) save_tap(const float* res, unsigned short* to, int which, int rows) {
    const int i = blockIdx.x * 256 + threadIdx.x, b = i / (H / 8), at = i % (H / 8);
    if (b >= rows) return;
    const Gptr<const f32x4> from = (Gptr<const f32x4>) uni(res) + (size_t) i * 2;
    const f32x4 x = from[0], y = from[1];
    ((Gptr<u32x4>) uni(to))[(size_t) (b * TAPS_READ + which) * (H / 8) + at] = u32x4{read128::pack_f16x2(x[0], x[1]), read128::pack_f16x2(x[2], x[3]), read128::pack_f16x2(y[0], y[1]), read128::pack_f16x2(y[2], y[3])};
}
__global__ void __launch_bounds__(256) place_tap(const unsigned short* from, float* to, int rows, int own) {
    constexpr int WIDE = TAPS_READ * HH / 4;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * WIDE) return;
    const int line = i / (HH / 4), at = i % (HH / 4);
    const u32x2 x = ((Gptr<const u32x2>) uni(from))[(size_t) line * (H / 4) + own * (HH / 4) + at];
    float a, b, c, d;
    read128::unpack_f16x2(x[0], a, b);
    read128::unpack_f16x2(x[1], c, d);
    ((Gptr<f32x4>) uni(to))[i] = f32x4{a, b, c, d};
}

}
