#pragma once
#include "rdna2_moe.cuh"

namespace forge::ops {

typedef u32 u32x16 __attribute__((ext_vector_type(16)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));

constexpr int kRowsHeld = 64, kColsHeld = 256, kRowsFed = 8;
constexpr int kFeedLds = 2 * kRowsFed * 8 * kRowsHeld;
constexpr int image_bytes(int cols, int per) { return cols + cols / per * 4; }

struct Held {
    u32 w[2][4][16];
    float z[2][4];
};
template <class V, class T, int N> FORGE_FI V joined(const T (&from)[N]) {
    V v;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = from[i];
    return v;
}

#ifndef FORGE_LANES
#define FORGE_DOTS(N, S, V, REST)                                                                      \
    "v_dot4_i32_i8 v2, s[" S "], v[" V "], 0\n"                                                        \
    "v_dot4_i32_i8 v3, s[" S "], v[" V "+64], 0\n"                                                     \
    ".irp i," REST "\n"                                                                                \
    "v_dot4c_i32_i8 v2, s[" S "+\\i], v[" V "+\\i]\n"                                                  \
    "v_dot4c_i32_i8 v3, s[" S "+\\i], v[" V "+64+\\i]\n"                                               \
    ".endr\n"                                                                                          \
    "v_cvt_f32_i32_e32 v2, v2\n"                                                                       \
    "v_cvt_f32_i32_e32 v3, v3\n"
#define FORGE_TAKE(OP, Z, C)                                                                           \
    "v_mul_f32_e32 v2, v2, v[8+" Z "]\n"                                                               \
    "v_mul_f32_e32 v3, v3, v[12+" Z "]\n"                                                              \
    OP " v0, s[" C "], v2\n"                                                                           \
    OP " v1, s[" C "], v3\n"
#define FORGE_SEVEN "1,2,3,4,5,6,7"
#define FORGE_FIFTEEN "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
#define FORGE_PART64(OP, Z, S, V, C) FORGE_DOTS(16, S, V, FORGE_FIFTEEN) FORGE_TAKE(OP, Z, C "+" Z)
#define FORGE_PART32(OP, Z, S, V, C)                                                                   \
    FORGE_DOTS(8, S, V, FORGE_SEVEN) FORGE_TAKE(OP, Z, C "+2*" Z)                                      \
    FORGE_DOTS(8, S "+8", V "+8", FORGE_SEVEN) FORGE_TAKE("v_fmac_f32_e32", Z, C "+2*" Z "+1")
#define FORGE_FRONT(AT, C, W)                                                                          \
    "s_load_dwordx16 s[36:51], s[24:25], " AT " offset:0x0\n"                                          \
    "s_load_dwordx16 s[52:67], s[24:25], " AT " offset:0x40\n"                                         \
    "s_load_dwordx" W " " C ", s[30:31], " AT "\n"
#define FORGE_BACK(AT)                                                                                 \
    "s_waitcnt lgkmcnt(0)\n"                                                                           \
    "s_load_dwordx16 s[68:83], s[24:25], " AT " offset:0x80\n"                                         \
    "s_load_dwordx16 s[84:99], s[24:25], " AT " offset:0xc0\n"
#define FORGE_GIVE                                                                                     \
    "ds_write2_b32 v4, v0, v1 offset0:0 offset1:32\n"                                                  \
    "v_add_nc_u32_e32 v4, 0x800, v4\n"
#define FORGE_NEXT(PART, AT, C, I, AT2, CN2, W)                                                        \
    FORGE_BACK(AT)                                                                                     \
    PART("v_mul_f32_e32", "0", "36", "16", C)                                                          \
    PART("v_fmac_f32_e32", "1", "52", "32", C)                                                         \
    "s_mul_i32 " AT2 ", " I ", s27\n"                                                                  \
    "s_waitcnt lgkmcnt(0)\n"                                                                           \
    FORGE_FRONT(AT2, CN2, W)                                                                           \
    PART("v_fmac_f32_e32", "2", "68", "48", C)                                                         \
    PART("v_fmac_f32_e32", "3", "84", "64", C)                                                         \
    FORGE_GIVE
#define FORGE_LAST(PART, AT, C)                                                                        \
    FORGE_BACK(AT)                                                                                     \
    PART("v_mul_f32_e32", "0", "36", "16", C)                                                          \
    PART("v_fmac_f32_e32", "1", "52", "32", C)                                                         \
    "s_waitcnt lgkmcnt(0)\n"                                                                           \
    PART("v_fmac_f32_e32", "2", "68", "48", C)                                                         \
    PART("v_fmac_f32_e32", "3", "84", "64", C)                                                         \
    FORGE_GIVE
#define FORGE_UNLESS(N) "s_cmp_le_u32 s26, " N "\n" "s_cbranch_scc1 9f\n"
#define FORGE_FEED(PART, W, C0, C1)                                                                    \
    asm volatile("s_mul_i32 s28, s0, s27\n"                                                            \
                 FORGE_FRONT("s28", C0, W)                                                             \
                 FORGE_NEXT(PART, "s28", "8", "s1", "s29", C1, W) FORGE_UNLESS("1")                    \
                 FORGE_NEXT(PART, "s29", "16", "s2", "s28", C0, W) FORGE_UNLESS("2")                   \
                 FORGE_NEXT(PART, "s28", "8", "s3", "s29", C1, W) FORGE_UNLESS("3")                    \
                 FORGE_NEXT(PART, "s29", "16", "s4", "s28", C0, W) FORGE_UNLESS("4")                   \
                 FORGE_NEXT(PART, "s28", "8", "s5", "s29", C1, W) FORGE_UNLESS("5")                    \
                 FORGE_NEXT(PART, "s29", "16", "s6", "s28", C0, W) FORGE_UNLESS("6")                   \
                 FORGE_NEXT(PART, "s28", "8", "s7", "s29", C1, W) FORGE_UNLESS("7")                    \
                 FORGE_LAST(PART, "s29", "16")                                                         \
                 "9:\n"                                                                                \
                 "s_waitcnt lgkmcnt(0)\n"                                                              \
                 : "+{v4}"(to)                                                                         \
                 : "{s[0:7]}"(joined<i32x8>(id)), "{s[24:25]}"(x), "{s26}"(n), "{s27}"(stride), "{s[30:31]}"(xs), \
                   "{v[8:11]}"(joined<f32x4>(h.z[0])), "{v[12:15]}"(joined<f32x4>(h.z[1])), "{v[16:31]}"(joined<u32x16>(h.w[0][0])), \
                   "{v[32:47]}"(joined<u32x16>(h.w[0][1])), "{v[48:63]}"(joined<u32x16>(h.w[0][2])), "{v[64:79]}"(joined<u32x16>(h.w[0][3])), \
                   "{v[80:95]}"(joined<u32x16>(h.w[1][0])), "{v[96:111]}"(joined<u32x16>(h.w[1][1])), "{v[112:127]}"(joined<u32x16>(h.w[1][2])), \
                   "{v[128:143]}"(joined<u32x16>(h.w[1][3]))                                           \
                 : "v0", "v1", "v2", "v3", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21", \
                   "s22", "s23", "s28", "s29", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", \
                   "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61", "s62", "s63", "s64", "s65", \
                   "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79", "s80", "s81", "s82", \
                   "s83", "s84", "s85", "s86", "s87", "s88", "s89", "s90", "s91", "s92", "s93", "s94", "s95", "s96", "s97", "s98", "s99", \
                   "scc", "memory")
#endif

template <int PER> FORGE_FI void feed_rows(const int (&id)[8], const u32* image, int cols, int cb, int n, int stride, LdsReal* lds, int wave, const Held& h) {
    static_assert(PER == 64 || PER == 32);
    const char* x = (const char*) uni(image) + cb * kColsHeld;
    const char* xs = (const char*) uni(image) + cols + cb * (kColsHeld / PER) * 4;
    LdsReal* at = lds + wave * kRowsHeld + lane_id();
#ifndef FORGE_LANES
    u32 to = (u32) (size_t) at;
    if constexpr (PER == 64) FORGE_FEED(FORGE_PART64, "4", "s[8:11]", "s[16:19]");
    else FORGE_FEED(FORGE_PART32, "8", "s[8:15]", "s[16:23]");
#else
    for (int t = 0; t < n; ++t) {
        const u32* c = (const u32*) (x + (size_t) id[t] * stride);
        const float* sc = (const float*) (xs + (size_t) id[t] * stride);
        for (int s = 0; s < 2; ++s) {
            float y = 0.f;
            for (int p = 0; p < 256 / PER; ++p) {
                int v = 0;
                for (int i = 0; i < PER / 4; ++i) v = dot4(c[p * PER / 4 + i], h.w[s][p * PER / 64][(p * PER / 4 + i) % 16], v);
                y = fmaf(sc[p], (float) v * h.z[s][p * PER / 64], y);
            }
            at[t * 8 * kRowsHeld + s * 32] = y;
        }
    }
#endif
}

FORGE_FI u32 twice(int v) { return ((u32) v & 0xffffu) * 0x10001u; }
FORGE_FI u32 scaled_bytes(u32 u, u32 a, u32 b) {
    const u16x2 ea = __builtin_bit_cast(u16x2, a), eb = __builtin_bit_cast(u16x2, b);
    const u32 even = __builtin_bit_cast(u32, (u16x2) (__builtin_bit_cast(u16x2, u & 0x00ff00ffu) * ea + eb));
    const u32 odd = __builtin_bit_cast(u32, (u16x2) (__builtin_bit_cast(u16x2, (u >> 8) & 0x00ff00ffu) * ea + eb));
    return perm(odd, even, 0x07030501u) ^ 0x80808080u;
}
struct ByteScale {
    u32 a, b;
};
template <int N> FORGE_FI float byte_scales(const float (&scale)[N], const float (&shift)[N], float top, ByteScale (&to)[N]) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) m = fmaxf(m, fmaxf(fabsf(shift[i]), fabsf(fmaf(top, scale[i], shift[i]))));
    const float k = m > 0.f ? 127.f * 256.f / m : 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) to[i] = {twice((int) __builtin_rintf(scale[i] * k)), twice(128 * 256 + 128 + (int) __builtin_rintf(shift[i] * k))};
    return m * (1.f / 127.f);
}

FORGE_FI float half_low(u32 w) { return (float) __builtin_bit_cast(half2, w).x; }

struct RowsQ8 {
    static constexpr int BYTES = 272;
    static FORGE_FI void hold(Gptr<const uint8_t> p, u32 (&w)[4][16], float (&z)[4]) {
        u32 r[68];
#pragma unroll
        for (int i = 0; i < 17; ++i) {
            const u32x4 v = ((Gptr<const u32x4>) p)[i];
#pragma unroll
            for (int k = 0; k < 4; ++k) r[i * 4 + k] = v[k];
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int o = s * 17;
            const float d[2] = {half_low(r[o]), half_low(r[o + 8] >> 16)}, sh[2] = {-128.f * d[0], -128.f * d[1]};
            ByteScale k[2];
            const float m = 128.f * fmaxf(fabsf(d[0]), fabsf(d[1])), iv = m > 0.f ? 128.f * 256.f / m : 0.f;
#pragma unroll
            for (int b = 0; b < 2; ++b) k[b] = {twice((int) __builtin_rintf(d[b] * iv)), twice(128 * 256 + 128 + (int) __builtin_rintf(sh[b] * iv))};
            z[s] = m * (1.f / 128.f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[s][i] = scaled_bytes((r[o + i] >> 16 | r[o + i + 1] << 16) ^ 0x80808080u, k[0].a, k[0].b);
                w[s][8 + i] = scaled_bytes(r[o + 9 + i] ^ 0x80808080u, k[1].a, k[1].b);
            }
        }
    }
};

template <bool FIVE> struct RowsK {
    static constexpr int CODES = FIVE ? 12 : 4, WORDS = CODES + 32, BYTES = WORDS * 4;
    static FORGE_FI void hold(Gptr<const uint8_t> p, u32 (&w)[4][16], float (&z)[4]) {
        u32 r[WORDS];
#pragma unroll
        for (int i = 0; i < WORDS / 4; ++i) {
            const u32x4 v = ((Gptr<const u32x4>) p)[i];
#pragma unroll
            for (int k = 0; k < 4; ++k) r[i * 4 + k] = v[k];
        }
        const float d = half_low(r[0]), dm = -half_low(r[0] >> 16);
        const u32 ls[2] = {r[1] & 0x3f3f3f3fu, (r[3] & 0x0f0f0f0fu) | ((r[1] >> 6) & 0x03030303u) << 4};
        const u32 ms[2] = {r[2] & 0x3f3f3f3fu, ((r[3] >> 4) & 0x0f0f0f0fu) | ((r[2] >> 6) & 0x03030303u) << 4};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float scale[2], shift[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int j = s * 2 + b;
                scale[b] = d * (float) ((ls[j / 4] >> (j % 4 * 8)) & 255u);
                shift[b] = dm * (float) ((ms[j / 4] >> (j % 4 * 8)) & 255u);
            }
            ByteScale k[2];
            z[s] = byte_scales(scale, shift, FIVE ? 31.f : 15.f, k);
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u32 u = (r[CODES + s * 8 + i] >> (b * 4)) & 0x0f0f0f0fu;
                    if constexpr (FIVE) u |= ((r[4 + i] >> (s * 2 + b)) & 0x01010101u) << 4;
                    w[s][b * 8 + i] = scaled_bytes(u, k[b].a, k[b].b);
                }
        }
    }
};
using RowsQ5K = RowsK<true>;
using RowsQ4K = RowsK<false>;

struct RowsIq4 {
    static constexpr int BYTES = 136;
    static FORGE_FI void hold(Gptr<const uint8_t> p, u32 (&w)[4][16], float (&z)[4]) {
        typedef u32 loose __attribute__((ext_vector_type(4), aligned(8)));
        constexpr Swizzle Z = swizzle_of(Book<Codec::Iq4Xs>::v);
        const u32x2 head = *(Gptr<const u32x2>) p;
        u32 r[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const loose v = ((Gptr<const loose>) (p + 8))[i];
#pragma unroll
            for (int k = 0; k < 4; ++k) r[i * 4 + k] = v[k];
        }
        const float d = half_low(head.x);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float scale[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int j = s * 2 + b;
                scale[b] = d * (float) ((int) (((head.y >> (4 * j)) & 15u) | ((head.x >> (16 + 2 * j)) & 3u) << 4) - 32);
            }
            const float m = fmaxf(fabsf(scale[0]), fabsf(scale[1])), iv = m > 0.f ? 256.f / m : 0.f;
            z[s] = m;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int k = (int) __builtin_rintf(scale[b] * iv);
                const u32 a = twice(k), c = twice(128 * 256 + 128 - 128 * k);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const u32 code = (r[(s * 2 + b) * 4 + i % 4] >> (i / 4 * 4)) & 0x0f0f0f0fu;
                    w[s][b * 8 + i] = scaled_bytes(perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u) ^ 0x80808080u, a, c);
                }
            }
        }
    }
};

struct RowsQ6K {
    static constexpr int BYTES = 210;
    static FORGE_FI void hold(Gptr<const uint8_t> p, u32 (&w)[4][16], float (&z)[4]) {
        typedef u32 loose __attribute__((ext_vector_type(4), aligned(2)));
        u32 r[52];
#pragma unroll
        for (int i = 0; i < 13; ++i) {
            const loose v = ((Gptr<const loose>) p)[i];
#pragma unroll
            for (int k = 0; k < 4; ++k) r[i * 4 + k] = v[k];
        }
        const float d = (float) __builtin_bit_cast(_Float16, *(Gptr<const unsigned short>) (p + 208));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int half = s / 2, u = s % 2;
            float scale[4], shift[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                scale[b] = d * (float) ((int) (r[48 + half * 2 + u] << (24 - 8 * b)) >> 24);
                shift[b] = -32.f * scale[b];
            }
            ByteScale k[4];
            z[s] = byte_scales(scale, shift, 63.f, k);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int g = i / 8, j = i % 8;
                const u32 low = (r[half * 16 + g * 8 + j] >> (4 * u)) & 0x0f0f0f0fu, high = (r[32 + half * 8 + j] >> (2 * (2 * u + g))) & 0x03030303u;
                w[s][i] = scaled_bytes(low | high << 4, k[i / 4].a, k[i / 4].b);
            }
        }
    }
};

template <Codec C> FORGE_FI void hold_planes(Gptr<const u32> pa, Gptr<const u32> pb, Gptr<const u32> aux, u32 stripe, u32 (&w)[4][16], float (&z)[4]) {
    constexpr Swizzle Z = swizzle_of(Book<C>::v);
    constexpr bool PLAIN = C == Codec::Q4_K;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const u32x4 a[2] = {((Gptr<const u32x4>) pa)[(size_t) (stripe + t) * 2], ((Gptr<const u32x4>) pa)[(size_t) (stripe + t) * 2 + 1]};
        const u32x4 b[2] = {((Gptr<const u32x4>) pb)[(size_t) (stripe + t) * 2], ((Gptr<const u32x4>) pb)[(size_t) (stripe + t) * 2 + 1]};
        float scale[4], shift[4];
        group_scales<C>(aux, stripe + t, scale, shift);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float sc[2], sh[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                sc[k] = scale[s * 2 + k];
                sh[k] = PLAIN ? shift[s * 2 + k] * (1.f / (float) Book<C>::unit) : -128.f * scale[s * 2 + k];
            }
            ByteScale to[2];
            if constexpr (PLAIN) {
                z[t * 2 + s] = byte_scales(sc, sh, 15.f, to);
            } else {
                const float m = fmaxf(fabsf(sc[0]), fabsf(sc[1])), iv = m > 0.f ? 256.f / m : 0.f;
#pragma unroll
                for (int k = 0; k < 2; ++k) to[k] = {twice((int) __builtin_rintf(sc[k] * iv)), twice(128 * 256 + 128 + (int) __builtin_rintf(sh[k] * iv))};
                z[t * 2 + s] = m;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int q = s * 2 + k;
                    const u32 code = ((a[d / 4][d % 4] >> (2 * q)) & 0x03030303u) << 2 | ((b[d / 4][d % 4] >> (2 * q)) & 0x03030303u);
                    u32 u = code;
                    if constexpr (!PLAIN) u = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u) ^ 0x80808080u;
                    w[t * 2 + s][k * 8 + d] = scaled_bytes(u, to[k].a, to[k].b);
                }
        }
    }
}

template <int COLS, int PER = 64, int STEP = image_bytes(COLS, PER)>
__global__ void __launch_bounds__(256) k_image(const float* x_, u32* image_, int rows_) {
    constexpr int PARTS = COLS / 256;
    const int u = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), t = u / PARTS, cb = u % PARTS, lane = lane_id();
    if (t >= rfl(rows_)) return;
    const Gptr<const f32x4> x = (Gptr<const f32x4>) (uni_g(x_) + (size_t) t * COLS + cb * 256 + lane * 8);
    const f32x4 v[2] = {x[0], x[1]};
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i / 4][i % 4]));
    m = fmaxf(m, xlanef<1>(m));
    m = fmaxf(m, xlanef<2>(m));
    if constexpr (PER == 64) m = fmaxf(m, xlanef<4>(m));
    const float k = m > 0.f ? 127.f / m : 0.f;
    u32x2 q = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i / 4] |= ((u32) (int) __builtin_rintf(v[i / 4][i % 4] * k) & 255u) << (i % 4 * 8);
    const Gptr<u32> row = uni_g(image_) + (size_t) t * (STEP / 4);
    *(Gptr<u32x2>) (row + cb * 64 + lane * 2) = q;
    if (lane % (PER / 8) == 0) ((Gptr<float>) row)[COLS / 4 + cb * (256 / PER) + lane / (PER / 8)] = m * (1.f / 127.f);
}

struct Cut {
    int rows = 0, parts = 0, all = 0;
};

template <class W, int COLS, int STEP, bool GATED, class Y>
FORGE_FI void wide_rows(LdsReal* lds, const uint8_t* w_, const uint8_t* up_, const u32* image_, Y* y_, int rows_, int step_, int T_, int run_, int teams_, int split_, int jump_, int all_, int skip_ = 0) {
    constexpr int ALL = COLS / 256, NB = ALL > 8 ? 8 : ALL, SETS = 8 / NB, ROWS = GATED ? kRowsHeld / 2 : kRowsHeld, APART = GATED ? 0 : 32;
    static_assert(COLS % 256 == 0 && ALL % NB == 0 && (!GATED || ALL == NB));
    const int lane = lane_id(), wave = rfl((int) (threadIdx.x >> 5)), teams = rfl(teams_), rows = rfl(rows_), T = rfl(T_), step = rfl(step_);
    const int part = (int) blockIdx.x / teams, set = (int) blockIdx.x % teams * SETS + wave / NB, cb = part * 8 + wave % NB, r0 = set * ROWS + lane;
    const int t0 = ((int) blockIdx.y - rfl(skip_)) * rfl(run_), t1 = imin(T, t0 + rfl(run_));
    const int all = rfl(all_), split = -rfl(split_), cw = cb + (cb & -rfl(jump_));
    Held h;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int r = imin(r0 + s * APART, rows - 1);
        W::hold(uni_g(GATED && s ? up_ : w_) + (size_t) (u32) (((r + (r & split)) * all + cw) * W::BYTES), h.w[s], h.z[s]);
    }
    const Gptr<Y> y = uni_g(y_) + (size_t) part * T * step + r0;
#pragma nounroll
    for (int t = t0, side = 0; t < t1; t += kRowsFed, side ^= 1) {
        const int n = imin(kRowsFed, t1 - t);
        int id[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) id[i] = t + (i < n ? i : 0);
        LdsReal* L = lds + side * (kFeedLds / 2);
        feed_rows<64>(id, image_, COLS, cb, n, STEP, L, wave, h);
        lds_barrier();
#pragma unroll
        for (int j = 0; j < 8 / NB; ++j) {
            const int k = wave % NB * (8 / NB) + j;
            if (k >= n) continue;
            float gate = 0.f;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                float a = 0.f;
#pragma unroll
                for (int c = 0; c < NB; ++c) a += L[(k * 8 + wave / NB * NB + c) * kRowsHeld + s * 32 + lane];
                if constexpr (GATED) {
                    if (s && r0 < rows) y[(size_t) (t + k) * step] = (Y) (act<Act::Silu>(gate, 0.f) * a);
                    gate = a;
                } else if (r0 + s * 32 < rows) {
                    y[(size_t) (t + k) * step + s * 32] = (Y) a;
                }
            }
        }
    }
}

template <class W, int COLS, int STEP = image_bytes(COLS, 64), class Y = float>
__global__ void __launch_bounds__(256) k_wide(const uint8_t* w_, const u32* image_, Y* y_, int rows_, int step_, int T_, int run_, int teams_, int split_, int jump_, int all_) {
    __shared__ float lds_[kFeedLds];
    wide_rows<W, COLS, STEP, false>((LdsReal*) lds_, w_, nullptr, image_, y_, rows_, step_, T_, run_, teams_, split_, jump_, all_);
}

template <class W, int COLS, int STEP = image_bytes(COLS, 64), class Y = float>
__global__ void __launch_bounds__(256) k_wide_gated(const uint8_t* gate_, const uint8_t* up_, const u32* image_, Y* y_, int rows_, int step_, int T_, int run_, int teams_) {
    __shared__ float lds_[kFeedLds];
    wide_rows<W, COLS, STEP, true>((LdsReal*) lds_, gate_, up_, image_, y_, rows_, step_, T_, run_, teams_, 0, 0, COLS / 256);
}

struct WideLaunch {
    int blocks, batches, teams, run;
};
template <int COLS> constexpr WideLaunch wide_launch(int rows, int T) {
    constexpr int ALL = COLS / 256, NB = ALL > 8 ? 8 : ALL, SETS = 8 / NB, PARTS = ALL / NB;
    const int teams = (rows + kRowsHeld * SETS - 1) / (kRowsHeld * SETS), blocks = teams * PARTS;
    int run = (T * blocks / 360 + 7) / 8 * 8;
    run = run < 64 ? 64 : run > 1024 ? 1024 : run;
    return {blocks, (T + run - 1) / run, teams, run};
}

}
