#pragma once
#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace forge::bitplane {

constexpr size_t GROUP = 32, STRIPE = 128, STRIPE_BYTES = 32;

struct Mxfp4 {
    static constexpr int unit = 20, bias = 120, block = 32, aux = 1, run = 1;
    static constexpr bool shifted = false;
    alignas(16) static constexpr int8_t book[16] = {0, 10, 20, 30, 40, 60, 80, 120, 0, -10, -20, -30, -40, -60, -80, -120};
    static __m128 scale(const uint8_t* aux, size_t s) {
        int32_t e;
        std::memcpy(&e, aux + 4 * s, 4);
        return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(e)), 23));
    }
    static __m128 shift(const uint8_t*, size_t) { return _mm_setzero_ps(); }
};

struct Q4_0 {
    static constexpr int unit = 8, bias = 64, block = 32, aux = 2, run = 16;
    static constexpr bool shifted = false;
    alignas(16) static constexpr int8_t book[16] = {-64, -56, -48, -40, -32, -24, -16, -8, 0, 8, 16, 24, 32, 40, 48, 56};
    static __m128 scale(const uint8_t* aux, size_t s) { return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(aux + 8 * s))); }
    static __m128 shift(const uint8_t*, size_t) { return _mm_setzero_ps(); }
};

struct Iq4Xs {
    static constexpr int unit = 1, bias = 127, block = 256, aux = 8, run = 16;
    static constexpr bool shifted = false;
    alignas(16) static constexpr int8_t book[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    static __m128 scale(const uint8_t* aux, size_t s) {
        const uint8_t* p = aux + 8 * (s / 2);
        uint16_t d, high;
        std::memcpy(&d, p, 2);
        std::memcpy(&high, p + 2, 2);
        const int half = int(s % 2);
        const uint32_t low = uint32_t(p[4 + 2 * half]) | uint32_t(p[5 + 2 * half]) << 8, up = high >> (8 * half);
        const __m128i v = _mm_setr_epi32((low & 15) | (up & 3) << 4, (low >> 4 & 15) | (up >> 2 & 3) << 4, (low >> 8 & 15) | (up >> 4 & 3) << 4, (low >> 12 & 15) | (up >> 6 & 3) << 4);
        return _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(v, _mm_set1_epi32(32))), _mm_set1_ps(_cvtsh_ss(d)));
    }
    static __m128 shift(const uint8_t*, size_t) { return _mm_setzero_ps(); }
};

struct Q4_K {
    static constexpr int unit = 8, bias = 0, block = 256, aux = 16, run = 32;
    static constexpr bool shifted = true;
    alignas(16) static constexpr int8_t book[16] = {0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120};
    static __m128 sixes(const uint8_t* aux, size_t s, int which) {
        const uint8_t* p = aux + 16 * (s / 2);
        uint16_t d;
        uint32_t w[3], v;
        std::memcpy(&d, p + 2 * which, 2);
        std::memcpy(w, p + 4, 12);
        v = s % 2 == 0 ? w[which] & 0x3f3f3f3fu : (w[2] >> 4 * which & 0x0f0f0f0fu) | (w[which] >> 6 & 0x03030303u) << 4;
        return _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(v)))), _mm_set1_ps(_cvtsh_ss(d)));
    }
    static __m128 scale(const uint8_t* aux, size_t s) { return sixes(aux, s, 0); }
    static __m128 shift(const uint8_t* aux, size_t s) { return _mm_mul_ps(sixes(aux, s, 1), _mm_set1_ps(-float(unit))); }
};

struct Source {
    uint8_t* codes;
    size_t codes_step;
    uint8_t* aux;
    size_t aux_step;
};

struct Planes {
    const uint8_t* a;
    const uint8_t* b;
    const uint8_t* aux;
    int8_t level[4];
};

template <class F>
Source interleaved(const uint8_t* blocks) {
    uint8_t* p = const_cast<uint8_t*>(blocks);
    return {p + F::aux, size_t(F::aux + F::block / 2), p, size_t(F::aux + F::block / 2)};
}

template <class F>
Source separate(const uint8_t* codes, const uint8_t* aux) {
    return {const_cast<uint8_t*>(codes), F::block / 2, const_cast<uint8_t*>(aux), F::aux};
}

template <class F>
uint8_t* nibbles(const Source& s, size_t group) {
    constexpr size_t per = F::block / GROUP;
    return s.codes + group / per * s.codes_step + group % per * (GROUP / 2);
}

template <int run>
void take(const uint8_t* p0, const uint8_t* p1, __m256i& c0, __m256i& c1) {
    const __m256i v = _mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(p1), reinterpret_cast<const __m128i*>(p0));
    const __m256i lo = _mm256_and_si256(v, _mm256_set1_epi8(15)), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(15));
    if constexpr (run == 32) {
        c0 = lo;
        c1 = hi;
    } else {
        const __m256i l = run == 1 ? _mm256_unpacklo_epi8(lo, hi) : lo, h = run == 1 ? _mm256_unpackhi_epi8(lo, hi) : hi;
        c0 = _mm256_permute2x128_si256(l, h, 0x20);
        c1 = _mm256_permute2x128_si256(l, h, 0x31);
    }
}

template <int run>
void give(uint8_t* p0, uint8_t* p1, __m256i c0, __m256i c1) {
    __m256i v;
    if constexpr (run == 32) {
        v = _mm256_or_si256(c0, _mm256_slli_epi16(c1, 4));
    } else {
        const __m256i l = _mm256_permute2x128_si256(c0, c1, 0x20), h = _mm256_permute2x128_si256(c0, c1, 0x31), pair = _mm256_set1_epi16(0x1001);
        v = run == 1 ? _mm256_packus_epi16(_mm256_maddubs_epi16(l, pair), _mm256_maddubs_epi16(h, pair)) : _mm256_or_si256(l, _mm256_slli_epi16(h, 4));
    }
    _mm256_storeu2_m128i(reinterpret_cast<__m128i*>(p1), reinterpret_cast<__m128i*>(p0), v);
}

template <int k>
__m256i cell(__m256i a) {
    return _mm256_and_si256(_mm256_srli_epi16(a, 2 * k), _mm256_set1_epi8(3));
}

template <int k>
__m256i code(__m256i a, __m256i b) {
    const __m256i high = k == 0 ? _mm256_slli_epi16(a, 2) : _mm256_srli_epi16(a, 2 * k - 2);
    return _mm256_or_si256(_mm256_and_si256(high, _mm256_set1_epi8(12)), cell<k>(b));
}

inline __m256i load(const uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline void store(uint8_t* p, __m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }

template <class F>
void split(const Source& src, size_t weights, uint8_t* a, uint8_t* b, uint8_t* aux) {
    const __m256i top = _mm256_set1_epi8(12), low = _mm256_set1_epi8(3);
    for (size_t s = 0; s < weights / STRIPE; ++s) {
        __m256i c[4];
        for (int h = 0; h < 2; ++h) take<F::run>(nibbles<F>(src, 4 * s + 2 * h), nibbles<F>(src, 4 * s + 2 * h + 1), c[2 * h], c[2 * h + 1]);
        const __m256i a01 = _mm256_or_si256(_mm256_srli_epi16(_mm256_and_si256(c[0], top), 2), _mm256_and_si256(c[1], top));
        const __m256i a23 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(c[2], top), 2), _mm256_slli_epi16(_mm256_and_si256(c[3], top), 4));
        const __m256i b01 = _mm256_or_si256(_mm256_and_si256(c[0], low), _mm256_slli_epi16(_mm256_and_si256(c[1], low), 2));
        const __m256i b23 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(c[2], low), 4), _mm256_slli_epi16(_mm256_and_si256(c[3], low), 6));
        store(a + STRIPE_BYTES * s, _mm256_or_si256(a01, a23));
        store(b + STRIPE_BYTES * s, _mm256_or_si256(b01, b23));
    }
    for (size_t i = 0; i < weights / F::block; ++i) std::memcpy(aux + i * F::aux, src.aux + i * src.aux_step, F::aux);
}

template <class F>
void join(const uint8_t* a, const uint8_t* b, const uint8_t* aux, size_t weights, const Source& dst) {
    for (size_t s = 0; s < weights / STRIPE; ++s) {
        const __m256i va = load(a + STRIPE_BYTES * s), vb = load(b + STRIPE_BYTES * s);
        give<F::run>(nibbles<F>(dst, 4 * s), nibbles<F>(dst, 4 * s + 1), code<0>(va, vb), code<1>(va, vb));
        give<F::run>(nibbles<F>(dst, 4 * s + 2), nibbles<F>(dst, 4 * s + 3), code<2>(va, vb), code<3>(va, vb));
    }
    for (size_t i = 0; i < weights / F::block; ++i) std::memcpy(dst.aux + i * dst.aux_step, aux + i * F::aux, F::aux);
}

template <class F>
void find_levels(const uint8_t* a, const uint8_t* b, const uint8_t* aux, size_t weights, int8_t level[4]) {
    const __m256i book = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(F::book)));
    const __m256i bias = _mm256_set1_epi8(-128), zero = _mm256_setzero_si256();
    double sum[4] = {}, mass[4] = {};
    for (size_t s = 0; s < weights / STRIPE; ++s) {
        const __m256i va = load(a + STRIPE_BYTES * s), vb = load(b + STRIPE_BYTES * s);
        const __m256i idx[4] = {code<0>(va, vb), code<1>(va, vb), code<2>(va, vb), code<3>(va, vb)};
        const __m256i at[4] = {cell<0>(va), cell<1>(va), cell<2>(va), cell<3>(va)};
        alignas(16) float scale[4];
        _mm_store_ps(scale, F::scale(aux, s));
        for (int k = 0; k < 4; ++k) {
            const __m256i v = _mm256_xor_si256(_mm256_shuffle_epi8(book, idx[k]), bias);
            const double energy = double(scale[k]) * scale[k];
            for (int c = 0; c < 4; ++c) {
                const __m256i hit = _mm256_cmpeq_epi8(at[k], _mm256_set1_epi8(char(c)));
                const __m256i t = _mm256_sad_epu8(_mm256_and_si256(v, hit), zero);
                const __m128i t2 = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                const int n = _mm_popcnt_u32(uint32_t(_mm256_movemask_epi8(hit)));
                sum[c] += energy * double(_mm_cvtsi128_si64(t2) + _mm_extract_epi64(t2, 1) - 128 * n);
                mass[c] += energy * n;
            }
        }
    }
    for (int c = 0; c < 4; ++c) level[c] = mass[c] > 0 ? int8_t(std::lrint(sum[c] / mass[c])) : int8_t((F::book[4 * c] + F::book[4 * c + 3]) / 2);
}

inline __m256i dot4(__m256i acc, __m256i u, __m256i x) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(acc, u, x);
#else
    const __m256i ones = _mm256_set1_epi16(1), low = _mm256_set1_epi8(1), top = _mm256_and_si256(_mm256_srli_epi16(u, 1), _mm256_set1_epi8(127));
    const __m256i big = _mm256_madd_epi16(_mm256_maddubs_epi16(top, x), ones), small = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(u, low), x), ones);
    return _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_add_epi32(big, big), small));
#endif
}

inline __m256i signed_dot4(__m256i w, __m256i x) { return dot4(_mm256_setzero_si256(), _mm256_abs_epi8(w), _mm256_sign_epi8(x, w)); }

inline __m128i four_sums(const __m256i d[4]) {
    const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d[0], d[1]), _mm256_hadd_epi32(d[2], d[3]));
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

enum class Mode { A, B, AB };

template <class F, Mode M>
__m256i table(const int8_t level[4]) {
    alignas(16) int8_t t[16];
    for (int c = 0; c < 16; ++c) t[c] = M == Mode::A ? level[c / 4] : M == Mode::AB ? F::book[c] : int8_t(F::book[c] - level[c / 4]);
    return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(t)));
}

template <class F>
void source_dots(const Source& src, size_t weights, const int8_t* x, int32_t* out) {
    const __m256i lut = table<F, Mode::AB>(nullptr);
    for (size_t s = 0; s < weights / STRIPE; ++s) {
        __m256i c[4], d[4];
        for (int h = 0; h < 2; ++h) take<F::run>(nibbles<F>(src, 4 * s + 2 * h), nibbles<F>(src, 4 * s + 2 * h + 1), c[2 * h], c[2 * h + 1]);
        for (int k = 0; k < 4; ++k) d[k] = signed_dot4(_mm256_shuffle_epi8(lut, c[k]), load(reinterpret_cast<const uint8_t*>(x) + GROUP * k));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 4 * s), four_sums(d));
    }
}

template <class F, Mode M>
void plane_dots(const Planes& p, size_t weights, const int8_t* x, int32_t* out) {
    const __m256i lut = table<F, M>(p.level);
    for (size_t s = 0; s < weights / STRIPE; ++s) {
        const __m256i a = load(p.a + STRIPE_BYTES * s), b = M == Mode::A ? _mm256_setzero_si256() : load(p.b + STRIPE_BYTES * s);
        const __m256i c[4] = {code<0>(a, b), code<1>(a, b), code<2>(a, b), code<3>(a, b)};
        __m256i d[4];
        for (int k = 0; k < 4; ++k) d[k] = signed_dot4(_mm256_shuffle_epi8(lut, c[k]), load(reinterpret_cast<const uint8_t*>(x) + GROUP * k));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 4 * s), four_sums(d));
    }
}

inline float quantize(const float* x, size_t n, int8_t* q) {
    float top = 0;
    for (size_t i = 0; i < n; ++i) top = std::fmax(top, std::fabs(x[i]));
    const float back = top > 0 ? 127 / top : 0;
    for (size_t i = 0; i < n; ++i) q[i] = int8_t(std::lrint(x[i] * back));
    return top / 127;
}

template <class F>
inline void fill_start(const int8_t* x, int tokens, size_t cols, size_t stride, int32_t* start, float* sums) {
    const __m256i one = _mm256_set1_epi8(1), scale = _mm256_set1_epi32(-F::bias);
    for (size_t t = 0; t < size_t(tokens); ++t)
        for (size_t g = 0; g < cols / GROUP; ++g) {
            const __m256i fours = _mm256_madd_epi16(_mm256_maddubs_epi16(one, load(reinterpret_cast<const uint8_t*>(x) + t * stride + GROUP * g)), _mm256_set1_epi16(1));
            store(reinterpret_cast<uint8_t*>(start + t * cols / 4 + 8 * g), _mm256_mullo_epi32(fours, scale));
            if constexpr (F::shifted) {
                const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(fours), _mm256_extracti128_si256(fours, 1)), q = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
                sums[t * cols / GROUP + g] = float(_mm_cvtsi128_si32(_mm_add_epi32(q, _mm_shuffle_epi32(q, 0xb1))));
            }
        }
}

template <class F>
struct InputRef {
    const int8_t* x;
    const float* gain;
    const int32_t* start;
    const float* sums;
    int tokens;
    size_t cols, stride;
};

template <class F>
struct Input {
    Input(const int8_t* x, int tokens, size_t cols, size_t stride, const float* gain) : x(x), gain(gain), tokens(tokens), cols(cols), stride(stride), start(size_t(tokens) * cols / 4), sums(F::shifted ? size_t(tokens) * cols / GROUP : 0) {
        fill_start<F>(x, tokens, cols, stride, start.data(), sums.data());
    }

    const int8_t* x;
    const float* gain;
    int tokens;
    size_t cols, stride;
    std::vector<int32_t> start;
    std::vector<float> sums;
};

template <class F, Mode M>
struct Lookup {
    explicit Lookup(const int8_t level[4]) {
        alignas(16) uint8_t t[2][16];
        for (int c = 0; c < 16; ++c) {
            t[0][c] = uint8_t(F::bias + (M == Mode::A ? level[c % 4] : F::book[c]));
            t[1][c] = uint8_t(F::bias + (M == Mode::A ? level[c / 4] : F::book[c]));
        }
        for (int i = 0; i < 2; ++i) lut[i] = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(t[i])));
    }

    void weights(const uint8_t* a, const uint8_t* b, __m256i w[4]) const {
        const __m256i low = _mm256_set1_epi8(15), va = load(a);
        if constexpr (M == Mode::A) {
            const __m256i n0 = _mm256_and_si256(va, low), n1 = _mm256_and_si256(_mm256_srli_epi16(va, 4), low);
            for (int i = 0; i < 2; ++i) w[i] = _mm256_shuffle_epi8(lut[i], n0), w[2 + i] = _mm256_shuffle_epi8(lut[i], n1);
        } else {
            const __m256i vb = load(b), high = _mm256_set1_epi8(char(0xCC)), rest = _mm256_set1_epi8(0x33);
            const __m256i even = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(va, 2), high), _mm256_and_si256(vb, rest));
            const __m256i odd = _mm256_or_si256(_mm256_and_si256(va, high), _mm256_and_si256(_mm256_srli_epi16(vb, 2), rest));
            w[0] = _mm256_shuffle_epi8(lut[0], _mm256_and_si256(even, low));
            w[1] = _mm256_shuffle_epi8(lut[0], _mm256_and_si256(odd, low));
            w[2] = _mm256_shuffle_epi8(lut[0], _mm256_and_si256(_mm256_srli_epi16(even, 4), low));
            w[3] = _mm256_shuffle_epi8(lut[0], _mm256_and_si256(_mm256_srli_epi16(odd, 4), low));
        }
    }

    __m256i lut[2];
};

template <class F, Mode M, int T>
void one_row_ref(const Planes& p, const Lookup<F, M>& look, const InputRef<F>& in, int t0, size_t row, size_t next_row, float* y, size_t y_stride) {
    const size_t stripes = in.cols / STRIPE, first = row * stripes, next_first = next_row * stripes;
    const int8_t* x = in.x + size_t(t0) * in.stride;
    const int32_t* start = in.start + size_t(t0) * in.cols / 4;
    __m256 acc[T][2];
    __m128 fix[T];
    for (int t = 0; t < T; ++t) {
        fix[t] = _mm_setzero_ps();
        for (__m256& v : acc[t]) v = _mm256_setzero_ps();
    }
    for (size_t s = 0; s < stripes; ++s) {
        if ((s & 1u) == 0u) {
            _mm_prefetch(reinterpret_cast<const char*>(p.a + STRIPE_BYTES * (next_first + s)), _MM_HINT_T0);
            if constexpr (M != Mode::A) _mm_prefetch(reinterpret_cast<const char*>(p.b + STRIPE_BYTES * (next_first + s)), _MM_HINT_T0);
        }
        __m256i w[4];
        look.weights(p.a + STRIPE_BYTES * (first + s), p.b + STRIPE_BYTES * (first + s), w);
        alignas(16) float scale[4];
        _mm_store_ps(scale, F::scale(p.aux, first + s));
        for (int k = 0; k < 4; ++k) {
            const __m256 by = _mm256_broadcast_ss(scale + k);
            const size_t at = STRIPE * s + GROUP * size_t(k);
            for (int t = 0; t < T; ++t) {
                const __m256i d = dot4(load(reinterpret_cast<const uint8_t*>(start + size_t(t) * in.cols / 4 + at / 4)), w[k], load(reinterpret_cast<const uint8_t*>(x + size_t(t) * in.stride + at)));
                acc[t][k % 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), by, acc[t][k % 2]);
            }
        }
        if constexpr (F::shifted) {
            const __m128 shift = F::shift(p.aux, first + s);
            for (int t = 0; t < T; ++t) fix[t] = _mm_fmadd_ps(_mm_loadu_ps(in.sums + size_t(t0 + t) * in.cols / GROUP + 4 * s), shift, fix[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        const __m256 both = _mm256_add_ps(acc[t][0], acc[t][1]);
        const __m128 q = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(both), _mm256_extractf128_ps(both, 1)), fix[t]), h = _mm_add_ps(q, _mm_movehl_ps(q, q));
        y[size_t(t0 + t) * y_stride + row] = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h))) * (in.gain[t0 + t] / F::unit);
    }
}

template <class F, Mode M>
void gemv_ref(const Planes& p, const InputRef<F>& in, const uint32_t* rows, size_t first, size_t last, float* y, size_t y_stride) {
    const Lookup<F, M> look(p.level);
    const auto batch = [&]<int T>(int t0) {
        for (size_t i = first; i < last; ++i) {
            const size_t r = rows ? rows[i] : i;
            const size_t nr = i + 2 < last ? (rows ? rows[i + 2] : i + 2) : r;
            one_row_ref<F, M, T>(p, look, in, t0, r, nr, y, y_stride);
        }
    };
    int t = 0;
    for (; t + 4 <= in.tokens; t += 4) batch.template operator()<4>(t);
    if (in.tokens - t == 3) batch.template operator()<3>(t);
    if (in.tokens - t == 2) batch.template operator()<2>(t);
    if (in.tokens - t == 1) batch.template operator()<1>(t);
}

template <class F, Mode M, int T>
void one_row(const Planes& p, const Lookup<F, M>& look, const Input<F>& in, int t0, size_t row, float* y, size_t y_stride) {
    const InputRef<F> ref{in.x, in.gain, in.start.data(), in.sums.data(), in.tokens, in.cols, in.stride};
    one_row_ref<F, M, T>(p, look, ref, t0, row, row, y, y_stride);
}

template <class F, Mode M>
void gemv(const Planes& p, const Input<F>& in, const uint32_t* rows, size_t first, size_t last, float* y, size_t y_stride) {
    const InputRef<F> ref{in.x, in.gain, in.start.data(), in.sums.data(), in.tokens, in.cols, in.stride};
    gemv_ref<F, M>(p, ref, rows, first, last, y, y_stride);
}

inline void want_both(const float* weight, size_t n, float cut, uint8_t* both) {
    float top = 0;
    for (size_t i = 0; i < n; ++i) top = std::fmax(top, weight[i]);
    for (size_t i = 0; i < n; ++i) both[i] = weight[i] >= cut * top;
}

constexpr char MAGIC[8] = "FORGE22";

struct Head {
    char magic[8];
    uint64_t experts, parts, a_stride, b_stride, levels_at, a_at, b_at, note_bytes;
};

}
