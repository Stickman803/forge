#pragma once
#if !defined(__HIP_DEVICE_COMPILE__)
#include "../../../core/cpu/crew.hpp"
#include "../../../mem/bitplane.hpp"
#include "../../../mem/expert_pool.hpp"
#endif
#include "mistral_shape.hpp"

#include <fcntl.h>
#include <intrin.h>
#include <io.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

namespace forge::mistral {

struct PlaneView {
    const uint8_t* a = nullptr;
    const uint8_t* b = nullptr;
    bool has_b = false;
};

struct CpuPoolStats {
    uint64_t cold_experts = 0;
    uint64_t cold_pairs = 0;
    uint64_t ram_hits = 0;
    uint64_t ssd_reads = 0;
    uint64_t both_plane_evals = 0;
    uint64_t a_only_evals = 0;
};

inline float cpu_act_scale(float amax) {
    return std::fmax(amax / 127.0f, 5.9604645e-8f);
}

inline float cpu_sqrelu(float v, float clamp) {
    if (v <= 0.f) return 0.f;
    const float t = clamp > 0.f ? clamp * std::tanh(v / clamp) : v;
    return t * t;
}

class ThreadPool {
public:
    explicit ThreadPool(int threads, [[maybe_unused]] int leave = 0) : n_(std::max(1, threads)) {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (n_ > 1) {
            crew_ = std::make_unique<forge::cpu::Crew>(n_, std::chrono::milliseconds(8), leave);
            n_ = crew_->size();
        }
#endif
    }

    int size() const { return n_; }
    uint64_t lead() const {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (crew_) return crew_->seat(0);
#endif
        return 0;
    }

    template <class Fn>
    void run(int tasks, Fn&& fn) {
        run_on(tasks, [&](int, int t) { fn(t); });
    }

    template <class Fn>
    void run_on(int tasks, Fn&& fn) {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (crew_ && tasks > 1) return crew_->run(tasks, fn);
#endif
        for (int t = 0; t < tasks; ++t) fn(0, t);
    }

private:
    int n_;
#if !defined(__HIP_DEVICE_COMPILE__)
    std::unique_ptr<forge::cpu::Crew> crew_;
#endif
};

template <class S>
class CpuColdExpertPool {
public:
    static constexpr size_t kDim = S::DIM;
    static constexpr size_t kHid = S::HID;
    static constexpr size_t kUpCodes = S::UP_CODES;
    static constexpr size_t kDownCodes = S::DOWN_CODES;
    static constexpr size_t kUpAux = S::UP_AUX;
    static constexpr size_t kDownAux = S::pad(S::UP_AUX);
    static constexpr size_t kDownAuxBytes = S::DOWN_AUX;
    static constexpr size_t kAuxAt = S::AUX_AT;
    static constexpr size_t kDownAuxAt = kAuxAt + kDownAux;
    static constexpr size_t kLevelsAt = S::LEVELS_AT;
    static constexpr size_t kABytes = S::A_BYTES;
    static constexpr size_t kBBytes = S::B_BYTES;
    static constexpr size_t kASlot = (kABytes + 4095u) & ~size_t(4095u);
    static constexpr size_t kBSlot = (kBBytes + 4095u) & ~size_t(4095u);
    static constexpr int kBatchTokens = 16;
    static constexpr size_t kColRowBytes = kDim / 4u;
    static constexpr size_t kColGroups = kHid / 32u;
    static constexpr size_t kColSlabs32 = kDim / 32u;
    static constexpr size_t kColFlagA = kLevelsAt + 8u;
    static constexpr size_t kColFlagB = kLevelsAt + 12u;
    static constexpr size_t kColBadExp = kLevelsAt + 16u;
    static constexpr uint32_t kColMagicA = 0x414C4F43u;
    static constexpr uint32_t kColMagicB = 0x424C4F43u;

    CpuColdExpertPool(int experts, int threads, int ram_slots_a = 0, int ram_slots_b = 0,
                      const std::string& path_a = "", const std::string& path_b = "", int leave = 0)
        : experts_(experts), path_a_(path_a), path_b_(path_b), pool_threads_(threads, leave) {
        if (!path_a.empty()) {
            if (_sopen_s(&fd_a_, path_a.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0))
                throw std::runtime_error("cannot open experts plane A: " + path_a);
            size_a_ = _filelengthi64(fd_a_);
        }
        if (!path_b.empty()) {
            if (_sopen_s(&fd_b_, path_b.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0))
                throw std::runtime_error("cannot open experts plane B: " + path_b);
            size_b_ = _filelengthi64(fd_b_);
        }
        if (ram_slots_a > 0) {
            arena_a_ = std::make_unique<forge::Arena>(kASlot, ram_slots_a);
            std::vector<int> slots(ram_slots_a);
            for (int i = 0; i < ram_slots_a; ++i) slots[i] = i;
            arena_a_->open(slots);
            slot_a_col_.assign((size_t) ram_slots_a, 0);
        }
        if (ram_slots_b > 0) {
            arena_b_ = std::make_unique<forge::Arena>(kBSlot, ram_slots_b);
            std::vector<int> slots(ram_slots_b);
            for (int i = 0; i < ram_slots_b; ++i) slots[i] = i;
            arena_b_->open(slots);
            slot_b_col_.assign((size_t) ram_slots_b, 0);
        }
        if (fd_a_ >= 0 && (size_t) size_a_ >= kABytes) {
            uint8_t hdr[8] = {};
            if (_lseeki64(fd_a_, (int64_t) kColFlagA, SEEK_SET) >= 0 && _read(fd_a_, hdr, 8) == 8) {
                uint32_t mb = 0;
                std::memcpy(&mb, hdr + 4, 4);
                disk_col_b_ = (mb == kColMagicB);
            }
        }
        scratch_a_.resize(kASlot);
        scratch_b_.resize(kBSlot);
        transpose_scratch_.resize(kDownCodes);
    }

    ~CpuColdExpertPool() {
        for (auto& ws : worker_slots_) {
            if (ws.fd_a >= 0) _close(ws.fd_a);
            if (ws.fd_b >= 0) _close(ws.fd_b);
        }
        if (fd_a_ >= 0) _close(fd_a_);
        if (fd_b_ >= 0) _close(fd_b_);
    }

    uint64_t lead() const { return pool_threads_.lead(); }

    static bool has_avxvnni() {
        int r[4] = {};
        __cpuidex(r, 7, 1);
        return (r[0] & (1 << 4)) != 0;
    }

    void bind_expert_pool(forge::ExpertPool* ep, int layer_offset = 0) {
        ep_ = ep;
        layer_offset_ = layer_offset;
    }

    void bind_source(std::function<PlaneView(int64_t)> source) { source_ = std::move(source); }

    void register_direct(int e, const uint8_t* a, const uint8_t* b, bool has_b = true) {
        if ((int) direct_.size() < experts_) direct_.resize(experts_);
        direct_[e] = {a, b, has_b};
    }

    void register_direct_col(int e, uint8_t* a, uint8_t* b, bool has_b = true) {
#if !defined(__HIP_DEVICE_COMPILE__)
        transpose_down_inplace(a, has_b ? b : nullptr, &transpose_scratch_);
#endif
        register_direct(e, a, b, has_b);
    }

    void transpose_direct_range(uint8_t* base_a, uint8_t* base_b, int count, bool has_b = true, size_t stride_a = kABytes, size_t stride_b = kBBytes) {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (count <= 0 || !base_a) return;
        std::vector<std::vector<uint8_t>> sc((size_t) pool_threads_.size());
        for (auto& v : sc) v.resize(kDownCodes);
        pool_threads_.run_on(count, [&](int who, int idx) {
            uint8_t* pa = base_a + (size_t) idx * stride_a;
            uint8_t* pb = (has_b && base_b) ? (base_b + (size_t) idx * stride_b) : nullptr;
            transpose_down_inplace(pa, pb, &sc[(size_t) who]);
        });
#else
        (void) base_a;
        (void) base_b;
        (void) count;
        (void) has_b;
        (void) stride_a;
        (void) stride_b;
#endif
    }

    void load_into_arena(int slot_a, int slot_b, int global_e) {
        if (arena_a_ && slot_a >= 0) {
            uint8_t* dst = arena_a_->at(slot_a);
            read_exact(fd_a_, size_a_, (int64_t) global_e * kABytes, dst, kABytes, "A");
#if !defined(__HIP_DEVICE_COMPILE__)
            transpose_down_a_inplace(dst, &transpose_scratch_);
            slot_a_col_[(size_t) slot_a] = is_col_a(dst) ? 1u : 0u;
#endif
        }
        if (arena_b_ && slot_b >= 0) {
            uint8_t* dst = arena_b_->at(slot_b);
            read_exact(fd_b_, size_b_, (int64_t) global_e * kBBytes, dst, kBBytes, "B");
#if !defined(__HIP_DEVICE_COMPILE__)
            if (!disk_col_b_) transpose_down_codes_inplace(dst + kUpCodes, &transpose_scratch_);
            slot_b_col_[(size_t) slot_b] = kCanColDown;
#endif
        }
    }

#if !defined(__HIP_DEVICE_COMPILE__)
    static inline __m256 tanh_positive(__m256 x) {
#if defined(__clang__) && defined(_MSC_VER) && !defined(_DLL) && !defined(__FAST_MATH__)
#pragma clang fp contract(off)
        const __m256 one = _mm256_set1_ps(1.f);
        const __m256 y = _mm256_min_ps(x, one);
        const __m256 upper = _mm256_cmp_ps(y, _mm256_set1_ps(0.9f), _CMP_GE_OQ);
        auto coef = [upper](float lo, float hi) {
            return _mm256_blendv_ps(_mm256_set1_ps(lo), _mm256_set1_ps(hi), upper);
        };
        const __m256 z = _mm256_mul_ps(y, y);
        const __m256 a = coef(0x1.9a56fap-15f, 0x1.4113bp-15f);
        const __m256 b = coef(0x1.7f793cp-10f, 0x1.431cp-10f);
        const __m256 c = coef(0x1.20b1cp-2f, 0x1.ecf362p-3f);
        const __m256 d = coef(0x1.5eed38p-2f, 0x1.2b8cbep-2f);
        const __m256 e = coef(0x1.b10aap-1f, 0x1.71b6cp-1f);
        const __m256 p = _mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(z, a), b), z), c);
        const __m256 q = _mm256_add_ps(_mm256_mul_ps(z, d), e);
        const __m256 r = _mm256_add_ps(y, _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(z, y), p), q));
        const __m256 large = _mm256_cmp_ps(x, one, _CMP_NLE_UQ);
        if (!_mm256_movemask_ps(large)) return r;
        const __m256 sat = _mm256_cmp_ps(x, _mm256_set1_ps(10.f), _CMP_GT_OQ);
        const __m256 result = _mm256_blendv_ps(r, one, sat);
        unsigned slow = (unsigned) _mm256_movemask_ps(_mm256_andnot_ps(sat, large));
        if (!slow) return result;
        alignas(32) float in[8], out[8];
        _mm256_store_ps(in, x);
        _mm256_store_ps(out, result);
        while (slow) {
            const int i = __builtin_ctz(slow);
            out[i] = std::tanh(in[i]);
            slow &= slow - 1;
        }
        return _mm256_load_ps(out);
#else
        alignas(32) float v[8];
        _mm256_store_ps(v, x);
        for (float& f : v) f = std::tanh(f);
        return _mm256_load_ps(v);
#endif
    }

    static inline void activate(float* x, size_t n, float clamp) {
        size_t i = 0;
        if (std::isfinite(clamp)) {
            const __m256 cap = _mm256_set1_ps(clamp);
            for (; i + 8 <= n; i += 8) {
                const __m256 v = _mm256_loadu_ps(x + i);
                __m256 y = _mm256_and_ps(v, _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_NLE_UQ));
                if (clamp > 0.f) y = _mm256_mul_ps(cap, tanh_positive(_mm256_div_ps(y, cap)));
                _mm256_storeu_ps(x + i, _mm256_mul_ps(y, y));
            }
        }
        for (; i < n; ++i) x[i] = cpu_sqrelu(x[i], clamp);
    }

    static void quantize_input(const float* x, size_t n, int8_t* q, float* scale, uint32_t* masks = nullptr) {
        const __m256 sign = _mm256_set1_ps(-0.f);
        __m256 vmax = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            vmax = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)), vmax);
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        float top = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        for (; i < n; ++i) top = std::fmax(top, std::fabs(x[i]));
        const float sc = cpu_act_scale(top);
        const float inv = 1.f / sc;
        const __m256 mult = _mm256_set1_ps(inv);
        const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        auto cvt = [mult](const float* p) {
            const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(p), mult);
            return _mm256_cvtps_epi32(_mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q)));
        };
        for (i = 0; i + 32 <= n; i += 32) {
            const __m256i lo = _mm256_packs_epi32(cvt(x + i), cvt(x + i + 8));
            const __m256i hi = _mm256_packs_epi32(cvt(x + i + 16), cvt(x + i + 24));
            const __m256i packed = _mm256_packs_epi16(lo, hi);
            const __m256i bytes = _mm256_permutevar8x32_epi32(packed, order);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + i), bytes);
            if (masks) masks[i / 32] |= ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, _mm256_setzero_si256()));
        }
        for (; i < n; ++i) {
            q[i] = (int8_t) std::lrint(x[i] * inv);
            if (masks && q[i]) masks[i / 32] |= 1u << (i % 32);
        }
        *scale = sc;
    }

    static constexpr bool kCanColDown = (kDim % 64u == 0u) && (kHid % 256u == 0u) && kColGroups <= 256u;

    static inline void prefetch_t0(const void* p) {
#if defined(__clang__) || defined(__GNUC__)
        __builtin_prefetch(p, 0, 3);
#else
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#endif
    }

    static bool is_col_a(const uint8_t* pa) {
        if constexpr (!kCanColDown) return false;
        if (!pa) return false;
        uint32_t m = 0;
        std::memcpy(&m, pa + kColFlagA, 4);
        return m == kColMagicA;
    }

    static bool is_col_b(const uint8_t* pa, const uint8_t* pb) {
        if constexpr (!kCanColDown) return false;
        if (!pa || !pb) return false;
        uint32_t m = 0;
        std::memcpy(&m, pa + kColFlagB, 4);
        return m == kColMagicB;
    }

    static bool col_bad_exp(const uint8_t* pa) {
        return pa && pa[kColBadExp] != 0;
    }

    static void pack_tile8x32_to_col(const uint8_t tile[8][32], uint8_t* dst, size_t col_base, size_t slab_off) {
        for (size_t b = 0; b < 32u; b += 8u) {
            const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[0][b]));
            const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[1][b]));
            const __m128i r2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[2][b]));
            const __m128i r3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[3][b]));
            const __m128i r4 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[4][b]));
            const __m128i r5 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[5][b]));
            const __m128i r6 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[6][b]));
            const __m128i r7 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tile[7][b]));
            const __m128i r01 = _mm_unpacklo_epi8(r0, r1);
            const __m128i r23 = _mm_unpacklo_epi8(r2, r3);
            const __m128i r45 = _mm_unpacklo_epi8(r4, r5);
            const __m128i r67 = _mm_unpacklo_epi8(r6, r7);
            const __m128i q0 = _mm_unpacklo_epi16(r01, r23);
            const __m128i q1 = _mm_unpackhi_epi16(r01, r23);
            const __m128i q2 = _mm_unpacklo_epi16(r45, r67);
            const __m128i q3 = _mm_unpackhi_epi16(r45, r67);
            const __m128i c01 = _mm_unpacklo_epi32(q0, q2);
            const __m128i c23 = _mm_unpackhi_epi32(q0, q2);
            const __m128i c45 = _mm_unpacklo_epi32(q1, q3);
            const __m128i c67 = _mm_unpackhi_epi32(q1, q3);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (col_base + b + 0u) * kColRowBytes + slab_off), c01);
            _mm_storeh_pd(reinterpret_cast<double*>(dst + (col_base + b + 1u) * kColRowBytes + slab_off), _mm_castsi128_pd(c01));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (col_base + b + 2u) * kColRowBytes + slab_off), c23);
            _mm_storeh_pd(reinterpret_cast<double*>(dst + (col_base + b + 3u) * kColRowBytes + slab_off), _mm_castsi128_pd(c23));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (col_base + b + 4u) * kColRowBytes + slab_off), c45);
            _mm_storeh_pd(reinterpret_cast<double*>(dst + (col_base + b + 5u) * kColRowBytes + slab_off), _mm_castsi128_pd(c45));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (col_base + b + 6u) * kColRowBytes + slab_off), c67);
            _mm_storeh_pd(reinterpret_cast<double*>(dst + (col_base + b + 7u) * kColRowBytes + slab_off), _mm_castsi128_pd(c67));
        }
    }

    static void unpack_col_to_tile8x32(const uint8_t* src, size_t col_base, size_t slab_off, uint8_t tile[8][32]) {
        for (size_t b = 0; b < 32u; b += 8u) {
            const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 0u) * kColRowBytes + slab_off));
            const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 1u) * kColRowBytes + slab_off));
            const __m128i r2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 2u) * kColRowBytes + slab_off));
            const __m128i r3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 3u) * kColRowBytes + slab_off));
            const __m128i r4 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 4u) * kColRowBytes + slab_off));
            const __m128i r5 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 5u) * kColRowBytes + slab_off));
            const __m128i r6 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 6u) * kColRowBytes + slab_off));
            const __m128i r7 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (col_base + b + 7u) * kColRowBytes + slab_off));
            const __m128i r01 = _mm_unpacklo_epi8(r0, r1);
            const __m128i r23 = _mm_unpacklo_epi8(r2, r3);
            const __m128i r45 = _mm_unpacklo_epi8(r4, r5);
            const __m128i r67 = _mm_unpacklo_epi8(r6, r7);
            const __m128i q0 = _mm_unpacklo_epi16(r01, r23);
            const __m128i q1 = _mm_unpackhi_epi16(r01, r23);
            const __m128i q2 = _mm_unpacklo_epi16(r45, r67);
            const __m128i q3 = _mm_unpackhi_epi16(r45, r67);
            const __m128i c01 = _mm_unpacklo_epi32(q0, q2);
            const __m128i c23 = _mm_unpackhi_epi32(q0, q2);
            const __m128i c45 = _mm_unpacklo_epi32(q1, q3);
            const __m128i c67 = _mm_unpackhi_epi32(q1, q3);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(&tile[0][b]), c01);
            _mm_storeh_pd(reinterpret_cast<double*>(&tile[1][b]), _mm_castsi128_pd(c01));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(&tile[2][b]), c23);
            _mm_storeh_pd(reinterpret_cast<double*>(&tile[3][b]), _mm_castsi128_pd(c23));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(&tile[4][b]), c45);
            _mm_storeh_pd(reinterpret_cast<double*>(&tile[5][b]), _mm_castsi128_pd(c45));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(&tile[6][b]), c67);
            _mm_storeh_pd(reinterpret_cast<double*>(&tile[7][b]), _mm_castsi128_pd(c67));
        }
    }

    static void transpose_down_codes_row_to_col(const uint8_t* src, uint8_t* dst) {
        if constexpr (!kCanColDown) return;
        constexpr size_t row_stride = kHid / 4u;
        constexpr size_t stripes = kHid / 128u;
        const __m256i m03 = _mm256_set1_epi8(3);
        uint8_t tile[4][8][32];
        for (size_t slab = 0; slab < kColSlabs32; ++slab) {
            const size_t slab_off = slab * 8u;
            for (size_t s = 0; s < stripes; ++s) {
                for (size_t lane = 0; lane < 8u; ++lane) {
                    const size_t off0 = (slab * 32u + lane) * row_stride + s * 32u;
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off0));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off0 + 8u * row_stride));
                    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off0 + 16u * row_stride));
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off0 + 24u * row_stride));
                    const __m256i p0 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(v0, m03), _mm256_slli_epi16(_mm256_and_si256(v1, m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(v2, m03), 4), _mm256_slli_epi16(_mm256_and_si256(v3, m03), 6)));
                    const __m256i p1 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v0, 2), m03), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v1, 2), m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v2, 2), m03), 4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v3, 2), m03), 6)));
                    const __m256i p2 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v0, 4), m03), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v1, 4), m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v2, 4), m03), 4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v3, 4), m03), 6)));
                    const __m256i p3 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v0, 6), m03), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v1, 6), m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v2, 6), m03), 4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v3, 6), m03), 6)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&tile[0][lane][0]), p0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&tile[1][lane][0]), p1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&tile[2][lane][0]), p2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&tile[3][lane][0]), p3);
                }
                for (size_t k = 0; k < 4u; ++k) {
                    pack_tile8x32_to_col(tile[k], dst, s * 128u + k * 32u, slab_off);
                }
            }
        }
    }

    struct Gate {
        const std::atomic<int>* shut = nullptr;
        void operator()() const {
            for (int v; shut && (v = shut->load(std::memory_order_relaxed)) != 0;) {
                if (v > 1) shut->wait(v);
                else _mm_pause();
            }
        }
    };

    static void copy_past(Gate gate, uint8_t* dst, const uint8_t* src, size_t bytes) {
        constexpr size_t piece = 16384u;
        for (size_t at = 0; at < bytes; at += piece) {
            gate();
            std::memcpy(dst + at, src + at, std::min(piece, bytes - at));
        }
    }

    static void transpose_down_codes_col_to_row(const uint8_t* src, uint8_t* dst, Gate gate = {}) {
        if constexpr (!kCanColDown) return;
        constexpr size_t row_stride = kHid / 4u;
        constexpr size_t stripes = kHid / 128u;
        const __m256i m03 = _mm256_set1_epi8(3);
        uint8_t tile[4][8][32];
        for (size_t slab = 0; slab < kColSlabs32; ++slab) {
            const size_t slab_off = slab * 8u;
            for (size_t s = 0; s < stripes; ++s) {
                if ((s & 7u) == 0u) gate();
                for (size_t k = 0; k < 4u; ++k) {
                    unpack_col_to_tile8x32(src, s * 128u + k * 32u, slab_off, tile[k]);
                }
                for (size_t lane = 0; lane < 8u; ++lane) {
                    const __m256i t0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&tile[0][lane][0]));
                    const __m256i t1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&tile[1][lane][0]));
                    const __m256i t2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&tile[2][lane][0]));
                    const __m256i t3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&tile[3][lane][0]));
                    const __m256i v0 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(t0, m03), _mm256_slli_epi16(_mm256_and_si256(t1, m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(t2, m03), 4), _mm256_slli_epi16(_mm256_and_si256(t3, m03), 6)));
                    const __m256i v1 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(t0, 2), m03), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t1, 2), m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t2, 2), m03), 4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t3, 2), m03), 6)));
                    const __m256i v2 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(t0, 4), m03), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t1, 4), m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t2, 4), m03), 4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t3, 4), m03), 6)));
                    const __m256i v3 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(t0, 6), m03), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t1, 6), m03), 2)),
                        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t2, 6), m03), 4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(t3, 6), m03), 6)));
                    const size_t off0 = (slab * 32u + lane) * row_stride + s * 32u;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off0), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off0 + 8u * row_stride), v1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off0 + 16u * row_stride), v2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off0 + 24u * row_stride), v3);
                }
            }
        }
    }

    static bool on_lines(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; }

    static __m256i weave(__m256i v0, __m256i v1, __m256i v2, __m256i v3, int shift) {
        const __m256i low = _mm256_set1_epi8(3);
        const auto two = [&](__m256i v) { return _mm256_and_si256(_mm256_srli_epi16(v, shift), low); };
        return _mm256_or_si256(_mm256_or_si256(two(v0), _mm256_slli_epi16(two(v1), 2)), _mm256_or_si256(_mm256_slli_epi16(two(v2), 4), _mm256_slli_epi16(two(v3), 6)));
    }

    static void stream(uint8_t* dst, const uint8_t* src, size_t bytes, Gate gate = {}) {
        if (!on_lines(dst) || (bytes & 63u) != 0u) return copy_past(gate, dst, src, bytes);
        for (size_t i = 0; i < bytes; i += 64u) {
            if ((i & 16383u) == 0u) gate();
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)));
        }
    }

    static void stream_codes_row_to_col(const uint8_t* src, uint8_t* dst, Gate gate = {}) {
        if constexpr (!kCanColDown) return;
        if (!on_lines(dst)) return transpose_down_codes_row_to_col(src, dst);
        constexpr size_t row_stride = kHid / 4u, wide = 256u * kColRowBytes;
        alignas(64) uint8_t out[wide];
        uint8_t tile[2][4][8][32];
        for (size_t s = 0; s < kHid / 128u; s += 2u) {
            for (size_t slab = 0; slab < kColSlabs32; ++slab) {
                if ((slab & 7u) == 0u) gate();
                for (size_t lane = 0; lane < 8u; ++lane) {
                    for (size_t h = 0; h < 2u; ++h) {
                        const uint8_t* p = src + (slab * 32u + lane) * row_stride + (s + h) * 32u;
                        const auto row = [&](size_t r) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + r * 8u * row_stride)); };
                        const __m256i v0 = row(0), v1 = row(1), v2 = row(2), v3 = row(3);
                        for (int k = 0; k < 4; ++k) _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile[h][k][lane]), weave(v0, v1, v2, v3, 2 * k));
                    }
                }
                for (size_t h = 0; h < 2u; ++h)
                    for (size_t k = 0; k < 4u; ++k) pack_tile8x32_to_col(tile[h][k], out, h * 128u + k * 32u, slab * 8u);
            }
            stream(dst + s * 128u * kColRowBytes, out, wide, gate);
        }
    }

    static uint8_t transpose_down_aux_row_to_col(const uint8_t* src, uint8_t* dst) {
        if constexpr (!kCanColDown) return 0;
        const __m256i bad_v = _mm256_set1_epi8((char) 255);
        __m256i any_bad = _mm256_setzero_si256();
        for (size_t i = 0; i < kDownAuxBytes; i += 32u) {
            any_bad = _mm256_or_si256(any_bad, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), bad_v));
        }
        for (size_t r0 = 0; r0 < kDim; r0 += 8u) {
            for (size_t g0 = 0; g0 < kColGroups; g0 += 8u) {
                const __m128i v0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 0u) * kColGroups + g0));
                const __m128i v1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 1u) * kColGroups + g0));
                const __m128i v2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 2u) * kColGroups + g0));
                const __m128i v3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 3u) * kColGroups + g0));
                const __m128i v4 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 4u) * kColGroups + g0));
                const __m128i v5 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 5u) * kColGroups + g0));
                const __m128i v6 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 6u) * kColGroups + g0));
                const __m128i v7 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (r0 + 7u) * kColGroups + g0));
                const __m128i r01 = _mm_unpacklo_epi8(v0, v1);
                const __m128i r23 = _mm_unpacklo_epi8(v2, v3);
                const __m128i r45 = _mm_unpacklo_epi8(v4, v5);
                const __m128i r67 = _mm_unpacklo_epi8(v6, v7);
                const __m128i q0 = _mm_unpacklo_epi16(r01, r23);
                const __m128i q1 = _mm_unpackhi_epi16(r01, r23);
                const __m128i q2 = _mm_unpacklo_epi16(r45, r67);
                const __m128i q3 = _mm_unpackhi_epi16(r45, r67);
                const __m128i c01 = _mm_unpacklo_epi32(q0, q2);
                const __m128i c23 = _mm_unpackhi_epi32(q0, q2);
                const __m128i c45 = _mm_unpacklo_epi32(q1, q3);
                const __m128i c67 = _mm_unpackhi_epi32(q1, q3);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (g0 + 0u) * kDim + r0), c01);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (g0 + 1u) * kDim + r0), _mm_castsi128_pd(c01));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (g0 + 2u) * kDim + r0), c23);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (g0 + 3u) * kDim + r0), _mm_castsi128_pd(c23));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (g0 + 4u) * kDim + r0), c45);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (g0 + 5u) * kDim + r0), _mm_castsi128_pd(c45));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (g0 + 6u) * kDim + r0), c67);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (g0 + 7u) * kDim + r0), _mm_castsi128_pd(c67));
            }
        }
        return _mm256_movemask_epi8(any_bad) != 0 ? 1u : 0u;
    }

    static void transpose_down_aux_col_to_row(const uint8_t* src, uint8_t* dst) {
        if constexpr (!kCanColDown) return;
        for (size_t g0 = 0; g0 < kColGroups; g0 += 8u) {
            for (size_t r0 = 0; r0 < kDim; r0 += 8u) {
                const __m128i v0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 0u) * kDim + r0));
                const __m128i v1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 1u) * kDim + r0));
                const __m128i v2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 2u) * kDim + r0));
                const __m128i v3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 3u) * kDim + r0));
                const __m128i v4 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 4u) * kDim + r0));
                const __m128i v5 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 5u) * kDim + r0));
                const __m128i v6 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 6u) * kDim + r0));
                const __m128i v7 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (g0 + 7u) * kDim + r0));
                const __m128i r01 = _mm_unpacklo_epi8(v0, v1);
                const __m128i r23 = _mm_unpacklo_epi8(v2, v3);
                const __m128i r45 = _mm_unpacklo_epi8(v4, v5);
                const __m128i r67 = _mm_unpacklo_epi8(v6, v7);
                const __m128i q0 = _mm_unpacklo_epi16(r01, r23);
                const __m128i q1 = _mm_unpackhi_epi16(r01, r23);
                const __m128i q2 = _mm_unpacklo_epi16(r45, r67);
                const __m128i q3 = _mm_unpackhi_epi16(r45, r67);
                const __m128i c01 = _mm_unpacklo_epi32(q0, q2);
                const __m128i c23 = _mm_unpackhi_epi32(q0, q2);
                const __m128i c45 = _mm_unpacklo_epi32(q1, q3);
                const __m128i c67 = _mm_unpackhi_epi32(q1, q3);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (r0 + 0u) * kColGroups + g0), c01);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (r0 + 1u) * kColGroups + g0), _mm_castsi128_pd(c01));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (r0 + 2u) * kColGroups + g0), c23);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (r0 + 3u) * kColGroups + g0), _mm_castsi128_pd(c23));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (r0 + 4u) * kColGroups + g0), c45);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (r0 + 5u) * kColGroups + g0), _mm_castsi128_pd(c45));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (r0 + 6u) * kColGroups + g0), c67);
                _mm_storeh_pd(reinterpret_cast<double*>(dst + (r0 + 7u) * kColGroups + g0), _mm_castsi128_pd(c67));
            }
        }
    }

    static void transpose_down_codes_inplace(uint8_t* codes, std::vector<uint8_t>* scratch = nullptr) {
        if constexpr (!kCanColDown) return;
        std::vector<uint8_t> local;
        std::vector<uint8_t>& tmp = scratch ? *scratch : local;
        if (tmp.size() < kDownCodes) tmp.resize(kDownCodes);
        transpose_down_codes_row_to_col(codes, tmp.data());
        std::memcpy(codes, tmp.data(), kDownCodes);
    }

    static void untranspose_down_codes_inplace(uint8_t* codes, std::vector<uint8_t>* scratch = nullptr) {
        if constexpr (!kCanColDown) return;
        std::vector<uint8_t> local;
        std::vector<uint8_t>& tmp = scratch ? *scratch : local;
        if (tmp.size() < kDownCodes) tmp.resize(kDownCodes);
        transpose_down_codes_col_to_row(codes, tmp.data());
        std::memcpy(codes, tmp.data(), kDownCodes);
    }

    static void transpose_down_a_inplace(uint8_t* pa, std::vector<uint8_t>* scratch = nullptr) {
        if constexpr (!kCanColDown) return;
        if (!pa || is_col_a(pa)) return;
        std::vector<uint8_t> local;
        std::vector<uint8_t>& tmp = scratch ? *scratch : local;
        if (tmp.size() < kDownCodes) tmp.resize(kDownCodes);
        transpose_down_codes_row_to_col(pa + kUpCodes, tmp.data());
        std::memcpy(pa + kUpCodes, tmp.data(), kDownCodes);
        const uint8_t bad = transpose_down_aux_row_to_col(pa + kDownAuxAt, tmp.data());
        std::memcpy(pa + kDownAuxAt, tmp.data(), kDownAuxBytes);
        const uint32_t m = kColMagicA;
        std::memcpy(pa + kColFlagA, &m, 4);
        pa[kColBadExp] = bad;
    }

    static void transpose_down_inplace(uint8_t* pa, uint8_t* pb, std::vector<uint8_t>* scratch = nullptr) {
        if constexpr (!kCanColDown) return;
        transpose_down_a_inplace(pa, scratch);
        if (pa && pb && !is_col_b(pa, pb)) {
            transpose_down_codes_inplace(pb + kUpCodes, scratch);
            const uint32_t m = kColMagicB;
            std::memcpy(pa + kColFlagB, &m, 4);
        }
    }

    static void untranspose_down_inplace(uint8_t* pa, uint8_t* pb, std::vector<uint8_t>* scratch = nullptr) {
        if constexpr (!kCanColDown) return;
        std::vector<uint8_t> local;
        std::vector<uint8_t>& tmp = scratch ? *scratch : local;
        if (tmp.size() < kDownCodes) tmp.resize(kDownCodes);
        if (pa && pb && is_col_b(pa, pb)) {
            transpose_down_codes_col_to_row(pb + kUpCodes, tmp.data());
            std::memcpy(pb + kUpCodes, tmp.data(), kDownCodes);
            const uint32_t z = 0;
            std::memcpy(pa + kColFlagB, &z, 4);
        }
        if (pa && is_col_a(pa)) {
            transpose_down_codes_col_to_row(pa + kUpCodes, tmp.data());
            std::memcpy(pa + kUpCodes, tmp.data(), kDownCodes);
            transpose_down_aux_col_to_row(pa + kDownAuxAt, tmp.data());
            std::memcpy(pa + kDownAuxAt, tmp.data(), kDownAuxBytes);
            const uint32_t z = 0;
            std::memcpy(pa + kColFlagA, &z, 4);
            pa[kColBadExp] = 0;
        }
    }

    static void untranspose_down_copy(const uint8_t* pa_src, const uint8_t* pb_src, uint8_t* pa_dst, uint8_t* pb_dst, Gate gate = {}) {
        if constexpr (!kCanColDown) return;
        const uint32_t z = 0;
        copy_past(gate, pa_dst, pa_src, kUpCodes);
        copy_past(gate, pa_dst + kAuxAt, pa_src + kAuxAt, kDownAux);
        std::memcpy(pa_dst + kLevelsAt, pa_src + kLevelsAt, kABytes - kLevelsAt);
        copy_past(gate, pb_dst, pb_src, kUpCodes);
        if (is_col_a(pa_src)) {
            transpose_down_codes_col_to_row(pa_src + kUpCodes, pa_dst + kUpCodes, gate);
            gate();
            transpose_down_aux_col_to_row(pa_src + kDownAuxAt, pa_dst + kDownAuxAt);
            pa_dst[kColBadExp] = 0;
        } else {
            copy_past(gate, pa_dst + kUpCodes, pa_src + kUpCodes, kDownCodes);
            copy_past(gate, pa_dst + kDownAuxAt, pa_src + kDownAuxAt, kDownAuxBytes);
        }
        if (is_col_b(pa_src, pb_src)) transpose_down_codes_col_to_row(pb_src + kUpCodes, pb_dst + kUpCodes, gate);
        else copy_past(gate, pb_dst + kUpCodes, pb_src + kUpCodes, kDownCodes);
        std::memcpy(pa_dst + kColFlagA, &z, 4);
        std::memcpy(pa_dst + kColFlagB, &z, 4);
    }

    static void transpose_down_copy(const uint8_t* pa_src, const uint8_t* pb_src, uint8_t* pa_dst, uint8_t* pb_dst, Gate gate = {}) {
        if constexpr (!kCanColDown) return;
        stream(pa_dst, pa_src, kUpCodes, gate);
        copy_past(gate, pa_dst + kAuxAt, pa_src + kAuxAt, kDownAux);
        std::memcpy(pa_dst + kLevelsAt, pa_src + kLevelsAt, kABytes - kLevelsAt);
        if (is_col_a(pa_src)) {
            stream(pa_dst + kUpCodes, pa_src + kUpCodes, kDownCodes, gate);
            copy_past(gate, pa_dst + kDownAuxAt, pa_src + kDownAuxAt, kDownAuxBytes);
        } else {
            stream_codes_row_to_col(pa_src + kUpCodes, pa_dst + kUpCodes, gate);
            gate();
            const uint8_t bad = transpose_down_aux_row_to_col(pa_src + kDownAuxAt, pa_dst + kDownAuxAt);
            const uint32_t m = kColMagicA;
            std::memcpy(pa_dst + kColFlagA, &m, 4);
            pa_dst[kColBadExp] = bad;
        }
        if (pb_src && pb_dst) {
            stream(pb_dst, pb_src, kUpCodes, gate);
            if (is_col_b(pa_src, pb_src)) {
                stream(pb_dst + kUpCodes, pb_src + kUpCodes, kDownCodes, gate);
            } else {
                stream_codes_row_to_col(pb_src + kUpCodes, pb_dst + kUpCodes, gate);
            }
            const uint32_t m = kColMagicB;
            std::memcpy(pa_dst + kColFlagB, &m, 4);
        }
        _mm_sfence();
    }

    static inline uint64_t load_u64(const uint8_t* p) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        return v;
    }

    static inline uint32_t load_u32(const uint8_t* p) {
        uint32_t v = 0;
        std::memcpy(&v, p, 4);
        return v;
    }

    static inline __m256i pack4_u64_to_u32x8(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3, size_t off) {
        const __m128i v0 = _mm_cvtsi64_si128((long long) load_u64(p0 + off));
        const __m128i v1 = _mm_cvtsi64_si128((long long) load_u64(p1 + off));
        const __m128i v2 = _mm_cvtsi64_si128((long long) load_u64(p2 + off));
        const __m128i v3 = _mm_cvtsi64_si128((long long) load_u64(p3 + off));
        const __m128i v01 = _mm_unpacklo_epi8(v0, v1);
        const __m128i v23 = _mm_unpacklo_epi8(v2, v3);
        return _mm256_set_m128i(_mm_unpackhi_epi16(v01, v23), _mm_unpacklo_epi16(v01, v23));
    }

    static inline __m256 e8m0_load8(const uint8_t* p) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))), 23));
    }

    static inline __m256i make_down_lut_ab() {
        alignas(16) uint8_t t[16];
        for (int c = 0; c < 16; ++c) t[c] = (uint8_t) (forge::bitplane::Mxfp4::bias + forge::bitplane::Mxfp4::book[c]);
        return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(t)));
    }

    static inline __m256i make_down_lut_a(const uint8_t* pa) {
        int8_t lv[4] = {};
        std::memcpy(lv, pa + kLevelsAt + 4u, 4);
        alignas(16) uint8_t t[16] = {};
        for (int c = 0; c < 16; ++c) t[c] = (uint8_t) (forge::bitplane::Mxfp4::bias + lv[c & 3]);
        return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(t)));
    }

    template <bool BOTH, int NT, int AHEAD = 1>
    static void down_col_slice(const uint8_t* pa, const uint8_t* pb, const int8_t* hq,
                               const uint32_t* any_mask, size_t g0, size_t g1, float* my_out) {
        if constexpr (!kCanColDown) return;
        const uint8_t* down_a = pa + kUpCodes;
        const uint8_t* down_b = BOTH ? (pb + kUpCodes) : nullptr;
        const uint8_t* down_aux = pa + kDownAuxAt;
        const __m256i lut = BOTH ? make_down_lut_ab() : make_down_lut_a(pa);
        const __m256i m03 = _mm256_set1_epi8(3);
        const __m256i m0c = _mm256_set1_epi8(12);

        uint8_t active_g[kColGroups];
        int n_act = 0;
        for (size_t g = g0; g < g1; ++g) {
            if (any_mask[g] != 0u) active_g[n_act++] = (uint8_t) g;
        }
        if (n_act == 0) return;

        auto pf_group = [&](int idx) {
            const size_t g = active_g[idx];
            const uint8_t* ag = down_aux + g * kDim;
            for (size_t o = 0; o < kDim; o += 64u) prefetch_t0(ag + o);
            uint32_t m = any_mask[g];
            const size_t cbase = g * 32u;
            while (m != 0u) {
                const uint32_t bit = (uint32_t) __builtin_ctz(m);
                m &= m - 1u;
                const uint8_t* ca = down_a + (cbase + bit) * kColRowBytes;
                for (size_t o = 0; o < kColRowBytes; o += 64u) prefetch_t0(ca + o);
                if constexpr (BOTH) {
                    const uint8_t* cb = down_b + (cbase + bit) * kColRowBytes;
                    for (size_t o = 0; o < kColRowBytes; o += 64u) prefetch_t0(cb + o);
                }
            }
        };

        for (int p = 0; p < n_act && p < AHEAD; ++p) pf_group(p);

        const uint8_t* ca_ptr[32];
        const uint8_t* cb_ptr[32];
        uint32_t x4_i[NT][8];

        for (int ai = 0; ai < n_act; ++ai) {
            if (ai + AHEAD < n_act) pf_group(ai + AHEAD);
            const size_t g = active_g[ai];
            const size_t cbase = g * 32u;
            uint32_t m = any_mask[g];
            int nnz = 0;
            int32_t sum_hq[NT] = {};
            int col_idx[32];
            while (m != 0u) {
                const uint32_t bit = (uint32_t) __builtin_ctz(m);
                m &= m - 1u;
                col_idx[nnz] = (int) (cbase + bit);
                ca_ptr[nnz] = down_a + (cbase + bit) * kColRowBytes;
                if constexpr (BOTH) cb_ptr[nnz] = down_b + (cbase + bit) * kColRowBytes;
                for (int t = 0; t < NT; ++t) sum_hq[t] += (int32_t) hq[(size_t) t * kHid + cbase + bit];
                ++nnz;
            }
            const int n_quad = (nnz + 3) >> 2;
            const int pad_to = n_quad << 2;
            for (int j = nnz; j < pad_to; ++j) {
                ca_ptr[j] = ca_ptr[0];
                if constexpr (BOTH) cb_ptr[j] = cb_ptr[0];
            }
            for (int q = 0; q < n_quad; ++q) {
                for (int t = 0; t < NT; ++t) {
                    uint8_t xb[4] = {};
                    for (int j = 0; j < 4; ++j) {
                        const int idx = q * 4 + j;
                        if (idx < nnz) xb[j] = (uint8_t) hq[(size_t) t * kHid + (size_t) col_idx[idx]];
                    }
                    uint32_t w4 = 0;
                    std::memcpy(&w4, xb, 4);
                    x4_i[t][q] = w4;
                }
            }
            __m256i init_v[NT];
            for (int t = 0; t < NT; ++t) init_v[t] = _mm256_set1_epi32(-forge::bitplane::Mxfp4::bias * sum_hq[t]);

            const uint8_t* aux_g = down_aux + g * kDim;
            if constexpr (NT == 1) {
                for (size_t slab = 0; slab < kColSlabs32; slab += 2u) {
                    __m256i acc[8];
                    for (int k = 0; k < 8; ++k) acc[k] = init_v[0];
                    const size_t off0 = slab * 8u;
                    const size_t off1 = (slab + 1u) * 8u;
                    for (int q = 0; q < n_quad; ++q) {
                        const uint8_t* ca0 = ca_ptr[q * 4 + 0];
                        const uint8_t* ca1 = ca_ptr[q * 4 + 1];
                        const uint8_t* ca2 = ca_ptr[q * 4 + 2];
                        const uint8_t* ca3 = ca_ptr[q * 4 + 3];
                        const __m256i xv = _mm256_set1_epi32((int32_t) x4_i[0][q]);
                        for (int h = 0; h < 2; ++h) {
                            const size_t off = h == 0 ? off0 : off1;
                            const __m256i aq = pack4_u64_to_u32x8(ca0, ca1, ca2, ca3, off);
                            if constexpr (BOTH) {
                                const __m256i bq = pack4_u64_to_u32x8(cb_ptr[q * 4 + 0], cb_ptr[q * 4 + 1], cb_ptr[q * 4 + 2], cb_ptr[q * 4 + 3], off);
                                const __m256i c0 = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(aq, 2), m0c), _mm256_and_si256(bq, m03));
                                const __m256i c1 = _mm256_or_si256(_mm256_and_si256(aq, m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 2), m03));
                                const __m256i c2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 2), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 4), m03));
                                const __m256i c3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 4), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 6), m03));
                                acc[h * 4 + 0] = forge::bitplane::dot4(acc[h * 4 + 0], _mm256_shuffle_epi8(lut, c0), xv);
                                acc[h * 4 + 1] = forge::bitplane::dot4(acc[h * 4 + 1], _mm256_shuffle_epi8(lut, c1), xv);
                                acc[h * 4 + 2] = forge::bitplane::dot4(acc[h * 4 + 2], _mm256_shuffle_epi8(lut, c2), xv);
                                acc[h * 4 + 3] = forge::bitplane::dot4(acc[h * 4 + 3], _mm256_shuffle_epi8(lut, c3), xv);
                            } else {
                                const __m256i c0 = _mm256_and_si256(aq, m03);
                                const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(aq, 2), m03);
                                const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(aq, 4), m03);
                                const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(aq, 6), m03);
                                acc[h * 4 + 0] = forge::bitplane::dot4(acc[h * 4 + 0], _mm256_shuffle_epi8(lut, c0), xv);
                                acc[h * 4 + 1] = forge::bitplane::dot4(acc[h * 4 + 1], _mm256_shuffle_epi8(lut, c1), xv);
                                acc[h * 4 + 2] = forge::bitplane::dot4(acc[h * 4 + 2], _mm256_shuffle_epi8(lut, c2), xv);
                                acc[h * 4 + 3] = forge::bitplane::dot4(acc[h * 4 + 3], _mm256_shuffle_epi8(lut, c3), xv);
                            }
                        }
                    }
                    const size_t r0 = slab * 32u;
                    for (int k = 0; k < 8; ++k) {
                        const __m256 sc = e8m0_load8(aux_g + r0 + (size_t) k * 8u);
                        float* dst = my_out + r0 + (size_t) k * 8u;
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[k]), sc, _mm256_loadu_ps(dst)));
                    }
                }
            } else if constexpr (NT == 2) {
                for (size_t slab = 0; slab < kColSlabs32; ++slab) {
                    __m256i acc[2][4];
                    for (int t = 0; t < 2; ++t) {
                        for (int k = 0; k < 4; ++k) acc[t][k] = init_v[t];
                    }
                    const size_t off = slab * 8u;
                    for (int q = 0; q < n_quad; ++q) {
                        const __m256i aq = pack4_u64_to_u32x8(ca_ptr[q * 4 + 0], ca_ptr[q * 4 + 1], ca_ptr[q * 4 + 2], ca_ptr[q * 4 + 3], off);
                        __m256i w0, w1, w2, w3;
                        if constexpr (BOTH) {
                            const __m256i bq = pack4_u64_to_u32x8(cb_ptr[q * 4 + 0], cb_ptr[q * 4 + 1], cb_ptr[q * 4 + 2], cb_ptr[q * 4 + 3], off);
                            w0 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(aq, 2), m0c), _mm256_and_si256(bq, m03)));
                            w1 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(aq, m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 2), m03)));
                            w2 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 2), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 4), m03)));
                            w3 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 4), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 6), m03)));
                        } else {
                            w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(aq, m03));
                            w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(aq, 2), m03));
                            w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(aq, 4), m03));
                            w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(aq, 6), m03));
                        }
                        for (int t = 0; t < 2; ++t) {
                            if (x4_i[t][q] == 0u) continue;
                            const __m256i xv = _mm256_set1_epi32((int32_t) x4_i[t][q]);
                            acc[t][0] = forge::bitplane::dot4(acc[t][0], w0, xv);
                            acc[t][1] = forge::bitplane::dot4(acc[t][1], w1, xv);
                            acc[t][2] = forge::bitplane::dot4(acc[t][2], w2, xv);
                            acc[t][3] = forge::bitplane::dot4(acc[t][3], w3, xv);
                        }
                    }
                    const size_t r0 = slab * 32u;
                    for (int k = 0; k < 4; ++k) {
                        const __m256 sc = e8m0_load8(aux_g + r0 + (size_t) k * 8u);
                        for (int t = 0; t < 2; ++t) {
                            float* dst = my_out + (size_t) t * kDim + r0 + (size_t) k * 8u;
                            _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[t][k]), sc, _mm256_loadu_ps(dst)));
                        }
                    }
                }
            } else {
                for (size_t slab = 0; slab < kColSlabs32; ++slab) {
                    const size_t off = slab * 8u;
                    const size_t r0 = slab * 32u;
                    for (int half = 0; half < 2; ++half) {
                        __m256i acc[NT][2];
                        for (int t = 0; t < NT; ++t) {
                            acc[t][0] = init_v[t];
                            acc[t][1] = init_v[t];
                        }
                        for (int q = 0; q < n_quad; ++q) {
                            const __m256i aq = pack4_u64_to_u32x8(ca_ptr[q * 4 + 0], ca_ptr[q * 4 + 1], ca_ptr[q * 4 + 2], ca_ptr[q * 4 + 3], off);
                            __m256i w0, w1;
                            if constexpr (BOTH) {
                                const __m256i bq = pack4_u64_to_u32x8(cb_ptr[q * 4 + 0], cb_ptr[q * 4 + 1], cb_ptr[q * 4 + 2], cb_ptr[q * 4 + 3], off);
                                if (half == 0) {
                                    w0 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(aq, 2), m0c), _mm256_and_si256(bq, m03)));
                                    w1 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(aq, m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 2), m03)));
                                } else {
                                    w0 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 2), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 4), m03)));
                                    w1 = _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(aq, 4), m0c), _mm256_and_si256(_mm256_srli_epi16(bq, 6), m03)));
                                }
                            } else {
                                if (half == 0) {
                                    w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(aq, m03));
                                    w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(aq, 2), m03));
                                } else {
                                    w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(aq, 4), m03));
                                    w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(aq, 6), m03));
                                }
                            }
                            for (int t = 0; t < NT; ++t) {
                                if (x4_i[t][q] == 0u) continue;
                                const __m256i xv = _mm256_set1_epi32((int32_t) x4_i[t][q]);
                                acc[t][0] = forge::bitplane::dot4(acc[t][0], w0, xv);
                                acc[t][1] = forge::bitplane::dot4(acc[t][1], w1, xv);
                            }
                        }
                        for (int k = 0; k < 2; ++k) {
                            const size_t rk = r0 + (size_t) (half * 2 + k) * 8u;
                            const __m256 sc = e8m0_load8(aux_g + rk);
                            for (int t = 0; t < NT; ++t) {
                                float* dst = my_out + (size_t) t * kDim + rk;
                                _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[t][k]), sc, _mm256_loadu_ps(dst)));
                            }
                        }
                    }
                }
            }
        }
    }

    template <bool BOTH, int AHEAD = 1>
    static void down_col_gemv(const uint8_t* pa, const uint8_t* pb, const int8_t* hq, int T,
                              const float* hgain, float* out_rows, ThreadPool& threads,
                              std::vector<float>* col_ws = nullptr, const uint32_t* masks = nullptr) {
        if constexpr (!kCanColDown) return;
        const bool bad_exp = col_bad_exp(pa);
        std::vector<float> local_ws;
        std::vector<float>& ws = col_ws ? *col_ws : local_ws;
        const size_t max_tasks = (size_t) std::max(1, threads.size());
        const size_t need_ws = max_tasks * 4u * kDim;
        if (ws.size() < need_ws) ws.resize(need_ws);

        auto run_batch = [&]<int NT>(int t0) {
            uint32_t any_mask[kColGroups];
            int prefix[kColGroups + 1];
            prefix[0] = 0;
            const __m256i z = _mm256_setzero_si256();
            for (size_t g = 0; g < kColGroups; ++g) {
                uint32_t m = 0u;
                if (bad_exp) {
                    m = 0xFFFFFFFFu;
                } else if (masks) {
                    m = masks[(size_t) (t0 / 4) * kColGroups + g];
                } else {
                    for (int t = 0; t < NT; ++t) {
                        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hq + (size_t) (t0 + t) * kHid + g * 32u));
                        m |= ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, z)));
                    }
                }
                any_mask[g] = m;
                prefix[g + 1] = prefix[g] + __builtin_popcount(m);
            }
            const int total_nnz = prefix[kColGroups];
            if (total_nnz == 0) {
                std::memset(out_rows + (size_t) t0 * kDim, 0, sizeof(float) * (size_t) NT * kDim);
                return;
            }
            const int n_tasks = (threads.size() <= 1 || total_nnz < 64) ? 1 : std::min(threads.size(), total_nnz);
            size_t bounds[65] = {};
            const int nt_clamped = std::min(n_tasks, 64);
            bounds[0] = 0;
            for (int i = 1; i < nt_clamped; ++i) {
                const int target = (total_nnz * i + nt_clamped - 1) / nt_clamped;
                size_t g = bounds[i - 1];
                while (g < kColGroups && prefix[g] < target) ++g;
                bounds[i] = g;
            }
            bounds[nt_clamped] = kColGroups;
            const int8_t* hq_sub = hq + (size_t) t0 * kHid;
            if (nt_clamped == 1) {
                float* dst = ws.data();
                std::memset(dst, 0, sizeof(float) * (size_t) NT * kDim);
                down_col_slice<BOTH, NT, AHEAD>(pa, pb, hq_sub, any_mask, 0, kColGroups, dst);
                for (int t = 0; t < NT; ++t) {
                    const __m256 mul = _mm256_set1_ps(hgain[t0 + t] * (1.0f / (float) forge::bitplane::Mxfp4::unit));
                    float* o = out_rows + (size_t) (t0 + t) * kDim;
                    const float* s = dst + (size_t) t * kDim;
                    for (size_t r = 0; r < kDim; r += 8u) _mm256_storeu_ps(o + r, _mm256_mul_ps(_mm256_loadu_ps(s + r), mul));
                }
                return;
            }
            threads.run(nt_clamped, [&](int task) {
                float* my_out = ws.data() + (size_t) task * (size_t) NT * kDim;
                std::memset(my_out, 0, sizeof(float) * (size_t) NT * kDim);
                if (bounds[task] < bounds[task + 1]) {
                    down_col_slice<BOTH, NT, AHEAD>(pa, pb, hq_sub, any_mask, bounds[task], bounds[task + 1], my_out);
                }
            });
            for (int t = 0; t < NT; ++t) {
                const __m256 mul = _mm256_set1_ps(hgain[t0 + t] * (1.0f / (float) forge::bitplane::Mxfp4::unit));
                float* o = out_rows + (size_t) (t0 + t) * kDim;
                for (size_t r = 0; r < kDim; r += 8u) {
                    __m256 acc = _mm256_loadu_ps(ws.data() + (size_t) t * kDim + r);
                    for (int task = 1; task < nt_clamped; ++task) {
                        acc = _mm256_add_ps(acc, _mm256_loadu_ps(ws.data() + ((size_t) task * (size_t) NT + (size_t) t) * kDim + r));
                    }
                    _mm256_storeu_ps(o + r, _mm256_mul_ps(acc, mul));
                }
            }
        };

        int t = 0;
        for (; t + 4 <= T; t += 4) run_batch.template operator()<4>(t);
        if (T - t == 3) run_batch.template operator()<3>(t);
        else if (T - t == 2) run_batch.template operator()<2>(t);
        else if (T - t == 1) run_batch.template operator()<1>(t);
    }

    static void eval_one(const uint8_t* pa, const uint8_t* pb, bool both,
                         const forge::bitplane::Input<forge::bitplane::Mxfp4>& in,
                         float clamp, std::vector<float>& hid, std::vector<int8_t>& hq,
                         std::vector<float>& hgain, std::vector<float>& out_rows,
                         ThreadPool& threads, std::vector<float>* col_ws = nullptr,
                         int force_col = -1) {
        using F = forge::bitplane::Mxfp4;
        forge::bitplane::Planes up{};
        up.a = pa;
        up.b = both ? pb : pa;
        up.aux = pa + kAuxAt;
        std::memcpy(up.level, pa + kLevelsAt, 4);

        const int T = in.tokens;
        hid.resize((size_t) T * kHid);
        constexpr size_t kUpChunk = 256;
        const int up_tasks = (int) ((kHid + kUpChunk - 1) / kUpChunk);
        threads.run(up_tasks, [&](int task) {
            const size_t r0 = (size_t) task * kUpChunk;
            const size_t r1 = std::min(r0 + kUpChunk, kHid);
            if (both) forge::bitplane::gemv<F, forge::bitplane::Mode::AB>(up, in, nullptr, r0, r1, hid.data(), kHid);
            else forge::bitplane::gemv<F, forge::bitplane::Mode::A>(up, in, nullptr, r0, r1, hid.data(), kHid);
            for (int t = 0; t < T; ++t) activate(hid.data() + (size_t) t * kHid + r0, r1 - r0, clamp);
        });

        const bool use_col = kCanColDown && (force_col >= 0 ? (force_col != 0) : (is_col_a(pa) && (!both || is_col_b(pa, pb))));
        uint32_t batch_masks[kCanColDown ? kColGroups : 1];
        std::vector<uint32_t> extra_masks;
        uint32_t* masks = nullptr;
        if (use_col) {
            if (T <= 4) {
                std::memset(batch_masks, 0, sizeof(batch_masks));
                masks = batch_masks;
            } else {
                extra_masks.resize(((size_t) T + 3u) / 4u * kColGroups);
                masks = extra_masks.data();
            }
        }
        hq.resize((size_t) T * kHid);
        hgain.resize((size_t) T);
        for (int t = 0; t < T; ++t) {
            const size_t off = (size_t) t * kHid;
            quantize_input(hid.data() + off, kHid, hq.data() + off, &hgain[t],
                           masks ? masks + (size_t) (t / 4) * kColGroups : nullptr);
        }

        out_rows.resize((size_t) T * kDim);
        if (use_col) {
            if (both) down_col_gemv<true>(pa, pb, hq.data(), T, hgain.data(), out_rows.data(), threads, col_ws, masks);
            else down_col_gemv<false>(pa, pb, hq.data(), T, hgain.data(), out_rows.data(), threads, col_ws, masks);
            return;
        }

        forge::bitplane::Input<F> hin(hq.data(), T, kHid, kHid, hgain.data());
        forge::bitplane::Planes down{};
        down.a = pa + kUpCodes;
        down.b = both ? pb + kUpCodes : pa + kUpCodes;
        down.aux = pa + kDownAuxAt;
        std::memcpy(down.level, pa + kLevelsAt + 4, 4);

        constexpr size_t kDnChunk = 128;
        const int dn_tasks = (int) ((kDim + kDnChunk - 1) / kDnChunk);
        threads.run(dn_tasks, [&](int task) {
            const size_t r0 = (size_t) task * kDnChunk;
            const size_t r1 = std::min(r0 + kDnChunk, kDim);
            if (both) forge::bitplane::gemv<F, forge::bitplane::Mode::AB>(down, hin, nullptr, r0, r1, out_rows.data(), kDim);
            else forge::bitplane::gemv<F, forge::bitplane::Mode::A>(down, hin, nullptr, r0, r1, out_rows.data(), kDim);
        });
    }

    static int64_t global_expert_id(int layer_offset, int local_e, int experts_per_block, int* folded = nullptr) {
        int e = local_e;
        if (experts_per_block > 0 && e >= experts_per_block) {
            if (experts_per_block < kExperts) {
                e %= experts_per_block;
                if (folded) ++(*folded);
            } else {
                throw std::runtime_error("expert id out of range: " + std::to_string(local_e) + " >= " + std::to_string(experts_per_block));
            }
        }
        return (int64_t) layer_offset + e;
    }

    int last_folded() const { return last_folded_; }

    struct Held {
        const uint8_t *a = nullptr, *b = nullptr;
        bool both = false;
        int tokens = 0;
        int64_t nnz = 0;
        int row[kBatchTokens] = {};
        float gain[kBatchTokens] = {}, hgain[kBatchTokens] = {};
        std::vector<int8_t> x, hq;
        std::vector<int32_t> start;
        std::vector<float> xgain, hid;
        std::vector<uint32_t> masks;
    };
    struct Piece {
        int expert, t0, nt;
        size_t g0, g1;
    };

    template <bool BOTH, int AHEAD = 1>
    static void down_col_gemv_serial(const uint8_t* pa, const uint8_t* pb, const int8_t* hq, int T,
                                     const float* hgain, float* out_rows, std::vector<float>& ws,
                                     const uint32_t* masks = nullptr) {
        if constexpr (!kCanColDown) return;
        const bool bad_exp = col_bad_exp(pa);
        if (ws.size() < 4u * kDim) ws.resize(4u * kDim);
        auto run_batch = [&]<int NT>(int t0) {
            uint32_t any_mask[kColGroups];
            int total_nnz = 0;
            const __m256i z = _mm256_setzero_si256();
            for (size_t g = 0; g < kColGroups; ++g) {
                uint32_t m = 0u;
                if (bad_exp) {
                    m = 0xFFFFFFFFu;
                } else if (masks) {
                    m = masks[(size_t) (t0 / 4) * kColGroups + g];
                } else {
                    for (int t = 0; t < NT; ++t) {
                        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hq + (size_t) (t0 + t) * kHid + g * 32u));
                        m |= ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, z)));
                    }
                }
                any_mask[g] = m;
                total_nnz += __builtin_popcount(m);
            }
            if (total_nnz == 0) {
                std::memset(out_rows + (size_t) t0 * kDim, 0, sizeof(float) * (size_t) NT * kDim);
                return;
            }
            float* dst = ws.data();
            std::memset(dst, 0, sizeof(float) * (size_t) NT * kDim);
            down_col_slice<BOTH, NT, AHEAD>(pa, pb, hq + (size_t) t0 * kHid, any_mask, 0, kColGroups, dst);
            for (int t = 0; t < NT; ++t) {
                const __m256 mul = _mm256_set1_ps(hgain[t0 + t] * (1.0f / (float) forge::bitplane::Mxfp4::unit));
                float* o = out_rows + (size_t) (t0 + t) * kDim;
                const float* s = dst + (size_t) t * kDim;
                for (size_t r = 0; r < kDim; r += 8u) _mm256_storeu_ps(o + r, _mm256_mul_ps(_mm256_loadu_ps(s + r), mul));
            }
        };
        int t = 0;
        for (; t + 4 <= T; t += 4) run_batch.template operator()<4>(t);
        if (T - t == 3) run_batch.template operator()<3>(t);
        else if (T - t == 2) run_batch.template operator()<2>(t);
        else if (T - t == 1) run_batch.template operator()<1>(t);
    }

    static void eval_one_serial(const uint8_t* pa, const uint8_t* pb, bool both,
                                const forge::bitplane::Input<forge::bitplane::Mxfp4>& in,
                                float clamp, std::vector<float>& hid, std::vector<int8_t>& hq,
                                std::vector<float>& hgain, float* out_rows,
                                std::vector<float>& col_ws, int force_col = -1) {
        using F = forge::bitplane::Mxfp4;
        forge::bitplane::Planes up{};
        up.a = pa;
        up.b = both ? pb : pa;
        up.aux = pa + kAuxAt;
        std::memcpy(up.level, pa + kLevelsAt, 4);

        const int T = in.tokens;
        hid.resize((size_t) T * kHid);
        if (both) forge::bitplane::gemv<F, forge::bitplane::Mode::AB>(up, in, nullptr, 0, kHid, hid.data(), kHid);
        else forge::bitplane::gemv<F, forge::bitplane::Mode::A>(up, in, nullptr, 0, kHid, hid.data(), kHid);
        for (int t = 0; t < T; ++t) activate(hid.data() + (size_t) t * kHid, kHid, clamp);

        const bool use_col = kCanColDown && (force_col >= 0 ? (force_col != 0) : (is_col_a(pa) && (!both || is_col_b(pa, pb))));
        uint32_t batch_masks[kCanColDown ? kColGroups : 1];
        std::vector<uint32_t> extra_masks;
        uint32_t* masks = nullptr;
        if (use_col) {
            if (T <= 4) {
                std::memset(batch_masks, 0, sizeof(batch_masks));
                masks = batch_masks;
            } else {
                extra_masks.assign(((size_t) T + 3u) / 4u * kColGroups, 0u);
                masks = extra_masks.data();
            }
        }
        hq.resize((size_t) T * kHid);
        hgain.resize((size_t) T);
        for (int t = 0; t < T; ++t) {
            const size_t off = (size_t) t * kHid;
            quantize_input(hid.data() + off, kHid, hq.data() + off, &hgain[t],
                           masks ? masks + (size_t) (t / 4) * kColGroups : nullptr);
        }

        if (use_col) {
            if (both) down_col_gemv_serial<true>(pa, pb, hq.data(), T, hgain.data(), out_rows, col_ws, masks);
            else down_col_gemv_serial<false>(pa, pb, hq.data(), T, hgain.data(), out_rows, col_ws, masks);
            return;
        }

        forge::bitplane::Input<F> hin(hq.data(), T, kHid, kHid, hgain.data());
        forge::bitplane::Planes down{};
        down.a = pa + kUpCodes;
        down.b = both ? pb + kUpCodes : pa + kUpCodes;
        down.aux = pa + kDownAuxAt;
        std::memcpy(down.level, pa + kLevelsAt + 4, 4);
        if (both) forge::bitplane::gemv<F, forge::bitplane::Mode::AB>(down, hin, nullptr, 0, kDim, out_rows, kDim);
        else forge::bitplane::gemv<F, forge::bitplane::Mode::A>(down, hin, nullptr, 0, kDim, out_rows, kDim);
    }

    bool run_columns(const std::vector<int>& list, int B, int K, const uint32_t* pick, const float* weight, const float* lat, float clamp, float cut,
                     float* out, CpuPoolStats* stats, int base_off) {
        if constexpr (!kCanColDown) return false;
        using F = forge::bitplane::Mxfp4;
        if (B > kBatchTokens) return false;
        const int n = (int) list.size();
        if ((int) held_.size() < n) held_.resize((size_t) n);
        int folded_tmp = 0;
        for (int i = 0; i < n; ++i) {
            const PlaneView v = source_(global_expert_id(base_off, list[(size_t) i], experts_, &folded_tmp));
            if (!v.a || !v.b || !v.has_b || !is_col_a(v.a) || !is_col_b(v.a, v.b)) return false;
            held_[(size_t) i].a = v.a;
            held_[(size_t) i].b = v.b;
        }
        last_folded_ += folded_tmp;
        for (int i = 0; i < n; ++i) {
            Held& h = held_[(size_t) i];
            h.both = false;
            h.tokens = 0;
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < K; ++k) {
                    if ((int) pick[b * K + k] != list[(size_t) i]) continue;
                    const float g = weight[b * K + k];
                    h.row[h.tokens] = b;
                    h.gain[h.tokens++] = g;
                    h.both |= g >= cut * weight[b * K];
                }
            }
            if (stats) {
                ++stats->ram_hits;
                ++stats->cold_experts;
                stats->cold_pairs += (uint64_t) h.tokens;
                ++(h.both ? stats->both_plane_evals : stats->a_only_evals);
            }
        }
        col_x_.resize((size_t) B * kDim);
        col_gain_.resize((size_t) B);
        col_start_.resize((size_t) B * (kDim / 4u));
        for (int b = 0; b < B; ++b) quantize_input(lat + (size_t) b * kDim, kDim, col_x_.data() + (size_t) b * kDim, &col_gain_[(size_t) b]);
        forge::bitplane::fill_start<F>(col_x_.data(), B, kDim, kDim, col_start_.data(), nullptr);

        for (int i = 0; i < n; ++i) {
            Held& h = held_[(size_t) i];
            const size_t T = (size_t) h.tokens;
            h.x.resize(T * kDim);
            h.xgain.resize(T);
            h.start.resize(T * (kDim / 4u));
            for (size_t t = 0; t < T; ++t) {
                const size_t rb = (size_t) h.row[t];
                std::memcpy(h.x.data() + t * kDim, col_x_.data() + rb * kDim, kDim);
                std::memcpy(h.start.data() + t * (kDim / 4u), col_start_.data() + rb * (kDim / 4u), (kDim / 4u) * sizeof(int32_t));
                h.xgain[t] = col_gain_[rb];
            }
            h.hid.resize(T * kHid);
            h.hq.resize(T * kHid);
            h.masks.resize((T + 3u) / 4u * kColGroups);
            std::memset(h.masks.data(), 0, h.masks.size() * sizeof(uint32_t));
        }

        constexpr size_t kUpRows = 256;
        constexpr int kUpPieces = (int) (kHid / kUpRows);
        pool_threads_.run_on(n * kUpPieces, [&](int, int task) {
            Held& h = held_[(size_t) (task / kUpPieces)];
            const size_t r0 = (size_t) (task % kUpPieces) * kUpRows, r1 = r0 + kUpRows;
            forge::bitplane::Planes up{};
            up.a = h.a;
            up.b = h.both ? h.b : h.a;
            up.aux = h.a + kAuxAt;
            std::memcpy(up.level, h.a + kLevelsAt, 4);
            const forge::bitplane::InputRef<F> in{h.x.data(), h.xgain.data(), h.start.data(), nullptr, h.tokens, kDim, kDim};
            if (h.both) forge::bitplane::gemv_ref<F, forge::bitplane::Mode::AB>(up, in, nullptr, r0, r1, h.hid.data(), kHid);
            else forge::bitplane::gemv_ref<F, forge::bitplane::Mode::A>(up, in, nullptr, r0, r1, h.hid.data(), kHid);
            for (int t = 0; t < h.tokens; ++t) activate(h.hid.data() + (size_t) t * kHid + r0, r1 - r0, clamp);
        });

        const auto quant_one = [&](int i) {
            Held& h = held_[(size_t) i];
            const bool bad = col_bad_exp(h.a);
            for (int t = 0; t < h.tokens; ++t) {
                const size_t off = (size_t) t * kHid;
                uint32_t* m = bad ? nullptr : (h.masks.data() + (size_t) (t / 4) * kColGroups);
                quantize_input(h.hid.data() + off, kHid, h.hq.data() + off, &h.hgain[t], m);
            }
            int64_t nnz = 0;
            for (int t0 = 0; t0 < h.tokens; t0 += 4) {
                uint32_t* const m = h.masks.data() + (size_t) (t0 / 4) * kColGroups;
                for (size_t g = 0; g < kColGroups; ++g) {
                    if (bad) m[g] = ~0u;
                    nnz += __builtin_popcount(m[g]);
                }
            }
            h.nnz = nnz;
        };
        if (n >= 2 && pool_threads_.size() >= 2) {
            pool_threads_.run_on(n, [&](int, int i) { quant_one(i); });
        } else {
            for (int i = 0; i < n; ++i) quant_one(i);
        }
        int64_t total = 0;
        for (int i = 0; i < n; ++i) total += held_[(size_t) i].nnz;
        col_pieces_.clear();
        const int64_t share = std::max<int64_t>(96, total / (3 * pool_threads_.size()));
        for (int i = 0; i < n; ++i) {
            const Held& h = held_[(size_t) i];
            for (int t0 = 0; t0 < h.tokens; t0 += 4) {
                const uint32_t* const m = h.masks.data() + (size_t) (t0 / 4) * kColGroups;
                const int nt = std::min(4, h.tokens - t0);
                size_t from = 0;
                int64_t have = 0;
                for (size_t g = 0; g < kColGroups; ++g) {
                    have += __builtin_popcount(m[g]);
                    if (have >= share || (g + 1 == kColGroups && have > 0)) {
                        col_pieces_.push_back({i, t0, nt, from, g + 1});
                        from = g + 1;
                        have = 0;
                    }
                }
            }
        }
        const size_t workers = (size_t) pool_threads_.size(), each = (size_t) (kBatchTokens + 4) * kDim;
        if (col_ws_.size() < workers * each) col_ws_.resize(workers * each);
        if (col_dirty_.size() < workers) col_dirty_.assign(workers, 0u);
        const uint32_t gen = ++col_gen_;
        if (gen == 0u) {
            std::fill(col_dirty_.begin(), col_dirty_.end(), 0u);
            col_gen_ = 1u;
        }
        const uint32_t cur_gen = col_gen_;
        pool_threads_.run_on((int) col_pieces_.size(), [&](int who, int task) {
            const Piece p = col_pieces_[(size_t) task];
            const Held& h = held_[(size_t) p.expert];
            float* const sums = col_ws_.data() + (size_t) who * each;
            if (col_dirty_[(size_t) who] != cur_gen) {
                std::memset(sums, 0, sizeof(float) * (size_t) B * kDim);
                col_dirty_[(size_t) who] = cur_gen;
            }
            float* const part = sums + (size_t) kBatchTokens * kDim;
            std::memset(part, 0, sizeof(float) * (size_t) p.nt * kDim);
            const int8_t* const hq = h.hq.data() + (size_t) p.t0 * kHid;
            const uint32_t* const m = h.masks.data() + (size_t) (p.t0 / 4) * kColGroups;
            const auto slice = [&]<int NT>() {
                if (h.both) down_col_slice<true, NT>(h.a, h.b, hq, m, p.g0, p.g1, part);
                else down_col_slice<false, NT>(h.a, h.b, hq, m, p.g0, p.g1, part);
            };
            if (p.nt == 1) slice.template operator()<1>();
            else if (p.nt == 2) slice.template operator()<2>();
            else if (p.nt == 3) slice.template operator()<3>();
            else slice.template operator()<4>();
            for (int t = 0; t < p.nt; ++t) {
                const __m256 mul = _mm256_set1_ps(h.gain[p.t0 + t] * h.hgain[p.t0 + t] * (1.0f / (float) F::unit));
                float* const to = sums + (size_t) h.row[p.t0 + t] * kDim;
                const float* const from = part + (size_t) t * kDim;
                for (size_t r = 0; r < kDim; r += 8u) _mm256_storeu_ps(to + r, _mm256_fmadd_ps(_mm256_loadu_ps(from + r), mul, _mm256_loadu_ps(to + r)));
            }
        });
        for (size_t w = 0; w < workers; ++w) {
            if (col_dirty_[w] != cur_gen) continue;
            const float* const sums = col_ws_.data() + w * each;
            for (size_t r = 0; r < (size_t) B * kDim; r += 8u) _mm256_storeu_ps(out + r, _mm256_add_ps(_mm256_loadu_ps(out + r), _mm256_loadu_ps(sums + r)));
        }
        return true;
    }

    static constexpr size_t kWarmPiece = 32768;
    static constexpr int kWarmPieces = int(2 * kUpCodes / kWarmPiece);

    template <class Late>
    uint64_t warm(std::span<const PlaneView> views, const Late& late) {
        static_assert(kUpCodes % kWarmPiece == 0);
        if (views.empty() || late()) return 0;
        std::atomic<uint64_t> read{0};
        pool_threads_.run_on(int(views.size()) * kWarmPieces, [&](int, int task) {
            if (late()) return;
            const PlaneView& v = views[size_t(task / kWarmPieces)];
            const int piece = task % kWarmPieces;
            const uint8_t* from = (piece % 2 ? v.b : v.a) + size_t(piece / 2) * kWarmPiece;
            __m256i sum = _mm256_setzero_si256();
            for (size_t at = 0; at < kWarmPiece; at += 64u) sum = _mm256_xor_si256(sum, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + at)));
            __asm__ volatile("" : : "x"(sum));
            read.fetch_add(1, std::memory_order_relaxed);
        });
        return read.load();
    }

    void run_layer(int B, int K, const uint32_t* pick, const float* weight,
                   const uint8_t* gpu_held, const float* lat, float clamp, float cut,
                   float* out, CpuPoolStats* stats = nullptr, int layer_idx = -1) {
        last_folded_ = 0;
        const int base_off = layer_idx >= 0 ? layer_idx * experts_ : layer_offset_;
        std::memset(out, 0, sizeof(float) * (size_t) B * kDim);
        list_.clear();
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < K; ++k) {
                const int e = (int) pick[b * K + k];
                if (gpu_held && gpu_held[e]) continue;
                list_.push_back(e);
            }
        }
        if (list_.empty()) return;
        std::sort(list_.begin(), list_.end());
        list_.erase(std::unique(list_.begin(), list_.end()), list_.end());
        if (source_ && run_columns(list_, B, K, pick, weight, lat, clamp, cut, out, stats, base_off)) return;
        const std::vector<int>& list = list_;

        std::vector<int> serve_ids;
        std::vector<uint8_t> want_b;
        std::vector<std::vector<int>> tok_of(list.size());
        std::vector<std::vector<float>> gain_of(list.size());
        want_b.reserve(list.size());
        serve_ids.reserve(list.size());
        for (size_t i = 0; i < list.size(); ++i) {
            const int e = list[i];
            serve_ids.push_back(e);
            bool heavy = false;
            for (int b = 0; b < B; ++b) {
                const float top = weight[b * K];
                for (int k = 0; k < K; ++k) {
                    if ((int) pick[b * K + k] == e) {
                        const float g = weight[b * K + k];
                        tok_of[i].push_back(b);
                        gain_of[i].push_back(g);
                        if (g >= cut * top) heavy = true;
                    }
                }
            }
            want_b.push_back(heavy ? 1 : 0);
        }

        if (ep_) {
            const auto reads = ep_->serve(serve_ids, want_b.data(), 0);
            for (const auto& rd : reads) {
                if (rd.slot < 0) continue;
                const int64_t global_e = global_expert_id(base_off, rd.expert, experts_, &last_folded_);
                if (rd.plane == 0 && arena_a_) {
                    uint8_t* dst = arena_a_->at(rd.slot);
                    read_exact(fd_a_, size_a_, global_e * (int64_t) kABytes, dst, kABytes, "A");
                    transpose_down_a_inplace(dst, &transpose_scratch_);
                    slot_a_col_[(size_t) rd.slot] = is_col_a(dst) ? 1u : 0u;
                    if (stats) ++stats->ssd_reads;
                } else if (rd.plane == 1 && arena_b_) {
                    uint8_t* dst = arena_b_->at(rd.slot);
                    read_exact(fd_b_, size_b_, global_e * (int64_t) kBBytes, dst, kBBytes, "B");
                    if (!disk_col_b_) transpose_down_codes_inplace(dst + kUpCodes, &transpose_scratch_);
                    slot_b_col_[(size_t) rd.slot] = kCanColDown;
                    if (stats) ++stats->ssd_reads;
                }
            }
        }

        std::vector<int8_t> xq((size_t) B * kDim);
        std::vector<float> xgain(B);
        for (int b = 0; b < B; ++b) {
            quantize_input(lat + (size_t) b * kDim, kDim, xq.data() + (size_t) b * kDim, &xgain[b]);
        }

        const int n_threads = pool_threads_.size();
        if (list.size() >= 2u && n_threads >= 2 && (int) list.size() >= std::max(2, n_threads / 2)) {
            struct ExpertTask {
                const uint8_t* pa = nullptr;
                const uint8_t* pb = nullptr;
                int64_t global_e = 0;
                size_t eout_off = 0;
                int force_col = -1;
                bool has_b = false;
                bool want_b = false;
                bool read_a = false;
                bool read_b = false;
                bool ep_mode = false;
                bool col_a = false;
                bool col_b = false;
            };
            std::vector<ExpertTask> tasks(list.size());
            size_t total_out_floats = 0;
            for (size_t i = 0; i < list.size(); ++i) {
                const int e = list[i];
                ExpertTask& tk = tasks[i];
                tk.eout_off = total_out_floats;
                total_out_floats += tok_of[i].size() * kDim;
                tk.want_b = want_b[i] != 0;
                const PlaneView held = source_ ? source_(global_expert_id(base_off, e, experts_, &last_folded_)) : PlaneView{};
                if (held.a) {
                    tk.pa = held.a;
                    tk.pb = held.b;
                    tk.has_b = held.has_b && tk.pb != nullptr;
                    if (stats) ++stats->ram_hits;
                } else if (!direct_.empty() && e < (int) direct_.size() && direct_[e].a) {
                    tk.pa = direct_[e].a;
                    tk.pb = direct_[e].b;
                    tk.has_b = direct_[e].has_b && tk.pb != nullptr;
                    if (stats) ++stats->ram_hits;
                } else if (ep_) {
                    tk.ep_mode = true;
                    const int sa = (e < experts_) ? ep_->ram_slot(e, 0) : -1;
                    const int sb = (e < experts_ && ep_->planes() > 1) ? ep_->ram_slot(e, 1) : -1;
                    tk.global_e = global_expert_id(base_off, e, experts_, &last_folded_);
                    if (sa >= 0 && arena_a_) {
                        tk.pa = arena_a_->at(sa);
                        tk.col_a = slot_a_col_[(size_t) sa] != 0u;
                        if (stats) ++stats->ram_hits;
                    } else {
                        tk.read_a = true;
                        if (stats) ++stats->ssd_reads;
                    }
                    if (tk.want_b) {
                        if (sb >= 0 && arena_b_) {
                            tk.pb = arena_b_->at(sb);
                            tk.col_b = slot_b_col_[(size_t) sb] != 0u;
                            tk.has_b = true;
                        } else if (fd_b_ >= 0) {
                            tk.read_b = true;
                            tk.col_b = disk_col_b_;
                            tk.has_b = true;
                            if (stats) ++stats->ssd_reads;
                        }
                    }
                } else {
                    tk.global_e = source_ ? global_expert_id(base_off, e, experts_, nullptr) : global_expert_id(base_off, e, experts_, &last_folded_);
                    tk.read_a = true;
                    if (tk.want_b && fd_b_ >= 0) {
                        tk.read_b = true;
                        tk.has_b = true;
                    }
                    if (stats) ++stats->ssd_reads;
                }
                const bool both = tk.want_b && tk.has_b;
                if (stats) {
                    ++stats->cold_experts;
                    stats->cold_pairs += tok_of[i].size();
                    if (both) ++stats->both_plane_evals;
                    else ++stats->a_only_evals;
                }
            }

            ensure_worker_slots(n_threads);
            if (multi_eout_.size() < total_out_floats) multi_eout_.resize(total_out_floats);
            std::mutex err_mu;
            std::string first_err;
            pool_threads_.run_on((int) tasks.size(), [&](int who, int idx) {
                WorkerSlot& ws = worker_slots_[(size_t) who];
                const size_t i = (size_t) idx;
                try {
                    const ExpertTask& tk = tasks[i];
                    const uint8_t* pa = tk.pa;
                    const uint8_t* pb = tk.pb;
                    bool col_a = tk.col_a;
                    bool col_b = tk.col_b;
                    int force_col = tk.force_col;
                    if (tk.read_a) {
                        if (ws.scratch_a.size() < kASlot) ws.scratch_a.resize(kASlot);
                        read_exact(ws.fd_a, size_a_, tk.global_e * (int64_t) kABytes, ws.scratch_a.data(), kABytes, "A");
                        pa = ws.scratch_a.data();
                        if (tk.ep_mode) col_a = is_col_a(pa);
                    }
                    if (tk.read_b) {
                        if (ws.scratch_b.size() < kBSlot) ws.scratch_b.resize(kBSlot);
                        read_exact(ws.fd_b, size_b_, tk.global_e * (int64_t) kBBytes, ws.scratch_b.data(), kBBytes, "B");
                        pb = ws.scratch_b.data();
                    }
                    if (tk.ep_mode) {
                        if (tk.has_b && col_a != col_b) {
                            if (ws.transpose_scratch.size() < kDownCodes) ws.transpose_scratch.resize(kDownCodes);
                            if (col_a) {
                                if (ws.scratch_b.size() < kBSlot) ws.scratch_b.resize(kBSlot);
                                if (pb != ws.scratch_b.data()) std::memcpy(ws.scratch_b.data(), pb, kBBytes);
                                transpose_down_codes_inplace(ws.scratch_b.data() + kUpCodes, &ws.transpose_scratch);
                                pb = ws.scratch_b.data();
                                col_b = true;
                            } else {
                                if (ws.scratch_a.size() < kASlot) ws.scratch_a.resize(kASlot);
                                if (pa != ws.scratch_a.data()) std::memcpy(ws.scratch_a.data(), pa, kABytes);
                                transpose_down_a_inplace(ws.scratch_a.data(), &ws.transpose_scratch);
                                pa = ws.scratch_a.data();
                                col_a = true;
                            }
                        }
                        force_col = (col_a && (!tk.want_b || !tk.has_b || col_b)) ? 1 : 0;
                    }
                    const auto& toks = tok_of[i];
                    const int nt = (int) toks.size();
                    ws.sub_x.resize((size_t) nt * kDim);
                    ws.sub_g.resize((size_t) nt);
                    for (int ti = 0; ti < nt; ++ti) {
                        std::memcpy(ws.sub_x.data() + (size_t) ti * kDim, xq.data() + (size_t) toks[ti] * kDim, kDim);
                        ws.sub_g[ti] = xgain[toks[ti]];
                    }
                    forge::bitplane::Input<forge::bitplane::Mxfp4> in(ws.sub_x.data(), nt, kDim, kDim, ws.sub_g.data());
                    eval_one_serial(pa, pb, tk.want_b && tk.has_b, in, clamp, ws.hid, ws.hq, ws.hgain,
                                    multi_eout_.data() + tk.eout_off, ws.col_ws, force_col);
                } catch (const std::exception& ex) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err.empty()) first_err = ex.what();
                }
            });
            if (!first_err.empty()) {
                if (ep_) ep_->done(0);
                throw std::runtime_error(first_err);
            }
            for (size_t i = 0; i < list.size(); ++i) {
                const auto& toks = tok_of[i];
                const auto& gains = gain_of[i];
                const float* base_src = multi_eout_.data() + tasks[i].eout_off;
                for (size_t ti = 0; ti < toks.size(); ++ti) {
                    float* dst = out + (size_t) toks[ti] * kDim;
                    const float* src = base_src + ti * kDim;
                    const float g = gains[ti];
                    const __m256 vg = _mm256_set1_ps(g);
                    size_t d = 0;
                    for (; d + 8u <= kDim; d += 8u) {
                        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(_mm256_loadu_ps(src + d), vg, _mm256_loadu_ps(dst + d)));
                    }
                    for (; d < kDim; ++d) dst[d] += src[d] * g;
                }
            }
            if (ep_) ep_->done(0);
            return;
        }

        std::vector<float> hid, hgain, eout;
        std::vector<int8_t> hq;
        std::vector<int8_t> sub_x;
        std::vector<float> sub_g;

        for (size_t i = 0; i < list.size(); ++i) {
            const int e = list[i];
            const auto& toks = tok_of[i];
            const auto& gains = gain_of[i];
            const uint8_t* pa = nullptr;
            const uint8_t* pb = nullptr;
            bool has_b = false;
            int force_col = -1;

            const PlaneView held = source_ ? source_(global_expert_id(base_off, e, experts_, &last_folded_)) : PlaneView{};
            if (held.a) {
                pa = held.a;
                pb = held.b;
                has_b = held.has_b && pb != nullptr;
                if (stats) ++stats->ram_hits;
            } else if (!direct_.empty() && e < (int) direct_.size() && direct_[e].a) {
                pa = direct_[e].a;
                pb = direct_[e].b;
                has_b = direct_[e].has_b && pb != nullptr;
                if (stats) ++stats->ram_hits;
            } else if (ep_) {
                const int sa = (e < experts_) ? ep_->ram_slot(e, 0) : -1;
                const int sb = (e < experts_ && ep_->planes() > 1) ? ep_->ram_slot(e, 1) : -1;
                const int64_t global_e = global_expert_id(base_off, e, experts_, &last_folded_);
                bool col_a = false;
                bool col_b = false;
                if (sa >= 0 && arena_a_) {
                    pa = arena_a_->at(sa);
                    col_a = slot_a_col_[(size_t) sa] != 0u;
                    if (stats) ++stats->ram_hits;
                } else {
                    read_exact(fd_a_, size_a_, global_e * (int64_t) kABytes, scratch_a_.data(), kABytes, "A");
                    pa = scratch_a_.data();
                    col_a = is_col_a(pa);
                    if (stats) ++stats->ssd_reads;
                }
                if (want_b[i]) {
                    if (sb >= 0 && arena_b_) {
                        pb = arena_b_->at(sb);
                        col_b = slot_b_col_[(size_t) sb] != 0u;
                        has_b = true;
                    } else if (fd_b_ >= 0) {
                        read_exact(fd_b_, size_b_, global_e * (int64_t) kBBytes, scratch_b_.data(), kBBytes, "B");
                        pb = scratch_b_.data();
                        col_b = disk_col_b_;
                        has_b = true;
                        if (stats) ++stats->ssd_reads;
                    }
                }
                if (has_b && col_a != col_b) {
                    if (col_a) {
                        if (pb != scratch_b_.data()) std::memcpy(scratch_b_.data(), pb, kBBytes);
                        transpose_down_codes_inplace(scratch_b_.data() + kUpCodes, &transpose_scratch_);
                        pb = scratch_b_.data();
                        col_b = true;
                    } else {
                        if (pa != scratch_a_.data()) std::memcpy(scratch_a_.data(), pa, kABytes);
                        transpose_down_a_inplace(scratch_a_.data(), &transpose_scratch_);
                        pa = scratch_a_.data();
                        col_a = true;
                    }
                }
                force_col = (col_a && (!want_b[i] || !has_b || col_b)) ? 1 : 0;
            } else {
                const int64_t global_e = global_expert_id(base_off, e, experts_, &last_folded_);
                read_exact(fd_a_, size_a_, global_e * (int64_t) kABytes, scratch_a_.data(), kABytes, "A");
                pa = scratch_a_.data();
                if (want_b[i] && fd_b_ >= 0) {
                    read_exact(fd_b_, size_b_, global_e * (int64_t) kBBytes, scratch_b_.data(), kBBytes, "B");
                    pb = scratch_b_.data();
                    has_b = true;
                }
                if (stats) ++stats->ssd_reads;
            }

            const bool both = want_b[i] && has_b;
            if (stats) {
                ++stats->cold_experts;
                stats->cold_pairs += toks.size();
                if (both) ++stats->both_plane_evals;
                else ++stats->a_only_evals;
            }

            const int nt = (int) toks.size();
            sub_x.resize((size_t) nt * kDim);
            sub_g.resize((size_t) nt);
            for (int ti = 0; ti < nt; ++ti) {
                std::memcpy(sub_x.data() + (size_t) ti * kDim, xq.data() + (size_t) toks[ti] * kDim, kDim);
                sub_g[ti] = xgain[toks[ti]];
            }
            forge::bitplane::Input<forge::bitplane::Mxfp4> in(sub_x.data(), nt, kDim, kDim, sub_g.data());
            eval_one(pa, pb, both, in, clamp, hid, hq, hgain, eout, pool_threads_, &col_ws_, force_col);

            for (int ti = 0; ti < nt; ++ti) {
                float* dst = out + (size_t) toks[ti] * kDim;
                const float* src = eout.data() + (size_t) ti * kDim;
                const float g = gains[ti];
                for (size_t d = 0; d < kDim; ++d) dst[d] += src[d] * g;
            }
        }
        if (ep_) ep_->done(0);
    }
#else
    CpuColdExpertPool(int, int, int = 0, int = 0, const std::string& = "", const std::string& = "", int = 0) {}
    uint64_t lead() const { return 0; }
    static bool has_avxvnni() { return false; }
    template <class Late>
    uint64_t warm(std::span<const PlaneView>, const Late&) { return 0; }
    void run_layer(int, int, const uint32_t*, const float*, const uint8_t*, const float*, float, float, float*, CpuPoolStats* = nullptr, int = -1) {}
#endif

private:
#if !defined(__HIP_DEVICE_COMPILE__)
    struct WorkerSlot {
        int fd_a = -1;
        int fd_b = -1;
        std::vector<float> hid;
        std::vector<int8_t> hq;
        std::vector<float> hgain;
        std::vector<int8_t> sub_x;
        std::vector<float> sub_g;
        std::vector<float> col_ws;
        std::vector<uint8_t> scratch_a;
        std::vector<uint8_t> scratch_b;
        std::vector<uint8_t> transpose_scratch;
    };

    void ensure_worker_slots(int n) {
        if ((int) worker_slots_.size() >= n) return;
        const size_t old_n = worker_slots_.size();
        worker_slots_.resize((size_t) n);
        for (size_t i = old_n; i < (size_t) n; ++i) {
            if (!path_a_.empty()) {
                if (_sopen_s(&worker_slots_[i].fd_a, path_a_.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0))
                    throw std::runtime_error("cannot open worker experts plane A: " + path_a_);
            }
            if (!path_b_.empty()) {
                if (_sopen_s(&worker_slots_[i].fd_b, path_b_.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0))
                    throw std::runtime_error("cannot open worker experts plane B: " + path_b_);
            }
        }
    }

    static void read_exact(int fd, int64_t file_size, int64_t offset, uint8_t* dst, size_t bytes, const char* plane) {
        if (fd < 0) throw std::runtime_error(std::string("expert plane ") + plane + " file is not open");
        if (offset < 0 || offset + (int64_t) bytes > file_size) {
            throw std::runtime_error(std::string("expert plane ") + plane + " out of bounds: off=" +
                                     std::to_string(offset) + " bytes=" + std::to_string(bytes) +
                                     " file_size=" + std::to_string(file_size));
        }
        if (_lseeki64(fd, offset, SEEK_SET) < 0) {
            throw std::runtime_error(std::string("expert plane ") + plane + " seek failed: off=" +
                                     std::to_string(offset) + " errno=" + std::to_string(errno));
        }
        size_t done = 0;
        while (done < bytes) {
            const int want = (int) std::min<size_t>(bytes - done, 32u << 20);
            const int got = _read(fd, dst + done, (unsigned) want);
            if (got <= 0) {
                throw std::runtime_error(std::string("expert plane ") + plane + " read failed: off=" +
                                         std::to_string(offset + (int64_t) done) + " want=" + std::to_string(want) +
                                         " got=" + std::to_string(got) + " file_size=" + std::to_string(file_size) +
                                         " errno=" + std::to_string(errno));
            }
            done += (size_t) got;
        }
    }

    int experts_;
    std::string path_a_, path_b_;
    int fd_a_ = -1, fd_b_ = -1;
    int64_t size_a_ = 0, size_b_ = 0;
    int last_folded_ = 0;
    bool disk_col_b_ = false;
    std::unique_ptr<forge::Arena> arena_a_, arena_b_;
    std::vector<uint8_t> slot_a_col_, slot_b_col_;
    std::vector<uint8_t> scratch_a_, scratch_b_;
    std::vector<uint8_t> transpose_scratch_;
    std::vector<float> col_ws_;
    std::vector<float> multi_eout_;
    std::vector<WorkerSlot> worker_slots_;
    std::vector<PlaneView> direct_;
    std::vector<Held> held_;
    std::vector<Piece> col_pieces_;
    std::vector<int> col_starts_;
    std::vector<int32_t> col_start_;
    std::vector<int> list_;
    std::vector<uint32_t> col_dirty_;
    uint32_t col_gen_ = 0u;
    std::vector<int8_t> col_x_;
    std::vector<float> col_gain_;
    std::function<PlaneView(int64_t)> source_;
    forge::ExpertPool* ep_ = nullptr;
    int layer_offset_ = 0;
    ThreadPool pool_threads_;
#endif
};

}
