#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

typedef uint32_t u32;
typedef uint64_t u64;

#define CK(x)                                                                                  \
    do {                                                                                       \
        const hipError_t e_ = (x);                                                             \
        if (e_ != hipSuccess) {                                                                \
            std::printf("FAIL %s line %d: %d %s\n", #x, __LINE__, (int) e_, hipGetErrorString(e_)); \
            std::fflush(stdout);                                                               \
            std::_Exit(2);                                                                     \
        }                                                                                      \
    } while (0)

enum { X_OK = 0, X_HIP = 2, X_TIMEOUT = 3, X_STOPPED = 5, X_REFUSED = 6, X_WRONG = 7, X_TURN = 8 };

inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline bool turn_over() {
    static const char* f = std::getenv("FORGE_STOP_FILE");
    static const double until = [] { const char* t = std::getenv("FORGE_UNTIL_TS"); return t ? std::atof(t) : 0.0; }();
    if (f) {
        if (FILE* h = std::fopen(f, "rb")) {
            std::fclose(h);
            return true;
        }
    }
    return until > 0 && (double) std::time(nullptr) > until - 5;
}
inline void finish(hipStream_t st, const char* what, double limit = 8.0) {
    const double t = now();
    for (;;) {
        const hipError_t e = hipStreamQuery(st);
        if (e == hipSuccess) return;
        if (e != hipErrorNotReady) CK(e);
        if (now() - t > limit) {
            std::printf("TIMEOUT waiting for %s after %.1f s\n", what, limit);
            std::fflush(stdout);
            std::_Exit(X_TIMEOUT);
        }
    }
}
inline u32 rs = 0x1234567u;
inline u32 rnd() {
    rs ^= rs << 13;
    rs ^= rs >> 17;
    rs ^= rs << 5;
    return rs;
}
template <class T> inline T* dev_alloc(size_t n) {
    T* p = nullptr;
    CK(hipMalloc((void**) &p, n * sizeof(T)));
    return p;
}
__device__ __forceinline__ u32 mix(u32 x, u32 seed) {
    u32 h = x * 0x9e3779b9u + seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}
inline double mean_of(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return s / (double) std::max<size_t>(1, v.size());
}
inline double span_of(const std::vector<double>& v) { return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()) - *std::min_element(v.begin(), v.end()); }
template <class T> inline std::vector<T> get(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}
template <class Hand, class Forge> inline void race(const char* slice, double secs, Hand&& run_hand, Forge&& run_forge) {
    const double t0 = now();
    std::vector<double> h, f;
    const char* order = "hffh";
    for (int k = 0; !turn_over(); ++k) {
        const bool hand = order[k % 4] == 'h';
        const double us = hand ? run_hand() : run_forge();
        (hand ? h : f).push_back(us);
        std::printf("J {\"slice\": \"%s\", \"arm\": \"%s\", \"us_per_layer\": %.2f}\n", slice, hand ? "hand" : "forge", us);
        std::fflush(stdout);
        if (k % 4 == 3 && now() - t0 > secs) break;
    }
    const double mh = mean_of(h), mf = mean_of(f), ratio = mh > 0 ? mf / mh : 0;
    std::printf("V {\"slice\": \"%s\", \"hand_us\": %.2f, \"hand_spread\": %.2f, \"forge_us\": %.2f, \"forge_spread\": %.2f, \"ratio\": %.4f, \"verdict\": \"%s\"}\n", slice, mh, span_of(h), mf, span_of(f), ratio,
                h.size() < 2 || f.size() < 2 ? "too few runs" : ratio <= 1.05 ? "within 5% of the hand-written engine" : ratio > 1.10 ? "over 10% behind: counts against the one-engine idea" : "5-10% behind");
}
