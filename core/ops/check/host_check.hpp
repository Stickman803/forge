#pragma once
#include <hip/hip_runtime.h>

#include <chrono>
#include <string>

namespace check {

struct Rng {
    uint64_t s = 88172645463325252ull;
    uint32_t u() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 16);
    }
    int below(int n) { return (int) (u() % (uint32_t) n); }
    float f() { return (float) (u() & 0xffffffu) / 16777216.f; }
    float n() {
        const double a = f() + 1e-9, b = f();
        return (float) (std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b));
    }
    std::vector<float> normal(size_t n_, float scale = 1.f) {
        std::vector<float> v(n_);
        for (float& x : v) x = scale * n();
        return v;
    }
};
inline Rng rng;
inline int bad = 0;

struct Worst {
    double err = 0;
    size_t at = 0, n = 0;
    void see(double got, double want, double scale = 1.0) {
        const double e = std::isfinite(got) ? std::fabs(got - want) / scale : 1e30;
        if (e > err) {
            err = e;
            at = n;
        }
        ++n;
    }
};
inline void report(const std::string& name, const Worst& w, double limit) {
    const bool ok = w.err <= limit && w.n > 0;
    if (!ok) ++bad;
    printf("%s %-58s worst %.3g (limit %.3g) over %zu\n", ok ? "ok  " : "FAIL", name.c_str(), w.err, limit, w.n);
    fflush(stdout);
}
inline void expect(const std::string& name, bool ok, const std::string& more = "") {
    if (!ok) ++bad;
    printf("%s %-58s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
    fflush(stdout);
}
template <class T> T* aligned(std::vector<uint8_t>& keep, size_t n) {
    keep.assign(n * sizeof(T) + 256, 0);
    return (T*) (((uintptr_t) keep.data() + 255) & ~(uintptr_t) 255);
}
template <class T> struct Buf {
    std::vector<uint8_t> keep;
    T* p;
    size_t n;
    explicit Buf(size_t n_, uint8_t fill = 0) : n(n_) {
        p = aligned<T>(keep, n_);
        memset((void*) p, fill, n_ * sizeof(T));
    }
    Buf(const std::vector<T>& v) : Buf(v.size()) { memcpy((void*) p, v.data(), v.size() * sizeof(T)); }
    operator T*() { return p; }
    T& operator[](size_t i) { return p[i]; }
};
inline int image8(const uint32_t* X, int B, int b, int c) {
    const int idx = c / 32 * 8 + (c % 32 / 8) * 2 + (c & 1);
    return (int) (int8_t) (X[(size_t) idx * B + b] >> (8 * ((c & 7) >> 1)));
}

void norms();
void attention();
void recurrence();
void experts();
void gemm_i4();
void steps();
void split_heads();
void collectives();

}
