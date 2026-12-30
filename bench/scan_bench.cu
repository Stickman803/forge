#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "../core/split_glimmer.cuh"
#include "../exec/glimmer_read128/hip_glimmer_read128.cuh"
#include "../exec/split_scan.cuh"
using namespace forge;
using namespace forge::split;
using namespace forge::split::reading;
namespace read128 = forge::read128;
namespace {
u32 place(u32 slot, int what) { return slot / 8 * 32 + slot % 8 + what * 8; }
void ok(hipError_t e) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorName(e));
    std::exit(2);
}
template <class T> T* put(const std::vector<T>& v) {
    T* p = nullptr;
    ok(hipMalloc(&p, v.size() * sizeof(T) + 4096));
    ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}
constexpr int ROWS = read128::kChunk, SPLITS = 16;
struct Out {
    float* part[2];
    float2* zr[2];
};
std::vector<float> joined(const Out& o, int splits) {
    std::vector<float> all;
    for (int half = 0; half < 2; ++half) {
        std::vector<float> p((size_t) SPLITS * ROWS * QH * HD);
        std::vector<float2> z((size_t) SPLITS * ROWS * QH);
        ok(hipMemcpy(p.data(), o.part[half], p.size() * 4, hipMemcpyDeviceToHost));
        ok(hipMemcpy(z.data(), o.zr[half], z.size() * 8, hipMemcpyDeviceToHost));
        for (int i = 0; i < ROWS * QH; ++i) {
            float top = -1e30f, sum = 0;
            for (int s = 0; s < splits; ++s) top = std::max(top, z[(size_t) s * ROWS * QH + i].y);
            std::vector<float> y(HD);
            for (int s = 0; s < splits; ++s) {
                const float2 t = z[(size_t) s * ROWS * QH + i];
                const float k = t.x > 0 ? std::exp2(t.y - top) : 0.f;
                sum += k * t.x;
                for (int d = 0; d < HD; ++d) y[d] += k * p[((size_t) s * ROWS * QH + i) * HD + d];
            }
            for (float v : y) all.push_back(v / sum);
        }
    }
    return all;
}
}
int main() {
    constexpr int POOL = 1200, RING = 2176;
    std::mt19937 rng(7);
    const auto bytes = [&](size_t words) {
        std::vector<u32> v(words);
        for (u32& x : v) {
            const u32 r = rng();
            for (int i = 0; i < 4; ++i) x = x << 8 | (u32) (uint8_t) (int8_t) ((int) (r >> 8 * i & 255) % 101 - 50);
        }
        return v;
    };
    u32 *k[2], *v[2], *q[2];
    float *meta[2], *qf[2];
    Out a{}, c{};
    for (int h = 0; h < 2; ++h) {
        k[h] = put(bytes((size_t) POOL * PAGE * 32));
        v[h] = put(bytes((size_t) POOL * PAGE * 32));
        q[h] = put(bytes((size_t) ROWS * QH * 32));
        std::vector<float> m((size_t) POOL * PAGE * 4), f((size_t) ROWS * QH);
        for (int s = 0; s < POOL * PAGE; ++s) {
            const float big = 0.5f + (rng() % 1000) / 500.f;
            m[place(s, 0)] = (1.f + (rng() % 100) / 100.f) / 127.f;
            m[place(s, 1)] = std::log2(big);
            m[place(s, 2)] = 127.f / big;
        }
        for (float& x : f) x = 0.02f + (rng() % 1000) / 20000.f;
        meta[h] = put(m);
        qf[h] = put(f);
        for (Out* o : {&a, &c}) {
            o->part[h] = put(std::vector<float>((size_t) SPLITS * ROWS * QH * HD));
            o->zr[h] = put(std::vector<float2>((size_t) SPLITS * ROWS * QH));
        }
    }
    std::vector<u32> table(POOL);
    for (int i = 0; i < POOL; ++i) table[i] = (u32) (i * 7 % POOL);
    u32* const pages = put(table);
    hipStream_t st = nullptr;
    ok(hipStreamCreate(&st));
    const auto race = [&](const char* name, auto go) {
        go();
        ok(hipStreamSynchronize(st));
        double best = 1e9;
        for (int r = 0; r < 4; ++r) {
            const auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) go();
            ok(hipStreamSynchronize(st));
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 20);
        }
        std::printf("  %-22s %.4f ms\n", name, best);
        std::fflush(stdout);
        return best;
    };
    const auto check = [&](int s0, int s1) {
        const std::vector<float> x = joined(a, s0), y = joined(c, s1);
        double err = 0, all = 0, worst = 0;
        for (size_t i = 0; i < x.size(); i += HD) {
            double e = 0, n = 0;
            for (int d = 0; d < HD; ++d) e += (x[i + d] - y[i + d]) * (x[i + d] - y[i + d]), n += x[i + d] * x[i + d];
            err += e, all += n, worst = std::max(worst, std::sqrt(e / n));
        }
        std::printf("  apart: %.5f of the size, the worst row %.5f\n", std::sqrt(err / all), worst);
        std::fflush(stdout);
    };
    u32 *fours[2], *tiles[2];
    float *notes[2], *mean[2];
    for (int h = 0; h < 2; ++h) {
        tiles[h] = put(std::vector<u32>((size_t) POOL * PAGE * HD / 4));
        fours[h] = put(std::vector<u32>((size_t) POOL * PAGE * HD / 8));
        notes[h] = put(std::vector<float>((size_t) POOL * PAGE * 4));
        mean[h] = put(std::vector<float>(HD, .05f));
    }
    race("laid out for the far scan", [&] { narrow_values<<<dim3((75000 + ROWS + 63) / 64, 2), 256, 0, st>>>(v[0], meta[0], mean[0], fours[0], notes[0], v[1], meta[1], mean[1], fours[1], notes[1], pages, 0, 75000 + ROWS, k[0], tiles[0], k[1], tiles[1]); });
    for (int count : {2048 + 77, 8192 + 5, 37500, 75000}) {
        std::vector<u32> where(ROWS);
        for (int i = 0; i < ROWS; ++i) where[i] = (u32) (count + i);
        u32* const at = put(where);
        const bool near = count < 4000;
        std::printf("%s %d\n", near ? "near" : "far", count);
        const int s0 = near ? 2 : 8;
        race("read128", [&] {
            if (near) read128::k_read128_flash_i8_pipe_pair<ROWS, true><<<dim3(16, s0, 2), 512, 0, st>>>(k[0], v[0], q[0], meta[0], qf[0], a.part[0], a.zr[0], k[1], v[1], q[1], meta[1], qf[1], a.part[1], a.zr[1], pages, at, ROWS, RING, 2048, POOL, s0);
            else read128::k_read128_flash_i8_pipe_pair<ROWS, false, 4><<<dim3(16, s0, 2), 512, 0, st>>>(k[0], v[0], q[0], meta[0], qf[0], a.part[0], a.zr[0], k[1], v[1], q[1], meta[1], qf[1], a.part[1], a.zr[1], pages, at, ROWS, RING, 2048, POOL, s0);
        });
        for (int s1 : {3, 4, 5, 7, 8, 10, 14, 16}) {
            if (near ? s1 > 11 : s1 < 5) continue;
            const std::string name = "scan, " + std::to_string(s1) + " splits";
            race(name.c_str(), [&] { (near ? scan<true> : scan<false>)<<<dim3(ROWS / SCAN_ROWS * 2, s1, 2), 128, 0, st>>>(k[0], v[0], q[0], meta[0], qf[0], c.part[0], c.zr[0], k[1], v[1], q[1], meta[1], qf[1], c.part[1], c.zr[1], pages, at, ROWS, RING, 2048, s1, nullptr, nullptr); });
            check(s0, s1);
            if (near) continue;
            race((name + ", 4 bits").c_str(), [&] { scan<false, true><<<dim3(ROWS / SCAN_ROWS * 2, s1, 2), 128, 0, st>>>(tiles[0], fours[0], q[0], notes[0], qf[0], c.part[0], c.zr[0], tiles[1], fours[1], q[1], notes[1], qf[1], c.part[1], c.zr[1], pages, at, ROWS, RING, 2048, s1, mean[0], mean[1]); });
            check(s0, s1);
        }
    }
    std::printf("SCAN_BENCH DONE\n");
    std::fflush(stdout);
    std::_Exit(0);
}
