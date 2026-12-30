#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>
#define FORGE_MO55_TIMED
#include "minicpmo55_engine.hpp"

using namespace forge::minicpmo55;
using forge::u32;

static double cosine(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) ab += (double) a[i] * b[i], aa += (double) a[i] * a[i], bb += (double) b[i] * b[i];
    return ab / std::sqrt(std::max(aa * bb, 1e-300));
}

static void amplify(Engine& e, const char* path) {
    std::vector<float> x(16 * H), out[2], logits[2];
    FILE* f = nullptr;
    if (fopen_s(&f, path, "rb") || !f || fread(x.data(), 4, x.size(), f) != x.size()) throw std::runtime_error("no embeddings");
    fclose(f);
    std::vector<int32_t> pos;
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < 16; ++i) pos.push_back(i);
    std::vector<int8_t> want(16, 1);
    std::mt19937 dice(5);
    std::normal_distribution<float> bell;
    const auto run = [&](float by, int k) {
        std::vector<float> y(x);
        for (float& v : y) v *= 1.f + by * bell(dice);
        out[k].resize(16 * H);
        logits[k].resize((size_t) 16 * e.vocab());
        e.clear();
        e.decode({16, nullptr, y.data(), pos.data(), want.data(), logits[k].data(), out[k].data()});
    };
    run(0, 0);
    for (const float by : {0.f, 1e-7f, 1e-5f, 1e-3f}) {
        run(by, 1);
        double low = 1, body = 1;
        for (int i = 0; i < 16; ++i) low = std::min(low, cosine(&logits[0][(size_t) i * e.vocab()], &logits[1][(size_t) i * e.vocab()], e.vocab())), body = std::min(body, cosine(&out[0][i * H], &out[1][i * H], H));
        printf("input nudged by %g: lowest logits cosine %.6f, lowest hidden cosine %.6f\n", by, low, body);
    }
    e.clear();
}

template <int B> static void parts(Engine& e, int which) {
    Side& s = e.side_[which];
    const Layer &d = s.layers[0], &a = s.layers[3];
    const int pages = (int) e.cells_.pages().size();
    s.card.settle();
    const auto time = [&](const char* name, const std::function<void()>& f) {
        s.card.spent.clear();
        s.card.timed = 40;
        f();
        s.card.timed = 0;
        double us = 0;
        for (const auto& [kernel, t] : s.card.spent) {
            printf("    %7.1f  %.70s\n", t, kernel.c_str());
            us += t;
        }
        printf("  %-12s %7.1f us\n", name, us);
        return us;
    };
    printf("card %d, %d rows\n", which, B);
    const double nm = time("norm", [&] { s.card.run(B, 256, k_norm<B>, s.res, nullptr, nullptr, nullptr, nullptr, d.norm_mix, s.xf, s.X, s.XM); });
    const double dl = time("delta mixer", [&] { s.mix<B>(d, 0, pages); });
    const double at = time("attention", [&] { s.mix<B>(a, 0, pages); });
    const double fd = time("experts", [&] { s.feed<B>(d); });
    printf("  a layer: delta %.1f, attention %.1f; 40 layers %.2f ms\n", dl + 2 * nm + fd, at + 2 * nm + fd, (30 * dl + 10 * at + 40 * (2 * nm + fd)) / 1e3);
}

static void waits_of(Engine& e, int which) {
    Side& s = e.side_[which];
    for (const int rest : {0, 8, 40})
        for (const bool held : {false, true}) {
            double sent = 0, seen = 0;
            for (int k = 0; k < 24; ++k) {
                s.open_door();
                s.card.settle();
                if (held) s.stay();
                if (rest) Sleep((DWORD) rest);
                *(volatile u32*) s.host[0].stamp = 0;
                const int pages = (int) e.cells_.pages().size();
                const double from = clock_now();
                s.pass<1>(0, 1, pages, s.dev[0].x, e.hand_dev_[which][0], {}, false, 7);
                const double at = clock_now();
                s.open_door();
                while (*(const volatile u32*) s.host[0].stamp != 7 && clock_now() - from < .5) _mm_pause();
                if (k >= 4) sent += at - from, seen += clock_now() - from;
            }
            printf("card %d, %d ms after its last pass, %s: sent in %.0f us, seen after %.2f ms\n", which, rest, held ? "held awake" : "left alone", sent / 20 * 1e6, seen / 20 * 1e3);
        }
}

int main(int argc, char** argv) {
    if (argc < 3) return printf("bench_minicpmo55 minicpmo55.pack seen.bin|- [ctx]\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const ForgeMo55Config c{argv[1], argc > 3 ? atoi(argv[3]) : 2048, 0, 0, 0, 1};
        Engine e(c);
        printf("ready in %.1f s\n", e.load_seconds_);
        if (std::string(argv[2]) != "-") amplify(e, argv[2]);
        std::vector<int32_t> pos{0, 0, 0}, token{1000};
        std::vector<float> l((size_t) e.vocab());
        const int8_t want = 1;
        for (int k = 0; k < 40; ++k) {
            pos = {k, k, k};
            e.decode({1, token.data(), nullptr, pos.data(), &want, l.data(), nullptr});
        }
        const double from = clock_now();
        for (int k = 40; k < 100; ++k) {
            pos = {k, k, k};
            e.decode({1, token.data(), nullptr, pos.data(), &want, l.data(), nullptr});
        }
        printf("a word %.2f ms\n", (clock_now() - from) * 1e3 / 60);
        waits_of(e, 0);
        parts<WIDE>(e, 0);
        parts<1>(e, 0);
    } catch (const std::exception& x) {
        printf("%s\n", x.what());
        return 3;
    }
}
