#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "forge_minicpmo55_abi.h"

enum Step : int32_t { END, DECODE_TOKENS, DECODE_EMBEDDINGS, REMOVE, SHIFT, WHOLE };
static FILE* in = nullptr;
static void take(void* p, size_t n) {
    if (fread(p, 1, n, in) != n) {
        printf("the reference file is short\n");
        exit(4);
    }
}
static int32_t word() {
    int32_t v;
    take(&v, 4);
    return v;
}
template <class T> static std::vector<T> many(size_t n) {
    std::vector<T> v(n);
    take(v.data(), n * sizeof(T));
    return v;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int best(const float* l, int n) { return (int) (std::max_element(l, l + n) - l); }
static double cosine(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) ab += (double) a[i] * b[i], aa += (double) a[i] * a[i], bb += (double) b[i] * b[i];
    return ab / std::sqrt(std::max(aa * bb, 1e-300));
}
static double cost_of(const float* l, int n, int token) {
    const float top = l[best(l, n)];
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += std::exp((double) l[i] - top);
    return std::log(sum) + top - l[token];
}
static double divergence(const float* p, const float* q, int n) {
    const float tp = p[best(p, n)], tq = q[best(q, n)];
    double zp = 0, zq = 0, d = 0;
    for (int i = 0; i < n; ++i) zp += std::exp((double) p[i] - tp), zq += std::exp((double) q[i] - tq);
    const double lp = std::log(zp) + tp, lq = std::log(zq) + tq;
    for (int i = 0; i < n; ++i) d += std::exp(p[i] - lp) * ((p[i] - lp) - (q[i] - lq));
    return d;
}

struct Api {
    HMODULE dll;
    template <class F> F* find(const char* name) const {
        F* const f = (F*) (void*) GetProcAddress(dll, name);
        if (!f) {
            printf("%s is not in the DLL\n", name);
            exit(3);
        }
        return f;
    }
};

int main(int argc, char** argv) {
    if (argc < 4) return printf("parity_minicpmo55 engine.dll minicpmo55.pack reference.bin [ctx] [speed tries]\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    const Api api{LoadLibraryExA(argv[1], nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)};
    if (!api.dll) return printf("cannot load %s (%lu)\n", argv[1], GetLastError()), 3;
    const auto create = api.find<decltype(forge_mo55_create)>("forge_mo55_create");
    const auto destroy = api.find<decltype(forge_mo55_destroy)>("forge_mo55_destroy");
    const auto info = api.find<decltype(forge_mo55_info)>("forge_mo55_info");
    const auto run = api.find<decltype(forge_mo55_decode)>("forge_mo55_decode");
    const auto clear = api.find<decltype(forge_mo55_clear)>("forge_mo55_clear");
    const auto drop = api.find<decltype(forge_mo55_kv_remove)>("forge_mo55_kv_remove");
    const auto shift = api.find<decltype(forge_mo55_kv_shift)>("forge_mo55_kv_shift");
    const auto save = api.find<decltype(forge_mo55_state_save)>("forge_mo55_state_save");
    const auto load = api.find<decltype(forge_mo55_state_load)>("forge_mo55_state_load");
    const auto stats = api.find<decltype(forge_mo55_stats)>("forge_mo55_stats");
    char why[512] = {};
    const auto need = [&](int rc, const char* what) {
        if (!rc) return;
        printf("%s: %d %s\n", what, rc, why);
        exit(5);
    };
    ForgeMo55Config c{argv[2], argc > 4 ? atoi(argv[4]) : 2048, 0, 0, 0, 2};
    void* e = nullptr;
    need(create(&c, &e, why, sizeof why), "create");
    ForgeMo55Info i{};
    need(info(e, &i), "info");
    printf("engine: split %d of %d, ctx %d, %.2f + %.2f GiB, ready in %.1f s\n", i.split, i.layers, i.ctx, i.bytes_first / 1073741824., i.bytes_second / 1073741824., i.load_seconds);
    if (fopen_s(&in, argv[3], "rb") || !in) return printf("cannot open %s\n", argv[3]), 4;
    const int V = word(), W = word();
    if (V != i.vocab || W != i.width) return printf("the reference is of another model\n"), 4;
    int rows = 0, same = 0, bad = 0;
    double low = 1, low_hidden = 1, widest = 0, regret = 0;
    std::vector<float> logits, hidden, again;
    for (int step; (step = word()) != END;) {
        if (step == REMOVE) {
            const int a = word(), b = word();
            need(drop(e, a, b, why, sizeof why), "remove");
            printf("remove [%d, %d)\n", a, b);
            continue;
        }
        if (step == SHIFT) {
            const int a = word(), b = word(), by = word();
            need(shift(e, a, b, by, why, sizeof why), "shift");
            printf("shift [%d, %d) by %d\n", a, b, by);
            continue;
        }
        const int n = word();
        if (step == WHOLE) {
            const auto tokens = many<int32_t>(n), top = many<int32_t>(n);
            const auto cost = many<float>(n);
            double ours = 0, theirs = 0;
            int hit = 0;
            for (int at = 0; at < n; at += 64) {
                const int m = std::min(64, n - at);
                std::vector<int32_t> pos;
                for (int a = 0; a < 3; ++a)
                    for (int k = 0; k < m; ++k) pos.push_back(at + k);
                std::vector<int8_t> want(m, 1);
                logits.resize((size_t) m * V);
                const ForgeMo55Batch b{m, tokens.data() + at, nullptr, pos.data(), want.data(), logits.data(), nullptr};
                need(run(e, &b, why, sizeof why), "decode");
                for (int k = 0; k < m; ++k) {
                    const float* l = logits.data() + (size_t) k * V;
                    hit += best(l, V) == top[at + k];
                    if (at + k + 1 < n) ours += cost_of(l, V, tokens[at + k + 1]), theirs += cost[at + k];
                }
            }
            printf("long: %d tokens, same best word %.2f%%, loss a word %.4f against %.4f\n", n, 100. * hit / n, ours / (n - 1), theirs / (n - 1));
            bad += std::fabs(ours - theirs) / (n - 1) > .03 || hit < n * .93;
            continue;
        }
        std::vector<int32_t> tokens;
        std::vector<float> seen;
        if (step == DECODE_TOKENS) tokens = many<int32_t>(n);
        else seen = many<float>((size_t) n * W);
        const auto pos = many<int32_t>((size_t) n * 3);
        const auto want_logits = many<float>((size_t) n * V), want_hidden = many<float>((size_t) n * W);
        std::vector<int8_t> want(n, 1);
        logits.assign((size_t) n * V, 0.f);
        hidden.assign((size_t) n * W, 0.f);
        const ForgeMo55Batch b{n, tokens.empty() ? nullptr : tokens.data(), seen.empty() ? nullptr : seen.data(), pos.data(), want.data(), logits.data(), hidden.data()};
        need(save(e, 0, why, sizeof why), "save");
        const double from = now();
        need(run(e, &b, why, sizeof why), "decode");
        const double spent = now() - from;
        double worst = 1, worst_hidden = 1, most = 0;
        int hit = 0;
        for (int k = 0; k < n; ++k) {
            const float *a = logits.data() + (size_t) k * V, *r = want_logits.data() + (size_t) k * V;
            hit += best(a, V) == best(r, V);
            regret = std::max(regret, (double) r[best(r, V)] - r[best(a, V)]);
            worst = std::min(worst, cosine(a, r, V));
            worst_hidden = std::min(worst_hidden, cosine(hidden.data() + (size_t) k * W, want_hidden.data() + (size_t) k * W, W));
            most = std::max(most, divergence(r, a, V));
        }
        printf("%s %d rows at %d: best word %d/%d, logits cosine %.5f, hidden cosine %.5f, KL %.4f, %.2f s\n", seen.empty() ? "tokens" : "embeddings", n, pos[0], hit, n, worst, worst_hidden, most, spent);
        rows += n;
        same += hit;
        low = std::min(low, worst);
        low_hidden = std::min(low_hidden, worst_hidden);
        widest = std::max(widest, most);
        if (n == 1) {
            again = logits;
            need(load(e, 0, why, sizeof why), "load");
            need(drop(e, pos[0], -1, why, sizeof why), "remove the row");
            need(run(e, &b, why, sizeof why), "decode again");
            const bool equal = !std::memcmp(again.data(), logits.data(), again.size() * 4);
            printf("  saved state, row taken back and run again: %s\n", equal ? "bit for bit the same" : "DIFFERENT");
            bad += !equal;
        }
    }
    fclose(in);
    if (rows) {
        printf("all: best word %d/%d, lowest logits cosine %.5f, lowest hidden cosine %.5f, highest KL %.4f, a differing best word was at most %.2f behind\n", same, rows, low, low_hidden, widest, regret);
        bad += low < .985 || low_hidden < .97 || widest > .15 || regret > 1.5;
    }
    if (argc > 5 && atoi(argv[5]) > 0) {
        need(clear(e, why, sizeof why), "clear");
        const int tries = atoi(argv[5]);
        std::vector<float> one((size_t) V), body((size_t) W);
        int32_t token = 1000;
        const int8_t want = 1;
        double spent = 0;
        for (int k = 0; k < tries + 8; ++k) {
            const int32_t pos[3] = {k, k, k};
            const ForgeMo55Batch b{1, &token, nullptr, pos, &want, one.data(), body.data()};
            const double from = now();
            need(run(e, &b, why, sizeof why), "decode");
            if (k >= 8) spent += now() - from;
            token = best(one.data(), V);
        }
        std::vector<int32_t> tokens(128), pos;
        for (int k = 0; k < 128; ++k) tokens[k] = 1000 + k;
        for (int a = 0; a < 3; ++a)
            for (int k = 0; k < 128; ++k) pos.push_back(tries + 8 + k);
        std::vector<int8_t> last(128, 0);
        last[127] = 1;
        const ForgeMo55Batch b{128, tokens.data(), nullptr, pos.data(), last.data(), one.data(), nullptr};
        const double from = now();
        need(run(e, &b, why, sizeof why), "prefill");
        printf("speed: %.2f ms a word (%.0f words/s) over %d, prefill %.0f words/s\n", 1e3 * spent / tries, tries / spent, tries, 128 / (now() - from));
    }
    ForgeMo55Stats s{};
    need(stats(e, &s), "stats");
    printf("%lld passes, %lld rows, %lld launches\n%s\n", (long long) s.passes, (long long) s.rows, (long long) s.launches, bad ? "PARITY FAILED" : "PARITY OK");
    destroy(e);
    return bad ? 1 : 0;
}
