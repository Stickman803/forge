#include "host_check.hpp"
#include "../rdna2_kda.cuh"

using namespace forge;
using namespace forge::ops;
using check::Buf;
using check::rng;
using check::Worst;

namespace {

constexpr float kEpsKey = 1e-6f, kEpsOut = 1e-5f;

struct Real {
    int rows = 0;
    std::vector<float> part, fpart, zpart, beta, taps, dt, rate, gamma, out, state;
};
Real real;

struct Inputs {
    std::vector<float> taps, dt, rate, gamma;
    float bound = 0.f;
    bool real = false;
};
struct Rows {
    std::vector<float> part, fpart, zpart, beta, scale;
};
struct Path {
    std::vector<double> state;
    std::vector<std::vector<double>> raw;
};
struct Score {
    double off = 0, all = 0;
    void see(double got, double want) {
        if (!std::isfinite(got)) off += 1e30;
        off += (got - want) * (got - want);
        all += want * want;
    }
    double rel() const { return std::sqrt(off / (all > 0 ? all : 1)); }
};

template <class D> Inputs made() {
    Inputs m;
    m.taps.resize((size_t) D::ROW * kTaps);
    for (int c = 0; c < D::ROW; ++c)
        for (int i = 0; i < kTaps; ++i) m.taps[(size_t) c * kTaps + i] = 0.3f * rng.n() + (i == kHistory ? 1.f : 0.f);
    m.dt = rng.normal((size_t) D::VH * D::K, 2.f);
    m.gamma = rng.normal(D::V);
    for (int h = 0; h < D::VH; ++h) m.rate.push_back(D::DECAY == Decay::Softplus ? -0.02f - 0.3f * rng.f() : 0.5f + rng.f());
    m.bound = D::DECAY == Decay::Bounded ? -5.f : 0.f;
    return m;
}
template <class D> Rows drawn(const Inputs& m, int B, int P, int FP, int ZP, int at) {
    Rows r;
    if (m.real) {
        const auto cut = [&](const std::vector<float>& v, size_t w) { return std::vector<float>(v.begin() + (long long) (at * w), v.begin() + (long long) ((at + B) * w)); };
        r = {cut(real.part, D::ROW), cut(real.fpart, (size_t) D::VH * D::K), cut(real.zpart, (size_t) D::VH * D::V), cut(real.beta, D::VH), std::vector<float>((size_t) B * 3, 1.f)};
    } else {
        r = {rng.normal((size_t) P * B * D::ROW), rng.normal((size_t) FP * B * D::VH * D::K, 1.5f), rng.normal((size_t) ZP * B * D::VH * D::V), rng.normal((size_t) B * D::VH), std::vector<float>((size_t) B * 3)};
        for (float& x : r.scale) x = 0.5f + rng.f();
    }
    return r;
}

template <class D> std::vector<double> oracle(Path& at, const Inputs& m, const Rows& r, int B, int P, int FP, int ZP, int b) {
    constexpr int K = D::K, V = D::V, KH = D::KH, VH = D::VH, ROW = D::ROW;
    std::vector<double> x((size_t) ROW), y((size_t) ROW), out((size_t) VH * V);
    for (int c = 0; c < ROW; ++c) {
        for (int p = 0; p < P; ++p) x[(size_t) c] += r.part[(size_t) (p * B + b) * ROW + c];
        x[(size_t) c] *= r.scale[(size_t) b];
    }
    at.raw.push_back(x);
    const size_t n = at.raw.size();
    for (int c = 0; c < ROW; ++c) {
        double v = 0;
        for (int i = 0; i < kTaps; ++i) v += at.raw[n - kTaps + (size_t) i][(size_t) c] * m.taps[(size_t) c * kTaps + i];
        y[(size_t) c] = v / (1 + std::exp(-v));
    }
    for (int g = 0; g < 2 * KH; ++g) {
        double ss = kEpsKey;
        for (int i = 0; i < K; ++i) ss += y[(size_t) (g * K + i)] * y[(size_t) (g * K + i)];
        for (int i = 0; i < K; ++i) y[(size_t) (g * K + i)] /= std::sqrt(ss);
    }
    for (int h = 0; h < VH; ++h) {
        const double *q = &y[(size_t) D::key_head(h) * K], *k = &y[(size_t) (KH + D::key_head(h)) * K], *v = &y[(size_t) (2 * KH * K + h * V)];
        const double beta = 1 / (1 + std::exp(-(double) r.beta[(size_t) b * VH + h]));
        std::vector<double> fade((size_t) K), o((size_t) V);
        for (int i = 0; i < K; ++i) {
            double f = 0;
            for (int p = 0; p < FP; ++p) f += r.fpart[(size_t) ((p * B + b) * VH + h) * K + i];
            f = f * r.scale[(size_t) (B + b)] + m.dt[(size_t) h * K + i];
            fade[(size_t) i] = D::DECAY == Decay::Softplus ? std::exp(m.rate[(size_t) h] * std::log1p(std::exp(f))) : std::exp(m.bound / (1 + std::exp(-m.rate[(size_t) h] * f)));
        }
        double ss = 0;
        for (int c = 0; c < V; ++c) {
            double *s = &at.state[(size_t) (h * V + c) * K], t = 0;
            for (int i = 0; i < K; ++i) t += (s[i] *= fade[(size_t) i]) * k[i];
            const double d = (v[c] - t) * beta;
            for (int i = 0; i < K; ++i) o[(size_t) c] += (s[i] += k[i] * d) * q[i];
            o[(size_t) c] /= std::sqrt((double) K);
            ss += o[(size_t) c] * o[(size_t) c];
        }
        for (int c = 0; c < V; ++c) {
            double z = 0;
            for (int p = 0; p < ZP; ++p) z += r.zpart[(size_t) ((p * B + b) * VH + h) * V + c];
            z *= r.scale[(size_t) (2 * B + b)];
            out[(size_t) h * V + c] = o[(size_t) c] / std::sqrt(ss / V + kEpsOut) * m.gamma[(size_t) c] / (1 + std::exp(-z));
        }
    }
    return out;
}

template <class D> struct Card {
    Buf<float> taps, dt, rate, gamma, state, past, logd, logc;
    Buf<u32> half, logk;
    float gain = 1.f / std::sqrt((float) D::K);
    explicit Card(const Inputs& m)
        : taps(m.taps), dt(m.dt), rate(m.rate), gamma(m.gamma), state(D::state_words()), past(D::past_words()), logd(D::log_delta_words(), 0xff), logc(D::log_decay_words(), 0xff), half(D::half_words()), logk(D::log_key_words(), 0xff) {
        if (!m.real) {
            for (size_t i = 0; i < state.n; ++i) state[i] = 0.05f * rng.n();
            for (size_t i = 0; i < (size_t) kHistory * D::ROW; ++i) past[i] = rng.n();
        }
        for (int h = 0; h < D::VH; ++h)
            for (int c = 0; c < D::V; ++c)
                for (int i = 0; i < D::K; i += 2) half[kda_half_at<D>(h, c, i)] = pack_half(state[(size_t) (h * D::V + c) * D::K + i], state[(size_t) (h * D::V + c) * D::K + i + 1]);
    }
    Path root() {
        Path p;
        p.state.assign(state.p, state.p + state.n);
        for (int i = 0; i < kHistory; ++i) p.raw.emplace_back(past.p + (size_t) i * D::ROW, past.p + (size_t) (i + 1) * D::ROW);
        return p;
    }
};

struct Log {
    std::vector<int> up;
    std::vector<u32> trail;
    int used = 0, tip = -1;
    explicit Log(int n) : up((size_t) n, -1), trail((size_t) n, 0) {}
    u32 history(int s) const {
        u32 r = 0;
        int codes[kHistory], n = 0;
        for (int at = s; at >= 0 && n < kHistory; at = up[(size_t) at]) codes[n++] = kHistory + at;
        for (int k = kHistory - 1; n < kHistory; --k) codes[n++] = k;
        for (int i = 0; i < kHistory; ++i) r |= (u32) codes[kHistory - 1 - i] << (8 * i);
        return r;
    }
};

template <class D, int B, int P, int FP, int ZP>
void decode(const std::string& name, const Inputs& m, Card<D>& card, Path root, int from, int launches, bool tree) {
    Score out, folded, golden;
    std::vector<Path> node((size_t) D::LOG);
    Log log(D::LOG);
    for (int run = 0; run < launches; ++run) {
        if (log.used + B > D::LOG) {
            const u32 path = log.trail[(size_t) log.tip], before = log.history(log.tip);
            lanes::run(kda_fold_jobs<D>(), 256, [&] { k_kda_fold<D>(card.state, card.past, card.logc, card.half, card.logk, card.logd, path, before); }, rng.u());
            lanes::run(D::VH, D::K, [&] { k_kda_rebase<D>(card.logc, path); }, rng.u());
            root = node[(size_t) log.tip];
            for (size_t i = 0; i < card.state.n; ++i) folded.see(card.state[i], root.state[i]);
            log = Log(D::LOG);
        }
        const Rows r = drawn<D>(m, B, P, FP, ZP, from + run * B);
        Buf<float> part(r.part), fpart(r.fpart), zpart(r.zpart), beta(r.beta), scale(r.scale), got((size_t) B * D::VH * D::V);
        Buf<u32> links((size_t) 4 * B);
        std::vector<int> parent((size_t) B);
        for (int b = 0; b < B; ++b) {
            const int p = parent[(size_t) b] = b == 0 ? -1 : tree ? rng.below(b + 1) - 1 : b - 1;
            links[(size_t) (B + b)] = log.tip >= 0 ? log.trail[(size_t) log.tip] : 0u;
            links[(size_t) (2 * B + b)] = p >= 0 ? links[(size_t) (2 * B + p)] | 1u << p : 0u;
            links[(size_t) (3 * B + b)] = (u32) (log.used + b);
            int codes[kHistory], n = 0;
            for (int at = p; at >= 0 && n < kHistory; at = parent[(size_t) at]) codes[n++] = (int) kFromWindow + at;
            for (int at = log.tip; at >= 0 && n < kHistory; at = log.up[(size_t) at]) codes[n++] = kHistory + at;
            for (int k = kHistory - 1; n < kHistory; --k) codes[n++] = k;
            for (int i = 0; i < kHistory; ++i) links[(size_t) b] |= (u32) codes[kHistory - 1 - i] << (8 * i);
        }
        lanes::run(D::VH, D::WV * 32, [&] {
            k_kda<D, B, P, FP, ZP>(part, fpart, zpart, scale, beta, card.taps, card.dt, card.rate, card.gamma, card.half, links, card.past, card.logd, card.logc, got, card.logk, kEpsKey, kEpsOut, card.gain, m.bound);
        }, rng.u());
        for (int b = 0; b < B; ++b) {
            const int p = parent[(size_t) b], to = log.used + b;
            Path at = p >= 0 ? node[(size_t) (log.used + p)] : log.tip >= 0 ? node[(size_t) log.tip] : root;
            log.up[(size_t) to] = p >= 0 ? log.used + p : log.tip;
            log.trail[(size_t) to] = (log.up[(size_t) to] >= 0 ? log.trail[(size_t) log.up[(size_t) to]] : 0u) | 1u << to;
            const std::vector<double> want = oracle<D>(at, m, r, B, P, FP, ZP, b);
            for (size_t i = 0; i < want.size(); ++i) {
                out.see(got[(size_t) b * want.size() + i], want[i]);
                if (m.real) golden.see(got[(size_t) b * want.size() + i], real.out[(size_t) (from + run * B + b) * want.size() + i]);
            }
            node[(size_t) to] = at;
        }
        log.used += B;
        log.tip = tree ? log.used - 1 - rng.below(B) : log.used - 1;
    }
    check::report(name + ": output, L2 rel to fp64", Worst{out.rel(), 0, 1}, 2e-3);
    if (folded.all > 0) check::report(name + ": folded state, L2 rel", Worst{folded.rel(), 0, 1}, 2e-3);
    if (m.real) check::report(name + ": output against golden.py", Worst{golden.rel(), 0, 1}, 2e-3);
}

template <class D, int P, int FP, int ZP> Path chunk(const std::string& name, const Inputs& m, Card<D>& card, Path root, int from, int T) {
    const Rows r = drawn<D>(m, T, P, FP, ZP, from);
    const size_t t = (size_t) T;
    Buf<float> part(r.part), fpart(r.fpart), zpart(r.zpart), beta(r.beta), scale(r.scale);
    Buf<float> ask(t * D::KH * D::K), key(t * D::KH * D::K), fade(t * D::VH * D::K), val(t * D::VH * D::V), meta(t * D::VH * 2), mid(t * D::VH * D::V), got(t * D::VH * D::V);
    lanes::run(D::VH, 256, [&] { k_kda_prep<D, P, FP>(part, fpart, scale, beta, card.taps, card.dt, card.rate, card.past, ask, key, fade, val, meta, T, kEpsKey, card.gain, m.bound); }, rng.u());
    lanes::run(D::VH * D::BLOCKS, 256, [&] { k_kda_sweep<D>(ask, key, fade, val, meta, card.state, mid, card.half, T); }, rng.u());
    lanes::run((T * D::VH + 7) / 8, 256, [&] { k_kda_out<D, ZP>(mid, zpart, scale.p + 2 * T, card.gamma, got, T, kEpsOut); }, rng.u());
    Score out, state, golden, moved;
    for (int b = 0; b < T; ++b) {
        const std::vector<double> want = oracle<D>(root, m, r, T, P, FP, ZP, b);
        for (size_t i = 0; i < want.size(); ++i) {
            out.see(got[(size_t) b * want.size() + i], want[i]);
            if (m.real) golden.see(got[(size_t) b * want.size() + i], real.out[(size_t) (from + b) * want.size() + i]);
        }
    }
    for (size_t i = 0; i < card.state.n; ++i) state.see(card.state[i], root.state[i]);
    for (int i = 0; i < kHistory; ++i)
        for (int c = 0; c < D::ROW; ++c) moved.see(card.past[(size_t) i * D::ROW + c], root.raw[root.raw.size() - kHistory + (size_t) i][(size_t) c]);
    check::report(name + ": output, L2 rel to fp64", Worst{out.rel(), 0, 1}, 2e-3);
    check::report(name + ": state after, L2 rel", Worst{state.rel(), 0, 1}, 2e-3);
    check::report(name + ": convolution history", Worst{moved.rel(), 0, 1}, 1e-6);
    if (m.real) check::report(name + ": output against golden.py", Worst{golden.rel(), 0, 1}, 2e-3);
    return root;
}

template <class T> void take(FILE* f, std::vector<T>& v, size_t n) {
    v.resize(n);
    if (fread(v.data(), sizeof(T), n, f) != n) {
        printf("FAIL short file\n");
        exit(1);
    }
}

}

int main(int argc, char** argv) {
    using R = KdaShape<4, 4, 128, 128, 24>;
    using Grouped = KdaShape<4, 2, 128, 128, 16>;
    using Ling = KdaShape<4, 4, 128, 128, 24, Decay::Bounded>;
    using Olmo = KdaShape<2, 2, 256, 512, 16>;
    {
        const Inputs m = made<R>();
        { Card<R> c(m); decode<R, 1, 1, 1, 1>("made, 1 row, folds", m, c, c.root(), 0, 60, false); }
        { Card<R> c(m); decode<R, 4, 2, 1, 2>("made, 4 rows, a tree, folds", m, c, c.root(), 0, 14, true); }
        { Card<R> c(m); decode<R, 8, 1, 2, 1>("made, 8 rows, a tree, folds", m, c, c.root(), 0, 7, true); }
        { Card<R> c(m); decode<R, 16, 1, 1, 1>("made, 16 rows, one path, folds", m, c, c.root(), 0, 4, false); }
        for (int T : {2, 5, 64, 128}) {
            Card<R> c(m);
            const Path end = chunk<R, 2, 2, 2>("made, chunk of " + std::to_string(T), m, c, c.root(), 0, T);
            decode<R, 1, 1, 1, 1>("made, decode after that chunk", m, c, end, 0, 30, false);
        }
    }
    {
        const Inputs m = made<Grouped>();
        Card<Grouped> c(m);
        const Path end = chunk<Grouped, 1, 1, 1>("grouped values, chunk of 64", m, c, c.root(), 0, 64);
        decode<Grouped, 4, 1, 1, 1>("grouped values, 4 rows, a tree", m, c, end, 0, 9, true);
    }
    {
        const Inputs m = made<Ling>();
        Card<Ling> c(m);
        const Path end = chunk<Ling, 1, 1, 1>("bounded decay (Ling), chunk of 64", m, c, c.root(), 0, 64);
        decode<Ling, 1, 1, 1, 1>("bounded decay (Ling), 1 row, folds", m, c, end, 0, 30, false);
    }
    {
        const Inputs m = made<Olmo>();
        Card<Olmo> c(m);
        const Path end = chunk<Olmo, 1, 1, 1>("key 256, value 512 (Olmo), chunk of 32", m, c, c.root(), 0, 32);
        decode<Olmo, 1, 1, 1, 1>("key 256, value 512 (Olmo), 1 row, folds", m, c, end, 0, 20, false);
    }
    if (argc > 1) {
        FILE* f = fopen(argv[1], "rb");
        int head[4];
        if (!f || fread(head, 4, 4, f) != 4 || head[1] != KimiKda::VH || head[2] != KimiKda::K || head[3] != KimiKda::V) return printf("FAIL no real layer at %s\n", argv[1]), 1;
        real.rows = head[0];
        const size_t T = (size_t) head[0], W = (size_t) KimiKda::VH * KimiKda::V;
        Inputs m;
        m.real = true;
        take(f, real.part, T * KimiKda::ROW);
        take(f, real.fpart, T * W);
        take(f, real.zpart, T * W);
        take(f, real.beta, T * KimiKda::VH);
        take(f, m.taps, (size_t) KimiKda::ROW * kTaps);
        take(f, m.dt, W);
        take(f, m.rate, KimiKda::VH);
        take(f, m.gamma, KimiKda::V);
        take(f, real.out, T * W);
        take(f, real.state, KimiKda::state_words());
        fclose(f);
        { Card<KimiKda> c(m); decode<KimiKda, 1, 1, 1, 1>("Kimi layer 0, decode 60 tokens", m, c, c.root(), 0, 60, false); }
        { Card<KimiKda> c(m); decode<KimiKda, 4, 1, 1, 1>("Kimi layer 0, 4 rows a pass", m, c, c.root(), 0, 15, false); }
        { Card<KimiKda> c(m); decode<KimiKda, 16, 1, 1, 1>("Kimi layer 0, 16 rows a pass", m, c, c.root(), 0, 10, false); }
        {
            Card<KimiKda> c(m);
            const Path mid = chunk<KimiKda, 1, 1, 1>("Kimi layer 0, chunk of 128", m, c, c.root(), 0, 128);
            decode<KimiKda, 1, 1, 1, 1>("Kimi layer 0, decode after the chunk", m, c, mid, 128, real.rows - 128, false);
        }
    }
    printf("CHECK_KDA: %s, %d failed\n", check::bad ? "FAIL" : "PASS", check::bad);
    return check::bad != 0;
}
