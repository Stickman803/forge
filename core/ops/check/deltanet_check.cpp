#include "host_check.hpp"
#include "../rdna2_deltanet.cuh"

using namespace forge;
using namespace forge::ops;

namespace check {

static float halved(double v) { return (float) (_Float16) v; }

struct Path {
    std::vector<double> state;
    std::vector<std::vector<float>> raw;
};

template <class D, int B, int P, int ZP, Act GATE>
static void recur(const std::string& name, int launches, bool tree, uint64_t original) {
    uint64_t fingerprint = 14695981039346656037ull;
    const auto record = [&](const auto& buf) {
        for (size_t i = 0; i < buf.n; ++i) {
            fingerprint ^= __builtin_bit_cast(u32, buf.p[i]);
            fingerprint *= 1099511628211ull;
        }
    };
    constexpr int S = D::S, VH = D::VH, KH = D::KH, ROW = D::ROW, LOG = D::LOG;
    Buf<float> taps((size_t) ROW * kTaps), dt(rng.normal(VH)), rate(VH), gamma(rng.normal(S)), state(rng.normal(D::state_words(), 0.05f)), past(D::past_words()), logd(D::log_delta_words(), 0xff), logc((size_t) VH * LOG, 0xff);
    Buf<u32> half(D::half_words()), logk(D::log_key_words(), 0xff);
    for (int c = 0; c < ROW; ++c)
        for (int i = 0; i < kTaps; ++i) taps[(size_t) c * kTaps + i] = 0.3f * rng.n() + (i == kHistory ? 1.f : 0.f);
    for (int h = 0; h < VH; ++h) rate[h] = -0.02f - 0.1f * rng.f();
    for (size_t i = 0; i < (size_t) kHistory * ROW; ++i) past[i] = rng.n();
    for (int h = 0; h < VH; ++h)
        for (int col = 0; col < S; ++col)
            for (int i = 0; i < S; i += 2)
                half[(size_t) ((h * 2 + i / (S / 2)) * S + col) * D::HP + i % (S / 2) / 2] = pack_half(state[(size_t) (h * S + col) * S + i], state[(size_t) (h * S + col) * S + i + 1]);
    const float eps = 1e-6f, gain = 1.f / std::sqrt((float) S);

    Path root;
    root.state.assign(state.p, state.p + state.n);
    for (int i = 0; i < kHistory; ++i) root.raw.emplace_back(past.p + (size_t) i * ROW, past.p + (size_t) (i + 1) * ROW);
    std::vector<Path> node((size_t) LOG);
    std::vector<int> up((size_t) LOG, -1);
    std::vector<u32> trail((size_t) LOG, 0);
    int used = 0, tip = -1;
    Worst worst, folded;
    double off = 0, all = 0;
    const auto history = [&](int s) {
        u32 r = 0;
        int codes[kHistory], n = 0;
        for (int at = s; at >= 0 && n < kHistory; at = up[(size_t) at]) codes[n++] = kHistory + at;
        for (int k = kHistory - 1; n < kHistory; --k) codes[n++] = k;
        for (int i = 0; i < kHistory; ++i) r |= (u32) codes[kHistory - 1 - i] << (8 * i);
        return r;
    };

    for (int run = 0; run < launches; ++run) {
        if (used + B > LOG) {
            const u32 path = trail[(size_t) tip], before = history(tip);
            Buf<float> st_c(state.n), past_c(past.n);
            Buf<u32> half_c(half.n);
            std::memcpy(st_c.p, state.p, state.n * sizeof(float));
            std::memcpy(past_c.p, past.p, past.n * sizeof(float));
            std::memcpy(half_c.p, half.p, half.n * sizeof(u32));
            lanes::run(VH, S, [&] { k_delta_fold<D>(state, past, logc, half, logk, logd, path, before); }, rng.u());
            lanes::run(delta_fold_coal_jobs<D>(), 256, [&] { k_delta_fold_coal<D>(st_c, past_c, logc, half_c, logk, logd, path, before); }, 1u);
            int coal_neq = 0;
            for (size_t i = 0; i < state.n; ++i) coal_neq += __builtin_bit_cast(u32, state[i]) != __builtin_bit_cast(u32, st_c[i]);
            for (size_t i = 0; i < half.n; ++i) coal_neq += half[i] != half_c[i];
            for (size_t i = 0; i < past.n; ++i) coal_neq += __builtin_bit_cast(u32, past[i]) != __builtin_bit_cast(u32, past_c[i]);
            expect(name + ": fold_coal bit-exact", coal_neq == 0, std::to_string(coal_neq) + " diffs");
            lanes::run(VH, 32, [&] { k_delta_rebase<D>(logc, path); }, rng.u());
            root = node[(size_t) tip];
            for (size_t i = 0; i < state.n; ++i) folded.see(state[i], root.state[i]);
            used = 0;
            tip = -1;
        }
        Buf<float> part(rng.normal((size_t) P * B * ROW)), xs(B), zpart(rng.normal((size_t) ZP * B * VH * S)), zxs(B), ab(rng.normal((size_t) B * 2 * VH)), out((size_t) B * VH * S);
        Buf<u32> prev(B), seen(B), anc(B), slot(B);
        std::vector<int> parent((size_t) B, -1);
        for (int b = 0; b < B; ++b) {
            xs[b] = 0.5f + rng.f();
            zxs[b] = 0.5f + rng.f();
            parent[(size_t) b] = b == 0 ? -1 : tree ? rng.below(b + 1) - 1 : b - 1;
            const int p = parent[(size_t) b];
            seen[b] = tip >= 0 ? trail[(size_t) tip] : 0u;
            anc[b] = p >= 0 ? anc[p] | 1u << p : 0u;
            slot[b] = (u32) (used + b);
            int codes[kHistory], n = 0;
            for (int at = p; at >= 0 && n < kHistory; at = parent[(size_t) at]) codes[n++] = (int) kFromWindow + at;
            for (int at = tip; at >= 0 && n < kHistory; at = up[(size_t) at]) codes[n++] = kHistory + at;
            for (int k = kHistory - 1; n < kHistory; --k) codes[n++] = k;
            prev[b] = 0;
            for (int i = 0; i < kHistory; ++i) prev[b] |= (u32) codes[kHistory - 1 - i] << (8 * i);
        }
        lanes::run(VH, D::WV * 32, [&] { k_delta<D, B, P, ZP, GATE>(part, xs, zpart, zxs, ab, taps, dt, rate, gamma, half, prev, seen, anc, slot, past, logd, logc, out, logk, eps, gain); }, rng.u());

        record(out);
        record(logd);
        record(logk);
        record(logc);
        record(past);
        if (!used) {
            record(state);
            record(half);
        }

        for (int b = 0; b < B; ++b) {
            const int p = parent[(size_t) b], to = used + b;
            Path at = p >= 0 ? node[(size_t) (used + p)] : tip >= 0 ? node[(size_t) tip] : root;
            up[(size_t) to] = p >= 0 ? used + p : tip;
            trail[(size_t) to] = (up[(size_t) to] >= 0 ? trail[(size_t) up[(size_t) to]] : 0u) | 1u << to;
            std::vector<float> x((size_t) ROW);
            for (int c = 0; c < ROW; ++c) {
                for (int q = 0; q < P; ++q) x[(size_t) c] += part[(size_t) (q * B + b) * ROW + c];
                x[(size_t) c] *= xs[b];
            }
            at.raw.push_back(x);
            const size_t n = at.raw.size();
            std::vector<double> y((size_t) ROW);
            for (int c = 0; c < ROW; ++c) {
                double v = 0;
                for (int i = 0; i < kTaps; ++i) v += (double) at.raw[n - kTaps + (size_t) i][(size_t) c] * taps[(size_t) c * kTaps + i];
                y[(size_t) c] = v / (1 + std::exp(-v));
            }
            for (int g = 0; g < 2 * KH; ++g) {
                double ss = eps;
                for (int i = 0; i < S; ++i) ss += y[(size_t) (g * S + i)] * y[(size_t) (g * S + i)];
                for (int i = 0; i < S; ++i) y[(size_t) (g * S + i)] = halved(y[(size_t) (g * S + i)] / std::sqrt(ss));
            }
            for (int h = 0; h < VH; ++h) {
                const double *q = &y[(size_t) D::key_head(h) * S], *k = &y[(size_t) (KH + D::key_head(h)) * S], *v = &y[(size_t) (2 * KH + h) * S];
                const double decay = std::exp(rate[h] * std::log1p(std::exp((double) ab[(size_t) b * 2 * VH + h] + dt[h]))), beta = 1 / (1 + std::exp(-(double) ab[(size_t) (b * 2 + 1) * VH + h]));
                std::vector<double> o((size_t) S);
                double ss = 0;
                for (int c = 0; c < S; ++c) {
                    double* s = &at.state[(size_t) (h * S + c) * S];
                    double r = 0;
                    for (int i = 0; i < S; ++i) r += (s[i] *= decay) * k[i];
                    const double d = (v[c] - r) * beta;
                    for (int i = 0; i < S; ++i) o[(size_t) c] += (s[i] += k[i] * d) * q[i];
                    o[(size_t) c] *= gain;
                    ss += o[(size_t) c] * o[(size_t) c];
                }
                for (int c = 0; c < S; ++c) {
                    double z = 0;
                    for (int g = 0; g < ZP; ++g) z += zpart[(size_t) ((g * B + b) * VH + h) * S + c];
                    z *= zxs[b];
                    const double gate = GATE == Act::Sigmoid ? 1 / (1 + std::exp(-z)) : z / (1 + std::exp(-z)), want = o[(size_t) c] / std::sqrt(ss / S + eps) * gamma[c] * gate, got = out[(size_t) (b * VH + h) * S + c];
                    worst.see(got, want);
                    off += (got - want) * (got - want);
                    all += want * want;
                }
            }
            node[(size_t) to] = at;
        }
        used += B;
        tip = tree ? used - 1 - rng.below(B) : used - 1;
    }
    expect(name + ": exact output, log, state and history", fingerprint == original, std::to_string(fingerprint));
    Worst whole;
    whole.see(std::sqrt(off / all), 0);
    report(name + ": worst number", worst, 0.03);
    report(name + ": L2 against fp64", whole, 2e-3);
    if (folded.n) report(name + ": folded state", folded, 4e-3);
}

void recurrence() {
    const Rng saved = rng;
    rng = Rng{};
    recur<DeltaShape<4, 2, 128, 24>, 4, 1, 1, Act::Sigmoid>("delta: 4 rows, one path, folds", 9, false, 4575929545038871755ull);
    recur<DeltaShape<4, 2, 128, 24>, 4, 2, 1, Act::Sigmoid>("delta: 4 rows, a tree, folds", 9, true, 17226688872064121217ull);
    recur<DeltaShape<4, 2, 128, 24>, 1, 1, 2, Act::Silu>("delta: one row at a time", 30, false, 1580284285201078614ull);
    recur<DeltaShape<4, 4, 128, 24, KeyMap::Cycle>, 8, 1, 1, Act::Sigmoid>("delta: 8 branches", 4, true, 16939783646295233246ull);
    recur<DeltaShape<4, 2, 128, 32>, 16, 1, 1, Act::Sigmoid>("delta: 16 branches", 4, true, 16298091417073160646ull);
    recur<DeltaShape<6, 2, 64, 16, KeyMap::Cycle>, 3, 1, 1, Act::Sigmoid>("delta: heads of 64, keys in turn", 7, true, 929494614477031438ull);
    recur<DeltaShape<48, 16, 128, 24>, 4, 1, 1, Act::Silu>("delta: 48 value heads on 16 keys, silu gate", 2, false, 11914010829389243575ull);
    recur<DeltaShape<24, 8, 128, 24, KeyMap::Cycle>, 4, 1, 1, Act::Silu>("delta: half of 48 heads, keys in turn, silu gate", 2, false, 8900245465659907551ull);
    rng = saved;
}

}
