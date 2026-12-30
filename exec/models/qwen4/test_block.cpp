#include "qwen4_kernels.cuh"
#include "chunk.cuh"
#include "block.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace forge::qwen4;
using forge::u32;
using D = DeltaHalf;

struct Kept {
    std::vector<float> state = std::vector<float>(D::state_words()), past = std::vector<float>(D::past_words());
    std::vector<u32> half = std::vector<u32>(D::half_words());
};

static double apart(const std::vector<float>& a, const std::vector<double>& b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) num += (a[i] - b[i]) * (a[i] - b[i]), den += b[i] * b[i];
    return std::sqrt(num / den);
}

int main(int argc, char** argv) {
    const int tiles = argc > 1 ? std::atoi(argv[1]) : 8, passes = argc > 2 ? std::atoi(argv[2]) : 3, T = tiles * B;
    constexpr int S = D::S, VH = D::VH, KH = D::KH, ROW = D::ROW;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    std::vector<float> taps((size_t) ROW * 4), dt(VH), rate(VH), gamma(S), raw((size_t) (T + 7) / 8 * 8 * ROW), xs(T), z((size_t) (T + 7) / 8 * 8 * VH * S), ab((size_t) (T + 7) / 8 * 8 * 2 * VH);
    for (float& v : taps) v = 0.4f * nd(rng);
    for (float& v : dt) v = nd(rng);
    for (float& v : rate) v = -std::exp(0.5f * nd(rng) - 3.f);
    for (float& v : gamma) v = 1.f + 0.1f * nd(rng);
    Kept was, now;
    std::vector<double> state(D::state_words()), past((size_t) 3 * ROW);
    std::vector<float> logd(D::log_delta_words()), logc((size_t) VH * D::LOG), old((size_t) (T + 7) / 8 * 8 * VH * S), got(old.size()), gram((size_t) run_blocks(T) * KH * GRAM), gates((size_t) run_blocks(T) * VH * GATES), qk((size_t) (T + 7) / 8 * 8 * 2 * KH * S), val(old.size()), y(old.size());
    std::vector<u32> logk(D::log_key_words());
    Chain<B> chain;
    Launch run;
    const float gain = 1.f / std::sqrt((float) S);
    double worst = 0;
    for (int p = 0; p < passes; ++p) {
        for (float& v : raw) v = nd(rng);
        for (float& v : xs) v = 1.f;
        for (float& v : z) v = nd(rng);
        for (float& v : ab) v = nd(rng);
        run.batches = 1;
        for (int i = 0; i < tiles; ++i) {
            run(VH, D::WV * 32, scan<D, B>, raw.data() + (size_t) i * B * ROW, xs.data() + i * B, z.data() + (size_t) i * B * VH * S, ab.data() + (size_t) i * B * 2 * VH,
                taps.data(), dt.data(), rate.data(), gamma.data(), was.half.data(), &chain, was.past.data(), logd.data(), logc.data(), old.data() + (size_t) i * B * VH * S, logk.data());
            run(VH, S, fold<D, B>, was.state.data(), was.past.data(), logc.data(), was.half.data(), logk.data(), logd.data());
        }
        const int blocks = run_blocks(T);
        run.batches = blocks;
        run(KH, 128, k_block_keys<D>, raw.data(), taps.data(), now.past.data(), qk.data(), gram.data(), T, 1e-6f);
        run(VH, 128, k_block_values<D>, raw.data(), taps.data(), now.past.data(), ab.data(), dt.data(), rate.data(), val.data(), gates.data(), T);
        run.batches = 1;
        run(VH, 128, k_block_run<D>, now.state.data(), now.past.data(), now.half.data(), qk.data(), gram.data(), val.data(), gates.data(), raw.data(), y.data(), T, gain);
        run.batches = blocks;
        run(VH, 128, k_block_gate<D>, y.data(), z.data(), gamma.data(), got.data(), 1e-6f);

        std::vector<double> conv((size_t) T * ROW), want((size_t) T * VH * S);
        const auto at = [&](int t, int c) { return t < 0 ? past[(size_t) (t + 3) * ROW + c] : (double) raw[(size_t) t * ROW + c] * xs[t]; };
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < ROW; ++c) {
                double v = 0;
                for (int i = 0; i < 4; ++i) v += at(t - 3 + i, c) * taps[(size_t) c * 4 + i];
                conv[(size_t) t * ROW + c] = v / (1 + std::exp(-v));
            }
        for (int t = 0; t < T; ++t)
            for (int g = 0; g < 2 * KH; ++g) {
                double* v = &conv[(size_t) t * ROW + g * S];
                double ss = 1e-6;
                for (int i = 0; i < S; ++i) ss += v[i] * v[i];
                for (int i = 0; i < S; ++i) v[i] /= std::sqrt(ss);
            }
        for (int h = 0; h < VH; ++h)
            for (int t = 0; t < T; ++t) {
                const double *q = &conv[(size_t) t * ROW + D::key_head(h) * S], *k = q + KH * S, *v = &conv[(size_t) t * ROW + (2 * KH + h) * S];
                const double fade = std::exp(std::log1p(std::exp((double) ab[(size_t) t * 2 * VH + h] + dt[h])) * rate[h]);
                const double beta = 1 / (1 + std::exp(-(double) ab[(size_t) (t * 2 + 1) * VH + h]));
                std::vector<double> o(S);
                double ss = 0;
                for (int c = 0; c < S; ++c) {
                    double *s = &state[(size_t) (h * S + c) * S], x = 0;
                    for (int i = 0; i < S; ++i) s[i] *= fade, x += s[i] * k[i];
                    const double d = (v[c] - x) * beta;
                    for (int i = 0; i < S; ++i) s[i] += d * k[i], o[c] += s[i] * q[i];
                    o[c] *= gain;
                    ss += o[c] * o[c];
                }
                for (int c = 0; c < S; ++c) {
                    const size_t e = (size_t) (t * VH + h) * S + c;
                    want[e] = o[c] / std::sqrt(ss / S + 1e-6) * gamma[c] / (1 + std::exp(-(double) z[e] * xs[t]));
                }
            }
        std::vector<double> next(past.size());
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < ROW; ++c) next[(size_t) i * ROW + c] = at(T - 3 + i, c);
        past = next;
        size_t packed = 0;
        for (size_t i = 0; i < was.half.size(); ++i)
            for (int e = 0; e < 2; ++e) {
                const int j = (int) (i % D::HP) * 2 + e, c = (int) (i / D::HP) % S, hh = (int) (i / D::HP / S);
                const float v = (float) __builtin_bit_cast(_Float16, (unsigned short) (now.half[i] >> (16 * e)));
                packed += v != (float) (_Float16) now.state[(size_t) (hh / 2 * S + c) * S + hh % 2 * (S / 2) + j];
            }
        const double a = apart(got, want, want.size()), s = apart(now.state, state, state.size()), l = apart(now.past, past, past.size());
        std::printf("pass %d: chunk against truth: out %.2e state %.2e last rows %.2e, %zu packed values off; four rows at a time against truth: out %.2e state %.2e last rows %.2e\n", p, a, s, l,
                    packed, apart(old, want, want.size()), apart(was.state, state, state.size()), apart(was.past, past, past.size()));
        worst = std::max({worst, a, s, l, packed ? 1. : 0.});
    }
    std::printf("BLOCK %s: %d rows in %d passes\n", worst < 1e-4 ? "OK" : "FAILED", T * passes, passes);
    return worst >= 1e-4;
}
