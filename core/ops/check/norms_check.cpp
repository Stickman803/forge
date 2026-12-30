#include "host_check.hpp"
#include "../rdna2_norms.cuh"

using namespace forge;
using namespace forge::ops;

namespace check {

static double act_ref(Act a, double x, double clamp) {
    if (a == Act::Silu) return x / (1 + std::exp(-x));
    if (a == Act::GeluTanh) return 0.5 * x * (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    if (a == Act::Sigmoid) return 1 / (1 + std::exp(-x));
    if (a == Act::Relu2) {
        const double v = std::max(x, 0.0), t = clamp > 0 ? clamp * std::tanh(v / clamp) : v;
        return t * t;
    }
    return x;
}

static void image(const std::string& name, const std::vector<double>& want, int cols, uint32_t* X, float* GS, float* xn, int B, int b) {
    double top = 0;
    for (double v : want) top = std::max(top, std::fabs(v));
    const double sc = std::max(top / 127, 5.9604645e-8);
    Worst s, q, g;
    s.see(xn[b], sc, sc);
    int off = 0;
    for (int c = 0; c < cols; ++c) {
        const int got = image8(X, B, b, c);
        q.see(got, want[(size_t) c] / sc);
        off += got != (int) std::nearbyint(want[(size_t) c] / sc);
    }
    for (int k = 0; k < cols / 256; ++k) {
        int sum = 0;
        for (int c = 0; c < 256; ++c) sum += image8(X, B, b, k * 256 + c);
        g.see(GS[(size_t) k * B + b], sum);
    }
    if (s.err > 2e-5 || q.err > 0.502 || g.err > 0 || off > cols / 100) {
        report(name + " scale", s, 2e-5);
        report(name + " codes", q, 0.502);
        report(name + " sums", g, 0);
        expect(name + " rounding", off <= cols / 100, std::to_string(off) + " codes off");
    }
}

template <int DIM, int P, int B, int WV, int S, int FAN, bool POST, Gain GAIN = Gain::Weight>
static void resid(const char* name) {
    constexpr int YB = B / FAN;
    Buf<float> part(rng.normal((size_t) std::max(P, 1) * YB * DIM)), xs(rng.normal(YB)), post(rng.normal(DIM)), pre(rng.normal(DIM)), res(rng.normal((size_t) B * S * DIM, 3.f)), wr(rng.normal(B)), mix(rng.normal(3 * S));
    Buf<float> xf((size_t) B * DIM), xn(B), GS((size_t) DIM / 256 * B);
    Buf<uint32_t> X((size_t) DIM / 4 * B);
    std::vector<float> before(res.p, res.p + res.n);
    lanes::run(B, WV * 32, [&] {
        if constexpr (GAIN == Gain::OnePlus) k_resid_norm_plus<DIM, P, B, WV, S, FAN, POST>(part, xs, post, pre, FAN > 1 ? wr.p : nullptr, S > 1 ? mix.p : nullptr, res, xf, xn, GS, X, 1e-8f, 1e-5f);
        else k_resid_norm<DIM, P, B, WV, S, FAN, POST>(part, xs, post, pre, FAN > 1 ? wr.p : nullptr, S > 1 ? mix.p : nullptr, res, xf, xn, GS, X, 1e-8f, 1e-5f);
    }, rng.u());
    constexpr double one = GAIN == Gain::OnePlus ? 1 : 0;
    Worst r, f;
    for (int b = 0; b < B; ++b) {
        std::vector<double> y(DIM), z(DIM);
        double ss = 0;
        for (int c = 0; c < DIM; ++c) {
            for (int p = 0; p < P; ++p) y[(size_t) c] += part[((size_t) p * YB + b / FAN) * DIM + c];
            y[(size_t) c] *= (double) xs[b / FAN] * (FAN > 1 ? wr[b] : 1.f);
            ss += y[(size_t) c] * y[(size_t) c];
        }
        if (POST)
            for (int c = 0; c < DIM; ++c) y[(size_t) c] *= (one + post[c]) / std::sqrt(ss / DIM + 1e-8);
        for (int s = 0; s < S; ++s)
            for (int c = 0; c < DIM; ++c) {
                const size_t at = ((size_t) b * S + s) * DIM + c;
                double x = before[at];
                if (P) x = S > 1 ? mix[3 * s] * x + mix[3 * s + 1] * y[(size_t) c] : x + y[(size_t) c];
                r.see(res[at], x, 3);
                z[(size_t) c] += S > 1 ? mix[3 * s + 2] * x : x;
            }
        ss = 0;
        for (double v : z) ss += v * v;
        const double n = 1 / std::sqrt(ss / DIM + 1e-5);
        for (int c = 0; c < DIM; ++c) {
            z[(size_t) c] *= n * (one + pre[c]);
            f.see(xf[(size_t) b * DIM + c], z[(size_t) c]);
        }
        image(name, z, DIM, X, GS, xn, B, b);
    }
    report(std::string(name) + " streams", r, 1e-5);
    report(std::string(name) + " normed", f, 2e-5);
}

template <int HID, int P, int B, int WV, Act A, bool GATED>
static void glu(const char* name, float clamp) {
    constexpr int ROWS = GATED ? 2 * HID : HID;
    Buf<float> part(rng.normal((size_t) P * B * ROWS, 2.f)), xs(rng.normal(B)), xn(B), GS((size_t) HID / 256 * B);
    Buf<uint32_t> X((size_t) HID / 4 * B);
    lanes::run(B, WV * 32, [&] { k_glu_quant<HID, P, B, WV, A, GATED>(part, xs, xn, GS, X, clamp); }, rng.u());
    for (int b = 0; b < B; ++b) {
        std::vector<double> z(HID);
        for (int c = 0; c < HID; ++c) {
            double v = 0, u = 0;
            for (int p = 0; p < P; ++p) {
                v += part[((size_t) p * B + b) * ROWS + c];
                if (GATED) u += part[((size_t) p * B + b) * ROWS + HID + c];
            }
            z[(size_t) c] = act_ref(A, v * xs[b], clamp) * (GATED ? u * xs[b] : 1.0);
        }
        image(name, z, HID, X, GS, xn, B, b);
    }
    expect(name, true, "scale, codes and group sums");
}

template <int DIM, int S, int P, int B, int WV>
static void mix(const char* name) {
    Buf<float> xf(rng.normal((size_t) B * S * DIM)), part(rng.normal((size_t) P * B * S * DIM)), xs(rng.normal(B)), xn(B), GS((size_t) DIM / 256 * B);
    Buf<uint32_t> X((size_t) DIM / 4 * B);
    lanes::run(B, WV * 32, [&] { k_stream_mix<DIM, S, P, B, WV>(xf, part, xs, xn, GS, X); }, rng.u());
    for (int b = 0; b < B; ++b) {
        std::vector<double> z(DIM);
        for (int c = 0; c < DIM; ++c)
            for (int s = 0; s < S; ++s) {
                double g = 0;
                for (int p = 0; p < P; ++p) g += part[((size_t) (p * B + b) * S + s) * DIM + c];
                z[(size_t) c] += xf[((size_t) b * S + s) * DIM + c] / (1 + std::exp(-g * xs[b])) / S;
            }
        image(name, z, DIM, X, GS, xn, B, b);
    }
    expect(name, true, "scale, codes and group sums");
}

void norms() {
    resid<6656, 2, 4, 8, 1, 1, true>("norm: post-norm, add, pre-norm, 6656");
    resid<3072, 1, 4, 4, 3, 1, false>("norm: three streams, 3072");
    resid<2048, 0, 4, 1, 1, 1, false>("norm: one wave, no add, 2048");
    resid<2048, 2, 8, 2, 1, 4, false>("norm: four streams a row, own weights, 2048");
    glu<10752, 1, 2, 8, Act::Silu, true>("glu: SiLU, 10752", 0);
    glu<4096, 2, 2, 2, Act::Relu2, false>("glu: clamped ReLU squared, 4096", 16);
    glu<4096, 1, 2, 4, Act::GeluTanh, true>("glu: GELU, 4096", 0);
    mix<2048, 4, 2, 2, 4>("mix: four gated streams, 2048");
    resid<2816, 1, 4, 4, 1, 1, true, Gain::OnePlus>("norm: (1 + w), after and before, 2816");
    resid<2816, 0, 4, 4, 1, 1, false, Gain::OnePlus>("norm: (1 + w), no add, 2816");
    Worst soft;
    for (int cap : {1, 30, 50})
        for (int i = -2000; i <= 2000; ++i) {
            const float x = (float) i * 0.1f;
            soft.see(softcapn(x * kLog2e, (float) cap * kLog2e, 2.f / (float) cap) / kLog2e / cap, std::tanh((double) x / cap));
        }
    report("softcap: cap * tanh(x / cap), caps 1, 30 and 50", soft, 5e-7);
    u64 inc[64];
    rope_table(inc, 128, 500000.0);
    Worst w;
    for (int i = 0; i < 64; ++i)
        for (u32 pos : {1u, 1000u, 65537u, 1048575u}) {
            const Turn t = rope_turn(pos, inc[i]);
            const double a = pos * std::pow(500000.0, -2.0 * i / 128);
            w.see(t.c, std::cos(a));
            w.see(t.s, std::sin(a));
        }
    report("rope: turns to position 1048575", w, 2e-6);
}

}
