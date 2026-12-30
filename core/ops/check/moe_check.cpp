#include "host_check.hpp"
#include "../rdna2_moe.cuh"
#include "../../../mem/bitplane.hpp"

#include <map>

using namespace forge;
using namespace forge::ops;

namespace check {

template <Codec C> struct Cpu;
template <> struct Cpu<Codec::Mxfp4> { typedef bitplane::Mxfp4 type; };
template <> struct Cpu<Codec::Q4_0> { typedef bitplane::Q4_0 type; };
template <> struct Cpu<Codec::Iq4Xs> { typedef bitplane::Iq4Xs type; };
template <> struct Cpu<Codec::Q4_K> { typedef bitplane::Q4_K type; };

static double act_ref(Act a, double x) {
    if (a == Act::Silu) return x / (1 + std::exp(-x));
    if (a == Act::GeluTanh) return 0.5 * x * (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    if (a == Act::Relu2) return x > 0 ? x * x : 0;
    return x;
}

template <int NE, int K, int P, int B, Score SC>
static void routes(const char* name, bool biased, bool ties) {
    Buf<float> part(rng.normal((size_t) P * B * NE, 2.f)), xs(rng.normal(B)), bias(rng.normal(NE, 0.1f)), weight((size_t) B * K);
    Buf<u32> pick((size_t) B * K);
    if (ties)
        for (size_t i = 0; i < part.n; ++i) part[i] = (float) rng.below(3);
    for (int b = 0; b < B; ++b) xs[b] = 0.5f + std::fabs(xs[b]);
    lanes::run(B, 32, [&] { k_route<NE, K, P, B, SC>(part, xs, biased ? bias.p : nullptr, pick, weight); }, rng.u());
    Worst w;
    int wrong = 0;
    for (int b = 0; b < B; ++b) {
        std::vector<float> v(NE);
        std::vector<int> order(NE);
        for (int e = 0; e < NE; ++e) {
            float t = part[(size_t) b * NE + e];
            for (int p = 1; p < P; ++p) t += part[(size_t) (p * B + b) * NE + e];
            t *= xs[b];
            if (SC == Score::Sigmoid) t = 1.f / (1.f + std::exp2(-t * kLog2e));
            v[(size_t) e] = biased ? t + bias[e] : t;
            order[(size_t) e] = e;
        }
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return v[(size_t) x] > v[(size_t) y]; });
        double sum = 0;
        std::vector<double> g(K);
        for (int i = 0; i < K; ++i) sum += g[(size_t) i] = SC == Score::Softmax ? std::exp((double) v[(size_t) order[(size_t) i]] - v[(size_t) order[0]]) : (double) v[(size_t) order[(size_t) i]] - (biased ? bias[order[(size_t) i]] : 0.f);
        for (int i = 0; i < K; ++i) {
            wrong += (int) pick[(size_t) b * K + i] != order[(size_t) i];
            w.see(weight[(size_t) b * K + i], g[(size_t) i] / sum);
        }
    }
    expect(std::string(name) + ": picks", wrong == 0, std::to_string(wrong) + " wrong");
    report(std::string(name) + ": weights", w, 2e-6);
}

template <class S> struct Pool {
    Buf<u32> a, b;
    Pool(int experts) : a((size_t) experts * S::A_BYTES / 4), b((size_t) experts * S::B_BYTES / 4) {}
};
template <class S> static void fill(Pool<S>& pool, int slot, std::vector<double>* up, std::vector<double>* down, bool both) {
    typedef typename Cpu<S::CODEC>::type F;
    uint8_t *pa = (uint8_t*) pool.a.p + (size_t) slot * S::A_BYTES, *pb = (uint8_t*) pool.b.p + (size_t) slot * S::B_BYTES;
    const auto matrix = [&](size_t weights, uint8_t* a, uint8_t* b, uint8_t* aux, int8_t* level, std::vector<double>& out) {
        std::vector<uint8_t> codes(weights / 2), side(weights / F::block * F::aux), sa(weights / 4 + 32), sb(weights / 4 + 32), sx(side.size() + 32);
        for (uint8_t& v : codes) v = (uint8_t) rng.u();
        for (size_t i = 0; i < side.size(); ++i) side[i] = F::aux == 1 ? (uint8_t) (118 + rng.below(4)) : (uint8_t) rng.u();
        if (F::aux != 1)
            for (size_t i = 0; i < side.size(); i += F::aux)
                for (int h = 0; h < (F::aux == 16 ? 2 : 1); ++h) {
                    const _Float16 d = (_Float16) (0.002f + 0.004f * rng.f());
                    memcpy(&side[i + 2 * (size_t) h], &d, 2);
                }
        const bitplane::Source src = bitplane::separate<F>(codes.data(), side.data());
        bitplane::split<F>(src, weights, sa.data(), sb.data(), sx.data());
        bitplane::find_levels<F>(sa.data(), sb.data(), sx.data(), weights, level);
        memcpy(a, sa.data(), weights / 4);
        memcpy(b, sb.data(), weights / 4);
        memcpy(aux, sx.data(), side.size());
        out.resize(weights);
        for (size_t s = 0; s < weights / 128; ++s) {
            alignas(16) float scale[4], shift[4];
            _mm_store_ps(scale, F::scale(sx.data(), s));
            _mm_store_ps(shift, F::shift(sx.data(), s));
            for (int k = 0; k < 4; ++k)
                for (int i = 0; i < 32; ++i) {
                    const int ca = sa[s * 32 + (size_t) i] >> (2 * k) & 3, cb = sb[s * 32 + (size_t) i] >> (2 * k) & 3;
                    out[s * 128 + (size_t) (k * 32 + i)] = ((double) (both ? F::book[ca * 4 + cb] : level[ca]) * scale[k] + shift[k]) / F::unit;
                }
        }
    };
    matrix((size_t) S::UP * S::DIM, pa, pb, pa + S::AUX_AT, (int8_t*) pa + S::LEVELS_AT, *up);
    matrix((size_t) S::DIM * S::HID, pa + S::UP_CODES, pb + S::UP_CODES, pa + S::AUX_AT + S::pad(S::UP_AUX), (int8_t*) pa + S::LEVELS_AT + 4, *down);
}

template <class S, int NE, int K, int B, Act A>
static void experts_of(const std::string& name, float cut) {
    constexpr int DIM = S::DIM, HID = S::HID, UP = S::UP, MAXC = K * B;
    Buf<u32> pick((size_t) MAXC), where((size_t) NE * 2, 0xff), cold((size_t) NE * 2), X((size_t) DIM / 4 * B), XF((size_t) DIM / 4 * B), HF((size_t) MAXC * B * (HID / 4));
    Buf<float> weight((size_t) MAXC), gain((size_t) MAXC * B), sums((size_t) DIM / 32 * B), xn(B), hid((size_t) MAXC * B * UP), hs((size_t) MAXC * B * (HID / 32)), hn((size_t) MAXC * B), out((size_t) B * DIM);
    Buf<PlanHead> head(1);
    Buf<PlaneCall> calls((size_t) NE);
    std::map<u32, u32> want;
    for (int b = 0; b < B; ++b) {
        std::vector<int> mine;
        while ((int) mine.size() < K) {
            const int e = rng.below(2 * K);
            if (std::find(mine.begin(), mine.end(), e) == mine.end()) mine.push_back(e);
        }
        for (int i = 0; i < K; ++i) {
            pick[(size_t) b * K + i] = (u32) mine[(size_t) i];
            weight[(size_t) b * K + i] = std::exp2(-(float) i);
            want[(u32) mine[(size_t) i]] |= 1u << b | (weight[(size_t) b * K + i] >= cut ? kBothPlanes : 0u);
        }
    }
    Pool<S> pool(2 * K);
    std::map<u32, std::pair<std::vector<double>, std::vector<double>>> truth;
    u32 slot = 0, away = 0, bare = 0, warm = 0;
    for (const auto& [e, w] : want) {
        if (e % 7 == 3) {
            ++away;
            continue;
        }
        ++warm;
        const bool has_b = e % 5 != 2, both = has_b && (w & kBothPlanes);
        bare += (w & kBothPlanes) && !has_b;
        where[(size_t) e * 2] = slot;
        if (has_b) where[(size_t) e * 2 + 1] = slot;
        fill<S>(pool, (int) slot, &truth[e].first, &truth[e].second, both);
        ++slot;
    }
    lanes::run(1, 32, [&] { k_plan<NE, K, B>(pick, where, weight, head, calls, cold, gain, cut); }, rng.u());
    bool ok = head[0].calls == warm && head[0].cold == away && head[0].short_b == bare;
    for (u32 n = 0; n < warm && ok; ++n) ok = truth.count(calls[n].expert) && calls[n].rows == (want[calls[n].expert] & 0xffffu) && calls[n].a == where[(size_t) calls[n].expert * 2] && (n == 0 || calls[n].expert > calls[n - 1].expert);
    for (u32 n = 0; n < away && ok; ++n) ok = cold[n * 2] % 7 == 3 && cold[n * 2 + 1] == want[cold[n * 2]];
    expect(name + ": plan", ok, std::to_string(warm) + " held, " + std::to_string(away) + " cold, " + std::to_string(bare) + " short of plane B");
    if (!ok) return;

    std::vector<int> q((size_t) B * DIM);
    for (int b = 0; b < B; ++b) {
        xn[b] = 0.01f + 0.01f * rng.f();
        for (int c = 0; c < DIM; ++c) {
            const int v = rng.below(255) - 127;
            q[(size_t) (b * DIM + c)] = v;
            X[(size_t) (c / 32 * 8 + c % 32 / 8 * 2 + (c & 1)) * B + b] |= (u32) (v & 255) << (8 * ((c & 7) >> 1));
        }
    }
    lanes::run(flat_jobs<DIM, B>(), 32, [&] { k_flat<DIM, B>(X, XF, sums); }, rng.u());
    int off = 0;
    for (int b = 0; b < B; ++b)
        for (int c = 0; c < DIM; ++c) off += (int) (int8_t) (XF[(size_t) (c / 4) * B + b] >> (8 * (c & 3))) != q[(size_t) (b * DIM + c)];
    expect(name + ": flat input", off == 0, std::to_string(off) + " codes off");

    lanes::run(plane_up_jobs<S, MAXC>(), 32, [&] { k_plane_up<S, B>(head, calls, pool.a, pool.b, XF, sums, xn, hid); }, rng.u());
    lanes::run(MAXC * B, 32, [&] { k_plane_mid<S, B, A>(head, calls, hid, HF, hs, hn, 0.f); }, rng.u());
    lanes::run(DIM / 32, 32, [&] { k_plane_down<S, B>(head, calls, pool.a, pool.b, HF, hs, hn, gain, out); }, rng.u());

    Worst codes, scales;
    for (u32 n = 0; n < warm; ++n)
        for (int b = 0; b < B; ++b) {
            if (!((calls[n].rows >> b) & 1u)) continue;
            const float* h = hid + ((size_t) n * B + b) * UP;
            std::vector<double> z((size_t) HID);
            double most = 0;
            for (int c = 0; c < HID; ++c) most = std::max(most, std::fabs(z[(size_t) c] = act_ref(A, h[c]) * (S::GATED ? h[HID + c] : 1.f)));
            const double sc = std::max(most / 127, 5.9604645e-8);
            scales.see(hn[(size_t) n * B + b], sc, sc);
            for (int c = 0; c < HID; ++c) codes.see((int) (int8_t) (HF[(size_t) n * B * (HID / 4) + (size_t) (c / 4) * B + b] >> (8 * (c & 3))), z[(size_t) c] / sc);
        }
    report(name + ": activation scale", scales, 2e-5);
    report(name + ": activation codes", codes, 0.502);

    Worst first, last;
    double top = 0, high = 0;
    std::vector<double> y((size_t) B * DIM);
    for (u32 n = 0; n < warm; ++n) {
        const auto& [u, d] = truth[calls[n].expert];
        for (int b = 0; b < B; ++b) {
            if (!((calls[n].rows >> b) & 1u)) continue;
            for (int r = 0; r < UP; ++r) {
                double v = 0;
                for (int c = 0; c < DIM; ++c) v += u[(size_t) r * DIM + c] * q[(size_t) (b * DIM + c)];
                v *= xn[b];
                high = std::max(high, std::fabs(v));
                first.see(hid[((size_t) n * B + b) * UP + r], v);
            }
            float g = 0;
            for (int i = 0; i < K; ++i) g = pick[(size_t) b * K + i] == calls[n].expert ? weight[(size_t) b * K + i] : g;
            for (int r = 0; r < DIM; ++r) {
                double v = 0;
                for (int c = 0; c < HID; ++c) v += d[(size_t) r * HID + c] * (int) (int8_t) (HF[((size_t) n * B * (HID / 4) + (size_t) (c / 4) * B) + b] >> (8 * (c & 3)));
                y[(size_t) b * DIM + r] += v * hn[(size_t) n * B + b] * g;
            }
        }
    }
    for (double v : y) top = std::max(top, std::fabs(v));
    for (size_t i = 0; i < y.size(); ++i) last.see(out[i], y[i]);
    report(name + ": up", first, 2e-6 * high);
    report(name + ": down, mixed", last, 4e-6 * top);

    Buf<float> hid_c((size_t) MAXC * B * UP), out_c((size_t) B * DIM);
    lanes::run(plane_up_coal_jobs<S, MAXC>(), 256, [&] { k_plane_up_coal<S, B>(head, calls, pool.a, pool.b, XF, sums, xn, hid_c); }, rng.u());
    lanes::run(plane_down_coop_coal_jobs<S, 8>(), 256, [&] { k_plane_down_coop_coal<S, B, 8>(head, calls, pool.a, pool.b, HF, hs, hn, gain, out_c); }, rng.u());
    Worst first_c, last_c;
    for (u32 n = 0; n < warm; ++n) {
        const auto& [u, d] = truth[calls[n].expert];
        (void) d;
        for (int b = 0; b < B; ++b) {
            if (!((calls[n].rows >> b) & 1u)) continue;
            for (int r = 0; r < UP; ++r) {
                double v = 0;
                for (int c = 0; c < DIM; ++c) v += u[(size_t) r * DIM + c] * q[(size_t) (b * DIM + c)];
                v *= xn[b];
                first_c.see(hid_c[((size_t) n * B + b) * UP + r], v);
            }
        }
    }
    for (size_t i = 0; i < y.size(); ++i) last_c.see(out_c[i], y[i]);
    report(name + ": up_coal", first_c, 2e-6 * high);
    report(name + ": down_coal", last_c, 4e-6 * top);
}

void experts() {
    routes<256, 8, 1, 4, Score::Softmax>("router: softmax, 8 of 256", false, false);
    routes<256, 8, 2, 4, Score::Softmax>("router: softmax, ties", false, true);
    routes<128, 10, 1, 3, Score::Sigmoid>("router: sigmoid and bias, 10 of 128", true, false);
    experts_of<PlaneShape<Codec::Iq4Xs, 512, 256, true>, 256, 8, 4, Act::Silu>("planes: IQ4_XS", 0.2f);
    experts_of<PlaneShape<Codec::Mxfp4, 768, 1024, false>, 128, 6, 3, Act::Relu2>("planes: MXFP4", 0.2f);
    experts_of<PlaneShape<Codec::Q4_K, 512, 256, true>, 64, 5, 7, Act::Silu>("planes: Q4_K", 0.0f);
    experts_of<PlaneShape<Codec::Q4_0, 512, 256, true>, 64, 4, 2, Act::GeluTanh>("planes: Q4_0, plane A only", 2.f);
    routes<128, 8, 1, 4, Score::Softmax>("router: softmax, 8 of 128", false, false);
    experts_of<PlaneShape<Codec::Iq4Xs, 2816, 768, true>, 128, 8, 2, Act::GeluTanh>("planes: GELU, 2816 by 768, 8 of 128", 0.2f);
}

}
