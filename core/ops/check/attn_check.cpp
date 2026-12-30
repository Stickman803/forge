#include "host_check.hpp"
#include "../rdna2_attn.cuh"

using namespace forge;
using namespace forge::ops;

namespace check {

template <class S> static double held(double v, double unit) {
    const double cap = soft_cap<S>() * unit;
    return cap > 0 ? cap * std::tanh(v / cap) : v;
}

template <class S, int P, int RD, Pairing PAIR, int AXES, bool NORM> struct Model {
    static constexpr int QH = S::QH, KVH = S::KVH, HD = S::HD, ROWS = (QH + 2 * KVH + QH) * HD, NP = 12;
    Buf<u32> K{S::key_words(NP)}, V{S::value_words(NP)};
    Buf<float> meta{S::meta_words(NP)}, gq{rng.normal(HD, 0.3f)}, gk{rng.normal(HD, 0.3f)};
    Buf<u64> inc{(size_t) std::max(RD / 2, 1)};
    std::vector<float> kf = std::vector<float>((size_t) NP * kPage * KVH * HD), vf = kf;
    float score;
    explicit Model(float s) : score(s) {
        for (int i = 0; i < HD; ++i) {
            gq[i] += 1;
            gk[i] += 1;
        }
        if (RD) rope_table(inc, RD, 10000.0);
    }
    std::vector<double> vec(const float* raw, const float* xs, int B, int b, int at, const float* g, const u32* pos) {
        std::vector<double> x(HD);
        double ss = 0;
        for (int d = 0; d < HD; ++d) {
            for (int p = 0; p < P; ++p) x[(size_t) d] += raw[(size_t) (p * B + b) * ROWS + at + d];
            x[(size_t) d] *= xs[b];
            ss += x[(size_t) d] * x[(size_t) d];
        }
        if (!g) return x;
        if (NORM)
            for (int d = 0; d < HD; ++d) x[(size_t) d] *= (soft_cap<S>() > 0 ? 1.0 + g[d] : g[d]) / std::sqrt(ss / HD + 1e-5);
        for (int i = 0; i < RD / 2; ++i) {
            const int p = PAIR == Pairing::Halves ? i : 2 * i, q = PAIR == Pairing::Halves ? i + RD / 2 : 2 * i + 1;
            const double t = pos[b * AXES + i % AXES] * std::pow(10000.0, -2.0 * i / RD), u = x[(size_t) p], v = x[(size_t) q];
            x[(size_t) p] = u * std::cos(t) - v * std::sin(t);
            x[(size_t) q] = u * std::sin(t) + v * std::cos(t);
        }
        return x;
    }
    int key8(size_t slot, int d) {
        const uint8_t* k = (const uint8_t*) K.p;
        if (S::KEYS == Keys::I8) return (int8_t) k[slot * HD + d];
        return (int) ((uint32_t) (k[slot * (HD / 2) + d / 2] >> (d & 1 ? 4 : 0)) << 28) >> 28;
    }
    int value8(size_t slot, int d) { return (int8_t) ((const uint8_t*) V.p)[((slot / 4) * HD + d) * 4 + slot % 4]; }
    float mt(size_t sa, int what) { return meta[sa / 8 * 32 + sa % 8 + (size_t) what * 8]; }
    template <int B> void pass(Buf<float>& raw, Buf<float>& xs, u32* pos, u32* slot, u32* Q, float* qf, std::vector<double>* qs, Worst& w) {
        lanes::run((attn_prep_jobs<S>(B) + 7) / 8, 256, [&] {
            if constexpr (soft_cap<S>() > 0) k_attn_prep_plus<S, B, P, RD, PAIR, AXES>(raw, xs, gq, gk, inc, pos, slot, Q, K, V, qf, meta, ROWS, 0, HD, QH * HD, HD, (QH + KVH) * HD, HD, 1e-5f, score);
            else k_attn_prep<S, B, P, RD, PAIR, AXES, NORM>(raw, xs, gq, gk, inc, pos, slot, Q, K, V, qf, meta, ROWS, 0, HD, QH * HD, HD, (QH + KVH) * HD, HD, 1e-5f, score);
        }, rng.u());
        for (int b = 0; b < B; ++b)
            for (int kv = 0; kv < KVH; ++kv) {
                const auto k = vec(raw, xs, B, b, (QH + kv) * HD, gk, pos), v = vec(raw, xs, B, b, (QH + KVH + kv) * HD, nullptr, pos);
                const size_t sa = ((size_t) (slot[b] / kPage) * KVH + kv) * kPage + slot[b] % kPage;
                for (int d = 0; d < HD; ++d) {
                    kf[sa * HD + d] = (float) k[(size_t) d];
                    vf[sa * HD + d] = (float) v[(size_t) d];
                    w.see(key8(sa, d), k[(size_t) d] / mt(sa, 0));
                    w.see(value8(sa, d), v[(size_t) d] * mt(sa, 2));
                }
                w.see(mt(sa, 1) + std::log2(mt(sa, 2)), std::log2(127.0));
            }
        if (qs)
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < QH; ++h) qs[b * QH + h] = vec(raw, xs, B, b, h * HD, gq, pos);
    }
};

template <class S, int B, int P, int RD, Pairing PAIR, int AXES, bool NORM, bool GATHER, int FW, int GP>
static void attend(const std::string& name, float sharp, double loose) {
    typedef Model<S, P, RD, PAIR, AXES, NORM> M;
    constexpr int QH = S::QH, KVH = S::KVH, HD = S::HD, NP = M::NP;
    M m(sharp / std::sqrt((float) HD));
    const int base[NP] = {500, 128, 700, 0, 800, 192, 900, 64, 229, 229, 0, 1000};
    Worst prep;
    for (int s = 0; s < NP * kPage; s += B) {
        Buf<float> raw(rng.normal((size_t) P * B * M::ROWS)), xs(rng.normal(B)), qf((size_t) B * QH);
        Buf<u32> pos((size_t) B * AXES), slot(B), Q((size_t) B * QH * S::QD);
        for (int b = 0; b < B; ++b) {
            slot[b] = (u32) std::min(s + b, NP * kPage - 1);
            for (int x = 0; x < AXES; ++x) pos[b * AXES + x] = (u32) (base[slot[b] / kPage] + slot[b] % kPage + x);
        }
        m.template pass<B>(raw, xs, pos, slot, Q, qf, nullptr, prep);
    }
    Buf<float> raw(rng.normal((size_t) P * B * M::ROWS)), xs(rng.normal(B)), qf((size_t) B * QH);
    Buf<u32> pos((size_t) B * AXES), slot(B), Q((size_t) B * QH * S::QD), anc(B);
    Buf<int> lo(B), hi(B);
    for (int b = 0; b < B; ++b) {
        slot[b] = 10 * kPage + (u32) b;
        hi[b] = 229 + b;
        lo[b] = 17 + 3 * b;
        anc[b] = 1u << b | (rng.u() & ((1u << b) - 1u));
        for (int x = 0; x < AXES; ++x) pos[b * AXES + x] = (u32) (hi[b] + x);
    }
    std::vector<std::vector<double>> qs((size_t) B * QH);
    m.template pass<B>(raw, xs, pos, slot, Q, qf, qs.data(), prep);
    report(name + ": prep", prep, 0.501);

    const int LISTS = B / S::RL;
    std::vector<PageRef> refs;
    std::vector<u32> blocks;
    Buf<u32> list((size_t) LISTS + 1);
    std::vector<std::vector<std::vector<std::pair<int, u32>>>> view((size_t) B);
    int longest = 0;
    for (int q = 0; q < LISTS; ++q) {
        list[q] = GATHER ? (u32) blocks.size() / kQuads : (u32) refs.size();
        if (GATHER) {
            const int n = 1 + rng.below(3);
            for (int g = 0; g < n; ++g) {
                std::vector<std::pair<int, u32>> chunk;
                for (int u = 0; u < kQuads; ++u) {
                    const u32 page = (u32) rng.below(NP), quad = (u32) rng.below(kQuads), seen = g == n - 1 && u > 9 ? 0u : rng.below(4) ? 15u : rng.u() & 15u;
                    blocks.push_back(block_ref(page, quad, seen));
                    for (int k = 0; k < 4; ++k)
                        if (seen >> k & 1u) chunk.push_back({(int) (page * kPage + quad * 4 + (u32) k), 0u});
                }
                view[(size_t) q].push_back(chunk);
            }
        } else {
            u32 rowsA = 0, rowsB = 0, all = 0;
            for (int b = q * S::RL; b < (q + 1) * S::RL; ++b) {
                all |= 1u << b;
                (b & 1 ? rowsA : rowsB) |= 1u << b;
            }
            for (int p : {3, 7, 1}) refs.push_back({(u32) p, base[p], all, 64});
            refs.push_back({5, base[5], all, 37});
            if (rowsA) refs.push_back({8, base[8], rowsA, 64});
            if (rowsB) refs.push_back({9, base[9], rowsB, 64});
            refs.push_back({10, 0, all, (u32) B | kOwnPage});
            if (S::RL == 1 && q % 3 == 1) refs.pop_back();
            for (size_t i = list[q]; i < refs.size(); ++i)
                for (int b = q * S::RL; b < (q + 1) * S::RL; ++b) {
                    const PageRef& r = refs[i];
                    std::vector<std::pair<int, u32>> chunk;
                    for (int s = 0; s < kPage; ++s) {
                        const bool own = r.fill & kOwnPage;
                        if (!(r.rows >> b & 1u) || s >= (int) (r.fill & 255u)) continue;
                        if (own ? !(anc[b] >> s & 1u) : r.base + s < lo[b] || r.base + s > hi[b]) continue;
                        chunk.push_back({(int) r.page * kPage + s, 0u});
                    }
                    view[(size_t) b].push_back(chunk);
                }
        }
        list[q + 1] = GATHER ? (u32) blocks.size() / kQuads : (u32) refs.size();
        longest = std::max(longest, (int) (list[q + 1] - list[q]));
    }
    const int span = 3, runs = (longest + span - 1) / span;
    Buf<PageRef> rb(refs.empty() ? std::vector<PageRef>(1) : refs);
    Buf<u32> bb(blocks.empty() ? std::vector<u32>(1) : blocks);
    Buf<float> part((size_t) runs * B * QH * HD), out((size_t) B * QH * HD), xn(B), GS((size_t) QH * HD / 256 * B);
    Buf<float2> zr((size_t) runs * B * QH);
    Buf<u32> X((size_t) QH * HD / 4 * B);
    lanes::run(S::jobs(B, runs), S::WV * 32, [&] { k_attn<S, B, GATHER>(m.K, m.V, Q, m.meta, qf, rb, bb, list, anc, lo, hi, part, zr, span, 2, 1e-9f); }, rng.u());
    lanes::run(B, FW * 32, [&] { k_attn_fin<S, B, FW, GP>(part, zr, raw, xs, xn, GS, out, X, runs, M::ROWS, (QH + 2 * KVH) * HD, HD); }, rng.u());

    Worst tight, image;
    double off = 0, all = 0;
    for (int b = 0; b < B; ++b) {
        double top = 0;
        for (int c = 0; c < QH * HD; ++c) top = std::max(top, (double) std::fabs(out[(size_t) b * QH * HD + c]));
        for (int c = 0; c < QH * HD; ++c) image.see(image8(X, B, b, c), out[(size_t) b * QH * HD + c] / std::max(top / 127, 5.9604645e-8));
        for (int h = 0; h < QH; ++h) {
            const int kv = h / S::HK;
            std::vector<double> y(HD), exact(HD), tied(HD);
            double z = 0, ze = 0, best = -1e300, tied_z = 0;
            for (int turn = 0; turn < 2; ++turn)
                for (const auto& chunk : view[(size_t) b]) {
                    double top_ = -1e300;
                    std::vector<double> x;
                    for (auto [s, unused] : chunk) {
                        const size_t sa = ((size_t) (s / kPage) * KVH + kv) * kPage + s % kPage;
                        long long dot = 0;
                        for (int d = 0; d < HD; ++d) {
                            const uint8_t* q = (const uint8_t*) (Q.p + (size_t) (b * QH + h) * S::QD);
                            const auto nib = [&](int plane) { return (int) ((uint32_t) (q[plane * HD / 2 + d / 2] >> (d & 1 ? 4 : 0)) << 28) >> 28; };
                            const int qi = S::KEYS == Keys::I8 ? (int8_t) q[d] : S::KEYS == Keys::I4 ? 16 * nib(0) + nib(1) : nib(0);
                            dot += (long long) qi * m.key8(sa, d);
                        }
                        x.push_back(held<S>((double) dot * m.mt(sa, 0) * qf[b * QH + h], 1.4426950408889634) + m.mt(sa, 1));
                        top_ = std::max(top_, x.back());
                    }
                    best = std::max(best, top_);
                    if (!turn || chunk.empty()) continue;
                    const double mc = std::exp2(top_ - best);
                    for (size_t i = 0; i < chunk.size(); ++i) {
                        const int s = chunk[i].first;
                        const size_t sa = ((size_t) (s / kPage) * KVH + kv) * kPage + s % kPage;
                        const double level = 127 * std::exp2(x[i] - top_), e = std::nearbyint(level);
                        const double tie = std::fabs(level - std::floor(level) - 0.5) < 1e-3 ? mc : 0;
                        z += mc * e * m.mt(sa, 2);
                        tied_z += tie * m.mt(sa, 2);
                        double dot = 0;
                        for (int d = 0; d < HD; ++d) dot += qs[(size_t) b * QH + h][(size_t) d] * m.kf[sa * HD + d];
                        const double ex = std::exp(held<S>(dot * m.score, 1) - best / 1.4426950408889634);
                        ze += ex;
                        for (int d = 0; d < HD; ++d) {
                            y[(size_t) d] += mc * e * m.value8(sa, d);
                            tied[(size_t) d] += tie * std::abs(m.value8(sa, d));
                            exact[(size_t) d] += ex * m.vf[sa * HD + d];
                        }
                    }
                }
            double norm = 0;
            for (int d = 0; d < HD; ++d) norm = std::max(norm, std::fabs(ze > 0 ? exact[(size_t) d] / ze : 0));
            norm = std::max(norm, 1e-6);
            for (int d = 0; d < HD; ++d) {
                double g = 1;
                if (GP) {
                    double r = 0;
                    for (int p = 0; p < GP; ++p) r += raw[(size_t) (p * B + b) * M::ROWS + (QH + 2 * KVH + h) * HD + d];
                    g = 1 / (1 + std::exp(-r * xs[b]));
                }
                const float got = out[((size_t) b * QH + h) * HD + d];
                const double own = z > 0 ? y[(size_t) d] / z * g : 0, room = z > 0 ? (tied[(size_t) d] * g + std::fabs(own) * tied_z) / z : 0;
                tight.see(own + std::max(std::fabs(got - own) - room, 0.0), own, norm);
                const double want = ze > 0 ? exact[(size_t) d] / ze * g : 0;
                off += (got - want) * (got - want);
                all += want * want;
            }
        }
    }
    report(name + ": against its own integers", tight, 1.5e-3);
    Worst whole;
    whole.see(std::sqrt(off / all), 0);
    report(name + ": against exact attention, L2", whole, loose);
    report(name + ": int8 for the next matrix", image, 0.502);
}

template <class S, int B> struct Scene {
    static constexpr int NP = 8, SPAN = 2, RUNS = 3, REFS = SPAN * RUNS, TILES = 3, LISTS = B / S::RL, ROW = S::QH * S::HD;
    static_assert(LISTS == 1 || S::ONE_LIST);
    Buf<u32> K{S::key_words(NP)}, V{S::value_words(NP)}, Q{(size_t) TILES * B * S::QH * S::QD}, list{(size_t) TILES * 2}, anc{(size_t) TILES * B};
    Buf<float> meta{S::meta_words(NP)}, qf{(size_t) TILES * B * S::QH};
    Buf<PageRef> refs{(size_t) TILES * (REFS + 1)};
    Buf<int> lo{(size_t) TILES * B}, hi{(size_t) TILES * B};
    struct Out {
        Buf<float> out{(size_t) TILES * B * ROW};
        Buf<u32> X{(size_t) TILES * B * ROW / 4};
    };

    explicit Scene(bool one_page) {
        for (Buf<u32>* b : {&K, &V, &Q})
            for (size_t i = 0; i < b->n; ++i) (*b)[i] = rng.u() ^ rng.u() << 16;
        for (int sa = 0; sa < NP * S::KVH * kPage; ++sa) {
            const float m = 0.5f + rng.f();
            meta[meta_at((u32) sa, 0)] = m * 1.0e-2f;
            meta[meta_at((u32) sa, 1)] = std::log2(m);
            meta[meta_at((u32) sa, 2)] = 127.f / m;
        }
        for (size_t i = 0; i < qf.n; ++i) qf[i] = 1.0e-2f * (0.5f + rng.f());
        for (int t = 0; t < TILES; ++t) {
            list[t * 2 + 1] = REFS;
            for (int b = 0; b < B; ++b) {
                lo[t * B + b] = 10 + 7 * t + b;
                hi[t * B + b] = 300 - 20 * t + b;
                anc[t * B + b] = 1u << b;
            }
            for (int i = 0; i <= REFS; ++i) {
                const u32 p = one_page ? 3u : (u32) (i + t) % NP;
                refs[t * (REFS + 1) + i] = {p, (int) p * kPage, (1u << B) - 1u, p == 3u ? 37u : 64u};
            }
        }
    }
    void attend(int tile, int tiles, float* part, float2* zr, int first = 0) {
        lanes::run(S::jobs(B, RUNS), S::WV * 32, [&] {
            lanes::bid.y = (u32) tile;
            lanes::grid.y = (u32) tiles;
            k_attn<S, B, false>(K, V, Q + first * (B * S::QH * S::QD), meta, qf + first * (B * S::QH), refs + first * (REFS + 1), nullptr, list + first * 2, anc + first * B,
                                lo + first * B, hi + first * B, part, zr, SPAN, 2, 0.f);
        }, rng.u());
    }
    void close(int tile, int tiles, const float* part, const float2* zr, float* xn, float* sums, float* out, u32* X) {
        lanes::run(B, 256, [&] {
            lanes::bid.y = (u32) tile;
            lanes::grid.y = (u32) tiles;
            k_attn_fin<S, B, 8, 0>(part, zr, nullptr, nullptr, xn, sums, out, X, RUNS, 0, 0, 0);
        }, rng.u());
    }
    Out apart() {
        Out o;
        for (int t = 0; t < TILES; ++t) {
            Buf<float> part((size_t) RUNS * B * ROW), xn(B), sums((size_t) ROW / 256 * B);
            Buf<float2> zr((size_t) RUNS * B * S::QH);
            attend(0, 1, part, zr, t);
            close(0, 1, part, zr, xn, sums, o.out + t * B * ROW, o.X + t * B * ROW / 4);
        }
        return o;
    }
    Out together() {
        Out o;
        Buf<float> part((size_t) TILES * RUNS * B * ROW), xn((size_t) TILES * B), sums((size_t) TILES * ROW / 256 * B);
        Buf<float2> zr((size_t) TILES * RUNS * B * S::QH);
        for (int t = 0; t < TILES; ++t) attend(t, TILES, part, zr);
        for (int t = 0; t < TILES; ++t) close(t, TILES, part, zr, xn, sums, o.out, o.X);
        return o;
    }
    void spoil() {
        const float bad_[3] = {NAN, INFINITY, -INFINITY};
        for (int kv = 0; kv < S::KVH; ++kv)
            for (int s = 37; s < kPage; ++s)
                for (int what = 0; what < 3; ++what) meta[meta_at(slot_at<S>(3u, kv, s), what)] = bad_[(s + what) % 3];
    }
    static std::string off(const Out& a, const Out& b) {
        size_t n = 0;
        for (size_t i = 0; i < a.out.n; ++i) n += !std::isfinite(b.out.p[i]) || a.out.p[i] != b.out.p[i];
        for (size_t i = 0; i < a.X.n; ++i) n += a.X.p[i] != b.X.p[i];
        return n ? std::to_string(n) + " of " + std::to_string(a.out.n + a.X.n) + " words differ" : "";
    }
};

template <class S, int B> static void share(const std::string& name) {
    for (const bool one_page : {true, false}) {
        Scene<S, B> s(one_page);
        const auto want = s.apart();
        double most = 0;
        for (size_t i = 0; i < want.out.n; ++i) most = std::max(most, (double) std::fabs(want.out.p[i]));
        const std::string tiled = s.off(want, s.together());
        expect(name + (one_page ? ": tiles in several runs, one page" : ": tiles in several runs"), tiled.empty() && most > 0, tiled);
        s.spoil();
        const std::string spoiled = s.off(want, s.apart());
        expect(name + ": what sits in unseen slots does not matter", spoiled.empty(), spoiled);
    }
}

void attention() {
    share<AttnShape<32, 2, 128, 8, Keys::I8, Feed::Scalar, true>, 4>("attn: one list");
    share<AttnShape<16, 1, 128, 8, Keys::I8, Feed::Scalar, true, 2>, 4>("attn: one list, two sums");
    share<AttnShape<16, 2, 256, 8, Keys::I8, Feed::Lane8, true>, 4>("attn: one list, lanes of 8");
    share<AttnShape<32, 2, 128, 8, Keys::I8, Feed::Row16, true>, 4>("attn: one list, lanes of 16");
    attend<AttnShape<32, 2, 128, 8>, 4, 2, 128, Pairing::Halves, 1, true, false, 4, 0>("attn: 16 heads a key, scalar", 3.87f, 0.08);
    attend<AttnShape<32, 2, 128, 8, Keys::I8, Feed::Row16>, 4, 1, 128, Pairing::Halves, 1, true, false, 8, 1>("attn: 16 heads a key, lanes", 3.87f, 0.08);
    attend<AttnShape<32, 2, 128, 8>, 4, 1, 0, Pairing::Halves, 1, true, false, 8, 0>("attn: nearly flat weights", 0.05f, 0.03);
    attend<AttnShape<16, 2, 256, 8, Keys::I8, Feed::Lane8>, 4, 2, 64, Pairing::Halves, 3, true, true, 4, 2>("attn: blocks, 8 heads a key", 2.f, 0.12);
    attend<AttnShape<16, 2, 256, 8, Keys::I8, Feed::Lane8>, 4, 1, 256, Pairing::Neighbours, 1, false, false, 4, 0>("attn: pages, 8 heads a key", 1.f, 0.14);
    attend<AttnShape<16, 1, 256, 8>, 2, 2, 256, Pairing::Neighbours, 1, true, false, 8, 0>("attn: one key head, 256", 2.f, 0.11);
    attend<AttnShape<16, 1, 256, 8, Keys::I8, Feed::Row16>, 2, 2, 256, Pairing::Halves, 1, true, false, 8, 0>("attn: one key head, 256, lanes", 2.f, 0.11);
    attend<AttnShape<64, 1, 512, 16>, 2, 1, 512, Pairing::Halves, 1, true, false, 16, 0>("attn: 64 heads a key, 512", 2.f, 0.08);
    attend<AttnShape<32, 2, 128, 8, Keys::I4>, 2, 1, 128, Pairing::Halves, 1, true, false, 8, 0>("attn: 4-bit keys", 2.f, 0.38);
    attend<AttnShape<32, 2, 128, 8, Keys::I4Fast>, 2, 1, 128, Pairing::Halves, 1, true, false, 8, 0>("attn: 4-bit keys and queries", 2.f, 0.49);
    attend<Softcapped<AttnShape<16, 8, 256, 8>, 50>, 16, 1, 256, Pairing::Halves, 1, true, false, 8, 0>("attn: softcap 50, 2 heads a key, (1 + w) on q and k", 2.f, 0.14);
    attend<Softcapped<AttnShape<16, 2, 512, 16>, 50>, 4, 1, 512, Pairing::Halves, 1, true, false, 8, 0>("attn: softcap 50, 8 heads a key, 512", 2.f, 0.14);
    attend<Softcapped<AttnShape<32, 2, 128, 8>, 3>, 4, 1, 128, Pairing::Halves, 1, true, false, 8, 0>("attn: softcap 3, 16 heads a key, scalar", 2.f, 0.14);
    attend<Softcapped<AttnShape<16, 2, 256, 8, Keys::I8, Feed::Lane8>, 3>, 4, 1, 256, Pairing::Halves, 1, true, true, 4, 0>("attn: softcap 3, blocks, lanes of 8", 2.f, 0.14);
}

}
