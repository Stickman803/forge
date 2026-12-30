#include "qwen4_kernels.cuh"
#include "indexer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace forge::qwen4;
using forge::u32;
using forge::u64;

static float bf(float v) {
    u32 u;
    std::memcpy(&u, &v, 4);
    u &= 0xffff0000u;
    std::memcpy(&v, &u, 4);
    return v;
}

static void turn(std::vector<double>& v, double pos) {
    for (int i = 0; i < 32; ++i) {
        const double a = pos * std::pow(1e7, -2.0 * i / 64), c = std::cos(a), s = std::sin(a), x = v[i], y = v[i + 32];
        v[i] = x * c - y * s;
        v[i + 32] = x * s + y * c;
    }
}

static std::vector<double> normed(std::vector<double> v, const float* g) {
    double ss = 0;
    for (double x : v) ss += x * x;
    const double n = 1 / std::sqrt(ss / IDX_D + 1e-6);
    for (int d = 0; d < IDX_D; ++d) v[d] *= n * g[d];
    return v;
}

static std::vector<double> bytes(std::vector<double> v) {
    double m = 0;
    for (double x : v) m = std::max(m, std::fabs(x));
    for (double& x : v) x = std::rint(x * 127 / m) * m / 127;
    return v;
}

int main(int argc, char** argv) {
    const int tiles = argc > 1 ? std::atoi(argv[1]) : 4, passes = argc > 2 ? std::atoi(argv[2]) : 3, start = argc > 3 ? std::atoi(argv[3]) : 2040;
    const int T = tiles * B, rows = passes * T, total = start + rows;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    std::vector<u32> w(IDX_W_WORDS), x((size_t) T * H / 4), blocks((size_t) T * IDX_LIST), list(T + 1);
    std::vector<float> wf((size_t) IDX_ROWS * H), sc(T), raw((size_t) T * IDX_ROWS), size(IDX_BLOCKS + 1);
    std::vector<u32> keys((size_t) (IDX_BLOCKS + 1) * IDX_WORDS), q((size_t) tiles * IDX_ASKED);
    std::vector<float> gk(IDX_D), gq(IDX_D), scores((size_t) T * IDX_BLOCKS);
    for (size_t i = 0; i < wf.size(); ++i) {
        wf[i] = bf(nd(rng) * 0.02f);
        u32 u;
        std::memcpy(&u, &wf[i], 4);
        w[i / 2] |= (u >> 16) << (16 * (i & 1));
    }
    for (int d = 0; d < IDX_D; ++d) gk[d] = 1 + 0.1f * nd(rng), gq[d] = 1 + 0.1f * nd(rng);
    u64 inc[QSA_ROT / 2];
    rope_table(inc, QSA_ROT, (double) QSA_ROPE_THETA);
    std::vector<std::vector<double>> pool;
    for (int b = 0; b < start / IDX_BLOCK; ++b) {
        std::vector<double> v(IDX_D);
        for (double& e : v) e = nd(rng);
        v = normed(v, gk.data());
        turn(v, 4.0 * b);
        v = bytes(v);
        double m = 0;
        for (double e : v) m = std::max(m, std::fabs(e));
        size[b] = (float) (m / 127);
        for (int d = 0; d < IDX_D; ++d) keys[(size_t) b * IDX_WORDS + d / 4] |= ((u32) std::lround(v[d] * 127 / m) & 255u) << (8 * (d % 4));
        pool.push_back(v);
    }
    std::vector<_Float16> kept((size_t) IDX_RING * IDX_D);
    std::vector<std::vector<double>> cells;
    for (int t = start / IDX_BLOCK * IDX_BLOCK; t < start; ++t) {
        std::vector<double> v(IDX_D);
        for (int d = 0; d < IDX_D; ++d) v[d] = kept[(size_t) (t % IDX_RING) * IDX_D + d] = (_Float16) nd(rng);
        cells.push_back(v);
    }
    Launch run;
    int wrong = 0, checked = 0, dropped = 0;
    double worst = 0;
    for (int p = 0; p < passes; ++p) {
        const int p0 = start + p * T;
        std::vector<int> xi((size_t) T * H);
        std::fill(x.begin(), x.end(), 0u);
        for (int t = 0; t < T; ++t) {
            sc[t] = 0.01f + 0.001f * (t % 7);
            for (int d = 0; d < H; ++d) {
                const int v = (int) std::clamp(std::lround(nd(rng) * 40), -127l, 127l);
                xi[(size_t) t * H + d] = v;
                x[(size_t) (t / B) * (B * H / 4) + (size_t) (d / 4) * B + t % B] |= (u32) (v & 255) << (8 * (d % 4));
            }
        }
        run.batches = tiles;
        const u32 step[2] = {(u32) p0 - 5u, 0u};
        run((IDX_ROWS + 7) / 8, 256, k_idx_proj, w.data(), x.data(), sc.data(), raw.data());
        run(1, 128, k_idx_keys, raw.data(), gk.data(), inc, kept.data(), keys.data(), size.data(), step, 5, RMS_EPS);
        run(B * IDX_QH, 128, k_idx_query, raw.data(), gq.data(), inc, q.data(), step, 5, RMS_EPS);
        const int leg = std::max(tiles / 2, 1);
        for (int from = 0; from < tiles; from += leg) {
            const int n = std::min(tiles - from, leg), row = from * B, have = (p0 + row + n * B) / IDX_BLOCK;
            run.batches = n;
            run((have + 31) / 32, 32, k_idx_score, q.data() + (size_t) from * IDX_ASKED, keys.data(), size.data(), scores.data(), have);
            run(B, have > IDX_PER * IDX_NEAR ? IDX_FAR : IDX_NEAR, have > IDX_PER * IDX_NEAR ? k_idx_select<IDX_FAR> : k_idx_select<IDX_NEAR>, scores.data(),
                blocks.data() + (size_t) row * IDX_LIST, list.data() + row, step, 5 + row, row);
        }
        run.batches = tiles;
        if (list[T] != (u32) T * IDX_SPAN) ++wrong;
        std::vector<std::vector<double>> want(T, std::vector<double>(IDX_ROWS));
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < IDX_ROWS; ++r) {
                double s = 0;
                for (int d = 0; d < H; ++d) s += (double) wf[(size_t) r * H + d] * xi[(size_t) t * H + d];
                want[t][r] = s * sc[t];
                worst = std::max(worst, std::fabs(want[t][r] - raw[(size_t) t * IDX_ROWS + r]));
            }
        for (const auto& r : want) {
            cells.push_back(r);
            if (cells.size() < IDX_BLOCK) continue;
            std::vector<double> v(IDX_D);
            for (int d = 0; d < IDX_D; ++d) v[d] = (cells[0][d] + cells[1][d] + cells[2][d] + cells[3][d]) / 4;
            v = normed(v, gk.data());
            turn(v, 4.0 * pool.size());
            pool.push_back(bytes(v));
            cells.clear();
        }
        for (int t = 0; t < T; ++t) {
            const int n = p0 + t + 1, full = n / 4, rest = n % 4;
            std::vector<double> s(full, 0.0);
            for (int h = 0; h < IDX_QH; ++h) {
                std::vector<double> v(want[t].begin() + (1 + h) * IDX_D, want[t].begin() + (2 + h) * IDX_D);
                v = normed(v, gq.data());
                turn(v, p0 + t);
                v = bytes(v);
                for (int b = 0; b < full; ++b) {
                    double dot = 0;
                    for (int d = 0; d < IDX_D; ++d) dot += v[d] * pool[b][d];
                    s[b] += std::max(dot, 0.0);
                }
            }
            std::vector<int> o(full);
            std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return s[a] > s[b]; });
            std::vector<u32> seen(IDX_BLOCKS + 1, 0u);
            for (int i = 0; i < std::min(full, IDX_KEEP); ++i) seen[o[i]] = 15u;
            dropped += full > IDX_KEEP;
            if (rest) seen[full] = (1u << rest) - 1u;
            std::vector<u32> got(IDX_BLOCKS + 1, 0u);
            int cellsum = 0, order = -1;
            for (int i = 0; i < IDX_LIST; ++i) {
                const u32 r = blocks[(size_t) t * IDX_LIST + i];
                if (!(r & 15u)) continue;
                if ((int) (r >> 4) <= order) ++wrong;
                order = (int) (r >> 4);
                got[r >> 4] = r & 15u;
                cellsum += __builtin_popcount(r & 15u);
            }
            int diff = 0;
            const double edge = full > IDX_KEEP ? s[o[IDX_KEEP - 1]] : 0.0;
            for (int b = 0; b <= IDX_BLOCKS; ++b) diff += got[b] != seen[b] && (b >= full || std::fabs(s[b] - edge) > 1e-3 * edge);
            if (diff || cellsum != std::min(full, IDX_KEEP) * 4 + rest || list[t] != (u32) t * IDX_SPAN) {
                ++wrong;
                std::printf("row %d: %d blocks differ, %d cells\n", p0 + t, diff, cellsum);
            }
            ++checked;
        }
    }
    std::printf("INDEXER %s: %d rows from %d to %d, %d with blocks left out, projection off by at most %.2e\n", wrong ? "FAILED" : "OK", checked, start, total, dropped, worst);

    using S = AttnHalf;
    const int n = 1024;
    std::vector<float> qf((size_t) B * QSA_QFULL_HALF), kr((size_t) B * QSA_KV_HALF), vr((size_t) B * QSA_KV_HALF), gn(QSA_HD, 1.f);
    std::vector<u32> Q((size_t) B * S::QH * S::QD), K_(S::key_words(QSA_MAX_PAGES)), V_(S::value_words(QSA_MAX_PAGES)), pos(B), slot(B), anc(B), pl(2);
    std::vector<float> meta(S::meta_words(QSA_MAX_PAGES)), qs((size_t) B * S::QH), pa((size_t) B * S::QH * S::HD), pb(pa.size());
    std::vector<float2> za((size_t) B * S::QH), zb(za.size());
    std::vector<int> lo(B), hi(B);
    std::vector<PageRef> refs(QSA_MAX_PAGES + 1);
    run.batches = 1;
    for (int p0 = 0; p0 < n; p0 += B) {
        for (auto* v : {&qf, &kr, &vr})
            for (float& e : *v) e = nd(rng);
        const u32 at = (u32) p0;
        run(1, 32, k_qsa_meta, &at, 0, pos.data(), slot.data(), lo.data(), hi.data(), anc.data(), refs.data(), pl.data());
        run((B * (S::QH + 2 * S::KVH) + 7) / 8, 256, k_qsa_prep<S, B, QSA_ROT>, qf.data(), kr.data(), vr.data(), gn.data(), gn.data(), inc, pos.data(),
            slot.data(), Q.data(), K_.data(), V_.data(), qs.data(), meta.data(), RMS_EPS, QSA_SCORE);
    }
    run(S::jobs(B, 1), S::WV * 32, k_attn<S, B, false>, K_.data(), V_.data(), Q.data(), meta.data(), qs.data(), refs.data(), (const u32*) nullptr, pl.data(),
        anc.data(), lo.data(), hi.data(), pa.data(), za.data(), QSA_MAX_PAGES, 1, 0.f);
    std::fill(scores.begin(), scores.end(), 1.f);
    const u32 last = (u32) (n - B);
    run(B, IDX_FAR, k_idx_select<IDX_FAR>, scores.data(), blocks.data(), list.data(), &last, 0, 0);
    run(AttnRows::jobs(B, 1), AttnRows::WV * 32, k_attn_rows, K_.data(), V_.data(), Q.data(), meta.data(), qs.data(), blocks.data(), list.data(), pb.data(), zb.data(), IDX_SPAN);
    double num = 0, den = 0;
    for (int h = 0; h < B * S::QH; ++h)
        for (int d = 0; d < S::HD; ++d) {
            const double a = pa[(size_t) h * S::HD + d] / za[h].x, b = pb[(size_t) h * S::HD + d] / zb[h].x;
            num += (a - b) * (a - b);
            den += a * a;
        }
    const double off = std::sqrt(num / den);
    std::printf("ROWS ATTENTION %s: all %d cells picked, against every page: relative difference %.2e\n", off < 1e-2 ? "OK" : "FAILED", n, off);

    constexpr int TWO = 2, PART = B * S::QH * S::HD;
    const int pages = (n + kPage - 1) / kPage;
    const auto twice = [](auto v, size_t each) {
        v.resize(each);
        v.insert(v.end(), v.begin(), v.end());
        return v;
    };
    const auto Q2 = twice(Q, Q.size());
    const auto qs2 = twice(qs, qs.size());
    const auto anc2 = twice(anc, anc.size());
    const auto lo2 = twice(lo, lo.size()), hi2 = twice(hi, hi.size());
    const auto pl2 = twice(pl, 2);
    const auto blocks2 = twice(blocks, (size_t) B * IDX_LIST);
    std::vector<u32> list2(TWO * B + 1);
    for (int i = 0; i <= TWO * B; ++i) list2[i] = (u32) (i * IDX_SPAN);
    std::vector<float> one[2];
    double worst_split = 0;
    for (int kind = 0; kind < 2; ++kind)
        for (int teams : {1, 3, 7, 20}) {
            const int count = kind ? IDX_SPAN : pages, span = attn_span(count, teams), runs = (count + span - 1) / span;
            std::vector<float> part((size_t) TWO * runs * PART), out((size_t) TWO * PART);
            std::vector<float2> zr((size_t) TWO * runs * B * S::QH);
            const auto refs2 = twice(refs, (size_t) runs * span + 1);
            Launch both;
            both.batches = TWO;
            if (kind)
                both(AttnRows::jobs(B, runs), AttnRows::WV * 32, k_attn_rows, K_.data(), V_.data(), Q2.data(), meta.data(), qs2.data(), blocks2.data(), list2.data(), part.data(), zr.data(), span);
            else
                both(S::jobs(B, runs), S::WV * 32, k_attn<S, B, false>, K_.data(), V_.data(), Q2.data(), meta.data(), qs2.data(), refs2.data(), (const u32*) nullptr, pl2.data(),
                     anc2.data(), lo2.data(), hi2.data(), part.data(), zr.data(), span, 1, 0.f);
            both(B, 128, k_attn_fin<S, B, 4, 0>, part.data(), zr.data(), (const float*) nullptr, (const float*) nullptr, (float*) nullptr, (float*) nullptr, out.data(), (u32*) nullptr, runs, 0, 0, 0);
            if (teams == 1) one[kind] = out;
            double most = 0, all = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                most = std::max(most, std::fabs((double) out[i] - one[kind][i % PART]));
                all += (double) one[kind][i % PART] * one[kind][i % PART];
            }
            const double own = most / std::sqrt(all / (double) out.size());
            worst_split = std::max(worst_split, own);
            std::printf("  %s, two tiles, %d runs of %d: against one run %.2e at most\n", kind ? "picked cells" : "whole pages", runs, span, own);
        }
    std::printf("SPLIT ATTENTION %s\n", worst_split < 1e-5 ? "OK" : "FAILED");
    return wrong || off >= 1e-2 || worst_split >= 1e-5;
}
