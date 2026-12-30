#include "split_engine.hpp"
#include <cassert>
#include <cstdio>
#include <random>

using namespace forge;
using namespace forge::split;
using namespace forge::ops;

namespace {
using X = forge::split::Half<2 * HALF_A>;
constexpr int hop = B * QH, pages = 5;
std::mt19937 rng(716);
std::vector<u32> keys(Whole::key_words(pages)), vals(Whole::value_words(pages)), q(hop * Whole::QD), anc(B);
std::vector<float> meta(Whole::meta_words(pages)), scales(hop), raw(PARTS_A * B * ROWS_A);
std::vector<PageRef> refs(pages + 1);
u32 list[2] = {0, pages};
int lo[B], hi[B];

struct Output {
    std::vector<float> part = std::vector<float>(pages * hop * HD, NAN);
    std::vector<float2> ends = std::vector<float2>(pages * hop, {NAN, NAN});
    std::vector<u32> x = std::vector<u32>(X::WORDS, ~0u);
    void finish(int rows, bool prefetch) {
        lanes::run(B, 512, [&] { forge::split::gather<PARTS_A>(part.data(), ends.data(), raw.data(), x.data(), pages, rows, prefetch); }, rng());
    }
    void compute(int rows, bool compact) {
        const int pairs = (rows + 1) / 2;
        lanes::run((compact ? pairs : B / 2) * pages, Whole::WV * 32, [&] {
            if (compact) k_attn_pairs<Whole, B>(keys.data(), vals.data(), q.data(), meta.data(), scales.data(), refs.data(), list, anc.data(), lo, hi, part.data(), ends.data(), 1, pairs);
            else k_attn<Whole, B, false>(keys.data(), vals.data(), q.data(), meta.data(), scales.data(), refs.data(), nullptr, list, anc.data(), lo, hi, part.data(), ends.data(), 1, 2, 0.f);
        }, rng());
    }
};

void fill() {
    for (auto* a : {&keys, &vals, &q})
        for (u32& x : *a) x = (u32) rng();
    for (float& x : raw) x = (float) ((int) (rng() % 201) - 100) * .012f;
    for (float& x : scales) x = .0005f + .000001f * (float) (rng() % 100);
    for (int i = 0; i < pages * PAGE; ++i) {
        meta[meta_at(i, 0)] = .007f;
        meta[meta_at(i, 1)] = .02f * (float) (i % 32);
        meta[meta_at(i, 2)] = 120.f;
    }
    for (int p = 0; p < pages; ++p) refs[p] = {(u32) p, p * PAGE, 65535u, p == pages - 1 ? kOwnPage | B : p == pages - 2 ? 39u : 64u};
    for (int b = 0; b < B; ++b) {
        anc[b] = (1u << (b + 1)) - 1;
        lo[b] = b;
        hi[b] = 230 + b;
    }
}

void short_tails() {
    Output whole;
    whole.compute(B, false);
    whole.finish(B, false);
    for (int rows = 1; rows <= B; ++rows) {
        Output test;
        test.compute(rows, true);
        const int n = ((rows + 1) & ~1) * QH;
        for (int r = 0; r < pages; ++r) {
            assert(!std::memcmp(&test.part[r * hop * HD], &whole.part[r * hop * HD], n * HD * sizeof(float)));
            assert(!std::memcmp(&test.ends[r * hop], &whole.ends[r * hop], n * sizeof(float2)));
            for (int i = n; i < hop; ++i) assert(std::isnan(test.ends[r * hop + i].x));
        }
        for (const bool prefetch : {false, true}) {
            std::fill(test.x.begin(), test.x.end(), ~0u);
            test.finish(rows, prefetch);
            for (int i = 0; i < X::SHARE + B; ++i) {
                if (i % B < rows) assert(test.x[i] == whole.x[i]);
                else if (i < X::SCALE || i >= X::SHARE) assert(test.x[i] == 0u);
            }
            for (int b = rows; b < B; ++b) {
                const float scale = __builtin_bit_cast(float, test.x[X::SCALE + b]);
                assert(scale > 0.f && scale / scale == 1.f);
            }
        }
    }
}

void merges() {
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33, 181, 230}) {
        std::vector<float> part(n * HD);
        std::vector<float2> ends(n);
        for (float& v : part) v = (float) ((int) (rng() % 20001) - 10000) * .013f;
        for (float2& e : ends) e = {.001f * (float) (rng() % 7000 + 1), .0007f * (float) (rng() % 10000)};
        f32x4 a[32]{}, b[32]{};
        float az[32]{}, bz[32]{};
        lanes::run(1, 32, [&] {
            const int i = lane_id();
            merge_runs<1>(part.data(), ends.data(), 0, i, n, false, a[i], az[i]);
            merge_runs<1>(part.data(), ends.data(), 0, i, n, true, b[i], bz[i]);
        }, rng());
        assert(!std::memcmp(a, b, sizeof a) && !std::memcmp(az, bz, sizeof az));
    }
}

std::string caught(const std::vector<Side*>& all, u32 first, u32 epoch) {
    try {
        all_went_on(all, first, epoch, "hand-off lost");
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

void notes() {
    Side side[3];
    u32 told[3][32]{};
    std::vector<Side*> all;
    for (int i = 0; i < 3; ++i) {
        side[i].own = i;
        side[i].told = told[i];
        told[i][16] = 1000;
        all.push_back(&side[i]);
    }
    assert(caught(all, 1000, 1000).empty());
    const auto note = [&](int card, u32 read, u32 why, u32 tag, u32 site) {
        told[card][0] = read;
        told[card][1] = why;
        told[card][2] = tag;
        told[card][3] = site;
    };
    note(0, 900, 1, 903, 1);
    assert(caught(all, 1000, 1000).empty());
    note(0, 1000, 2, 1014, 4096);
    assert(caught(all, 1000, 1000) == "hand-off lost: hub reason 2, layer 14, site 4096; twin no stop; third card no stop");
    note(1, 1000, 1, 1014, 6656);
    note(2, 1000, 1, 1013, 6656);
    assert(caught(all, 1000, 1000) == "hand-off lost: hub reason 2, layer 14, site 4096; twin reason 1, layer 14, site 6656; third card reason 1, layer 13, site 6656");
    note(0, 0, 0, 0, 0);
    note(1, 990, 1, 991, 1);
    note(2, 0, 0, 0, 0);
    assert(caught(all, 1000, 1000).empty());
    assert(caught(all, 985, 1000) == "hand-off lost: hub no stop; twin reason 1, layer -9, site 1; third card no stop");
    note(1, 0, 0, 0, 0);
    told[2][4 + LATE] = 1;
    assert(caught(all, 1000, 1000) == "hand-off lost: hub no stop; twin no stop; third card no stop, a product waited in vain for its other half");
    told[2][16] = 999;
    assert(stops(all, 1000, 1000) == "hub no stop; twin no stop; third card did not end");
}
}

int main() {
    fill();
    short_tails();
    merges();
    notes();
    std::puts("OK");
}
void forge::split::quit(const char* what, int) { throw std::runtime_error(what); }
