#include "models/qwen4/qwen4_kernels.cuh"
#include "picture_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace forge::qwen4;
using forge::exec::Picture;
using forge::exec::read_picture;
using forge::exec::rope_place;
using forge::exec::sight_of;
using forge::u32;
using forge::u64;

namespace {

int g_bad = 0;
void check(const char* name, bool ok) {
    g_bad += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
}

void save(const std::string& path, const std::vector<char>& raw) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(raw.data(), 1, raw.size(), f) != raw.size()) std::exit(2);
    std::fclose(f);
}

template <class T> void add(std::vector<char>& raw, const T& x) {
    const char* p = reinterpret_cast<const char*>(&x);
    raw.insert(raw.end(), p, p + sizeof(x));
}

void files(const std::string& path) {
    constexpr int W = 8, N = 6;
    std::vector<float> want;
    for (int i = 0; i < W * N; ++i) want.push_back(float(i - 20) * 0.5f);
    std::vector<char> plain, half, grid;
    for (const int32_t x : {0x31455653, N, 3, 2, W}) add(grid, x);
    for (const float x : want) {
        add(plain, x);
        add(grid, x);
        add(half, uint16_t(__builtin_bit_cast(uint32_t, x) >> 16));
    }
    save(path, plain);
    Picture p = read_picture(path, N, W);
    check("float32 rows", p.rows == want && p.nx == 0);
    save(path, half);
    p = read_picture(path, N, W);
    check("BF16 rows are widened", p.rows == want && p.nx == 0);
    save(path, grid);
    p = read_picture(path, N, W);
    check("rows with a grid", p.rows == want && p.nx == 3 && p.ny == 2);
    check("another row count is refused", read_picture(path, N - 1, W).rows.empty());
    grid[8] = 4;
    save(path, grid);
    check("a grid that is not the row count is refused", read_picture(path, N, W).rows.empty());
    plain.pop_back();
    save(path, plain);
    check("a short file is refused", read_picture(path, N, W).rows.empty());
    std::remove(path.c_str());
    check("a missing file is refused", read_picture(path, N, W).rows.empty());
    check("width and patch by model", sight_of(248320).width == 2048 && sight_of(248320).patch == 248056 && sight_of(262144).width == 3072 &&
                                          sight_of(262144).patch == 10 && sight_of(202048).width == 6656 && sight_of(202048).patch == 200092);
}

struct Part {
    int text, ny, nx;
};

std::vector<uint32_t> reference(const std::vector<Part>& parts) {
    std::vector<uint32_t> out;
    int next = 0;
    for (const Part& part : parts) {
        for (int i = 0; i < part.text; ++i, ++next) out.insert(out.end(), 3, uint32_t(next));
        for (int r = 0; r < part.ny; ++r)
            for (int c = 0; c < part.nx; ++c) for (const int x : {next, next + r, next + c}) out.push_back(uint32_t(x));
        next += std::max(part.ny, part.nx);
    }
    return out;
}

std::vector<uint32_t> placed(const std::vector<Part>& parts) {
    std::vector<uint32_t> out;
    int32_t next = 0;
    uint32_t thw[3];
    for (const Part& part : parts) {
        for (int i = 0; i < part.text; ++i) {
            rope_place(nullptr, next, thw);
            out.insert(out.end(), thw, thw + 3);
        }
        for (int i = 0; i < part.ny * part.nx; ++i) {
            const forge::exec::Spot s{nullptr, i / part.nx, i % part.nx, std::max(part.ny, part.nx)};
            rope_place(&s, next, thw);
            out.insert(out.end(), thw, thw + 3);
        }
    }
    return out;
}

void positions() {
    check("positions, wide picture", placed({{5, 3, 7}, {4, 0, 0}}) == reference({{5, 3, 7}, {4, 0, 0}}));
    check("positions, tall picture first", placed({{0, 9, 2}, {6, 0, 0}}) == reference({{0, 9, 2}, {6, 0, 0}}));
    check("positions, two pictures side by side", placed({{3, 4, 4}, {0, 1, 1}, {2, 34, 60}, {9, 0, 0}}) == reference({{3, 4, 4}, {0, 1, 1}, {2, 34, 60}, {9, 0, 0}}));
}

template <class S> double turned(const std::vector<u32>& want_places, bool wrong) {
    constexpr int KV = S::KVH, HD = S::HD, FIRST = 4, ROWS = 2 * B;
    Launch run;
    std::vector<u32> from(STEP_WORDS, 0u), step(STEP_WORDS, 0u), pos(ROWS * AXES), slot(ROWS), anc(ROWS), list(4);
    from[0] = 100;
    std::copy(want_places.begin(), want_places.begin() + (FIRST + ROWS) * AXES, from.begin() + STEP_HEAD);
    std::vector<int> lo(ROWS), hi(ROWS);
    std::vector<PageRef> refs(2 * (QSA_MAX_PAGES + 1));
    run(1, 32, k_step_in, from.data(), step.data());
    if (step != from) return 1e9;
    run.batches = 2;
    run(1, 32, k_qsa_meta, step.data(), FIRST, pos.data(), slot.data(), lo.data(), hi.data(), anc.data(), refs.data(), list.data());
    for (int r = 0; r < ROWS; ++r) if (slot[size_t(r)] != u32(100 + FIRST + r) || hi[size_t(r)] != 100 + FIRST + r) return 1e9;
    std::vector<float> q(size_t(ROWS) * S::QH * 2 * HD), k(size_t(ROWS) * KV * HD), v(k.size()), gain(HD, 1.f), qf(size_t(ROWS) * S::QH);
    u32 seed = 7;
    for (std::vector<float>* x : {&q, &k, &v}) for (float& y : *x) y = float(int((seed = seed * 1664525u + 1013904223u) >> 16) - 32768) / 32768.f;
    const int pages = (100 + FIRST + ROWS) / kPage + 1;
    std::vector<u32> Q(size_t(ROWS) * S::QH * S::QD), K(S::key_words(pages)), V(S::value_words(pages));
    std::vector<float> meta(S::meta_words(pages));
    u64 inc[QSA_ROT / 2];
    rope_table(inc, QSA_ROT, double(QSA_ROPE_THETA));
    run((B * (S::QH + 2 * KV) + 7) / 8, 256, k_qsa_prep<S, B, QSA_ROT>, q.data(), k.data(), v.data(), gain.data(), gain.data(), inc, pos.data(), slot.data(),
        Q.data(), K.data(), V.data(), qf.data(), meta.data(), RMS_EPS, QSA_SCORE);
    double worst = 0;
    for (int r = 0; r < ROWS; ++r)
        for (int h = 0; h < KV; ++h) {
            const float* x = k.data() + (size_t(r) * KV + size_t(h)) * HD;
            double ss = 0;
            for (int i = 0; i < HD; ++i) ss += double(x[i]) * x[i];
            const double n = 1 / std::sqrt(ss / HD + double(RMS_EPS));
            std::vector<double> want(x, x + HD);
            for (double& y : want) y *= n;
            for (int i = 0; i < QSA_ROT / 2; ++i) {
                const double at = from[STEP_HEAD + size_t(FIRST + r) * AXES + size_t(wrong ? 0 : i % 3)] * std::pow(double(QSA_ROPE_THETA), -2.0 * i / QSA_ROT);
                const double a = want[size_t(i)], b = want[size_t(i + QSA_ROT / 2)];
                want[size_t(i)] = a * std::cos(at) - b * std::sin(at);
                want[size_t(i + QSA_ROT / 2)] = a * std::sin(at) + b * std::cos(at);
            }
            const u32 sa = forge::ops::slot_at<S>(slot[size_t(r)] / kPage, h, int(slot[size_t(r)] % kPage));
            const float scale = meta[forge::ops::meta_at(sa, 0)];
            const int8_t* got = reinterpret_cast<const int8_t*>(K.data()) + size_t(sa) * HD;
            for (int i = 0; i < HD; ++i) worst = std::max(worst, std::fabs(got[i] * double(scale) - want[size_t(i)]) / double(scale));
        }
    return worst;
}

}

int main(int, char** argv) {
    files(std::string(argv[0]) + ".rows");
    positions();
    const std::vector<u32> text = reference({{16, 0, 0}}), seen = reference({{3, 3, 4}, {4, 0, 0}});
    check("rope of text, whole card", turned<AttnS>(text, false) < 0.52);
    check("rope of a picture, whole card", turned<AttnS>(seen, false) < 0.52);
    check("rope of a picture, half card", turned<AttnHalf>(seen, false) < 0.52);
    check("control: one axis for all pairs is caught", turned<AttnS>(seen, true) > 2.0);
    std::printf("%s\n", g_bad ? "FAILED" : "ALL OK");
    return g_bad != 0;
}
