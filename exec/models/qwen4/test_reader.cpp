#include "qwen4_kernels.cuh"
#include "group.cuh"
#include "indexer.cuh"
#include "reader.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace forge::qwen4 {
__global__ void __launch_bounds__(256) k_glu_apart(const float* gate_up_, u32* image_, int T_) {
    const int u = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), t = u / (F / 256), cb = u % (F / 256), lane = lane_id();
    if (t >= rfl(T_)) return;
    const Gptr<const f32x4> g = (Gptr<const f32x4>) (uni_g(gate_up_) + (size_t) t * 2 * F + cb * 256 + lane * 8);
    f32x4 v[2] = {g[0], g[1]};
    const f32x4 up[2] = {g[F / 4], g[F / 4 + 1]};
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i / 4][i % 4] = act<Act::Silu>(v[i / 4][i % 4], 0.f) * up[i / 4][i % 4];
        m = fmaxf(m, fabsf(v[i / 4][i % 4]));
    }
    m = fmaxf(m, xlanef<1>(m));
    m = fmaxf(m, xlanef<2>(m));
    m = fmaxf(m, xlanef<4>(m));
    const float k = m > 0.f ? 127.f / m : 0.f;
    u32x2 q = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i / 4] |= ((u32) (int) __builtin_rintf(v[i / 4][i % 4] * k) & 255u) << (i % 4 * 8);
    const Gptr<u32> row = uni_g(image_) + (size_t) t * GLU_IMAGE;
    *(Gptr<u32x2>) (row + cb * 64 + lane * 2) = q;
    if (lane % 8 == 0) ((Gptr<float>) row)[F / 4 + cb * 4 + lane / 8] = m * (1.f / 127.f);
}
}

using namespace forge::qwen4;
using forge::u32;

static std::mt19937 rng(5);
static float nd() {
    static std::normal_distribution<float> d;
    return d(rng);
}
static float half_at(const uint8_t* p) {
    _Float16 h;
    std::memcpy(&h, p, 2);
    return (float) h;
}
static void put_half(uint8_t* p, float v) {
    const _Float16 h = (_Float16) v;
    std::memcpy(p, &h, 2);
}

static void open_q8(const uint8_t* p, double* w) {
    for (int b = 0; b < 8; ++b)
        for (int i = 0; i < 32; ++i) w[b * 32 + i] = (double) half_at(p + b * 34) * (int8_t) p[b * 34 + 2 + i];
}
static void make_q8(uint8_t* p) {
    for (int b = 0; b < 8; ++b) {
        put_half(p + b * 34, 0.0004f * std::exp(0.3f * nd()));
        for (int i = 0; i < 32; ++i) p[b * 34 + 2 + i] = (uint8_t) (int8_t) std::clamp((int) std::lround(45 * nd()), -127, 127);
    }
}
static void open_q5k(const uint8_t* p, double* w) {
    u32 s[3];
    std::memcpy(s, p + 4, 12);
    const u32 ls[2] = {s[0] & 0x3f3f3f3fu, (s[2] & 0x0f0f0f0fu) | ((s[0] >> 6) & 0x03030303u) << 4}, ms[2] = {s[1] & 0x3f3f3f3fu, ((s[2] >> 4) & 0x0f0f0f0fu) | ((s[1] >> 6) & 0x03030303u) << 4};
    for (int c = 0; c < 256; ++c) {
        const int j = c / 32, i = c % 32, lo = (p[48 + c / 64 * 32 + i] >> (c / 32 % 2 * 4)) & 15, hi = (p[16 + i] >> j) & 1;
        w[c] = (double) half_at(p) * ((ls[j / 4] >> (j % 4 * 8)) & 255) * (lo | hi << 4) - (double) half_at(p + 2) * ((ms[j / 4] >> (j % 4 * 8)) & 255);
    }
}
static void make_q5k(uint8_t* p) {
    for (int i = 0; i < 176; ++i) p[i] = (uint8_t) rng();
    put_half(p, 0.0001f);
    put_half(p + 2, 0.0015f);
}
static void open_q4k(const uint8_t* p, double* w) {
    u32 s[3];
    std::memcpy(s, p + 4, 12);
    const u32 ls[2] = {s[0] & 0x3f3f3f3fu, (s[2] & 0x0f0f0f0fu) | ((s[0] >> 6) & 0x03030303u) << 4}, ms[2] = {s[1] & 0x3f3f3f3fu, ((s[2] >> 4) & 0x0f0f0f0fu) | ((s[1] >> 6) & 0x03030303u) << 4};
    for (int c = 0; c < 256; ++c) {
        const int j = c / 32, q = (p[16 + c / 64 * 32 + c % 32] >> (c / 32 % 2 * 4)) & 15;
        w[c] = (double) half_at(p) * ((ls[j / 4] >> (j % 4 * 8)) & 255) * q - (double) half_at(p + 2) * ((ms[j / 4] >> (j % 4 * 8)) & 255);
    }
}
static void make_q4k(uint8_t* p) {
    for (int i = 0; i < 144; ++i) p[i] = (uint8_t) rng();
    put_half(p, 0.0002f);
    put_half(p + 2, 0.0015f);
}
static void open_iq4(const uint8_t* p, double* w) {
    static const int level[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int c = 0; c < 256; ++c) {
        const int j = c / 32, i = c % 32, low = (p[4 + j / 2] >> (j % 2 * 4)) & 15, high = ((p[2 + j / 4] >> (j % 4 * 2)) & 3) << 4;
        w[c] = (double) half_at(p) * ((low | high) - 32) * level[(p[8 + j * 16 + i % 16] >> (i / 16 * 4)) & 15];
    }
}
static void make_iq4(uint8_t* p) {
    for (int i = 0; i < 136; ++i) p[i] = (uint8_t) rng();
    put_half(p, 0.00001f);
}
static void open_q6k(const uint8_t* p, double* w) {
    for (int c = 0; c < 256; ++c) {
        const int half = c / 128, q = c % 128 / 32, i = c % 32;
        const int lo = (p[half * 64 + q % 2 * 32 + i] >> (q / 2 * 4)) & 15, hi = (p[128 + half * 32 + i] >> (2 * q)) & 3;
        w[c] = (double) half_at(p + 208) * (int8_t) p[192 + c / 16] * ((lo | hi << 4) - 32);
    }
}
static void make_q6k(uint8_t* p) {
    for (int i = 0; i < 210; ++i) p[i] = (uint8_t) rng();
    for (int i = 192; i < 208; ++i) p[i] = (uint8_t) (int8_t) (60 + rng() % 60 - (rng() % 7 == 0 ? 160 : 0));
    put_half(p + 208, 0.00001f);
}

template <class W>
static bool gated(const char* name, int T, void (*make)(uint8_t*)) {
    constexpr int STEP = IMAGE * 4;
    std::vector<uint8_t> w[2];
    for (auto& v : w) {
        v.resize((size_t) F * (H / 256) * W::BYTES + 64);
        for (int b = 0; b < F * (H / 256); ++b) make(v.data() + (size_t) b * W::BYTES);
    }
    std::vector<float> x((size_t) T * H), both((size_t) T * 2 * F, NAN), one((size_t) T * F, NAN);
    for (float& v : x) v = nd() * 3;
    std::vector<u32> image((size_t) T * IMAGE), want((size_t) T * GLU_IMAGE), got(want.size());
    Launch run;
    run(T, 256, k_read_image, x.data(), (const u32*) nullptr, (const float*) nullptr, image.data());
    const WideLaunch A = wide_launch<H>(F, T), G = wide_launch<H>(2 * F, T);
    run.batches = A.batches;
    for (int s = 0; s < 2; ++s) run(A.blocks, 256, k_wide<W, H, STEP>, w[s].data(), image.data(), both.data() + s * F, F, 2 * F, T, A.run, A.teams, 0, 0, H / 256);
    run.batches = G.batches;
    run(G.blocks, 256, k_wide_gated<W, H, STEP>, w[0].data(), w[1].data(), image.data(), one.data(), F, F, T, G.run, G.teams);
    run.batches = 1;
    run((T * (F / 256) + 7) / 8, 256, k_glu_apart, both.data(), want.data(), T);
    run((T * (F / 256) + 7) / 8, 256, k_image<F, 64, GLU_IMAGE * 4>, one.data(), got.data(), T);
    size_t off = 0, live = 0;
    for (size_t i = 0; i < want.size(); ++i) off += want[i] != got[i], live += want[i] != 0;
    const bool fine = !off && live > want.size() / 2;
    std::printf("gate and up in one pass, %s, %d tokens: %zu of %zu words differ from two passes, %zu are not zero: %s\n", name, T, off, want.size(), live, fine ? "OK" : "WRONG");
    return fine;
}

static bool first_rows() {
    const int T = 21, all = IDX_ROWS;
    std::vector<unsigned short> w((size_t) all * H);
    for (auto& v : w) v = (unsigned short) (std::bit_cast<u32>(nd()) >> 16);
    std::vector<float> x((size_t) T * H), full((size_t) T * all, -7.f), part(full);
    for (float& v : x) v = nd();
    std::vector<u32> image((size_t) T * IMAGE);
    Launch run;
    run(T, 256, k_read_image, x.data(), (const u32*) nullptr, (const float*) nullptr, image.data());
    const auto read = [&](int rows, float* y) { run(((T + 7) / 8 * ((rows + 7) / 8) + 7) / 8, 256, k_read_dense<unsigned short, u32>, w.data(), image.data(), y, rows, all, T); };
    read(all, full.data());
    read(IDX_D, part.data());
    bool fine = true;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < all; ++r) fine &= r < IDX_D ? part[(size_t) t * all + r] == full[(size_t) t * all + r] && full[(size_t) t * all + r] != -7.f : part[(size_t) t * all + r] == -7.f;
    std::printf("the indexer's key rows alone: %s\n", fine ? "OK" : "WRONG");
    return fine;
}

template <class W, int COLS>
static double wide(const char* name, int rows, int T, void (*make)(uint8_t*), void (*open)(const uint8_t*, double*), Cut cut = {}) {
    if (!cut.all) cut.all = COLS / 256;
    const auto place = [&](int r, int c) { return (size_t) ((cut.rows ? r + r / cut.rows * cut.rows : r) * cut.all + (cut.parts ? c + c / cut.parts * cut.parts : c)) * W::BYTES; };
    std::vector<uint8_t> w(place(rows - 1, COLS / 256 - 1) + W::BYTES + 64);
    std::vector<double> d((size_t) rows * COLS);
    for (int b = 0; b < rows * (COLS / 256); ++b) {
        uint8_t* at = w.data() + place(b / (COLS / 256), b % (COLS / 256));
        make(at);
        open(at, d.data() + (size_t) b * 256);
    }
    std::vector<float> x((size_t) T * COLS);
    for (float& v : x) v = nd();
    std::vector<u32> image((size_t) T * image_bytes(COLS, 64) / 4);
    Launch run;
    run((T * (COLS / 256) + 7) / 8, 256, k_image<COLS>, x.data(), image.data(), T);
    const WideLaunch L = wide_launch<COLS>(rows, T);
    const int parts = std::max(COLS / 2048, 1);
    std::vector<float> y((size_t) parts * T * rows, NAN);
    run.batches = L.batches;
    run(L.blocks, 256, k_wide<W, COLS>, w.data(), image.data(), y.data(), rows, rows, T, L.run, L.teams, cut.rows, cut.parts, cut.all);
    double num = 0, den = 0, worst = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double want = 0, got = 0, mag = 0;
            for (int c = 0; c < COLS; ++c) {
                const double e = d[(size_t) r * COLS + c] * x[(size_t) t * COLS + c];
                want += e;
                mag += e * e;
            }
            for (int p = 0; p < parts; ++p) got += y[((size_t) p * T + t) * rows + r];
            num += (got - want) * (got - want);
            den += want * want;
            worst = std::max(worst, std::fabs(got - want) / std::sqrt(mag));
        }
    const double off = std::sqrt(num / den);
    std::printf("%s %d x %d, %d tokens: relative difference %.2e, worst %.2e\n", name, rows, COLS, T, off, worst);
    return worst > 0.12 || !(off < 0.03) ? 1 : off;
}

static double native() {
    using X = RowExperts;
    const int T = 40, pairs = T * K, held = 5;
    std::vector<uint8_t> blob((size_t) held * X::BYTES);
    std::vector<double> up((size_t) held * 2 * F * H), down((size_t) held * H * F);
    std::vector<u32> where(NE * 2, kNotHeld);
    for (int e = 0; e < held; ++e) {
        where[(size_t) (40 + e) * 2] = where[(size_t) (40 + e) * 2 + 1] = (u32) (held - 1 - e);
        uint8_t* p = blob.data() + (size_t) e * X::BYTES;
        for (int i = 0; i < 2 * F * (H / 256); ++i) make_iq4(p + i * 136), open_iq4(p + i * 136, up.data() + (size_t) e * 2 * F * H + (size_t) i * 256);
        for (int i = 0; i < H * (F / 256); ++i) make_q4k(p + X::UP_BYTES + i * 144), open_q4k(p + X::UP_BYTES + i * 144, down.data() + (size_t) e * H * F + (size_t) i * 256);
    }
    std::vector<float> x((size_t) T * H), weight(pairs);
    std::vector<u32> pick(pairs), image((size_t) T * IMAGE);
    for (float& v : x) v = nd();
    std::vector<double> want((size_t) T * H);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int e = (t * 3 + k) % 9;
            pick[t * K + k] = 40 + e;
            const float share = weight[t * K + k] = std::fabs(nd());
            if (e >= held) continue;
            const size_t slot = held - 1 - e;
            double h[F];
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int d = 0; d < H; ++d) g += up[(slot * 2 * F + f) * H + d] * x[(size_t) t * H + d], u += up[(slot * 2 * F + F + f) * H + d] * x[(size_t) t * H + d];
                h[f] = g / (1 + std::exp(-g)) * u;
            }
            for (int d = 0; d < H; ++d) {
                double y = 0;
                for (int f = 0; f < F; ++f) y += down[(slot * H + d) * F + f] * h[f];
                want[(size_t) t * H + d] += share * y;
            }
        }
    Launch run;
    const int most = most_runs(T, held);
    std::vector<u32> head(4), runs(most * 4), member(pairs + 8), slot(pairs), hid((size_t) pairs * HID_IMAGE);
    std::vector<float> stage((size_t) pairs * H);
    std::vector<Half> got((size_t) T * H);
    run(T, 256, k_read_image, x.data(), pick.data(), weight.data(), image.data());
    run(1, 256, k_read_plan, image.data(), where.data(), head.data(), runs.data(), member.data(), slot.data(), pairs);
    const u32* rows = (const u32*) blob.data();
    run(most * (F / 32), 256, k_read_up<X>, head.data(), runs.data(), rows, (const u32*) nullptr, image.data(), member.data(), hid.data());
    run(most * (H / 256), 256, k_read_down<X, float>, head.data(), runs.data(), rows, (const u32*) nullptr, hid.data(), stage.data());
    run(T, 256, k_read_sum<float>, image.data(), slot.data(), stage.data(), got.data());
    double num = 0, den = 0;
    for (size_t i = 0; i < want.size(); ++i) num += (got[i] - want[i]) * (got[i] - want[i]), den += want[i] * want[i];
    const double off = std::sqrt(num / den);
    std::printf("experts as the GGUF holds them, against exact arithmetic: relative difference %.2e\n", off);
    return off < 0.05 ? off : 1;
}

static double two_way() {
    std::vector<float> fix(FIX_WORDS), res(HC_DIM), inject(HC, 0.f);
    std::vector<Half> a(H), b(H);
    for (float& v : fix) v = 0.02f * nd();
    for (int i = 0; i < 4; ++i) fix[2 * H + i] = nd();
    for (int d = 0; d < H; ++d) a[d] = (Half) nd(), b[d] = (Half) nd();
    Launch run;
    run(1, 256, k_read_write, res.data(), a.data(), b.data(), (const Half*) nullptr, (const float*) nullptr, fix.data(), inject.data());
    double p[2] = {}, num = 0, den = 0;
    for (int d = 0; d < H; ++d)
        for (int k = 0; k < 2; ++k) p[k] += ((double) a[d] + b[d]) * fix[d * 2 + k];
    const float* m = fix.data() + 2 * H;
    for (int d = 0; d < H; ++d) {
        const double v = (double) a[d] + b[d] + fix[d * 2] * (m[0] * p[0] + m[1] * p[1]) + fix[d * 2 + 1] * (m[2] * p[0] + m[3] * p[1]);
        num += (res[d] - v) * (res[d] - v);
        den += v * v;
    }
    std::printf("weight correction: relative difference %.2e\n", std::sqrt(num / den));
    return std::sqrt(num / den);
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    double worst = 0;
    worst = std::max(worst, wide<RowsQ8, 2048>("Q8_0", 200, 20, make_q8, open_q8));
    worst = std::max(worst, wide<RowsQ8, 512>("Q8_0", 300, 13, make_q8, open_q8));
    worst = std::max(worst, wide<RowsQ8, 8192>("Q8_0", 70, 9, make_q8, open_q8));
    worst = std::max(worst, wide<RowsQ5K, 2048>("Q5_K", 130, 70, make_q5k, open_q5k));
    worst = std::max(worst, wide<RowsQ5K, 2048>("Q5_K, every other 128 rows", 320, 20, make_q5k, open_q5k, Cut{128, 0, 0}));
    worst = std::max(worst, wide<RowsQ5K, 2048>("Q5_K, columns 4 of 8 of 16", 130, 20, make_q5k, open_q5k, Cut{0, 4, 16}));
    worst = std::max(worst, wide<RowsQ5K, 8192>("Q5_K", 70, 9, make_q5k, open_q5k));
    worst = std::max(worst, wide<RowsQ5K, 512>("Q5_K", 300, 13, make_q5k, open_q5k));
    worst = std::max(worst, wide<RowsQ5K, 256>("Q5_K", 600, 12, make_q5k, open_q5k));
    worst = std::max(worst, wide<RowsQ4K, 2048>("Q4_K", 130, 30, make_q4k, open_q4k));
    worst = std::max(worst, wide<RowsIq4, 2048>("IQ4_XS", 130, 30, make_iq4, open_iq4));
    worst = std::max(worst, two_way());
    worst = std::max(worst, native());
    for (int T : {2, 13, 70, 130}) {
        worst = gated<RowsQ5K>("Q5_K", T, make_q5k) ? worst : 1;
        worst = gated<RowsQ8>("Q8_0", T, make_q8) ? worst : 1;
    }
    worst = first_rows() ? worst : 1;
    worst = std::max(worst, wide<RowsQ6K, 256>("Q6_K", 600, 12, make_q6k, open_q6k));

    using E = QwenMoE;
    const int tiles = 6, T = tiles * B, pairs = T * K, held = 5;
    std::vector<u32> a((size_t) held * (E::A_BYTES / 4)), b((size_t) held * (E::B_BYTES / 4)), where(NE * 2, kNotHeld), pick(pairs), qx((size_t) T * H / 4);
    for (u32& v : a) v = rng();
    for (u32& v : b) v = rng();
    for (int e = 0; e < held; ++e) {
        where[e * 2] = where[e * 2 + 1] = (u32) e;
        u32* up = a.data() + (size_t) e * (E::A_BYTES / 4) + E::AUX_AT / 4;
        for (u32 i = 0; i < E::UP_AUX / 8; ++i) up[i * 2] = (up[i * 2] & 0xffff0000u) | (u32) std::bit_cast<unsigned short>((_Float16) 0.00001f);
        u32* down = up + E::pad(E::UP_AUX) / 4;
        for (u32 i = 0; i < E::DOWN_AUX / 16; ++i) down[i * 4] = (u32) std::bit_cast<unsigned short>((_Float16) 0.0002f) | (u32) std::bit_cast<unsigned short>((_Float16) 0.0015f) << 16;
    }
    std::vector<float> weight(pairs), x((size_t) T * H), sc(T), want((size_t) T * H), got((size_t) T * H);
    for (int t = 0; t < T; ++t) {
        int ids[7] = {0, 1, 2, 3, 4, 9, 200};
        std::shuffle(ids, ids + 7, rng);
        for (int k = 0; k < K; ++k) {
            pick[t * K + k] = k < 7 ? (u32) ids[k] : 77u;
            weight[t * K + k] = std::fabs(nd());
        }
        float m = 0;
        for (int d = 0; d < H; ++d) m = std::max(m, std::fabs(x[(size_t) t * H + d] = nd()));
        sc[t] = m / 127;
        for (int d = 0; d < H; ++d) qx[(size_t) (t / B) * (B * H / 4) + (size_t) (d / 4) * B + t % B] |= ((u32) std::lround(x[(size_t) t * H + d] / sc[t]) & 255u) << (d % 4 * 8);
    }
    Launch run;
    const int calls = group_calls(tiles), slots = group_slots(tiles);
    std::vector<u32> gh(4), gc(calls * 4), gm(slots), gs(pairs), gx((size_t) slots * H / 4), gf((size_t) slots * F / 4);
    std::vector<float> gsc(slots), hid((size_t) slots * E::UP), sums((size_t) slots * F / 32), hn(slots), stage((size_t) slots * H);
    run(1, 256, k_group_plan, pick.data(), where.data(), gh.data(), gc.data(), gm.data(), gs.data(), pairs);
    run(calls * GB, 32, k_group_gather, gh.data(), gc.data(), gm.data(), qx.data(), sc.data(), gx.data(), gsc.data());
    run(calls * (E::UP / 32), 32, k_group_up, gh.data(), gc.data(), a.data(), b.data(), gx.data(), gsc.data(), hid.data());
    run(calls * GB, 32, k_group_mid, gh.data(), gc.data(), hid.data(), gf.data(), sums.data(), hn.data());
    run(calls * (H / 32), 32, k_group_down, gh.data(), gc.data(), a.data(), b.data(), gf.data(), sums.data(), stage.data());
    run(T * (H / 32), 32, k_group_sum, pick.data(), gs.data(), weight.data(), stage.data(), hn.data(), want.data());

    const int most = most_runs(T, held);
    std::vector<u32> image((size_t) T * IMAGE), head(4), runs(most * 4), member(pairs + 8), slot(pairs), hi((size_t) pairs * HID_IMAGE);
    std::vector<float> st((size_t) pairs * H);
    run(T, 256, k_read_image, x.data(), pick.data(), weight.data(), image.data());
    run(1, 256, k_read_plan, image.data(), where.data(), head.data(), runs.data(), member.data(), slot.data(), pairs);
    run(most * (F / 32), 256, k_read_up<PlaneExperts>, head.data(), runs.data(), a.data(), b.data(), image.data(), member.data(), hi.data());
    run(most * (H / 256), 256, k_read_down<PlaneExperts, float>, head.data(), runs.data(), a.data(), b.data(), hi.data(), st.data());
    std::vector<Half> half(got.size());
    run(T, 256, k_read_sum<float>, image.data(), slot.data(), st.data(), half.data());
    std::copy(half.begin(), half.end(), got.begin());
    double num = 0, den = 0;
    for (size_t i = 0; i < got.size(); ++i) num += ((double) got[i] - want[i]) * ((double) got[i] - want[i]), den += (double) want[i] * want[i];
    const double off = std::sqrt(num / den);
    std::printf("experts: %u runs for %d pairs, against the grouped path: relative difference %.2e\n", head[0], pairs, off);
    worst = std::max(worst, off < 0.05 ? off : 1);
    std::vector<Half> local((size_t) T * H), peer(local.size()), xn[2] = {std::vector<Half>((size_t) T * HC_DIM), std::vector<Half>((size_t) T * HC_DIM)};
    std::vector<float> res[3], fix(FIX_WORDS), inject((size_t) T * HC), gamma(HC_DIM);
    std::vector<u32> img[2] = {std::vector<u32>((size_t) T * image_bytes(HC_DIM, 64) / 4), std::vector<u32>((size_t) T * image_bytes(HC_DIM, 64) / 4)};
    for (Half& v : local) v = (Half) nd();
    for (Half& v : peer) v = (Half) nd();
    for (float& v : fix) v = 0.05f * nd();
    for (float& v : inject) v = nd();
    for (float& v : gamma) v = nd();
    res[0].resize((size_t) T * HC_DIM);
    for (float& v : res[0]) v = nd();
    res[1] = res[2] = res[0];
    run(T, 256, k_read_write, res[2].data(), local.data(), peer.data(), (const Half*) nullptr, (const float*) nullptr, fix.data(), inject.data());
    for (int i = 0; i < 2; ++i) {
        lanes::one_wave_first = i;
        run(T, 256, k_read_next, res[i].data(), local.data(), peer.data(), (const Half*) nullptr, (const float*) nullptr, fix.data(), inject.data(), gamma.data(), xn[i].data(), img[i].data(), 1e-6f);
    }
    lanes::one_wave_first = false;
    const bool steady = res[0] == res[2] && res[1] == res[2] && !std::memcmp(xn[0].data(), xn[1].data(), xn[0].size() * 2) && img[0] == img[1];
    std::printf("combine with a correction, whichever wave comes first: %s\n", steady ? "OK" : "WRONG");
    worst = steady ? worst : 1;
    std::printf("READER %s\n", worst < 0.05 ? "OK" : "FAILED");
    return worst >= 0.05;
}
