#include <cmath>
#include <map>
#include <string>
#include <vector>
#include "minicpmo55_engine.hpp"

using namespace forge::minicpmo55;

struct Trace {
    std::vector<int32_t> tokens = std::vector<int32_t>(13);
    std::map<std::string, std::vector<float>> of;
    explicit Trace(const char* path) {
        FILE* f = nullptr;
        if (fopen_s(&f, path, "rb") || !f) throw std::runtime_error("no trace");
        int32_t head[2];
        bool ok = fread(head, 4, 2, f) == 2 && fread(tokens.data(), 4, 13, f) == 13;
        char name[32];
        for (int32_t rows; ok && fread(name, 1, 32, f) == 32 && fread(&rows, 4, 1, f) == 1;) {
            std::vector<float> v((size_t) rows * H);
            ok = fread(v.data(), 4, v.size(), f) == v.size();
            of[name] = std::move(v);
        }
        fclose(f);
    }
    const std::vector<float>& at(const std::string& n, int l) const { return of.at(n + "-" + std::to_string(l)); }
};

static FILE *kept = nullptr, *held = nullptr;
static double drift = 0;
static void against(const char* what, int l, const float* ours, int rows) {
    if (kept) fwrite(ours, 4, (size_t) rows * H, kept);
    if (!held) return;
    std::vector<float> was((size_t) rows * H);
    if (fread(was.data(), 4, was.size(), held) != was.size()) throw std::runtime_error("the held run is short");
    printf("   to held %-7s", what);
    for (int r = 0; r < rows; ++r) {
        double d = 0, bb = 0;
        for (int i = 0; i < H; ++i) {
            const double a = ours[r * H + i], b = was[r * H + i];
            d += (a - b) * (a - b), bb += b * b;
        }
        d = std::sqrt(d / std::max(bb, 1e-300));
        drift = std::max(drift, d);
        printf(" %.5f", d);
    }
    printf("\n");
    (void) l;
}
static std::vector<float> host_of(Side& s, const float* p, size_t n) {
    std::vector<float> v(n);
#ifdef FORGE_LANES
    s.card.put(v.data(), p, n * 4);
#else
    s.card.settle();
    forge::check_hip(hipMemcpy(v.data(), p, n * 4, hipMemcpyDeviceToHost), "read back");
#endif
    return v;
}

static void compare(const char* what, int l, const float* ours, const float* ref, int rows, double& worst) {
    printf("layer %2d %-7s", l, what);
    for (int r = 0; r < rows; ++r) {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < H; ++i) {
            const double a = ours[r * H + i], b = ref[r * H + i];
            ab += a * b, aa += a * a, bb += b * b;
        }
        const double c = ab / std::sqrt(std::max(aa * bb, 1e-300));
        worst = std::min(worst, c);
        printf(" %.4f/%.3f", c, std::sqrt(aa / std::max(bb, 1e-300)));
    }
    printf("\n");
}

template <int B> static void step(Engine& e, const Trace& t, int l, int at, int n, double& worst) {
    Side& s = e.side_[l >= e.split_];
    const Layer& w = s.layers[(size_t) (l - s.first)];
    const auto& mixed = t.at("attn_residual", l);
    const auto& delta = t.at(w.full ? "attn_output" : "linear_attn_out", l);
    const auto& moe = t.at("ffn_moe_out", l);
    const auto& sh = t.at("ffn_shexp_gated", l);
    std::vector<float> in((size_t) B * H);
    const auto rows = [&](auto&& f) {
        for (int b = 0; b < B; ++b)
            for (int i = 0; i < H; ++i) in[(size_t) b * H + i] = f((size_t) (at + std::min(b, n - 1)) * H + i);
        s.card.settle();
        s.card.put(s.res, in.data(), in.size() * 4);
    };
    rows([&](size_t i) { return l ? t.at("l_out", l - 1)[i] : mixed[i] - delta[i]; });
    s.card.run(B, 256, k_norm<B>, s.res, nullptr, nullptr, nullptr, nullptr, w.norm_mix, s.xf, s.X, s.XM);
    s.mix<B>(w, n, (int) e.cells_.pages().size());
    s.card.settle();
    const auto y = host_of(s, s.y, (size_t) n * H);
    against("mix", l, y.data(), n);
    compare(w.full ? "attend" : "delta", l, y.data(), delta.data() + (size_t) at * H, n, worst);
    rows([&](size_t i) { return mixed[i]; });
    s.card.run(B, 256, k_norm<B>, s.res, nullptr, nullptr, nullptr, nullptr, w.norm_ffn, s.xf, s.X, s.XM);
    s.feed<B>(w);
    s.card.settle();
    const auto out = host_of(s, s.moe, (size_t) n * H), shared = host_of(s, s.shared, (size_t) n * H), gate = host_of(s, s.sgate, (size_t) n);
    against("experts", l, out.data(), n);
    compare("experts", l, out.data(), moe.data() + (size_t) at * H, n, worst);
    std::vector<float> gated((size_t) n * H);
    for (int b = 0; b < n; ++b)
        for (int i = 0; i < H; ++i) gated[(size_t) b * H + i] = shared[(size_t) b * H + i] / (1.f + std::exp(-gate[b]));
    against("shared", l, gated.data(), n);
    compare("shared", l, gated.data(), sh.data() + (size_t) at * H, n, worst);
}

int main(int argc, char** argv) {
    if (argc < 5) return printf("test_layers minicpmo55.pack trace.bin keep=FILE|held=FILE|- layer...\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const Trace t(argv[2]);
        const std::string how = argv[3];
        if (how.rfind("keep=", 0) == 0) fopen_s(&kept, how.c_str() + 5, "wb");
        if (how.rfind("held=", 0) == 0) fopen_s(&held, how.c_str() + 5, "rb");
        ForgeMo55Config c{argv[1], 64, 0, 0, 0, 1};
        Engine e(c);
        double worst = 1;
        const int parts[3][2] = {{0, 8}, {8, 4}, {12, 1}};
        std::vector<int32_t> pos;
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < 13; ++i) pos.push_back(i);
        const ForgeMo55Batch q{13, t.tokens.data(), nullptr, pos.data(), nullptr, nullptr, nullptr};
        struct Part {
            int at, n, pages;
            std::vector<int> ask;
            forge::u32 epoch;
        };
        for (const auto& p : parts) {
            Part part{p[0], p[1], 0, {}, 0};
            e.prepare(q, part, 0);
            for (Side& s : e.side_) {
                const int words = NOTE_REFS + part.pages * 4;
                s.card.run((words / 4 + 255) / 256, 256, k_intake, s.dev[0].notes, s.notes, words, (const float*) nullptr, (float*) nullptr, 0);
                s.card.settle();
            }
            for (int i = 4; i < argc; ++i) part.n == 1 ? step<1>(e, t, atoi(argv[i]), p[0], 1, worst) : step<WIDE>(e, t, atoi(argv[i]), p[0], p[1], worst);
        }
        printf("lowest cosine %.5f\n", worst);
        if (kept) fclose(kept);
        if (held) printf("furthest from the held run %.5f\n", drift);
        return worst < .98;
    } catch (const std::exception& x) {
        printf("%s\n", x.what());
        return 3;
    }
}
