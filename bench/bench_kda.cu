#include "../core/ops/rdna2_kda.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace forge;
using namespace forge::ops;
using D = KimiKda;

namespace {

constexpr float kEpsKey = 1e-6f, kEpsOut = 1e-5f;
#ifndef KDA_RINGS
#define KDA_RINGS 40
#endif
constexpr int kRings = KDA_RINGS, kMostRows = 256;
constexpr size_t kWide = (size_t) D::VH * D::V;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void must(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    printf("RESULT: FAIL %s: %s\n", what, hipGetErrorString(e));
    fflush(stdout);
    std::_Exit(1);
}
#define MUST(x) must((x), #x)

template <class T> struct Mem {
    T* p = nullptr;
    size_t n = 0;
    explicit Mem(size_t n_) : n(n_) {
        MUST(hipMalloc((void**) &p, n * sizeof(T)));
        MUST(hipMemset(p, 0, n * sizeof(T)));
    }
    explicit Mem(const std::vector<T>& v) : n(v.size()) {
        MUST(hipMalloc((void**) &p, n * sizeof(T)));
        MUST(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    Mem(const Mem&) = delete;
    ~Mem() { (void) hipFree(p); }
    std::vector<T> host(size_t count) const {
        std::vector<T> v(count);
        MUST(hipMemcpy(v.data(), p, count * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

struct Layer {
    int rows = 0;
    std::vector<float> part, fpart, zpart, beta, taps, dt, rate, gamma, out, state;
};
Layer read(const char* path) {
    Layer l;
    int head[4];
    FILE* f = fopen(path, "rb");
    if (!f || fread(head, 4, 4, f) != 4 || head[1] != D::VH || head[2] != D::K || head[3] != D::V) {
        printf("RESULT: FAIL cannot read %s\n", path);
        std::_Exit(1);
    }
    l.rows = head[0];
    const auto take = [&](std::vector<float>& v, size_t n) {
        v.resize(n);
        if (fread(v.data(), 4, n, f) != n) must(hipErrorInvalidValue, "short layer file");
    };
    const size_t t = (size_t) l.rows;
    take(l.part, t * D::ROW);
    take(l.fpart, t * kWide);
    take(l.zpart, t * kWide);
    take(l.beta, t * D::VH);
    take(l.taps, (size_t) D::ROW * kTaps);
    take(l.dt, kWide);
    take(l.rate, D::VH);
    take(l.gamma, D::V);
    take(l.out, t * kWide);
    take(l.state, D::state_words());
    fclose(f);
    return l;
}
std::vector<float> wrapped(const std::vector<float>& v, size_t width, int have, int want) {
    std::vector<float> o((size_t) want * width);
    for (int t = 0; t < want; ++t) memcpy(&o[(size_t) t * width], &v[(size_t) (t % have) * width], width * 4);
    return o;
}

struct Ring {
    Mem<float> state{D::state_words()}, past{D::past_words()}, logd{D::log_delta_words()}, logc{D::log_decay_words()};
    Mem<u32> half{D::half_words()}, logk{D::log_key_words()};
};
struct Weights {
    Mem<float> taps, dt, rate, gamma;
    explicit Weights(const Layer& l) : taps(l.taps), dt(l.dt), rate(l.rate), gamma(l.gamma) {}
};
struct Feed {
    Mem<float> part, fpart, zpart, beta, scale, out;
    Feed(const Layer& l, int rows)
        : part(wrapped(l.part, D::ROW, l.rows, rows)), fpart(wrapped(l.fpart, kWide, l.rows, rows)), zpart(wrapped(l.zpart, kWide, l.rows, rows)), beta(wrapped(l.beta, D::VH, l.rows, rows)), scale(std::vector<float>((size_t) rows * 3, 1.f)), out((size_t) rows * kWide) {}
};
struct Chunk {
    Mem<float> ask, key, fade, val, meta, mid;
    explicit Chunk(int rows) : ask((size_t) rows * D::KH * D::K), key((size_t) rows * D::KH * D::K), fade((size_t) rows * D::VH * D::K), val((size_t) rows * kWide), meta((size_t) rows * D::VH * 2), mid((size_t) rows * kWide) {}
};

const float kGain = 1.f / std::sqrt((float) D::K);

u32 history(int newest) {
    u32 r = 0;
    for (int i = 0; i < kHistory; ++i) {
        const int at = newest - (kHistory - 1 - i);
        r |= (u32) (at >= 0 ? kHistory + at : kHistory + at) << (8 * i);
    }
    return r;
}
template <int B> std::vector<u32> chain() {
    std::vector<u32> all;
    for (int used = 0; used + B <= D::LOG; used += B) {
        std::vector<u32> l((size_t) 4 * B);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < kHistory; ++i) {
                const int back = b - (kHistory - i);
                l[(size_t) b] |= (u32) (back >= 0 ? (int) kFromWindow + back : kHistory + used + back) << (8 * i);
            }
            l[(size_t) (B + b)] = (1u << used) - 1u;
            l[(size_t) (2 * B + b)] = (1u << b) - 1u;
            l[(size_t) (3 * B + b)] = (u32) (used + b);
        }
        all.insert(all.end(), l.begin(), l.end());
    }
    return all;
}
template <int B> void step(const Weights& w, const Feed& f, Ring& r, const u32* links, int from, float* out) {
    k_kda<D, B, 1, 1, 1><<<D::VH, D::WV * 32>>>(f.part.p + (size_t) from * D::ROW, f.fpart.p + (size_t) from * kWide, f.zpart.p + (size_t) from * kWide, f.scale.p, f.beta.p + (size_t) from * D::VH, w.taps.p, w.dt.p, w.rate.p, w.gamma.p, r.half.p, links, r.past.p, r.logd.p, r.logc.p, out, r.logk.p, kEpsKey,
                                                kEpsOut, kGain, 0.f);
}
void fold(Ring& r, int used) {
    const u32 path = used == 32 ? ~0u : (1u << used) - 1u;
    k_kda_fold<D><<<kda_fold_jobs<D>(), 256>>>(r.state.p, r.past.p, r.logc.p, r.half.p, r.logk.p, r.logd.p, path, history(used - 1));
    k_kda_rebase<D><<<D::VH, D::K>>>(r.logc.p, path);
}
void chunk(const Weights& w, const Feed& f, Ring& r, const Chunk& c, int rows) {
    k_kda_prep<D, 1, 1><<<D::VH, 256>>>(f.part.p, f.fpart.p, f.scale.p, f.beta.p, w.taps.p, w.dt.p, w.rate.p, r.past.p, c.ask.p, c.key.p, c.fade.p, c.val.p, c.meta.p, rows, kEpsKey, kGain, 0.f);
    k_kda_sweep<D><<<D::VH * D::BLOCKS, 256>>>(c.ask.p, c.key.p, c.fade.p, c.val.p, c.meta.p, r.state.p, c.mid.p, r.half.p, rows);
    k_kda_out<D, 1><<<(rows * D::VH + 7) / 8, 256>>>(c.mid.p, f.zpart.p, f.scale.p, w.gamma.p, f.out.p, rows, kEpsOut);
}
double rel(const std::vector<float>& got, const float* want) {
    double off = 0, all = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::isfinite(got[i]) ? (double) got[i] - want[i] : 1e15;
        off += d * d;
        all += (double) want[i] * want[i];
    }
    return std::sqrt(off / all);
}

template <int B> void time_decode(const Weights& w, const Feed& f, std::vector<Ring*>& rings, Mem<float>& out) {
    const std::vector<u32> plan = chain<B>();
    const Mem<u32> links(plan);
    const int passes = (int) plan.size() / (4 * B);
    double step_s = 0, both_s = 0;
    for (int phase = 0; phase < 3; ++phase) {
        const bool folds = phase == 2;
        MUST(hipDeviceSynchronize());
        const double t0 = now();
        for (int rep = 0; rep < 2; ++rep)
            for (int p = 0; p < passes; ++p)
                for (Ring* r : rings) {
                    step<B>(w, f, *r, links.p + p * 4 * B, p * B, out.p);
                    if (folds && p + 1 == passes) fold(*r, passes * B);
                }
        MUST(hipDeviceSynchronize());
        (folds ? both_s : step_s) = now() - t0;
    }
    const double n = 2.0 * passes * (double) rings.size();
    printf("BENCH decode B=%d us_per_layer_pass=%.2f us_with_folds=%.2f us_per_layer_token=%.2f kda20_ms_per_pass=%.3f\n", B, step_s / n * 1e6, both_s / n * 1e6, both_s / n / B * 1e6, both_s / n * 20 * 1e3);
    fflush(stdout);
}

}

int main(int argc, char** argv) {
    const double began = now();
    const Layer l = read(argc > 1 ? argv[1] : "real/layer0.bin");
    int cards = 0, bad = 0;
    MUST(hipGetDeviceCount(&cards));
    std::vector<std::vector<float>> seen;
    for (int card = 0; card < cards; ++card) {
        MUST(hipSetDevice(card));
        hipDeviceProp_t prop;
        MUST(hipGetDeviceProperties(&prop, card));
        printf("CARD %d %s %s bus=%d\n", card, prop.name, prop.gcnArchName, prop.pciBusID);
        fflush(stdout);
        const Weights w(l);
        const Feed f(l, kMostRows);
        const Chunk c(kMostRows);
        Mem<float> one((size_t) 16 * kWide);
        const Mem<u32> links(chain<1>());
        const int head = 128, tail = l.rows - head;
        std::vector<float> all;
        {
            Ring r;
            chunk(w, f, r, c, head);
            MUST(hipDeviceSynchronize());
            all = f.out.host((size_t) head * kWide);
            const double e = rel(all, l.out.data());
            bad += !(e <= 2e-3);
            printf("PARITY card=%d chunk=%d out_rel=%.3g\n", card, head, e);
            std::vector<float> after;
            for (int t = 0; t < tail; ++t) {
                const int used = t % D::LOG;
                if (t && used == 0) fold(r, D::LOG);
                step<1>(w, f, r, links.p + used * 4, head + t, one.p);
                MUST(hipDeviceSynchronize());
                const std::vector<float> got = one.host(kWide);
                after.insert(after.end(), got.begin(), got.end());
            }
            const double d = rel(after, l.out.data() + (size_t) head * kWide);
            const int used = (tail - 1) % D::LOG + 1;
            fold(r, used);
            MUST(hipDeviceSynchronize());
            const double s = rel(r.state.host(D::state_words()), l.state.data());
            bad += !(d <= 2e-3) + !(s <= 2e-3);
            printf("PARITY card=%d decode_after_chunk=%d out_rel=%.3g final_state_rel=%.3g\n", card, tail, d, s);
            all.insert(all.end(), after.begin(), after.end());
        }
        fflush(stdout);
        seen.push_back(all);
        std::vector<Ring*> rings;
        for (int i = 0; i < kRings; ++i) {
            rings.push_back(new Ring);
            chunk(w, f, *rings.back(), c, 16);
        }
        time_decode<1>(w, f, rings, one);
        time_decode<4>(w, f, rings, one);
        time_decode<8>(w, f, rings, one);
        time_decode<16>(w, f, rings, one);
        for (int rows : {32, 64, 128, 256}) {
            for (Ring* r : rings) chunk(w, f, *r, c, rows);
            MUST(hipDeviceSynchronize());
            const double t0 = now();
            for (int rep = 0; rep < 2; ++rep)
                for (Ring* r : rings) chunk(w, f, *r, c, rows);
            MUST(hipDeviceSynchronize());
            const double us = (now() - t0) * 1e6 / (2.0 * kRings);
            printf("BENCH chunk T=%d us_per_layer=%.1f us_per_layer_token=%.3f kda20_tok_s=%.0f\n", rows, us, us / rows, rows / (us * 20 * 1e-6));
            fflush(stdout);
        }
        for (Ring* r : rings) delete r;
        if (now() - began > 45) {
            printf("STOP: 45 s used\n");
            break;
        }
    }
    int differ = 0;
    for (size_t i = 1; i < seen.size(); ++i) differ += memcmp(seen[i].data(), seen[0].data(), seen[0].size() * 4) != 0;
    printf("CARDS %zu card_diff=%d\nRESULT: %s\n", seen.size(), differ, bad || seen.empty() ? "FAIL" : "PASS");
    return bad || seen.empty();
}
