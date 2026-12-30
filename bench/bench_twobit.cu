#include "../core/bench_util.hpp"
#include "../core/ops/check/twobit_host.hpp"

#include <cstdlib>
#include <string>

using namespace twobit;

namespace {

constexpr int KINDS = 4;
constexpr size_t RING_BYTES = (size_t) 1536 << 20, SLOT_BYTES = (size_t) 192 << 20;
int bad = 0;

struct Card {
    int id = 0;
    hipStream_t queue = nullptr;
    u32 *ring = nullptr, *probe = nullptr, *X = nullptr;
    float *GS = nullptr, *xs = nullptr, *out = nullptr;
    double target = 0;
};

template <class S> struct Shelf {
    std::vector<Expert<S>> experts;
    Input in[2];
    std::vector<double> want[2];
};
template <class S> Shelf<S>& shelf() {
    static Shelf<S> s;
    return s;
}
constexpr int slot_of(int rows) { return rows == 4 ? 1 : 0; }

template <class S> void prepare(Dice& dice) {
    Shelf<S>& s = shelf<S>();
    for (int k = 0; k < KINDS; ++k) s.experts.push_back(made<S>(dice));
    for (int rows : {1, 4}) {
        s.in[slot_of(rows)] = drawn(dice, S::COLS, rows);
        std::vector<double>& w = s.want[slot_of(rows)];
        for (int k = 0; k < KINDS; ++k) {
            const std::vector<double> y = oracle(s.experts[(size_t) k], s.in[slot_of(rows)], rows, false);
            w.insert(w.end(), y.begin(), y.end());
        }
    }
    for (Expert<S>& e : s.experts) std::vector<double>().swap(e.weight);
}

template <class F> double timed(const Card& c, F&& once, int launches) {
    finish(c.queue, "drain");
    const double t = now();
    for (int i = 0; i < launches; ++i) once(i);
    finish(c.queue, "timed run");
    return now() - t;
}

template <class S, int B, int CHAIN> double rate(const Card& c, u32 held) {
    const int each = (int) (SLOT_BYTES / S::BYTES), jobs = S::TILES / CHAIN, turns = 3 * (int) (held / (u32) each) + 1;
    u32 at = 0;
    const auto once = [&](int) {
        k_two<S, B, CHAIN><<<(u32) (each * jobs), 32, 0, c.queue>>>(c.ring, c.X, c.GS, c.xs, c.out, at, held, KINDS);
        at = (at + (u32) each) % held;
    };
    (void) timed(c, once, 4);
    std::vector<double> gb;
    for (int r = 0; r < 3; ++r) gb.push_back((double) turns * each * (double) S::BYTES / timed(c, once, turns) * 1e-9);
    std::sort(gb.begin(), gb.end());
    const std::vector<float> got = get(c.out, (size_t) KINDS * B * S::ROWS);
    const Off e = off(got.data(), shelf<S>().want[slot_of(B)]);
    const bool ok = e.l2 <= 1e-4 && e.top <= 1e-4;
    bad += !ok;
    printf("BENCH card=%d %-10s %dx%d M=%d chain=%d GBps_median=%.1f min=%.1f max=%.1f Gweights_s=%.0f pct_roof=%.1f rel_l2=%.2e rel_max=%.2e %s\n", c.id, name_of(S::F), S::ROWS, S::COLS, B, CHAIN, gb[1], gb[0], gb[2],
           gb[1] / ((double) S::BYTES / ((double) S::ROWS * S::COLS)), 100 * gb[1] / c.target, e.l2, e.top, ok ? "PARITY_OK" : "PARITY_FAIL");
    fflush(stdout);
    return gb[1];
}
template <class S, int B, int CHAIN> void eight(const Card& c, u32 held) {
    u32 at = 0;
    const int jobs = S::TILES / CHAIN, launches = (int) (held / 8);
    const auto once = [&](int) {
        k_two<S, B, CHAIN><<<(u32) (8 * jobs), 32, 0, c.queue>>>(c.ring, c.X, c.GS, c.xs, c.out, at, held, KINDS);
        at = (at + 8) % held;
    };
    (void) timed(c, once, 32);
    const double s = timed(c, once, launches);
    printf("BENCH8 card=%d %-10s %dx%d M=%d chain=%d us_per_8_experts=%.2f GBps=%.1f\n", c.id, name_of(S::F), S::ROWS, S::COLS, B, CHAIN, s / launches * 1e6, launches * 8.0 * (double) S::BYTES / s * 1e-9);
    fflush(stdout);
}
template <class S> void roof(const Card& c, u32 held) {
    const int each = (int) (SLOT_BYTES / S::BYTES), turns = 3 * (int) (held / (u32) each) + 1;
    u32 at = 0;
    const auto once = [&](int) {
        k_read<S><<<(u32) (each * S::TILES), 32, 0, c.queue>>>(c.ring, c.probe, at, held);
        at = (at + (u32) each) % held;
    };
    (void) timed(c, once, 4);
    const double s = timed(c, once, turns);
    printf("READ card=%d %-10s %dx%d plain_read_GBps=%.1f\n", c.id, name_of(S::F), S::ROWS, S::COLS, turns * (double) each * (double) S::BYTES / s * 1e-9);
    fflush(stdout);
}

template <class S> void run(const Card& c) {
    if (turn_over()) {
        printf("STOP: asked to stop\n");
        std::_Exit(X_STOPPED);
    }
    Shelf<S>& s = shelf<S>();
    const u32 held = (u32) (RING_BYTES / S::BYTES) / KINDS * KINDS;
    for (int k = 0; k < KINDS; ++k) CK(hipMemcpy(c.ring + (size_t) k * S::WORDS, s.experts[(size_t) k].tile.data(), S::BYTES, hipMemcpyHostToDevice));
    for (u32 have = KINDS; have < held;) {
        const u32 more = std::min(have, held - have);
        CK(hipMemcpyDtoDAsync((hipDeviceptr_t) (c.ring + (size_t) have * S::WORDS), (hipDeviceptr_t) c.ring, (size_t) more * S::BYTES, c.queue));
        have += more;
    }
    finish(c.queue, "ring copy");
    roof<S>(c, held);
    const auto feed = [&](int rows) {
        const Input& in = s.in[slot_of(rows)];
        CK(hipMemcpy(c.X, in.packed.data(), in.packed.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(c.GS, in.sums.data(), in.sums.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(c.xs, in.scale.data(), in.scale.size() * 4, hipMemcpyHostToDevice));
    };
    feed(1);
    rate<S, 1, 1>(c, held);
    rate<S, 1, 4>(c, held);
    eight<S, 1, 1>(c, held);
    feed(4);
    rate<S, 4, 1>(c, held);
    rate<S, 4, 4>(c, held);
    eight<S, 4, 1>(c, held);
}
template <class F> void each_shape(F&& f) {
    f.template operator()<TwoShape<TwoBit::Iq2K, 2048, 1024>>();
    f.template operator()<TwoShape<TwoBit::Iq2K, 4096, 1536>>();
    f.template operator()<TwoShape<TwoBit::Iq2K, 5120, 1536>>();
    f.template operator()<TwoShape<TwoBit::Tern4, 2048, 1024>>();
    f.template operator()<TwoShape<TwoBit::Tern4, 4096, 1536>>();
    f.template operator()<TwoShape<TwoBit::Tern4, 5120, 1536>>();
    f.template operator()<TwoShape<TwoBit::Tern5, 2048, 1024>>();
    f.template operator()<TwoShape<TwoBit::Tern5, 4096, 1536>>();
    f.template operator()<TwoShape<TwoBit::Tern5, 5120, 1536>>();
}

}

int main() {
    const double began = now();
    Dice dice;
    each_shape([&]<class S>() { prepare<S>(dice); });
    printf("PREPARED %.1f s\n", now() - began);
    int cards = 0;
    CK(hipGetDeviceCount(&cards));
    for (int i = 0; i < cards; ++i) {
        CK(hipSetDevice(i));
        hipDeviceProp_t prop;
        CK(hipGetDeviceProperties(&prop, i));
        Card c;
        c.id = i;
        c.target = std::string(prop.gcnArchName).find("1032") != std::string::npos ? 210 : 355;
        printf("CARD %d %s %s bus=%d roof=%.0f bar85=%.1f\n", i, prop.name, prop.gcnArchName, prop.pciBusID, c.target, c.target * 0.85);
        fflush(stdout);
        CK(hipStreamCreate(&c.queue));
        c.ring = dev_alloc<u32>(RING_BYTES / 4);
        c.probe = dev_alloc<u32>(8192);
        c.X = dev_alloc<u32>(4 * 1536 / 4);
        c.GS = dev_alloc<float>(4 * 6);
        c.xs = dev_alloc<float>(4);
        c.out = dev_alloc<float>((size_t) KINDS * 4 * 5120);
        each_shape([&]<class S>() { run<S>(c); });
        CK(hipFree(c.ring));
        printf("CARD_DONE %d at %.1f s\n", i, now() - began);
        fflush(stdout);
    }
    printf("RESULT: %s\n", bad ? "FAIL" : "PASS");
    return bad ? X_WRONG : X_OK;
}
