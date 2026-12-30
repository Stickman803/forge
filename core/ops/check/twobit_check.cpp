#include "host_check.hpp"
#include "twobit_host.hpp"

using namespace twobit;

template <class S, int B, int CHAIN> void one(Dice& dice) {
    constexpr int KINDS = 2;
    std::vector<Expert<S>> experts;
    std::vector<u32> all;
    for (int k = 0; k < KINDS; ++k) {
        experts.push_back(made<S>(dice));
        all.insert(all.end(), experts.back().tile.begin(), experts.back().tile.end());
    }
    const Input in = drawn(dice, S::COLS, B);
    check::Buf<u32> W(all), X(in.packed);
    check::Buf<float> GS(in.sums), xs(in.scale), out((size_t) KINDS * B * S::ROWS);
    lanes::run(KINDS * S::TILES / CHAIN, 32, [&] { k_two<S, B, CHAIN>(W, X, GS, xs, out, 1, KINDS, KINDS); });
    for (int k = 0; k < KINDS; ++k) {
        const Off same = off(out.p + (size_t) k * B * S::ROWS, oracle(experts[(size_t) k], in, B, false));
        const Off real = off(out.p + (size_t) k * B * S::ROWS, oracle(experts[(size_t) k], in, B, true));
        const bool ok = same.l2 <= 1e-4 && same.top <= 1e-4;
        check::expect(std::string(name_of(S::F)) + " " + std::to_string(S::ROWS) + "x" + std::to_string(S::COLS) + " M=" + std::to_string(B) + " chain=" + std::to_string(CHAIN), ok,
                      "fp64 rel_l2 " + std::to_string(same.l2 * 1e6) + "e-6 rel_max " + std::to_string(same.top * 1e6) + "e-6 | float input rel_l2 " + std::to_string(real.l2));
    }
}
template <TwoBit F, int R, int C> void shape(Dice& dice) {
    typedef TwoShape<F, R, C> S;
    one<S, 1, 1>(dice);
    one<S, 4, 1>(dice);
    one<S, 1, 4>(dice);
    one<S, 4, 4>(dice);
}
template <TwoBit F> void format(Dice& dice) {
    shape<F, 2048, 1024>(dice);
    shape<F, 4096, 1536>(dice);
    shape<F, 5120, 1536>(dice);
}
int main() {
    Dice dice;
    format<TwoBit::Iq2K>(dice);
    format<TwoBit::Tern4>(dice);
    format<TwoBit::Tern5>(dice);
    printf("CPU_PARITY %s\n", check::bad ? "FAIL" : "PASS");
    return check::bad != 0;
}
