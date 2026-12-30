#include "host_check.hpp"
#include "../../split_glimmer.cuh"

using namespace forge;

namespace check {

void split_heads() {
    using namespace forge::split;
    constexpr int CHUNKS = 2, BLANK = 5;
    Buf<float> part(rng.normal((size_t) B * QH * CHUNKS * 32 * 4)), total((size_t) B * QH * CHUNKS), raw((size_t) 1);
    for (size_t i = 0; i < total.n; ++i) total[i] = 1.f + rng.f();
    std::fill_n(part.p + (size_t) BLANK * QH * CHUNKS * 128, QH * CHUNKS * 128, 0.f);
    std::fill_n(total.p + BLANK * QH * CHUNKS, QH * CHUNKS, 0.f);
    Buf<u32> x((size_t) 1 << 17), ask((size_t) AT_CHUNKS + 1);
    ask[AT_CHUNKS] = CHUNKS;
    lanes::run(B, 512, [&] { finish<1, false>(part, total, raw, x, ask); }, rng.u());
    int spoiled = 0, empty = 0;
    for (int at = 0; at < HALF_A / 4; ++at) {
        spoiled += x[(size_t) at * B + BLANK] != 0u;
        for (int b = 0; b < B; ++b) empty += b != BLANK && x[(size_t) at * B + b] == 0u;
    }
    expect("split: a row that sees nothing closes to zero", spoiled == 0, std::to_string(spoiled) + " words of it are not");
    expect("split: the rows beside it do not", empty < HALF_A / 4, std::to_string(empty) + " words are zero");
}

}
