#include "qwen4_kernels.cuh"
#include "group.cuh"
#include "indexer.cuh"
#include "reader.cuh"
#include "handover.cuh"

#include <cmath>
#include <cstdio>

using namespace forge;
using namespace forge::ops;
using namespace forge::qwen4;

template <class M> using WholeOf = DeltaShape<M::rec_values, M::rec_keys, M::rec_dim, M::rec_log>;
template <class M> using HalfOf = DeltaShape<M::rec_values / 2, M::rec_keys / 2, M::rec_dim, M::rec_log>;

static_assert(kLive && H == 2048 && HC_DIM == 8192 && kOutGate == Act::Sigmoid && Size::whole_pass);
static_assert(Sizes<Dense27>::rec_row == 10240 && Sizes<Dense27>::rec_out == 6144 && Sizes<Dense27>::attn_q == 12288 && Sizes<Dense27>::attn_out == 6144 && Sizes<Dense27>::attn_kv == 1024);
static_assert(WholeOf<Dense27>::ROW == 10240 && HalfOf<Dense27>::ROW == 5120 && !Sizes<Dense27>::whole_pass && !Sizes<Dense27>::moe && !Sizes<Dense27>::wide && !Sizes<Dense27>::indexed && !Sizes<Dense27>::ngram);
static_assert(Sizes<DenseHf4>::index_rows == 4352 && Sizes<DenseHf4>::trunk == 8192 && Sizes<Moe35>::index_rows == 640 && !Sizes<DenseHf4>::whole_pass);
static_assert(delta_lds<WholeOf<Dense27>>(4) * 4 <= 18 * 1024 && delta_lds<WholeOf<Dense27>>(16) * 4 <= 32 * 1024);
static_assert(Dense27::out_gate == Gate::Silu && DenseHf4::out_gate == Gate::Silu && Moe35::out_gate == Gate::Sigmoid);
static_assert(Sizes<Dense27>::over_root_hidden == 0.013975424859373686f && Sizes<Dense27>::mean == 1.0f / 5120.0f);

template <class D> static bool heads_once() {
    bool seen[D::VH] = {};
    for (int h = 0; h < D::VH; ++h) {
        const int p = plain_head<D>(h);
        if (p < 0 || p >= D::VH || seen[p] || p % D::KH != D::key_head(h)) return false;
        seen[p] = true;
    }
    return true;
}

static double worst(Act kind) {
    double off = 0;
    for (int i = -4000; i <= 4000; ++i) {
        const float x = (float) i * 0.004f;
        const double sig = 1 / (1 + std::exp(-(double) x)), want = kind == Act::Silu ? x * sig : sig;
        const double got = kind == Act::Silu ? act<Act::Silu>(x, 0.f) : act<Act::Sigmoid>(x, 0.f);
        off = std::fmax(off, std::fabs(got - want) / std::fmax(std::fabs(want), 1e-6));
    }
    return off;
}

int main() {
    const double a = worst(Act::Sigmoid), b = worst(Act::Silu);
    const bool order = heads_once<WholeOf<Moe35>>() && heads_once<HalfOf<Moe35>>() && heads_once<WholeOf<Dense27>>() && heads_once<HalfOf<Dense27>>();
    const bool ok = order && a < 1e-4 && b < 1e-4;
    printf("gate sigmoid %.2e, silu %.2e, heads %s\n%s\n", a, b, order ? "in order" : "WRONG", ok ? "SHAPES OK" : "SHAPES FAILED");
    return ok ? 0 : 1;
}
