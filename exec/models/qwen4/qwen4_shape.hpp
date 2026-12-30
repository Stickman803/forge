#pragma once

#ifndef FORGE_QWEN_SHAPE
#define FORGE_QWEN_SHAPE Moe35
#endif

namespace forge::qwen4 {

enum class Gate : int { Sigmoid, Silu };

struct Moe35 {
    static constexpr int hidden = 2048, layers = 40, vocab = 248320, context = 131072;
    static constexpr int streams = 4, stream_rank = 256, ngram_layer = 1;
    static constexpr int experts = 256, picked = 8, expert_ffn = 512, dense_ffn = 0;
    static constexpr int q_heads = 16, kv_heads = 2, head_dim = 256;
    static constexpr int rec_values = 32, rec_keys = 16, rec_dim = 128, rec_log = 24;
    static constexpr int index_heads = 4, index_dim = 128, index_budget = 2048, index_ratio = 4;
    static constexpr Gate out_gate = Gate::Sigmoid;
};

struct Dense27 {
    static constexpr int hidden = 5120, layers = 64, vocab = 248320, context = 262144;
    static constexpr int streams = 1, stream_rank = 0, ngram_layer = -1;
    static constexpr int experts = 0, picked = 0, expert_ffn = 0, dense_ffn = 17408;
    static constexpr int q_heads = 24, kv_heads = 4, head_dim = 256;
    static constexpr int rec_values = 48, rec_keys = 16, rec_dim = 128, rec_log = 24;
    static constexpr int index_heads = 0, index_dim = 0, index_budget = 0, index_ratio = 1;
    static constexpr Gate out_gate = Gate::Silu;
};

struct DenseHf4 {
    static constexpr int hidden = 2048, layers = 40, vocab = 248320, context = 32768;
    static constexpr int streams = 4, stream_rank = 320, ngram_layer = -1;
    static constexpr int experts = 0, picked = 0, expert_ffn = 0, dense_ffn = 12288;
    static constexpr int q_heads = 16, kv_heads = 2, head_dim = 256;
    static constexpr int rec_values = 32, rec_keys = 16, rec_dim = 128, rec_log = 24;
    static constexpr int index_heads = 16, index_dim = 256, index_budget = 2048, index_ratio = 4;
    static constexpr Gate out_gate = Gate::Silu;
};

constexpr float over_root(int n) {
    double r = n > 1 ? n : 1;
    for (int i = 0; i < 64; ++i) r = 0.5 * (r + n / r);
    return (float) (1.0 / r);
}

template <class M> struct Sizes {
    static constexpr int trunk = M::hidden * M::streams;
    static constexpr int hidden_bytes = M::hidden * 4, trunk_bytes = trunk * 4;
    static constexpr int rec_key = M::rec_keys * M::rec_dim, rec_out = M::rec_values * M::rec_dim, rec_row = 2 * rec_key + rec_out;
    static constexpr int attn_out = M::q_heads * M::head_dim, attn_q = 2 * attn_out, attn_kv = M::kv_heads * M::head_dim;
    static constexpr int index_rows = M::index_dim * (1 + M::index_heads);
    static constexpr float mean = 1.0f / (float) M::hidden, over_root_hidden = over_root(M::hidden), over_root_rec = over_root(M::rec_dim);
    static constexpr bool moe = M::experts > 0, wide = M::streams > 1, indexed = M::index_heads > 0, ngram = M::ngram_layer >= 0;
    static constexpr bool whole_pass = M::hidden == 2048 && M::streams == 4 && M::rec_values == 32 && M::rec_keys == 16 && M::rec_dim == 128 && moe && ngram && M::index_dim == 128;
    static_assert(moe != (M::dense_ffn > 0), "a layer has experts or one dense feed-forward");
    static_assert(M::rec_values % M::rec_keys == 0 && M::q_heads % M::kv_heads == 0);
};

using Model = FORGE_QWEN_SHAPE;
using Size = Sizes<Model>;
constexpr bool kLive = __is_same(Model, Moe35);

static_assert(over_root(2048) == 0.022097086912079608f && over_root(128) == 0.08838834764831845f);

}
