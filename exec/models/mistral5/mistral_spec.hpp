#pragma once

namespace forge::mistral {

constexpr int kDim = 3072;
constexpr int kStreams = 3;
constexpr int kRawLayers = 72;
constexpr int kBlocks = 40;
constexpr int kMoeBlocks = 28;
constexpr int kVocab = 262144;
constexpr int kHeadHub = 131072;
constexpr int kAttnHeads = 16;
constexpr int kKvHeads = 1;
constexpr int kHeadDim = 256;
constexpr int kFfnHidden = 12288;
constexpr int kGdpHeads = 24;
constexpr int kGdpHubHeads = 12;
constexpr int kGdpQkDim = 128;
constexpr int kGdpVDim = 64;
constexpr int kGdpConvK = 4;
constexpr int kGdpSteps = 3;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kLatent = 768;
constexpr int kExpHidden = 4096;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxTopK = 2048;

constexpr float kNormEps = 9.99999975e-06f;
constexpr float kIdxEps = 9.99999997e-07f;
constexpr float kRoutedScale = 3.16000009f;
constexpr float kRelu2Clamp = 16.0f;
constexpr float kMaxForget = 0.100000001f;
constexpr float kAttnScale = 0.0625f;
constexpr float kGdpQScale = 0.0883883461f;
constexpr float kIdxWScale = 0.0441941731f;

constexpr std::array<BlockSpec, kBlocks> kBlockSpecs = {{
    {Mixer::Gdp, Ffn::Dense, 0, 1, -1},
    {Mixer::Gdp, Ffn::Dense, 2, 3, -1},
    {Mixer::Gdp, Ffn::None, 4, -1, -1},
    {Mixer::Attn, Ffn::Moe, 5, 5, 0},
    {Mixer::Gdp, Ffn::Moe, 7, 7, 1},
    {Mixer::Gdp, Ffn::Moe, 9, 9, 2},
    {Mixer::Gdp, Ffn::None, 11, -1, -1},
    {Mixer::Attn, Ffn::Moe, 12, 12, 3},
    {Mixer::Gdp, Ffn::Moe, 14, 14, 4},
    {Mixer::Gdp, Ffn::Moe, 16, 16, 5},
    {Mixer::Gdp, Ffn::Moe, 18, 18, 6},
    {Mixer::Gdp, Ffn::None, 20, -1, -1},
    {Mixer::Attn, Ffn::Moe, 21, 21, 7},
    {Mixer::Gdp, Ffn::Moe, 23, 23, 8},
    {Mixer::Gdp, Ffn::Moe, 25, 25, 9},
    {Mixer::Gdp, Ffn::Moe, 27, 27, 10},
    {Mixer::Gdp, Ffn::None, 29, -1, -1},
    {Mixer::Attn, Ffn::Moe, 30, 30, 11},
    {Mixer::Gdp, Ffn::Moe, 32, 32, 12},
    {Mixer::Gdp, Ffn::Moe, 34, 34, 13},
    {Mixer::Gdp, Ffn::Moe, 36, 36, 14},
    {Mixer::Gdp, Ffn::None, 38, -1, -1},
    {Mixer::Attn, Ffn::Moe, 39, 39, 15},
    {Mixer::Gdp, Ffn::Moe, 41, 41, 16},
    {Mixer::Gdp, Ffn::Moe, 43, 43, 17},
    {Mixer::Gdp, Ffn::Moe, 45, 45, 18},
    {Mixer::Gdp, Ffn::None, 47, -1, -1},
    {Mixer::Attn, Ffn::Moe, 48, 48, 19},
    {Mixer::Gdp, Ffn::Moe, 50, 50, 20},
    {Mixer::Gdp, Ffn::Moe, 52, 52, 21},
    {Mixer::Gdp, Ffn::Moe, 54, 54, 22},
    {Mixer::Gdp, Ffn::None, 56, -1, -1},
    {Mixer::Attn, Ffn::Moe, 57, 57, 23},
    {Mixer::Gdp, Ffn::Moe, 59, 59, 24},
    {Mixer::Gdp, Ffn::Moe, 61, 61, 25},
    {Mixer::Gdp, Ffn::None, 63, -1, -1},
    {Mixer::Attn, Ffn::Moe, 64, 64, 26},
    {Mixer::Gdp, Ffn::Moe, 66, 66, 27},
    {Mixer::Gdp, Ffn::Dense, 68, 69, -1},
    {Mixer::Gdp, Ffn::Dense, 70, 71, -1},
}};

}
