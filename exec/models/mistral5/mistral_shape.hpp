#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace forge::mistral {

using u32 = uint32_t;
using u64 = uint64_t;

enum class Mixer : uint8_t { Gdp = 'M', Attn = '*' };
enum class Ffn : uint8_t { None = '0', Dense = '-', Moe = 'E' };

struct BlockSpec {
    Mixer mixer;
    Ffn ffn;
    int16_t mid;
    int16_t fid;
    int16_t moe;
};

}

#ifndef FORGE_MISTRAL_SPEC
#define FORGE_MISTRAL_SPEC "mistral_spec.hpp"
#endif
#include FORGE_MISTRAL_SPEC

namespace forge::mistral {

constexpr char kPackMagic[8] = "FGM5N01";
constexpr u32 kPackVersion = 1;

constexpr int kRes = kDim * kStreams;
constexpr int kHeadTwin = kVocab - kHeadHub;
constexpr int kGdpTwinHeads = kGdpHeads - kGdpHubHeads;
constexpr int kGdpElems = kGdpQkDim + kGdpSteps * kGdpQkDim + kGdpSteps * kGdpVDim;
constexpr int kGdpRows = kGdpElems + kGdpVDim + kGdpSteps + 1;

constexpr u32 kPlaneUpCodes = (u32) kExpHidden * kLatent / 4u;
constexpr u32 kPlaneDownCodes = (u32) kLatent * kExpHidden / 4u;
constexpr u32 kPlaneUpAux = (u32) kExpHidden * kLatent / 32u;
constexpr u32 kPlaneDownAux = (u32) kLatent * kExpHidden / 32u;
constexpr u32 kPlaneAuxAt = kPlaneUpCodes + kPlaneDownCodes;
constexpr u32 kPlaneLevelsAt = kPlaneAuxAt + kPlaneUpAux + kPlaneDownAux;
constexpr u32 kPlaneABytes = kPlaneLevelsAt + 256u;
constexpr u32 kPlaneBBytes = kPlaneUpCodes + kPlaneDownCodes;
constexpr u32 kPlaneASlotBytes = (kPlaneABytes + 4095u) & ~4095u;
constexpr u32 kPlaneBSlotBytes = (kPlaneBBytes + 4095u) & ~4095u;

static_assert(kExpHidden * kLatent % 32 == 0 && kGdpHubHeads > 0 && kGdpTwinHeads > 0 && kHeadHub > 0 && kHeadTwin > 0);

constexpr bool verify_blocks() {
    int moe = 0, last = -1;
    for (const auto& b : kBlockSpecs) {
        if (b.mid <= last || (b.ffn == Ffn::None) != (b.fid < 0) || (b.ffn == Ffn::Moe ? b.moe != moe++ : b.moe != -1)) return false;
        last = b.fid > b.mid ? b.fid : b.mid;
    }
    return moe == kMoeBlocks && last < kRawLayers;
}
static_assert(verify_blocks());

struct PackMeta {
    char magic[8];
    u32 version;
    u32 blocks;
    u32 moe_blocks;
    u32 experts_per_block;
    u32 gdp_hub_heads;
    u32 gdp_twin_heads;
    u32 head_hub;
    u32 head_twin;
    u32 dim;
    u32 latent;
    u32 exp_hidden;
    u32 ffn_hidden;
    u32 vocab;
    u32 lanes;
};
static_assert(sizeof(PackMeta) == 64);

constexpr u32 kWireSitesPerBlock = 4u;
constexpr u32 kWireSiteXa = 0u;
constexpr u32 kWireSiteGdpO = 1u;
constexpr u32 kWireSiteMoeIn = 2u;
constexpr u32 kWireSiteMoeOut = 3u;
constexpr u32 kWireSiteHead = kBlocks * kWireSitesPerBlock;
constexpr u32 kWireSitesTotal = kWireSiteHead + 1u;

constexpr u32 kHostFlagIdle = 0u;

struct RealDims {
    static constexpr int DIM = kDim;
    static constexpr int STREAMS = kStreams;
    static constexpr int RES = kRes;
    static constexpr int BLOCKS = kBlocks;
    static constexpr int MOE_BLOCKS = kMoeBlocks;
    static constexpr int VOCAB = kVocab;
    static constexpr int HEAD_HUB = kHeadHub;
    static constexpr int HEAD_TWIN = kHeadTwin;
    static constexpr int ATTN_HEADS = kAttnHeads;
    static constexpr int KV_HEADS = kKvHeads;
    static constexpr int HEAD_DIM = kHeadDim;
    static constexpr int FFN_HIDDEN = kFfnHidden;
    static constexpr int GDP_HEADS = kGdpHeads;
    static constexpr int GDP_HUB_HEADS = kGdpHubHeads;
    static constexpr int GDP_TWIN_HEADS = kGdpTwinHeads;
    static constexpr int GDP_QK = kGdpQkDim;
    static constexpr int GDP_V = kGdpVDim;
    static constexpr int GDP_STEPS = kGdpSteps;
    static constexpr int GDP_ELEMS = kGdpElems;
    static constexpr int GDP_ROWS = kGdpRows;
    static constexpr int EXPERTS = kExperts;
    static constexpr int TOPK = kTopK;
    static constexpr int LATENT = kLatent;
    static constexpr int EXP_HIDDEN = kExpHidden;
    static constexpr int IDX_HEADS = kIdxHeads;
    static constexpr int IDX_DIM = kIdxDim;
    static constexpr int IDX_TOPK = kIdxTopK;
};

}
