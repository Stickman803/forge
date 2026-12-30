#include "../../tp_collectives.cuh"

namespace forge::tp {
bool every_collective(PeerPair& pair, const PairCard& one, const PairCard& two, const MoeCall& moe, Two<const u32> words, Two<u32> land, u32 n) {
    return pair.open(one, two, {(size_t) n * 4, moe.tokens}) && pair.tap() && tp_allreduce_fp16(pair, moe.part, moe.res, moe.out, n) && tp_allreduce_f32_sym(pair, moe.part, moe.res, moe.out, n) &&
           tp_trade_bulk(pair, words, land, n, n) && tp_broadcast_bulk(pair, 0, words[0], land[1], n) &&
           tp_moe_scatter_gather(pair, moe, [](u32, hipStream_t, const u32*) { return true; }) && pair.verify().ok;
}
}
