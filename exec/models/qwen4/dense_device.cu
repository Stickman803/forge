#include "../../../core/ops/rdna2_attn.cuh"
#include "../../../core/full_layer_qwen.cuh"
#include "qwen4_shape.hpp"

namespace forge::ops {
using Dense = qwen4::Dense27;
constexpr Act kGate = Dense::out_gate == qwen4::Gate::Silu ? Act::Silu : Act::Sigmoid;
typedef DeltaShape<Dense::rec_values, Dense::rec_keys, Dense::rec_dim, Dense::rec_log> Rec;
typedef DeltaShape<Dense::rec_values / 2, Dense::rec_keys / 2, Dense::rec_dim, Dense::rec_log, KeyMap::Cycle> RecHalf;
typedef AttnShape<pow2_over(Dense::q_heads / Dense::kv_heads) * Dense::kv_heads, Dense::kv_heads, Dense::head_dim, 8, Keys::I8, Feed::Lane8> Full;
template __global__ decltype(k_delta<Rec, 1, 1, 1, kGate>) k_delta<Rec, 1, 1, 1, kGate>;
template __global__ decltype(k_delta<Rec, 4, 1, 1, kGate>) k_delta<Rec, 4, 1, 1, kGate>;
template __global__ decltype(k_delta<RecHalf, 4, 1, 1, kGate>) k_delta<RecHalf, 4, 1, 1, kGate>;
template __global__ decltype(k_delta_fold<Rec>) k_delta_fold<Rec>;
template __global__ decltype(k_delta_rebase<Rec>) k_delta_rebase<Rec>;
template __global__ decltype(k_attn<Full, 4, true>) k_attn<Full, 4, true>;
template __global__ decltype(k_attn_fin<Full, 4, 8, 1>) k_attn_fin<Full, 4, 8, 1>;
template __global__ decltype(k_resid_norm<Dense::hidden, 1, 4, 4, 1, 1, false>) k_resid_norm<Dense::hidden, 1, 4, 4, 1, 1, false>;
template __global__ decltype(k_glu_quant<Dense::dense_ffn, 1, 4, 16, Act::Silu, true>) k_glu_quant<Dense::dense_ffn, 1, 4, 16, Act::Silu, true>;
}
namespace forge::layer {
template __global__ decltype(scan_gated<Rec, 4, kGate>) scan_gated<Rec, 4, kGate>;
}
