#include "../rdna2_attn.cuh"
#include "../rdna2_deltanet.cuh"
#include "../rdna2_gemm_i4.cuh"
#include "../rdna2_moe.cuh"

namespace forge::ops {
template __global__ decltype(k_pack_x_to_i4<128>) k_pack_x_to_i4<128>;
template __global__ decltype(k_pack_x_to_i4<64>) k_pack_x_to_i4<64>;
template __global__ decltype(k_gemm_i4_u4<128>) k_gemm_i4_u4<128>;
template __global__ decltype(k_gemm_i4_u4<64>) k_gemm_i4_u4<64>;
template __global__ decltype(k_gemm_i4_plan<true>) k_gemm_i4_plan<true>;
template __global__ decltype(k_gemm_i4_plan<false>) k_gemm_i4_plan<false>;
template __global__ decltype(k_gemm_i4_mean<256>) k_gemm_i4_mean<256>;
template __global__ decltype(k_gemm_i4_u4_pair<128>) k_gemm_i4_u4_pair<128>;
template __global__ decltype(k_gemm_i4_u4_hetero_pair<128>) k_gemm_i4_u4_hetero_pair<128>;
template __global__ decltype(k_resid_norm<6656, 2, 16, 8, 1, 1, true>) k_resid_norm<6656, 2, 16, 8, 1, 1, true>;
template __global__ decltype(k_resid_norm<3072, 1, 4, 4, 3, 1, false>) k_resid_norm<3072, 1, 4, 4, 3, 1, false>;
template __global__ decltype(k_glu_quant<10752, 1, 16, 8, Act::Silu, true>) k_glu_quant<10752, 1, 16, 8, Act::Silu, true>;
template __global__ decltype(k_glu_quant<4096, 2, 4, 2, Act::Relu2, false>) k_glu_quant<4096, 2, 4, 2, Act::Relu2, false>;
template __global__ decltype(k_stream_mix<2048, 4, 1, 4, 4>) k_stream_mix<2048, 4, 1, 4, 4>;

typedef AttnShape<32, 2, 128, 8> Glimmer;
typedef AttnShape<32, 2, 128, 8, Keys::I8, Feed::Row16> GlimmerLanes;
typedef AttnShape<16, 2, 256, 8, Keys::I8, Feed::Lane8> Qwen;
template __global__ decltype(k_attn<Glimmer, 16, false>) k_attn<Glimmer, 16, false>;
template __global__ decltype(k_attn<GlimmerLanes, 16, false>) k_attn<GlimmerLanes, 16, false>;
template __global__ decltype(k_attn<Qwen, 4, true>) k_attn<Qwen, 4, true>;
template __global__ decltype(k_attn_fin<Glimmer, 16, 4, 4>) k_attn_fin<Glimmer, 16, 4, 4>;
template __global__ decltype(k_attn_prep<Glimmer, 16, 1, 128, Pairing::Halves, 1, true>) k_attn_prep<Glimmer, 16, 1, 128, Pairing::Halves, 1, true>;
template __global__ decltype(k_kv_move<Glimmer>) k_kv_move<Glimmer>;

typedef DeltaShape<32, 16, 128, 24> Gdn;
typedef DeltaShape<16, 8, 64, 16, KeyMap::Cycle> Gdn64;
template __global__ decltype(k_delta<Gdn, 1, 1, 1, Act::Sigmoid>) k_delta<Gdn, 1, 1, 1, Act::Sigmoid>;
template __global__ decltype(k_delta<Gdn, 4, 1, 1, Act::Sigmoid>) k_delta<Gdn, 4, 1, 1, Act::Sigmoid>;
template __global__ decltype(k_delta<Gdn, 8, 2, 1, Act::Silu>) k_delta<Gdn, 8, 2, 1, Act::Silu>;
template __global__ decltype(k_delta<Gdn, 16, 1, 1, Act::Sigmoid>) k_delta<Gdn, 16, 1, 1, Act::Sigmoid>;
template __global__ decltype(k_delta_fold<Gdn>) k_delta_fold<Gdn>;
template __global__ decltype(k_delta_fold_coal<Gdn>) k_delta_fold_coal<Gdn>;
template __global__ decltype(k_delta_fold_coal<Gdn64>) k_delta_fold_coal<Gdn64>;
template __global__ decltype(k_delta_rebase<Gdn>) k_delta_rebase<Gdn>;

typedef PlaneShape<Codec::Iq4Xs, 2048, 512, true> QwenExpert;
typedef PlaneShape<Codec::Mxfp4, 768, 4096, false> MistralExpert;
typedef PlaneShape<Codec::Q4_K, 2048, 512, true> KExpert;
typedef PlaneShape<Codec::Q4_0, 2048, 512, true> ZeroExpert;
template __global__ decltype(k_route<256, 8, 1, 4, Score::Softmax>) k_route<256, 8, 1, 4, Score::Softmax>;
template __global__ decltype(k_route<128, 10, 1, 4, Score::Sigmoid>) k_route<128, 10, 1, 4, Score::Sigmoid>;
template __global__ decltype(k_plan<256, 8, 4>) k_plan<256, 8, 4>;
template __global__ decltype(k_flat<2048, 4>) k_flat<2048, 4>;
template __global__ decltype(k_plane_up<QwenExpert, 4>) k_plane_up<QwenExpert, 4>;
template __global__ decltype(k_plane_up<MistralExpert, 4>) k_plane_up<MistralExpert, 4>;
template __global__ decltype(k_plane_up<KExpert, 4>) k_plane_up<KExpert, 4>;
template __global__ decltype(k_plane_up<ZeroExpert, 4>) k_plane_up<ZeroExpert, 4>;
template __global__ decltype(k_plane_mid<QwenExpert, 4, Act::Silu>) k_plane_mid<QwenExpert, 4, Act::Silu>;
template __global__ decltype(k_plane_mid<MistralExpert, 4, Act::Relu2>) k_plane_mid<MistralExpert, 4, Act::Relu2>;
template __global__ decltype(k_plane_down<QwenExpert, 4>) k_plane_down<QwenExpert, 4>;
template __global__ decltype(k_plane_down<MistralExpert, 4>) k_plane_down<MistralExpert, 4>;
template __global__ decltype(k_plane_down<KExpert, 4>) k_plane_down<KExpert, 4>;
template __global__ decltype(k_plane_down<ZeroExpert, 4>) k_plane_down<ZeroExpert, 4>;
template __global__ decltype(k_plane_up_coal<QwenExpert, 4>) k_plane_up_coal<QwenExpert, 4>;
template __global__ decltype(k_plane_up_coal<MistralExpert, 4>) k_plane_up_coal<MistralExpert, 4>;
template __global__ decltype(k_plane_up_coal<MistralExpert, 1>) k_plane_up_coal<MistralExpert, 1>;
template __global__ decltype(k_plane_up_coal<KExpert, 4>) k_plane_up_coal<KExpert, 4>;
template __global__ decltype(k_plane_up_coal<ZeroExpert, 4>) k_plane_up_coal<ZeroExpert, 4>;
template __global__ decltype(k_plane_down_coop_coal<QwenExpert, 4, 8>) k_plane_down_coop_coal<QwenExpert, 4, 8>;
template __global__ decltype(k_plane_down_coop_coal<MistralExpert, 4, 8>) k_plane_down_coop_coal<MistralExpert, 4, 8>;
template __global__ decltype(k_plane_down_coop_coal<MistralExpert, 1, 8>) k_plane_down_coop_coal<MistralExpert, 1, 8>;
template __global__ decltype(k_plane_down_coop_coal<KExpert, 4, 8>) k_plane_down_coop_coal<KExpert, 4, 8>;
template __global__ decltype(k_plane_down_coop_coal<ZeroExpert, 4, 8>) k_plane_down_coop_coal<ZeroExpert, 4, 8>;
}
