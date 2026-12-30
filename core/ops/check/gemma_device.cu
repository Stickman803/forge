#include "../rdna2_attn.cuh"
#include "../rdna2_moe.cuh"

namespace forge::ops {
typedef Softcapped<AttnShape<16, 8, 256, 8>, 50> Near;
typedef Softcapped<AttnShape<16, 2, 512, 16>, 50> Far;
typedef Softcapped<AttnShape<16, 2, 256, 8, Keys::I8, Feed::Lane8>, 50> Blocks;
typedef PlaneShape<Codec::Iq4Xs, 2816, 768, true> Expert;
template __global__ decltype(k_resid_norm_plus<2816, 1, 1, 4, 1, 1, true>) k_resid_norm_plus<2816, 1, 1, 4, 1, 1, true>;
template __global__ decltype(k_resid_norm_plus<2816, 1, 4, 4, 1, 1, true>) k_resid_norm_plus<2816, 1, 4, 4, 1, 1, true>;
template __global__ decltype(k_resid_norm_plus<2816, 2, 4, 4, 1, 1, true>) k_resid_norm_plus<2816, 2, 4, 4, 1, 1, true>;
template __global__ decltype(k_attn<Near, 16, false>) k_attn<Near, 16, false>;
template __global__ decltype(k_attn<Far, 4, false>) k_attn<Far, 4, false>;
template __global__ decltype(k_attn<Blocks, 4, true>) k_attn<Blocks, 4, true>;
template __global__ decltype(k_attn_prep_plus<Near, 4, 1, 256, Pairing::Halves, 1>) k_attn_prep_plus<Near, 4, 1, 256, Pairing::Halves, 1>;
template __global__ decltype(k_attn_prep_plus<Far, 4, 1, 512, Pairing::Halves, 1>) k_attn_prep_plus<Far, 4, 1, 512, Pairing::Halves, 1>;
template __global__ decltype(k_route<128, 8, 1, 4, Score::Softmax>) k_route<128, 8, 1, 4, Score::Softmax>;
template __global__ decltype(k_plan<128, 8, 4>) k_plan<128, 8, 4>;
template __global__ decltype(k_plane_up_coal<Expert, 4>) k_plane_up_coal<Expert, 4>;
template __global__ decltype(k_plane_mid<Expert, 1, Act::GeluTanh>) k_plane_mid<Expert, 1, Act::GeluTanh>;
template __global__ decltype(k_plane_mid<Expert, 4, Act::GeluTanh>) k_plane_mid<Expert, 4, Act::GeluTanh>;
template __global__ decltype(k_plane_down_coop_coal<Expert, 4, 8>) k_plane_down_coop_coal<Expert, 4, 8>;
template __global__ decltype(k_glu_quant<2048, 1, 4, 4, Act::GeluTanh, true>) k_glu_quant<2048, 1, 4, 4, Act::GeluTanh, true>;
}
