#pragma once
#include "launch.cuh"
#include "ops/rdna2_norms.cuh"

namespace forge::layer {
using namespace ops;


template <int C, int B> struct alignas(16) Quant {
    u32 x[C / 4 * B];
    float sums[C / 256 * B], scale[B];
};

template <int C, int B, int P, bool POST = false, bool HALF = false>
__global__ void __launch_bounds__(256) normalize(float* res, const float* part, const float* xs, const float* post, const float* pre,
                                                 float* xf, u32* x, float* sums, float* scale, float eps) {
    __shared__ float red[resid_norm_lds(8)];
    resid_norm_job<C, P, B, 8, 1, 1, POST, HALF>({part, xs, post, pre, nullptr, nullptr, res, xf, scale, sums, x, 1e-8f, eps},
                                          blockIdx.x, threadIdx.x >> 5, (LdsReal*) red);
}

template <int C, int B, int WV, bool HALF = false>
__global__ void __launch_bounds__(WV * 32) activate(const float* part, const float* xs, u32* x, float* sums, float* scale) {
    const int tile = (int) blockIdx.y;
    part += tile * (2 * B * C);
    xs += tile * (B);
    x += tile * (B * C / 4);
    sums += tile * (B * C / 256);
    scale += tile * (B);
    __shared__ float red[glu_quant_lds(WV)];
    glu_quant_job<C, 1, B, WV, Act::Silu, true, HALF>({part, xs, scale, sums, x, 0.f}, blockIdx.x, threadIdx.x >> 5, (LdsReal*) red);
}

}
