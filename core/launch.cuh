#pragma once
#include "rdna2_gemv.cuh"
#include <type_traits>

namespace forge::layer {

struct Launch {
#ifndef FORGE_LANES
    hipStream_t stream = nullptr;
    hipError_t status = hipSuccess;
#else
    int status = 0;
#endif
    int batches = 1;
    template <class... A>
    void operator()(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        static_assert(((std::is_pointer_v<A> || std::is_arithmetic_v<A>) && ...));
#ifdef FORGE_LANES
        for (int i = 0; i < batches; ++i)
            lanes::run(blocks, threads, [&] { blockIdx.y = i; gridDim.y = batches; kernel(args...); });
#else
        if (status != hipSuccess) return;
        void* params[] = {&args...};
        status = hipLaunchKernel((const void*) kernel, dim3(blocks, batches), dim3(threads), params, 0, stream);
#endif
    }
};

}
