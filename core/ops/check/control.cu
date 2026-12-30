#include "../rdna2_norms.cuh"

namespace forge::control {
struct Held {
    const float* from;
    float* to;
};
__global__ void __launch_bounds__(32) struct_only(Held a) { uni(a.to)[threadIdx.x] = uni(a.from)[threadIdx.x]; }
__global__ void __launch_bounds__(32) struct_and_buffer(const float* from, Held a) { uni(a.to)[threadIdx.x] = from[threadIdx.x] + uni(a.from)[threadIdx.x]; }
__global__ void __launch_bounds__(32) buffer_of_pointers(const Held* a) { uni(a->to)[threadIdx.x] = uni(a->from)[threadIdx.x]; }
__global__ void __launch_bounds__(32) address_as_number(u64 to) { ((float*) rfl64(to))[threadIdx.x] = 1.f; }
}
