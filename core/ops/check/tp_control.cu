#include "../../tp_collectives.cuh"

namespace forge::tp {
__global__ void __launch_bounds__(32) k_reads_peer_asm(V* tx, u32* out, u32 far) { glob(out)[threadIdx.x] = ldv(tx + (far ? threadIdx.x : 0u)); }
__global__ void __launch_bounds__(32) k_reads_peer_plain(V* tx_stop, u32* out) { glob(out)[threadIdx.x] = tx_stop[threadIdx.x]; }
__global__ void __launch_bounds__(32) k_reads_peer_either(V* rx, V* tx, u32* out, u32 far) { glob(out)[threadIdx.x] = ld4((far ? tx : rx) + threadIdx.x * 4).x; }
__global__ void __launch_bounds__(32) k_adds_peer(V* tap) { __hip_atomic_fetch_add((u32*) tap, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__global__ void __launch_bounds__(32) k_writes_peer(V* tx, u32* in) { Tx(tx).store(glob(in)[threadIdx.x]); }
}
