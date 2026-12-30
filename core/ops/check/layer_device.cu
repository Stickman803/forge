#include "../../full_layer_glimmer.cuh"

namespace forge::layer {
using Dense = Glimmer<>;
template void Dense::global(Launch&, const GlimmerWeights&, Int4, Dense::Scratch&, float*);
template void Dense::forward<1, 128>(Launch&, const GlimmerWeights&, Pages, Dense::Scratch&, float*);
template void Dense::forward<2, 0>(Launch&, const GlimmerWeights&, Pages, Dense::Scratch&, float*);
}
#include "../../full_layer_qwen.cuh"

namespace forge::layer {
template struct Qwen<>;
}
