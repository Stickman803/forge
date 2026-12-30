#include "../rdna2_kda.cuh"

namespace forge::ops {
typedef KdaShape<32, 32, 128, 128, 24, Decay::Bounded> LingKda;
typedef KdaShape<8, 8, 256, 512, 16> OlmoKda;
template __global__ decltype(k_kda<KimiKda, 1, 1, 1, 1>) k_kda<KimiKda, 1, 1, 1, 1>;
template __global__ decltype(k_kda<KimiKda, 4, 1, 1, 1>) k_kda<KimiKda, 4, 1, 1, 1>;
template __global__ decltype(k_kda<KimiKda, 8, 1, 1, 1>) k_kda<KimiKda, 8, 1, 1, 1>;
template __global__ decltype(k_kda<KimiKda, 16, 1, 1, 1>) k_kda<KimiKda, 16, 1, 1, 1>;
template __global__ decltype(k_kda_fold<KimiKda>) k_kda_fold<KimiKda>;
template __global__ decltype(k_kda_rebase<KimiKda>) k_kda_rebase<KimiKda>;
template __global__ decltype(k_kda_prep<KimiKda, 1, 1>) k_kda_prep<KimiKda, 1, 1>;
template __global__ decltype(k_kda_sweep<KimiKda>) k_kda_sweep<KimiKda>;
template __global__ decltype(k_kda_out<KimiKda, 1>) k_kda_out<KimiKda, 1>;
template __global__ decltype(k_kda<LingKda, 1, 1, 1, 1>) k_kda<LingKda, 1, 1, 1, 1>;
template __global__ decltype(k_kda_prep<LingKda, 1, 1>) k_kda_prep<LingKda, 1, 1>;
template __global__ decltype(k_kda<OlmoKda, 1, 1, 1, 1>) k_kda<OlmoKda, 1, 1, 1, 1>;
template __global__ decltype(k_kda_fold<OlmoKda>) k_kda_fold<OlmoKda>;
template __global__ decltype(k_kda_prep<OlmoKda, 1, 1>) k_kda_prep<OlmoKda, 1, 1>;
template __global__ decltype(k_kda_sweep<OlmoKda>) k_kda_sweep<OlmoKda>;
template __global__ decltype(k_kda_out<OlmoKda, 1>) k_kda_out<OlmoKda, 1>;
}
