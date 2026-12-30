#include "hip_glimmer_read128.cuh"

using namespace forge::read128;

extern "C" void forge_read128_device_instantiate(
    const uint4* w, const forge::SO* so, const uint32_t* x_in, const float* gs, float* out_f,
    float* res, const float* p0, const float* xs0, const float* p1, const float* xs1,
    const float* post, const float* pre, uint32_t* x_out, const float* raw0, const float* raw1,
    const uint64_t* inc, const uint32_t* pos, const uint32_t* pt,
    uint32_t* Q, uint32_t* K, uint32_t* V, float* qf, float* meta,
    float2* zr0, float2* zr1, unsigned short* f16, uint32_t* flag, uint32_t* err, uint32_t* stamp_out) {
    hipStream_t st = nullptr;
    k_read128_gemm_base<2, 16, 4, 2, kChunk><<<1, 128, 0, st>>>(w, so, x_in, gs, out_f, 136, 208, 1);
    k_read128_gemm<2, 16, 4, 2, kChunk><<<1, 128, 0, st>>>(w, so, x_in, gs, out_f, 136, 208, 1);
    k_read128_gemm<2, 16, 8, 4, kChunk><<<1, 256, 0, st>>>(w, so, x_in, gs, out_f, 136, 208, 1);
    k_read128_gemm_pair<2, 16, 8, 4, kChunk><<<dim3(1, 2), 256, 0, st>>>(w, so, out_f, w, so, res, x_in, gs, 136, 208, 1);
    k_gemm_i4_u4<kChunk><<<2, kGemmI4Threads, 0, st>>>(w, so, x_in, out_f, 136, 208, 1);
    k_gemm_i4_u4_pair<kChunk><<<dim3(2, 2), kGemmI4Threads, 0, st>>>(w, so, out_f, w, so, res, x_in, 136, 208, 1);
    k_gemm_i4_u4_hetero_pair<kChunk><<<4, kGemmI4Threads, 0, st>>>(w, so, x_in, out_f, 136, 208, 2, w, so, x_in, res, 136, 208, 1);
    k_read128_norm_quant<kH, kChunk, 8, 0, true><<<kChunk, 256, 0, st>>>(res, p0, xs0, p1, xs1, post, pre, x_out, kChunk, 1e-8f, 1e-5f);
    k_read128_norm_quant<kH, kChunk, 8, 1, true><<<kChunk, 256, 0, st>>>(res, p0, xs0, p1, xs1, post, pre, x_out, kChunk, 1e-8f, 1e-5f);
    k_read128_norm_quant<kH, kChunk, 8, 2, true><<<kChunk, 256, 0, st>>>(res, p0, xs0, p1, xs1, post, pre, x_out, kChunk, 1e-8f, 1e-5f);
    k_read128_norm_quant<kH, kChunk, 8, 0, true, true><<<kChunk, 256, 0, st>>>(res, p0, xs0, p1, xs1, post, pre, x_out, kChunk, 1e-8f, 1e-5f);
    k_read128_norm_quant<kH, kChunk, 8, 1, true, true><<<kChunk, 256, 0, st>>>(res, p0, xs0, p1, xs1, post, pre, x_out, kChunk, 1e-8f, 1e-5f);
    k_read128_norm_quant<kH, kChunk, 8, 2, true, true><<<kChunk, 256, 0, st>>>(res, p0, xs0, p1, xs1, post, pre, x_out, kChunk, 1e-8f, 1e-5f);
    k_read128_norm_quant<kH, kChunk, 8, 2, true, true><<<kChunk, 256, 0, st>>>(res, p0, xs0, p1, xs1, post, pre, x_out, kChunk, 1e-8f, 1e-5f, p0, 1.f);
    k_read128_ready_quant_pair<kFHub, kFTwin, kChunk, 16, true, true><<<dim3(kChunk, 2), 512, 0, st>>>(p0, x_out, p1, flag, res, 1.f, kChunk);
    k_read128_swiglu_quant<kFHub, kChunk, 16, true><<<kChunk, 512, 0, st>>>(p0, x_in, x_out, kChunk);
    k_read128_swiglu_quant<kFTwin, kChunk, 16, true><<<kChunk, 512, 0, st>>>(p0, x_in, x_out, kChunk);
    k_read128_swiglu_quant<kFHub, kChunk, 16, true, true><<<kChunk, 512, 0, st>>>(p0, x_in, x_out, kChunk);
    k_read128_swiglu_quant<kFTwin, kChunk, 16, true, true><<<kChunk, 512, 0, st>>>(p0, x_in, x_out, kChunk);
    k_read128_swiglu_quant_pair<kFHub, kFTwin, kChunk, 16, true, true><<<dim3(kChunk, 2), 512, 0, st>>>(p0, x_out, p1, flag, x_in, kChunk);
    k_read128_attn_prep<kChunk, true><<<(kChunk * 18 + 7) / 8, 256, 0, st>>>(raw0, xs0, inc, pos, pt, Q, K, V, qf, meta, kChunk, kRingDefault, 1040);
    k_read128_attn_prep<kChunk, false><<<(kChunk * 18 + 7) / 8, 256, 0, st>>>(raw0, xs0, inc, pos, pt, Q, K, V, qf, meta, kChunk, kRingDefault, 1040);
    k_read128_attn_prep_pair<kChunk, true><<<dim3((kChunk * 18 + 7) / 8, 2), 256, 0, st>>>(raw0, Q, K, V, qf, meta, raw1, Q, K, V, qf, meta, xs0, inc, pos, pt, kChunk, kRingDefault, 1040);
    k_read128_attn_prep_pair<kChunk, false><<<dim3((kChunk * 18 + 7) / 8, 2), 256, 0, st>>>(raw0, Q, K, V, qf, meta, raw1, Q, K, V, qf, meta, xs0, inc, pos, pt, kChunk, kRingDefault, 1040);
    k_read128_flash_i8<kChunk, 8, 8, true><<<dim3(32, 4), 256, 0, st>>>(K, V, Q, meta, qf, pt, pos, out_f, zr0, kChunk, kRingDefault, kWin, 1040, 4);
    k_read128_flash_i8<kChunk, 8, 8, false><<<dim3(32, 8), 256, 0, st>>>(K, V, Q, meta, qf, pt, pos, out_f, zr0, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8<kChunk, 8, 16, true><<<dim3(16, 4), 512, 0, st>>>(K, V, Q, meta, qf, pt, pos, out_f, zr0, kChunk, kRingDefault, kWin, 1040, 4);
    k_read128_flash_i8<kChunk, 8, 16, false><<<dim3(16, 8), 512, 0, st>>>(K, V, Q, meta, qf, pt, pos, out_f, zr0, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8<kChunk, 16, 16, false><<<dim3(8, 8), 512, 0, st>>>(K, V, Q, meta, qf, pt, pos, out_f, zr0, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8_pair<kChunk, 8, 16, true><<<dim3(16, 4, 2), 512, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 4);
    k_read128_flash_i8_pair<kChunk, 8, 16, false><<<dim3(16, 8, 2), 512, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8_pair<kChunk, 16, 16, false><<<dim3(8, 8, 2), 512, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8_pipe_pair<kChunk, true><<<dim3(16, 4, 2), 512, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 4);
    k_read128_flash_i8_pipe_pair<kChunk, false><<<dim3(16, 8, 2), 512, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8_pipe_pair<kChunk, false, 4><<<dim3(16, 8, 2), 512, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8_pipe_bm16_512_pair<kChunk><<<dim3(8, 8, 2), 512, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8_pipe_wide_pair<kChunk, 16><<<dim3(8, 8, 2), 1024, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_flash_i8_pipe_wide_pair<kChunk, 32><<<dim3(4, 8, 2), 1024, 0, st>>>(K, V, Q, meta, qf, out_f, zr0, K, V, Q, meta, qf, res, zr1, pt, pos, kChunk, kRingDefault, kWin, 1040, 8);
    k_read128_attn_fin_pair<kChunk, 8, true><<<kChunk, 256, 0, st>>>(p0, zr0, raw0, p1, zr1, raw1, xs0, x_out, 8, kChunk);
    k_read128_attn_fin_pair<kChunk, 8, true, true><<<kChunk, 256, 0, st>>>(p0, zr0, raw0, p1, zr1, raw1, xs0, x_out, 8, kChunk);
    k_read128_copy_rows<kChunk><<<256, 256, 0, st>>>(p0, res, kChunk, kH);
    k_read128_logits_cap<<<256, 256, 0, st>>>(p0, xs0, out_f, kHeadHub, 1, kVocab, 0);
    k_read128_pack_f16<<<256, 256, 0, st>>>(p0, f16, kChunk * kH);
    k_read128_unpack_f16<<<256, 256, 0, st>>>(f16, res, kChunk * kH);
    k_read128_unpack_f16_pos<<<256, 256, 0, st>>>(f16, res, pos, flag, kChunk * kH, kChunk);
    k_read128_unpack_f32_pos<<<256, 256, 0, st>>>(p0, res, pos, flag, kChunk * kH, kChunk);
    k_read128_pack_w12b<<<256, 256, 0, st>>>(p0, x_out, f16, kChunk * kH);
    k_read128_unpack_w12b_pos<<<256, 256, 0, st>>>(x_in, f16, res, pos, flag, kChunk * kH, kChunk);
    k_read128_stage_wait<<<1, 32, 0, st>>>(flag, 1u, err, 10000u);
    k_read128_stage_wait_stamp<<<1, 32, 0, st>>>(flag, 1u, err, 10000u, stamp_out);
    k_read128_stage_signal<<<1, 32, 0, st>>>(flag, 1u);
    k_read128_stage_signal_stamp<<<1, 32, 0, st>>>(flag, 1u, stamp_out);
    k_read128_stamp<<<1, 32, 0, st>>>(stamp_out);
}
