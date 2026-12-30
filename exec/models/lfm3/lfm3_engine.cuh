#pragma once
#include "../../../mem/card_memory.hpp"
#include "lfm3_glue_kernels.cuh"
#include "lfm3_kf_dispatch.cuh"
#include "lfm3_fpack_loader.hpp"

#define HIP_CHK(call) forge::check_hip((call), #call)

namespace kf::lfm3 {

struct Lfm3GpuEngine {
    static constexpr int kCtxMax = 4096;
    static constexpr int kMaxBatch = 8;

    const lfm3_loader::Lfm3Pack* pack = nullptr;
    int recr_slot[24]{};
    int attn_slot[24]{};
    int n_recr = 0;
    int n_attn = 0;

    uint8_t* d_weights = nullptr;
    float* d_rope_global = nullptr;
    float* d_rope_swa = nullptr;
    float* d_conv_state = nullptr;
    uint32_t* d_k_cache = nullptr;
    uint32_t* d_v_cache = nullptr;

    int32_t* d_tok_buf = nullptr;
    int32_t* d_gen_ids = nullptr;
    float* d_top10_vals = nullptr;
    int32_t* d_top10_ids = nullptr;

    float* d_cur = nullptr;
    uint32_t* d_xq_2048 = nullptr;
    uint32_t* d_xq_7680 = nullptr;
    float* d_bcx = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_gate16 = nullptr;
    uint32_t* d_q_f16x2 = nullptr;
    float* d_attn_raw = nullptr;
    float* d_mix_out = nullptr;
    float* d_ffn_gate = nullptr;
    float* d_ffn_up = nullptr;
    float* d_ffn_out = nullptr;
    float* d_logits = nullptr;

    hipStream_t st = nullptr;
    int dispatch_since_flush = 0;

    void init(const lfm3_loader::Lfm3Pack& p) {
        pack = &p;
        n_recr = 0;
        n_attn = 0;
        for (int l = 0; l < 24; ++l) {
            if (p.layers[l].is_recr) {
                recr_slot[l] = n_recr++;
                attn_slot[l] = -1;
            } else {
                attn_slot[l] = n_attn++;
                recr_slot[l] = -1;
            }
        }

        HIP_CHK(hipStreamCreate(&st));
        HIP_CHK(hipMalloc(&d_weights, p.payload.size()));
        HIP_CHK(hipMemcpy(d_weights, p.payload.data(), p.payload.size(), hipMemcpyHostToDevice));

        HIP_CHK(hipMalloc(&d_rope_global, sizeof(p.rope_global_turns_hl)));
        HIP_CHK(hipMalloc(&d_rope_swa, sizeof(p.rope_swa_turns_hl)));
        HIP_CHK(hipMemcpy(d_rope_global, p.rope_global_turns_hl, sizeof(p.rope_global_turns_hl), hipMemcpyHostToDevice));
        HIP_CHK(hipMemcpy(d_rope_swa, p.rope_swa_turns_hl, sizeof(p.rope_swa_turns_hl), hipMemcpyHostToDevice));

        HIP_CHK(hipMalloc(&d_conv_state, (size_t)n_recr * 2048u * 6u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_k_cache, (size_t)n_attn * (size_t)kCtxMax * 4u * 64u * sizeof(uint32_t)));
        HIP_CHK(hipMalloc(&d_v_cache, (size_t)n_attn * (size_t)kCtxMax * 4u * 64u * sizeof(uint32_t)));

        HIP_CHK(hipMalloc(&d_tok_buf, (size_t)kCtxMax * sizeof(int32_t)));
        HIP_CHK(hipMalloc(&d_gen_ids, 512u * sizeof(int32_t)));
        HIP_CHK(hipMalloc(&d_top10_vals, 16u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_top10_ids, 16u * sizeof(int32_t)));

        HIP_CHK(hipMalloc(&d_cur, (size_t)kMaxBatch * 2048u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_xq_2048, (size_t)kMaxBatch * 64u * sizeof(KF_Q81)));
        HIP_CHK(hipMalloc(&d_xq_7680, (size_t)kMaxBatch * 240u * sizeof(KF_Q81)));
        HIP_CHK(hipMalloc(&d_bcx, (size_t)kMaxBatch * 6144u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_q, (size_t)kMaxBatch * 2048u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_k, (size_t)kMaxBatch * 512u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_v, (size_t)kMaxBatch * 512u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_gate16, (size_t)kMaxBatch * 16u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_q_f16x2, (size_t)kMaxBatch * 16u * 64u * sizeof(uint32_t)));
        HIP_CHK(hipMalloc(&d_attn_raw, (size_t)kMaxBatch * 2048u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_mix_out, (size_t)kMaxBatch * 2048u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_ffn_gate, (size_t)kMaxBatch * 7680u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_ffn_up, (size_t)kMaxBatch * 7680u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_ffn_out, (size_t)kMaxBatch * 2048u * sizeof(float)));
        HIP_CHK(hipMalloc(&d_logits, 128000u * sizeof(float)));
    }

    void reset_state() {
        HIP_CHK(hipMemsetAsync(d_conv_state, 0, (size_t)n_recr * 2048u * 6u * sizeof(float), st));
        dispatch_since_flush = 0;
    }

    void forward_chunk(const int32_t* d_ids_ptr, int pos0, int n_valid, bool want_logits, int32_t* d_out_tok_ptr, bool want_top10) {
        const float eps = lfm3_loader::Lfm3Pack::kEps;
        const uint8_t* wb = d_weights;

        k_embed_q6k_2048<<<n_valid, 256, 0, st>>>(wb + pack->token_embd, d_ids_ptr, d_cur, n_valid);
        if (n_valid == 1) {
            k_rmsnorm_q81_2048<1><<<1, 256, 0, st>>>(d_cur, (const float*)(wb + pack->layers[0].attn_norm), d_xq_2048, eps, 1);
        } else {
            k_rmsnorm_q81_2048<8><<<8, 256, 0, st>>>(d_cur, (const float*)(wb + pack->layers[0].attn_norm), d_xq_2048, eps, n_valid);
        }

        for (int l = 0; l < 24; ++l) {
            const auto& lo = pack->layers[l];
            if (lo.is_recr) {
                float* cstate = d_conv_state + (size_t)recr_slot[l] * 2048u * 6u;
                if (n_valid == 1) {
                    launch_sconv_in_m1(wb + lo.sconv_in, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_bcx, eps, 1, st);
                    k_shortconv_q81_2048<1><<<8, 256, 0, st>>>(d_bcx, (const float*)(wb + lo.sconv_conv), cstate, d_xq_2048, 1);
                    launch_proj_2048_m1(wb + lo.sconv_out, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_mix_out, eps, 1, st);
                } else {
                    launch_sconv_in_m8(wb + lo.sconv_in, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_bcx, eps, n_valid, st);
                    k_shortconv_q81_2048<8><<<8, 256, 0, st>>>(d_bcx, (const float*)(wb + lo.sconv_conv), cstate, d_xq_2048, n_valid);
                    launch_proj_2048_m8(wb + lo.sconv_out, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_mix_out, eps, n_valid, st);
                }
            } else {
                const int aslot = attn_slot[l];
                uint32_t* kc = d_k_cache + (size_t)aslot * (size_t)kCtxMax * 4u * 64u;
                uint32_t* vc = d_v_cache + (size_t)aslot * (size_t)kCtxMax * 4u * 64u;
                const float* rturns = lo.is_swa ? d_rope_swa : d_rope_global;
                if (n_valid == 1) {
                    launch_proj_2048_m1(wb + lo.attn_q, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_q, eps, 1, st);
                    launch_kv_512_m1(wb + lo.attn_k, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_k, eps, 1, st);
                    launch_kv_512_m1(wb + lo.attn_v, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_v, eps, 1, st);
                    launch_attn_gate16_m1(wb + lo.attn_gate, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_gate16, eps, 1, st);
                } else {
                    launch_proj_2048_m8(wb + lo.attn_q, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_q, eps, n_valid, st);
                    launch_kv_512_m8(wb + lo.attn_k, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_k, eps, n_valid, st);
                    launch_kv_512_m8(wb + lo.attn_v, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_v, eps, n_valid, st);
                    launch_attn_gate16_m8(wb + lo.attn_gate, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_gate16, eps, n_valid, st);
                }
                k_qknorm_rope_kv_f16_128<<<3 * n_valid, 256, 0, st>>>(
                    d_q, d_k, d_v,
                    (const float*)(wb + lo.attn_q_norm),
                    (const float*)(wb + lo.attn_k_norm),
                    rturns, d_q_f16x2, kc, vc, pos0, eps, n_valid);

                constexpr float kSmScale = 0.08838834764831845f;
                if (lo.is_swa) {
                    kf_attn_flash_f16<128, 16, 4, 8, true, false><<<n_valid * 16, 256, 0, st>>>(
                        d_q_f16x2, kc, vc, d_attn_raw, pos0 + n_valid, pos0, lfm3_loader::Lfm3Pack::kWindow, kSmScale, 0.0f);
                } else {
                    kf_attn_flash_f16<128, 16, 4, 8, false, false><<<n_valid * 16, 256, 0, st>>>(
                        d_q_f16x2, kc, vc, d_attn_raw, pos0 + n_valid, pos0, 0, kSmScale, 0.0f);
                }

                if (n_valid == 1) {
                    k_attn_gate_q81_2048<1><<<1, 256, 0, st>>>(d_attn_raw, d_gate16, d_xq_2048, 1);
                    launch_proj_2048_m1(wb + lo.attn_out, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_mix_out, eps, 1, st);
                } else {
                    k_attn_gate_q81_2048<8><<<8, 256, 0, st>>>(d_attn_raw, d_gate16, d_xq_2048, n_valid);
                    launch_proj_2048_m8(wb + lo.attn_out, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_mix_out, eps, n_valid, st);
                }
            }

            if (n_valid == 1) {
                k_post_resid_prenorm_q81_2048<1><<<1, 256, 0, st>>>(
                    d_mix_out, (const float*)(wb + lo.post_attn_norm), d_cur,
                    (const float*)(wb + lo.ffn_norm), d_xq_2048, eps, 1);
                launch_ffn_up_m1(wb + lo.ffn_gate, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_ffn_gate, eps, 1, st);
                launch_ffn_up_m1(wb + lo.ffn_up, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_ffn_up, eps, 1, st);
                k_silu_mul_q81_7680<1><<<30, 256, 0, st>>>(d_ffn_gate, d_ffn_up, d_xq_7680, 1);
                launch_ffn_down_m1(wb + lo.ffn_down, (const KF_Q81*)d_xq_7680, nullptr, nullptr, d_ffn_out, eps, 1, st);
            } else {
                k_post_resid_prenorm_q81_2048<8><<<8, 256, 0, st>>>(
                    d_mix_out, (const float*)(wb + lo.post_attn_norm), d_cur,
                    (const float*)(wb + lo.ffn_norm), d_xq_2048, eps, n_valid);
                launch_ffn_up_m8(wb + lo.ffn_gate, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_ffn_gate, eps, n_valid, st);
                launch_ffn_up_m8(wb + lo.ffn_up, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_ffn_up, eps, n_valid, st);
                k_silu_mul_q81_7680<8><<<30 * 8, 256, 0, st>>>(d_ffn_gate, d_ffn_up, d_xq_7680, n_valid);
                launch_ffn_down_m8(wb + lo.ffn_down, (const KF_Q81*)d_xq_7680, nullptr, nullptr, d_ffn_out, eps, n_valid, st);
            }

            if (l + 1 < 24) {
                const float* next_an = (const float*)(wb + pack->layers[l + 1].attn_norm);
                if (n_valid == 1) {
                    k_post_resid_prenorm_q81_2048<1><<<1, 256, 0, st>>>(
                        d_ffn_out, (const float*)(wb + lo.post_ffw_norm), d_cur, next_an, d_xq_2048, eps, 1);
                } else {
                    k_post_resid_prenorm_q81_2048<8><<<8, 256, 0, st>>>(
                        d_ffn_out, (const float*)(wb + lo.post_ffw_norm), d_cur, next_an, d_xq_2048, eps, n_valid);
                }
            } else if (n_valid == 1 && want_logits) {
                k_post_resid_prenorm_q81_2048<1><<<1, 256, 0, st>>>(
                    d_ffn_out, (const float*)(wb + lo.post_ffw_norm), d_cur,
                    (const float*)(wb + pack->output_norm), d_xq_2048, eps, 1);
            } else {
                k_post_resid_2048<<<n_valid, 256, 0, st>>>(
                    d_ffn_out, (const float*)(wb + lo.post_ffw_norm), d_cur, eps, n_valid);
                if (want_logits) {
                    k_rmsnorm_q81_2048<1><<<1, 256, 0, st>>>(
                        d_cur + (size_t)(n_valid - 1) * 2048u,
                        (const float*)(wb + pack->output_norm), d_xq_2048, eps, 1);
                }
            }
        }

        if (want_logits) {
            launch_head_128k_m1(wb + pack->token_embd, (const KF_Q81*)d_xq_2048, nullptr, nullptr, d_logits, eps, 1, st);
            k_argmax_vocab<<<1, 256, 0, st>>>(d_logits, d_out_tok_ptr, d_top10_vals, d_top10_ids, 128000, want_top10 ? 1 : 0);
        }

        if (++dispatch_since_flush >= 2) {
            (void)hipStreamQuery(st);
            dispatch_since_flush = 0;
        }
    }
};

}

#undef HIP_CHK
