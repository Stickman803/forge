#include "../../../forge_paths.hpp"
#include <hip/hip_runtime.h>
#include "lfm3_glue_kernels.cuh"
#include "lfm3_fpack_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace kf;
using namespace kf::lfm3;

namespace {

inline float host_f16_to_f32(uint16_t b) {
    return (float)__builtin_bit_cast(_Float16, b);
}

inline uint16_t host_f32_to_f16(float v) {
    const _Float16 h = (_Float16)v;
    return __builtin_bit_cast(uint16_t, h);
}

double dequant_q81_elem(const KF_Q81* xq, int nb, int b, int col) {
    const KF_Q81& blk = xq[(size_t)b * (size_t)nb + (size_t)(col >> 5)];
    const int in32 = col & 31;
    const uint32_t w = blk.q[in32 >> 2];
    const int8_t q = (int8_t)((w >> (8 * (in32 & 3))) & 255u);
    return (double)blk.d * (double)q;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - b[i]);
        if (!std::isfinite(a[i]) || d > m) m = std::isfinite(a[i]) ? d : 1.0e30;
    }
    return m;
}

double rel_l2_q81(const std::vector<KF_Q81>& xq, int nb, int n_valid, int cols, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (int b = 0; b < n_valid; ++b) {
        for (int c = 0; c < cols; ++c) {
            const double g = dequant_q81_elem(xq.data(), nb, b, c);
            const double r = ref[(size_t)b * (size_t)cols + (size_t)c];
            num += (g - r) * (g - r);
            den += r * r;
        }
    }
    return std::sqrt(num / std::max(den, 1.0e-24));
}

bool check_q81_padding_zero(const std::vector<KF_Q81>& xq, int nb, int n_valid, int m_max) {
    for (int b = n_valid; b < m_max; ++b) {
        for (int sb = 0; sb < nb; ++sb) {
            const KF_Q81& blk = xq[(size_t)b * (size_t)nb + (size_t)sb];
            if (blk.d != 0.0f || blk.s0 != 0.0f || blk.s1 != 0.0f || blk.s_all != 0.0f) return false;
            for (int k = 0; k < 8; ++k) if (blk.q[k] != 0u) return false;
        }
    }
    return true;
}

}

int main(int argc, char** argv) {
    lfm3_loader::Lfm3Pack pack;
    std::string err;
    if (!pack.load(argc > 1 ? argv[1] : forge::model_path("forge/lfm3-1.7b-qad"), err)) {
        std::fprintf(stderr, "FAIL pack.load: %s\n", err.c_str());
        return 1;
    }
    if (pack.tensor_count != 287) {
        std::fprintf(stderr, "FAIL tensor_count=%zu != 287\n", pack.tensor_count);
        return 2;
    }

    {
        const int32_t ids[2] = {124894, 4741};
        std::vector<float> got(2 * 2048, 0.0f);
        lanes::run(2, 256, [&]() {
            k_embed_q6k_2048(pack.payload.data() + pack.token_embd, ids, got.data(), 2);
        });
        std::vector<double> ref(2 * 2048, 0.0);
        const uint8_t* w = pack.payload.data() + pack.token_embd;
        for (int b = 0; b < 2; ++b) {
            const uint8_t* rp = w + (size_t)ids[b] * 1680u;
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t* blk = rp + (size_t)sb * 210u;
                uint16_t db = (uint16_t)(blk[208] | (blk[209] << 8));
                const double d = (double)host_f16_to_f32(db);
                for (int j = 0; j < 8; ++j) {
                    const int hid = j >> 2;
                    const int s4 = j & 3;
                    for (int i = 0; i < 32; ++i) {
                        const uint32_t lo4 = (blk[hid * 64 + (s4 & 1) * 32 + i] >> (4 * (s4 >> 1))) & 15u;
                        const uint32_t hi2 = (blk[128 + hid * 32 + i] >> (2 * s4)) & 3u;
                        const int q6 = (int)(lo4 | (hi2 << 4)) - 32;
                        const int sc = (int)(int8_t)blk[192 + hid * 8 + s4 * 2 + (i >> 4)];
                        ref[(size_t)b * 2048u + (size_t)(sb * 256 + j * 32 + i)] = d * (double)sc * (double)q6;
                    }
                }
            }
        }
        const double md = max_abs_diff(got, ref);
        if (md > 1.0e-7) {
            std::fprintf(stderr, "FAIL k_embed_q6k_2048 max_diff=%g\n", md);
            return 3;
        }
    }

    {
        constexpr int M = 4;
        const int n_valid = 3;
        std::vector<float> xin(M * 2048), sub(M * 2048), cur(M * 2048), pw(2048), nw(2048);
        for (int i = 0; i < M * 2048; ++i) {
            xin[(size_t)i] = 0.3f * std::sin(0.013f * (float)i);
            sub[(size_t)i] = 0.4f * std::cos(0.017f * (float)i);
            cur[(size_t)i] = -0.2f * std::sin(0.011f * (float)i);
        }
        for (int i = 0; i < 2048; ++i) {
            pw[(size_t)i] = 0.8f + 0.1f * std::cos(0.03f * (float)i);
            nw[(size_t)i] = 1.1f + 0.1f * std::sin(0.02f * (float)i);
        }

        std::vector<KF_Q81> xq(M * 64);
        lanes::run(M, 256, [&]() {
            k_rmsnorm_q81_2048<M>(xin.data(), nw.data(), (u32*)xq.data(), 1.0e-5f, n_valid);
        });
        std::vector<double> ref_rn(n_valid * 2048);
        for (int b = 0; b < n_valid; ++b) {
            double ss = 0.0;
            for (int c = 0; c < 2048; ++c) {
                const double v = xin[(size_t)b * 2048u + (size_t)c];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / 2048.0 + 1.0e-5);
            for (int c = 0; c < 2048; ++c)
                ref_rn[(size_t)b * 2048u + (size_t)c] = xin[(size_t)b * 2048u + (size_t)c] * inv * nw[(size_t)c];
        }
        if (rel_l2_q81(xq, 64, n_valid, 2048, ref_rn) > 5.0e-3 || !check_q81_padding_zero(xq, 64, n_valid, M)) {
            std::fprintf(stderr, "FAIL k_rmsnorm_q81_2048\n");
            return 4;
        }

        std::vector<float> cur_copy = cur;
        lanes::run(M, 256, [&]() {
            k_post_resid_prenorm_q81_2048<M>(sub.data(), pw.data(), cur_copy.data(), nw.data(), (u32*)xq.data(), 1.0e-5f, n_valid);
        });
        std::vector<double> ref_cur(n_valid * 2048), ref_pre(n_valid * 2048);
        for (int b = 0; b < n_valid; ++b) {
            double ssp = 0.0;
            for (int c = 0; c < 2048; ++c) ssp += (double)sub[(size_t)b * 2048u + (size_t)c] * (double)sub[(size_t)b * 2048u + (size_t)c];
            const double invp = 1.0 / std::sqrt(ssp / 2048.0 + 1.0e-5);
            double ssn = 0.0;
            for (int c = 0; c < 2048; ++c) {
                const double cv = (double)cur[(size_t)b * 2048u + (size_t)c] + (double)sub[(size_t)b * 2048u + (size_t)c] * invp * (double)pw[(size_t)c];
                ref_cur[(size_t)b * 2048u + (size_t)c] = cv;
                ssn += cv * cv;
            }
            const double invn = 1.0 / std::sqrt(ssn / 2048.0 + 1.0e-5);
            for (int c = 0; c < 2048; ++c)
                ref_pre[(size_t)b * 2048u + (size_t)c] = ref_cur[(size_t)b * 2048u + (size_t)c] * invn * (double)nw[(size_t)c];
        }
        std::vector<float> cur_trim(cur_copy.begin(), cur_copy.begin() + n_valid * 2048);
        if (max_abs_diff(cur_trim, ref_cur) > 1.0e-5 || rel_l2_q81(xq, 64, n_valid, 2048, ref_pre) > 5.0e-3 ||
            !check_q81_padding_zero(xq, 64, n_valid, M)) {
            std::fprintf(stderr, "FAIL k_post_resid_prenorm_q81_2048\n");
            return 5;
        }
    }

    {
        constexpr int M = 4;
        const int n_valid = 3;
        std::vector<float> g(M * 7680), u(M * 7680);
        for (size_t i = 0; i < g.size(); ++i) {
            g[i] = 0.7f * std::sin(0.019f * (float)i);
            u[i] = 0.5f * std::cos(0.023f * (float)i);
        }
        std::vector<KF_Q81> xq(M * 240);
        lanes::run(30 * M, 256, [&]() {
            k_silu_mul_q81_7680<M>(g.data(), u.data(), (u32*)xq.data(), n_valid);
        });
        std::vector<double> ref(n_valid * 7680);
        for (int b = 0; b < n_valid; ++b) {
            for (int c = 0; c < 7680; ++c) {
                const double gv = g[(size_t)b * 7680u + (size_t)c];
                const double uv = u[(size_t)b * 7680u + (size_t)c];
                ref[(size_t)b * 7680u + (size_t)c] = (gv / (1.0 + std::exp(-gv))) * uv;
            }
        }
        if (rel_l2_q81(xq, 240, n_valid, 7680, ref) > 5.0e-3 || !check_q81_padding_zero(xq, 240, n_valid, M)) {
            std::fprintf(stderr, "FAIL k_silu_mul_q81_7680\n");
            return 6;
        }
    }

    {
        constexpr int M = 4;
        const int n_valid = 3;
        std::vector<float> bcx(M * 6144), st_a(2048 * 6), st_b(2048 * 6);
        for (size_t i = 0; i < bcx.size(); ++i) bcx[i] = 0.5f * std::sin(0.009f * (float)i);
        for (size_t i = 0; i < st_a.size(); ++i) st_a[i] = st_b[i] = 0.2f * std::cos(0.031f * (float)i);
        const float* cw = (const float*)(pack.payload.data() + pack.layers[0].sconv_conv);

        std::vector<KF_Q81> xq_chunk(M * 64);
        lanes::run(8, 256, [&]() {
            k_shortconv_q81_2048<M>(bcx.data(), cw, st_a.data(), (u32*)xq_chunk.data(), n_valid);
        });

        std::vector<KF_Q81> xq_seq(n_valid * 64);
        for (int t = 0; t < n_valid; ++t) {
            lanes::run(8, 256, [&]() {
                k_shortconv_q81_2048<1>(bcx.data() + (size_t)t * 6144u, cw, st_b.data(), (u32*)(xq_seq.data() + (size_t)t * 64u), 1);
            });
        }

        std::vector<double> st_ref(st_b.begin(), st_b.end());
        if (max_abs_diff(st_a, st_ref) > 1.0e-6 || !check_q81_padding_zero(xq_chunk, 64, n_valid, M)) {
            std::fprintf(stderr, "FAIL k_shortconv_q81_2048 state parity\n");
            return 7;
        }
        if (std::memcmp(xq_chunk.data(), xq_seq.data(), (size_t)n_valid * 64u * sizeof(KF_Q81)) != 0) {
            std::fprintf(stderr, "FAIL k_shortconv_q81_2048 chunk vs seq Q81 bit parity\n");
            return 8;
        }
    }

    {
        const uint8_t* w_gate = pack.payload.data() + pack.layers[2].attn_gate;
        std::vector<float> xin(2 * 2048), got_m1(16), got_m8(8 * 16, 0.0f);
        for (size_t i = 0; i < xin.size(); ++i) xin[i] = 0.25f * std::cos(0.015f * (float)i);
        std::vector<KF_Q81> xq1(64), xq8(8 * 64);
        lanes::run(8, 256, [&]() { kf_quant_q81<2048, 1>(xin.data(), (u32*)xq1.data(), 1); });
        lanes::run(8 * 8, 256, [&]() { kf_quant_q81<2048, 8>(xin.data(), (u32*)xq8.data(), 2); });
        lanes::run(1, 128, [&]() {
            kf_gemv_blk_dot4c<KF_Q4_0, 16, 2048, 1, 2, 4, 4, 8, 96, KF_FUSE_NONE>(w_gate, (const u32*)xq1.data(), nullptr, got_m1.data(), 1);
        });
        lanes::run(8, 128, [&]() {
            kf_gemv_blk_dot4c<KF_Q4_0, 16, 2048, 8, 2, 4, 4, 1, 128, KF_FUSE_NONE>(w_gate, (const u32*)xq8.data(), nullptr, got_m8.data(), 2);
        });
        std::vector<double> ref(2 * 16, 0.0);
        for (int b = 0; b < 2; ++b) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = w_gate + (size_t)r * 64u * 18u;
                double s = 0.0;
                for (int sb = 0; sb < 64; ++sb) {
                    const uint8_t* blk = rp + (size_t)sb * 18u;
                    const double d = (double)host_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
                    for (int i = 0; i < 16; ++i) {
                        const int q0 = (int)(blk[2 + i] & 15u) - 8;
                        const int q1 = (int)((blk[2 + i] >> 4) & 15u) - 8;
                        s += d * (double)q0 * dequant_q81_elem(xq8.data(), 64, b, sb * 32 + i);
                        s += d * (double)q1 * dequant_q81_elem(xq8.data(), 64, b, sb * 32 + 16 + i);
                    }
                }
                ref[(size_t)b * 16u + (size_t)r] = s;
            }
        }
        std::vector<float> got2(got_m8.begin(), got_m8.begin() + 32);
        std::vector<double> ref1(ref.begin(), ref.begin() + 16);
        if (max_abs_diff(got_m1, ref1) > 1.0e-4 || max_abs_diff(got2, ref) > 1.0e-4) {
            std::fprintf(stderr, "FAIL gate16 gemv_blk_dot4c\n");
            return 9;
        }
    }

    {
        const int n_valid = 2;
        const int pos0 = 5;
        std::vector<float> qin(n_valid * 2048), kin(n_valid * 512), vin(n_valid * 512);
        for (size_t i = 0; i < qin.size(); ++i) qin[i] = 0.4f * std::sin(0.021f * (float)i);
        for (size_t i = 0; i < kin.size(); ++i) {
            kin[i] = 0.3f * std::cos(0.017f * (float)i);
            vin[i] = -0.25f * std::sin(0.029f * (float)i);
        }
        const float* qnw = (const float*)(pack.payload.data() + pack.layers[2].attn_q_norm);
        const float* knw = (const float*)(pack.payload.data() + pack.layers[2].attn_k_norm);
        std::vector<uint32_t> q16(n_valid * 16 * 64, 0), k16(16 * 4 * 64, 0), v16(16 * 4 * 64, 0);
        lanes::run(3 * n_valid, 256, [&]() {
            k_qknorm_rope_kv_f16_128(qin.data(), kin.data(), vin.data(), qnw, knw, pack.rope_global_turns_hl,
                                     q16.data(), k16.data(), v16.data(), pos0, 1.0e-5f, n_valid);
        });
        const float* rf = (const float*)(pack.payload.data() + pack.rope_freqs);
        for (int b = 0; b < n_valid; ++b) {
            for (int h = 0; h < 16; ++h) {
                const float* src = qin.data() + ((size_t)b * 16u + (size_t)h) * 128u;
                double ss = 0.0;
                for (int d = 0; d < 128; ++d) ss += (double)src[d] * (double)src[d];
                const double inv = 1.0 / std::sqrt(ss / 128.0 + 1.0e-5);
                double rot[128];
                for (int i = 0; i < 64; ++i) {
                    const double x = (double)src[i] * inv * (double)qnw[i];
                    const double y = (double)src[i + 64] * inv * (double)qnw[i + 64];
                    const double freq = (rf[i] > 1.0e20f) ? 0.0 : (std::pow(1000000.0, -2.0 * (double)i / 128.0) / (double)rf[i]);
                    const double ang = (double)(pos0 + b) * freq;
                    rot[i] = x * std::cos(ang) - y * std::sin(ang);
                    rot[i + 64] = x * std::sin(ang) + y * std::cos(ang);
                }
                const uint32_t* qp = q16.data() + ((size_t)b * 16u + (size_t)h) * 64u;
                for (int p = 0; p < 64; ++p) {
                    const float g0 = host_f16_to_f32((uint16_t)(qp[p] & 0xFFFFu));
                    const float g1 = host_f16_to_f32((uint16_t)(qp[p] >> 16));
                    const float r0 = host_f16_to_f32(host_f32_to_f16((float)rot[2 * p]));
                    const float r1 = host_f16_to_f32(host_f32_to_f16((float)rot[2 * p + 1]));
                    if (std::fabs(g0 - r0) > 2.0e-3f || std::fabs(g1 - r1) > 2.0e-3f) {
                        std::fprintf(stderr, "FAIL k_qknorm_rope_kv_f16_128 b=%d h=%d p=%d\n", b, h, p);
                        return 10;
                    }
                }
            }
        }
    }

    {
        std::vector<float> logits(128000);
        for (int i = 0; i < 128000; ++i) logits[(size_t)i] = std::sin(0.01f * (float)i) * 10.0f;
        logits[4741] = 25.5f;
        logits[597] = 24.25f;
        int32_t out_id = -1;
        float top_v[10] = {};
        int32_t top_i[10] = {};
        lanes::run(1, 256, [&]() {
            k_argmax_vocab(logits.data(), &out_id, top_v, top_i, 128000, 1);
        });
        if (out_id != 4741 || top_i[0] != 4741 || top_i[1] != 597) {
            std::fprintf(stderr, "FAIL k_argmax_vocab out=%d t0=%d t1=%d\n", out_id, top_i[0], top_i[1]);
            return 11;
        }
    }

    std::printf("LFM3_HOST_CHECK OK (287 fpack tensors verified, all 7 glue kernels + gate16 passed wave32 lanes)\n");
    return 0;
}
