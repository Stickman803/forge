#include "host_check.hpp"
#include "../rdna2_gemm_i4.cuh"

using namespace forge;
using namespace forge::ops;

namespace {

void pack_u4_weights(uint4* W, SO* so, int rows, int cols, const std::vector<int>& q4, const std::vector<float>& sc, const std::vector<float>& of) {
    const int G = cols / 256;
    const int nblk = rows / 32;
    for (int rb = 0; rb < nblk; ++rb) {
        for (int lane = 0; lane < 32; ++lane) {
            const int r = rb * 32 + lane;
            for (int g = 0; g < G; ++g) {
                so[((size_t)rb * (size_t)G + (size_t)g) * 32u + (size_t)lane] = {
                    (_Float16)sc[(size_t)r * (size_t)G + (size_t)g],
                    (_Float16)of[(size_t)r * (size_t)G + (size_t)g]
                };
                for (int st = 0; st < 8; ++st) {
                    u32 words[4] = {0u, 0u, 0u, 0u};
                    for (int d = 0; d < 4; ++d) {
                        u32 w = 0u;
                        for (int m = 0; m < 8; ++m) {
                            const int col = (g * 8 + st) * 32 + d * 8 + m;
                            w |= ((u32)q4[(size_t)r * (size_t)cols + (size_t)col] & 15u) << (4 * m);
                        }
                        words[d] = w;
                    }
                    W[(size_t)(g * 8 + st) * (size_t)rows + (size_t)r] = {words[0], words[1], words[2], words[3]};
                }
            }
        }
    }
}

void pack_x_i8_even_odd(u32* X8, int cols, int mt, const std::vector<int8_t>& xi) {
    const int G = cols / 256;
    const int S = cols / 32;
    float* GS = (float*)(X8 + (size_t)(S * 8) * (size_t)mt);
    float* XS = GS + (size_t)G * (size_t)mt;
    for (int b = 0; b < mt; ++b) {
        XS[b] = 1.0f;
        for (int g = 0; g < G; ++g) {
            int gs = 0;
            for (int k = 0; k < 256; ++k) gs += (int)xi[(size_t)b * (size_t)cols + (size_t)(g * 256 + k)];
            GS[(size_t)g * (size_t)mt + (size_t)b] = (float)gs;
            for (int st = 0; st < 8; ++st) {
                for (int d = 0; d < 4; ++d) {
                    u32 w0 = 0u, w1 = 0u;
                    for (int k = 0; k < 4; ++k) {
                        const int c0 = (g * 8 + st) * 32 + d * 8 + 2 * k;
                        w0 |= ((u32)(uint8_t)xi[(size_t)b * (size_t)cols + (size_t)c0]) << (8 * k);
                        w1 |= ((u32)(uint8_t)xi[(size_t)b * (size_t)cols + (size_t)(c0 + 1)]) << (8 * k);
                    }
                    const size_t base = (size_t)((g * 8 + st) * 8 + 2 * d) * (size_t)mt + (size_t)b;
                    X8[base] = w0;
                    X8[base + (size_t)mt] = w1;
                }
            }
        }
    }
}

void ref_gemm_u4_i8(const uint4* W, const SO* so, const std::vector<int8_t>& xi, float* out, int rows, int cols, int mt, int P) {
    const int G = cols / 256;
    for (int p = 0; p < P; ++p) {
        const int g0 = p * G / P;
        const int g1 = (p + 1) * G / P;
        for (int b = 0; b < mt; ++b) {
            for (int r = 0; r < rows; ++r) {
                const int rb = r / 32;
                const int lane = r & 31;
                float y = 0.f;
                for (int g = g0; g < g1; ++g) {
                    int acc = 0;
                    int gs = 0;
                    for (int st = 0; st < 8; ++st) {
                        const uint4 wq = W[(size_t)(g * 8 + st) * (size_t)rows + (size_t)r];
                        const u32 wd[4] = {wq.x, wq.y, wq.z, wq.w};
                        for (int d = 0; d < 4; ++d) {
                            for (int m = 0; m < 8; ++m) {
                                const int col = (g * 8 + st) * 32 + d * 8 + m;
                                const int uw = (int)((wd[d] >> (4 * m)) & 15u);
                                const int x = (int)xi[(size_t)b * (size_t)cols + (size_t)col];
                                acc += uw * x;
                                gs += x;
                            }
                        }
                    }
                    const SO sq = so[((size_t)rb * (size_t)G + (size_t)g) * 32u + (size_t)lane];
                    const float term = __builtin_fmaf((float)gs, (float)sq.o, (float)acc);
                    y = __builtin_fmaf(term, (float)sq.s, y);
                }
                out[((size_t)p * (size_t)mt + (size_t)b) * (size_t)rows + (size_t)r] = y;
            }
        }
    }
}

template <int DIM, int MT, int WV>
__global__ void k_test_quant_i4(const float* src_, u32* x8_, u32* x4_) {
    typedef Cols<DIM, WV> Cl;
    __shared__ float red_[WV];
    LdsReal* const red = (LdsReal*)red_;
    const int b = rfl((int)blockIdx.x);
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const Gptr<const float> src = uni_g(src_) + (size_t)b * (size_t)DIM;
    float z[Cl::NG][8];
    float am = 0.f;
    for (int i = 0; i < Cl::NG; ++i) {
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (Cl::on(i, w)) {
            load8(src + Cl::group(i, w) * 256 + lane * 8, z[i]);
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    const float sc = input_scale<true>(team_max<WV>(am, w, red));
    const float inv = rcpn(sc);
    Gptr<u32> X8 = uni_g(x8_);
    Gptr<float> GS8 = uni_g((float*)(x8_ + (size_t)(DIM / 4) * (size_t)MT));
    quant_cols<DIM, MT, WV>(z, inv, X8, GS8, b, w);
    Gptr<u32> X4 = uni_g(x4_);
    quant_cols_i4<DIM, MT, WV>(z, inv, X4, b, w);
    if (w == 0 && lane == 0) {
        (GS8 + (size_t)(DIM / 256) * (size_t)MT)[b] = sc;
        x_i4_scale_mut<DIM, MT>(x4_)[b] = sc;
    }
}

template <int MT>
void run_case(const char* label, int rows, int cols, int P, int mode) {
    const int G = cols / 256;
    const int S = cols / 32;
    std::vector<int> q4((size_t)rows * (size_t)cols);
    std::vector<float> sc((size_t)rows * (size_t)G), of((size_t)rows * (size_t)G);
    for (size_t i = 0; i < q4.size(); ++i) {
        q4[i] = (mode == 4 && (i % 17 == 0)) ? 0 : check::rng.below(16);
    }
    for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = (mode == 4 && (i % 13 == 0)) ? 0.0f : (0.01f * (1.0f + 0.5f * check::rng.n()));
        of[i] = -7.5f + 0.5f * check::rng.n();
    }
    check::Buf<uint4> W((size_t)rows * (size_t)cols / 32);
    check::Buf<SO> so((size_t)rows * (size_t)G);
    pack_u4_weights(W, so, rows, cols, q4, sc, of);

    std::vector<int8_t> xi((size_t)MT * (size_t)cols);
    for (size_t i = 0; i < xi.size(); ++i) {
        if (mode == 0) {
            xi[i] = (int8_t)(check::rng.below(16) - 8);
        } else if (mode == 1) {
            xi[i] = (int8_t)(check::rng.below(248) - 128);
        } else if (mode == 2) {
            const int pick = check::rng.below(20);
            xi[i] = (pick == 0) ? (int8_t)(120 + check::rng.below(8)) : (int8_t)(check::rng.below(256) - 128);
        } else if (mode == 3) {
            xi[i] = (int8_t)((i % 256) - 128);
        } else {
            xi[i] = (i % 7 == 0) ? (int8_t)0 : (int8_t)(120 + (i % 8));
        }
    }

    const size_t x8_words = ((size_t)(cols / 4) + (size_t)G + 1u) * (size_t)MT;
    check::Buf<u32> X8(x8_words, 0xAA);
    check::Buf<u32> X4(quant_i4_words_rt(cols, MT), 0xCC);
    pack_x_i8_even_odd(X8, cols, MT, xi);

    lanes::run(MT, 256, [&] {
        k_pack_x_to_i4<MT>(X8, X4, S);
    }, check::rng.u());

    const size_t out_n = (size_t)P * (size_t)MT * (size_t)rows;
    std::vector<float> ref_out(out_n, -999.f);
    ref_gemm_u4_i8(W, so, xi, ref_out.data(), rows, cols, MT, P);

    check::Buf<float> got_out(out_n, 0x7F);
    const int grid = gemm_i4_grid(rows, MT, P);
    lanes::run(grid, kGemmI4Threads, [&] {
        k_gemm_i4_u4<MT>(W, so, X4, got_out, rows / 32, S, P);
    }, check::rng.u());

    size_t diff_bits = 0;
    const u32* ru = (const u32*)ref_out.data();
    const u32* gu = (const u32*)got_out.p;
    for (size_t i = 0; i < out_n; ++i) {
        if (ru[i] != gu[i]) ++diff_bits;
    }
    check::expect(label, diff_bits == 0, "diff=" + std::to_string(diff_bits));
}

template <bool GATED>
void plan_case(const char* label, int kept, int cols) {
    constexpr int MT = 128;
    const int G = cols / 256, S = cols / 32, half = GATED ? 2 * kept : kept, wide = 2 * kept;
    std::vector<int8_t> xi((size_t)MT * cols);
    for (int8_t& x : xi) x = (int8_t)(check::rng.below(4) ? check::rng.below(16) - 8 : check::rng.below(255) - 127);
    check::Buf<u32> X8(((size_t)(cols / 4) + G + 1u) * MT, 0xAA), X4(quant_i4_words_rt(cols, MT), 0xCC);
    pack_x_i8_even_odd(X8, cols, MT, xi);
    lanes::run(MT, 256, [&] { k_pack_x_to_i4<MT, true>(X8, X4, S); }, check::rng.u());
    std::vector<float> steps((size_t)MT);
    for (int b = 0; b < MT; ++b) x_i4_scale_mut_rt((u32*)X4, S, MT)[b] = steps[b] = 0.01f + 0.001f * check::rng.f();
    check::Buf<float> mid(check::rng.normal((size_t)cols, 0.5f));
    const std::vector<float> all = check::rng.normal((size_t)2 * half * G, 1.f);
    std::unique_ptr<check::Buf<uint4>> W[2];
    std::unique_ptr<check::Buf<SO>> so[2];
    std::unique_ptr<check::Buf<float>> lift[2];
    std::vector<float> plain[2];
    bool means = true;
    for (int h = 0; h < 2; ++h) {
        std::vector<int> q((size_t)half * cols);
        for (int& v : q) v = check::rng.below(16);
        std::vector<float> sc((size_t)half * G), of((size_t)half * G);
        for (size_t i = 0; i < sc.size(); ++i) {
            sc[i] = 0.02f + 0.005f * all[h * sc.size() + i];
            of[i] = -8.f + check::rng.f();
        }
        W[h] = std::make_unique<check::Buf<uint4>>((size_t)half * cols / 32);
        so[h] = std::make_unique<check::Buf<SO>>((size_t)half * G);
        lift[h] = std::make_unique<check::Buf<float>>((size_t)half);
        pack_u4_weights(*W[h], *so[h], half, cols, q, sc, of);
        lanes::run((half + 255) / 256, 256, [&] { k_gemm_i4_mean<256>(*W[h], *so[h], mid, *lift[h], half, cols); }, check::rng.u());
        for (int r = 0; r < half; ++r) {
            double sum = 0, size = 0;
            for (int k = 0; k < cols; ++k) {
                const double one = (double)(float)(_Float16)sc[(size_t)r * G + k / 256] * (q[(size_t)r * cols + k] + (double)(float)(_Float16)of[(size_t)r * G + k / 256]) * mid.p[k];
                sum += one;
                size += std::fabs(one);
            }
            means = means && std::fabs(sum - lift[h]->p[r]) <= 1e-5 * size;
        }
        plain[h].resize((size_t)MT * half);
        ref_gemm_u4_i8(*W[h], *so[h], xi, plain[h].data(), half, cols, MT, 1);
    }
    std::vector<u32> plan;
    for (int h = 0; h < 2; ++h)
        for (int n = 0; n < kept; n += GATED ? 64 : 128) plan.insert(plan.end(), {(u32)h, (u32)n, (u32)(h * kept + n), (u32)half * 32, (u32)wide * 4, (u32)G * 128, (u32)G, (u32)(GATED ? kept : 0)});
    check::Buf<u32> plan_(plan.size());
    std::copy(plan.begin(), plan.end(), plan_.p);
    check::Buf<float> out((size_t)MT * wide, 0x7F);
    lanes::run((int)plan.size() / kGemmI4PlanWords * 2, kGemmI4Threads, [&] {
        k_gemm_i4_plan<GATED>(plan_, 2, *W[0], *W[1], *W[1], *so[0], *so[1], *so[1], *lift[0], *lift[1], *lift[1], X4, X4, out, out, out);
    }, check::rng.u());
    size_t wrong = 0;
    for (int b = 0; b < MT; ++b)
        for (int h = 0; h < 2; ++h)
            for (int r = 0; r < kept; ++r) {
                const auto value = [&](int row) { return __builtin_fmaf(plain[h][(size_t)b * half + row], steps[b], lift[h]->p[row]); };
                float want = value(r);
                if (GATED) want = (want * sigmn(want)) * value(kept + r);
                wrong += std::memcmp(&want, out.p + ((size_t)b * wide + h * kept + r), 4) != 0;
            }
    check::expect(label, means && wrong == 0, "wrong=" + std::to_string(wrong) + (means ? "" : ", the lift is off"));
}

}

namespace check {

void gemm_i4() {
    plan_case<false>("gemm_i4_plan 2 x 256 rows, 512 columns about their centres", 256, 512);
    plan_case<true>("gemm_i4_plan gated, 2 x 192 kept of 384 rows, 512 columns about their centres", 192, 512);
    run_case<128>("gemm_i4 MT=128 256x512 P=1 low-digit-only [-8..+7]", 256, 512, 1, 0);
    run_case<128>("gemm_i4 MT=128 256x512 P=2 2-digit [-128..+119]", 256, 512, 2, 1);
    run_case<128>("gemm_i4 MT=128 256x768 P=3 mixed +120..+127 overflow", 256, 768, 3, 2);
    run_case<128>("gemm_i4 MT=128 128x256 P=1 all 256 int8 [-128..+127]", 128, 256, 1, 3);
    run_case<128>("gemm_i4 MT=128 192x512 P=2 tail64 + dense c2 + exact +/-0.0f", 192, 512, 2, 4);
    run_case<64>("gemm_i4 MT=64  64x256  P=1 tail64 single-group n=1", 64, 256, 1, 3);
    run_case<64>("gemm_i4 MT=64  256x512 P=2 full [-128..+127]", 256, 512, 2, 2);

    constexpr int DIM = 512, MT = 128, ROWS0 = 128, ROWS1 = 192;
    std::vector<float> src((size_t)MT * DIM);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (i % 31 == 0) ? 6.0f : check::rng.n();
    }
    check::Buf<float> d_src(src);
    check::Buf<u32> X8(((size_t)(DIM / 4) + (size_t)(DIM / 256) + 1u) * MT, 0x55);
    check::Buf<u32> X4(quant_i4_words<DIM, MT>, 0xAA);
    lanes::run(MT, 64, [&] {
        k_test_quant_i4<DIM, MT, 2>(d_src, X8, X4);
    }, check::rng.u());

    std::vector<int8_t> xi((size_t)MT * DIM);
    for (int b = 0; b < MT; ++b)
        for (int c = 0; c < DIM; ++c) xi[(size_t)b * DIM + c] = (int8_t)image8(X8, MT, b, c);

    std::vector<int> q0((size_t)ROWS0 * DIM), q1((size_t)ROWS1 * DIM);
    std::vector<float> sc0((size_t)ROWS0 * 2), of0((size_t)ROWS0 * 2);
    std::vector<float> sc1((size_t)ROWS1 * 2), of1((size_t)ROWS1 * 2);
    for (int& v : q0) v = check::rng.below(16);
    for (int& v : q1) v = check::rng.below(16);
    for (size_t i = 0; i < sc0.size(); ++i) { sc0[i] = 0.02f + 0.01f * check::rng.f(); of0[i] = -8.0f + check::rng.f(); }
    for (size_t i = 0; i < sc1.size(); ++i) { sc1[i] = 0.02f + 0.01f * check::rng.f(); of1[i] = -8.0f + check::rng.f(); }
    check::Buf<uint4> W0((size_t)ROWS0 * DIM / 32), W1((size_t)ROWS1 * DIM / 32);
    check::Buf<SO> so0((size_t)ROWS0 * 2), so1((size_t)ROWS1 * 2);
    pack_u4_weights(W0, so0, ROWS0, DIM, q0, sc0, of0);
    pack_u4_weights(W1, so1, ROWS1, DIM, q1, sc1, of1);

    std::vector<float> ref0((size_t)MT * ROWS0), ref1((size_t)MT * ROWS1);
    ref_gemm_u4_i8(W0, so0, xi, ref0.data(), ROWS0, DIM, MT, 1);
    ref_gemm_u4_i8(W1, so1, xi, ref1.data(), ROWS1, DIM, MT, 1);

    check::Buf<float> out0((size_t)MT * ROWS0, 0x33), out1((size_t)MT * ROWS1, 0x44);
    const int g0 = gemm_i4_grid(ROWS0, MT, 1);
    const int g1 = gemm_i4_grid(ROWS1, MT, 1);
    lanes::run(g0 + g1, kGemmI4Threads, [&] {
        k_gemm_i4_u4_hetero_pair<MT>(W0, so0, X4, out0, ROWS0 / 32, DIM / 32, g0, W1, so1, X4, out1, ROWS1 / 32, DIM / 32, 1);
    }, check::rng.u());

    const bool ok0 = std::memcmp(ref0.data(), out0.p, ref0.size() * sizeof(float)) == 0;
    const bool ok1 = std::memcmp(ref1.data(), out1.p, ref1.size() * sizeof(float)) == 0;
    check::expect("quant_cols_i4 + k_gemm_i4_u4_hetero_pair (128 & tail64 192) bit-exact", ok0 && ok1);
}

}
