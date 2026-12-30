#include "../../core/ops/check/host_check.hpp"
#include "hip_glimmer_read128.cuh"

using namespace forge;
using namespace forge::ops;
using namespace forge::read128;

namespace {

struct Parity {
    double cosine = 0.0;
    double rel_err = 0.0;
    double max_abs = 0.0;
};

Parity compare_vec(const float* got, const double* ref, size_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = (double)got[i];
        const double r = ref[i];
        const double d = std::fabs(g - r);
        dot += g * r;
        ng += g * g;
        nr += r * r;
        err2 += d * d;
        if (d > ma) ma = d;
    }
    Parity p{};
    p.cosine = (ng > 0.0 && nr > 0.0) ? dot / (std::sqrt(ng) * std::sqrt(nr)) : 0.0;
    p.rel_err = nr > 0.0 ? std::sqrt(err2 / nr) : std::sqrt(err2);
    p.max_abs = ma;
    return p;
}

Parity compare_f32(const float* a, const float* b, size_t n) {
    std::vector<double> r(n);
    for (size_t i = 0; i < n; ++i) r[i] = (double)b[i];
    return compare_vec(a, r.data(), n);
}

void report_parity(const char* name, const Parity& p, double min_cos, double max_rel) {
    const bool ok = p.cosine >= min_cos && p.rel_err <= max_rel;
    if (!ok) ++check::bad;
    std::printf("%s %-50s cos %.9f rel %.3e max_abs %.3e\n", ok ? "ok  " : "FAIL", name, p.cosine, p.rel_err, p.max_abs);
    std::fflush(stdout);
}

int key_i8(const u32* K, u32 slot, int d) {
    return (int)(int8_t)((const uint8_t*)K)[(size_t)slot * kHD + (size_t)d];
}

int val_i8(const u32* V, u32 slot, int d) {
    return (int)(int8_t)((const uint8_t*)V)[((size_t)(slot / 4u) * kHD + (size_t)d) * 4u + (size_t)(slot % 4u)];
}

int q_i8(const u32* Q, int b, int h, int d) {
    return (int)(int8_t)((const uint8_t*)Q)[((size_t)(b * kQHHalf + h) * kHD) + (size_t)d];
}

void pack_row_int4(uint4* dst, SO* so, int rows, int cols, const std::vector<int>& q4, const std::vector<float>& sc, const std::vector<float>& of) {
    const int G = cols / 256;
    for (int r = 0; r < rows; ++r) {
        const int rb = r / 32;
        const int lane = r & 31;
        for (int g = 0; g < G; ++g) {
            so[((size_t)rb * (size_t)G + (size_t)g) * 32u + (size_t)lane] = {(_Float16)sc[(size_t)r * G + g], (_Float16)of[(size_t)r * G + g]};
            for (int s = 0; s < 8; ++s) {
                uint32_t words[4] = {0u, 0u, 0u, 0u};
                for (int c = 0; c < 8; ++c) {
                    const uint32_t shift = (uint32_t)((c & 1) * 4);
                    uint32_t packed = 0u;
                    for (int t = 0; t < 4; ++t) {
                        const int col = (g * 8 + s) * 32 + c * 4 + t;
                        packed |= ((uint32_t)(q4[(size_t)r * cols + col] & 15)) << (8 * t);
                    }
                    words[c >> 1] |= packed << shift;
                }
                dst[(size_t)(g * 8 + s) * (size_t)rows + (size_t)r] = {words[0], words[1], words[2], words[3]};
            }
        }
    }
}

void test_gemm_parity() {
    constexpr int ROWS = 128;
    constexpr int COLS = 512;
    constexpr int G = COLS / 256;
    std::vector<int> q4((size_t)ROWS * COLS);
    std::vector<float> sc((size_t)ROWS * G), of((size_t)ROWS * G);
    for (size_t i = 0; i < q4.size(); ++i) q4[i] = check::rng.below(16);
    for (int i = 0; i < ROWS * G; ++i) {
        sc[(size_t)i] = 0.01f * (1.0f + 0.5f * check::rng.n());
        of[(size_t)i] = -7.5f + 0.5f * check::rng.n();
    }
    check::Buf<uint4> W((size_t)ROWS * COLS / 32);
    check::Buf<SO> so((size_t)ROWS * G);
    pack_row_int4(W, so, ROWS, COLS, q4, sc, of);

    std::vector<int8_t> xi((size_t)kChunk * COLS);
    for (size_t i = 0; i < xi.size(); ++i) xi[i] = (int8_t)(check::rng.below(255) - 127);

    check::Buf<u32> X128(quant_words<COLS, kChunk>);
    check::Buf<float> out128((size_t)kChunk * ROWS);
    for (int b = 0; b < kChunk; ++b) {
        for (int g = 0; g < G; ++g) {
            int gs = 0;
            for (int k = 0; k < 256; ++k) gs += (int)xi[(size_t)b * COLS + g * 256 + k];
            x_sums_mut<COLS, kChunk>(X128)[(size_t)g * kChunk + b] = (float)gs;
            for (int s = 0; s < 8; ++s) {
                for (int c = 0; c < 8; ++c) {
                    u32 w = 0u;
                    for (int t = 0; t < 4; ++t) {
                        const int col = (g * 8 + s) * 32 + c * 4 + t;
                        w |= ((u32)(uint8_t)xi[(size_t)b * COLS + col]) << (8 * t);
                    }
                    X128[(size_t)((g * 8 + s) * 8 + c) * kChunk + b] = w;
                }
            }
        }
    }

    const int grid128 = read128_gemm_grid(ROWS, kChunk, 1, 2, 16, 4);
    lanes::run(grid128, 128, [&] {
        k_read128_gemm<2, 16, 4, 2, kChunk>(W, so, X128, x_sums_ptr<COLS, kChunk>(X128), out128, ROWS / 32, COLS / 32, 1);
    }, check::rng.u());

    const uint64_t rng_saved_gemm = check::rng.s;
    check::Buf<float> out128_base((size_t)kChunk * ROWS);
    lanes::run(grid128, 128, [&] {
        k_read128_gemm_base<2, 16, 4, 2, kChunk>(W, so, X128, x_sums_ptr<COLS, kChunk>(X128), out128_base, ROWS / 32, COLS / 32, 1);
    }, check::rng.u());
    check::Buf<float> out128_w8((size_t)kChunk * ROWS);
    const int grid128_w8 = read128_gemm_grid(ROWS, kChunk, 1, 2, 16, 8);
    lanes::run(grid128_w8, 256, [&] {
        k_read128_gemm<2, 16, 8, 4, kChunk>(W, so, X128, x_sums_ptr<COLS, kChunk>(X128), out128_w8, ROWS / 32, COLS / 32, 1);
    }, check::rng.u());
    check::expect("gemm<2,16,8,4,128> bit-exact vs base<2,16,4,2,128>",
                  std::memcmp(out128.p, out128_base.p, (size_t)kChunk * ROWS * sizeof(float)) == 0 &&
                  std::memcmp(out128_base.p, out128_w8.p, (size_t)kChunk * ROWS * sizeof(float)) == 0);

    check::Buf<float> out_p0((size_t)kChunk * ROWS), out_p1((size_t)kChunk * ROWS);
    for (int half = 0; half < 2; ++half) {
        lanes::run(grid128_w8, 256, [&] {
            blockIdx.y = (u32)half;
            gridDim.y = 2u;
            k_read128_gemm_pair<2, 16, 8, 4, kChunk>(W, so, out_p0, W, so, out_p1, X128, x_sums_ptr<COLS, kChunk>(X128), ROWS / 32, COLS / 32, 1);
        }, check::rng.u());
    }
    check::expect("gemm_pair<2,16,8,4,128> bit-exact both halves",
                  std::memcmp(out128_base.p, out_p0.p, (size_t)kChunk * ROWS * sizeof(float)) == 0 &&
                  std::memcmp(out128_base.p, out_p1.p, (size_t)kChunk * ROWS * sizeof(float)) == 0);
    check::Buf<u32> X128_i4(quant_i4_words<COLS, kChunk>);
    lanes::run(kChunk, 256, [&] {
        k_pack_x_to_i4<kChunk>(X128, X128_i4, COLS / 32);
    }, check::rng.u());
    check::Buf<float> out128_i4((size_t)kChunk * ROWS);
    lanes::run(gemm_i4_grid(ROWS, kChunk, 1), kGemmI4Threads, [&] {
        k_gemm_i4_u4<kChunk>(W, so, X128_i4, out128_i4, ROWS / 32, COLS / 32, 1);
    }, check::rng.u());
    check::Buf<float> out_i4_p0((size_t)kChunk * ROWS), out_i4_p1((size_t)kChunk * ROWS);
    for (int half = 0; half < 2; ++half) {
        lanes::run(gemm_i4_grid(ROWS, kChunk, 1), kGemmI4Threads, [&] {
            blockIdx.y = (u32)half;
            gridDim.y = 2u;
            k_gemm_i4_u4_pair<kChunk>(W, so, out_i4_p0, W, so, out_i4_p1, X128_i4, ROWS / 32, COLS / 32, 1);
        }, check::rng.u());
    }
    blockIdx.y = 0u;
    gridDim.y = 1u;
    check::expect("k_gemm_i4_u4 + pair bit-exact vs k_read128_gemm",
                  std::memcmp(out128_w8.p, out128_i4.p, (size_t)kChunk * ROWS * sizeof(float)) == 0 &&
                  std::memcmp(out128_w8.p, out_i4_p0.p, (size_t)kChunk * ROWS * sizeof(float)) == 0 &&
                  std::memcmp(out128_w8.p, out_i4_p1.p, (size_t)kChunk * ROWS * sizeof(float)) == 0);
    check::rng.s = rng_saved_gemm;

    check::Buf<float> out16_all((size_t)kChunk * ROWS);
    for (int ch = 0; ch < kChunk; ch += 16) {
        check::Buf<u32> X16(quant_words<COLS, 16>);
        check::Buf<float> out16((size_t)16 * ROWS);
        for (int b = 0; b < 16; ++b) {
            for (int g = 0; g < G; ++g) {
                x_sums_mut<COLS, 16>(X16)[(size_t)g * 16 + b] = x_sums_ptr<COLS, kChunk>(X128)[(size_t)g * kChunk + ch + b];
                for (int w = 0; w < 64; ++w) {
                    X16[(size_t)(g * 64 + w) * 16 + b] = X128[(size_t)(g * 64 + w) * kChunk + ch + b];
                }
            }
        }
        lanes::run(ROWS / 32, 32, [&] {
            dense_job<ROWS, COLS, G, 1, 16>(W, so, X16, x_sums_ptr<COLS, 16>(X16), out16, (int)blockIdx.x);
        }, check::rng.u());
        std::memcpy(out16_all.p + (size_t)ch * ROWS, out16.p, (size_t)16 * ROWS * sizeof(float));
    }

    std::vector<double> ref((size_t)kChunk * ROWS, 0.0);
    for (int b = 0; b < kChunk; ++b) {
        for (int r = 0; r < ROWS; ++r) {
            double y = 0.0;
            for (int g = 0; g < G; ++g) {
                double acc = 0.0;
                double gs = 0.0;
                for (int k = 0; k < 256; ++k) {
                    const double xv = (double)xi[(size_t)b * COLS + g * 256 + k];
                    acc += (double)q4[(size_t)r * COLS + g * 256 + k] * xv;
                    gs += xv;
                }
                const float sf = (float)(_Float16)sc[(size_t)r * G + g];
                const float ofv = (float)(_Float16)of[(size_t)r * G + g];
                y += (double)sf * (acc + (double)ofv * gs);
            }
            ref[(size_t)b * ROWS + r] = y;
        }
    }

    report_parity("gemm B=128 vs B=16 parts_job (P=1)", compare_f32(out128, out16_all, ref.size()), 0.9999999, 1e-6);
    report_parity("gemm B=128 vs fp64 reference", compare_vec(out128, ref.data(), ref.size()), 0.9999999, 1e-6);
}

void test_attention_case(const char* label, bool local, int start_pos, int n_valid, int splits, int pool_pages, int ring, bool shuffle_pages) {
    using S16 = AttnShape<kQHHalf, kKVHHalf, kHD, 8, Keys::I8, Feed::Scalar>;
    check::Buf<u32> K(S16::key_words(pool_pages));
    check::Buf<u32> V(S16::value_words(pool_pages));
    check::Buf<float> meta(S16::meta_words(pool_pages));
    check::Buf<u64> inc(kHD / 2);
    rope_table(inc, kHD, 500000.0);

    check::Buf<u32> pt(pool_pages);
    std::vector<u32> perm((size_t)pool_pages);
    for (int i = 0; i < pool_pages; ++i) perm[(size_t)i] = (u32)i;
    if (shuffle_pages) {
        for (int i = pool_pages - 1; i > 0; --i) std::swap(perm[(size_t)i], perm[(size_t)check::rng.below(i + 1)]);
    }
    for (int i = 0; i < pool_pages; ++i) pt[i] = perm[(size_t)i];

    const int prefill_lo = local ? std::max(0, start_pos - kWin) : std::max(0, start_pos - 256);
    const auto fill_kv_range = [&](int p_from, int p_count) {
        check::Buf<float> raw(check::rng.normal((size_t)kChunk * kAHalf, 0.4f));
        check::Buf<float> xs((size_t)kChunk);
        check::Buf<u32> pos((size_t)kChunk);
        check::Buf<u32> Q((size_t)kChunk * kQHHalf * 32);
        check::Buf<float> qf((size_t)kChunk * kQHHalf);
        for (int b = 0; b < p_count; ++b) {
            xs[b] = 1.0f;
            pos[b] = (u32)(p_from + b);
        }
        const int blocks = (p_count * (kQHHalf + 2) + 7) / 8;
        if (local) {
            lanes::run(blocks, 256, [&] {
                k_read128_attn_prep<kChunk, true>(raw, xs, inc, pos, pt, Q, K, V, qf, meta, p_count, ring, pool_pages);
            }, check::rng.u());
        } else {
            lanes::run(blocks, 256, [&] {
                k_read128_attn_prep<kChunk, false>(raw, xs, inc, pos, pt, Q, K, V, qf, meta, p_count, ring, pool_pages);
            }, check::rng.u());
        }
        return std::make_tuple(std::move(raw), std::move(xs), std::move(pos), std::move(Q), std::move(qf));
    };

    for (int p = prefill_lo; p < start_pos; p += kChunk) {
        const int n = std::min(kChunk, start_pos - p);
        (void)fill_kv_range(p, n);
    }

    auto [raw0, xs0, pos0, Q0, qf0] = fill_kv_range(start_pos, n_valid);
    (void)raw0;
    (void)xs0;
    check::Buf<float> part0((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0((size_t)splits * kChunk * kQHHalf);

    check::Buf<float> part0_h16((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0_h16((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part1_h16((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr1_h16((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part0_pipe((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0_pipe((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part1_pipe((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr1_pipe((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part0_bm16((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0_bm16((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part1_bm16((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr1_bm16((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part0_bm32((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0_bm32((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part1_bm32((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr1_bm32((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part0_qb4((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0_qb4((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part1_qb4((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr1_qb4((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part0_512_16((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0_512_16((size_t)splits * kChunk * kQHHalf);
    check::Buf<float> part1_512_16((size_t)splits * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr1_512_16((size_t)splits * kChunk * kQHHalf);

    if (local) {
        for (int sp = 0; sp < splits; ++sp) {
            lanes::run(kChunk / 8 * 2, 256, [&] {
                blockIdx.y = (u32)sp;
                gridDim.y = (u32)splits;
                k_read128_flash_i8<kChunk, 8, 8, true>(K, V, Q0, meta, qf0, pt, pos0, part0, zr0, n_valid, ring, kWin, pool_pages, splits);
            }, check::rng.u());
            const uint64_t rng_saved_f = check::rng.s;
            for (int hz = 0; hz < 2; ++hz) {
                lanes::run(kChunk / 8, 512, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pair<kChunk, 8, 16, true>(K, V, Q0, meta, qf0, part0_h16, zr0_h16, K, V, Q0, meta, qf0, part1_h16, zr1_h16, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
                lanes::run(kChunk / 8, 512, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pipe_pair<kChunk, true>(K, V, Q0, meta, qf0, part0_pipe, zr0_pipe, K, V, Q0, meta, qf0, part1_pipe, zr1_pipe, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
            }
            blockIdx.y = 0u;
            blockIdx.z = 0u;
            gridDim.y = 1u;
            gridDim.z = 1u;
            check::rng.s = rng_saved_f;
        }
    } else {
        for (int sp = 0; sp < splits; ++sp) {
            lanes::run(kChunk / 8 * 2, 256, [&] {
                blockIdx.y = (u32)sp;
                gridDim.y = (u32)splits;
                k_read128_flash_i8<kChunk, 8, 8, false>(K, V, Q0, meta, qf0, pt, pos0, part0, zr0, n_valid, ring, kWin, pool_pages, splits);
            }, check::rng.u());
            const uint64_t rng_saved_f = check::rng.s;
            for (int hz = 0; hz < 2; ++hz) {
                lanes::run(kChunk / 8, 512, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pair<kChunk, 8, 16, false>(K, V, Q0, meta, qf0, part0_h16, zr0_h16, K, V, Q0, meta, qf0, part1_h16, zr1_h16, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
                lanes::run(kChunk / 8, 512, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pipe_pair<kChunk, false>(K, V, Q0, meta, qf0, part0_pipe, zr0_pipe, K, V, Q0, meta, qf0, part1_pipe, zr1_pipe, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
                lanes::run(kChunk / 16, 1024, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pipe_wide_pair<kChunk, 16>(K, V, Q0, meta, qf0, part0_bm16, zr0_bm16, K, V, Q0, meta, qf0, part1_bm16, zr1_bm16, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
                lanes::run(kChunk / 32, 1024, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pipe_wide_pair<kChunk, 32>(K, V, Q0, meta, qf0, part0_bm32, zr0_bm32, K, V, Q0, meta, qf0, part1_bm32, zr1_bm32, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
                lanes::run(kChunk / 8, 512, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pipe_pair<kChunk, false, 4>(K, V, Q0, meta, qf0, part0_qb4, zr0_qb4, K, V, Q0, meta, qf0, part1_qb4, zr1_qb4, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
                lanes::run(kChunk / 16, 512, [&] {
                    blockIdx.y = (u32)sp;
                    blockIdx.z = (u32)hz;
                    gridDim.y = (u32)splits;
                    gridDim.z = 2u;
                    k_read128_flash_i8_pipe_bm16_512_pair<kChunk>(K, V, Q0, meta, qf0, part0_512_16, zr0_512_16, K, V, Q0, meta, qf0, part1_512_16, zr1_512_16, pt, pos0, n_valid, ring, kWin, pool_pages, splits);
                }, check::rng.u());
            }
            blockIdx.y = 0u;
            blockIdx.z = 0u;
            gridDim.y = 1u;
            gridDim.z = 1u;
            check::rng.s = rng_saved_f;
        }
    }
    bool h16_exact = true;
    bool pipe_exact = true;
    bool bm16_exact = true;
    bool bm32_exact = true;
    bool qb4_exact = true;
    bool bm16_512_exact = true;
    for (int sp = 0; sp < splits; ++sp) {
        for (int b = 0; b < n_valid; ++b) {
            for (int h = 0; h < kQHHalf; ++h) {
                const size_t at = ((size_t)sp * kChunk + b) * kQHHalf + h;
                if (std::memcmp(&zr0[at], &zr0_h16[at], sizeof(float2)) != 0 ||
                    std::memcmp(&zr0[at], &zr1_h16[at], sizeof(float2)) != 0 ||
                    std::memcmp(&part0[at * kHD], &part0_h16[at * kHD], kHD * sizeof(float)) != 0 ||
                    std::memcmp(&part0[at * kHD], &part1_h16[at * kHD], kHD * sizeof(float)) != 0) {
                    h16_exact = false;
                }
                if (std::memcmp(&zr0[at], &zr0_pipe[at], sizeof(float2)) != 0 ||
                    std::memcmp(&zr0[at], &zr1_pipe[at], sizeof(float2)) != 0 ||
                    std::memcmp(&part0[at * kHD], &part0_pipe[at * kHD], kHD * sizeof(float)) != 0 ||
                    std::memcmp(&part0[at * kHD], &part1_pipe[at * kHD], kHD * sizeof(float)) != 0) {
                    pipe_exact = false;
                }
                if (!local) {
                    if (std::memcmp(&zr0[at], &zr0_bm16[at], sizeof(float2)) != 0 ||
                        std::memcmp(&zr0[at], &zr1_bm16[at], sizeof(float2)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part0_bm16[at * kHD], kHD * sizeof(float)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part1_bm16[at * kHD], kHD * sizeof(float)) != 0) {
                        bm16_exact = false;
                    }
                    if (std::memcmp(&zr0[at], &zr0_bm32[at], sizeof(float2)) != 0 ||
                        std::memcmp(&zr0[at], &zr1_bm32[at], sizeof(float2)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part0_bm32[at * kHD], kHD * sizeof(float)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part1_bm32[at * kHD], kHD * sizeof(float)) != 0) {
                        bm32_exact = false;
                    }
                    if (std::memcmp(&zr0[at], &zr0_qb4[at], sizeof(float2)) != 0 ||
                        std::memcmp(&zr0[at], &zr1_qb4[at], sizeof(float2)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part0_qb4[at * kHD], kHD * sizeof(float)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part1_qb4[at * kHD], kHD * sizeof(float)) != 0) {
                        qb4_exact = false;
                    }
                    if (std::memcmp(&zr0[at], &zr0_512_16[at], sizeof(float2)) != 0 ||
                        std::memcmp(&zr0[at], &zr1_512_16[at], sizeof(float2)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part0_512_16[at * kHD], kHD * sizeof(float)) != 0 ||
                        std::memcmp(&part0[at * kHD], &part1_512_16[at * kHD], kHD * sizeof(float)) != 0) {
                        bm16_512_exact = false;
                    }
                }
            }
        }
    }
    check::expect(std::string(label) + " flash_i8_pair<8,16> bit-exact vs <8,8>", h16_exact);
    check::expect(std::string(label) + " flash_i8_pipe_pair bit-exact vs <8,8>", pipe_exact);
    if (!local) {
        check::expect(std::string(label) + " flash_i8_pipe_wide_pair<16> bit-exact vs <8,8>", bm16_exact);
        check::expect(std::string(label) + " flash_i8_pipe_wide_pair<32> bit-exact vs <8,8>", bm32_exact);
        check::expect(std::string(label) + " flash_i8_pipe_pair<QBUFS=4> bit-exact vs <8,8>", qb4_exact);
        check::expect(std::string(label) + " flash_i8_pipe_bm16_512_pair bit-exact vs <8,8>", bm16_512_exact);
    }

    std::vector<float> got((size_t)n_valid * kQHHalf * kHD, 0.f);
    std::vector<double> ref((size_t)n_valid * kQHHalf * kHD, 0.0);
    for (int b = 0; b < n_valid; ++b) {
        const int p_q = (int)pos0[b];
        const int lo = local ? std::max(0, p_q - kWin + 1) : prefill_lo;
        for (int h = 0; h < kQHHalf; ++h) {
            double top = -1e300;
            for (int sp = 0; sp < splits; ++sp) {
                const size_t at = ((size_t)sp * kChunk + b) * kQHHalf + h;
                if (zr0[at].x > 0.f) top = std::max(top, (double)zr0[at].y);
            }
            double z = 0.0;
            std::vector<double> acc(kHD, 0.0);
            for (int sp = 0; sp < splits; ++sp) {
                const size_t at = ((size_t)sp * kChunk + b) * kQHHalf + h;
                const float2 t = zr0[at];
                if (t.x <= 0.f) continue;
                const double s = std::exp2((double)t.y - top);
                z += s * (double)t.x;
                for (int d = 0; d < kHD; ++d) acc[(size_t)d] += s * (double)part0[at * kHD + d];
            }
            for (int d = 0; d < kHD; ++d) got[((size_t)b * kQHHalf + h) * kHD + d] = z > 0.0 ? (float)(acc[(size_t)d] / z) : 0.f;

            double rmax = -1e300;
            std::vector<double> scores;
            std::vector<u32> slots;
            for (int t = lo; t <= p_q; ++t) {
                const u32 sl = local ? (u32)(t % ring) : pt[t / kPage] * (u32)kPage + (u32)(t % kPage);
                long long dot = 0;
                for (int d = 0; d < kHD; ++d) dot += (long long)q_i8(Q0, b, h, d) * key_i8(K, sl, d);
                const double sc = (double)dot * (double)meta[meta_at(sl, 0)] * (double)qf0[b * kQHHalf + h] + (double)meta[meta_at(sl, 1)];
                scores.push_back(sc);
                slots.push_back(sl);
                if (sc > rmax) rmax = sc;
            }
            const double up = (double)kTopWeight - std::max(rmax, -1.0e20);
            double zr = 0.0;
            std::vector<double> yr(kHD, 0.0);
            for (size_t i = 0; i < scores.size(); ++i) {
                const u32 sl = slots[i];
                const double e = std::exp2(scores[i] + up);
                zr += e * (double)meta[meta_at(sl, 2)];
                for (int d = 0; d < kHD; ++d) yr[(size_t)d] += e * (double)val_i8(V, sl, d);
            }
            for (int d = 0; d < kHD; ++d) ref[((size_t)b * kQHHalf + h) * kHD + d] = zr > 0.0 ? yr[(size_t)d] / zr : 0.0;
        }
    }
    report_parity(label, compare_vec(got.data(), ref.data(), ref.size()), 0.99998, 1e-2);
}

void test_global_64k_paged_indexing() {
    constexpr int POOL_PAGES = 1040;
    constexpr int N_VALID = 16;
    constexpr int START_POS = 65408;
    constexpr int SPLITS = 4;
    using S16 = AttnShape<kQHHalf, kKVHHalf, kHD, 8, Keys::I8, Feed::Scalar>;
    check::Buf<u32> K(S16::key_words(POOL_PAGES));
    check::Buf<u32> V(S16::value_words(POOL_PAGES));
    check::Buf<float> meta(S16::meta_words(POOL_PAGES));
    check::Buf<u64> inc(kHD / 2);
    rope_table(inc, kHD, 500000.0);
    check::Buf<u32> pt(POOL_PAGES);
    std::vector<u32> perm(POOL_PAGES);
    for (int i = 0; i < POOL_PAGES; ++i) perm[(size_t)i] = (u32)i;
    for (int i = POOL_PAGES - 1; i > 0; --i) std::swap(perm[(size_t)i], perm[(size_t)check::rng.below(i + 1)]);
    for (int i = 0; i < POOL_PAGES; ++i) pt[i] = perm[(size_t)i];

    const auto write_page = [&](int lp, int count) {
        check::Buf<float> raw(check::rng.normal((size_t)kChunk * kAHalf, 0.35f));
        check::Buf<float> xs((size_t)kChunk);
        check::Buf<u32> pos((size_t)kChunk);
        check::Buf<u32> Q((size_t)kChunk * kQHHalf * 32);
        check::Buf<float> qf((size_t)kChunk * kQHHalf);
        for (int b = 0; b < count; ++b) {
            xs[b] = 1.0f;
            pos[b] = (u32)(lp * kPage + b);
        }
        lanes::run((count * (kQHHalf + 2) + 7) / 8, 256, [&] {
            k_read128_attn_prep<kChunk, false>(raw, xs, inc, pos, pt, Q, K, V, qf, meta, count, kRingDefault, POOL_PAGES);
        }, check::rng.u());
        return std::make_pair(std::move(Q), std::move(qf));
    };

    const int tail_lp = START_POS / kPage;
    for (int lp = 0; lp < tail_lp; lp += 32) {
        const u32 phys = pt[lp];
        const size_t k_off = (size_t)phys * kPage * 32u;
        const size_t v_off = (size_t)phys * kQuads * kHD;
        for (int s = 0; s < kPage; ++s) {
            const u32 slot = phys * (u32)kPage + (u32)s;
            meta[meta_at(slot, 0)] = 0.01f;
            meta[meta_at(slot, 1)] = -3.0f;
            meta[meta_at(slot, 2)] = 100.0f;
            for (int d = 0; d < 32; ++d) K[k_off + (size_t)s * 32u + d] = 0x01010101u;
        }
        for (int q = 0; q < kQuads * kHD; ++q) V[v_off + q] = 0x02020202u;
    }
    for (int lp = tail_lp - 4; lp < tail_lp; ++lp) (void)write_page(lp, kPage);
    auto [Q_last, qf_last] = write_page(tail_lp, N_VALID);
    check::Buf<u32> pos_last((size_t)kChunk);
    for (int b = 0; b < N_VALID; ++b) pos_last[b] = (u32)(START_POS + b);

    check::Buf<float> part((size_t)SPLITS * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr((size_t)SPLITS * kChunk * kQHHalf);
    check::Buf<u32> pos_tail((size_t)kChunk);
    for (int b = 0; b < N_VALID; ++b) pos_tail[b] = (u32)(START_POS + b);

    for (int sp = 0; sp < SPLITS; ++sp) {
        lanes::run(kChunk / 8 * 2, 256, [&] {
            blockIdx.y = (u32)sp;
            gridDim.y = (u32)SPLITS;
            k_read128_flash_i8<kChunk, 8, 8, false>(K, V, Q_last, meta, qf_last, pt, pos_tail, part, zr, N_VALID, kRingDefault, kWin, POOL_PAGES, SPLITS);
        }, check::rng.u());
    }

    check::Buf<u32> pos_check((size_t)kChunk);
    pos_check[0] = (u32)START_POS;
    const u32 phys0 = pt[0];
    const u32 phys_mid = pt[512];
    const u32 phys_last = pt[tail_lp];
    const bool page_ok = phys0 != phys_mid && phys_mid != phys_last && phys0 != phys_last && meta[meta_at(phys_last * kPage, 2)] > 0.f;
    check::expect("64K paged KV non-contiguous page table mapping", page_ok);

    float max_z = 0.f;
    for (int sp = 0; sp < SPLITS; ++sp) {
        const float2 t = zr[(size_t)sp * kChunk * kQHHalf];
        if (t.x > max_z) max_z = t.x;
    }
    check::expect("64K global flash_i8 produced finite nonzero weights", std::isfinite(max_z) && max_z > 0.f);
    (void)pos_last;
    (void)pos_check;
}

void test_attn_fin_and_norms() {
    constexpr int SPLITS = 2;
    check::Buf<float> part0((size_t)SPLITS * kChunk * kQHHalf * kHD);
    check::Buf<float> part1((size_t)SPLITS * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0((size_t)SPLITS * kChunk * kQHHalf);
    check::Buf<float2> zr1((size_t)SPLITS * kChunk * kQHHalf);
    check::Buf<float> raw0(check::rng.normal((size_t)kChunk * kAHalf, 0.5f));
    check::Buf<float> raw1(check::rng.normal((size_t)kChunk * kAHalf, 0.5f));
    check::Buf<float> xs((size_t)kChunk);
    check::Buf<u32> xo(quant_words<kOIn, kChunk>);
    for (int b = 0; b < kChunk; ++b) xs[b] = 0.8f + 0.01f * (float)(b & 7);
    for (size_t i = 0; i < (size_t)SPLITS * kChunk * kQHHalf; ++i) {
        zr0[i] = make_float2(10.f + (float)(i % 7), -1.0f + 0.2f * (float)(i % 5));
        zr1[i] = make_float2(12.f + (float)(i % 5), -0.5f + 0.1f * (float)(i % 9));
    }
    for (size_t i = 0; i < part0.n; ++i) {
        part0[i] = 0.3f * check::rng.n();
        part1[i] = 0.3f * check::rng.n();
    }
    lanes::run(16, 256, [&] {
        k_read128_attn_fin_pair<kChunk, 8, true>(part0, zr0, raw0, part1, zr1, raw1, xs, xo, SPLITS, 16);
    }, check::rng.u());

    std::vector<float> got((size_t)16 * kOIn);
    std::vector<double> ref((size_t)16 * kOIn);
    for (int b = 0; b < 16; ++b) {
        const float sc = x_scale_ptr<kOIn, kChunk>(xo)[b];
        for (int c = 0; c < kOIn; ++c) {
            got[(size_t)b * kOIn + c] = (float)check::image8(xo, kChunk, b, c) * sc;
            const int hd = c / kHD;
            const int d = c % kHD;
            const int half = hd >= kQHHalf ? 1 : 0;
            const int h = hd & (kQHHalf - 1);
            const float2* zr = half ? zr1.p : zr0.p;
            const float* pt = half ? part1.p : part0.p;
            const float* rw = half ? raw1.p : raw0.p;
            double top = -1e300;
            for (int sp = 0; sp < SPLITS; ++sp) top = std::max(top, (double)zr[((size_t)sp * kChunk + b) * kQHHalf + h].y);
            double z = 0.0, acc = 0.0;
            for (int sp = 0; sp < SPLITS; ++sp) {
                const size_t at = ((size_t)sp * kChunk + b) * kQHHalf + h;
                const double w = std::exp2((double)zr[at].y - top);
                z += w * (double)zr[at].x;
                acc += w * (double)pt[at * kHD + d];
            }
            const double g = rw[(size_t)b * kAHalf + (size_t)(kQHHalf + 2 + h) * kHD + d] * xs[b];
            ref[(size_t)b * kOIn + c] = (acc / z) * (1.0 / (1.0 + std::exp(-g)));
        }
    }
    report_parity("attn_fin_pair gated+int8 vs fp64", compare_vec(got.data(), ref.data(), ref.size()), 0.9999, 2e-2);

    check::Buf<float> res(check::rng.normal((size_t)kChunk * kH, 0.5f));
    check::Buf<float> res_orig(std::vector<float>(res.p, res.p + res.n));
    check::Buf<float> p0(check::rng.normal((size_t)kChunk * kH, 0.4f));
    check::Buf<float> p1(check::rng.normal((size_t)kChunk * kH, 0.4f));
    check::Buf<float> post(check::rng.normal(kH, 0.3f));
    check::Buf<float> pre(check::rng.normal(kH, 0.3f));
    check::Buf<u32> xout(quant_words<kH, kChunk>);
    for (int i = 0; i < kH; ++i) {
        post[i] += 1.0f;
        pre[i] += 1.0f;
    }
    lanes::run(16, 256, [&] {
        k_read128_norm_quant<kH, kChunk, 8, 2, true>(res, p0, xs, p1, xs, post, pre, xout, 16, 1e-8f, 1e-5f);
    }, check::rng.u());

    std::vector<float> got_n((size_t)16 * kH);
    std::vector<double> ref_n((size_t)16 * kH);
    check::Worst qerr_n;
    for (int b = 0; b < 16; ++b) {
        double ss0 = 0.0;
        std::vector<double> yy(kH);
        for (int c = 0; c < kH; ++c) {
            yy[(size_t)c] = ((double)p0[(size_t)b * kH + c] + (double)p1[(size_t)b * kH + c]) * (double)xs[b];
            ss0 += yy[(size_t)c] * yy[(size_t)c];
        }
        const double inv0 = 1.0 / std::sqrt(ss0 / kH + 1e-8);
        double ss1 = 0.0;
        std::vector<double> rr(kH);
        for (int c = 0; c < kH; ++c) {
            rr[(size_t)c] = (double)res_orig[(size_t)b * kH + c] + yy[(size_t)c] * (double)post[c] * inv0;
            ss1 += rr[(size_t)c] * rr[(size_t)c];
        }
        const double inv1 = 1.0 / std::sqrt(ss1 / kH + 1e-5);
        const float sc = x_scale_ptr<kH, kChunk>(xout)[b];
        for (int c = 0; c < kH; ++c) {
            ref_n[(size_t)b * kH + c] = rr[(size_t)c] * (double)pre[c] * inv1;
            got_n[(size_t)b * kH + c] = (float)check::image8(xout, kChunk, b, c) * sc;
            qerr_n.see((double)check::image8(xout, kChunk, b, c), ref_n[(size_t)b * kH + c] / sc);
        }
    }
    report_parity("norm_quant mode=2 (D0+D1+post+pre) vs fp64", compare_vec(got_n.data(), ref_n.data(), ref_n.size()), 0.99985, 2e-2);
    check::report("norm_quant mode=2 INT8 grid error (ULP)", qerr_n, 0.502);

    check::Buf<float> gu(check::rng.normal((size_t)kChunk * 2 * kFTwin, 0.5f));
    check::Buf<u32> xin(quant_words<kH, kChunk>);
    check::Buf<u32> xft(quant_words<kFTwin, kChunk>);
    for (int b = 0; b < 16; ++b) x_scale_mut<kH, kChunk>(xin)[b] = 0.7f;
    lanes::run(16, 512, [&] {
        k_read128_swiglu_quant<kFTwin, kChunk, 16, true>(gu, xin, xft, 16);
    }, check::rng.u());
    std::vector<float> got_s((size_t)16 * kFTwin);
    std::vector<double> ref_s((size_t)16 * kFTwin);
    check::Worst qerr_s;
    for (int b = 0; b < 16; ++b) {
        const float sc = x_scale_ptr<kFTwin, kChunk>(xft)[b];
        for (int c = 0; c < kFTwin; ++c) {
            const double g = (double)gu[(size_t)b * 2 * kFTwin + c] * 0.7;
            const double u = (double)gu[(size_t)b * 2 * kFTwin + kFTwin + c] * 0.7;
            ref_s[(size_t)b * kFTwin + c] = (g / (1.0 + std::exp(-g))) * u;
            got_s[(size_t)b * kFTwin + c] = (float)check::image8(xft, kChunk, b, c) * sc;
            qerr_s.see((double)check::image8(xft, kChunk, b, c), ref_s[(size_t)b * kFTwin + c] / sc);
        }
    }
    report_parity("swiglu_quant F_TWIN vs fp64", compare_vec(got_s.data(), ref_s.data(), ref_s.size()), 0.9997, 3e-2);
    check::report("swiglu_quant F_TWIN INT8 grid error (ULP)", qerr_s, 0.502);
}

void test_rx6600_fence_and_stage_wait() {
    check::expect("gfx1032 coop WG clamp <= 28 (from 32)", coop_wg_limit(true, 32) == 28);
    check::expect("gfx1032 coop WG clamp <= 28 (from 64)", coop_wg_limit(true, 64) == 28);
    check::expect("gfx1031 coop WG unconstrained (64)", coop_wg_limit(false, 64) == 64);
    check::Buf<u32> flag(4), err(4);
    lanes::run(1, 32, [&] { k_read128_stage_signal(flag, 7u); });
    lanes::run(1, 32, [&] { k_read128_stage_wait(flag, 7u, err, 1000u); });
    check::expect("stage signal/wait ok when ready", flag[0] == 7u && err[0] == 0u);
    lanes::run(1, 32, [&] { k_read128_stage_wait(flag, 8u, err, 1000u); });
    check::expect("stage wait reports miss cleanly", err[0] == 1u);

    constexpr int WORDS = 16 * 256;
    check::Buf<float> wire_in(check::rng.normal(WORDS, 1.5f));
    wire_in[17] = 42.0f;
    wire_in[1023] = -38.5f;
    check::Buf<unsigned short> f16_buf(WORDS);
    check::Buf<float> f16_out(WORDS);
    check::Buf<u32> pos_in(kChunk), pos_out(kChunk);
    for (int i = 0; i < kChunk; ++i) pos_in[i] = (u32)(1000 + i);
    lanes::run((WORDS / 8 + 255) / 256, 256, [&] { k_read128_pack_f16(wire_in, f16_buf, WORDS); });
    lanes::run((WORDS / 8 + 255) / 256, 256, [&] { k_read128_unpack_f16_pos(f16_buf, f16_out, pos_in, pos_out, WORDS, kChunk); });
    bool f16_exact = std::memcmp(pos_in.p, pos_out.p, kChunk * sizeof(u32)) == 0;
    for (int i = 0; i < WORDS; ++i) {
        const float want = (float)(_Float16)wire_in[i];
        if (std::memcmp(&f16_out[i], &want, sizeof(float)) != 0) f16_exact = false;
    }
    check::expect("pack_f16/unpack_f16_pos dwordx4 + pos exact", f16_exact);

    check::Buf<u32> w12_codes(wire12b::code_words_for(WORDS));
    check::Buf<unsigned short> w12_scales(wire12b::scale_elems_for(WORDS));
    check::Buf<float> w12_out(WORDS);
    check::Buf<u32> pos_out2(kChunk);
    lanes::run((WORDS / 8 + 255) / 256, 256, [&] { k_read128_pack_w12b(wire_in, w12_codes, w12_scales, WORDS); });
    lanes::run((WORDS / 8 + 255) / 256, 256, [&] { k_read128_unpack_w12b_pos(w12_codes, w12_scales, w12_out, pos_in, pos_out2, WORDS, kChunk); });
    check::expect("unpack_w12b_pos copies pos vector exact", std::memcmp(pos_in.p, pos_out2.p, kChunk * sizeof(u32)) == 0);
    std::vector<double> wire_ref(WORDS);
    for (int i = 0; i < WORDS; ++i) wire_ref[(size_t)i] = (double)wire_in[i];
    report_parity("wire12b pack/unpack_pos group32 ceil-BF16 vs fp64", compare_vec(w12_out, wire_ref.data(), WORDS), 0.99999, 3e-3);
}

}

void test_b128_vs_rdna2_attn_b16() {
    using S16 = AttnShape<kQHHalf, kKVHHalf, kHD, 8, Keys::I8, Feed::Scalar>;
    constexpr int POOL_PAGES = 8;
    constexpr int START_POS = 128;
    check::Buf<u32> K(S16::key_words(POOL_PAGES));
    check::Buf<u32> V(S16::value_words(POOL_PAGES));
    check::Buf<float> meta(S16::meta_words(POOL_PAGES));
    check::Buf<u64> inc(kHD / 2);
    rope_table(inc, kHD, 500000.0);
    check::Buf<u32> pt(POOL_PAGES);
    for (int i = 0; i < POOL_PAGES; ++i) pt[i] = (u32)i;
    for (int p = 0; p < START_POS; p += kChunk) {
        check::Buf<float> raw(check::rng.normal((size_t)kChunk * kAHalf, 0.35f));
        check::Buf<float> xs((size_t)kChunk);
        check::Buf<u32> pos((size_t)kChunk);
        check::Buf<u32> Q((size_t)kChunk * kQHHalf * 32);
        check::Buf<float> qf((size_t)kChunk * kQHHalf);
        for (int b = 0; b < kChunk; ++b) {
            xs[b] = 1.0f;
            pos[b] = (u32)(p + b);
        }
        lanes::run((kChunk * (kQHHalf + 2) + 7) / 8, 256, [&] {
            k_read128_attn_prep<kChunk, false>(raw, xs, inc, pos, pt, Q, K, V, qf, meta, kChunk, kRingDefault, POOL_PAGES);
        }, check::rng.u());
    }
    check::Buf<float> raw(check::rng.normal((size_t)kChunk * kAHalf, 0.35f));
    check::Buf<float> xs((size_t)kChunk);
    check::Buf<u32> pos((size_t)kChunk);
    check::Buf<u32> Q((size_t)kChunk * kQHHalf * 32);
    check::Buf<float> qf((size_t)kChunk * kQHHalf);
    for (int b = 0; b < kChunk; ++b) {
        xs[b] = 1.0f;
        pos[b] = (u32)(START_POS + b);
    }
    lanes::run((kChunk * (kQHHalf + 2) + 7) / 8, 256, [&] {
        k_read128_attn_prep<kChunk, false>(raw, xs, inc, pos, pt, Q, K, V, qf, meta, kChunk, kRingDefault, POOL_PAGES);
    }, check::rng.u());
    constexpr int SPLITS = 2;
    check::Buf<float> part128((size_t)SPLITS * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr128((size_t)SPLITS * kChunk * kQHHalf);
    for (int sp = 0; sp < SPLITS; ++sp) {
        lanes::run(kChunk / 8 * 2, 256, [&] {
            blockIdx.y = (u32)sp;
            gridDim.y = (u32)SPLITS;
            k_read128_flash_i8<kChunk, 8, 8, false>(K, V, Q, meta, qf, pt, pos, part128, zr128, 16, kRingDefault, kWin, POOL_PAGES, SPLITS);
        }, check::rng.u());
    }

    std::vector<PageRef> refs;
    constexpr int LISTS = 16 / S16::RT;
    check::Buf<u32> list((size_t)LISTS + 1);
    check::Buf<u32> anc(16);
    check::Buf<int> lo(16), hi(16);
    for (int b = 0; b < 16; ++b) {
        lo[b] = 0;
        hi[b] = START_POS + b;
        anc[b] = (1u << (b + 1)) - 1u;
    }
    for (int rg = 0; rg < LISTS; ++rg) {
        list[rg] = (u32)refs.size();
        const u32 rows = ((1u << S16::RT) - 1u) << (rg * S16::RT);
        refs.push_back({0u, 0, rows, 64u});
        refs.push_back({1u, 64, rows, 64u});
        refs.push_back({2u, 0, rows, 16u | kOwnPage});
    }
    list[LISTS] = (u32)refs.size();
    check::Buf<PageRef> rb(refs);
    check::Buf<u32> bb(4);
    check::Buf<float> part16((size_t)16 * kQHHalf * kHD);
    check::Buf<float2> zr16((size_t)16 * kQHHalf);
    lanes::run(S16::jobs(16, 1), S16::WV * 32, [&] {
        k_attn<S16, 16, false>(K, V, Q, meta, qf, rb, bb, list, anc, lo, hi, part16, zr16, 8, 1, 0.f);
    }, check::rng.u());

    std::vector<float> o128((size_t)16 * kQHHalf * kHD);
    std::vector<float> o16((size_t)16 * kQHHalf * kHD);
    for (int b = 0; b < 16; ++b) {
        for (int h = 0; h < kQHHalf; ++h) {
            double top = -1e300;
            for (int sp = 0; sp < SPLITS; ++sp) {
                const size_t at = ((size_t)sp * kChunk + b) * kQHHalf + h;
                if (zr128[at].x > 0.f) top = std::max(top, (double)zr128[at].y);
            }
            double z = 0.0;
            std::vector<double> acc(kHD, 0.0);
            for (int sp = 0; sp < SPLITS; ++sp) {
                const size_t at = ((size_t)sp * kChunk + b) * kQHHalf + h;
                if (zr128[at].x <= 0.f) continue;
                const double s = std::exp2((double)zr128[at].y - top);
                z += s * (double)zr128[at].x;
                for (int d = 0; d < kHD; ++d) acc[(size_t)d] += s * (double)part128[at * kHD + d];
            }
            const size_t at16 = (size_t)b * kQHHalf + h;
            const double z16 = (double)zr16[at16].x;
            for (int d = 0; d < kHD; ++d) {
                o128[at16 * kHD + d] = z > 0.0 ? (float)(acc[(size_t)d] / z) : 0.f;
                o16[at16 * kHD + d] = z16 > 0.0 ? (float)((double)part16[at16 * kHD + d] / z16) : 0.f;
            }
        }
    }
    report_parity("flash_i8 B=128 vs rdna2_attn k_attn B=16", compare_f32(o128.data(), o16.data(), o16.size()), 0.99995, 1.5e-2);
}

bool plan_digits(const check::Buf<u32>& plain, const check::Buf<u32>& plan, int width) {
    const size_t digits = (size_t)width * kChunk / 8;
    const size_t planes[3] = {0, (size_t)(x_i4_hi_rt(plain.p, width / 32, kChunk) - plain.p), (size_t)(x_i4_c2_rt(plain.p, width / 32, kChunk) - plain.p)};
    std::vector<char> seen(plain.n);
    for (const size_t plane : planes)
        for (int g = 0; g < width / 256; ++g)
            for (int b = 0; b < kChunk; ++b)
                for (int s = 0; s < 32; ++s) {
                    const size_t i = plane + digit_index<kChunk, false>(g, b, s), j = plane + digit_index<kChunk, true>(g, b, s);
                    if (i >= plane + digits || j >= plane + digits || i >= plain.n || seen[j] || plain.p[i] != plan.p[j]) return false;
                    seen[j] = 1;
                }
    for (size_t i = 0; i < plain.n; ++i)
        if (!seen[i] && plain.p[i] != plan.p[i]) return false;
    return true;
}

void test_i4_quant_and_hetero_tail64_exact() {
    constexpr int N_VALID = 61;
    constexpr int ROWS_TAIL = 192;
    constexpr int ROWS_D = 128;
    check::Buf<u32> dummy_x(quant_i4_words<kH, kChunk>);
    check::expect("quant_i4_words GS/XS offsets match quant_words",
                  x_sums_ptr<kH, kChunk>(dummy_x) == x_i4_sums_ptr<kH, kChunk>(dummy_x) &&
                  x_scale_ptr<kH, kChunk>(dummy_x) == x_i4_scale_ptr<kH, kChunk>(dummy_x));

    const auto make_mat = [](int rows, int cols, check::Buf<uint4>& W, check::Buf<SO>& so) {
        const int G = cols / 256;
        std::vector<int> q4((size_t)rows * cols);
        std::vector<float> sc((size_t)rows * G), of((size_t)rows * G);
        for (size_t i = 0; i < q4.size(); ++i) q4[i] = check::rng.below(16);
        for (int i = 0; i < rows * G; ++i) {
            sc[(size_t)i] = 0.01f * (1.0f + 0.5f * check::rng.n());
            of[(size_t)i] = -7.5f + 0.5f * check::rng.n();
        }
        pack_row_int4(W, so, rows, cols, q4, sc, of);
    };

    check::Buf<float> res0(check::rng.normal((size_t)kChunk * kH, 0.6f));
    for (int b = 0; b < N_VALID; ++b) res0[(size_t)b * kH + (b * 13) % kH] = (b & 1) ? 14.5f : -14.5f;
    check::Buf<float> res_i8(std::vector<float>(res0.p, res0.p + res0.n));
    check::Buf<float> res_i4(std::vector<float>(res0.p, res0.p + res0.n));
    check::Buf<float> p0(check::rng.normal((size_t)kChunk * kH, 0.4f));
    check::Buf<float> p1(check::rng.normal((size_t)kChunk * kH, 0.4f));
    check::Buf<float> xs((size_t)kChunk);
    for (int b = 0; b < kChunk; ++b) xs[b] = 0.85f + 0.01f * (float)(b & 7);
    check::Buf<float> post(check::rng.normal(kH, 0.3f));
    check::Buf<float> pre(check::rng.normal(kH, 0.3f));
    for (int i = 0; i < kH; ++i) {
        post[i] += 1.0f;
        pre[i] += 1.0f;
    }
    check::Buf<u32> xa_i8(quant_words<kH, kChunk>);
    check::Buf<u32> xa_i4(quant_i4_words<kH, kChunk>);
    check::Buf<u32> xa_plan(xa_i4.n);
    check::Buf<float> res_plan(std::vector<float>(res0.p, res0.p + res0.n));
    lanes::run(kChunk, 256, [&] {
        k_read128_norm_quant<kH, kChunk, 8, 2, true, true, true>(res_plan, p0, xs, p1, xs, post, pre, xa_plan, N_VALID, 1e-8f, 1e-5f);
    }, check::rng.u());
    lanes::run(kChunk, 256, [&] {
        k_read128_norm_quant<kH, kChunk, 8, 2, true, false>(res_i8, p0, xs, p1, xs, post, pre, xa_i8, N_VALID, 1e-8f, 1e-5f);
    }, check::rng.u());
    lanes::run(kChunk, 256, [&] {
        k_read128_norm_quant<kH, kChunk, 8, 2, true, true>(res_i4, p0, xs, p1, xs, post, pre, xa_i4, N_VALID, 1e-8f, 1e-5f);
    }, check::rng.u());

    check::expect("plan norm digits and padding", plan_digits(xa_i4, xa_plan, kH) && std::memcmp(res_i4.p, res_plan.p, res_plan.n * sizeof(float)) == 0);
    check::Buf<uint4> W_tail((size_t)ROWS_TAIL * kH / 32);
    check::Buf<SO> so_tail((size_t)ROWS_TAIL * (kH / 256));
    make_mat(ROWS_TAIL, kH, W_tail, so_tail);
    check::Buf<float> out_tail_i8((size_t)kChunk * ROWS_TAIL);
    check::Buf<float> out_tail_i4((size_t)kChunk * ROWS_TAIL);
    lanes::run(read128_gemm_grid(ROWS_TAIL, kChunk, 1, 2, 16, 8), 256, [&] {
        k_read128_gemm<2, 16, 8, 4, kChunk>(W_tail, so_tail, xa_i8, x_sums_ptr<kH, kChunk>(xa_i8), out_tail_i8, ROWS_TAIL / 32, kH / 32, 1);
    }, check::rng.u());
    lanes::run(gemm_i4_grid(ROWS_TAIL, kChunk, 1), kGemmI4Threads, [&] {
        k_gemm_i4_u4<kChunk>(W_tail, so_tail, xa_i4, out_tail_i4, ROWS_TAIL / 32, kH / 32, 1);
    }, check::rng.u());
    check::expect("norm_quant<I4=true> + tail64 (192x6656, n_valid=61) bit-exact",
                  std::memcmp(res_i8.p, res_i4.p, (size_t)N_VALID * kH * sizeof(float)) == 0 &&
                  std::memcmp(x_scale_ptr<kH, kChunk>(xa_i8), x_scale_ptr<kH, kChunk>(xa_i4), kChunk * sizeof(float)) == 0 &&
                  std::memcmp(out_tail_i8.p, out_tail_i4.p, (size_t)kChunk * ROWS_TAIL * sizeof(float)) == 0);

    check::Buf<float> gu0(check::rng.normal((size_t)kChunk * 2 * kFHub, 0.7f));
    check::Buf<float> gu1(check::rng.normal((size_t)kChunk * 2 * kFTwin, 0.7f));
    check::Buf<u32> xd0_i8(quant_words<kFHub, kChunk>), xd1_i8(quant_words<kFTwin, kChunk>);
    check::Buf<u32> xd0_i4(quant_i4_words<kFHub, kChunk>), xd1_i4(quant_i4_words<kFTwin, kChunk>);
    lanes::run(kChunk, 512, [&] {
        k_read128_swiglu_quant<kFHub, kChunk, 16, true, false>(gu0, xa_i8, xd0_i8, N_VALID);
    }, check::rng.u());
    lanes::run(kChunk, 512, [&] {
        k_read128_swiglu_quant<kFTwin, kChunk, 16, true, false>(gu1, xa_i8, xd1_i8, N_VALID);
    }, check::rng.u());
    for (int hy = 0; hy < 2; ++hy) {
        lanes::run(kChunk, 512, [&] {
            blockIdx.y = (u32)hy;
            gridDim.y = 2u;
            k_read128_swiglu_quant_pair<kFHub, kFTwin, kChunk, 16, true, true>(gu0, xd0_i4, gu1, xd1_i4, xa_i4, N_VALID);
        }, check::rng.u());
    }
    blockIdx.y = 0u;
    gridDim.y = 1u;
    check::Buf<uint4> W_d0((size_t)ROWS_D * kFHub / 32), W_d1((size_t)ROWS_D * kFTwin / 32);
    check::Buf<SO> so_d0((size_t)ROWS_D * (kFHub / 256)), so_d1((size_t)ROWS_D * (kFTwin / 256));
    make_mat(ROWS_D, kFHub, W_d0, so_d0);
    make_mat(ROWS_D, kFTwin, W_d1, so_d1);
    check::Buf<float> od0_i8((size_t)kChunk * ROWS_D), od1_i8((size_t)kChunk * ROWS_D);
    check::Buf<float> od0_i4((size_t)kChunk * ROWS_D), od1_i4((size_t)kChunk * ROWS_D);
    lanes::run(read128_gemm_grid(ROWS_D, kChunk, 1, 2, 16, 8), 256, [&] {
        k_read128_gemm<2, 16, 8, 4, kChunk>(W_d0, so_d0, xd0_i8, x_sums_ptr<kFHub, kChunk>(xd0_i8), od0_i8, ROWS_D / 32, kFHub / 32, 1);
    }, check::rng.u());
    lanes::run(read128_gemm_grid(ROWS_D, kChunk, 1, 2, 16, 8), 256, [&] {
        k_read128_gemm<2, 16, 8, 4, kChunk>(W_d1, so_d1, xd1_i8, x_sums_ptr<kFTwin, kChunk>(xd1_i8), od1_i8, ROWS_D / 32, kFTwin / 32, 1);
    }, check::rng.u());
    const int gd0 = gemm_i4_grid(ROWS_D, kChunk, 1);
    const int gd1 = gemm_i4_grid(ROWS_D, kChunk, 1);
    lanes::run(gd0 + gd1, kGemmI4Threads, [&] {
        k_gemm_i4_u4_hetero_pair<kChunk>(
            W_d0, so_d0, xd0_i4, od0_i4, ROWS_D / 32, kFHub / 32, gd0,
            W_d1, so_d1, xd1_i4, od1_i4, ROWS_D / 32, kFTwin / 32, 1);
    }, check::rng.u());
    check::expect("swiglu_quant_pair<I4> + hetero_pair (d0+d1, n_valid=61) bit-exact",
                  std::memcmp(od0_i8.p, od0_i4.p, (size_t)kChunk * ROWS_D * sizeof(float)) == 0 &&
                  std::memcmp(od1_i8.p, od1_i4.p, (size_t)kChunk * ROWS_D * sizeof(float)) == 0);

    constexpr int SPLITS = 2;
    check::Buf<float> part0((size_t)SPLITS * kChunk * kQHHalf * kHD);
    check::Buf<float> part1((size_t)SPLITS * kChunk * kQHHalf * kHD);
    check::Buf<float2> zr0((size_t)SPLITS * kChunk * kQHHalf);
    check::Buf<float2> zr1((size_t)SPLITS * kChunk * kQHHalf);
    check::Buf<float> raw0(check::rng.normal((size_t)kChunk * kAHalf, 0.5f));
    check::Buf<float> raw1(check::rng.normal((size_t)kChunk * kAHalf, 0.5f));
    for (size_t i = 0; i < (size_t)SPLITS * kChunk * kQHHalf; ++i) {
        zr0[i] = make_float2(10.f + (float)(i % 7), -1.0f + 0.2f * (float)(i % 5));
        zr1[i] = make_float2(12.f + (float)(i % 5), -0.5f + 0.1f * (float)(i % 9));
    }
    for (size_t i = 0; i < part0.n; ++i) {
        part0[i] = 0.3f * check::rng.n();
        part1[i] = 0.3f * check::rng.n();
    }
    check::Buf<u32> xo_i8(quant_words<kOIn, kChunk>);
    check::Buf<u32> xo_i4(quant_i4_words<kOIn, kChunk>);
    lanes::run(kChunk, 256, [&] {
        k_read128_attn_fin_pair<kChunk, 8, true, false>(part0, zr0, raw0, part1, zr1, raw1, xs, xo_i8, SPLITS, N_VALID);
    }, check::rng.u());
    lanes::run(kChunk, 256, [&] {
        k_read128_attn_fin_pair<kChunk, 8, true, true>(part0, zr0, raw0, part1, zr1, raw1, xs, xo_i4, SPLITS, N_VALID);
    }, check::rng.u());
    check::Buf<u32> xo_plan(xo_i4.n);
    lanes::run(kChunk, 256, [&] {
        k_read128_attn_fin_pair<kChunk, 8, true, true, true>(part0, zr0, raw0, part1, zr1, raw1, xs, xo_plan, SPLITS, N_VALID);
    }, check::rng.u());
    check::expect("plan attention digits and padding", plan_digits(xo_i4, xo_plan, kOIn));
    check::Buf<uint4> W_o((size_t)ROWS_D * kOIn / 32);
    check::Buf<SO> so_o((size_t)ROWS_D * (kOIn / 256));
    make_mat(ROWS_D, kOIn, W_o, so_o);
    check::Buf<float> oo_i8((size_t)kChunk * ROWS_D), oo_i4((size_t)kChunk * ROWS_D);
    lanes::run(read128_gemm_grid(ROWS_D, kChunk, 1, 2, 16, 8), 256, [&] {
        k_read128_gemm<2, 16, 8, 4, kChunk>(W_o, so_o, xo_i8, x_sums_ptr<kOIn, kChunk>(xo_i8), oo_i8, ROWS_D / 32, kOIn / 32, 1);
    }, check::rng.u());
    lanes::run(gemm_i4_grid(ROWS_D, kChunk, 1), kGemmI4Threads, [&] {
        k_gemm_i4_u4<kChunk>(W_o, so_o, xo_i4, oo_i4, ROWS_D / 32, kOIn / 32, 1);
    }, check::rng.u());
    check::expect("attn_fin_pair<I4=true> + k_gemm_i4_u4 (n_valid=61) bit-exact",
                  std::memcmp(oo_i8.p, oo_i4.p, (size_t)kChunk * ROWS_D * sizeof(float)) == 0);
}

void test_centres() {
    constexpr int N = 9;
    const float least = 2.5f;
    const auto close = [&](const u32* x, int wide, const float* scales, const auto& value, const float* mid) {
        for (int b = 0; b < N; ++b) {
            double peak = 0.0;
            for (int c = 0; c < wide; ++c) peak = std::max(peak, std::fabs(value(b, c) - (double)mid[c]));
            const double step = scales[b];
            if (std::fabs(step * 127.0 / std::max(peak, (double)least) - 1.0) > 2e-3) return false;
            for (int c = 0; c < wide; ++c)
                if (std::fabs((double)check::image8(x, kChunk, b, c) * step + (double)mid[c] - value(b, c)) > 0.52 * step) return false;
        }
        return true;
    };
    check::Buf<float> res(check::rng.normal((size_t)kChunk * kH, 0.5f));
    check::Buf<float> part(check::rng.normal((size_t)kChunk * kH, 0.4f));
    check::Buf<float> ones(std::vector<float>((size_t)kChunk, 1.0f)), pre(check::rng.normal(kH, 0.1f)), mid(check::rng.normal(kH, 0.2f));
    for (int c = 0; c < kH; ++c) pre[c] += 1.0f;
    mid[77] = 40.0f;
    for (int b = 0; b < kChunk; ++b) res[(size_t)b * kH + 77] = 20.0f;
    std::vector<double> inv(N);
    for (int b = 0; b < N; ++b) {
        double sum = 0.0;
        for (int c = 0; c < kH; ++c) sum += (double)res[(size_t)b * kH + c] * res[(size_t)b * kH + c];
        inv[b] = 1.0 / std::sqrt(sum / kH + 1e-5);
    }
    check::Buf<u32> x(quant_words<kH, kChunk>);
    lanes::run(kChunk, 256, [&] { k_read128_norm_quant<kH, kChunk, 8, 0, true, false>(res, part, ones, part, ones, pre, pre, x, N, 1e-8f, 1e-5f, mid, least); }, check::rng.u());
    check::expect("norm_quant about its centres: every value within half a step, the step no finer than asked",
                  close(x, kH, x_scale_ptr<kH, kChunk>(x), [&](int b, int c) { return (double)res[(size_t)b * kH + c] * pre[c] * inv[b]; }, mid));

    check::Buf<float> g0(check::rng.normal((size_t)kChunk * kFHub, 0.7f)), g1(check::rng.normal((size_t)kChunk * kFTwin, 0.7f)), middle(check::rng.normal(kFHub + kFTwin, 0.3f));
    check::Buf<u32> x0(quant_words<kFHub, kChunk>), x1(quant_words<kFTwin, kChunk>);
    for (int hy = 0; hy < 2; ++hy)
        lanes::run(kChunk, 512, [&] {
            blockIdx.y = (u32)hy;
            gridDim.y = 2u;
            k_read128_ready_quant_pair<kFHub, kFTwin, kChunk, 16, true, false>(g0, x0, g1, x1, middle, least, N);
        }, check::rng.u());
    blockIdx.y = 0u;
    gridDim.y = 1u;
    constexpr int kept = 16896, spare = 3072;
    check::Buf<u32> d0(quant_i4_words<kept, kChunk>), d1(quant_i4_words<spare, kChunk>), plan0(d0.n), plan1(d1.n);
    check::Buf<float> both(check::rng.normal((size_t)kChunk * (kept + spare), 0.7f));
    for (int half = 0; half < 2; ++half)
        lanes::run(kChunk, 512, [&] {
            blockIdx.y = (u32)half;
            gridDim.y = 2u;
            k_read128_ready_quant_pair<kept, spare, kChunk, 16, true, true>(both, d0, both.p + kChunk * kept, d1, middle, least, 125);
            k_read128_ready_quant_pair<kept, spare, kChunk, 16, true, true, true>(both, plan0, both.p + kChunk * kept, plan1, middle, least, 125);
        }, check::rng.u());
    blockIdx.y = 0u;
    gridDim.y = 1u;
    check::expect("plan down digits, both parts and padding", plan_digits(d0, plan0, kept) && plan_digits(d1, plan1, spare));
    check::expect("ready_quant_pair about its centres",
                  close(x0, kFHub, x_scale_ptr<kFHub, kChunk>(x0), [&](int b, int c) { return (double)g0[(size_t)b * kFHub + c]; }, middle.p) &&
                  close(x1, kFTwin, x_scale_ptr<kFTwin, kChunk>(x1), [&](int b, int c) { return (double)g1[(size_t)b * kFTwin + c]; }, middle.p + kFHub));
}

int main() {
    test_gemm_parity();
    test_attention_case("attn sliding p0=0 n=32 splits=1 vs fp64-i8", true, 0, 32, 1, 36, kRingDefault, false);
    test_attention_case("attn sliding wrap p0=2144 n=64 splits=4", true, 2144, 64, 4, 36, kRingDefault, false);
    test_attention_case("attn global paged p0=192 n=32 splits=4 shuf", false, 192, 32, 4, 16, kRingDefault, true);
    test_b128_vs_rdna2_attn_b16();
    test_global_64k_paged_indexing();
    test_attn_fin_and_norms();
    test_rx6600_fence_and_stage_wait();
    test_i4_quant_and_hetero_tail64_exact();
    test_centres();
    std::printf("GLIMMER_READ128_CHECK bad=%d\n", check::bad);
    return check::bad ? 1 : 0;
}
