#include "qwen4_kernels.cuh"
#include "../../relay.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using namespace forge::qwen4;
using forge::u32;
using forge::u64;

static constexpr u32 HEAD_HUB = 124160;
static constexpr u32 HEAD_TWIN = V_ALL - HEAD_HUB;
static constexpr int SLICE = 512;

static std::vector<uint8_t> read_tail(const char* path, size_t nbytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::printf("cannot open %s\n", path);
        std::_Exit(2);
    }
    const std::streamoff sz = f.tellg();
    if (sz < (std::streamoff) nbytes) {
        std::printf("file %s too short\n", path);
        std::_Exit(2);
    }
    f.seekg(sz - (std::streamoff) nbytes);
    std::vector<uint8_t> buf(nbytes);
    if (!f.read((char*) buf.data(), (std::streamsize) nbytes)) {
        std::printf("read failed on %s\n", path);
        std::_Exit(2);
    }
    return buf;
}

struct HostPort {
    std::vector<forge::relay::Cell>* cells;
    const u32* from;
    u32* to;
    bool dead(u32) const { return false; }
    bool halted(u32) const { return false; }
    void halt(u32) const {}
    void fail(u32, u32, u32, u32) const { std::_Exit(4); }
    u64 now() const { return 0; }
    void nap() const {}
    forge::relay::Cell load(u32 c) const { return (*cells)[c]; }
    void store(u32 c, forge::relay::Cell v) const { (*cells)[c] = v; }
    u32 word(u32 i) const { return from[i]; }
    void land(u32 i, u32 v) const { to[i] = v; }
};

static bool check_exact_f32_bf16_norm(Launch& run) {
    const int rows = 16;
    std::vector<float> wf((size_t) rows * H), xf((size_t) B * H), of((size_t) B * rows), rf((size_t) B * rows);
    std::vector<unsigned short> wb((size_t) rows * H);
    std::vector<float> ob((size_t) B * rows), rb((size_t) B * rows);
    std::vector<float> rv((size_t) B * HC_DIM), gv((size_t) HC_DIM), on((size_t) B * HC_DIM), rn((size_t) B * HC_DIM);
    u64 rng = 0x9e3779b97f4a7c15ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((int) (rng >> 40) - (1 << 23)) * (1.0f / (float) (1 << 22));
    };
    for (float& v : wf) v = next_f();
    for (float& v : xf) v = next_f();
    for (unsigned short& v : wb) v = (unsigned short) (__builtin_bit_cast(u32, next_f()) >> 16);
    for (float& v : rv) v = next_f();
    for (float& v : gv) v = next_f();
    run((rows + 7) / 8, 256, k_proj_f32<H, B>, wf.data(), xf.data(), of.data(), rows);
    run((rows + 7) / 8, 256, k_proj_bf16<H, B>, wb.data(), xf.data(), ob.data(), rows);
    run(B * HC, 256, k_hc_norm<H, HC, B>, rv.data(), gv.data(), on.data(), RMS_EPS);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < B; ++b) {
            float af[32] = {}, ab[32] = {};
            for (int lane = 0; lane < 32; ++lane)
                for (int c = lane; c < H; c += 32) {
                    af[lane] = std::fmaf(wf[(size_t) r * H + c], xf[(size_t) b * H + c], af[lane]);
                    ab[lane] = std::fmaf(bf16_to_f32((u32) wb[(size_t) r * H + c]), xf[(size_t) b * H + c], ab[lane]);
                }
            for (int step = 1; step <= 16; step <<= 1) {
                float nf[32], nb[32];
                for (int lane = 0; lane < 32; ++lane) {
                    nf[lane] = af[lane] + af[lane ^ step];
                    nb[lane] = ab[lane] + ab[lane ^ step];
                }
                for (int lane = 0; lane < 32; ++lane) {
                    af[lane] = nf[lane];
                    ab[lane] = nb[lane];
                }
            }
            rf[(size_t) b * rows + r] = af[0];
            rb[(size_t) b * rows + r] = ab[0];
        }
    }
    for (int b = 0; b < B; ++b)
        for (int c = 0; c < HC; ++c) {
            const size_t base = ((size_t) b * HC + c) * H;
            float part[256] = {};
            for (int t = 0; t < 256; ++t)
                for (int d = t; d < H; d += 256) part[t] = std::fmaf(rv[base + d], rv[base + d], part[t]);
            float ws[8] = {};
            for (int w = 0; w < 8; ++w) {
                for (int step = 1; step <= 16; step <<= 1) {
                    float np[32];
                    for (int lane = 0; lane < 32; ++lane) np[lane] = part[w * 32 + lane] + part[w * 32 + (lane ^ step)];
                    for (int lane = 0; lane < 32; ++lane) part[w * 32 + lane] = np[lane];
                }
                ws[w] = part[w * 32];
            }
            float sum = ws[0];
            for (int w = 1; w < 8; ++w) sum += ws[w];
            const float inv = rsqn(std::fmaf(sum, 1.f / (float) H, RMS_EPS));
            for (int d = 0; d < H; ++d) rn[base + d] = (rv[base + d] * inv) * gv[(size_t) c * H + d];
        }
    const bool ok_f = std::memcmp(of.data(), rf.data(), of.size() * sizeof(float)) == 0;
    const bool ok_b = std::memcmp(ob.data(), rb.data(), ob.size() * sizeof(float)) == 0;
    const bool ok_n = std::memcmp(on.data(), rn.data(), on.size() * sizeof(float)) == 0;
    if (!ok_f || !ok_b || !ok_n) {
        std::printf("bit-exact order check failed: f32=%d bf16=%d hc_norm=%d\n", (int) ok_f, (int) ok_b, (int) ok_n);
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) return 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    const size_t n_norm = HC_DIM * sizeof(float);
    const size_t n_down = (size_t) HC_LR * (HC_DIM / 32) * 34;
    const size_t n_up = (size_t) HC_DIM * (HC_LR / 32) * 34;
    const size_t row_q6 = (size_t) (H / 256) * 210;
    const size_t n_head_hub = (size_t) HEAD_HUB * row_q6;
    const size_t n_head_twin = (size_t) HEAD_TWIN * row_q6;

    std::vector<uint8_t> hub_tail = read_tail(argv[1], n_norm + n_down + n_up + n_head_hub);
    std::vector<uint8_t> twin_tail = read_tail(argv[2], n_head_twin);

    const float* norm_w = (const float*) hub_tail.data();
    const uint8_t* down_w = hub_tail.data() + n_norm;
    const uint8_t* up_w = down_w + n_down;
    const uint8_t* hub_head = up_w + n_up;
    const uint8_t* twin_head = twin_tail.data();

    std::vector<float> res((size_t) B * HC_DIM);
    std::ifstream fin(argv[3], std::ios::binary);
    if (!fin.read((char*) res.data(), res.size() * sizeof(float))) return 2;

    std::vector<float> xn((size_t) B * HC_DIM), lo((size_t) B * HC_LR), gate((size_t) B * HC_DIM), mixed((size_t) B * H);
    std::vector<u32> hc_qx(HC_DIM / 4 * B), hc_fx(HC_DIM / 4 * B), lo_qx(HC_LR / 4 * B), lo_fx(HC_LR / 4 * B);
    std::vector<float> hc_qs(HC_DIM / 256 * B), hc_fs(HC_DIM / 32 * B), hc_sc(B);
    std::vector<float> lo_qs(HC_LR / 256 * B), lo_fs(HC_LR / 32 * B), lo_sc(B);
    std::vector<u32> h_qx(H / 4 * B), h_fx(H / 4 * B), th_fx(H / 4 * B);
    std::vector<float> h_qs(H / 256 * B), h_fs(H / 32 * B), h_sc(B), th_sc(B);
    std::vector<u32> wire_tx(HEAD_WIRE_WORDS), wire_rx(HEAD_WIRE_WORDS);

    Launch run;
    if (!check_exact_f32_bf16_norm(run)) {
        std::fflush(stdout);
        return 7;
    }
    run(B * HC, 256, k_hc_norm<H, HC, B>, res.data(), norm_w, xn.data(), RMS_EPS);
    run(B, 256, k_quant_rows<HC_DIM, B, 8>, xn.data(), hc_qx.data(), hc_qs.data(), hc_sc.data());
    run(flat_jobs<HC_DIM, B>(), 32, flatten<HC_DIM, B>, hc_qx.data(), hc_fx.data(), hc_fs.data());
    run((HC_LR + 7) / 8, 256, k_proj_q8<HC_DIM, B>, down_w, hc_fx.data(), hc_sc.data(), lo.data(), HC_LR);
    run(B, HC_LR, k_hc_down_silu<HC_LR, HC, B>, lo.data());
    run(B, 32, k_quant_rows<HC_LR, B, 1>, lo.data(), lo_qx.data(), lo_qs.data(), lo_sc.data());
    run(flat_jobs<HC_LR, B>(), 32, flatten<HC_LR, B>, lo_qx.data(), lo_fx.data(), lo_fs.data());
    run((HC_DIM + 7) / 8, 256, k_proj_q8<HC_LR, B>, up_w, lo_fx.data(), lo_sc.data(), gate.data(), HC_DIM);
    run(B, 256, k_hc_gate_mean<H, HC, B>, xn.data(), gate.data(), mixed.data());
    run(B, 256, k_quant_rows<H, B, 8>, mixed.data(), h_qx.data(), h_qs.data(), h_sc.data());
    run(flat_jobs<H, B>(), 32, flatten<H, B>, h_qx.data(), h_fx.data(), h_fs.data());
    run(1, 256, k_pack_head_wire, h_fx.data(), h_sc.data(), wire_tx.data());

    std::vector<forge::relay::Cell> cells(forge::relay::cells_of(HEAD_WIRE_WORDS));
    forge::relay::Handoff hd{1, 1, LAYERS, HEAD_WIRE_WORDS, 1000000u, 1000000u};
    HostPort gp{&cells, wire_tx.data(), nullptr};
    HostPort tp{&cells, nullptr, wire_rx.data()};
    if (forge::relay::give(gp, hd, 0, (u32) cells.size(), 1) != forge::relay::kFine) return 4;
    if (forge::relay::take(tp, hd, 0, (u32) cells.size(), 1) != forge::relay::kFine) return 4;
    run(1, 256, k_unpack_head_wire, wire_rx.data(), th_fx.data(), th_sc.data());

    if (std::memcmp(h_fx.data(), th_fx.data(), h_fx.size() * sizeof(u32)) != 0 ||
        std::memcmp(h_sc.data(), th_sc.data(), h_sc.size() * sizeof(float)) != 0) {
        std::printf("head wire mismatch\n");
        return 5;
    }

    std::vector<float> hub_slice((size_t) B * SLICE), twin_slice((size_t) B * SLICE);
    run((SLICE + 7) / 8, 256, k_proj_q6k<H, B>, hub_head, h_fx.data(), h_sc.data(), hub_slice.data(), SLICE);
    run((SLICE + 7) / 8, 256, k_proj_q6k<H, B>, twin_head, th_fx.data(), th_sc.data(), twin_slice.data(), SLICE);

    // Exercise full-vocab k_scatter_logits for both halves (exact kernel launch shapes)
    std::vector<float> part_h((size_t) B * HEAD_HUB), part_t((size_t) B * HEAD_TWIN), full_v((size_t) B * V_ALL, -999.f);
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < SLICE; ++r) {
            part_h[(size_t) b * HEAD_HUB + r] = hub_slice[(size_t) b * SLICE + r];
            part_t[(size_t) b * HEAD_TWIN + r] = twin_slice[(size_t) b * SLICE + r];
        }
        part_h[(size_t) b * HEAD_HUB + HEAD_HUB - 1] = 100.f + (float) b;
        part_t[(size_t) b * HEAD_TWIN + HEAD_TWIN - 1] = 200.f + (float) b;
    }
    run((B * HEAD_HUB + 255) / 256, 256, k_scatter_logits<HEAD_HUB>, part_h.data(), 0, V_ALL, full_v.data());
    run((B * HEAD_TWIN + 255) / 256, 256, k_scatter_logits<HEAD_TWIN>, part_t.data(), (int) HEAD_HUB, V_ALL, full_v.data());
    for (int b = 0; b < B; ++b) {
        if (full_v[(size_t) b * V_ALL + HEAD_HUB - 1] != 100.f + (float) b ||
            full_v[(size_t) b * V_ALL + V_ALL - 1] != 200.f + (float) b) {
            std::printf("scatter boundary check failed\n");
            return 6;
        }
    }

    std::ofstream fout(argv[4], std::ios::binary);
    fout.write((const char*) mixed.data(), mixed.size() * sizeof(float));
    fout.write((const char*) hub_slice.data(), hub_slice.size() * sizeof(float));
    fout.write((const char*) twin_slice.data(), twin_slice.size() * sizeof(float));
    fout.close();
    std::printf("TEST_HEAD_LANES OK (wire exact match, scatter boundaries OK, f32/bf16/hc_norm bit-exact)\n");
    std::fflush(stdout);
    return 0;
}
