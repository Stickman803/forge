#include <hip/hip_runtime.h>
#include "plan_inkling_2_mini.gen.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace P = forge::gen::plan_inkling_2_mini;

#ifndef FORGE_LANES
void stage4_host_reference(
    const P::PhysLayerWeights* phys_tab,
    int visit,
    forge::u32 epoch,
    const float* x,
    float* h_exp,
    float* partial,
    float* kv_base,
    forge::u32 slot_elems,
    forge::u32 token_pos,
    float weight,
    const uint8_t* w_router,
    const uint8_t* w_qkv,
    const uint8_t* w_out,
    const uint8_t* w_h0,
    const uint8_t* w_h1,
    const uint8_t* w_h2,
    float* buf_a,
    float* buf_b,
    float* buf_c,
    const forge::u32* wire_src,
    forge::u32* wire_dst,
    const forge::tp::Endpoint& ep,
    forge::u32* status,
    hipStream_t st) {
    P::launch_visit_moe(phys_tab, visit, epoch, x, h_exp, partial, kv_base, slot_elems, token_pos, weight, st);
    P::q_mat_gemv<P::FMT_ROUTER, P::EXPERTS_PER_LAYER, P::HIDDEN, P::B_ROWS><<<P::EXPERTS_PER_LAYER / 8, 256, 0, st>>>(w_router, x, buf_a, 0u);
    P::q_mat_gemv<12, 5120, P::HIDDEN, P::B_DENSE><<<1, 256, 0, st>>>(w_qkv, x, buf_a, 0u);
    P::q_mat_gemv<12, P::HIDDEN, 3072, P::B_DENSE><<<1, 256, 0, st>>>(w_out, x, buf_a, 0u);
    P::launch_card_head<0>(w_h0, x, buf_a, st);
    P::launch_card_head<1>(w_h1, x, buf_a, st);
    P::launch_card_head<2>(w_h2, x, buf_a, st);
    P::reduce_add_2<<<1, 256, 0, st>>>(buf_c, buf_a, buf_b, (forge::u32) P::HIDDEN);
    P::reduce_add_3<<<1, 256, 0, st>>>(buf_c, buf_a, buf_b, buf_c, (forge::u32) P::HIDDEN);
    if constexpr (P::N_DECODE_EDGES > 0) {
        P::launch_edge_send(P::DECODE_EDGES[0], wire_src, ep, 1u, 0ull, st);
        P::launch_edge_recv(P::DECODE_EDGES[0], ep, wire_dst, 1u, status, st);
        P::launch_edge_swap(P::DECODE_EDGES[0], wire_src, wire_dst, ep, P::DECODE_EDGES[0].bytes, 1u, 0ull, status, st);
    }
    if constexpr (P::N_PREFILL_EDGES > 0) {
        P::launch_edge_send(P::PREFILL_EDGES[0], wire_src, ep, 1u, 0ull, st);
        P::launch_edge_recv(P::PREFILL_EDGES[0], ep, wire_dst, 1u, status, st);
        P::launch_edge_swap(P::PREFILL_EDGES[0], wire_src, wire_dst, ep, P::PREFILL_EDGES[0].bytes, 1u, 0ull, status, st);
    }
}

int main() {
    std::printf("stage4_host_ok visits=%d phys=%d kv_slots=%d\n", P::N_VISITS, P::N_PHYS_LAYERS, P::N_KV_SLOTS);
    return 0;
}
#else

namespace {

constexpr uint32_t kMagic = 0x5334494Eu;

struct Header {
    uint32_t magic;
    uint32_t n_phys;
    uint32_t n_visits;
    uint32_t hidden;
    uint32_t expert_hid;
    uint32_t experts_per_layer;
    uint32_t b_rows;
    uint32_t t_steps;
    uint32_t probe_rows;
    uint32_t top_k;
};

template <class T> void read_vec(std::ifstream& in, std::vector<T>& v, size_t n) {
    v.resize(n);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (!in) {
        std::fprintf(stderr, "short fixture read\n");
        std::exit(2);
    }
}

template <class T> void write_vec(std::ofstream& out, const std::vector<T>& v) {
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}

void rmsnorm_inplace(std::vector<float>& x) {
    double ss = 0.0;
    for (float v : x) ss += static_cast<double>(v) * static_cast<double>(v);
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(x.size()) + 1e-5));
    for (float& v : x) v *= inv;
}

float topk_weight_sum(const float* logits, int count, int k) {
    std::vector<float> vals(logits, logits + count);
    float mx = vals[0];
    for (int i = 1; i < count; ++i) mx = std::max(mx, vals[i]);
    std::vector<float> probs(static_cast<size_t>(count));
    double denom = 0.0;
    for (int i = 0; i < count; ++i) {
        const float e = std::exp(vals[i] - mx);
        probs[static_cast<size_t>(i)] = e;
        denom += static_cast<double>(e);
    }
    const float inv = static_cast<float>(1.0 / denom);
    for (float& p : probs) p *= inv;
    std::sort(probs.begin(), probs.end(), std::greater<float>());
    float s = 0.0f;
    for (int i = 0; i < k && i < count; ++i) s += probs[static_cast<size_t>(i)];
    return s * 0.25f;
}

}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <fixture.bin> <result.bin> [--corrupt-kv-alias]\n", argv[0]);
        return 2;
    }
    bool corrupt_kv_alias = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--corrupt-kv-alias") == 0) corrupt_kv_alias = true;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open fixture %s\n", argv[1]);
        return 2;
    }
    Header h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || h.magic != kMagic) {
        std::fprintf(stderr, "bad fixture header\n");
        return 2;
    }
    if (h.n_phys != static_cast<uint32_t>(P::N_PHYS_LAYERS) ||
        h.n_visits != static_cast<uint32_t>(P::N_VISITS) ||
        h.hidden != static_cast<uint32_t>(P::HIDDEN) ||
        h.expert_hid != static_cast<uint32_t>(P::EXPERT_HID) ||
        h.experts_per_layer != static_cast<uint32_t>(P::EXPERTS_PER_LAYER) ||
        h.b_rows != static_cast<uint32_t>(P::B_ROWS) ||
        h.top_k != static_cast<uint32_t>(P::TOP_K)) {
        std::fprintf(stderr, "fixture shape mismatch against generated plan\n");
        return 2;
    }

    constexpr size_t kHid = static_cast<size_t>(P::HIDDEN);
    constexpr size_t kEhid = static_cast<size_t>(P::EXPERT_HID);
    constexpr size_t kRouterBytes = static_cast<size_t>(P::EXPERTS_PER_LAYER) * P::q_row_bytes<P::FMT_ROUTER>(P::HIDDEN);
    constexpr size_t kGateBytes = kEhid * P::q_row_bytes<P::FMT_EXPERT_UP>(P::HIDDEN);
    constexpr size_t kDownBytes = kHid * P::q_row_bytes<P::FMT_EXPERT_DOWN>(P::EXPERT_HID);

    std::vector<float> x_init;
    read_vec(in, x_init, static_cast<size_t>(h.t_steps) * kHid);

    std::vector<std::vector<uint8_t>> routers(h.n_phys), gates(h.n_phys), ups(h.n_phys), downs(h.n_phys);
    for (uint32_t p = 0; p < h.n_phys; ++p) {
        read_vec(in, routers[p], kRouterBytes);
        read_vec(in, gates[p], kGateBytes);
        read_vec(in, ups[p], kGateBytes);
        read_vec(in, downs[p], kDownBytes);
    }

    const size_t probe_rows = static_cast<size_t>(h.probe_rows);
    std::vector<float> x_qkv, x_out, x_head;
    std::vector<uint8_t> w_qkv, w_out, w_head;
    read_vec(in, x_qkv, static_cast<size_t>(P::B_DENSE) * kHid);
    read_vec(in, w_qkv, probe_rows * P::q_row_bytes<12>(P::HIDDEN));
    read_vec(in, x_out, static_cast<size_t>(P::B_DENSE) * 3072u);
    read_vec(in, w_out, probe_rows * P::q_row_bytes<12>(3072));
    read_vec(in, x_head, static_cast<size_t>(P::B_DENSE) * kHid);
    read_vec(in, w_head, probe_rows * P::q_row_bytes<P::FMT_HEAD>(P::HIDDEN));

    const uint32_t slot_elems = h.t_steps * static_cast<uint32_t>(kHid);
    std::vector<float> kv_base(static_cast<size_t>(P::N_KV_SLOTS) * static_cast<size_t>(slot_elems), 0.0f);
    std::vector<float> x_final(static_cast<size_t>(h.t_steps) * kHid, 0.0f);
    std::vector<float> weights_trace(static_cast<size_t>(h.t_steps) * static_cast<size_t>(P::N_VISITS), 0.0f);

    std::vector<float> x_cur(kHid), x_in(kHid), h_exp(kEhid), partial(kHid), next_x(kHid);
    std::vector<float> router_x(static_cast<size_t>(P::B_ROWS) * kHid, 0.0f);
    std::vector<float> router_out(static_cast<size_t>(P::B_ROWS) * static_cast<size_t>(P::EXPERTS_PER_LAYER), 0.0f);

    for (uint32_t t = 0; t < h.t_steps; ++t) {
        std::memcpy(x_cur.data(), x_init.data() + static_cast<size_t>(t) * kHid, kHid * sizeof(float));
        rmsnorm_inplace(x_cur);
        for (int v = 0; v < P::N_VISITS; ++v) {
            const int phys = P::phys_of(v);
            const int kv = corrupt_kv_alias ? phys : P::kv_slot_of(v);
            lanes::run(1, 256, [&] {
                P::kv_slot_store<P::HIDDEN>(kv_base.data(), x_cur.data(), kv, slot_elems, t);
            });
            if (t == 0) {
                std::memcpy(x_in.data(), x_cur.data(), kHid * sizeof(float));
            } else {
                const float* prev_kv = kv_base.data() + static_cast<size_t>(kv) * static_cast<size_t>(slot_elems) + static_cast<size_t>(t - 1u) * kHid;
                for (size_t i = 0; i < kHid; ++i) x_in[i] = 0.75f * x_cur[i] + 0.25f * prev_kv[i];
            }
            std::memcpy(router_x.data(), x_in.data(), kHid * sizeof(float));
            lanes::run(P::EXPERTS_PER_LAYER / 8, 256, [&] {
                P::q_mat_gemv<P::FMT_ROUTER, P::EXPERTS_PER_LAYER, P::HIDDEN, P::B_ROWS>(routers[static_cast<size_t>(phys)].data(), router_x.data(), router_out.data(), 0u);
            });
            const float w_v = topk_weight_sum(router_out.data(), P::EXPERTS_PER_LAYER, P::TOP_K);
            weights_trace[static_cast<size_t>(t) * static_cast<size_t>(P::N_VISITS) + static_cast<size_t>(v)] = w_v;
            std::fill(partial.begin(), partial.end(), 0.0f);
            lanes::run((P::EXPERT_HID + 7) / 8, 256, [&] {
                P::moe_expert_gate_up<P::FMT_EXPERT_UP, P::HIDDEN, P::EXPERT_HID, P::EXPERT_GATED>(
                    gates[static_cast<size_t>(phys)].data(), ups[static_cast<size_t>(phys)].data(), x_in.data(), h_exp.data(), phys, v, kv);
            });
            lanes::run((P::HIDDEN + 7) / 8, 256, [&] {
                P::moe_expert_down_acc<P::FMT_EXPERT_DOWN, P::HIDDEN, P::EXPERT_HID>(
                    downs[static_cast<size_t>(phys)].data(), h_exp.data(), partial.data(), w_v, phys, v, kv);
            });
            lanes::run((P::HIDDEN + 255) / 256, 256, [&] {
                P::reduce_add_2(next_x.data(), x_cur.data(), partial.data(), static_cast<P::u32>(P::HIDDEN));
            });
            x_cur.swap(next_x);
            rmsnorm_inplace(x_cur);
        }
        std::memcpy(x_final.data() + static_cast<size_t>(t) * kHid, x_cur.data(), kHid * sizeof(float));
    }

    std::vector<float> loop_sum(kHid, 0.0f);
    const float* kv6 = kv_base.data() + static_cast<size_t>(P::kv_slot_of(6)) * static_cast<size_t>(slot_elems);
    const float* kv18 = kv_base.data() + static_cast<size_t>(P::kv_slot_of(18)) * static_cast<size_t>(slot_elems);
    const float* kv30 = kv_base.data() + static_cast<size_t>(P::kv_slot_of(30)) * static_cast<size_t>(slot_elems);
    lanes::run((P::HIDDEN + 255) / 256, 256, [&] {
        P::reduce_add_3(loop_sum.data(), kv6, kv18, kv30, static_cast<P::u32>(P::HIDDEN));
    });

    std::vector<float> qkv_full(static_cast<size_t>(P::B_DENSE) * 5120u, 0.0f);
    std::vector<float> out_full(static_cast<size_t>(P::B_DENSE) * kHid, 0.0f);
    std::vector<float> head_full(static_cast<size_t>(P::B_DENSE) * 45312u, 0.0f);
    const int probe_blocks = static_cast<int>((probe_rows + 7u) / 8u);
    lanes::run(probe_blocks, 256, [&] {
        P::q_mat_gemv<12, 5120, P::HIDDEN, P::B_DENSE>(w_qkv.data(), x_qkv.data(), qkv_full.data(), 0u);
    });
    lanes::run(probe_blocks, 256, [&] {
        P::q_mat_gemv<12, P::HIDDEN, 3072, P::B_DENSE>(w_out.data(), x_out.data(), out_full.data(), 0u);
    });
    lanes::run(probe_blocks, 256, [&] {
        P::q_mat_gemv<P::FMT_HEAD, 45312, P::HIDDEN, P::B_DENSE>(w_head.data(), x_head.data(), head_full.data(), 0u);
    });

    std::vector<float> qkv_probe(static_cast<size_t>(P::B_DENSE) * probe_rows);
    std::vector<float> out_probe(static_cast<size_t>(P::B_DENSE) * probe_rows);
    std::vector<float> head_probe(static_cast<size_t>(P::B_DENSE) * probe_rows);
    for (size_t t = 0; t < static_cast<size_t>(P::B_DENSE); ++t) {
        std::memcpy(qkv_probe.data() + t * probe_rows, qkv_full.data() + t * 5120u, probe_rows * sizeof(float));
        std::memcpy(out_probe.data() + t * probe_rows, out_full.data() + t * kHid, probe_rows * sizeof(float));
        std::memcpy(head_probe.data() + t * probe_rows, head_full.data() + t * 45312u, probe_rows * sizeof(float));
    }

    std::ofstream out(argv[2], std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "cannot open output %s\n", argv[2]);
        return 2;
    }
    write_vec(out, kv_base);
    write_vec(out, x_final);
    write_vec(out, weights_trace);
    write_vec(out, loop_sum);
    write_vec(out, qkv_probe);
    write_vec(out, out_probe);
    write_vec(out, head_probe);
    std::printf("stage4_lanes_ok visits=%d t_steps=%u corrupt_kv_alias=%d\n", P::N_VISITS, h.t_steps, corrupt_kv_alias ? 1 : 0);
    return 0;
}
#endif
