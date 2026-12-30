#include "mistral_kernels.cuh"
#ifndef __HIP_DEVICE_COMPILE__
#include "cpu_cold_pool.hpp"
#include "../../pack_file.hpp"
#endif
#include "../../relay.hpp"
#include "../../../core/launch.cuh"
#include "../../../mem/card_memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <immintrin.h>
#endif

namespace forge::mistral {

using namespace forge::mistral::ops;
using forge::ops::kNotHeld;
using forge::ops::k_plan;
using forge::ops::k_plane_down_coop;
using forge::ops::k_plane_down_coop_coal;
using forge::ops::k_plane_up;
using forge::ops::k_plane_up_coal;
using forge::ops::k_route;
using forge::ops::plan_lds;
using forge::ops::plane_down_coop_coal_jobs;
using forge::ops::plane_up_coal_jobs;
using forge::ops::plane_up_jobs;
using forge::ops::Score;

[[maybe_unused]] static bool g_m5_moe_coal = true;

inline bool m5_env_flag(const char* name, bool def) {
#ifdef _WIN32
    char* v = nullptr;
    size_t n = 0;
    if (_dupenv_s(&v, &n, name) != 0 || !v) return def;
    const bool r = v[0] != '0';
    std::free(v);
    return r;
#else
    const char* v = std::getenv(name);
    return (!v || !*v) ? def : (v[0] != '0');
#endif
}

double wall_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void quit(const char* what, int code = 2) {
    std::fprintf(stderr, "STOPPED: %s\n", what);
    std::printf("STOPPED: %s\n", what);
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(code);
}

inline void stage_log(const char* msg, int i = -1) {
    if (i >= 0) std::printf("STAGE %s %d\n", msg, i);
    else std::printf("STAGE %s\n", msg);
    std::fflush(stdout);
}

#ifndef FORGE_LANES
void ck(hipError_t e) {
    if (e != hipSuccess) quit(hipGetErrorName(e));
}
#endif

struct Watch {
    std::atomic<const char*> stage{"init"};
    std::atomic<int> step{0};
    std::atomic<double> until{1e300};
    void at(const char* name, int i, double limit) {
        stage = name;
        step = i;
        until = wall_s() + limit;
    }
    void start() {
        std::thread([this] {
            for (;; std::this_thread::sleep_for(std::chrono::milliseconds(50)))
                if (wall_s() > until) {
                    std::printf("stuck in: %s %d\n", stage.load(), step.load());
                    quit("a step took too long", 5);
                }
        }).detach();
    }
} watch;

using Memory = CardMemory<>;
using StreamLaunch = forge::layer::Launch;

struct BlockWeights {
    float mx_read[3] = {}, mx_write[3] = {}, mx_retain[3] = {};
    float ff_read[3] = {}, ff_write[3] = {}, ff_retain[3] = {};
    float sc_read[3] = {};
    float* mx_norm = nullptr;
    float* ff_norm = nullptr;
    float* sc_norm = nullptr;

    u32* gdp_qkvgb = nullptr;
    float* gdp_cw = nullptr;
    float* gdp_alog = nullptr;
    float* gdp_dtb = nullptr;
    float* gdp_onorm = nullptr;
    u32* gdp_wo = nullptr;
    float* gdp_H = nullptr;
    float* gdp_S = nullptr;

    u32 *aq = nullptr, *aq_s = nullptr;
    u32 *ak = nullptr, *ak_s = nullptr;
    u32 *av = nullptr, *av_s = nullptr;
    u32 *ao = nullptr, *ao_s = nullptr;
    float *iqn_w = nullptr, *iqn_b = nullptr;
    u32 *iq = nullptr, *iq_s = nullptr;
    u32* ik = nullptr;
    float *ikn_w = nullptr, *ikn_b = nullptr;
    u32* iwproj = nullptr;
    u32 *K = nullptr, *V = nullptr, *IK = nullptr;

    u32 *d1 = nullptr, *d1_s = nullptr;
    u32 *d2 = nullptr, *d2_s = nullptr;

    u32* router_gate = nullptr;
    float* router_bias = nullptr;
    u32* exp_down = nullptr;
    float* exp_upnorm = nullptr;
    u32* exp_up = nullptr;
    u32 *sw1 = nullptr, *sw1_s = nullptr;
    u32 *sw2 = nullptr, *sw2_s = nullptr;

    u32* pool_a = nullptr;
    u32* pool_b = nullptr;
    u32* where_tbl = nullptr;
    std::vector<uint8_t> held;
};

struct Side {
    Memory mem;
    StreamLaunch run;
    bool hub = false;
    int gdp_nh = 0;
    int gdp_h0 = 0;
    int head_rows = 0;
    int max_ctx = 4096;
    std::vector<BlockWeights> layers;
    float out_read[3] = {};
    float* out_norm = nullptr;
    u32* head = nullptr;

    float *R = nullptr, *xa = nullptr, *rx = nullptr, *xf = nullptr;
    float *proj = nullptr, *o_gdp = nullptr, *o_twin_rx = nullptr, *u = nullptr;
    float *q = nullptr, *kv = nullptr, *iqin = nullptr, *iqv = nullptr, *ikwv = nullptr, *iknv = nullptr;
    float *scores = nullptr, *ao = nullptr;
    int *sel = nullptr, *nsel = nullptr;
    float *hid = nullptr, *sh = nullptr, *f1 = nullptr;
    float *gdv = nullptr, *lat = nullptr, *part = nullptr, *pn = nullptr;
    float *moe_out = nullptr, *twin_moe_rx = nullptr, *cpu_moe_rx = nullptr, *moe_sum = nullptr;
    u32 *pick = nullptr, *cold = nullptr, *XF = nullptr, *HF = nullptr, *moe_wire = nullptr;
    float *weight = nullptr, *gain = nullptr, *x_sums = nullptr, *xn = nullptr, *h_sums = nullptr, *hn = nullptr;
    float *exp_hid = nullptr;
    PlanHead* plan_head = nullptr;
    PlaneCall* plan_calls = nullptr;
    float* one_xs = nullptr;
    float* logits = nullptr;

    u32 *pick_host = nullptr, *route_flag = nullptr, *cold_flag = nullptr, *wait_status = nullptr;
    float *weight_host = nullptr, *lat_host = nullptr, *cold_host = nullptr;

    template <class... A>
    void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        mem.here();
        run(blocks, threads, kernel, args...);
    }
};

#ifndef __HIP_DEVICE_COMPILE__
struct Pack : forge::PackFile<Memory> {
    explicit Pack(const std::string& path) : PackFile(path, quit) {}
};

inline void load_block_weights(Side& s, Pack& in, int layers, int max_ctx, const PackMeta& meta) {
    Memory& m = s.mem;
    s.layers.resize(layers);
    for (int bi = 0; bi < layers; ++bi) {
        watch.at(s.hub ? "load hub block" : "load twin block", bi, 30);
        const BlockSpec& spec = kBlockSpecs[bi];
        BlockWeights& w = s.layers[bi];
        if (s.hub) {
            auto rd_vec = [&](float dst[3]) {
                float* p = in.load<float>(m, 3);
                float h[3];
                m.take(h, p, 12);
                for (int i = 0; i < 3; ++i) dst[i] = h[i];
            };
            rd_vec(w.mx_read);
            rd_vec(w.mx_write);
            rd_vec(w.mx_retain);
            w.mx_norm = in.load<float>(m, kDim);
        }
        if (spec.mixer == Mixer::Gdp) {
            const size_t nh = (size_t) s.gdp_nh;
            const size_t g_rows = nh * kGdpRows;
            w.gdp_qkvgb = in.load<u32>(m, g_rows * (kDim / 2));
            w.gdp_cw = in.load<float>(m, nh * kGdpElems * 4);
            w.gdp_alog = in.load<float>(m, nh);
            w.gdp_dtb = in.load<float>(m, nh);
            w.gdp_onorm = in.load<float>(m, nh * kGdpVDim);
            if (s.hub) w.gdp_wo = in.load<u32>(m, (size_t) kDim * (kGdpHeads * kGdpVDim / 2));
            w.gdp_H = m.get<float>(nh * kGdpElems * 4);
            w.gdp_S = m.get<float>(nh * kGdpVDim * kGdpQkDim);
        } else if (s.hub) {
            w.aq = in.load<u32>(m, 4096ull * kDim / 4);
            w.aq_s = in.load<u32>(m, 4096ull * kDim / 128);
            w.ak = in.load<u32>(m, 256ull * kDim / 4);
            w.ak_s = in.load<u32>(m, 256ull * kDim / 128);
            w.av = in.load<u32>(m, 256ull * kDim / 4);
            w.av_s = in.load<u32>(m, 256ull * kDim / 128);
            w.ao = in.load<u32>(m, (size_t) kDim * 4096 / 4);
            w.ao_s = in.load<u32>(m, (size_t) kDim * 4096 / 128);
            w.iqn_w = in.load<float>(m, kDim);
            w.iqn_b = in.load<float>(m, kDim);
            w.iq = in.load<u32>(m, 512ull * kDim / 4);
            w.iq_s = in.load<u32>(m, 512ull * kDim / 128);
            w.ik = in.load<u32>(m, 128ull * kDim / 2);
            w.ikn_w = in.load<float>(m, 128);
            w.ikn_b = in.load<float>(m, 128);
            w.iwproj = in.load<u32>(m, 4ull * kDim / 2);
            w.K = m.get<u32>((size_t) max_ctx * (kHeadDim / 2));
            w.V = m.get<u32>((size_t) max_ctx * (kHeadDim / 2));
            w.IK = m.get<u32>((size_t) max_ctx * (kIdxDim / 2));
        }
        if (s.hub && spec.ffn != Ffn::None) {
            auto rd_vec = [&](float dst[3]) {
                float* p = in.load<float>(m, 3);
                float h[3];
                m.take(h, p, 12);
                for (int i = 0; i < 3; ++i) dst[i] = h[i];
            };
            rd_vec(w.ff_read);
            rd_vec(w.ff_write);
            rd_vec(w.ff_retain);
            w.ff_norm = in.load<float>(m, kDim);
            if (spec.ffn == Ffn::Dense) {
                w.d1 = in.load<u32>(m, (size_t) kFfnHidden * kDim / 4);
                w.d1_s = in.load<u32>(m, (size_t) kFfnHidden * kDim / 128);
                w.d2 = in.load<u32>(m, (size_t) kDim * kFfnHidden / 4);
                w.d2_s = in.load<u32>(m, (size_t) kDim * kFfnHidden / 128);
            } else {
                rd_vec(w.sc_read);
                w.sc_norm = in.load<float>(m, kDim);
                w.router_gate = in.load<u32>(m, (size_t) kExperts * kDim / 2);
                w.router_bias = in.load<float>(m, kExperts);
                w.exp_down = in.load<u32>(m, (size_t) kLatent * kDim / 2);
                w.exp_upnorm = in.load<float>(m, kLatent);
                w.exp_up = in.load<u32>(m, (size_t) kDim * kLatent / 2);
                w.sw1 = in.load<u32>(m, (size_t) kExpHidden * kDim / 4);
                w.sw1_s = in.load<u32>(m, (size_t) kExpHidden * kDim / 128);
                w.sw2 = in.load<u32>(m, (size_t) kDim * kExpHidden / 4);
                w.sw2_s = in.load<u32>(m, (size_t) kDim * kExpHidden / 128);
            }
        }
    }
    if (layers == kBlocks && meta.head_hub > 0) {
        if (s.hub) {
            float* p = in.load<float>(m, 3);
            m.take(s.out_read, p, 12);
            s.out_norm = in.load<float>(m, kDim);
        }
        s.head = in.load<u32>(m, (size_t) s.head_rows * (kDim / 2));
    }
    if (in.more()) quit("dense pack file is longer than expected");
}

template <int B>
void alloc_scratch(Side& s, int max_ctx) {
    Memory& m = s.mem;
    s.max_ctx = max_ctx;
    s.R = m.get<float>((size_t) B * kRes);
    s.xa = m.get<float>((size_t) B * kDim);
    s.rx = m.get<float>((size_t) B * kDim);
    s.xf = m.get<float>((size_t) B * kDim);
    s.proj = m.get<float>((size_t) B * s.gdp_nh * kGdpRows);
    s.o_gdp = m.get<float>((size_t) B * kGdpHeads * kGdpVDim);
    s.o_twin_rx = m.get<float>((size_t) B * kGdpTwinHeads * kGdpVDim);
    s.u = m.get<float>((size_t) B * kDim);
    if (s.hub) {
        s.q = m.get<float>((size_t) B * 4096);
        s.kv = m.get<float>((size_t) B * 512);
        s.iqin = m.get<float>((size_t) B * kDim);
        s.iqv = m.get<float>((size_t) B * 512);
        s.ikwv = m.get<float>((size_t) B * 132);
        s.iknv = m.get<float>((size_t) B * 128);
        s.scores = m.get<float>((size_t) B * max_ctx);
        s.sel = m.get<int>((size_t) B * kIdxTopK);
        s.nsel = m.get<int>((size_t) B);
        s.ao = m.get<float>((size_t) B * 4096);
        s.hid = m.get<float>((size_t) B * kFfnHidden);
        s.sh = m.get<float>((size_t) B * kDim);
        s.f1 = m.get<float>((size_t) B * kDim);
        s.gdv = m.get<float>((size_t) B * kExperts);
        s.part = m.get<float>((size_t) B * kLatent);
        s.pn = m.get<float>((size_t) B * kLatent);
        s.twin_moe_rx = m.get<float>((size_t) B * kLatent);
        s.moe_sum = m.get<float>((size_t) B * kLatent);
        s.logits = m.shared<float>((size_t) B * kVocab);
        s.pick_host = m.shared<u32>((size_t) B * kTopK);
        s.weight_host = m.shared<float>((size_t) B * kTopK);
        s.lat_host = m.shared<float>((size_t) B * kLatent);
        s.cold_host = m.shared<float>((size_t) B * kLatent);
        s.route_flag = m.shared<u32>(16);
        s.cold_flag = m.shared<u32>(16);
        s.wait_status = m.shared<u32>(16);
        s.cpu_moe_rx = s.cold_host;
    }
    constexpr int MAXC = B * kTopK;
    s.lat = m.get<float>((size_t) B * kLatent);
    s.pick = m.get<u32>((size_t) MAXC);
    s.weight = m.get<float>((size_t) MAXC);
    s.cold = m.get<u32>((size_t) kExperts * 2);
    s.gain = m.get<float>((size_t) MAXC * B);
    s.plan_head = m.get<PlanHead>(1);
    s.plan_calls = m.get<PlaneCall>(kExperts);
    s.XF = m.get<u32>((size_t) kLatent / 4 * B);
    s.x_sums = m.get<float>((size_t) kLatent / 32 * B);
    s.xn = m.get<float>((size_t) B);
    s.exp_hid = m.get<float>((size_t) MAXC * B * kExpHidden);
    s.HF = m.get<u32>((size_t) MAXC * B * (kExpHidden / 4));
    s.h_sums = m.get<float>((size_t) MAXC * B * (kExpHidden / 32));
    s.hn = m.get<float>((size_t) MAXC * B);
    s.moe_out = m.get<float>((size_t) B * kLatent);
    s.moe_wire = m.get<u32>((size_t) B * (2 * kTopK + kLatent));
    std::vector<float> ones(B, 1.0f);
    s.one_xs = m.get<float>(B);
    m.put(s.one_xs, ones.data(), sizeof(float) * B);
}

#ifndef FORGE_LANES
void load_vram_experts(Side& hub, Side& twin, const std::string& path_a, const std::string& path_b,
                       const std::string& rank_path, int layers, int experts_per_block,
                       int max_vram_per_card, bool cold_cpu_only) {
    int n_moe = 0;
    for (int i = 0; i < layers; ++i)
        if (kBlockSpecs[i].ffn == Ffn::Moe) ++n_moe;
    const int total = n_moe * experts_per_block;
    for (int i = 0; i < layers; ++i) {
        if (kBlockSpecs[i].ffn != Ffn::Moe) continue;
        hub.layers[i].held.assign(kExperts, 0);
        twin.layers[i].held.assign(kExperts, 0);
        std::vector<u32> none(kExperts * 2, kNotHeld);
        hub.layers[i].where_tbl = hub.mem.get<u32>(kExperts * 2);
        twin.layers[i].where_tbl = twin.mem.get<u32>(kExperts * 2);
        hub.mem.put(hub.layers[i].where_tbl, none.data(), none.size() * 4);
        twin.mem.put(twin.layers[i].where_tbl, none.data(), none.size() * 4);
    }
    if (cold_cpu_only || n_moe == 0 || max_vram_per_card <= 0) return;
    std::vector<int32_t> order(total);
    std::iota(order.begin(), order.end(), 0);
    std::ifstream rf(rank_path, std::ios::binary);
    if (rf.good()) {
        std::vector<int32_t> full;
        full.resize(kMoeBlocks * kExperts);
        if (rf.read((char*) full.data(), full.size() * 4)) {
            order.clear();
            for (int32_t g : full) {
                const int m_id = g / kExperts, e = g % kExperts;
                if (m_id < n_moe && e < experts_per_block) order.push_back(m_id * experts_per_block + e);
            }
        }
    }
    int fd_a = -1, fd_b = -1;
    if (_sopen_s(&fd_a, path_a.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0)) quit("cannot open experts_a.bin");
    if (_sopen_s(&fd_b, path_b.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0)) quit("cannot open experts_b.bin");

    std::vector<std::vector<int>> assign_hub(layers), assign_twin(layers);
    int placed_h = 0, placed_t = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        const int g = order[i];
        const int m_id = g / experts_per_block, e = g % experts_per_block;
        int bi = -1;
        for (int b = 0; b < layers; ++b)
            if (kBlockSpecs[b].moe == m_id) bi = b;
        if (bi < 0) continue;
        if ((i & 1) == 0 && placed_h < max_vram_per_card) {
            assign_hub[bi].push_back(e);
            ++placed_h;
        } else if (placed_t < max_vram_per_card) {
            assign_twin[bi].push_back(e);
            ++placed_t;
        } else if (placed_h < max_vram_per_card) {
            assign_hub[bi].push_back(e);
            ++placed_h;
        } else break;
    }

    std::vector<uint8_t> ba(kPlaneABytes), bb(kPlaneBBytes);
    auto read_at = [&](int fd, int64_t off, uint8_t* dst, size_t n) {
        if (_lseeki64(fd, off, SEEK_SET) < 0) quit("expert seek failed");
        for (size_t done = 0; done < n;) {
            const int got = _read(fd, dst + done, (unsigned) std::min<size_t>(n - done, 32u << 20));
            if (got <= 0) quit("expert read failed");
            done += (size_t) got;
        }
    };
    auto upload_card = [&](Side& s, const std::vector<std::vector<int>>& mine) {
        for (int bi = 0; bi < layers; ++bi) {
            if (mine[bi].empty()) continue;
            BlockWeights& w = s.layers[bi];
            const int count = (int) mine[bi].size();
            w.pool_a = s.mem.get<u32>((size_t) count * (kPlaneABytes / 4));
            w.pool_b = s.mem.get<u32>((size_t) count * (kPlaneBBytes / 4));
            std::vector<u32> tbl(kExperts * 2, kNotHeld);
            for (int slot = 0; slot < count; ++slot) {
                const int e = mine[bi][slot];
                const int64_t g = (int64_t) kBlockSpecs[bi].moe * experts_per_block + e;
                read_at(fd_a, g * (int64_t) kPlaneABytes, ba.data(), kPlaneABytes);
                read_at(fd_b, g * (int64_t) kPlaneBBytes, bb.data(), kPlaneBBytes);
                s.mem.put((uint8_t*) w.pool_a + (size_t) slot * kPlaneABytes, ba.data(), kPlaneABytes);
                s.mem.put((uint8_t*) w.pool_b + (size_t) slot * kPlaneBBytes, bb.data(), kPlaneBBytes);
                tbl[(size_t) e * 2] = (u32) slot;
                tbl[(size_t) e * 2 + 1] = (u32) slot;
                w.held[e] = 1;
            }
            s.mem.put(w.where_tbl, tbl.data(), tbl.size() * 4);
        }
    };
    upload_card(hub, assign_hub);
    upload_card(twin, assign_twin);
    _close(fd_a);
    _close(fd_b);
    std::printf("experts in VRAM: hub %d, twin %d (of %d)\n", placed_h, placed_t, total);
}
#endif

#endif

#ifndef __HIP_DEVICE_COMPILE__
constexpr int kRefTopK = 2048;
static_assert(kRefTopK <= kVocab);

inline std::vector<int32_t> read_i32_file(const std::string& path, const char* what) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) quit((std::string("cannot open ") + what + ": " + path).c_str(), 2);
    const std::streamoff sz = f.tellg();
    if (sz < 0 || (sz % 4) != 0) quit((std::string("bad size for ") + what).c_str(), 2);
    std::vector<int32_t> v((size_t) (sz / 4));
    f.seekg(0, std::ios::beg);
    if (!v.empty() && !f.read((char*) v.data(), sz)) quit((std::string("read failed for ") + what).c_str(), 2);
    return v;
}

inline void read_bf16_embed_row(int fd, int64_t file_size, int32_t tok, float* dst, uint16_t* tmp) {
    if (tok < 0) quit("negative token id in --ids", 1);
    const int64_t row_bytes = (int64_t) kDim * 2;
    const int64_t off = (int64_t) tok * row_bytes;
    if (off + row_bytes > file_size) quit("token id out of embed.bin range", 1);
    if (_lseeki64(fd, off, SEEK_SET) < 0) quit("embed.bin seek failed", 2);
    size_t done = 0;
    uint8_t* p = (uint8_t*) tmp;
    while (done < (size_t) row_bytes) {
        const int got = _read(fd, p + done, (unsigned) ((size_t) row_bytes - done));
        if (got <= 0) quit("embed.bin read failed", 2);
        done += (size_t) got;
    }
    for (int d = 0; d < kDim; ++d) {
        const u32 u = (u32) tmp[d] << 16;
        std::memcpy(&dst[d], &u, 4);
    }
}

inline void write_ref_record(FILE* f, int32_t pos, int32_t next_tok, const float* logits, int vocab,
                             std::vector<int32_t>& ix, std::vector<float>& lp) {
    double mx = -1e300;
    for (int j = 0; j < vocab; ++j) {
        const float v = logits[j];
        if (!std::isfinite(v)) quit("non-finite logit in --dump-ref", 3);
        if ((double) v > mx) mx = (double) v;
    }
    double s = 0.0;
    for (int j = 0; j < vocab; ++j) s += std::exp((double) logits[j] - mx);
    const double z = mx + std::log(s);
    std::iota(ix.begin(), ix.end(), 0);
    std::partial_sort(ix.begin(), ix.begin() + kRefTopK, ix.end(), [&](int32_t a, int32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    const int32_t hdr[2] = {pos, next_tok};
    const float nx = (next_tok >= 0 && next_tok < vocab) ? (float) ((double) logits[next_tok] - z) : 0.0f;
    for (int j = 0; j < kRefTopK; ++j) lp[j] = (float) ((double) logits[ix[j]] - z);
    if (std::fwrite(hdr, 4, 2, f) != 2 ||
        std::fwrite(&nx, 4, 1, f) != 1 ||
        std::fwrite(ix.data(), 4, kRefTopK, f) != (size_t) kRefTopK ||
        std::fwrite(lp.data(), 4, kRefTopK, f) != (size_t) kRefTopK) {
        quit("ref dump write failed", 2);
    }
    std::fflush(f);
}

#ifndef FORGE_LANES
struct CpuBlockWorker {
    Side& hub;
    Side& twin;
    CpuColdExpertPool<M5ExpertShape>& cpu;
    float plane_cut = 0.0f;
    std::thread th;
    std::atomic<u64> job_seq{0};
    std::atomic<u64> done_seq{0};
    std::atomic<bool> stop{false};
    int cur_bi = 0;
    int cur_moe = 0;
    u32 cur_tag = 0;
    int cur_batch = 1;
    CpuPoolStats* cur_stats = nullptr;
    std::string err;

    CpuBlockWorker(Side& h, Side& t, CpuColdExpertPool<M5ExpertShape>& c, float cut, bool enabled)
        : hub(h), twin(t), cpu(c), plane_cut(cut) {
        if (enabled) th = std::thread([this] { loop(); });
    }
    ~CpuBlockWorker() {
        if (th.joinable()) {
            stop.store(true, std::memory_order_release);
            th.join();
        }
    }
    void loop() {
        u64 seen = 0;
        for (;;) {
            while (job_seq.load(std::memory_order_acquire) == seen) {
                if (stop.load(std::memory_order_acquire)) return;
#ifdef _WIN32
                _mm_pause();
#endif
            }
            seen = job_seq.load(std::memory_order_acquire);
            const u32 tag = cur_tag;
            const int bi = cur_bi;
            const int moe = cur_moe;
            const int bsz = cur_batch;
            CpuPoolStats* st = cur_stats;
            try {
                const double tw0 = wall_s();
                u32 spins = 0u;
                while ((int32_t) (*(volatile u32*) hub.route_flag - tag) < 0) {
                    if ((++spins & 1023u) == 0u) {
                        if (wall_s() - tw0 > 5.0) {
                            err = "CPU thread timed out waiting for route_flag";
                            std::atomic_thread_fence(std::memory_order_release);
                            *(volatile u32*) hub.cold_flag = tag;
                            goto block_done;
                        }
                        std::this_thread::yield();
                    } else {
#ifdef _WIN32
                        _mm_pause();
#else
                        std::this_thread::yield();
#endif
                    }
                }
                uint8_t gpu_held[kExperts]{};
                const BlockWeights& hw = hub.layers[bi];
                const BlockWeights& tw = twin.layers[bi];
                for (int e = 0; e < kExperts; ++e) {
                    if ((e < (int) hw.held.size() && hw.held[e]) || (e < (int) tw.held.size() && tw.held[e])) gpu_held[e] = 1;
                }
                cpu.run_layer(bsz, kTopK, hub.pick_host, hub.weight_host, gpu_held,
                              hub.lat_host, kRelu2Clamp, plane_cut, hub.cold_host, st, moe);
            } catch (const std::exception& ex) {
                err = std::string("CPU cold-expert exception: ") + ex.what();
            } catch (...) {
                err = "CPU cold-expert unknown exception";
            }
block_done:
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile u32*) hub.cold_flag = tag;
            done_seq.store(seen, std::memory_order_release);
        }
    }
    void start(int bi, int moe, u32 tag, int bsz, CpuPoolStats* st) {
        cur_bi = bi;
        cur_moe = moe;
        cur_tag = tag;
        cur_batch = bsz;
        cur_stats = st;
        err.clear();
        job_seq.fetch_add(1, std::memory_order_release);
    }
    void wait() {
        const u64 want = job_seq.load(std::memory_order_relaxed);
        while (done_seq.load(std::memory_order_acquire) < want) {
#ifdef _WIN32
            _mm_pause();
#endif
        }
    }
};
#endif

template <int B>
struct ForwardPass {
    Side& hub;
    Side& twin;
#ifndef FORGE_LANES
    forge::relay::Relay& relay;
#endif
    CpuColdExpertPool<M5ExpertShape>& cpu;
    int layers;
    int pos0;
    float plane_cut;
    u32* host_epoch;
    bool verbose = true;
#ifndef FORGE_LANES
    CpuBlockWorker* ext_worker = nullptr;
#endif

    void send(int from, u32 site, const void* src, u32 words) {
#ifndef FORGE_LANES
        const u32 chunk = (u32) from;
        if (!relay.give(from, chunk, site, (const u32*) src, words)) quit("relay give failed", 4);
#else
        (void) from;
        (void) site;
        (void) src;
        (void) words;
#endif
    }
    void recv(int to, u32 site, void* dst, u32 words) {
#ifndef FORGE_LANES
        const u32 chunk = (u32) (1 - to);
        if (!relay.take(to, chunk, site, (u32*) dst, words)) quit("relay take failed", 4);
#else
        (void) to;
        (void) site;
        (void) dst;
        (void) words;
#endif
    }

    void run(const float* embed_rows, bool want_head, float* logits_out = nullptr) {
        if (pos0 + B > hub.max_ctx) quit("context exceeded", 1);
#ifndef FORGE_LANES
        if (!relay.begin(2, 500000u)) quit("relay begin failed", 4);
        bool has_moe = false;
        for (int bi = 0; bi < layers; ++bi) {
            if (kBlockSpecs[bi].ffn == Ffn::Moe) {
                has_moe = true;
                break;
            }
        }
        std::unique_ptr<CpuBlockWorker> own_worker;
        CpuBlockWorker* cpu_worker = ext_worker;
        if (!cpu_worker && has_moe) {
            own_worker = std::make_unique<CpuBlockWorker>(hub, twin, cpu, plane_cut, true);
            cpu_worker = own_worker.get();
        }
#endif
        hub.mem.put(hub.xa, embed_rows, sizeof(float) * B * kDim);
        hub.go(B, 256, k_rinit_m5, hub.R, hub.xa, kDim, B);

        for (int bi = 0; bi < layers; ++bi) {
            const BlockSpec& spec = kBlockSpecs[bi];
            BlockWeights& hw = hub.layers[bi];
            BlockWeights& tw = twin.layers[bi];
            const bool is_moe = spec.ffn == Ffn::Moe;
            const u32 site_base = (u32) bi * kWireSitesPerBlock;
            if (verbose) stage_log(is_moe ? "block_moe_begin" : (spec.mixer == Mixer::Gdp ? "block_gdp_begin" : "block_attn_begin"), bi);

            hub.go(B, 256, k_read_m5, hub.R, hub.xa, hw.mx_norm,
                   is_moe ? hub.rx : hub.xa, is_moe ? hw.sc_norm : hw.mx_norm,
                   hw.mx_read[0], hw.mx_read[1], hw.mx_read[2],
                   hw.sc_read[0], hw.sc_read[1], hw.sc_read[2],
                   kDim, B, is_moe ? 1 : 0, kNormEps);

            if (is_moe) {
                const u32 tag = ++(*host_epoch);
                hub.go(((kExperts + 3) / 4) + ((kLatent + 3) / 4), 128, k_gemv_bf16_dual_m5,
                       hw.router_gate, hw.exp_down, hub.rx, hub.gdv, hub.lat,
                       kExperts, kLatent, kDim, B, kDim, kExperts, 0, kLatent, 0);
                hub.go(B, 32, k_route<kExperts, kTopK, 1, B, Score::Sigmoid>, hub.gdv, hub.one_xs, hw.router_bias, hub.pick, hub.weight);

                const int n_pick = B * kTopK, n_lat = B * kLatent, n_wire = 2 * n_pick + n_lat;
                hub.go(1, 256, k_pack_and_stage_moe_in_m5, hub.pick, (const u32*) hub.weight, (const u32*) hub.lat,
                       hub.moe_wire, hub.pick_host, (u32*) hub.weight_host, (u32*) hub.lat_host, hub.route_flag,
                       n_pick, n_lat, tag);

                send(0, site_base + kWireSiteMoeIn, hub.moe_wire, n_wire);
                recv(1, site_base + kWireSiteMoeIn, twin.moe_wire, n_wire);
                twin.go((n_wire + 255) / 256, 256, k_unpack_moe_in_m5, twin.moe_wire, twin.pick, (u32*) twin.weight, (u32*) twin.lat, n_pick, n_lat);
#ifndef FORGE_LANES
                (void) hipStreamQuery(hub.run.stream);
                (void) hipStreamQuery(twin.run.stream);
                CpuPoolStats cpu_stats{};
                cpu_worker->start(bi, spec.moe, tag, B, &cpu_stats);
#else
                std::vector<uint8_t> gpu_held(kExperts, 0);
                for (int e = 0; e < kExperts; ++e)
                    if ((e < (int) hw.held.size() && hw.held[e]) || (e < (int) tw.held.size() && tw.held[e])) gpu_held[e] = 1;
                std::memcpy(twin.moe_wire, hub.moe_wire, sizeof(u32) * n_wire);
                twin.go((n_wire + 255) / 256, 256, k_unpack_moe_in_m5, twin.moe_wire, twin.pick, (u32*) twin.weight, (u32*) twin.lat, n_pick, n_lat);
                cpu.run_layer(B, kTopK, hub.pick_host, hub.weight_host, gpu_held.data(),
                              hub.lat_host, kRelu2Clamp, plane_cut, hub.cold_host, nullptr, spec.moe);
#endif
                if (hw.pool_a) {
                    hub.go(1, 32, k_plan<kExperts, kTopK, B>, hub.pick, hw.where_tbl, hub.weight, hub.plan_head, hub.plan_calls, hub.cold, hub.gain, plane_cut);
                    hub.go(B, 256, k_quant_flat_m5, hub.lat, hub.XF, hub.x_sums, hub.xn, kLatent, B);
                    if (g_m5_moe_coal)
                        hub.go(plane_up_coal_jobs<M5ExpertShape, B * kTopK>(), 256, k_plane_up_coal<M5ExpertShape, B>, hub.plan_head, hub.plan_calls, hw.pool_a, hw.pool_b, hub.XF, hub.x_sums, hub.xn, hub.exp_hid);
                    else
                        hub.go(plane_up_jobs<M5ExpertShape, B * kTopK>(), 32, k_plane_up<M5ExpertShape, B>, hub.plan_head, hub.plan_calls, hw.pool_a, hw.pool_b, hub.XF, hub.x_sums, hub.xn, hub.exp_hid);
                    hub.go(B * kTopK * B, 256, k_plane_mid_256_m5, hub.plan_head, hub.plan_calls, hub.exp_hid, hub.HF, hub.h_sums, hub.hn, kExpHidden, kExpHidden, B, kRelu2Clamp, 1);
                    if (g_m5_moe_coal)
                        hub.go(plane_down_coop_coal_jobs<M5ExpertShape, 8>(), 8 * 32, k_plane_down_coop_coal<M5ExpertShape, B, 8, false, true>, hub.plan_head, hub.plan_calls, hw.pool_a, hw.pool_b, hub.HF, hub.h_sums, hub.hn, hub.gain, hub.moe_out);
                    else
                        hub.go(kLatent / 32, 8 * 32, k_plane_down_coop<M5ExpertShape, B, 8>, hub.plan_head, hub.plan_calls, hw.pool_a, hw.pool_b, hub.HF, hub.h_sums, hub.hn, hub.gain, hub.moe_out);
                } else {
                    hub.go(1, 32, k_zero_f32_m5, hub.moe_out, B * kLatent);
                }
                if (tw.pool_a) {
                    twin.go(1, 32, k_plan<kExperts, kTopK, B>, twin.pick, tw.where_tbl, twin.weight, twin.plan_head, twin.plan_calls, twin.cold, twin.gain, plane_cut);
                    twin.go(B, 256, k_quant_flat_m5, twin.lat, twin.XF, twin.x_sums, twin.xn, kLatent, B);
                    if (g_m5_moe_coal)
                        twin.go(plane_up_coal_jobs<M5ExpertShape, B * kTopK>(), 256, k_plane_up_coal<M5ExpertShape, B>, twin.plan_head, twin.plan_calls, tw.pool_a, tw.pool_b, twin.XF, twin.x_sums, twin.xn, twin.exp_hid);
                    else
                        twin.go(plane_up_jobs<M5ExpertShape, B * kTopK>(), 32, k_plane_up<M5ExpertShape, B>, twin.plan_head, twin.plan_calls, tw.pool_a, tw.pool_b, twin.XF, twin.x_sums, twin.xn, twin.exp_hid);
                    twin.go(B * kTopK * B, 256, k_plane_mid_256_m5, twin.plan_head, twin.plan_calls, twin.exp_hid, twin.HF, twin.h_sums, twin.hn, kExpHidden, kExpHidden, B, kRelu2Clamp, 1);
                    if (g_m5_moe_coal)
                        twin.go(plane_down_coop_coal_jobs<M5ExpertShape, 8>(), 8 * 32, k_plane_down_coop_coal<M5ExpertShape, B, 8, false, true>, twin.plan_head, twin.plan_calls, tw.pool_a, tw.pool_b, twin.HF, twin.h_sums, twin.hn, twin.gain, twin.moe_out);
                    else
                        twin.go(kLatent / 32, 8 * 32, k_plane_down_coop<M5ExpertShape, B, 8>, twin.plan_head, twin.plan_calls, tw.pool_a, tw.pool_b, twin.HF, twin.h_sums, twin.hn, twin.gain, twin.moe_out);
                } else {
                    twin.go(1, 32, k_zero_f32_m5, twin.moe_out, B * kLatent);
                }
                send(1, site_base + kWireSiteMoeOut, twin.moe_out, B * kLatent);
                recv(0, site_base + kWireSiteMoeOut, hub.twin_moe_rx, B * kLatent);
                hub.go(1, 32, k_wait_host_m5, hub.cold_flag, tag, 100000000u, hub.wait_status);
#ifndef FORGE_LANES
                cpu_worker->wait();
                if (!cpu_worker->err.empty()) quit(cpu_worker->err.c_str(), 4);
                if (verbose) {
                    std::printf("STAGE moe_cpu_done block=%d cold_exp=%llu pairs=%llu ram=%llu ssd=%llu folded=%d\n",
                                bi, (unsigned long long) cpu_stats.cold_experts,
                                (unsigned long long) cpu_stats.cold_pairs,
                                (unsigned long long) cpu_stats.ram_hits,
                                (unsigned long long) cpu_stats.ssd_reads,
                                cpu.last_folded());
                    std::fflush(stdout);
                }
#else
                std::memcpy(hub.twin_moe_rx, twin.moe_out, sizeof(float) * B * kLatent);
#endif
                hub.go((B * kLatent + 255) / 256, 256, k_combine_moe_m5, hub.moe_out, hub.twin_moe_rx, hub.cpu_moe_rx, hub.moe_sum, B * kLatent, kRoutedScale);
            }

            if (spec.mixer == Mixer::Gdp) {
                send(0, site_base + kWireSiteXa, hub.xa, B * kDim);
                recv(1, site_base + kWireSiteXa, twin.xa, B * kDim);
#ifdef FORGE_LANES
                std::memcpy(twin.xa, hub.xa, sizeof(float) * B * kDim);
#endif
                hub.go((hub.gdp_nh * kGdpRows + 3) / 4, 128, k_gemv_bf16_m5, hw.gdp_qkvgb, hub.xa, hub.proj, hub.gdp_nh * kGdpRows, kDim, B, kDim, hub.gdp_nh * kGdpRows, 0);
                hub.go(hub.gdp_nh, 256, k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>, hub.proj, hw.gdp_cw, hw.gdp_H, hw.gdp_S, hw.gdp_H, hw.gdp_S, hw.gdp_alog, hw.gdp_dtb, hw.gdp_onorm, hub.o_gdp, hub.gdp_nh, B, hub.gdp_nh * kGdpRows, kGdpHeads * kGdpVDim, hub.gdp_h0 * kGdpVDim, kNormEps);

                twin.go((twin.gdp_nh * kGdpRows + 3) / 4, 128, k_gemv_bf16_m5, tw.gdp_qkvgb, twin.xa, twin.proj, twin.gdp_nh * kGdpRows, kDim, B, kDim, twin.gdp_nh * kGdpRows, 0);
                twin.go(twin.gdp_nh, 256, k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>, twin.proj, tw.gdp_cw, tw.gdp_H, tw.gdp_S, tw.gdp_H, tw.gdp_S, tw.gdp_alog, tw.gdp_dtb, tw.gdp_onorm, twin.o_gdp, twin.gdp_nh, B, twin.gdp_nh * kGdpRows, twin.gdp_nh * kGdpVDim, 0, kNormEps);

                send(1, site_base + kWireSiteGdpO, twin.o_gdp, B * twin.gdp_nh * kGdpVDim);
                recv(0, site_base + kWireSiteGdpO, hub.o_twin_rx, B * twin.gdp_nh * kGdpVDim);
#ifdef FORGE_LANES
                std::memcpy(hub.o_twin_rx, twin.o_gdp, sizeof(float) * B * twin.gdp_nh * kGdpVDim);
#endif
                hub.go(B, 256, k_splice_gdp_m5, (const u32*) hub.o_twin_rx, (u32*) hub.o_gdp,
                       twin.gdp_nh * kGdpVDim, kGdpHeads * kGdpVDim, hub.gdp_nh * kGdpVDim, B);
                hub.go((kDim + 3) / 4, 128, k_gemv_bf16_m5, hw.gdp_wo, hub.o_gdp, hub.u, kDim, kGdpHeads * kGdpVDim, B, kGdpHeads * kGdpVDim, kDim, 0);
            } else {
                hub.go((4096 + 256 + 256) / 4, 128, k_gemv_fp8_qkv_m5,
                       hw.aq, hw.aq_s, hw.ak, hw.ak_s, hw.av, hw.av_s,
                       hub.xa, hub.q, hub.kv, 4096, 256, kDim, B, kDim);
                hub.go(B, 256, k_ln_m5, hub.xa, hub.iqin, hw.iqn_w, hw.iqn_b, kDim, B, kDim, kDim, kIdxEps);
                hub.go(512 / 4, 128, k_gemv_fp8_m5, hw.iq, hw.iq_s, hub.iqin, hub.iqv, 512, kDim, B, kDim, 512, 0, 0, 0.f);
                hub.go((128 / 4) + 1, 128, k_gemv_bf16_dual_m5,
                       hw.ik, hw.iwproj, hub.xa, hub.ikwv, hub.ikwv,
                       128, 4, kDim, B, kDim, 132, 0, 132, 128);
                hub.go(B, 256, k_ln_m5, hub.ikwv, hub.iknv, hw.ikn_w, hw.ikn_b, 128, B, 132, 128, kIdxEps);
                hub.go(B, 256, k_kvstore_m5, hub.kv, hub.iknv, hw.K, hw.V, hw.IK, B, pos0, 512, 128, kHeadDim, kIdxDim);
                if (pos0 + B > kIdxTopK) {
                    const int gx = (pos0 + B + 255) / 256;
                    hub.go(B * gx, 256, k_idx_score_m5, hub.iqv, hub.ikwv + 128, hw.IK, hub.scores, B, 0, pos0, 512, 132, hub.max_ctx, gx, kIdxWScale);
                }
                hub.go(B, 256, k_idx_select_m5, hub.scores, hub.sel, hub.nsel, B, 0, pos0, hub.max_ctx, kIdxTopK);
                hub.go(B * kAttnHeads, 256, k_attn_m5, hub.q, hw.K, hw.V, hub.sel, hub.nsel, hub.ao, B, 0, 4096, 4096, kIdxTopK, kAttnHeads, kAttnScale);
                hub.go(kDim / 4, 128, k_gemv_fp8_m5, hw.ao, hw.ao_s, hub.ao, hub.u, kDim, 4096, B, 4096, kDim, 0, 0, 0.f);
            }

            hub.go(B, 256, k_write_m5, hub.R, hub.u, hub.u,
                   hw.mx_write[0], hw.mx_write[1], hw.mx_write[2],
                   hw.mx_retain[0], hw.mx_retain[1], hw.mx_retain[2],
                   kDim, B, 0);

            if (spec.ffn == Ffn::None) continue;

            hub.go(B, 256, k_read_m5, hub.R, hub.xf, hw.ff_norm, hub.xf, hw.ff_norm,
                   hw.ff_read[0], hw.ff_read[1], hw.ff_read[2],
                   0.f, 0.f, 0.f,
                   kDim, B, 0, kNormEps);
            if (spec.ffn == Ffn::Dense) {
                hub.go((kFfnHidden + 3) / 4, 128, k_gemv_fp8_m5, hw.d1, hw.d1_s, hub.xf, hub.hid, kFfnHidden, kDim, B, kDim, kFfnHidden, 0, 1, kRelu2Clamp);
                hub.go((kDim + 3) / 4, 128, k_gemv_fp8_m5, hw.d2, hw.d2_s, hub.hid, hub.f1, kDim, kFfnHidden, B, kFfnHidden, kDim, 0, 0, 0.f);
                hub.go(B, 256, k_write_m5, hub.R, hub.f1, hub.f1,
                       hw.ff_write[0], hw.ff_write[1], hw.ff_write[2],
                       hw.ff_retain[0], hw.ff_retain[1], hw.ff_retain[2],
                       kDim, B, 0);
            } else {
                hub.go((kExpHidden + 3) / 4, 128, k_gemv_fp8_m5, hw.sw1, hw.sw1_s, hub.xf, hub.hid, kExpHidden, kDim, B, kDim, kExpHidden, 0, 1, kRelu2Clamp);
                hub.go((kDim + 3) / 4, 128, k_gemv_fp8_m5, hw.sw2, hw.sw2_s, hub.hid, hub.sh, kDim, kExpHidden, B, kExpHidden, kDim, 0, 0, 0.f);
                hub.go(B, 256, k_rms_m5, hub.moe_sum, hub.pn, hw.exp_upnorm, kLatent, B, kLatent, kLatent, kNormEps);
                hub.go((kDim + 3) / 4, 128, k_gemv_bf16_m5, hw.exp_up, hub.pn, hub.f1, kDim, kLatent, B, kLatent, kDim, 0);
                hub.go(B, 256, k_write_m5, hub.R, hub.f1, hub.sh,
                       hw.ff_write[0], hw.ff_write[1], hw.ff_write[2],
                       hw.ff_retain[0], hw.ff_retain[1], hw.ff_retain[2],
                       kDim, B, 1);
            }
        }

        if (want_head && hub.head && twin.head) {
            hub.go(B, 256, k_read_m5, hub.R, hub.xa, hub.out_norm, hub.xa, hub.out_norm,
                   hub.out_read[0], hub.out_read[1], hub.out_read[2],
                   0.f, 0.f, 0.f,
                   kDim, B, 0, kNormEps);
            send(0, kWireSiteHead, hub.xa, B * kDim);
            recv(1, kWireSiteHead, twin.xa, B * kDim);
#ifdef FORGE_LANES
            std::memcpy(twin.xa, hub.xa, sizeof(float) * B * kDim);
#endif
            hub.go((hub.head_rows + 3) / 4, 128, k_gemv_bf16_m5, hub.head, hub.xa, hub.logits, hub.head_rows, kDim, B, kDim, kVocab, 0);
            twin.go((twin.head_rows + 3) / 4, 128, k_gemv_bf16_m5, twin.head, twin.xa, hub.logits, twin.head_rows, kDim, B, kDim, kVocab, kHeadHub);
        }

#ifndef FORGE_LANES
        ck(hub.run.status);
        ck(twin.run.status);
        const auto v = relay.verdict();
        if (!v.known || !v.ok) {
            std::printf("relay verdict failed: known=%d why=%u chunk=%u site=%u\n", (int) v.known, v.why, v.chunk, v.site);
            quit("peer handoff failed", 4);
        }
#endif
        if (logits_out && want_head) {
            hub.mem.take(logits_out, hub.logits, sizeof(float) * B * kVocab);
        }
    }
};

struct Cli {
    std::string pack_dir;
    std::string prompt_file;
    std::string ids_file;
    std::string embed_file;
    std::string want_file;
    std::string dump_ref_file;
    std::string out_file;
    int layers = kBlocks;
    int max_ctx = 4096;
    int tokens = 0;
    int max_vram_experts = 64;
    int cpu_threads = 8;
    float plane_cut = 0.0f;
    bool cold_cpu_only = false;
    bool check_only = false;
};

int run_main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    Cli opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) quit("missing flag value", 1);
            return argv[++i];
        };
        if (a == "--pack") opt.pack_dir = next();
        else if (a == "--prompt") opt.prompt_file = next();
        else if (a == "--ids") opt.ids_file = next();
        else if (a == "--embed") opt.embed_file = next();
        else if (a == "--want") opt.want_file = next();
        else if (a == "--dump-ref") opt.dump_ref_file = next();
        else if (a == "--out") opt.out_file = next();
        else if (a == "--layers") opt.layers = std::atoi(next().c_str());
        else if (a == "--ctx") opt.max_ctx = std::atoi(next().c_str());
        else if (a == "--tokens") opt.tokens = std::atoi(next().c_str());
        else if (a == "--max-vram-experts") opt.max_vram_experts = std::atoi(next().c_str());
        else if (a == "--cpu-threads") opt.cpu_threads = std::atoi(next().c_str());
        else if (a == "--plane-cut") opt.plane_cut = (float) std::atof(next().c_str());
        else if (a == "--cold-cpu-only") opt.cold_cpu_only = true;
        else if (a == "--check-only") opt.check_only = true;
        else quit(("unknown arg: " + a).c_str(), 1);
    }
    if (opt.pack_dir.empty()) {
        std::printf("real_mistral: --pack DIR required (AVX-VNNI=%d, blocks=%d, moe=%d, planeA=%u, planeB=%u)\n",
                    (int) CpuColdExpertPool<M5ExpertShape>::has_avxvnni(), kBlocks, kMoeBlocks, kPlaneABytes, kPlaneBBytes);
        return opt.check_only ? 0 : 1;
    }

    if (opt.layers < 1 || opt.layers > kBlocks) quit("bad --layers", 1);
    if (opt.max_ctx < 1) quit("bad --ctx", 1);
    if (opt.tokens < 0) quit("bad --tokens", 1);
    if (!opt.dump_ref_file.empty() && opt.ids_file.empty()) quit("--dump-ref requires --ids", 1);
    if (opt.check_only) {
        std::printf("CHECK_ONLY OK: avxvnni=%d pack=%s layers=%d\n",
                    (int) CpuColdExpertPool<M5ExpertShape>::has_avxvnni(), opt.pack_dir.c_str(), opt.layers);
        std::fflush(stdout);
        return 0;
    }

#ifndef FORGE_LANES
    watch.start();
    bus::Card cards[2];
    bus::select({3, 6}, cards);
#endif

    Side hub, twin;
    hub.hub = true;
    hub.gdp_h0 = 0;
    hub.gdp_nh = kGdpHubHeads;
    hub.head_rows = kHeadHub;
    twin.hub = false;
    twin.gdp_h0 = kGdpHubHeads;
    twin.gdp_nh = kGdpTwinHeads;
    twin.head_rows = kHeadTwin;
#ifndef FORGE_LANES
    hub.mem.card = cards[0];
    twin.mem.card = cards[1];
#endif

    Pack hp(opt.pack_dir + "/dense_hub.pack");
    Pack tp(opt.pack_dir + "/dense_twin.pack");
    auto read_meta = [&](Pack& p) {
        PackMeta meta{};
        char* dst = reinterpret_cast<char*>(&meta);
        for (size_t done = 0, bytes = sizeof(PackMeta); done < bytes;) {
            if (!p.more()) quit("the weight file is short", 2);
            const size_t part = std::min(p.left, bytes - done);
            std::memcpy(dst + done, p.host[p.now].data() + p.at, part);
            done += part;
            p.at += part;
            p.left -= part;
        }
        return meta;
    };
    const PackMeta hmeta = read_meta(hp);
    const PackMeta tmeta = read_meta(tp);
    if (std::memcmp(hmeta.magic, kPackMagic, 8) != 0 || std::memcmp(tmeta.magic, kPackMagic, 8) != 0) quit("bad pack magic", 2);
    const int use_layers = std::min<int>(opt.layers, (int) hmeta.blocks);

    load_block_weights(hub, hp, use_layers, opt.max_ctx, hmeta);
    load_block_weights(twin, tp, use_layers, opt.max_ctx, tmeta);
    alloc_scratch<1>(hub, opt.max_ctx);
    alloc_scratch<1>(twin, opt.max_ctx);
    std::printf("loaded %d layers in 32 MB buffered reads (read %.2f s, write %.2f s), avxvnni=%d\n",
                use_layers, hp.reading + tp.reading, hp.writing + tp.writing,
                (int) CpuColdExpertPool<M5ExpertShape>::has_avxvnni());

#ifndef FORGE_LANES
    load_vram_experts(hub, twin, opt.pack_dir + "/experts_a.bin", opt.pack_dir + "/experts_b.bin",
                      opt.pack_dir + "/rank.bin", use_layers, (int) hmeta.experts_per_block,
                      opt.max_vram_experts, opt.cold_cpu_only);
    bus::bind(cards[0]);
    ck(hipStreamCreate(&hub.run.stream));
    bus::bind(cards[1]);
    ck(hipStreamCreate(&twin.run.stream));
    forge::relay::Relay relay;
    if (!relay.open({cards[0].dev, hub.run.stream, nullptr}, {cards[1].dev, twin.run.stream, nullptr}, kWireSitesTotal, 16ull * kDim * 4))
        quit("PeerChannel relay open failed", 4);
    std::printf("PeerChannel link: %s\n", relay.channel().direct() ? "direct P2P" : "coherent host fallback");
#endif

    std::vector<float> embed_row(kDim, 0.01f);
    stage_log("cpu_pool_init", (int) hmeta.experts_per_block);
    CpuColdExpertPool<M5ExpertShape> cpu((int) hmeta.experts_per_block, opt.cpu_threads, 0, 0,
                                         opt.pack_dir + "/experts_a.bin", opt.pack_dir + "/experts_b.bin");
    u32 epoch = 1u;
    const bool want_head = (use_layers == kBlocks && hmeta.head_hub > 0 && hub.head != nullptr && twin.head != nullptr);
    std::vector<float> logits(want_head ? kVocab : 0);

    if (!opt.ids_file.empty()) {
        const std::vector<int32_t> ids = read_i32_file(opt.ids_file, "--ids");
        if (ids.empty()) quit("empty --ids file", 1);
        const int n_tokens = opt.tokens > 0 ? opt.tokens : (int) ids.size();
        if (n_tokens < 1 || n_tokens > (int) ids.size()) quit("--tokens out of --ids range", 1);
        if (n_tokens > opt.max_ctx) quit("--tokens exceeds --ctx", 1);
        if (!opt.dump_ref_file.empty() && !want_head) quit("--dump-ref requires LM head (full 40-block pack)", 1);

        std::vector<uint8_t> is_want(n_tokens, 0);
        const bool has_want = !opt.want_file.empty();
        if (has_want) {
            const std::vector<int32_t> want_ids = read_i32_file(opt.want_file, "--want");
            for (int32_t p : want_ids) {
                if (p >= 0 && p < n_tokens) is_want[(size_t) p] = 1;
            }
        } else if (!opt.dump_ref_file.empty()) {
            is_want.assign((size_t) n_tokens, 1);
        }

        const std::string embed_path = opt.embed_file.empty() ? (opt.pack_dir + "/embed.bin") : opt.embed_file;
        int fd_emb = -1;
        if (_sopen_s(&fd_emb, embed_path.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0))
            quit(("cannot open embed.bin: " + embed_path).c_str(), 2);
        const int64_t emb_size = _filelengthi64(fd_emb);
        if (emb_size <= 0 || (emb_size % ((int64_t) kDim * 2)) != 0) {
            _close(fd_emb);
            quit("bad embed.bin size", 2);
        }

        FILE* ref_out = nullptr;
        std::vector<int32_t> ref_ix;
        std::vector<float> ref_lp;
        if (!opt.dump_ref_file.empty()) {
            ref_out = std::fopen(opt.dump_ref_file.c_str(), "wb");
            if (!ref_out) {
                _close(fd_emb);
                quit(("cannot open --dump-ref: " + opt.dump_ref_file).c_str(), 2);
            }
            ref_ix.resize(kVocab);
            ref_lp.resize(kRefTopK);
        }
        std::ofstream out_stream;
        if (!opt.out_file.empty()) {
            out_stream.open(opt.out_file, std::ios::binary);
            if (!out_stream) {
                if (ref_out) std::fclose(ref_out);
                _close(fd_emb);
                quit(("cannot open --out: " + opt.out_file).c_str(), 2);
            }
        }

        bool has_moe = false;
        for (int bi = 0; bi < use_layers; ++bi) {
            if (kBlockSpecs[bi].ffn == Ffn::Moe) {
                has_moe = true;
                break;
            }
        }
#ifndef FORGE_LANES
        CpuBlockWorker worker(hub, twin, cpu, opt.plane_cut, has_moe);
#endif
        (void) has_moe;
        std::vector<uint16_t> emb_tmp(kDim);
        std::vector<float> res_tmp(kRes);
        int dumped = 0;
        int out_rows = 0;
        g_m5_moe_coal = m5_env_flag("FORGE_M5_MOE_COAL", true);
        stage_log("multi_begin", n_tokens);
        const double t0 = wall_s();
        for (int pos = 0; pos < n_tokens; ++pos) {
            watch.at("forward_tok", pos, 600.0);
            read_bf16_embed_row(fd_emb, emb_size, ids[(size_t) pos], embed_row.data(), emb_tmp.data());
            const bool need_ref = (ref_out != nullptr) && is_want[(size_t) pos] != 0;
            const bool need_head = want_head && (need_ref || (pos == n_tokens - 1 && out_stream.is_open()));
#ifndef FORGE_LANES
            ForwardPass<1>{hub, twin, relay, cpu, use_layers, pos, opt.plane_cut, &epoch, false, &worker}
                .run(embed_row.data(), need_head, need_head ? logits.data() : nullptr);
#else
            ForwardPass<1>{hub, twin, cpu, use_layers, pos, opt.plane_cut, &epoch, false}
                .run(embed_row.data(), need_head, need_head ? logits.data() : nullptr);
#endif
            if (need_ref) {
                const int32_t next_tok = (pos + 1 < (int) ids.size()) ? ids[(size_t) pos + 1] : -1;
                write_ref_record(ref_out, pos, next_tok, logits.data(), kVocab, ref_ix, ref_lp);
                ++dumped;
            }
            if (out_stream.is_open()) {
                if (want_head) {
                    if (pos == n_tokens - 1) {
                        out_stream.write((const char*) logits.data(), (std::streamsize) (logits.size() * sizeof(float)));
                        ++out_rows;
                    }
                } else if ((has_want && is_want[(size_t) pos] != 0) || (!has_want && pos == n_tokens - 1)) {
                    hub.mem.take(res_tmp.data(), hub.R, res_tmp.size() * sizeof(float));
                    out_stream.write((const char*) res_tmp.data(), (std::streamsize) (res_tmp.size() * sizeof(float)));
                    ++out_rows;
                }
            }
            if (need_ref || pos + 1 == n_tokens || ((pos + 1) % 64) == 0) {
                std::printf("PROGRESS pos=%d/%d dumped=%d elapsed_s=%.2f\n", pos + 1, n_tokens, dumped, wall_s() - t0);
                std::fflush(stdout);
            }
        }
        if (ref_out) std::fclose(ref_out);
        _close(fd_emb);
        if (out_stream.is_open() && !out_stream) quit("output write failed", 2);
        const double ms = (wall_s() - t0) * 1000.0;
        std::printf("REAL_MISTRAL MULTI DONE: layers=%d tokens=%d ctx=%d dumped=%d out_rows=%d time_ms=%.3f\n",
                    use_layers, n_tokens, opt.max_ctx, dumped, out_rows, ms);
        if (!opt.out_file.empty()) std::printf("WROTE %s\n", opt.out_file.c_str());
        if (!opt.dump_ref_file.empty()) std::printf("WROTE_REF %s (%d records)\n", opt.dump_ref_file.c_str(), dumped);
        std::fflush(stdout);
        return 0;
    }

    if (!opt.prompt_file.empty()) {
        std::ifstream pf(opt.prompt_file, std::ios::binary);
        if (!pf.read((char*) embed_row.data(), embed_row.size() * sizeof(float))) quit("prompt read failed", 2);
    }
    stage_log("forward_begin", use_layers);
    const double t0 = wall_s();
#ifndef FORGE_LANES
    ForwardPass<1>{hub, twin, relay, cpu, use_layers, 0, opt.plane_cut, &epoch}.run(embed_row.data(), want_head, want_head ? logits.data() : nullptr);
#else
    ForwardPass<1>{hub, twin, cpu, use_layers, 0, opt.plane_cut, &epoch}.run(embed_row.data(), want_head, want_head ? logits.data() : nullptr);
#endif
    const double ms = (wall_s() - t0) * 1000.0;
    std::printf("REAL_MISTRAL PASS DONE: layers=%d time_ms=%.3f\n", use_layers, ms);
    std::fflush(stdout);
    if (!opt.out_file.empty()) {
        stage_log("write_out");
        std::ofstream out(opt.out_file, std::ios::binary);
        if (want_head) {
            out.write((const char*) logits.data(), logits.size() * sizeof(float));
        } else {
            std::vector<float> res(kRes);
            hub.mem.take(res.data(), hub.R, res.size() * sizeof(float));
            out.write((const char*) res.data(), res.size() * sizeof(float));
        }
        if (!out) quit("output write failed", 2);
        std::printf("WROTE %s\n", opt.out_file.c_str());
        std::fflush(stdout);
    }
    return 0;
}
#endif

}

#ifndef FORGE_LANES
namespace forge::ops {
template __global__ void k_route<forge::mistral::kExperts, forge::mistral::kTopK, 1, 1, Score::Sigmoid>(const float*, const float*, const float*, u32*, float*);
template __global__ void k_plan<forge::mistral::kExperts, forge::mistral::kTopK, 1>(const u32*, const u32*, const float*, PlanHead*, PlaneCall*, u32*, float*, float);
template __global__ void k_plane_up<forge::mistral::ops::M5ExpertShape, 1>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, float*);
template __global__ void k_plane_down_coop<forge::mistral::ops::M5ExpertShape, 1, 8>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, const float*, float*);
template __global__ void k_plane_up_coal<forge::mistral::ops::M5ExpertShape, 1>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, float*);
template __global__ void k_plane_down_coop_coal<forge::mistral::ops::M5ExpertShape, 1, 8, false, true>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, const float*, float*);
}
namespace forge::mistral::ops {
template __global__ void k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>(const float*, const float*, const float*, const float*, float*, float*, const float*, const float*, const float*, float*, int, int, int, int, int, float);
}
#endif

int main(int argc, char** argv) {
#ifndef __HIP_DEVICE_COMPILE__
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::set_terminate([] {
        std::fprintf(stderr, "TERMINATE: unhandled exception or std::terminate\n");
        std::printf("TERMINATE: unhandled exception or std::terminate\n");
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(99);
    });
    int rc = 1;
    try {
        rc = forge::mistral::run_main(argc, argv);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", ex.what());
        std::printf("UNHANDLED EXCEPTION: %s\n", ex.what());
        std::fflush(stdout);
        std::fflush(stderr);
        rc = 98;
    } catch (...) {
        std::fprintf(stderr, "UNHANDLED EXCEPTION: unknown\n");
        std::printf("UNHANDLED EXCEPTION: unknown\n");
        std::fflush(stdout);
        std::fflush(stderr);
        rc = 98;
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(rc);
#else
    (void) argc;
    (void) argv;
    return 0;
#endif
}
