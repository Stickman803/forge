#define FORGE_WHOLE_PASS 1
#include "models/mistral5/mistral_kernels.cuh"
#include "models/mistral5/mistral_parts.cuh"
#include "models/mistral5/mistral_mtp.cuh"
#include "models/mistral5/mistral_prefill.cuh"
#include "models/mistral5/mistral_steps.cuh"
#if !defined(FORGE_LANES) && !defined(__HIP_DEVICE_COMPILE__)
#include "models/mistral5/cpu_cold_pool.hpp"
#include "core/cpu/chunk_lane.hpp"
#include "../mem/card_memory.hpp"
#include "../mem/expert_moves.hpp"
#include "../mem/expert_ring.hpp"
#include "../mem/tensor_file.hpp"
#include "pack_file.hpp"
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "core/pair_glimmer.cuh"
#ifndef FORGE_LANES
#include "core/bus_select.hpp"
#include "core/card_blocks.hpp"
#include "core/card_room.hpp"
#endif
#include "relay.hpp"
#include "forge_engine_hip_abi.h"
#if !defined(FORGE_LANES) && !defined(__HIP_DEVICE_COMPILE__)
#include "saved_chats.hpp"
#include "lent_drafter.hpp"
#endif

#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <immintrin.h>
#endif

namespace forge::mistral_dll {

using namespace forge::mistral;
using namespace forge::mistral::ops;
using forge::ops::f32x4;
using forge::ops::Grid;
using forge::ops::LaneMat;
using forge::ops::k_lane_rows;
using forge::ops::lane_groups;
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
using forge::ops::k_scout_bar;
using forge::ops::k_scout_tally;
using forge::ops::k_scout_trim;
using forge::ops::kTallyWords;
using forge::ops::k_scout_codes;
using forge::ops::k_scout_exact;
using forge::ops::k_scout_scan;
using forge::ops::k_scout_spread;
using forge::ops::k_scout_x;
using forge::ops::kScoutAux;
using forge::ops::kScoutBlur;
using forge::ops::kScoutMost;
using forge::ops::scout_teams;
using forge::ops::scout_words;
using forge::ops::ScoutMat;
using forge::ops::column_bytes;
using forge::ops::column_teams;
using forge::ops::ColumnMat;
using forge::ops::k_active_columns;
using forge::ops::k_columns_from_rows;

constexpr int kBatchMax = forge::pair::B;static_assert(kBatchMax == forge::mistral::ops::kMostRows);
constexpr int kSubBatch = 4;
[[maybe_unused]] constexpr int kTapLayers[kNumTaps] = {0, 10, 19, 29, 39};

#if !defined(FORGE_LANES) && !defined(__HIP_DEVICE_COMPILE__)
constexpr int kPage = 64;
constexpr int kCkptStride = 512;
constexpr size_t kMaxCkpts = 16;
constexpr int kDevCkptSlots = 2;
constexpr u32 kWaitHostTicks = 300000000u, kGateTicks = 100000000u;

#endif

__global__ void __launch_bounds__(256)
k_hold_m5([[maybe_unused]] u32* started, [[maybe_unused]] const u32* stop, [[maybe_unused]] u32 tag, [[maybe_unused]] u32 most) {
#ifndef FORGE_LANES
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __atomic_store_n(started, tag, __ATOMIC_RELEASE);
        __threadfence_system();
    }
    for (u32 i = 0; i < most && __atomic_load_n(stop, __ATOMIC_ACQUIRE) != tag; ++i) __builtin_amdgcn_s_sleep(20);
#endif
}

#ifndef FORGE_LANES
struct Post {
    const u32* payload;
    forge::tp::V *tx, *rx_stop;
    u32* ledger;
    u32 read, tag, site, words, flags, first, count;
};
FORGE_JOB void post_group(const Post& p, u32 group, forge::tp::LV* skip) {
    const u32 groups = forge::relay::groups_for(p.words), tid = threadIdx.x;
    const forge::relay::CardPort port{nullptr, p.rx_stop, forge::tp::Tx(p.tx), {}, p.ledger, p.payload, nullptr};
    if (!tid) {
        const bool no = port.dead(p.read) || port.halted(p.read);
        *skip = no;
        if (no) port.fail(p.read, forge::relay::kPeerStopped, p.tag, p.site);
    }
    __syncthreads();
    if (*skip) return;
#pragma nounroll
    for (u32 half = 0; half < 2u; ++half)
#pragma nounroll
        for (u32 i = (group * forge::relay::kTeam + half * 128u + tid) * 4u; i < p.words; i += groups * forge::relay::kTeam * 4u)
            (port.tx + i).store(forge::tp::v4{p.payload[i], i + 1 < p.words ? p.payload[i + 1] : 0, i + 2 < p.words ? p.payload[i + 2] : 0, i + 3 < p.words ? p.payload[i + 3] : 0});
    FENCE;
    __syncthreads();
    if (!tid) (port.tx + p.flags + group * forge::tp::kFlagStride).store(p.tag);
    FENCE;
}
template <forge::ops::Grid G>
__global__ void __launch_bounds__(128)
k_chunk_wide_post(const u32* payload, forge::tp::V* tx, forge::tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 site, u32 words, u32 flags, u32 first, u32 count,
                  const u32* W, const u32* S, const u32* X, const float* inv, float* Y, int cols, int stride, int col0, int T, int ys, int yoff, int add, float clamp) {
    __shared__ __attribute__((aligned(16))) forge::u32x4 slab[16][64];
    __shared__ float scale[64];
    if (blockIdx.x < count) {
        post_group({payload, tx, rx_stop, ledger, read, tag, site, words, flags, first, count}, first + blockIdx.x, (forge::tp::LV*) scale);
        return;
    }
    forge::mistral::ops::chunk_wide_job<G, forge::ops::Act::None>((int) (blockIdx.x - count), slab, scale, W, S, X, inv, Y, cols, stride, col0, T, ys, yoff, add, clamp);
}
#endif

__global__ void __launch_bounds__(256)
k_tap_gather_peer_m5(const float* src_taps_, const int* meta_, int n, float* dst_feats_) {
    constexpr int kFeat4 = kNumTaps * kDim / 4;
    const Gptr<const int> meta = uni_g(meta_);
    const Gptr<const f32x4> src = (Gptr<const f32x4>)uni_g(src_taps_);
    const Gptr<f32x4> dst = (Gptr<f32x4>)uni_g(dst_feats_);
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n * kFeat4) return;
    const int b = i / kFeat4;
    const int e = i % kFeat4;
    const int r = meta[320 + b];
    if (r < 0 || r >= kBatchMax) return;
    const f32x4 v = src[(size_t)r * (size_t)kFeat4 + (size_t)e];
#ifdef FORGE_LANES
    dst[(size_t)b * (size_t)kFeat4 + (size_t)e] = v;
#else
    forge::tp::st4((forge::tp::V*)(dst + (size_t)b * (size_t)kFeat4 + (size_t)e),
                   __builtin_bit_cast(forge::tp::v4, v));
#endif
}

__global__ void __launch_bounds__(32)
k_signal_flag_m5(unsigned int* flag_, unsigned int seq) {
#ifdef FORGE_LANES
    if (threadIdx.x == 0) *flag_ = seq;
#else
    if (threadIdx.x == 0) {
        FENCE;
        forge::tp::stv((forge::tp::V*)flag_, seq);
    }
#endif
}

__global__ void __launch_bounds__(256)
k_gdp_load_parent_m5(const float* liveH_, const float* liveS_, const float* stageH_, const float* stageS_,
                     float* tmpH_, float* tmpS_, const u32* anc_, int row, int h_elems, int s_elems) {
    const Gptr<const float> liveH = uni_g(liveH_), liveS = uni_g(liveS_);
    const Gptr<const float> stageH = uni_g(stageH_), stageS = uni_g(stageS_);
    const Gptr<float> tmpH = uni_g(tmpH_), tmpS = uni_g(tmpS_);
    const Gptr<const u32> anc = uni_g(anc_);
    const int r = rfl(row), he = rfl(h_elems), se = rfl(s_elems);
    const u32 mask = anc[r];
    int parent = -1;
    for (int j = r - 1; j >= 0; --j) {
        if ((mask >> j) & 1u) {
            parent = j;
            break;
        }
    }
    const Gptr<const float> srcH = parent < 0 ? liveH : (stageH + (size_t)parent * (size_t)he);
    const Gptr<const float> srcS = parent < 0 ? liveS : (stageS + (size_t)parent * (size_t)se);
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int stride = (int)gridDim.x * 256;
    if (((he | se) & 3) == 0) {
        const int he4 = he >> 2, se4 = se >> 2;
        for (int idx = i; idx < he4; idx += stride) ((Gptr<f32x4>)tmpH)[idx] = ((Gptr<const f32x4>)srcH)[idx];
        for (int idx = i; idx < se4; idx += stride) ((Gptr<f32x4>)tmpS)[idx] = ((Gptr<const f32x4>)srcS)[idx];
    } else {
        for (int idx = i; idx < he; idx += stride) tmpH[idx] = srcH[idx];
        for (int idx = i; idx < se; idx += stride) tmpS[idx] = srcS[idx];
    }
}

__global__ void __launch_bounds__(256)
k_gdp_commit_last_m5(const float* stageH_, const float* stageS_, float* liveH_, float* liveS_,
                     int row, int h_elems, int s_elems) {
    const Gptr<const float> stageH = uni_g(stageH_), stageS = uni_g(stageS_);
    const Gptr<float> liveH = uni_g(liveH_), liveS = uni_g(liveS_);
    const int r = rfl(row), he = rfl(h_elems), se = rfl(s_elems);
    const Gptr<const float> srcH = stageH + (size_t)r * (size_t)he;
    const Gptr<const float> srcS = stageS + (size_t)r * (size_t)se;
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int stride = (int)gridDim.x * 256;
    if (((he | se) & 3) == 0) {
        const int he4 = he >> 2, se4 = se >> 2;
        for (int idx = i; idx < he4; idx += stride) ((Gptr<f32x4>)liveH)[idx] = ((Gptr<const f32x4>)srcH)[idx];
        for (int idx = i; idx < se4; idx += stride) ((Gptr<f32x4>)liveS)[idx] = ((Gptr<const f32x4>)srcS)[idx];
    } else {
        for (int idx = i; idx < he; idx += stride) liveH[idx] = srcH[idx];
        for (int idx = i; idx < se; idx += stride) liveS[idx] = srcS[idx];
    }
}

__global__ void __launch_bounds__(256)
k_save_gdp_ckpt_all_m5(const unsigned long long* liveH_ptrs_, const unsigned long long* liveS_ptrs_,
                       float* ckptH_, float* ckptS_, int gdp_layers, int h_elems, int s_elems) {
    const int g = rfl((int)blockIdx.x) / 32;
    const int part = rfl((int)blockIdx.x) % 32;
    if (g >= rfl(gdp_layers)) return;
    const int he = rfl(h_elems), se = rfl(s_elems);
    const Gptr<const float> srcH = (Gptr<const float>)(uintptr_t)((Gptr<const unsigned long long>)liveH_ptrs_)[g];
    const Gptr<const float> srcS = (Gptr<const float>)(uintptr_t)((Gptr<const unsigned long long>)liveS_ptrs_)[g];
    const Gptr<float> dstH = uni_g(ckptH_) + (size_t)g * (size_t)he;
    const Gptr<float> dstS = uni_g(ckptS_) + (size_t)g * (size_t)se;
    const int base = part * 256 + (int)threadIdx.x;
    if (((he | se) & 3) == 0) {
        const int he4 = he >> 2, se4 = se >> 2;
        for (int idx = base; idx < he4; idx += 8192) ((Gptr<f32x4>)dstH)[idx] = ((Gptr<const f32x4>)srcH)[idx];
        for (int idx = base; idx < se4; idx += 8192) ((Gptr<f32x4>)dstS)[idx] = ((Gptr<const f32x4>)srcS)[idx];
    } else {
        for (int idx = base; idx < he; idx += 8192) dstH[idx] = srcH[idx];
        for (int idx = base; idx < se; idx += 8192) dstS[idx] = srcS[idx];
    }
}

__global__ void __launch_bounds__(256)
k_load_gdp_ckpt_all_m5(const float* ckptH_, const float* ckptS_,
                       const unsigned long long* liveH_ptrs_, const unsigned long long* liveS_ptrs_,
                       int gdp_layers, int h_elems, int s_elems) {
    const int g = rfl((int)blockIdx.x) / 32;
    const int part = rfl((int)blockIdx.x) % 32;
    if (g >= rfl(gdp_layers)) return;
    const int he = rfl(h_elems), se = rfl(s_elems);
    const Gptr<const float> srcH = uni_g(ckptH_) + (size_t)g * (size_t)he;
    const Gptr<const float> srcS = uni_g(ckptS_) + (size_t)g * (size_t)se;
    const Gptr<float> dstH = (Gptr<float>)(uintptr_t)((Gptr<const unsigned long long>)liveH_ptrs_)[g];
    const Gptr<float> dstS = (Gptr<float>)(uintptr_t)((Gptr<const unsigned long long>)liveS_ptrs_)[g];
    const int base = part * 256 + (int)threadIdx.x;
    if (((he | se) & 3) == 0) {
        const int he4 = he >> 2, se4 = se >> 2;
        for (int idx = base; idx < he4; idx += 8192) ((Gptr<f32x4>)dstH)[idx] = ((Gptr<const f32x4>)srcH)[idx];
        for (int idx = base; idx < se4; idx += 8192) ((Gptr<f32x4>)dstS)[idx] = ((Gptr<const f32x4>)srcS)[idx];
    } else {
        for (int idx = base; idx < he; idx += 8192) dstH[idx] = srcH[idx];
        for (int idx = base; idx < se; idx += 8192) dstS[idx] = srcS[idx];
    }
}

#if !defined(FORGE_LANES) && !defined(__HIP_DEVICE_COMPILE__)


[[noreturn]] inline void pack_fail(const char* what, int) {
    throw std::runtime_error(what ? std::string(what) : std::string("pack read failed"));
}

class MistralEmbedTable {
  public:
    void load(const std::string& pack_dir, const std::string& model_dir) {
        const std::string p1 = pack_dir + "/embed.bin";
        const std::string p2 = model_dir + "/embed.bin";
        if (_access(p1.c_str(), 0) == 0) {
            load_bin(p1);
            return;
        }
        if (_access(p2.c_str(), 0) == 0) {
            load_bin(p2);
            return;
        }
        if (try_load_safetensors(model_dir)) return;
        throw std::runtime_error("missing Mistral 5 embeddings (embed.bin or tok_embeddings.weight in safetensors)");
    }

    bool loaded() const { return !bf16_.empty(); }

    std::unordered_map<int32_t, const float*> pictures;

    void embed_row(int32_t token_id, float* out) const {
        if (const auto at = pictures.find(token_id); token_id < 0 && at != pictures.end()) {
            std::memcpy(out, at->second, static_cast<size_t>(kDim) * sizeof(float));
            return;
        }
        if (!loaded()) throw std::logic_error("Mistral 5 embedding table not loaded");
        if (token_id < 0 || token_id >= kVocab) throw std::out_of_range("token id out of vocab range");
        const uint16_t* src = bf16_.data() + static_cast<size_t>(token_id) * static_cast<size_t>(kDim);
        for (int d = 0; d < kDim; ++d) {
            const uint32_t bits = static_cast<uint32_t>(src[d]) << 16;
            std::memcpy(out + d, &bits, sizeof(float));
        }
    }

  private:
    std::vector<uint16_t> bf16_;

    void load_bin(const std::string& path) {
        constexpr size_t kBytes = static_cast<size_t>(kVocab) * static_cast<size_t>(kDim) * sizeof(uint16_t);
        int fd = -1;
        if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) {
            throw std::runtime_error("cannot open embed.bin: " + path);
        }
        try {
            const int64_t len = _filelengthi64(fd);
            if (len != static_cast<int64_t>(kBytes)) {
                throw std::runtime_error("embed.bin size mismatch: " + path);
            }
            bf16_.resize(static_cast<size_t>(kVocab) * static_cast<size_t>(kDim));
            forge::read_span(fd, 0, bf16_.data(), kBytes, path.c_str());
        } catch (...) {
            _close(fd);
            throw;
        }
        _close(fd);
    }

    bool try_load_safetensors(const std::string& model_dir) {
        std::vector<std::filesystem::path> shards;
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(model_dir, ec))
            if (const std::string name = ent.path().filename().string(); ent.is_regular_file() && name.starts_with("consolidated-") && name.ends_with(".safetensors")) shards.push_back(ent.path());
        std::sort(shards.begin(), shards.end());
        for (const auto& shard : shards) {
            forge::TensorFile file;
            file.open(shard.string());
            if (!file.has("tok_embeddings.weight")) continue;
            const auto& t = file.get("tok_embeddings.weight");
            bf16_.resize(static_cast<size_t>(kVocab) * static_cast<size_t>(kDim));
            if (t.dtype != "BF16" || t.shape != std::vector<int64_t>{kVocab, kDim} || t.byte_size != bf16_.size() * sizeof(uint16_t)) throw std::runtime_error("unexpected tok_embeddings.weight shape or dtype");
            file.read_all("tok_embeddings.weight", bf16_.data());
            return true;
        }
        return false;
    }
};

[[maybe_unused]] static const bool unpacked = (forge::arena::habit = {0, 0}, true);
struct Memory : forge::CardMemory<> {
    size_t kv_bytes = 0;
    uint8_t* get_slots(size_t slots, size_t slot_bytes, size_t block, std::vector<uint32_t>& seat) {
        const size_t want = slots * slot_bytes, per = std::max<size_t>(1, block / slot_bytes), kept_at = kept.size();
        const forge::room::CardRoom before = forge::room::card_room(card.spec->bus);
        uint8_t* p = nullptr;
        seat.clear();
        if (block > 0) {
            std::vector<forge::room::SlotBlock> blocks;
            for (size_t have = 0; have < slots; have += per) {
                const size_t n = std::min(per, slots - have);
                blocks.push_back({reinterpret_cast<uintptr_t>(get<uint8_t>((n + 1) * slot_bytes)), n});
            }
            forge::room::Seating s = forge::room::seating(blocks, slot_bytes);
            if (s.seat.size() == slots) {
                p = reinterpret_cast<uint8_t*>(s.base);
                seat = std::move(s.seat);
                std::fprintf(stderr, "hip_mistral5 bus %d: experts, %.0f MiB on the card in %zu blocks\n", card.spec->bus, static_cast<double>(want) / 1048576.0, blocks.size());
            } else {
                std::fprintf(stderr, "hip_mistral5 bus %d: %zu blocks lie too far apart, taking one\n", card.spec->bus, blocks.size());
                free_from(kept_at, pinned.size());
            }
        }
        if (!p) p = get<uint8_t>(want);
        const uint64_t away = forge::room::not_on_card(before, forge::room::card_room(card.spec->bus), want);
        if (away) std::fprintf(stderr, "hip_mistral5 bus %d: Windows put %.0f of %.0f MiB in ordinary memory, this engine will be slow\n", card.spec->bus,
                               static_cast<double>(away) / 1048576.0, static_cast<double>(want) / 1048576.0);
        std::fflush(stderr);
        return p;
    }
    template <class T> T* get_kv(size_t n) {
        kv_bytes += n * sizeof(T);
        return get<T>(n, forge::arena::Tier::state);
    }
};

struct Loan {
    Memory own;
    Loan(Memory& from, size_t kept_at, size_t pinned_at) { own.lend_from(from, kept_at, pinned_at); }
};

struct LaunchTimes {
    struct Row {
        const void* kernel = nullptr;
        int blocks = 0, card = 0, rows = 0;
        int64_t n = 0;
        double ms = 0;
    };
    struct Open {
        hipEvent_t from, to;
        const void* kernel;
        int blocks, card, rows;
    };
    bool on = std::getenv("FORGE_M5_TIMES") != nullptr;
    int rows = 0;
    std::vector<Row> all;
    std::vector<Open> open;
    void collect() {
        for (const Open& o : open) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, o.from, o.to) == hipSuccess) add(o.kernel, o.blocks, o.card, ms);
            (void)hipEventDestroy(o.from);
            (void)hipEventDestroy(o.to);
        }
        open.clear();
    }
    void add(const void* k, int blocks, int card, double ms) {
        for (Row& r : all) {
            if (r.kernel == k && r.blocks == blocks && r.card == card && r.rows == rows) {
                ++r.n;
                r.ms += ms;
                return;
            }
        }
        all.push_back({k, blocks, card, rows, 1, ms});
    }
};
inline LaunchTimes launch_times;

using StreamLaunch = forge::layer::Launch;

inline std::array<hipStream_t, 2> streams_beside(hipStream_t busy, void* on_card, size_t bytes) {
    constexpr int kTries = 8;
    int low = 0, high = 0;
    check_hip(hipDeviceGetStreamPriorityRange(&low, &high), "stream priorities");
    void *host = nullptr, *flags = nullptr, *flags_card = nullptr;
    check_hip(hipHostMalloc(&host, bytes, hipHostMallocDefault), "memory to try streams");
    check_hip(hipHostMalloc(&flags, 256, hipHostMallocCoherent | hipHostMallocMapped), "flags to try streams");
    check_hip(hipHostGetDevicePointer(&flags_card, flags, 0), "flags to try streams");
    std::memset(flags, 0, 256);
    volatile u32 *started = static_cast<u32*>(flags), *stop = started + 32;
    u32* const on = static_cast<u32*>(flags_card);
    hipEvent_t done = nullptr;
    check_hip(hipEventCreateWithFlags(&done, hipEventDisableTiming), "event to try streams");
    std::array<hipStream_t, 2> kept{};
    std::vector<hipStream_t> others;
    size_t have = 0;
    u32 tag = 0;
    const auto within = [](double seconds, auto&& ready) {
        for (const double from = now_seconds(); now_seconds() - from < seconds;)
            if (ready()) return true;
        return ready();
    };
    for (int i = 0; i < kTries && have < kept.size(); ++i) {
        hipStream_t s = nullptr;
        check_hip(hipStreamCreateWithPriority(&s, hipStreamNonBlocking, high), "stream to try");
        check_hip(hipMemcpyAsync(host, on_card, bytes, hipMemcpyDeviceToHost, s), "copy to try");
        check_hip(hipStreamSynchronize(s), "copy to try");
        ++tag;
        StreamLaunch run{busy};
        run(8, 256, k_hold_m5, on, on + 32, tag, 200000u);
        check_hip(run.status, "a pass to hold");
        (void)hipStreamQuery(busy);
        bool beside = false;
        if (within(0.5, [&] { return *started == tag; })) {
            check_hip(hipMemcpyAsync(host, on_card, bytes, hipMemcpyDeviceToHost, s), "copy to try");
            check_hip(hipEventRecord(done, s), "copy to try");
            beside = within(0.008, [&] { return hipEventQuery(done) == hipSuccess; });
        }
        *stop = tag;
        _mm_sfence();
        check_hip(hipStreamSynchronize(busy), "a pass to hold");
        check_hip(hipStreamSynchronize(s), "copy to try");
        if (beside) kept[have++] = s;
        else others.push_back(s);
    }
    for (hipStream_t s : others) (void)hipStreamDestroy(s);
    (void)hipEventDestroy(done);
    (void)hipHostFree(host);
    (void)hipHostFree(flags);
    if (have == 1) kept[1] = kept[0];
    return kept;
}

struct BlockWeights {
    LaneMat gdp, gdp_out, qkv, att_out, idx_q, route, up, ffn_in, ffn_out;
    ColumnMat ffn_columns;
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
    float* stage_H = nullptr;
    float* stage_S = nullptr;
    int gdp_idx = -1;

    u32 *aq = nullptr, *aq_s = nullptr;
    u32 *ak = nullptr, *ak_s = nullptr;
    u32 *av = nullptr, *av_s = nullptr;
    u32 *ao = nullptr, *ao_s = nullptr;
    float *iqn_w = nullptr, *iqn_b = nullptr;
    u32 *iq = nullptr, *iq_s = nullptr;
    u32* ik = nullptr;
    float *ikn_w = nullptr, *ikn_b = nullptr;
    u32* iwproj = nullptr;
    u32 *pool_K = nullptr, *pool_V = nullptr, *pool_IK = nullptr;
    u32 *cur_K = nullptr, *cur_V = nullptr, *cur_IK = nullptr;
    int global_idx = -1;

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
};

struct Program {
    static constexpr int kRing = 4;
    forge::steps::Book book;
    std::vector<forge::steps::Step> told;
    std::vector<Known> known;
    forge::steps::Step* host = nullptr;
    forge::steps::Step* card = nullptr;
    forge::steps::Board* board = nullptr;
    forge::steps::Marks* marks = nullptr;
    u32 *peer = nullptr, *ram = nullptr;
    struct Stow {
        static constexpr int kWays = kSubBatch + 1;
        forge::steps::Step *host = nullptr, *card = nullptr;
        forge::steps::Board* board = nullptr;
        u32 *h_order = nullptr, *d_order = nullptr, *order = nullptr;
        u32 *h_go = nullptr, *d_go = nullptr;
        u32 key = 0, round = 0;
        int parts = 1;
        std::array<std::array<u32, 2 * kOrderSize>, kWays> ways{};
    };
    Stow pass, draft;
    Stow* stow = nullptr;
    int way = 0;
    u32 round = 0;
    bool awake = true;
    int turn = 0, groups = 80, rows = 0, tag = 0, eager = 30;
    bool on = false;

    mutable Known lately[64] = {};
    u32 find(const void* kernel) const {
        const size_t at = (reinterpret_cast<uintptr_t>(kernel) >> 4) % std::size(lately);
        Known& last = lately[at];
        if (last.kernel == kernel) return last.op;
        for (const Known& k : known)
            if (k.kernel == kernel) {
                last = k;
                return k.op;
            }
        return kNoOp;
    }
};

struct StepTimes {
    struct Row {
        u32 slot = 0, op = 0, jobs = 0, n = 0;
        double claim = 0, pass = 0, end = 0, busy = 0;
    };
    const char* path = std::getenv("FORGE_M5_MARKS");
    std::map<std::pair<int, int>, std::vector<Row>> all;
    bool off = false;
    void add(int rows, int card, const std::vector<forge::steps::Step>& steps, const forge::steps::Marks& m) {
        std::vector<Row>& t = all[{rows, card}];
        if (t.size() != steps.size()) t.assign(steps.size(), Row{});
        u32 zero = ~m.claim[0];
        for (size_t i = 1; i < steps.size(); ++i)
            if (m.end[i] && static_cast<int32_t>(~m.claim[i] - zero) < 0) zero = ~m.claim[i];
        for (size_t i = 0; i < steps.size(); ++i) {
            Row& r = t[i];
            if (!m.end[i]) continue;
            r.slot = steps[i].pad[0];
            r.op = steps[i].op;
            r.jobs = steps[i].jobs;
            ++r.n;
            r.claim += (~m.claim[i] - zero) * 0.01;
            r.pass += (~m.pass[i] - zero) * 0.01;
            r.end += (m.end[i] - zero) * 0.01;
            r.busy += m.busy[i] * 0.01;
        }
    }
    ~StepTimes() {
        if (!path || all.empty()) return;
        std::FILE* f = std::fopen(path, "w");
        if (!f) return;
        for (const auto& [key, t] : all)
            for (const Row& r : t)
                if (r.n) std::fprintf(f, "%d %d %u %u %u %u %.2f %.2f %.2f %.2f\n", key.first, key.second, r.slot, r.op, r.jobs, r.n, r.claim / r.n, r.pass / r.n, r.end / r.n, r.busy / r.n);
        std::fclose(f);
    }
} step_times;

struct Side {
    Memory mem;
    StreamLaunch run;
    Program whole;
    bool hub = false;
    int gdp_nh = 0;
    int gdp_h0 = 0;
    int head_rows = 0;
    int head_offset = 0;
    LaneMat lane_head;
    ScoutMat scout;
    u32* scout_x = nullptr;
    float *scout_aux = nullptr, *scout_vals = nullptr;
    int* scout_ids = nullptr;
    bool light = false;
    int score_cap = 0;
    std::vector<BlockWeights> layers;
    float out_read[3] = {};
    float* out_norm = nullptr;
    u32* head = nullptr;

    float *R = nullptr, *xa = nullptr, *rx = nullptr, *xf = nullptr;
    float *proj = nullptr, *o_gdp = nullptr, *o_twin_rx = nullptr, *u = nullptr;
    float *gdp_tmp_H = nullptr, *gdp_tmp_S = nullptr;
    float *q = nullptr, *kv = nullptr, *iqin = nullptr, *iqv = nullptr, *ikwv = nullptr, *iknv = nullptr;
    float *scores = nullptr, *ao = nullptr;
    int *sel = nullptr, *nsel = nullptr;
    u32 *idx_hist = nullptr, *idx_state = nullptr, *idx_band_key = nullptr;
    int *idx_band_idx = nullptr;
    float *hid = nullptr, *sh = nullptr, *f1 = nullptr;
    float *gdv = nullptr, *lat = nullptr, *part = nullptr, *pn = nullptr;
    float *moe_out = nullptr, *twin_moe_rx = nullptr, *cpu_moe_rx = nullptr, *moe_sum = nullptr;
    u32 *pick = nullptr, *cold = nullptr, *XF = nullptr, *HF = nullptr, *moe_wire = nullptr;
    float *weight = nullptr, *gain = nullptr, *x_sums = nullptr, *xn = nullptr, *h_sums = nullptr, *hn = nullptr;
    float *exp_hid = nullptr;
    forge::ops::PlanHead* plan_head = nullptr;
    forge::ops::PlaneCall* plan_calls = nullptr;
    float* one_xs = nullptr;
    float* oh = nullptr;

    u32* h_flag = nullptr;
    forge::tp::V* d_flag = nullptr;
    int* h_meta = nullptr;
    int* d_meta = nullptr;
    u32* d_anc = nullptr;
    int* d_write_global = nullptr;
    float* h_emb = nullptr;
    float* d_emb = nullptr;

    u32 *h_pick = nullptr, *d_pick_host = nullptr;
    float *h_weight = nullptr, *d_weight_host = nullptr;
    float *h_lat = nullptr, *d_lat_host = nullptr;
    float *h_cold = nullptr, *d_cold_host = nullptr;
    u32 *h_route_flag = nullptr, *d_route_flag = nullptr;
    u32 *h_cold_flag = nullptr, *d_cold_flag = nullptr;
    u32 *h_wait_status = nullptr, *d_wait_status = nullptr;
    u32 awaited = 0;
    struct Guess {
        float *x = nullptr, *scores = nullptr, *lat = nullptr, *weight = nullptr;
        u32 *pick = nullptr, *wire = nullptr, *h_pick = nullptr, *d_pick = nullptr;
    } guess[2];
    u32 *h_guess_flag = nullptr, *d_guess_flag = nullptr;
    u32 *h_note = nullptr, *d_note = nullptr;
    float *h_part = nullptr, *d_part = nullptr;
    u32 *h_part_flag = nullptr, *d_part_flag = nullptr;
    u32 *pool_a = nullptr, *pool_b = nullptr, *where_all = nullptr;
    u32 *h_patch = nullptr, *d_patch = nullptr;
    const u32 *route_pick = nullptr, *route_flag = nullptr;
    const float *route_weight = nullptr, *route_lat = nullptr;
    const char* name() const { return mem.card.spec ? mem.card.spec->name : "card"; }

    int* h_arg_ids = nullptr;
    int* d_arg_ids = nullptr;
    float* h_arg_vals = nullptr;
    float* d_arg_vals = nullptr;
    float* d_gm = nullptr;
    float* d_thr = nullptr;
    u32* d_tally = nullptr;
    int* d_tk_cnt = nullptr;
    int* d_tk_ids = nullptr;
    float* d_tk_vals = nullptr;
    int* h_tk_cnt = nullptr;
    int* h_tk_ids = nullptr;
    float* h_tk_vals = nullptr;

    unsigned long long* d_cur_K_ptrs = nullptr;
    unsigned long long* d_cur_V_ptrs = nullptr;
    unsigned long long* d_cur_IK_ptrs = nullptr;
    unsigned long long* d_pool_K_ptrs = nullptr;
    unsigned long long* d_pool_V_ptrs = nullptr;
    unsigned long long* d_pool_IK_ptrs = nullptr;
    unsigned long long* d_gdp_stageH_ptrs = nullptr;
    unsigned long long* d_gdp_stageS_ptrs = nullptr;
    unsigned long long* d_gdp_liveH_ptrs = nullptr;
    unsigned long long* d_gdp_liveS_ptrs = nullptr;
    float *d_ckpt_H = nullptr, *d_ckpt_S = nullptr;
    std::vector<u32*> d_page_tables;
    std::vector<int> gdp_block_ids;
    std::vector<int> dsa_block_ids;

    template <class... A>
    void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        if (whole.on) {
            const u32 op = whole.find(reinterpret_cast<const void*>(kernel));
            if (op) {
                using Pack = forge::steps::Args<void(A...)>;
                const auto pack = [&](unsigned char* to) { Pack::pack(to, args...); };
                const int jobs = step_jobs(op, blocks, threads, whole.rows);
                whole.book.split(op, blocks, jobs, jobs * first_of / 100, block * 100 + late_of, pack);
                return;
            }
            throw std::runtime_error("the whole pass meets a kernel it does not know");
        }
        mem.here();
        if (!launch_times.on) {
            run(blocks, threads, kernel, args...);
            return;
        }
        LaunchTimes::Open o{nullptr, nullptr, reinterpret_cast<const void*>(kernel), blocks, mem.card.spec ? mem.card.spec->bus : 0, launch_times.rows};
        (void)hipEventCreate(&o.from);
        (void)hipEventCreate(&o.to);
        (void)hipEventRecord(o.from, run.stream);
        run(blocks, threads, kernel, args...);
        (void)hipEventRecord(o.to, run.stream);
        launch_times.open.push_back(o);
    }

    using After = forge::steps::After;
    After here() const { return whole.book.after; }
    void from(const After& a) { whole.book.after = a; }
    void also(const After& a) {
        for (const u32 i : a)
            if (std::find(whole.book.after.begin(), whole.book.after.end(), i) == whole.book.after.end()) whole.book.after.push_back(i);
    }
    void nudge(u32 times, u32 gap_us) {
        if (!whole.on || !whole.awake) return;
        const After had = here();
        const bool aside = std::exchange(whole.book.aside, false);
        go(1, 32, k_nudge_m5, whole.peer, whole.ram, times, gap_us * 100u);
        whole.book.aside = aside;
        from(had);
    }
    int block = 0, first_of = 0, late_of = 7;
    void step(int n) { whole.book.slot = block * 100 + n; }
    void clear_status() {
        if (!h_wait_status) return;
        if (*static_cast<volatile u32*>(h_wait_status) && whole.board) {
            mem.here();
            check_hip(hipMemsetAsync(whole.board, 0, sizeof(forge::steps::Board), run.stream), "step board");
            if (whole.draft.board) check_hip(hipMemsetAsync(whole.draft.board, 0, sizeof(forge::steps::Board), run.stream), "step board");
        }
        *h_wait_status = 0u;
    }

    std::string state() {
        u32 b[8] = {};
        mem.here();
        const bool idle = hipStreamQuery(run.stream) == hipSuccess;
        if (whole.board && idle) mem.take(b, reinterpret_cast<const u32*>(whole.board), sizeof(b));
        char text[160];
        std::snprintf(text, sizeof text, "%s%s: late=%08x stop=%u why=%u ran=%.0fus ", name(), idle ? "" : " (still busy)", *static_cast<volatile u32*>(h_wait_status), b[2], b[3], (b[5] - b[4]) * 0.01);
        return text;
    }

    void open_program(int groups) {
        using namespace forge::steps;
        whole.groups = groups;
        whole.host = mem.shared<Step>(static_cast<size_t>(Program::kRing) * kMost);
        whole.card = mem.get<Step>(kMost);
        whole.board = mem.get<Board>(1);
        whole.ram = mem.shared_dev(mem.shared<u32>(16));
        h_note = mem.shared<u32>(16);
        d_note = mem.shared_dev(h_note);
        if (!h_wait_status) {
            h_wait_status = mem.shared<u32>(16);
            d_wait_status = mem.shared_dev(h_wait_status);
        }
        if (step_times.path) whole.marks = mem.get<Marks>(1);
        mem.here();
        check_hip(hipMemset(whole.board, 0, sizeof(Board)), "step board");
        check_hip(hipDeviceSynchronize(), "step board");
    }
    void note_times() {
        if (!whole.marks || whole.told.empty()) return;
        auto m = std::make_unique<forge::steps::Marks>();
        mem.take(m.get(), whole.marks, sizeof(*m));
        check_hip(hipMemset(whole.marks, 0, sizeof(*m)), "step marks");
        step_times.add(whole.tag, mem.card.spec ? mem.card.spec->bus : 0, whole.told, *m);
        whole.told.clear();
    }
    void begin_program(int rows) {
        whole.on = true;
        whole.tag = rows;
        rows = rows == 1 ? 1 : kSubBatch;
        if (rows != whole.rows) {
            static const std::vector<Known> one = known_kernels<1>(), more = known_kernels<kSubBatch>();
            whole.known = rows == 1 ? one : more;
            std::fill(std::begin(whole.lately), std::end(whole.lately), Known{});
        }
        whole.rows = rows;
        whole.book.clear();
    }
    void send_steps() {
        using namespace forge::steps;
        Book& b = whole.book;
        if (b.steps.empty()) return;
        const auto eager = [&] { return static_cast<u32>(b.mains < b.steps.size() ? whole.groups * whole.eager / 100 : whole.groups); };
        if (Program::Stow* const to = whole.stow) {
            const int part = to->parts == 2 && whole.rows == 1 ? 1 : 0;
            const size_t from = static_cast<size_t>(whole.way * to->parts + part) * kMost;
            b.put(to->host + from);
            u32* const o = to->ways[static_cast<size_t>(whole.way)].data() + part * kOrderSize;
            o[kOrderMains] = b.mains;
            o[kOrderEager] = eager();
            o[kOrderSteps] = static_cast<u32>(b.steps.size());
            o[kOrderRound] = part + 1 == to->parts ? to->round : 0u;
            o[kOrderWords] = static_cast<u32>(b.steps.size() * (sizeof(Step) / 4));
            o[kOrderFrom] = static_cast<u32>(from * (sizeof(Step) / 4));
            o[kOrderRows] = static_cast<u32>(whole.rows);
            b.clear();
            return;
        }
        Step* const h = whole.host + static_cast<size_t>(whole.turn) * kMost;
        whole.turn = (whole.turn + 1) % Program::kRing;
        b.put(h);
        const bool marking = whole.marks && !step_times.off;
        if (marking) whole.told.assign(h, h + b.steps.size());
        const int words = static_cast<int>(b.steps.size() * (sizeof(Step) / 4));
        mem.here();
#ifdef _WIN32
        _mm_sfence();
#endif
        run((words + 255) / 256, 256, k_copy_u32_m5, reinterpret_cast<const u32*>(mem.shared_dev(h)), reinterpret_cast<u32*>(whole.card), words);
        run(whole.groups, 256, whole.rows == 1 ? k_pass_m5<1> : k_pass_m5<kSubBatch>, reinterpret_cast<const u32*>(whole.card), reinterpret_cast<u32*>(whole.board), reinterpret_cast<u32*>(marking ? whole.marks : nullptr), d_wait_status, b.mains,
            eager(), static_cast<u32>(b.steps.size()), ++whole.round, static_cast<const u32*>(nullptr));
        b.clear();
    }
    void open_stow(Program::Stow& s, int parts) {
        using namespace forge::steps;
        s.parts = parts;
        s.host = mem.shared<Step>(static_cast<size_t>(Program::Stow::kWays * parts) * kMost);
        s.card = parts == 1 ? whole.card : mem.get<Step>(static_cast<size_t>(parts) * kMost);
        s.board = parts == 1 ? whole.board : mem.get<Board>(1);
        s.h_order = mem.shared<u32>(2 * kOrderSize);
        s.d_order = mem.shared_dev(s.h_order);
        s.order = mem.get<u32>(2 * kOrderSize);
        s.h_go = mem.shared<u32>(16);
        s.d_go = mem.shared_dev(s.h_go);
        check_hip(hipMemset(s.board, 0, sizeof(Board)), "step board");
        check_hip(hipDeviceSynchronize(), "step board");
    }
    template <class Build> void put_by(Program::Stow& s, int way, Build&& build) {
        whole.stow = &s;
        whole.way = way;
        s.ways[static_cast<size_t>(way)] = {};
        std::swap(whole.board, s.board);
        try {
            build();
        } catch (...) {
            std::swap(whole.board, s.board);
            whole.stow = nullptr;
            whole.on = false;
            whole.book.clear();
            throw;
        }
        std::swap(whole.board, s.board);
        whole.stow = nullptr;
    }
    void raise(Program::Stow& s) {
        using namespace forge::steps;
        constexpr int kStride = kMost * static_cast<int>(sizeof(Step) / 4);
        mem.here();
        StreamLaunch go{run.stream};
        ++s.key;
        go(1, 32, k_gate_m5, s.d_go, s.key, kGateTicks, s.d_order, s.order);
        go(kStride / 256, 256, k_fetch_m5, s.order, reinterpret_cast<const u32*>(mem.shared_dev(s.host)), reinterpret_cast<u32*>(s.card), kStride);
        const auto part = [&](auto* kernel, int n) {
            go(whole.groups, 256, kernel, reinterpret_cast<const u32*>(s.card + static_cast<size_t>(n) * kMost), reinterpret_cast<u32*>(s.board), static_cast<u32*>(nullptr), d_wait_status, 0u, 0u, 0u, 0u, s.order + n * kOrderSize);
        };
        part(&k_pass_m5<kSubBatch>, 0);
        part(&k_pass_m5<1>, s.parts - 1);
        check_hip(go.status, "a program ahead");
    }
    static void let_go(Program::Stow& s, int way) {
        std::memcpy(s.h_order, s.ways[static_cast<size_t>(way)].data(), sizeof s.ways[0]);
        _mm_sfence();
        *static_cast<volatile u32*>(s.h_go) = s.key;
        _mm_sfence();
    }
    void end_program() {
        if (!whole.on) return;
        send_steps();
        whole.on = false;
    }
    void turn_page() {
        send_steps();
        whole.book.clear();
    }

    ~Side() {
        if (run.stream && mem.card.dev >= 0) {
            (void)hipSetDevice(mem.card.dev);
            (void)hipStreamDestroy(run.stream);
        }
    }
};

inline ScoutMat build_scout(Memory& m, const LaneMat& a) {
    ScoutMat c;
    c.codes = m.get<u32>(scout_words(a.rows, a.cols));
    c.gain = m.get<float>(static_cast<size_t>(a.rows));
    c.spread = m.get<float>(static_cast<size_t>(a.cols));
    m.here();
    forge::layer::Launch run{nullptr};
    run(a.cols / 16, 32, k_scout_spread, a.w, c.spread, a.rows, a.cols);
    run(a.rows / 32, 256, k_scout_codes, a.w, c.spread, c.codes, c.gain, a.rows, a.cols);
    check_hip(run.status, "word search codes");
    check_hip(hipStreamSynchronize(nullptr), "word search codes");
    std::vector<float> gain(static_cast<size_t>(a.rows));
    m.take(gain.data(), c.gain, gain.size() * sizeof(float));
    c.blur = kScoutBlur * std::accumulate(gain.begin(), gain.end(), 0.f) / static_cast<float>(gain.size());
    return c;
}
inline ColumnMat build_columns(Memory& m, const LaneMat& a) {
    ColumnMat c{m.get<u32>(column_bytes(a.rows, a.cols) / 4u), a.rows, a.cols};
    m.here();
    forge::layer::Launch run{nullptr};
    run(a.rows / 32, 32, k_columns_from_rows, a.w, c.w, a.rows, a.cols);
    check_hip(run.status, "feed-forward columns");
    check_hip(hipStreamSynchronize(nullptr), "feed-forward columns");
    return c;
}
inline void open_scout(Side& s) {
    const size_t rows = kSubBatch;
    s.scout_x = s.mem.get<u32>(rows * kDim / 4u);
    s.scout_aux = s.mem.get<float>(rows * kScoutAux);
    s.scout_vals = s.mem.get<float>(rows * kScoutMost);
    s.scout_ids = s.mem.get<int>(rows * kScoutMost);
}
inline void keep_most(Side& s, const float* score, int rows, int teams, int T) {
    s.go(T * teams, 32, k_scout_tally, score, s.d_thr, s.d_tally, rows, teams);
    s.go(T, 32, k_scout_trim, s.d_tally, s.d_thr);
}
template <int B> inline void go_scout(Side& s, const ScoutMat& c, const LaneMat& head, const float* x, float* rough, int T, int want, float cut, int offset, int* told, float* vals, float* back, bool most = true) {
    const int teams = scout_teams(head.rows), jobs = B == 1 ? 40 : 160;
    most = most && cut > 0.f;
    s.go(T, 256, k_scout_x, x, c.spread, s.scout_x, s.scout_aux, kDim, kDim, T);
    s.go(teams, 256, k_scout_scan<B>, c.codes, c.gain, s.scout_x, s.scout_aux, rough, s.d_gm, head.rows, kDim, T);
    s.go(T, 256, k_scout_bar, s.d_gm, s.scout_aux, s.d_thr, s.d_tk_cnt, most ? s.d_tally : nullptr, teams, want, cut, c.blur);
    if (most) keep_most(s, rough, head.rows, teams, T);
    s.go(T * teams, 32, k_m5_head_cand, rough, s.d_thr, s.d_tk_cnt, s.scout_ids, s.scout_vals, head.rows, teams, 0);
    s.go(jobs, 256, k_scout_exact<kDim>, head.w, x, s.d_tk_cnt, s.scout_ids, told, vals, back, head.rows, kDim, offset, T, jobs);
}

struct GdpCheckpoint {
    int pos = 0;
    int dev_slot = -1;
    std::vector<float> hub_h, hub_s, twin_h, twin_s;
};

using M5Pack = forge::PackFile<Memory>;

inline PackMeta read_pack_meta(M5Pack& p) {
    PackMeta meta{};
    char* dst = reinterpret_cast<char*>(&meta);
    for (size_t done = 0, bytes = sizeof(PackMeta); done < bytes;) {
        if (!p.more()) throw std::runtime_error("weight pack header truncated");
        const size_t part = std::min(p.left, bytes - done);
        std::memcpy(dst + done, p.host[p.now].data() + p.at, part);
        done += part;
        p.at += part;
        p.left -= part;
    }
    return meta;
}

constexpr int lane_waves(int rows, int cols) {
    const int most = cols % 1024 == 0 ? 8 : cols % 512 == 0 ? 4 : 2;
    const int want = rows <= 1536 ? 8 : rows <= 4608 ? 4 : 2;
    return std::min(most, want);
}
template <Grid G, int B> inline void go_lanes(Side& s, const LaneMat& a, const float* x, float* y, float* y2, int xs, int ys, int split, int ys2, int n, int relu2) {
    const int jobs = lane_groups(a.rows, a.tail), waves = s.whole.on ? 8 : lane_waves(a.rows, a.cols);
    if (waves == 8) s.go(jobs, 256, k_lane_rows<G, B, 8>, a.w, x, y, y2, a.rows, a.cols, xs, ys, split, ys2, n, a.tail, relu2, kRelu2Clamp);
    else if (waves == 4) s.go(jobs, 128, k_lane_rows<G, B, 4>, a.w, x, y, y2, a.rows, a.cols, xs, ys, split, ys2, n, a.tail, relu2, kRelu2Clamp);
    else s.go(jobs, 64, k_lane_rows<G, B, 2>, a.w, x, y, y2, a.rows, a.cols, xs, ys, split, ys2, n, a.tail, relu2, kRelu2Clamp);
}
inline void lanes(Side& s, const LaneMat& a, const float* x, float* y, int xs, int ys, int T, int relu2 = 0, float* y2 = nullptr, int split = 0, int ys2 = 0) {
    if (!y2) split = a.rows + a.tail;
    for (int t = 0; t < T; t += 4) {
        const int n = std::min(4, T - t);
        const size_t at = static_cast<size_t>(t);
        const float* const xt = x + at * static_cast<size_t>(xs);
        float* const yt = y + at * static_cast<size_t>(ys);
        float* const zt = y2 ? y2 + at * static_cast<size_t>(ys2) : yt;
        if (a.grid == Grid::Fp6) n == 1 ? go_lanes<Grid::Fp6, 1>(s, a, xt, yt, zt, xs, ys, split, ys2, n, relu2) : go_lanes<Grid::Fp6, 4>(s, a, xt, yt, zt, xs, ys, split, ys2, n, relu2);
        else n == 1 ? go_lanes<Grid::Fp8, 1>(s, a, xt, yt, zt, xs, ys, split, ys2, n, relu2) : go_lanes<Grid::Fp8, 4>(s, a, xt, yt, zt, xs, ys, split, ys2, n, relu2);
    }
}
inline LaneMat load_lanes(M5Pack& in, Memory& m, int rows, int cols, int tail = 0, Grid grid = Grid::Fp6) {
    LaneMat a{nullptr, rows, cols, tail, grid};
    a.w = in.load<u32>(m, a.at().bytes / 4);
    return a;
}

inline void load_block_weights(Side& s, M5Pack& in, int layers, int pool_pages, const PackMeta& meta) {
    Memory& m = s.mem;
    s.light = meta.lanes != 0;
    const Grid second = meta.lanes & 2u ? Grid::Fp6 : Grid::Fp8;
    s.layers.resize(static_cast<size_t>(layers));
    int gdp_count = 0;
    int dsa_count = 0;
    for (int bi = 0; bi < layers; ++bi) {
        const BlockSpec& spec = kBlockSpecs[static_cast<size_t>(bi)];
        BlockWeights& w = s.layers[static_cast<size_t>(bi)];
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
            const size_t nh = static_cast<size_t>(s.gdp_nh);
            const size_t g_rows = nh * static_cast<size_t>(kGdpRows);
            if (s.light) w.gdp = load_lanes(in, m, s.gdp_nh * (kGdpRows - 4), kDim, s.gdp_nh * 4);
            else w.gdp_qkvgb = in.load<u32>(m, g_rows * static_cast<size_t>(kDim / 2));
            w.gdp_cw = in.load<float>(m, nh * static_cast<size_t>(kGdpElems) * 4u);
            w.gdp_alog = in.load<float>(m, nh);
            w.gdp_dtb = in.load<float>(m, nh);
            w.gdp_onorm = in.load<float>(m, nh * static_cast<size_t>(kGdpVDim));
            if (s.hub && s.light) w.gdp_out = load_lanes(in, m, kDim, kGdpHeads * kGdpVDim);
            else if (s.hub) w.gdp_wo = in.load<u32>(m, static_cast<size_t>(kDim) * static_cast<size_t>(kGdpHeads * kGdpVDim / 2));
            const size_t h_elems = nh * static_cast<size_t>(kGdpElems) * 4u;
            const size_t s_elems = nh * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
            w.gdp_H = m.get_kv<float>(h_elems);
            w.gdp_S = m.get_kv<float>(s_elems);
            w.stage_H = m.get_kv<float>(static_cast<size_t>(kBatchMax) * h_elems);
            w.stage_S = m.get_kv<float>(static_cast<size_t>(kBatchMax) * s_elems);
            w.gdp_idx = gdp_count++;
            s.gdp_block_ids.push_back(bi);
        } else if (s.hub) {
            if (s.light) {
                w.qkv = load_lanes(in, m, 4096 + 512, kDim);
                w.att_out = load_lanes(in, m, kDim, 4096);
            } else {
                w.aq = in.load<u32>(m, 4096ull * kDim / 4);
                w.aq_s = in.load<u32>(m, 4096ull * kDim / 128);
                w.ak = in.load<u32>(m, 256ull * kDim / 4);
                w.ak_s = in.load<u32>(m, 256ull * kDim / 128);
                w.av = in.load<u32>(m, 256ull * kDim / 4);
                w.av_s = in.load<u32>(m, 256ull * kDim / 128);
                w.ao = in.load<u32>(m, static_cast<size_t>(kDim) * 4096u / 4u);
                w.ao_s = in.load<u32>(m, static_cast<size_t>(kDim) * 4096u / 128u);
            }
            w.iqn_w = in.load<float>(m, kDim);
            w.iqn_b = in.load<float>(m, kDim);
            if (s.light) {
                w.idx_q = load_lanes(in, m, 512, kDim);
            } else {
                w.iq = in.load<u32>(m, 512ull * kDim / 4);
                w.iq_s = in.load<u32>(m, 512ull * kDim / 128);
            }
            w.ik = in.load<u32>(m, 128ull * kDim / 2);
            w.ikn_w = in.load<float>(m, 128);
            w.ikn_b = in.load<float>(m, 128);
            w.iwproj = in.load<u32>(m, 4ull * kDim / 2);
            const size_t pool_tokens = static_cast<size_t>(pool_pages) * static_cast<size_t>(kPage);
            w.pool_K = m.get_kv<u32>(pool_tokens * static_cast<size_t>(kKRow));
            w.pool_V = m.get_kv<u32>(pool_tokens * static_cast<size_t>(kKRow));
            w.pool_IK = m.get_kv<u32>((pool_tokens / static_cast<size_t>(kPage)) * static_cast<size_t>(kIKPage));
            w.cur_K = m.get<u32>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kKRow));
            w.cur_V = m.get<u32>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kKRow));
            w.cur_IK = m.get<u32>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kIKRow));
            w.global_idx = dsa_count++;
            s.dsa_block_ids.push_back(bi);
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
            if (s.light && spec.ffn == Ffn::Dense) {
                w.ffn_in = load_lanes(in, m, kFfnHidden, kDim);
                w.ffn_out = load_lanes(in, m, kDim, kFfnHidden, 0, second);
            } else if (s.light) {
                rd_vec(w.sc_read);
                w.sc_norm = in.load<float>(m, kDim);
                w.route = load_lanes(in, m, kExperts + kLatent, kDim);
                w.router_bias = in.load<float>(m, kExperts);
                w.exp_upnorm = in.load<float>(m, kLatent);
                w.up = load_lanes(in, m, kDim, kLatent);
                w.ffn_in = load_lanes(in, m, kExpHidden, kDim);
                w.ffn_out = load_lanes(in, m, kDim, kExpHidden, 0, second);
            } else if (spec.ffn == Ffn::Dense) {
                w.d1 = in.load<u32>(m, static_cast<size_t>(kFfnHidden) * kDim / 4u);
                w.d1_s = in.load<u32>(m, static_cast<size_t>(kFfnHidden) * kDim / 128u);
                w.d2 = in.load<u32>(m, static_cast<size_t>(kDim) * kFfnHidden / 4u);
                w.d2_s = in.load<u32>(m, static_cast<size_t>(kDim) * kFfnHidden / 128u);
            } else {
                rd_vec(w.sc_read);
                w.sc_norm = in.load<float>(m, kDim);
                w.router_gate = in.load<u32>(m, static_cast<size_t>(kExperts) * kDim / 2u);
                w.router_bias = in.load<float>(m, kExperts);
                w.exp_down = in.load<u32>(m, static_cast<size_t>(kLatent) * kDim / 2u);
                w.exp_upnorm = in.load<float>(m, kLatent);
                w.exp_up = in.load<u32>(m, static_cast<size_t>(kDim) * kLatent / 2u);
                w.sw1 = in.load<u32>(m, static_cast<size_t>(kExpHidden) * kDim / 4u);
                w.sw1_s = in.load<u32>(m, static_cast<size_t>(kExpHidden) * kDim / 128u);
                w.sw2 = in.load<u32>(m, static_cast<size_t>(kDim) * kExpHidden / 4u);
                w.sw2_s = in.load<u32>(m, static_cast<size_t>(kDim) * kExpHidden / 128u);
            }
        }
    }
    if (layers == kBlocks && meta.head_hub > 0) {
        if (s.hub) {
            float* p = in.load<float>(m, 3);
            m.take(s.out_read, p, 12);
            s.out_norm = in.load<float>(m, kDim);
        }
        if (s.light) s.lane_head = load_lanes(in, m, s.head_rows, kDim);
        s.head = s.light ? s.lane_head.w : in.load<u32>(m, static_cast<size_t>(s.head_rows) * static_cast<size_t>(kDim / 2));
        s.oh = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(s.head_rows));
    }
    if (in.more()) throw std::runtime_error("dense weight pack is longer than expected");
}

inline void alloc_side_scratch(Side& s, int max_ctx, int pool_pages) {
    Memory& m = s.mem;
    s.score_cap = max_ctx + kBatchMax;
    const size_t nh = static_cast<size_t>(s.gdp_nh);
    const size_t h_elems = nh * static_cast<size_t>(kGdpElems) * 4u;
    const size_t s_elems = nh * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
    s.R = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kRes));
    s.xa = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
    s.rx = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
    s.xf = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
    s.proj = m.get<float>(static_cast<size_t>(kBatchMax) * nh * static_cast<size_t>(kGdpRows));
    s.o_gdp = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kGdpHeads * kGdpVDim));
    s.o_twin_rx = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kGdpTwinHeads * kGdpVDim));
    s.u = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
    s.gdp_tmp_H = m.get<float>(h_elems);
    s.gdp_tmp_S = m.get<float>(s_elems);

    s.h_flag = m.shared<u32>(16);
    s.d_flag = reinterpret_cast<forge::tp::V*>(m.shared_dev(s.h_flag));
    s.h_meta = m.shared<int>(384);
    s.d_meta = m.shared_dev(s.h_meta);
    s.d_anc = reinterpret_cast<u32*>(s.d_meta + 16);
    s.d_write_global = s.d_meta + 48;

    if (s.hub) {
        s.h_emb = m.shared<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
        s.d_emb = m.shared_dev(s.h_emb);
        s.q = m.get<float>(static_cast<size_t>(kBatchMax) * 4096u);
        s.kv = m.get<float>(static_cast<size_t>(kBatchMax) * 512u);
        s.iqin = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
        s.iqv = m.get<float>(static_cast<size_t>(kBatchMax) * 512u);
        s.ikwv = m.get<float>(static_cast<size_t>(kBatchMax) * 132u);
        s.iknv = m.get<float>(static_cast<size_t>(kBatchMax) * 128u);
        s.scores = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(s.score_cap));
        s.sel = m.get<int>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kIdxTopK));
        s.nsel = m.get<int>(static_cast<size_t>(kBatchMax));
        s.idx_hist = m.get<u32>(static_cast<size_t>(kBatchMax) * 256u);
        s.idx_state = m.get<u32>(static_cast<size_t>(kBatchMax) * 8u);
        s.idx_band_idx = m.get<int>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kIdxBandCap));
        s.idx_band_key = m.get<u32>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kIdxBandCap));
        s.ao = m.get<float>(static_cast<size_t>(kBatchMax) * 4096u);
        s.hid = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kFfnHidden));
        s.sh = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
        s.f1 = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
        s.gdv = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kExperts));
        s.part = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));
        s.pn = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));
        s.twin_moe_rx = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));
        s.moe_sum = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));

        s.h_pick = m.shared<u32>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kTopK));
        s.d_pick_host = m.shared_dev(s.h_pick);
        s.h_weight = m.shared<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kTopK));
        s.d_weight_host = m.shared_dev(s.h_weight);
        s.h_lat = m.shared<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));
        s.d_lat_host = m.shared_dev(s.h_lat);
        s.h_cold = m.shared<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));
        s.d_cold_host = m.shared_dev(s.h_cold);
        for (Side::Guess& g : s.guess) {
            constexpr size_t rows = kSubBatch, picks = rows * kTopK;
            g.x = m.get<float>(rows * kDim);
            g.scores = m.get<float>(rows * kExperts);
            g.lat = m.get<float>(rows * kLatent);
            g.pick = m.get<u32>(picks);
            g.weight = m.get<float>(picks);
            g.wire = m.get<u32>(picks * 3);
            g.h_pick = m.shared<u32>(picks);
            g.d_pick = m.shared_dev(g.h_pick);
        }
        s.h_guess_flag = m.shared<u32>(16);
        s.d_guess_flag = m.shared_dev(s.h_guess_flag);
        s.h_route_flag = m.shared<u32>(16);
        s.d_route_flag = m.shared_dev(s.h_route_flag);
        s.h_cold_flag = m.shared<u32>(16);
        s.d_cold_flag = m.shared_dev(s.h_cold_flag);
        s.h_wait_status = m.shared<u32>(16);
        s.d_wait_status = m.shared_dev(s.h_wait_status);
        s.cpu_moe_rx = s.d_cold_host;

        const size_t n_dsa = s.dsa_block_ids.size();
        s.d_page_tables.resize(n_dsa, nullptr);
        std::vector<u32> in_order(static_cast<size_t>(pool_pages));
        std::iota(in_order.begin(), in_order.end(), 0u);
        std::vector<unsigned long long> ck(n_dsa), cv(n_dsa), cik(n_dsa), pk(n_dsa), pv(n_dsa), pik(n_dsa);
        for (size_t g = 0; g < n_dsa; ++g) {
            const BlockWeights& bw = s.layers[static_cast<size_t>(s.dsa_block_ids[g])];
            s.d_page_tables[g] = m.get<u32>(static_cast<size_t>(pool_pages));
            m.put(s.d_page_tables[g], in_order.data(), in_order.size() * sizeof(u32));
            ck[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.cur_K));
            cv[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.cur_V));
            cik[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.cur_IK));
            pk[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.pool_K));
            pv[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.pool_V));
            pik[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.pool_IK));
        }
        if (n_dsa > 0) {
            s.d_cur_K_ptrs = m.get<unsigned long long>(n_dsa);
            s.d_cur_V_ptrs = m.get<unsigned long long>(n_dsa);
            s.d_cur_IK_ptrs = m.get<unsigned long long>(n_dsa);
            s.d_pool_K_ptrs = m.get<unsigned long long>(n_dsa);
            s.d_pool_V_ptrs = m.get<unsigned long long>(n_dsa);
            s.d_pool_IK_ptrs = m.get<unsigned long long>(n_dsa);
            m.put(s.d_cur_K_ptrs, ck.data(), n_dsa * sizeof(unsigned long long));
            m.put(s.d_cur_V_ptrs, cv.data(), n_dsa * sizeof(unsigned long long));
            m.put(s.d_cur_IK_ptrs, cik.data(), n_dsa * sizeof(unsigned long long));
            m.put(s.d_pool_K_ptrs, pk.data(), n_dsa * sizeof(unsigned long long));
            m.put(s.d_pool_V_ptrs, pv.data(), n_dsa * sizeof(unsigned long long));
            m.put(s.d_pool_IK_ptrs, pik.data(), n_dsa * sizeof(unsigned long long));
        }
    }

    const size_t n_gdp = s.gdp_block_ids.size();
    if (n_gdp > 0) {
        std::vector<unsigned long long> sh_p(n_gdp), ss_p(n_gdp), lh_p(n_gdp), ls_p(n_gdp);
        for (size_t g = 0; g < n_gdp; ++g) {
            const BlockWeights& bw = s.layers[static_cast<size_t>(s.gdp_block_ids[g])];
            sh_p[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.stage_H));
            ss_p[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.stage_S));
            lh_p[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.gdp_H));
            ls_p[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(bw.gdp_S));
        }
        s.d_gdp_stageH_ptrs = m.get<unsigned long long>(n_gdp);
        s.d_gdp_stageS_ptrs = m.get<unsigned long long>(n_gdp);
        s.d_gdp_liveH_ptrs = m.get<unsigned long long>(n_gdp);
        s.d_gdp_liveS_ptrs = m.get<unsigned long long>(n_gdp);
        m.put(s.d_gdp_stageH_ptrs, sh_p.data(), n_gdp * sizeof(unsigned long long));
        m.put(s.d_gdp_stageS_ptrs, ss_p.data(), n_gdp * sizeof(unsigned long long));
        m.put(s.d_gdp_liveH_ptrs, lh_p.data(), n_gdp * sizeof(unsigned long long));
        m.put(s.d_gdp_liveS_ptrs, ls_p.data(), n_gdp * sizeof(unsigned long long));
    }

    constexpr int MAXC = kSubBatch * kTopK;
    s.lat = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));
    s.pick = m.get<u32>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kTopK));
    s.weight = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kTopK));
    s.cold = m.get<u32>(static_cast<size_t>(kExperts) * 2u);
    s.gain = m.get<float>(static_cast<size_t>(MAXC) * static_cast<size_t>(kSubBatch));
    s.plan_head = m.get<forge::ops::PlanHead>(1);
    s.plan_calls = m.get<forge::ops::PlaneCall>(static_cast<size_t>(kExperts));
    s.XF = m.get<u32>(static_cast<size_t>(kLatent / 4) * static_cast<size_t>(kSubBatch));
    s.x_sums = m.get<float>(static_cast<size_t>(kLatent / 32) * static_cast<size_t>(kSubBatch));
    s.xn = m.get<float>(static_cast<size_t>(kSubBatch));
    s.exp_hid = m.get<float>(static_cast<size_t>(MAXC) * static_cast<size_t>(kSubBatch) * static_cast<size_t>(kExpHidden));
    s.HF = m.get<u32>(static_cast<size_t>(MAXC) * static_cast<size_t>(kSubBatch) * static_cast<size_t>(kExpHidden / 4));
    s.h_sums = m.get<float>(static_cast<size_t>(MAXC) * static_cast<size_t>(kSubBatch) * static_cast<size_t>(kExpHidden / 32));
    s.hn = m.get<float>(static_cast<size_t>(MAXC) * static_cast<size_t>(kSubBatch));
    s.moe_out = m.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent));
    s.moe_wire = m.get<u32>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(2 * kTopK + kLatent));
    std::vector<float> ones(kBatchMax, 1.0f);
    s.one_xs = m.get<float>(kBatchMax);
    m.put(s.one_xs, ones.data(), sizeof(float) * kBatchMax);

    s.h_arg_ids = m.shared<int>(static_cast<size_t>(kBatchMax) * 4u);
    s.d_arg_ids = m.shared_dev(s.h_arg_ids);
    s.h_arg_vals = m.shared<float>(static_cast<size_t>(kBatchMax) * 4u);
    s.d_arg_vals = m.shared_dev(s.h_arg_vals);
    s.d_gm = m.get<float>(static_cast<size_t>(kBatchMax) * 512u);
    s.d_thr = m.get<float>(static_cast<size_t>(kBatchMax));
    s.d_tally = m.get<u32>(static_cast<size_t>(kBatchMax) * kTallyWords);
    s.d_tk_cnt = m.get<int>(static_cast<size_t>(kBatchMax));
    s.h_tk_cnt = m.shared<int>(static_cast<size_t>(kBatchMax));
    s.h_tk_ids = m.shared<int>(static_cast<size_t>(kBatchMax) * 1024u);
    s.h_tk_vals = m.shared<float>(static_cast<size_t>(kBatchMax) * 1024u);
    s.d_tk_ids = m.shared_dev(s.h_tk_ids);
    s.d_tk_vals = m.shared_dev(s.h_tk_vals);
}

inline std::vector<int> expert_order(const std::string& rank_path, int n_moe, int experts_per_block) {
    std::vector<int> order;
    if (_access(rank_path.c_str(), 0) == 0) {
        int fd = -1;
        if (_sopen_s(&fd, rank_path.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0) == 0) {
            std::vector<int32_t> full(static_cast<size_t>(kMoeBlocks) * static_cast<size_t>(kExperts));
            const bool whole = _filelengthi64(fd) == static_cast<int64_t>(full.size() * sizeof(int32_t));
            if (whole) forge::read_span(fd, 0, full.data(), full.size() * sizeof(int32_t), "rank.bin");
            _close(fd);
            for (size_t i = 0; whole && i < full.size(); ++i) {
                const int m = full[i] / kExperts, e = full[i] % kExperts;
                if (full[i] >= 0 && m < n_moe && e < experts_per_block) order.push_back(m * experts_per_block + e);
            }
        }
    }
    if (order.empty()) {
        order.resize(static_cast<size_t>(n_moe) * static_cast<size_t>(experts_per_block));
        std::iota(order.begin(), order.end(), 0);
    }
    return order;
}

constexpr int kAsFits = -1;

inline int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    return std::atoi(v);
}

inline std::vector<int> int_list(const char* name, bool may_fit = false) {
    std::vector<int> out;
    const char* v = std::getenv(name);
    for (const char* p = v; p && *p;) {
        char* end = nullptr;
        if (may_fit && std::strcmp(p, "auto") == 0) {
            out.push_back(kAsFits);
            break;
        }
        out.push_back(static_cast<int>(std::strtol(p, &end, 10)));
        if (end == p) throw std::invalid_argument(std::string("bad number list in ") + name);
        p = *end == ',' ? end + 1 : end;
        if (p == end && *end) throw std::invalid_argument(std::string("bad number list in ") + name);
    }
    return out;
}

inline std::unique_ptr<forge::ExpertPlacement> place_experts(std::span<Side* const> sides, const std::string& path_a, const std::string& path_b,
                                                             const std::string& rank_path, int layers, int n_moe, int experts_per_block,
                                                             const std::vector<int>& card_slots, const std::vector<int>& ring_slots,
                                                             int ram_slots, int readers, int spare_slots, bool ram_later,
                                                             std::function<void(uint8_t* const planes[2])> dress) {
    if (n_moe == 0) return nullptr;
    struct Scratch {
        size_t bytes;
        uint8_t* at;
        explicit Scratch(size_t n) : bytes(n), at(static_cast<uint8_t*>(VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE))) {
            if (!at) throw std::runtime_error("no memory for the expert readers");
        }
        Scratch(const Scratch&) = delete;
        Scratch& operator=(const Scratch&) = delete;
        ~Scratch() { VirtualFree(at, 0, MEM_RELEASE); }
    };
    const size_t each = forge::ExpertPlacement::scratch_bytes(kPlaneABytes) + forge::ExpertPlacement::PAGE;
    forge::PlacementConfig c;
    if (const char* folders = std::getenv("FORGE_M5_COPIES"))
        for (std::stringstream in(folders); in;)
            if (std::string folder; std::getline(in, folder, ';') && !folder.empty())
                c.copies.push_back({std::filesystem::path(folder) / std::filesystem::path(path_a).filename(), std::filesystem::path(folder) / std::filesystem::path(path_b).filename()});
    const int more = 2 * static_cast<int>(c.copies.size());
    const auto scratch = std::make_shared<Scratch>(each * static_cast<size_t>(readers + more));
    c.scratch_owner = scratch;
    c.ram_later = ram_later;
    c.dress = std::move(dress);
    c.layers = n_moe;
    c.experts = experts_per_block;
    c.plane_bytes = {kPlaneABytes, kPlaneBBytes};
    c.files = {path_a, path_b};
    c.hottest_first = expert_order(rank_path, n_moe, experts_per_block);
    c.card_slots = card_slots;
    c.ring_slots = ring_slots;
    c.ram_slots = ram_slots;
    c.ram_reserve = std::max(2, env_int("FORGE_M5_RAM_LEFT", 8)) * forge::GIB;
    for (int r = 0; r < readers + more; ++r) (r < readers ? c.scratch : c.copy_scratch).push_back(scratch->at + each * static_cast<size_t>(r));
    std::vector<int> blocks = int_list("FORGE_M5_BLOCKS");
    if (blocks.empty()) blocks = {0, 0, 128};
    blocks.resize(std::max(blocks.size(), sides.size()), 0);
    c.seats.resize(sides.size());
    const int all = n_moe * experts_per_block;
    int left = all;
    for (size_t i = 0; i < sides.size(); ++i) {
        const int own = std::clamp(card_slots[i], 0, left), spare = own > 0 ? spare_slots : 0, slots = own + ring_slots[i] + spare;
        c.spare_slots.push_back(spare);
        left -= own;
        if (slots <= 0) continue;
        const size_t block = static_cast<size_t>(std::max(0, blocks[i])) << 20;
        sides[i]->pool_a = reinterpret_cast<u32*>(sides[i]->mem.get_slots(static_cast<size_t>(slots), kPlaneABytes, block, c.seats[i][0]));
        sides[i]->pool_b = reinterpret_cast<u32*>(sides[i]->mem.get_slots(static_cast<size_t>(slots), kPlaneBBytes, block, c.seats[i][1]));
    }
    c.seed = [&](int card, int slot, int plane, const uint8_t* bytes) {
        const size_t i = static_cast<size_t>(card - 1), n = plane ? kPlaneBBytes : kPlaneABytes;
        sides[i]->mem.put(reinterpret_cast<uint8_t*>(plane ? sides[i]->pool_b : sides[i]->pool_a) + static_cast<size_t>(slot) * n, bytes, n);
    };
    auto placed = std::make_unique<forge::ExpertPlacement>(std::move(c));
    for (Side* s : sides) {
        s->where_all = s->mem.get<u32>(static_cast<size_t>(all) * 2u);
        if (spare_slots <= 0) continue;
        s->h_patch = s->mem.shared<u32>(static_cast<size_t>(all) * 3u);
        s->d_patch = s->mem.shared_dev(s->h_patch);
    }
    for (int bi = 0; bi < layers; ++bi) {
        const int m = kBlockSpecs[static_cast<size_t>(bi)].moe;
        if (m < 0) continue;
        for (size_t i = 0; i < sides.size(); ++i) {
            BlockWeights& w = sides[i]->layers[static_cast<size_t>(bi)];
            std::vector<u32> table(static_cast<size_t>(kExperts) * 2u, kNotHeld);
            const auto have = placed->table(static_cast<int>(i) + 1, m);
            std::copy(have.begin(), have.end(), table.begin());
            if (experts_per_block == kExperts) {
                w.where_tbl = sides[i]->where_all + static_cast<size_t>(m) * static_cast<size_t>(kExperts) * 2u;
            } else {
                w.where_tbl = sides[i]->mem.get<u32>(table.size());
            }
            sides[i]->mem.put(w.where_tbl, table.data(), table.size() * sizeof(u32));
            if (spare_slots <= 0 && std::none_of(have.begin(), have.end(), [](u32 x) { return x != kNotHeld; })) continue;
            w.pool_a = sides[i]->pool_a;
            w.pool_b = sides[i]->pool_b;
        }
    }
    return placed;
}

inline float env_float(const char* name, float fallback) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    return static_cast<float>(std::atof(v));
}

inline std::string resolve_aux_file(const std::string& pack_dir, const std::string& model_dir, const char* file_name) {
    const std::string a = pack_dir + "/" + file_name;
    if (_access(a.c_str(), 0) == 0) return a;
    const std::string b = model_dir + "/" + file_name;
    if (_access(b.c_str(), 0) == 0) return b;
    return a;
}

}

#include "models/mistral5/mistral_prefill_pass.hpp"

namespace forge::mistral_dll {

struct HipMistralEngine {
    Side hub;
    Side twin;
    Side third;
    std::vector<Side*> sides;
    forge::relay::Relay relay;
    std::list<Loan> reader_room;
    std::unique_ptr<ChunkReader> reader;
    bool lent = false;
    std::unique_ptr<forge::cpu::ChunkLane<M5ExpertShape>> lane;
    bool away = false;
    MistralEmbedTable embed;
    std::unique_ptr<forge::ExpertPlacement> placed;
    std::unique_ptr<forge::ExpertRing> ring;
    std::unique_ptr<CpuColdExpertPool<M5ExpertShape>> cpu;
    std::atomic<int> lane_at_work{0};
    int calm = std::clamp(env_int("FORGE_M5_MOVE_CALM", 2), 0, 2);
    std::unique_ptr<forge::ExpertMoves> moves;
    int layers = kBlocks;
    int max_ctx = 4096;
    int pool_pages = 80;
    int dsa_layers = 0;
    int gdp_layers = 0;
    int moe_blocks = 0;
    int experts_per_block = kExperts;
    int cpu_threads = 8;
    int max_vram_experts = 64;
    float plane_cut = 0.0f;
    float cold_cut = env_float("FORGE_M5_COLD_CUT", 0.0f);
    bool fp16_wire = true;
    bool partial_pack = false;
    double load_seconds = 0.0;
    u32 tries = 0;
    u32 moe_tag = 0;
    u64 pass_count = 0;
    int gdp_state_len = 0;
    bool state_dirty = false;
    int last_emb_rows = kBatchMax;
    int64_t gdp_resets = 0;
    int64_t gdp_rollbacks = 0;
    int64_t cpu_folded_total = 0;
    std::vector<int32_t> committed_tokens;
    std::vector<int32_t> last_batch_tokens;
    std::deque<GdpCheckpoint> ckpts;
    size_t kept_states = kMaxCkpts;
    bool columns = false;
    int ring_min = env_int("FORGE_M5_RING_MIN", 768);
    bool one_apart = env_int("FORGE_M5_LAST_APART", 1) != 0;
    int next_dev_ckpt_slot = 0;
    ForgeHipStats stats{};

    bool queued = false;
    u32 q_key = 0;
    u32 q_moe_base = 0;
    u64 q_pass_idx = 0;
    int q_committed = 0;
    int q_active_rows = 0;
    int q_need_logits = 0;
    int q_direct = 0;
    int q_logits_mode = 0;
    int q_max_k = 0;
    float* d_taps = nullptr;
    float tap_read[3] = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
    uint32_t* cached_flag_host = nullptr;
    uint32_t* cached_flag_dev = nullptr;

    std::mutex cpu_mu;
    std::condition_variable cpu_cv;
    std::thread cpu_thread;
    bool cpu_stop = false;
    u64 cpu_job_seq = 0;
    std::atomic<u64> cpu_done_seq{0};
    std::atomic<bool> cpu_abort{false};
    int cpu_job_rows = 0;
    u32 cpu_job_moe_base = 0;
    std::string cpu_job_err;

    explicit HipMistralEngine(const ForgeHipConfig& cfg)
        : layers(cfg.layers > 0 ? cfg.layers : kBlocks),
          max_ctx(cfg.ctx > 0 ? cfg.ctx : 4096),
          pool_pages((max_ctx + kPage - 1) / kPage + 16),
          fp16_wire(cfg.use_fp16_wire != 0) {
        if (!cfg.hub_pack || !cfg.twin_pack || !cfg.model_dir) {
            throw std::invalid_argument("hub_pack, twin_pack, and model_dir are required");
        }
        if (layers < 1 || layers > kBlocks) {
            throw std::invalid_argument("layers must be in [1, 40]");
        }
        if (max_ctx < 1 || pool_pages < 1) {
            throw std::invalid_argument("invalid ctx or pool_pages");
        }
        if (_access(cfg.hub_pack, 0) != 0) throw std::runtime_error(std::string("missing hub pack: ") + cfg.hub_pack);
        if (_access(cfg.twin_pack, 0) != 0) throw std::runtime_error(std::string("missing twin pack: ") + cfg.twin_pack);

        const double t0 = now_seconds();
        leave_cores = std::clamp(env_int("FORGE_M5_LEAVE_CORES", 1), 0, 4);
        cpu_threads = std::max(1, env_int("FORGE_M5_CPU_THREADS", 8) - leave_cores);
        max_vram_experts = std::max(0, env_int("FORGE_M5_VRAM_EXPERTS", 64));
        plane_cut = env_float("FORGE_M5_PLANE_CUT", 0.0f);
        kept_states = static_cast<size_t>(std::max(1, env_int("FORGE_M5_STATES", static_cast<int>(kMaxCkpts))));

        const std::string pack_dir = std::filesystem::path(cfg.hub_pack).parent_path().string();
        const std::string model_dir = cfg.model_dir;
        const std::string exp_a = resolve_aux_file(pack_dir, model_dir, "experts_a.bin");
        const std::string exp_b = resolve_aux_file(pack_dir, model_dir, "experts_b.bin");
        const std::string rank_path = resolve_aux_file(pack_dir, model_dir, "rank.bin");

        std::vector<int> card_slots = int_list("FORGE_M5_SLOTS", true), ring_slots = int_list("FORGE_M5_RING");
        if (card_slots.empty()) card_slots = {max_vram_experts, max_vram_experts};
        if (card_slots.size() < 2 || card_slots.size() > 3) throw std::invalid_argument("FORGE_M5_SLOTS names two or three cards");
        if (card_slots[0] < 0 || card_slots[1] < 0 || (card_slots.size() == 3 && card_slots[2] < 0 && card_slots[2] != kAsFits)) {
            throw std::invalid_argument("FORGE_M5_SLOTS takes counts, and auto only for the third card");
        }
        ring_slots.resize(card_slots.size(), 0);
        std::vector<int> buses = {cfg.bus_hub > 0 ? cfg.bus_hub : 3, cfg.bus_twin > 0 ? cfg.bus_twin : 6};
        if (card_slots.size() == 3) buses.push_back(env_int("FORGE_M5_THIRD_BUS", 12));
        forge::bus::Card cards[3];
        forge::bus::pick(buses, cards);
        sides = {&hub, &twin};
        if (buses.size() == 3) sides.push_back(&third);
        third.mem.card = cards[2];

        hub.hub = true;
        hub.gdp_h0 = 0;
        hub.gdp_nh = kGdpHubHeads;
        hub.head_rows = kHeadHub;
        hub.head_offset = 0;
        hub.mem.card = cards[0];

        twin.hub = false;
        twin.gdp_h0 = kGdpHubHeads;
        twin.gdp_nh = kGdpTwinHeads;
        twin.head_rows = kHeadTwin;
        twin.head_offset = kHeadHub;
        twin.mem.card = cards[1];

        auto words = std::async(std::launch::async, [&] { embed.load(pack_dir, model_dir); });
        M5Pack hp(cfg.hub_pack, pack_fail);
        M5Pack tp(cfg.twin_pack, pack_fail);
        const PackMeta hmeta = read_pack_meta(hp);
        const PackMeta tmeta = read_pack_meta(tp);
        if (std::memcmp(hmeta.magic, kPackMagic, 8) != 0 || std::memcmp(tmeta.magic, kPackMagic, 8) != 0) {
            throw std::runtime_error("bad Mistral 5 pack magic");
        }
        if (hmeta.version != kPackVersion || tmeta.version != kPackVersion) {
            throw std::runtime_error("unsupported Mistral 5 pack version");
        }
        if (hmeta.blocks != tmeta.blocks || hmeta.experts_per_block != tmeta.experts_per_block) {
            throw std::runtime_error("hub/twin Mistral 5 pack metadata mismatch");
        }
        if (hmeta.dim != kDim || hmeta.vocab != kVocab || hmeta.gdp_hub_heads != kGdpHubHeads || hmeta.gdp_twin_heads != kGdpTwinHeads) {
            throw std::runtime_error("Mistral 5 pack geometry mismatch");
        }
        if (layers > static_cast<int>(hmeta.blocks)) {
            throw std::invalid_argument("requested layers exceed pack block count");
        }
        if (hmeta.experts_per_block == 0 || hmeta.experts_per_block > static_cast<u32>(kExperts)) {
            throw std::runtime_error("invalid experts_per_block in Mistral 5 pack");
        }
        if (layers == kBlocks && hmeta.head_hub > 0 && (hmeta.head_hub != kHeadHub || hmeta.head_twin != kHeadTwin)) {
            throw std::runtime_error("Mistral 5 lm_head split mismatch");
        }

        experts_per_block = static_cast<int>(hmeta.experts_per_block);
        partial_pack = experts_per_block < kExperts;
        if (partial_pack) {
            std::fprintf(stderr, "hip_mistral5: partial smoke pack epb=%d < %d; expert-ID folding enabled for smoke pack only\n",
                         experts_per_block, kExperts);
            std::fflush(stderr);
        }

        {
            auto other = std::async(std::launch::async, [&] { load_block_weights(twin, tp, layers, pool_pages, tmeta); });
            load_block_weights(hub, hp, layers, pool_pages, hmeta);
            other.get();
        }
        std::fprintf(stderr, "hip_mistral5 trunk on two cards, %.1f s (waiting for the disk: hub %.1f, twin %.1f)\n", now_seconds() - t0, hp.reading, tp.reading);
        alloc_side_scratch(hub, max_ctx, pool_pages);
        alloc_side_scratch(twin, max_ctx, pool_pages);
        whole_ready = hub.light && twin.light;
        if (whole_ready)
            for (Side* s : sides) s->open_program(s == &third ? 56 : 80);
        if (whole_ready && env_int("FORGE_M5_ACTIVE", 0) != 0)
            for (BlockWeights& w : hub.layers)
                if (w.ffn_out.w && w.ffn_out.grid == Grid::Fp8) w.ffn_columns = build_columns(hub.mem, w.ffn_out);
        if (whole_ready && env_int("FORGE_M5_SCOUT", 1) != 0 && hub.head && twin.head)
            for (Side* s : {&hub, &twin}) {
                s->scout = build_scout(s->mem, s->lane_head);
                open_scout(*s);
            }
        if (sides.size() == 3) {
            third.layers.resize(static_cast<size_t>(layers));
            alloc_side_scratch(third, 1, 1);
            const size_t n_lat = static_cast<size_t>(kBatchMax) * static_cast<size_t>(kLatent);
            third.h_part = third.mem.shared<float>(n_lat);
            third.d_part = third.mem.shared_dev(third.h_part);
            third.h_part_flag = third.mem.shared<u32>(16);
            third.d_part_flag = third.mem.shared_dev(third.h_part_flag);
            third.h_wait_status = third.mem.shared<u32>(16);
            third.d_wait_status = third.mem.shared_dev(third.h_wait_status);
            third.route_pick = third.mem.shared_dev(hub.h_pick);
            third.route_weight = third.mem.shared_dev(hub.h_weight);
            third.route_lat = third.mem.shared_dev(hub.h_lat);
            third.route_flag = third.mem.shared_dev(hub.h_route_flag);
            hub.d_part = hub.mem.shared_dev(third.h_part);
            hub.d_part_flag = hub.mem.shared_dev(third.h_part_flag);
        }
        d_taps = hub.mem.get<float>(static_cast<size_t>(kBatchMax) * static_cast<size_t>(kNumTaps) * static_cast<size_t>(kDim));
        const float rsum = hub.out_read[0] * hub.out_read[0] + hub.out_read[1] * hub.out_read[1] + hub.out_read[2] * hub.out_read[2];
        const char* tap_mode = std::getenv("FORGE_M5_TAP_READOUT");
        if (tap_mode && std::strcmp(tap_mode, "mean") == 0) {
            tap_read[0] = tap_read[1] = tap_read[2] = 1.0f / 3.0f;
        } else if (hub.head && rsum > 0.0f) {
            tap_read[0] = hub.out_read[0];
            tap_read[1] = hub.out_read[1];
            tap_read[2] = hub.out_read[2];
        } else {
            tap_read[0] = tap_read[1] = tap_read[2] = 1.0f / 3.0f;
        }

        dsa_layers = static_cast<int>(hub.dsa_block_ids.size());
        gdp_layers = static_cast<int>(hub.gdp_block_ids.size());
        for (int bi = 0; bi < layers; ++bi) {
            if (kBlockSpecs[static_cast<size_t>(bi)].ffn == Ffn::Moe) ++moe_blocks;
        }

        const double tp0 = now_seconds();
        const int a_turn = env_int("FORGE_M5_MOVES", 32);
        const bool ram_later = env_int("FORGE_M5_RAM_LATER", 0) != 0;
        columns = moe_blocks > 0 && env_int("FORGE_M5_RAM_COLUMNS", 1) != 0;
        auto drafter = std::async(std::launch::async, [&] { load_mtp(pack_dir); });
        const int spare_slots = partial_pack ? 0 : std::clamp(a_turn, 0, 32);
        if (card_slots.size() == 3 && card_slots[2] == kAsFits) {
            const int others = moe_blocks * experts_per_block - card_slots[0] - card_slots[1];
            const auto fit = forge::room::slots_that_fit(forge::room::card_room(buses[2]), {.slot_bytes = kPlaneABytes + kPlaneBBytes,
                                                                                                    .extra = spare_slots + ring_slots[2],
                                                                                                    .later = 200ull << 20,
                                                                                                    .windows = static_cast<uint64_t>(std::max(0, env_int("FORGE_M5_ROOM", 500))) << 20,
                                                                                                    .safe = std::max(0, env_int("FORGE_M5_SLOTS_SAFE", 1850)),
                                                                                                    .most = std::max(0, others)});
            card_slots[2] = fit.slots;
            std::fprintf(stderr, "hip_mistral5 %s\n", fit.say.c_str());
            std::fflush(stderr);
        }
        placed = place_experts(sides, exp_a, exp_b, rank_path, layers, moe_blocks, experts_per_block, card_slots, ring_slots,
                               env_int("FORGE_M5_RAM_EXPERTS", -1), std::clamp(env_int("FORGE_M5_READERS", 6), 1, 32), spare_slots, ram_later,
                               !columns ? nullptr : std::function<void(uint8_t* const planes[2])>([](uint8_t* const planes[2]) {
                                   thread_local std::vector<uint8_t> scratch;
                                   CpuColdExpertPool<M5ExpertShape>::transpose_down_inplace(planes[0], planes[1], &scratch);
                               }));
        drafter.get();
        words.get();
        if (placed) {
            std::fprintf(stderr, "hip_mistral5 experts: %d on %d cards, %d in locked RAM%s, %d on disk, %d read from other drives, %.1f s\n",
                         placed->on_cards(), placed->cards(), placed->in_ram(), placed->settled() ? "" : " (still filling)", placed->on_disk(), placed->from_copies(), now_seconds() - tp0);
            if (placed->on_disk())
                std::fprintf(stderr, "hip_mistral5 RAM was %.1f GB short with %.1f GB free: %d experts stay on disk until some is freed\n",
                             static_cast<double>(placed->ram_short()) / static_cast<double>(forge::GIB), static_cast<double>(placed->free_at_load()) / static_cast<double>(forge::GIB), placed->on_disk());
            std::fflush(stderr);
        }
        cpu = std::make_unique<CpuColdExpertPool<M5ExpertShape>>(
            experts_per_block, cpu_threads, 0, 0, moe_blocks > 0 ? exp_a : "", moe_blocks > 0 ? exp_b : "", leave_cores);
        if (placed && a_turn > 0 && !partial_pack && !placed->ram_spares().empty()) {
            using Pool = CpuColdExpertPool<M5ExpertShape>;
            forge::MoveConfig m;
            for (Side* s : sides) {
                m.devices.push_back(s->mem.card.dev);
                m.pools.push_back({s->pool_a, s->pool_b});
            }
            m.a_turn = a_turn;
            m.later = std::clamp(env_int("FORGE_M5_MOVES_LATER", 4), 0, a_turn);
            m.hands = std::clamp(env_int("FORGE_M5_MOVE_HANDS", 3), 1, 8);
            m.half_life = env_float("FORGE_M5_MOVE_HALF", 64.0f);
            m.prefill_half_life = env_float("FORGE_M5_PREFILL_HALF", 80.0f);
            m.recency_half_life = env_float("FORGE_M5_RECENCY_HALF", 12.0f);
            m.recency_weight = env_float("FORGE_M5_RECENCY_WEIGHT", 0.25f);
            m.margin = env_float("FORGE_M5_MOVE_MARGIN", 0.25f);
            m.gain = env_float("FORGE_M5_MOVE_GAIN", 0.12f);
            m.prefill_floor = env_float("FORGE_M5_PREFILL_FLOOR", 0.04f);
            m.pump_min_spares = std::max(1, env_int("FORGE_M5_PUMP_SPARES", 4));
            m.layer_min = std::max(0, env_int("FORGE_M5_LAYER_MIN", 64));
            m.prefill_pump = env_int("FORGE_M5_PREFILL_PUMP", 1) != 0;
            if (env_int("FORGE_M5_MOVE_BESIDE", 1) != 0) {
                std::string beside;
                for (Side* s : sides) {
                    s->mem.here();
                    if (!s->run.stream) check_hip(hipStreamCreate(&s->run.stream), "hipStreamCreate");
                    m.streams.push_back(streams_beside(s->run.stream, s->pool_a, kPlaneABytes));
                    beside += m.streams.back()[0] ? " yes" : " no";
                }
                std::fprintf(stderr, "hip_mistral5 experts are copied beside the pass:%s\n", beside.c_str());
                std::fflush(stderr);
            }
            m.affinity = forge::quiet_cores();
            m.trades = std::clamp(env_int("FORGE_M5_TRADES", 0), 0, a_turn);
            m.shares = sides.size() == 3 ? std::vector<float>{0.30f, 0.56f, 0.14f} : std::vector<float>{0.4f, 0.6f};
            if (columns) {
                m.dress = [this](const uint8_t* const from[2], uint8_t* const to[2]) { Pool::untranspose_down_copy(from[0], from[1], to[0], to[1], {&lane_at_work}); };
                m.undress = [this](const uint8_t* const from[2], uint8_t* const to[2]) { Pool::transpose_down_copy(from[0], from[1], to[0], to[1], {&lane_at_work}); };
            }
            moves = std::make_unique<forge::ExpertMoves>(*placed, std::move(m));
        }
        if (placed) {
            cpu->bind_source([p = placed.get()](int64_t key) {
                const forge::ExpertHome h = p->home(static_cast<int>(key));
                return PlaneView{h.ram[0], h.ram[1], h.ram[1] != nullptr};
            });
        }

        for (Side* s : sides) {
            s->mem.here();
            if (!s->run.stream) check_hip(hipStreamCreate(&s->run.stream), "hipStreamCreate");
            check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize after load");
        }
        if (whole_ready && whole_on && sides.size() == 3 && env_int("FORGE_M5_AHEAD", 1) != 0 && !step_times.path && !launch_times.on) {
            for (Side* s : sides) s->open_stow(s->whole.pass, 1);
            hub.open_stow(hub.whole.draft, 2);
            ahead.on = true;
        }
        if (gdp_layers > 0 && env_int("FORGE_M5_DEV_CKPT", 1) != 0) {
            const auto vram_free_of = [](const Side& s) {
                size_t free_b = 0, all_b = 0;
                s.mem.here();
                check_hip(hipMemGetInfo(&free_b, &all_b), "hipMemGetInfo");
                return free_b;
            };
            const size_t hub_h_all = static_cast<size_t>(kDevCkptSlots) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(hub.gdp_nh) * static_cast<size_t>(kGdpElems) * 4u;
            const size_t hub_s_all = static_cast<size_t>(kDevCkptSlots) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(hub.gdp_nh) * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
            const size_t twin_h_all = static_cast<size_t>(kDevCkptSlots) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(twin.gdp_nh) * static_cast<size_t>(kGdpElems) * 4u;
            const size_t twin_s_all = static_cast<size_t>(kDevCkptSlots) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(twin.gdp_nh) * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
            const size_t hub_need = ChunkReader::hub_bytes(2048) + (256u << 20) + (hub_h_all + hub_s_all) * sizeof(float);
            const size_t twin_need = ChunkReader::hub_bytes(2048) / 2u + (256u << 20) + (twin_h_all + twin_s_all) * sizeof(float);
            if (vram_free_of(hub) > hub_need && vram_free_of(twin) > twin_need) {
                hub.d_ckpt_H = hub.mem.get<float>(hub_h_all);
                hub.d_ckpt_S = hub.mem.get<float>(hub_s_all);
                twin.d_ckpt_H = twin.mem.get<float>(twin_h_all);
                twin.d_ckpt_S = twin.mem.get<float>(twin_s_all);
            }
        }
        if (moe_blocks > 0) {
            cpu_thread = std::thread([this] { cpu_worker_loop(); });
        }
        if (!relay.open({cards[0].dev, hub.run.stream, nullptr}, {cards[1].dev, twin.run.stream, nullptr},
                        kWireSitesTotal, static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim) * 4u)) {
            throw std::runtime_error("failed to open PeerChannel relay between hub and twin");
        }
        hub.whole.peer = const_cast<u32*>(relay.channel()[0].tap_word.argument());
        twin.whole.peer = const_cast<u32*>(relay.channel()[1].tap_word.argument());
        try_relay();
        open_chats(cfg.hub_pack);
        reset_states_gpu();
        load_seconds = now_seconds() - t0;
        std::fprintf(stderr, "hip_mistral5 loaded %d blocks (%d gdp, %d dsa, %d moe, epb=%d) in %.2f s (link=%s, avxvnni=%d, hub_kv=%.1f MiB, twin_kv=%.1f MiB)\n",
                     layers, gdp_layers, dsa_layers, moe_blocks, experts_per_block, load_seconds,
                     relay.channel().direct() ? "p2p" : "host",
                     static_cast<int>(CpuColdExpertPool<M5ExpertShape>::has_avxvnni()),
                     static_cast<double>(hub.mem.kv_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(twin.mem.kv_bytes) / (1024.0 * 1024.0));
        for (Side* s : sides) {
            s->mem.here();
            size_t free_bytes = 0, all_bytes = 0;
            check_hip(hipMemGetInfo(&free_bytes, &all_bytes), "hipMemGetInfo");
            const forge::room::CardRoom r = forge::room::card_room(s->mem.card.spec->bus);
            std::fprintf(stderr, "hip_mistral5 %s: %.0f MiB free of %.0f; Windows, all programs together: %.0f on the card, %.0f let go, %.0f free, %.0f in ordinary memory\n", s->name(),
                         static_cast<double>(free_bytes) / 1048576.0, static_cast<double>(all_bytes) / 1048576.0, static_cast<double>(r.used) / 1048576.0, static_cast<double>(r.idle) / 1048576.0,
                         static_cast<double>(r.free) / 1048576.0, static_cast<double>(r.shared) / 1048576.0);
        }
        std::fflush(stderr);
    }

    ~HipMistralEngine() {
        try {
            stand_down();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hip_mistral5 closing: %s\n", e.what());
        }
        if (ahead.on) std::fprintf(stderr, "hip_mistral5 ahead: %lld drafts, %lld passes, %lld not wanted\n", static_cast<long long>(ahead.drafts), static_cast<long long>(ahead.passes), static_cast<long long>(ahead.dropped));
        save_uses();
        print_times();
        if (queued) {
            for (Side* s : sides) *s->h_flag = q_key;
#ifdef _WIN32
            _mm_sfence();
#endif
            queued = false;
        }
        if (cpu_thread.joinable()) {
            cpu_abort.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(cpu_mu);
                cpu_stop = true;
            }
            cpu_cv.notify_one();
            cpu_thread.join();
        }
        (void)relay.settle(5000u);
        (void)relay.close();
    }

    void reset_states_gpu() {
        pay();
        for (Side* s : sides) {
            s->mem.here();
            const size_t nh = static_cast<size_t>(s->gdp_nh);
            const size_t h_bytes = nh * static_cast<size_t>(kGdpElems) * 4u * sizeof(float);
            const size_t s_bytes = nh * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim) * sizeof(float);
            for (int bi : s->gdp_block_ids) {
                BlockWeights& bw = s->layers[static_cast<size_t>(bi)];
                check_hip(hipMemset(bw.gdp_H, 0, h_bytes), "zero gdp_H");
                check_hip(hipMemset(bw.gdp_S, 0, s_bytes), "zero gdp_S");
            }
            if (s->hub) {
                for (int bi : s->dsa_block_ids) {
                    BlockWeights& bw = s->layers[static_cast<size_t>(bi)];
                    check_hip(hipMemset(bw.cur_K, 0, static_cast<size_t>(kBatchMax) * kKRow * sizeof(u32)), "zero cur_K");
                    check_hip(hipMemset(bw.cur_V, 0, static_cast<size_t>(kBatchMax) * kKRow * sizeof(u32)), "zero cur_V");
                    check_hip(hipMemset(bw.cur_IK, 0, static_cast<size_t>(kBatchMax) * kIKRow * sizeof(u32)), "zero cur_IK");
                }
            }
        }
        committed_tokens.clear();
        last_batch_tokens.clear();
        ckpts.clear();
        if (reader) reader->state_pos = 0;
        next_dev_ckpt_slot = 0;
        gdp_state_len = 0;
        state_dirty = false;
        unread.n = 0;
        bare = false;
        chats.cut(0);
        ++gdp_resets;
    }

    void capture_gdp_checkpoint(int pos, bool to_ram = false) {
        if (gdp_layers == 0 || pos <= 0) return;
        file_state();
        const bool on_card = !to_ram && hub.d_ckpt_H && twin.d_ckpt_H;
        if (!ckpts.empty() && ckpts.back().pos == pos && (on_card ? ckpts.back().dev_slot >= 0 : !ckpts.back().hub_h.empty())) return;
        stand_down();
        pay();
        if (on_card) {
            const int slot = next_dev_ckpt_slot;
            next_dev_ckpt_slot = (next_dev_ckpt_slot + 1) % kDevCkptSlots;
            for (auto& old : ckpts) {
                if (old.dev_slot == slot) old.dev_slot = -1;
            }
            std::erase_if(ckpts, [](const GdpCheckpoint& old) { return old.dev_slot < 0 && old.hub_h.empty(); });
            for (Side* s : {&hub, &twin}) {
                const int h_elems = s->gdp_nh * kGdpElems * 4;
                const int s_elems = s->gdp_nh * kGdpVDim * kGdpQkDim;
                const size_t h_off = static_cast<size_t>(slot) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(h_elems);
                const size_t s_off = static_cast<size_t>(slot) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(s_elems);
                s->mem.here();
                s->run.status = hipSuccess;
                s->go(gdp_layers * 32, 256, k_save_gdp_ckpt_all_m5,
                      s->d_gdp_liveH_ptrs, s->d_gdp_liveS_ptrs,
                      s->d_ckpt_H + h_off, s->d_ckpt_S + s_off,
                      gdp_layers, h_elems, s_elems);
                check_hip(s->run.status, "k_save_gdp_ckpt_all_m5 launch");
                (void)hipStreamQuery(s->run.stream);
            }
            if (ckpts.empty() || ckpts.back().pos != pos) ckpts.emplace_back().pos = pos;
            ckpts.back().dev_slot = slot;
            return;
        }
        if (ckpts.empty() || ckpts.back().pos != pos) ckpts.emplace_back().pos = pos;
        GdpCheckpoint& c = ckpts.back();
        const size_t h_hub_one = static_cast<size_t>(hub.gdp_nh) * static_cast<size_t>(kGdpElems) * 4u;
        const size_t s_hub_one = static_cast<size_t>(hub.gdp_nh) * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
        const size_t h_twin_one = static_cast<size_t>(twin.gdp_nh) * static_cast<size_t>(kGdpElems) * 4u;
        const size_t s_twin_one = static_cast<size_t>(twin.gdp_nh) * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
        c.hub_h.resize(static_cast<size_t>(gdp_layers) * h_hub_one);
        c.hub_s.resize(static_cast<size_t>(gdp_layers) * s_hub_one);
        c.twin_h.resize(static_cast<size_t>(gdp_layers) * h_twin_one);
        c.twin_s.resize(static_cast<size_t>(gdp_layers) * s_twin_one);
        for (size_t g = 0; g < hub.gdp_block_ids.size(); ++g) {
            const BlockWeights& hw = hub.layers[static_cast<size_t>(hub.gdp_block_ids[g])];
            const BlockWeights& tw = twin.layers[static_cast<size_t>(twin.gdp_block_ids[g])];
            hub.mem.take(c.hub_h.data() + g * h_hub_one, hw.gdp_H, h_hub_one * sizeof(float));
            hub.mem.take(c.hub_s.data() + g * s_hub_one, hw.gdp_S, s_hub_one * sizeof(float));
            twin.mem.take(c.twin_h.data() + g * h_twin_one, tw.gdp_H, h_twin_one * sizeof(float));
            twin.mem.take(c.twin_s.data() + g * s_twin_one, tw.gdp_S, s_twin_one * sizeof(float));
        }
        thin_checkpoints(pos);
    }

    size_t state_words(const Side& s, bool turns) const {
        return static_cast<size_t>(gdp_layers) * static_cast<size_t>(s.gdp_nh) * (turns ? static_cast<size_t>(kGdpVDim * kGdpQkDim) : static_cast<size_t>(kGdpElems) * 4u);
    }

    void send_state() {
        for (int i = 0; i < 2; ++i) {
            Side& s = *sides[static_cast<size_t>(i)];
            s.mem.here();
            s.go(gdp_layers * 32, 256, k_save_gdp_ckpt_all_m5, s.d_gdp_liveH_ptrs, s.d_gdp_liveS_ptrs, reader->state[i].dev, reader->state[i].dev + state_words(s, false),
                 gdp_layers, s.gdp_nh * kGdpElems * 4, s.gdp_nh * kGdpVDim * kGdpQkDim);
            check_hip(s.run.status, "prompt state launch");
        }
    }

    void file_state() {
        const int pos = reader ? std::exchange(reader->state_pos, 0) : 0;
        if (pos <= 0) return;
        if (ckpts.empty() || ckpts.back().pos != pos) ckpts.emplace_back().pos = pos;
        GdpCheckpoint& c = ckpts.back();
        if (!c.hub_h.empty()) return;
        const auto copy = [&](int i, const Side& s, std::vector<float>& h, std::vector<float>& t) {
            const float *from = reader->state[i].at, *mid = from + state_words(s, false);
            h.assign(from, mid);
            t.assign(mid, mid + state_words(s, true));
        };
        copy(0, hub, c.hub_h, c.hub_s);
        copy(1, twin, c.twin_h, c.twin_s);
        thin_checkpoints(pos);
    }

    void thin_checkpoints(int pos) {
        const auto in_ram = [](const GdpCheckpoint& k) { return !k.hub_h.empty(); };
        while (static_cast<size_t>(std::count_if(ckpts.begin(), ckpts.end(), in_ram)) > kept_states) {
            size_t drop = ckpts.size();
            double least = 0.0;
            for (size_t i = 0; i + 1 < ckpts.size(); ++i) {
                if (!in_ram(ckpts[i])) continue;
                const double gap = static_cast<double>(ckpts[i + 1].pos - (i ? ckpts[i - 1].pos : 0)) / (pos + kCkptStride - ckpts[i].pos);
                if (drop == ckpts.size() || gap < least) {
                    drop = i;
                    least = gap;
                }
            }
            ckpts.erase(ckpts.begin() + static_cast<std::ptrdiff_t>(drop));
        }
    }

    void restore_gdp_checkpoint(const GdpCheckpoint& c) {
        pay();
        if (c.dev_slot >= 0 && hub.d_ckpt_H && twin.d_ckpt_H) {
            for (Side* s : {&hub, &twin}) {
                const int h_elems = s->gdp_nh * kGdpElems * 4;
                const int s_elems = s->gdp_nh * kGdpVDim * kGdpQkDim;
                const size_t h_off = static_cast<size_t>(c.dev_slot) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(h_elems);
                const size_t s_off = static_cast<size_t>(c.dev_slot) * static_cast<size_t>(gdp_layers) * static_cast<size_t>(s_elems);
                s->mem.here();
                s->run.status = hipSuccess;
                s->go(gdp_layers * 32, 256, k_load_gdp_ckpt_all_m5,
                      s->d_ckpt_H + h_off, s->d_ckpt_S + s_off,
                      s->d_gdp_liveH_ptrs, s->d_gdp_liveS_ptrs,
                      gdp_layers, h_elems, s_elems);
                check_hip(s->run.status, "k_load_gdp_ckpt_all_m5 launch");
                check_hip(hipStreamSynchronize(s->run.stream), "k_load_gdp_ckpt_all_m5 sync");
            }
            return;
        }
        const size_t h_hub_one = static_cast<size_t>(hub.gdp_nh) * static_cast<size_t>(kGdpElems) * 4u;
        const size_t s_hub_one = static_cast<size_t>(hub.gdp_nh) * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
        const size_t h_twin_one = static_cast<size_t>(twin.gdp_nh) * static_cast<size_t>(kGdpElems) * 4u;
        const size_t s_twin_one = static_cast<size_t>(twin.gdp_nh) * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim);
        for (size_t g = 0; g < hub.gdp_block_ids.size(); ++g) {
            const BlockWeights& hw = hub.layers[static_cast<size_t>(hub.gdp_block_ids[g])];
            const BlockWeights& tw = twin.layers[static_cast<size_t>(twin.gdp_block_ids[g])];
            hub.mem.put(hw.gdp_H, c.hub_h.data() + g * h_hub_one, h_hub_one * sizeof(float));
            hub.mem.put(hw.gdp_S, c.hub_s.data() + g * s_hub_one, s_hub_one * sizeof(float));
            twin.mem.put(tw.gdp_H, c.twin_h.data() + g * h_twin_one, h_twin_one * sizeof(float));
            twin.mem.put(tw.gdp_S, c.twin_s.data() + g * s_twin_one, s_twin_one * sizeof(float));
        }
    }

    void align_state_to(int target_len) {
        if (target_len < 0) throw std::invalid_argument("negative committed_len");
        seat_in(target_len);
        if (target_len == 0) {
            if (gdp_state_len != 0 || state_dirty || !committed_tokens.empty()) {
                reset_states_gpu();
            }
            return;
        }
        if (state_dirty) {
            throw std::logic_error("GDP state is dirty after failed pass; reset with committed_len=0");
        }
        if (target_len == gdp_state_len) return;
        if (target_len > gdp_state_len) {
            throw std::logic_error("committed_len jumped ahead of GDP state (" +
                                   std::to_string(target_len) + " > " + std::to_string(gdp_state_len) + ")");
        }
        if (target_len > static_cast<int>(committed_tokens.size())) {
            throw std::logic_error("committed token history shorter than rewind target");
        }
        rewind(target_len, target_len);
    }

    struct Lost : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    template <class F> void twice(int at, int newest, F&& work) {
        try {
            work();
        } catch (const Lost& e) {
            stand_down();
            std::fprintf(stderr, "hip_mistral5: the cards lost each other at %d and it is read again: %s\n", at, e.what());
            std::fflush(stderr);
            if (at > static_cast<int>(committed_tokens.size())) throw;
            if (state_dirty) {
                state_dirty = false;
                rewind(at, newest);
            }
            work();
        }
    }

    void rewind(int target_len, int newest) {
        const std::vector<int32_t> said(committed_tokens.begin(), committed_tokens.begin() + target_len);
        try {
            reread(target_len, newest);
        } catch (...) {
            committed_tokens = said;
            throw;
        }
    }

    void reread(int target_len, int newest) {
        pay();
        file_state();
        int base_pos = 0;
        const GdpCheckpoint* found = nullptr;
        for (const auto& c : ckpts) {
            if ((c.dev_slot >= 0 || !c.hub_h.empty()) && c.pos <= newest && c.pos >= base_pos) {
                base_pos = c.pos;
                found = &c;
            }
        }
        const Held point = best_point(base_pos, std::min(newest, target_len));
        if (point) {
            stand_on(*point);
            base_pos = point->pos;
        } else if (found) {
            restore_gdp_checkpoint(*found);
        } else {
            for (Side* s : sides) {
                s->mem.here();
                const size_t nh = static_cast<size_t>(s->gdp_nh);
                const size_t h_bytes = nh * static_cast<size_t>(kGdpElems) * 4u * sizeof(float);
                const size_t s_bytes = nh * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim) * sizeof(float);
                for (int bi : s->gdp_block_ids) {
                    BlockWeights& bw = s->layers[static_cast<size_t>(bi)];
                    check_hip(hipMemset(bw.gdp_H, 0, h_bytes), "zero gdp_H rewind");
                    check_hip(hipMemset(bw.gdp_S, 0, s_bytes), "zero gdp_S rewind");
                }
            }
        }
        while (!ckpts.empty() && ckpts.back().pos > target_len) ckpts.pop_back();
        const std::vector<int32_t> replay_tokens(committed_tokens.begin() + base_pos, committed_tokens.begin() + target_len);
        gdp_state_len = base_pos;
        chats.cut(base_pos);
        ++gdp_rollbacks;
        size_t chunked = 0;
        while (reader && replay_tokens.size() - chunked >= 64) {
            const int T = static_cast<int>(std::min<size_t>(static_cast<size_t>(reader->most), replay_tokens.size() - chunked));
            ForgeHipPrefillStats st{};
            read_chunk(replay_tokens.data() + chunked, T, base_pos + static_cast<int>(chunked), static_cast<int>(replay_tokens.size() - chunked) - T, chunked + static_cast<size_t>(T) < replay_tokens.size(), false, st);
            chunked += static_cast<size_t>(T);
        }
        for (size_t off = chunked; off < replay_tokens.size(); off += static_cast<size_t>(kBatchMax)) {
            const int chunk = static_cast<int>(std::min<size_t>(kBatchMax, replay_tokens.size() - off));
            std::vector<int32_t> pos(static_cast<size_t>(chunk));
            std::vector<u32> anc(static_cast<size_t>(chunk));
            std::vector<int32_t> neg(static_cast<size_t>(chunk), -1);
            for (int r = 0; r < chunk; ++r) {
                pos[static_cast<size_t>(r)] = base_pos + static_cast<int>(off) + r;
                anc[static_cast<size_t>(r)] = (1u << (r + 1)) - 1u;
            }
            ForgeHipBatch rb{};
            rb.committed_len = base_pos + static_cast<int>(off);
            rb.active_rows = chunk;
            rb.need_logits = 0;
            rb.commit_direct = 1;
            rb.row_tokens = replay_tokens.data() + off;
            rb.row_pos = pos.data();
            rb.anc = anc.data();
            rb.write_slots_local = neg.data();
            execute_pass_sync(rb, nullptr, nullptr, 0, true);
        }
        committed_tokens.resize(static_cast<size_t>(base_pos));
        committed_tokens.insert(committed_tokens.end(), replay_tokens.begin(), replay_tokens.end());
        gdp_state_len = target_len;
    }

    template <int B_SUB>
    void launch_moe_sub(Side& s, const BlockWeights& w, int b0) {
        if (!w.pool_a) return;
        const u32* p_ptr = s.pick + static_cast<size_t>(b0) * static_cast<size_t>(kTopK);
        const float* w_ptr = s.weight + static_cast<size_t>(b0) * static_cast<size_t>(kTopK);
        const float* l_ptr = s.lat + static_cast<size_t>(b0) * static_cast<size_t>(kLatent);
        float* o_ptr = s.moe_out + static_cast<size_t>(b0) * static_cast<size_t>(kLatent);
        const bool early = s.hub && down_first > 0;
        const int up_at = 9, mid_at = s.hub ? 11 : 13, down_at = early ? 11 : down_late;
        const auto down = [&](bool on) {
            s.step(down_at);
            s.first_of = on && early ? down_first : 0;
            s.late_of = on ? down_late : 7;
            if (!on) s.whole.book.aside = false;
        };
        const bool aside = s.whole.on && s.whole.eager > 0 && &s != &third;
        s.step(6);
        if constexpr (B_SUB == 1) {
            s.go(2, 256, k_plan_and_quant_m5<kExperts, kTopK, 1>, p_ptr, w.where_tbl, w_ptr, s.plan_head, s.plan_calls, s.cold, s.gain, plane_cut,
                 l_ptr, s.XF, s.x_sums, s.xn, kLatent);
            s.step(up_at);
            s.whole.book.aside = aside;
            s.go(plane_up_coal_jobs<M5ExpertShape, kTopK>(), 256, k_plane_up_coal<M5ExpertShape, 1>, s.plan_head, s.plan_calls, w.pool_a, w.pool_b, s.XF, s.x_sums, s.xn, s.exp_hid);
            s.step(mid_at);
            s.go(kTopK, 256, k_plane_mid_256_m5, s.plan_head, s.plan_calls, s.exp_hid, s.HF, s.h_sums, s.hn, kExpHidden, kExpHidden, 1, kRelu2Clamp, across);
            s.step(down_at);
            if (!s.hub) s.nudge(4, 7);
            down(true);
            s.go(plane_down_coop_coal_jobs<M5ExpertShape, 8>(), 8 * 32, across ? k_plane_down_coop_coal<M5ExpertShape, 1, 8, false, true> : k_plane_down_coop_coal<M5ExpertShape, 1, 8, false, false>, s.plan_head, s.plan_calls, w.pool_a, w.pool_b, s.HF, s.h_sums, s.hn, s.gain, o_ptr);
            down(false);
        } else {
            s.go(1 + B_SUB, 256, k_plan_and_quant_m5<kExperts, kTopK, B_SUB>, p_ptr, w.where_tbl, w_ptr, s.plan_head, s.plan_calls, s.cold, s.gain, plane_cut,
                 l_ptr, s.XF, s.x_sums, s.xn, kLatent);
            s.step(up_at);
            s.whole.book.aside = aside;
            s.go(plane_up_coal_jobs<M5ExpertShape, B_SUB * kTopK>(), 256, k_plane_up_coal<M5ExpertShape, B_SUB>, s.plan_head, s.plan_calls, w.pool_a, w.pool_b, s.XF, s.x_sums, s.xn, s.exp_hid);
            s.step(mid_at);
            s.go(B_SUB * kTopK * B_SUB, 256, k_plane_mid_256_m5, s.plan_head, s.plan_calls, s.exp_hid, s.HF, s.h_sums, s.hn, kExpHidden, kExpHidden, B_SUB, kRelu2Clamp, across);
            s.step(down_at);
            if (!s.hub) s.nudge(8, 7);
            down(true);
            s.go(plane_down_coop_coal_jobs<M5ExpertShape, 8>(), 8 * 32, across ? k_plane_down_coop_coal<M5ExpertShape, B_SUB, 8, false, true> : k_plane_down_coop_coal<M5ExpertShape, B_SUB, 8, false, false>, s.plan_head, s.plan_calls, w.pool_a, w.pool_b, s.HF, s.h_sums, s.hn, s.gain, o_ptr);
            down(false);
        }
    }

    void launch_experts(Side& s, const BlockWeights& w, int active_rows) {
        if (!w.pool_a) {
            s.go(1, 32, k_zero_f32_m5, s.moe_out, active_rows * kLatent);
        } else if (active_rows == 1) {
            launch_moe_sub<1>(s, w, 0);
        } else {
            for (int b0 = 0; b0 < active_rows; b0 += kSubBatch) launch_moe_sub<kSubBatch>(s, w, b0);
        }
    }

    bool chain_rows = false;

    void launch_gdp_side(Side& s, const BlockWeights& w, int active_rows, bool commit_direct, bool chain) {
        const int nh = s.gdp_nh;
        const int h_elems = nh * kGdpElems * 4;
        const int s_elems = nh * kGdpVDim * kGdpQkDim;
        const int out_stride = s.hub ? (kGdpHeads * kGdpVDim) : (nh * kGdpVDim);
        const float* const H = state_at < 0 ? w.gdp_H : w.stage_H + static_cast<size_t>(state_at) * h_elems;
        const float* const S = state_at < 0 ? w.gdp_S : w.stage_S + static_cast<size_t>(state_at) * s_elems;
        float* const to_H = commit_direct ? w.gdp_H : w.stage_H + static_cast<size_t>(stage_from) * h_elems;
        float* const to_S = commit_direct ? w.gdp_S : w.stage_S + static_cast<size_t>(stage_from) * s_elems;
        if (s.light) {
            s.first_of = kBlockSpecs[static_cast<size_t>(s.block - 1)].ffn == Ffn::Moe ? first_part : 0;
            lanes(s, w.gdp, s.xa, s.proj, kDim, nh * kGdpRows, active_rows);
            s.first_of = 0;
        }
        else s.go((nh * kGdpRows + 3) / 4, 128, k_gemv_bf16_m5, w.gdp_qkvgb, s.xa, s.proj, nh * kGdpRows, kDim, active_rows, kDim, nh * kGdpRows, 0);
        s.step(8);
        if (!s.hub) s.nudge(static_cast<u32>(4 + 2 * active_rows), 7);
        if (commit_direct || chain) {
            s.go(nh, 256, k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>,
                 s.proj, w.gdp_cw, H, S, to_H, to_S,
                 w.gdp_alog, w.gdp_dtb, w.gdp_onorm, s.o_gdp,
                 nh, active_rows, nh * kGdpRows, out_stride, commit_direct ? 0 : 1, kNormEps);
        } else {
            s.go(nh, 256, k_gdp_tree_m5<kGdpQkDim, kGdpVDim, kGdpSteps>,
                 s.proj, w.gdp_cw, H, S, to_H, to_S,
                 s.d_anc, w.gdp_alog, w.gdp_dtb, w.gdp_onorm, s.o_gdp,
                 nh, active_rows, nh * kGdpRows, out_stride, 0, h_elems, s_elems, kNormEps);
        }
    }

    int state_at = -1, stage_from = 0, keys_owed = 0;
    bool keys_sent = false;
    void keep_keys() {
        hub.go(dsa_layers * keys_owed, 256, k_commit_dsa_all_m5,
               hub.d_cur_K_ptrs, hub.d_cur_V_ptrs, hub.d_cur_IK_ptrs,
               hub.d_pool_K_ptrs, hub.d_pool_V_ptrs, hub.d_pool_IK_ptrs,
               hub.d_meta, dsa_layers, keys_owed);
        keys_owed = 0;
    }
    void pay() {
        if (!keys_owed && state_at < 0) return;
        stand_down();
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            s->run.status = hipSuccess;
            if (s->hub && keys_owed) keep_keys();
            if (state_at >= 0)
                s->go(gdp_layers * 32, 256, k_commit_gdp_all_m5, s->d_gdp_stageH_ptrs, s->d_gdp_stageS_ptrs, s->d_gdp_liveH_ptrs, s->d_gdp_liveS_ptrs,
                      gdp_layers, state_at, s->gdp_nh * kGdpElems * 4, s->gdp_nh * kGdpVDim * kGdpQkDim);
            check_hip(s->run.status, "keeping the last words");
        }
        state_at = -1;
        (void)relay.settle(5000u);
    }
    void clear_way(int rows) {
        if (!booked(rows) && keys_owed) pay();
        if (state_at >= 0 && state_at < rows && (state_at >= kSubBatch || rows + kSubBatch > kBatchMax)) pay();
        stage_from = state_at >= 0 && state_at < rows ? kSubBatch : 0;
    }

    void launch_dsa_index(Side& s, const float* iqv, const float* wp, const u32* pool_IK, const u32* cur_IK,
                          const u32* pt, const u32* anc, int active_rows, int committed_len, int wps, int step_base) {
        const int n_total = committed_len + active_rows;
        if (n_total <= kIdxTopK) {
            s.step(step_base + 1);
            s.go(active_rows, 256, k_idx_select_paged_m5, s.scores, anc, s.sel, s.nsel,
                 active_rows, committed_len, s.score_cap, kIdxTopK);
            return;
        }
        const int gx = (n_total + 255) / 256;
        if (par_idx && active_rows <= kSubBatch && n_total > 4096) {
            const int teams = active_rows == 1 ? std::min(gx, 64) : std::min(gx, 32);
            s.step(step_base);
            s.go(1, 256, k_idx_zero_m5, s.idx_hist, s.idx_state, active_rows, kIdxTopK);
            s.go(gx, 256, k_idx_score_multi_m5, iqv, wp, pool_IK, cur_IK, pt, anc, s.scores, s.idx_hist,
                 active_rows, committed_len, 512, wps, s.score_cap, kIdxWScale);
            s.step(step_base + 1);
            s.go(active_rows, 256, k_idx_pick_byte_m5, s.idx_hist, s.idx_state, active_rows, 3);
            s.go(active_rows * teams, 256, k_idx_hist_byte_m5, s.scores, s.idx_state, s.idx_hist,
                 active_rows, n_total, s.score_cap, teams, 2);
            s.go(active_rows, 256, k_idx_pick_byte_m5, s.idx_hist, s.idx_state, active_rows, 2);
            s.go(active_rows * teams, 256, k_idx_band_filter_m5, s.scores, s.idx_state, s.sel, s.idx_band_idx, s.idx_band_key,
                 active_rows, n_total, s.score_cap, kIdxTopK, teams);
            s.go(active_rows, 256, k_idx_finish_m5, s.scores, s.idx_state, s.idx_band_idx, s.idx_band_key,
                 s.sel, s.nsel, active_rows, n_total, s.score_cap, kIdxTopK);
            return;
        }
        s.step(step_base);
        if (par_idx && active_rows <= kSubBatch) {
            s.go(gx, 256, k_idx_score_multi_m5, iqv, wp, pool_IK, cur_IK, pt, anc, s.scores, static_cast<u32*>(nullptr),
                 active_rows, committed_len, 512, wps, s.score_cap, kIdxWScale);
        } else {
            s.go(active_rows * gx, 256, k_idx_score_paged_m5, iqv, wp, pool_IK, cur_IK,
                 pt, anc, s.scores, active_rows, committed_len, 512, wps, s.score_cap, gx, kIdxWScale);
        }
        s.step(step_base + 1);
        s.go(active_rows, 256, k_idx_select_paged_m5, s.scores, anc, s.sel, s.nsel,
             active_rows, committed_len, s.score_cap, kIdxTopK);
    }

    int scouting = 1;
    bool scouted = false;
    int64_t scout_seen = 0, scout_lost = 0, scout_many = 0;

    static constexpr float kMostReach = 30.f;
    float word_reach() const {
        return noise_inv_t > 0.f && noise_cut < 0.f ? std::min(kMostReach, -noise_cut / noise_inv_t + 0.05f) : kMostReach;
    }

    void launch_scout_side(Side& s, int active_rows, int logits_mode, int want_k) {
        const int want = logits_mode == 1 ? 64 : std::max(64, want_k);
        const float cut = logits_mode == 1 ? 0.f : word_reach();
        if (active_rows == 1) go_scout<1>(s, s.scout, s.lane_head, s.xa, s.oh, 1, want, cut, s.head_offset, s.d_tk_ids, s.d_tk_vals, nullptr);
        else go_scout<kSubBatch>(s, s.scout, s.lane_head, s.xa, s.oh, active_rows, want, cut, s.head_offset, s.d_tk_ids, s.d_tk_vals, nullptr);
        s.go(1, 256, k_copy_u32_m5, reinterpret_cast<const u32*>(s.d_tk_cnt), reinterpret_cast<u32*>(s.mem.shared_dev(s.h_tk_cnt)), active_rows);
    }

    void launch_head_side(Side& s, int active_rows, int logits_mode, int want_k) {
        if (logits_mode == 1) {
            s.go(active_rows * 4, 256, k_m5_head_argmax4, s.oh, s.head_rows, active_rows, s.head_offset, s.d_arg_ids, s.d_arg_vals);
        } else if (logits_mode == 2) {
            const int hwg = (s.head_rows + 511) / 512;
            s.go(active_rows * hwg, 32, k_m5_head_gmax, s.oh, s.d_gm, s.head_rows, hwg);
            s.go(active_rows, 256, k_scout_bar, s.d_gm, static_cast<const float*>(nullptr), s.d_thr, s.d_tk_cnt, s.d_tally, hwg, want_k, word_reach(), 0.f);
            keep_most(s, s.oh, s.head_rows, hwg, active_rows);
            s.go(active_rows * hwg, 32, k_m5_head_cand, s.oh, s.d_thr, s.d_tk_cnt, s.d_tk_ids, s.d_tk_vals, s.head_rows, hwg, s.head_offset);
            s.go(1, 256, k_copy_u32_m5, reinterpret_cast<const u32*>(s.d_tk_cnt), reinterpret_cast<u32*>(s.mem.shared_dev(s.h_tk_cnt)), active_rows);
        }
    }

    void try_relay() {
        const u32 words = static_cast<u32>(kDim);
        if (!relay.begin(2, 1000000u)) throw std::runtime_error("relay begin failed");
        for (int from = 0; from < 2; ++from) {
            const u32 chunk = static_cast<u32>(from);
            if (!relay.give(from, chunk, 0, reinterpret_cast<const u32*>(sides[static_cast<size_t>(from)]->xa), words) ||
                !relay.take(1 - from, chunk, 0, reinterpret_cast<u32*>(sides[static_cast<size_t>(1 - from)]->xa), words))
                throw std::runtime_error("the first hand-off between hub and twin was not sent");
        }
        if (!relay.verdict().ok) throw std::runtime_error("the first hand-off between hub and twin did not arrive");
    }

    void relay_send(int from, u32 site, const void* src, u32 words) {
        Side& s = *sides[static_cast<size_t>(from)];
        const auto run = [&](int groups, int team, auto* kernel, auto... args) { s.go(groups, team, kernel, args...); };
        if (!relay.give(run, from, static_cast<u32>(from), site, static_cast<const u32*>(src), words)) {
            throw std::runtime_error("relay give failed at site=" + std::to_string(site));
        }
    }

    void relay_recv(int to, u32 site, void* dst, u32 words) {
        Side& s = *sides[static_cast<size_t>(to)];
        const auto run = [&](int groups, int team, auto* kernel, auto... args) { s.go(groups, team, kernel, args...); };
        if (!relay.take(run, to, static_cast<u32>(1 - to), site, static_cast<u32*>(dst), words)) {
            throw std::runtime_error("relay take failed at site=" + std::to_string(site));
        }
    }

    void maybe_capture_tap(int bi, int active_rows) {
        for (int ti = 0; ti < kNumTaps; ++ti) {
            if (bi == kTapLayers[ti]) {
                hub.go(active_rows, 256, k_capture_tap_m5, hub.R, d_taps, ti, active_rows,
                       tap_read[0], tap_read[1], tap_read[2]);
            }
        }
    }

    struct ReadTo {
        float* x;
        const float *norm, *mix;
        float* x2;
        const float *norm2, *mix2;
    };

    ReadTo read_for(int bi) {
        if (bi >= layers) return {hub.xa, hub.out_norm, hub.out_read, nullptr, nullptr, nullptr};
        const BlockWeights& w = hub.layers[static_cast<size_t>(bi)];
        if (kBlockSpecs[static_cast<size_t>(bi)].ffn == Ffn::Moe) return {hub.xa, w.mx_norm, w.mx_read, hub.rx, w.sc_norm, w.sc_read};
        return {hub.xa, w.mx_norm, w.mx_read, nullptr, nullptr, nullptr};
    }

    void write_then_read(const float* u, const float* u2, const float* add, const float* keep, const ReadTo& r, int rows) {
        const bool two = r.x2 != nullptr;
        const float* const mix2 = two ? r.mix2 : r.mix;
        hub.go(rows, 256, k_turn_m5, hub.R, u, u2 ? u2 : u, r.x, r.norm, two ? r.x2 : r.x, two ? r.norm2 : r.norm,
               add[0], add[1], add[2], keep[0], keep[1], keep[2], r.mix[0], r.mix[1], r.mix[2], mix2[0], mix2[1], mix2[2],
               rows, u2 ? 1 : 0, two ? 1 : 0, kNormEps);
    }

    int guessing = env_int("FORGE_M5_GUESS", 1), guess_at = 16;
    int guessed_block(int bi) const {
        int n = bi + 1;
        while (n < layers && kBlockSpecs[static_cast<size_t>(n)].ffn == Ffn::None) ++n;
        return n < layers && kBlockSpecs[static_cast<size_t>(n)].ffn == Ffn::Moe ? n : -1;
    }
    void launch_guess(const BlockWeights& w, u32 tag, int rows) {
        const Side::After read = hub.here();
        const Side::Guess& g = hub.guess[tag & 1u];
        hub.step(guess_at);
        lanes(hub, w.route, g.x, g.scores, kDim, kExperts, rows, 0, g.lat, kExperts, kLatent);
        hub.go(rows, 32, k_route<kExperts, kTopK, 1, kBatchMax, Score::Sigmoid>, g.scores, hub.one_xs, w.router_bias, g.pick, g.weight);
        hub.go(1, 256, k_pack_and_stage_moe_in_m5, g.pick, reinterpret_cast<const u32*>(g.weight), reinterpret_cast<const u32*>(g.lat),
               g.wire, g.d_pick, g.wire + 2 * kSubBatch * kTopK, g.wire, hub.d_guess_flag, rows * kTopK, 0, tag);
        hub.from(read);
    }

    bool noted = false;
    bool active = true;
    void spread_out(const BlockWeights& w, float* y, int cols, int rows) {
        const ColumnMat& c = w.ffn_columns;
        if (!active || !c.w || !hub.whole.on) return lanes(hub, w.ffn_out, hub.hid, y, cols, kDim, rows);
        hub.go(column_teams(kDim), 256, hub.whole.rows == 1 ? k_active_columns<1> : k_active_columns<kSubBatch>, c.w, hub.hid, y, kDim, cols, cols, kDim, rows);
    }
    bool booked(int rows) const { return whole_on && whole_ready && rows <= kSubBatch && !launch_times.on; }

    void run_pass(int committed_len, int active_rows, bool commit_direct, bool need_logits,
                  int logits_mode, int want_k, u32 moe_base, const std::function<void()>& open) {
        hub.mem.here();
        const bool book = booked(active_rows);
        for (Side* s : sides) {
            s->block = 0;
            if (book) s->begin_program(active_rows);
            s->step(0);
        }
        Side::After kept;
        if (book) {
            if (keys_owed) {
                keys_sent = true;
                keep_keys();
                kept = hub.here();
                hub.from({});
            }
            turn_experts(active_rows);
        }
        hub.go(active_rows, 256, k_rinit_m5, hub.R, hub.d_emb, kDim, active_rows);
        const int unused = active_rows > 1 ? (kSubBatch - active_rows % kSubBatch) % kSubBatch * kTopK : 0;
        if (unused) {
            for (Side* s : sides) {
                s->go(1, 32, k_zero_f32_m5, reinterpret_cast<float*>(s->pick + active_rows * kTopK), unused);
                s->go(1, 32, k_zero_f32_m5, s->weight + active_rows * kTopK, unused);
            }
        }

        u32 cur_tag = moe_base;
        bool ahead = false;
        Side::After twin_gdp = twin.here(), twin_moe = twin.here();
        for (int bi = 0; bi < layers; ++bi) {
            if (!book && bi == open_after) open();
            if (book && bi && bi == early && (!step_times.path || step_times.off)) {
                open();
                ahead = true;
                for (Side* s : sides) s->turn_page();
                send_all();
                twin_gdp.clear();
                twin_moe.clear();
                kept.clear();
            }
            if (!book && bi >= open_after && (bi - open_after) % send_every == 0) send_all();
            for (Side* s : sides) s->block = bi + 1;
            const BlockSpec& spec = kBlockSpecs[static_cast<size_t>(bi)];
            BlockWeights& hw = hub.layers[static_cast<size_t>(bi)];
            BlockWeights& tw = twin.layers[static_cast<size_t>(bi)];
            const bool is_moe = spec.ffn == Ffn::Moe;
            const u32 site_base = static_cast<u32>(bi) * kWireSitesPerBlock;

            hub.step(0);
            if (bi == 0) hub.go(active_rows, 256, k_read_m5, hub.R, hub.xa, hw.mx_norm,
                   is_moe ? hub.rx : hub.xa, is_moe ? hw.sc_norm : hw.mx_norm,
                   hw.mx_read[0], hw.mx_read[1], hw.mx_read[2],
                   hw.sc_read[0], hw.sc_read[1], hw.sc_read[2],
                   kDim, active_rows, is_moe ? 1 : 0, kNormEps);

            const Side::After top = hub.here();
            Side::After sent, routed, cooked;
            if (spec.mixer == Mixer::Gdp) {
                twin.from(twin_gdp);
                twin.step(0);
                relay_send(0, site_base + kWireSiteXa, hub.xa, static_cast<u32>(active_rows * kDim));
                relay_recv(1, site_base + kWireSiteXa, twin.xa, static_cast<u32>(active_rows * kDim));
                twin.step(2);
                launch_gdp_side(twin, tw, active_rows, commit_direct, chain_rows);
                relay_send(1, site_base + kWireSiteGdpO, twin.o_gdp, static_cast<u32>(active_rows * twin.gdp_nh * kGdpVDim));
                twin_gdp = twin.here();
                sent = hub.here();
            }

            const u32 tag = is_moe ? ++cur_tag : cur_tag;
            const int n_pick = active_rows * kTopK;
            const int n_lat = active_rows * kLatent;
            if (is_moe) {
                hub.from(top);
                hub.step(1);
                if (hub.light) lanes(hub, hw.route, hub.rx, hub.gdv, kDim, kExperts, active_rows, 0, hub.lat, kExperts, kLatent);
                else hub.go(((kExperts + 3) / 4) + ((kLatent + 3) / 4), 128, k_gemv_bf16_dual_m5,
                       hw.router_gate, hw.exp_down, hub.rx, hub.gdv, hub.lat,
                       kExperts, kLatent, kDim, active_rows, kDim, kExperts, 0, kLatent, 0);
                hub.step(4);
                hub.nudge(6, 7);
                hub.go(active_rows, 32, k_route<kExperts, kTopK, 1, kBatchMax, Score::Sigmoid>, hub.gdv, hub.one_xs, hw.router_bias, hub.pick, hub.weight);

                const int n_wire = 2 * n_pick + n_lat;
                const Side::After chosen = hub.here();
                hub.step(5);
                hub.go(1, 256, k_pack_and_stage_moe_in_m5, hub.pick,
                       reinterpret_cast<const u32*>(hub.weight), reinterpret_cast<const u32*>(hub.lat),
                       hub.moe_wire, hub.d_pick_host, reinterpret_cast<u32*>(hub.d_weight_host),
                       reinterpret_cast<u32*>(hub.d_lat_host), hub.d_route_flag,
                       n_pick, n_lat, tag);
                hub.step(6);
                relay_send(0, site_base + kWireSiteMoeIn, hub.moe_wire, static_cast<u32>(n_wire));
                routed = hub.here();
                twin.from(twin_moe);
                twin.step(4);
                relay_recv(1, site_base + kWireSiteMoeIn, twin.moe_wire, static_cast<u32>(n_wire));
                twin.go((n_wire + 255) / 256, 256, k_unpack_moe_in_m5, twin.moe_wire, twin.pick,
                        reinterpret_cast<u32*>(twin.weight), reinterpret_cast<u32*>(twin.lat), n_pick, n_lat);
                hub.from(chosen);
                launch_experts(hub, hw, active_rows);
                cooked = hub.here();
                launch_experts(twin, tw, active_rows);
                relay_send(1, site_base + kWireSiteMoeOut, twin.moe_out, static_cast<u32>(n_lat));
                twin_moe = twin.here();
                if (sides.size() == 3) {
                    third.step(0);
                    third.go(1, 32, k_wait_part_m5, third.route_flag, tag, kWaitHostTicks, third.d_wait_status);
                    third.go((n_lat + 255) / 256, 256, k_take_route_m5, third.route_pick, reinterpret_cast<const u32*>(third.route_weight),
                             reinterpret_cast<const u32*>(third.route_lat), third.pick, reinterpret_cast<u32*>(third.weight),
                             reinterpret_cast<u32*>(third.lat), n_pick, n_lat);
                    launch_experts(third, third.layers[static_cast<size_t>(bi)], active_rows);
                    third.go((n_lat + 255) / 256, 256, k_copy_u32_m5, reinterpret_cast<const u32*>(third.moe_out),
                             reinterpret_cast<u32*>(third.d_part), n_lat);
                    third.go(1, 32, k_set_flag_m5, third.d_part_flag, tag);
                }
            }

            if (spec.mixer == Mixer::Gdp) {
                hub.from(top);
                hub.step(2);
                launch_gdp_side(hub, hw, active_rows, commit_direct, chain_rows);
                const Side::After own = hub.here();
                const u32 o_words = static_cast<u32>(active_rows * twin.gdp_nh * kGdpVDim);
                hub.from(top);
                hub.step(10);
                relay_recv(0, site_base + kWireSiteGdpO, active_rows == 1 ? hub.o_gdp + hub.gdp_nh * kGdpVDim : hub.o_twin_rx, o_words);
                if (active_rows > 1) hub.go(active_rows, 256, k_splice_gdp_m5,
                       reinterpret_cast<const u32*>(hub.o_twin_rx), reinterpret_cast<u32*>(hub.o_gdp),
                       twin.gdp_nh * kGdpVDim, kGdpHeads * kGdpVDim, hub.gdp_nh * kGdpVDim, active_rows);
                hub.also(own);
                hub.step(12);
                if (hub.light) lanes(hub, hw.gdp_out, hub.o_gdp, hub.u, kGdpHeads * kGdpVDim, kDim, active_rows);
                else hub.go((kDim + 3) / 4, 128, k_gemv_bf16_m5, hw.gdp_wo, hub.o_gdp, hub.u, kDim, kGdpHeads * kGdpVDim, active_rows, kGdpHeads * kGdpVDim, kDim, 0);
            } else {
                const u32* pt = hub.d_page_tables[static_cast<size_t>(hw.global_idx)];
                hub.from(top);
                hub.step(2);
                if (hub.light) lanes(hub, hw.qkv, hub.xa, hub.q, kDim, 4096, active_rows, 0, hub.kv, 4096, 512);
                else hub.go((4096 + 256 + 256) / 4, 128, k_gemv_fp8_qkv_m5,
                       hw.aq, hw.aq_s, hw.ak, hw.ak_s, hw.av, hw.av_s,
                       hub.xa, hub.q, hub.kv, 4096, 256, kDim, active_rows, kDim);
                const Side::After asked = hub.here();
                hub.from(top);
                hub.go(active_rows, 256, k_ln_m5, hub.xa, hub.iqin, hw.iqn_w, hw.iqn_b, kDim, active_rows, kDim, kDim, kIdxEps);
                hub.step(3);
                if (hub.light) lanes(hub, hw.idx_q, hub.iqin, hub.iqv, kDim, 512, active_rows);
                else hub.go(512 / 4, 128, k_gemv_fp8_m5, hw.iq, hw.iq_s, hub.iqin, hub.iqv, 512, kDim, active_rows, kDim, 512, 0, 0, 0.f);
                const Side::After sought = hub.here();
                hub.from(top);
                hub.step(2);
                hub.go((128 / 4) + 1, 128, k_gemv_bf16_dual_m5,
                       hw.ik, hw.iwproj, hub.xa, hub.ikwv, hub.ikwv,
                       128, 4, kDim, active_rows, kDim, 132, 0, 132, 128);
                hub.step(3);
                hub.go(active_rows, 256, k_ln_m5, hub.ikwv, hub.iknv, hw.ikn_w, hw.ikn_b, 128, active_rows, 132, 128, kIdxEps);
                hub.also(asked);
                hub.also(kept);
                kept.clear();
                hub.step(8);
                hub.go(active_rows, 256, k_kvstore_paged_m5, hub.kv, hub.iknv, hw.cur_K, hw.cur_V, hw.cur_IK,
                       hw.pool_K, hw.pool_V, hw.pool_IK, hub.d_write_global, active_rows, 512, 128, kHeadDim, kIdxDim);
                hub.also(sought);
                launch_dsa_index(hub, hub.iqv, hub.ikwv + 128, hw.pool_IK, hw.cur_IK,
                                 pt, hub.d_anc, active_rows, committed_len, 132, 10);
                hub.step(12);
                hub.go(active_rows * kAttnHeads, 256, k_attn_paged_m5, hub.q, hw.pool_K, hw.pool_V, hw.cur_K, hw.cur_V,
                       pt, hub.sel, hub.nsel, hub.ao, active_rows, committed_len, 4096, 4096, kIdxTopK, kAttnHeads, kAttnScale);
                hub.step(13);
                if (hub.light) lanes(hub, hw.att_out, hub.ao, hub.u, 4096, kDim, active_rows);
                else hub.go(kDim / 4, 128, k_gemv_fp8_m5, hw.ao, hw.ao_s, hub.ao, hub.u, kDim, 4096, active_rows, 4096, kDim, 0, 0, 0.f);
            }

            const bool ends = bi + 1 == layers && !(hub.out_norm && (mtp || (need_logits && hub.head && twin.head)));
            const auto leave = [&](const float* u, const float* u2, const float* add, const float* keep) {
                hub.also(sent);
                hub.also(routed);
                hub.step(22);
                hub.nudge(1, 0);
                if (ends) hub.go(active_rows, 256, k_write_m5, hub.R, u, u2 ? u2 : u, add[0], add[1], add[2], keep[0], keep[1], keep[2], kDim, active_rows, u2 ? 1 : 0);
                else write_then_read(u, u2, add, keep, read_for(bi + 1), active_rows);
                maybe_capture_tap(bi, active_rows);
            };
            if (spec.ffn == Ffn::None) {
                leave(hub.u, nullptr, hw.mx_write, hw.mx_retain);
                continue;
            }
            hub.step(14);
            const int named = book && guessing && hub.light ? guessed_block(bi) : -1;
            ReadTo read{hub.xf, hw.ff_norm, hw.ff_read, nullptr, nullptr, nullptr};
            if (named >= 0) {
                const BlockWeights& w = hub.layers[static_cast<size_t>(named)];
                read.x2 = hub.guess[(cur_tag + 1u) & 1u].x;
                read.norm2 = w.sc_norm;
                read.mix2 = w.sc_read;
            }
            write_then_read(hub.u, nullptr, hw.mx_write, hw.mx_retain, read, active_rows);
            if (named >= 0) launch_guess(hub.layers[static_cast<size_t>(named)], cur_tag + 1u, active_rows);
            if (spec.ffn == Ffn::Dense) {
                hub.step(15);
                if (hub.light) lanes(hub, hw.ffn_in, hub.xf, hub.hid, kDim, kFfnHidden, active_rows, 1);
                else hub.go((kFfnHidden + 3) / 4, 128, k_gemv_fp8_m5, hw.d1, hw.d1_s, hub.xf, hub.hid, kFfnHidden, kDim, active_rows, kDim, kFfnHidden, 0, 1, kRelu2Clamp);
                hub.step(17);
                if (hub.light) spread_out(hw, hub.f1, kFfnHidden, active_rows);
                else hub.go((kDim + 3) / 4, 128, k_gemv_fp8_m5, hw.d2, hw.d2_s, hub.hid, hub.f1, kDim, kFfnHidden, active_rows, kFfnHidden, kDim, 0, 0, 0.f);
                leave(hub.f1, nullptr, hw.ff_write, hw.ff_retain);
            } else {
                hub.step(15);
                if (hub.light) lanes(hub, hw.ffn_in, hub.xf, hub.hid, kDim, kExpHidden, active_rows, 1);
                else hub.go((kExpHidden + 3) / 4, 128, k_gemv_fp8_m5, hw.sw1, hw.sw1_s, hub.xf, hub.hid, kExpHidden, kDim, active_rows, kDim, kExpHidden, 0, 1, kRelu2Clamp);
                hub.step(17);
                if (hub.light) spread_out(hw, hub.sh, kExpHidden, active_rows);
                else hub.go((kDim + 3) / 4, 128, k_gemv_fp8_m5, hw.sw2, hw.sw2_s, hub.hid, hub.sh, kDim, kExpHidden, active_rows, kExpHidden, kDim, 0, 0, 0.f);
                const Side::After fed = hub.here();
                hub.from(top);
                hub.step(18);
                relay_recv(0, site_base + kWireSiteMoeOut, hub.twin_moe_rx, static_cast<u32>(n_lat));
                for (const u32 i : hub.whole.book.after) cooked.push_back(i);
                hub.from(top);
                hub.go(1, 32, k_wait_part_m5, hub.d_cold_flag, tag, kWaitHostTicks, hub.d_wait_status);
                const bool three = sides.size() == 3;
                if (three) hub.go(1, 32, k_wait_part_m5, hub.d_part_flag, tag, kWaitHostTicks, hub.d_wait_status);
                hub.also(cooked);
                hub.step(19);
                hub.go(active_rows, 256, k_meet_parts_m5, hub.moe_out, hub.twin_moe_rx, three ? hub.d_part : hub.moe_out, hub.cpu_moe_rx, hw.exp_upnorm, hub.pn,
                       active_rows, three ? 1 : 0, kRoutedScale, kNormEps);
                hub.step(21);
                if (hub.light) lanes(hub, hw.up, hub.pn, hub.f1, kLatent, kDim, active_rows);
                else hub.go((kDim + 3) / 4, 128, k_gemv_bf16_m5, hw.exp_up, hub.pn, hub.f1, kDim, kLatent, active_rows, kLatent, kDim, 0);
                hub.also(fed);
                leave(hub.f1, hub.sh, hw.ff_write, hw.ff_retain);
            }
        }

        for (Side* s : sides) s->block = layers + 1;
        hub.step(0);
        twin.from(twin_gdp);
        twin.also(twin_moe);
        twin.step(0);
        const bool heads = need_logits && hub.head && twin.head;
        if (heads) {
            relay_send(0, kWireSiteHead, hub.xa, static_cast<u32>(active_rows * kDim));
            relay_recv(1, kWireSiteHead, twin.xa, static_cast<u32>(active_rows * kDim));
            scouted = book && scouting && logits_mode && hub.scout.codes && twin.scout.codes;
            for (Side* s : {&hub, &twin}) {
                if (scouted) launch_scout_side(*s, active_rows, logits_mode, want_k);
                if (scouted && scouting < 2) continue;
                if (s->light) lanes(*s, s->lane_head, s->xa, s->oh, kDim, s->head_rows, active_rows);
                else s->go((s->head_rows + 3) / 4, 128, k_gemv_bf16_m5, s->head, s->xa, s->oh, s->head_rows, kDim, active_rows, kDim, s->head_rows, 0);
                launch_head_side(*s, active_rows, scouted ? 1 : logits_mode, want_k);
            }
        }
        if (book) {
            for (int c = 0; c < 2; ++c) sides[static_cast<size_t>(c)]->go(1, 256, k_copy_u32_m5, relay.ledger(c), sides[static_cast<size_t>(c)]->d_note, 4);
            if (!ahead) open();
            pace_step[4] = now_seconds();
            for (Side* s : sides) s->end_program();
            pace_step[4] = (now_seconds() - pace_step[4]) * 1000.0;
        } else if (layers <= open_after) {
            open();
        }
        if (commit_direct) state_at = -1;
        noted = book;
    }

    void send_all() {
        for (Side* s : sides) {
            s->mem.here();
            (void)hipStreamQuery(s->run.stream);
        }
    }
    int open_after = std::max(1, env_int("FORGE_M5_OPEN", 1)), send_every = std::max(1, env_int("FORGE_M5_SEND", 2)), across = env_int("FORGE_M5_ACROSS", 1), first_part = 66, down_first = 0, down_late = 16, early = 0;
    bool whole_on = env_int("FORGE_M5_WHOLE", 1) != 0, whole_ready = false;
    bool par_idx = env_int("FORGE_M5_PAR_IDX", 1) != 0;
    bool t1_surv = env_int("FORGE_M5_T1_SURV", 1) != 0;
    bool drafts_keep_most = env_int("FORGE_M5_DRAFT_TALLY", 0) != 0;
    float draft_lean = env_float("FORGE_M5_LEAN", 1.43f);
    float cold_per_row_ema = 0.f;
    bool tune(std::string_view name, int v) {
        if (name == "open") open_after = std::max(1, v);
        else if (name == "send") send_every = std::max(1, v);
        else if (name == "hold") hold_ms = std::clamp(v, 0, 10000);
        else if (name == "across") across = v != 0;
        else if (name == "guess") guessing = std::clamp(v, 0, 2);
        else if (name == "guess_at") guess_at = std::clamp(v, 14, 22);
        else if (name == "whole") whole_on = v != 0;
        else if (name == "paridx") par_idx = v != 0;
        else if (name == "t1surv") t1_surv = v != 0;
        else if (name == "lean") draft_lean = std::clamp(static_cast<float>(v) * 0.01f, 0.25f, 4.0f);
        else if (name == "t1bar0" || name == "t1bar1" || name == "t1bar2") t1_bars[name[5] - '0'] = std::clamp(static_cast<float>(v) * 0.01f, 0.f, 0.99f);
        else if (name == "scout") scouting = std::clamp(v, 0, 2);
        else if (name == "active") active = v != 0;
        else if (name == "early") early = std::clamp(v, 0, layers - 1);
        else if (name == "part") first_part = std::clamp(v, 0, 100);
        else if (name == "down") down_first = std::clamp(v, 0, 100);
        else if (name == "late") down_late = std::clamp(v, 16, 18);
        else if (name == "eager") for (Side* s : sides) s->whole.eager = std::clamp(v, 0, 100);
        else if (name == "awake") for (Side* s : sides) s->whole.awake = v != 0;
        else if (name == "bars") lab_bars = v != 0;
        else if (name == "bar0" || name == "bar1" || name == "bar2") draft_bars[name[3] - '0'] = static_cast<float>(v) * 0.01f;
        else if (name == "moves" && moves) moves->pace(v);
        else if (name == "burst" && moves) moves->burst(v);
        else if (name == "margin" && moves) moves->margin(static_cast<double>(v) * 0.01);
        else if (name == "tally") drafts_keep_most = v != 0;
        else if (name == "calm") calm = std::clamp(v, 0, 2);
        else if (name == "gain" && moves) moves->gain(static_cast<float>(v) * 0.001f);
        else if (name == "prefill_pump" && moves) moves->prefill_pump(v != 0);
        else if (name == "prefill_half" && moves) moves->prefill_half(static_cast<double>(v));
        else if (name == "rec_weight" && moves) moves->recency_weight(static_cast<float>(v) * 0.01f);
        else if (name == "trades" && moves) moves->trades(v);
        else if ((name == "share1" || name == "share2" || name == "share3") && moves && name[5] - '0' <= static_cast<int>(sides.size())) moves->share(name[5] - '0', static_cast<float>(v) * 0.01f);
        else if (name == "cold_cut") cold_cut = std::clamp(static_cast<float>(v) * 0.01f, 0.f, 1.f);
        else if (name == "marks") step_times.off = v == 0;
        else return false;
        return true;
    }

    void write_batch_inputs(const ForgeHipBatch& batch) {
        const double te0 = now_seconds();
        last_batch_tokens.assign(batch.row_tokens, batch.row_tokens + batch.active_rows);
        for (int r = 0; r < batch.active_rows; ++r) {
            embed.embed_row(batch.row_tokens[r], hub.h_emb + static_cast<size_t>(r) * static_cast<size_t>(kDim));
        }
        if (batch.active_rows < last_emb_rows) {
            std::memset(hub.h_emb + static_cast<size_t>(batch.active_rows) * static_cast<size_t>(kDim), 0,
                        static_cast<size_t>(kBatchMax - batch.active_rows) * static_cast<size_t>(kDim) * sizeof(float));
        }
        last_emb_rows = batch.active_rows;

        int pos[kBatchMax] = {};
        u32 anc[kBatchMax] = {};
        int wl[kBatchMax] = {};
        int wg[kBatchMax] = {};
        for (int r = 0; r < kBatchMax; ++r) {
            if (r < batch.active_rows) {
                pos[r] = batch.row_pos[r];
                anc[r] = batch.anc[r];
                wl[r] = (batch.commit_direct && batch.write_slots_local) ? batch.write_slots_local[r] : -1;
                wg[r] = batch.commit_direct ? pos[r] : -1;
            } else {
                wl[r] = -1;
                wg[r] = -1;
            }
        }
        for (Side* s : sides) {
            std::memcpy(s->h_meta, pos, sizeof(pos));
            std::memcpy(s->h_meta + 16, anc, sizeof(anc));
            std::memcpy(s->h_meta + 32, wl, sizeof(wl));
            std::memcpy(s->h_meta + 48, wg, sizeof(wg));
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        stats.embed_ms += (now_seconds() - te0) * 1000.0;
    }

    std::array<int, 3> write_expert_patches(std::span<const forge::ExpertMoves::Patch> fresh) {
        std::array<int, 3> many{};
        for (size_t i = 0; i < sides.size(); ++i) {
            Side& s = *sides[i];
            int& n = many[i];
            for (const auto& p : fresh) {
                if (p.card != static_cast<int>(i) + 1) continue;
                s.h_patch[n * 3] = static_cast<u32>(p.key);
                s.h_patch[n * 3 + 1] = p.seat[0];
                s.h_patch[n * 3 + 2] = p.seat[1];
                ++n;
            }
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        return many;
    }
    void launch_expert_patches(const std::array<int, 3>& many) {
        for (size_t i = 0; i < sides.size(); ++i)
            if (const int n = many[i]) sides[i]->go((n + 31) / 32, 32, k_patch_table_m5, sides[i]->d_patch, sides[i]->where_all, n);
    }
    void apply_expert_patches(std::span<const forge::ExpertMoves::Patch> fresh) { launch_expert_patches(write_expert_patches(fresh)); }

    void turn_experts(int rows) {
        if (!moves) return;
        if (hub.whole.stow) return launch_expert_patches(ahead.patched);
        apply_expert_patches(moves->turn(rows));
    }

    struct Ahead {
        static constexpr double kFresh = 0.4;
        bool on = false, wanted = false, draft_up = false, gates_up = false, pass_up = false, scouted = false;
        int lead = std::max(1, env_int("FORGE_M5_AHEAD_BLOCKS", 12));
        double draft_since = 0;
        int depth = 0, mode = 0, want = 0, rows = 1;
        int draft_base = 0, draft_ways = 0, draft_depth = 0;
        u64 seed = 0;
        float inv_t = 0.f, cut = 0.f;
        std::array<float, 3> bars{};
        int base = 0, pass_mode = 0, pass_want = 0, state = -1;
        float pass_inv_t = 0.f, pass_cut = 0.f;
        u32 moe_base = 0;
        std::array<bool, Program::Stow::kWays> built{};
        std::array<int, 3> patched{};
        int64_t drafts = 0, passes = 0, dropped = 0;
    } ahead;

    void stand_down() {
        if (!ahead.draft_up && !ahead.gates_up) return;
        ++ahead.dropped;
        const bool draft = std::exchange(ahead.draft_up, false), gates = std::exchange(ahead.gates_up, false), pass = std::exchange(ahead.pass_up, false);
        if (draft) {
            hub.whole.draft.ways[0] = {};
            Side::let_go(hub.whole.draft, 0);
        }
        if (gates)
            for (Side* s : sides) {
                s->whole.pass.ways[0] = {};
                Side::let_go(s->whole.pass, 0);
            }
        for (Side* s : sides) {
            s->mem.here();
            check_hip(hipStreamSynchronize(s->run.stream), "a pass not wanted");
            s->run.status = hipSuccess;
        }
        if (!pass) return;
        launch_expert_patches(ahead.patched);
        for (Side* s : sides) {
            check_hip(s->run.status, "experts that moved");
            s->mem.here();
            check_hip(hipStreamSynchronize(s->run.stream), "experts that moved");
        }
    }

    bool drafts_by_odds() const { return noise_inv_t > 0.f && t1_surv && whole_on && whole_ready && mtp && mtp->light && mtp->scout.codes && scouting && !launch_times.on; }
    std::array<float, 3> bars_now(bool by_odds) const {
        std::array<float, 3> to{};
        const float scale = by_odds && cold_per_row_ema > 35.f ? std::clamp(1.0f + (cold_per_row_ema - 35.f) * 0.006f, 1.0f, 1.55f) : 1.0f;
        for (size_t i = 0; i < to.size(); ++i) to[i] = by_odds ? std::min(0.95f, t1_bars[i] * scale) : draft_bars[i];
        return to;
    }

    int tending = 0;
    void tend_draft(int committed_len, int rows, u32 moe_base) {
        if (tending == 0) {
            tending = 3;
            if (!ahead.on || !ahead.wanted || !noted || ahead.draft_up || ahead.depth < 1 || !mtp || !mtp->light || rows > kSubBatch) return;
            if (committed_len + rows + ahead.depth + 1 >= mtp->pool_rows) return;
            Mtp& d = *mtp;
            ahead.draft_base = committed_len;
            ahead.draft_ways = rows;
            ahead.draft_depth = ahead.depth;
            ahead.seed = noise_seed;
            ahead.inv_t = noise_inv_t;
            ahead.cut = noise_cut;
            ahead.bars = bars_now(drafts_by_odds());
            ++d.serial;
            hub.mem.here();
            for (int n = 1; n <= rows; ++n)
                hub.put_by(hub.whole.draft, n, [&] {
                    hub.begin_program(n);
                    for (int k = 0; k < ahead.depth; ++k)
                        launch_mtp_step(k ? 1 : n, 0, k ? committed_len + n + k - 1 : committed_len, k, ahead.depth,
                                        Draw{ahead.seed, ahead.inv_t, ahead.cut, ahead.bars[static_cast<size_t>(std::min(k, 2))], k + 1 == ahead.depth});
                    hub.end_program();
                });
            tending = 1;
        }
        if (tending != 1) return;
        if (static_cast<int32_t>(*static_cast<volatile u32*>(hub.h_route_flag) - (moe_base + static_cast<u32>(std::max(1, moe_blocks - ahead.lead)))) < 0) return;
        tending = 2;
        hub.raise(hub.whole.draft);
        ahead.draft_since = now_seconds();
        ahead.draft_up = true;
        for (Side* s : sides) s->whole.pass.round = ++s->whole.round;
        ahead.gates_up = true;
        for (Side* s : sides) {
            s->raise(s->whole.pass);
            (void)hipStreamQuery(s->run.stream);
        }
    }

    struct Unread;
    bool draft_fits(const Unread& u, int base, int depth) {
        bool fits = ahead.draft_up && now_seconds() - ahead.draft_since < Ahead::kFresh && u.n >= 1 && u.n <= ahead.draft_ways && u.pos == ahead.draft_base && u.pos + u.n == base &&
                    depth == ahead.draft_depth && ahead.seed == noise_seed && ahead.inv_t == noise_inv_t && ahead.cut == noise_cut;
        for (int i = 0; fits && i < u.n; ++i) fits = u.rows[i] == i;
        return fits;
    }

    void build_way(int rows) {
        const int had_keys = keys_owed, had_state = state_at, had_stage = stage_from;
        const bool had_sent = keys_sent, had_chain = chain_rows, had_noted = noted, had_scouted = scouted;
        stage_from = state_at >= 0 && state_at < rows ? kSubBatch : 0;
        chain_rows = true;
        for (Side* s : sides) {
            s->whole.stow = &s->whole.pass;
            s->whole.way = rows;
            s->whole.pass.ways[static_cast<size_t>(rows)] = {};
        }
        const auto back = [&] {
            for (Side* s : sides) {
                s->whole.stow = nullptr;
                s->whole.on = false;
                s->whole.book.clear();
            }
            ahead.scouted = scouted;
            keys_owed = had_keys;
            state_at = had_state;
            stage_from = had_stage;
            keys_sent = had_sent;
            chain_rows = had_chain;
            noted = had_noted;
            scouted = had_scouted;
        };
        try {
            run_pass(ahead.base, rows, rows == 1 && ahead.base % kPage != 0, true, ahead.pass_mode, ahead.pass_want, ahead.moe_base, [] {});
        } catch (...) {
            back();
            throw;
        }
        back();
        ahead.built[static_cast<size_t>(rows)] = true;
    }

    template <class Done> void raise_pass(int base, Done&& done) {
        if (!ahead.gates_up || ahead.pass_up || ahead.mode == 0 || early || gdp_state_len != base || state_dirty || !booked(kSubBatch) || !hub.head || !twin.head || state_at >= 2 * kSubBatch) return;
        if (placed && !placed->settled()) return;
        for (Side* s : sides) s->clear_status();
        if (!relay.begin_behind(2, 1000000u, 4000000u)) return;
        ahead.base = base;
        ahead.pass_mode = ahead.mode;
        ahead.pass_want = ahead.want;
        ahead.pass_inv_t = noise_inv_t;
        ahead.pass_cut = noise_cut;
        ahead.state = state_at;
        ahead.moe_base = moe_tag;
        moe_tag += static_cast<u32>(moe_blocks);
        ahead.patched = moves ? write_expert_patches(moves->turn(ahead.rows)) : std::array<int, 3>{};
        ahead.built = {};
        ahead.pass_up = true;
        for (int rows = 1; rows <= kSubBatch && !done(); ++rows) build_way(rows);
    }

    bool pass_fits(const ForgeHipBatch& b, int mode, int want, const float* taps) {
        bool fits = ahead.pass_up && now_seconds() - ahead.draft_since < Ahead::kFresh && !taps && b.need_logits && mode == ahead.pass_mode && want == ahead.pass_want &&
                    b.active_rows <= kSubBatch && b.committed_len == ahead.base && gdp_state_len == ahead.base && !state_dirty && unread.n == 0 && state_at == ahead.state &&
                    ahead.pass_inv_t == noise_inv_t && ahead.pass_cut == noise_cut && (b.commit_direct != 0) == (b.active_rows == 1 && ahead.base % kPage != 0);
        for (int r = 0; fits && r < b.active_rows; ++r) fits = b.row_pos[r] == ahead.base + r && b.anc[r] == (2u << r) - 1u;
        return fits;
    }

    void light_pass(const ForgeHipBatch& batch) {
        const int rows = batch.active_rows;
        if (!ahead.built[static_cast<size_t>(rows)]) build_way(rows);
        write_batch_inputs(batch);
        stage_from = state_at >= 0 && state_at < rows ? kSubBatch : 0;
        chain_rows = true;
        noted = true;
        scouted = ahead.scouted;
        if (keys_owed) keys_sent = true;
        keys_owed = 0;
        if (batch.commit_direct) {
            state_dirty = true;
            state_at = -1;
        }
        ahead.pass_up = ahead.gates_up = false;
        ++ahead.passes;
        for (Side* s : sides) {
            s->run.status = hipSuccess;
            s->awaited = s->whole.pass.round;
        }
        start_cpu_worker(rows, ahead.moe_base);
        for (Side* s : sides) Side::let_go(s->whole.pass, rows);
    }

    void flush_expert_patches() {
        if (!moves) return;
        apply_expert_patches(moves->flush());
    }

    double pace_step[5] = {};
    struct LanePace {
        double wait = 0, run = 0, worst_wait = 0, worst_run = 0;
        int wait_at = -1, run_at = -1;
        uint64_t cold = 0, pairs = 0, both = 0, named = 0, hit = 0, warmed = 0;
        int on[4] = {};
    } pace;
    const char* const uses_path = std::getenv("FORGE_M5_USES");
    std::vector<u64> uses = std::vector<u64>(static_cast<size_t>(kMoeBlocks) * kExperts, 0u);
    static void print_times() {
        if (!launch_times.on) return;
        struct Name {
            const void* at;
            const char* text;
        };
#define FORGE_M5_NAME(k) Name{reinterpret_cast<const void*>(&k), #k}
        const Name names[] = {
            FORGE_M5_NAME(k_gemv_bf16_m5), FORGE_M5_NAME(k_gemv_bf16_dual_m5), FORGE_M5_NAME(k_gemv_fp8_m5), FORGE_M5_NAME(k_gemv_fp8_qkv_m5),
            FORGE_M5_NAME(k_read_m5), FORGE_M5_NAME(k_write_m5), FORGE_M5_NAME(k_turn_m5), FORGE_M5_NAME(k_rms_m5), FORGE_M5_NAME(k_ln_m5), FORGE_M5_NAME(k_gdp_commit_last_m5),
            FORGE_M5_NAME(k_gdp_load_parent_m5), FORGE_M5_NAME(k_quant_flat_m5), FORGE_M5_NAME(k_plane_mid_m5), FORGE_M5_NAME(k_attn_paged_m5),
            FORGE_M5_NAME(k_plane_mid_256_m5), FORGE_M5_NAME(k_save_gdp_ckpt_all_m5), FORGE_M5_NAME(k_load_gdp_ckpt_all_m5),
            FORGE_M5_NAME(k_idx_score_paged_m5), FORGE_M5_NAME(k_idx_select_paged_m5), FORGE_M5_NAME(k_idx_zero_m5), FORGE_M5_NAME(k_idx_score_multi_m5),
            FORGE_M5_NAME(k_idx_pick_byte_m5), FORGE_M5_NAME(k_idx_hist_byte_m5), FORGE_M5_NAME(k_idx_band_filter_m5), FORGE_M5_NAME(k_idx_finish_m5),
            FORGE_M5_NAME(k_kvstore_paged_m5), FORGE_M5_NAME(k_wait_part_m5), FORGE_M5_NAME(k_ring_table_m5),
            FORGE_M5_NAME(k_set_flag_m5), FORGE_M5_NAME(k_meet_parts_m5), FORGE_M5_NAME(k_pack_and_stage_moe_in_m5), FORGE_M5_NAME(k_unpack_moe_in_m5),
            FORGE_M5_NAME(k_splice_gdp_m5), FORGE_M5_NAME(k_capture_tap_m5), FORGE_M5_NAME(k_zero_f32_m5),
            FORGE_M5_NAME(k_take_route_m5), FORGE_M5_NAME(k_copy_u32_m5), FORGE_M5_NAME(k_m5_head_argmax4), FORGE_M5_NAME(k_hot_head_m5), FORGE_M5_NAME(k_hot_pick_m5), FORGE_M5_NAME(k_hot_pick_scout_m5), FORGE_M5_NAME(k_add_m5),
            Name{reinterpret_cast<const void*>(&k_chunk_wide<Grid::Fp6, Act::None>), "wide fp6"},
            Name{reinterpret_cast<const void*>(&k_chunk_wide<Grid::Fp6, Act::Relu2>), "wide fp6 relu2"},
            Name{reinterpret_cast<const void*>(&k_chunk_wide<Grid::Fp8, Act::None>), "wide fp8"},
            Name{reinterpret_cast<const void*>(&k_chunk_wide<Grid::Fp8, Act::Relu2>), "wide fp8 relu2"},
            Name{reinterpret_cast<const void*>(&k_chunk_gemm<LaneReader<Grid::Fp6>, Act::None>), "chunk fp6"},
            Name{reinterpret_cast<const void*>(&k_chunk_gemm<LaneReader<Grid::Fp6>, Act::Relu2>), "chunk fp6 relu2"},
            Name{reinterpret_cast<const void*>(&k_chunk_gemm<LaneReader<Grid::Fp8>, Act::None>), "chunk lane fp8"},
            Name{reinterpret_cast<const void*>(&k_chunk_gemm<Bf16Rows, Act::None>), "chunk bf16"},
            Name{reinterpret_cast<const void*>(&k_chunk_gemm<E4m3Rows, Act::None>), "chunk fp8"},
            Name{reinterpret_cast<const void*>(&k_chunk_gemm<E4m3Rows, Act::Relu2>), "chunk fp8 relu2"},
            Name{reinterpret_cast<const void*>(&k_chunk_group<kExperts, kTopK>), "chunk group"},
            Name{reinterpret_cast<const void*>(&k_chunk_gather<kLatent>), "chunk gather"},
            Name{reinterpret_cast<const void*>(&k_chunk_up<M5ExpertShape, Act::Relu2>), "chunk expert up"},
            Name{reinterpret_cast<const void*>(&k_chunk_down<M5ExpertShape>), "chunk expert down"},
            Name{reinterpret_cast<const void*>(&k_chunk_sum<kLatent, kTopK>), "chunk expert sum"},
            FORGE_M5_NAME(k_half_rows), FORGE_M5_NAME(k_gdp_chunk), FORGE_M5_NAME(k_gdp_norm), FORGE_M5_NAME(k_score_chunk), FORGE_M5_NAME(k_score_chunk_multi), FORGE_M5_NAME(k_idx_page_score), FORGE_M5_NAME(k_idx_pack_q),
#if !FORGE_M5_KV8
            FORGE_M5_NAME(k_idx_page_pack),
#endif
            FORGE_M5_NAME(k_idx_select_m5), FORGE_M5_NAME(k_attn_chunk), FORGE_M5_NAME(k_attn_chunk_v19), FORGE_M5_NAME(k_kv_chunk), FORGE_M5_NAME(k_sum_parts_m5),
            Name{reinterpret_cast<const void*>(&k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>), "k_gdp_m5"},
            Name{reinterpret_cast<const void*>(&k_gdp_tree_m5<kGdpQkDim, kGdpVDim, kGdpSteps>), "k_gdp_tree_m5"},
            Name{reinterpret_cast<const void*>(&k_route<kExperts, kTopK, 1, kBatchMax, Score::Sigmoid>), "k_route"},
            Name{reinterpret_cast<const void*>(&k_plan_and_quant_m5<kExperts, kTopK, 1>), "k_plan_and_quant 1"}, Name{reinterpret_cast<const void*>(&k_plan_and_quant_m5<kExperts, kTopK, kSubBatch>), "k_plan_and_quant 4"},
            Name{reinterpret_cast<const void*>(&k_plane_up_coal<M5ExpertShape, 1>), "k_plane_up 1"}, Name{reinterpret_cast<const void*>(&k_plane_up_coal<M5ExpertShape, kSubBatch>), "k_plane_up 4"},
            Name{reinterpret_cast<const void*>(&k_plane_down_coop_coal<M5ExpertShape, 1, 8, false, true>), "k_plane_down 1"}, Name{reinterpret_cast<const void*>(&k_plane_down_coop_coal<M5ExpertShape, kSubBatch, 8, false, true>), "k_plane_down 4"}};
#undef FORGE_M5_NAME
        auto all = launch_times.all;
        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.ms > b.ms; });
        for (const auto& r : all) {
            const char* name = "?";
            for (const Name& n : names) {
                if (n.at == r.kernel) name = n.text;
            }
            std::fprintf(stderr, "TIME bus %d rows %d %s x%d: %lld launches, %.4f ms each, %.1f ms\n", r.card, r.rows, name, r.blocks,
                         static_cast<long long>(r.n), r.ms / static_cast<double>(r.n), r.ms);
        }
    }
    void save_uses() const {
        if (!uses_path) return;
        if (FILE* f = std::fopen(uses_path, "wb")) {
            const u32 head[3] = {0x52503545u, 1u, static_cast<u32>(uses.size())};
            std::fwrite(head, 4, 3, f);
            std::fwrite(uses.data(), 8, uses.size(), f);
            std::fclose(f);
        }
    }
    const bool drop_cold = std::getenv("FORGE_M5_DROP_COLD") != nullptr;
    const bool trace = std::getenv("FORGE_M5_TRACE") != nullptr;

    double pace_opened = 0.0, pace_sent = 0.0;
    std::string pace_text() const {
        char text[560];
        const auto hand = moves ? moves->spent() : forge::ExpertMoves::Spent{};
        const double each = static_cast<double>(std::max<int64_t>(1, hand.moves));
        std::snprintf(text, sizeof text, "open=%.2f (%.2f %.2f %.2f %.2f, close %.2f) sent=%.2f moved=%lld cpu_run=%.2f (worst %.2f in block %d) route_wait=%.2f (worst %.2f in block %d) cold=%llu pairs=%llu both=%llu on=%d/%d/%d traded=%lld ahead=%llu/%llu/%llu hands=%.2f/%.2f/%.2f/%.2f whole=%.1f flying=%d",
                      pace_opened, pace_step[0], pace_step[1], pace_step[2], pace_step[3], pace_step[4], pace_sent, static_cast<long long>(moves ? moves->moved() : 0), pace.run * 1e3, pace.worst_run * 1e3, pace.run_at, pace.wait * 1e3, pace.worst_wait * 1e3, pace.wait_at,
                      static_cast<unsigned long long>(pace.cold), static_cast<unsigned long long>(pace.pairs), static_cast<unsigned long long>(pace.both),
                      pace.on[1], pace.on[2], pace.on[3], static_cast<long long>(moves ? moves->traded() : 0),
                      static_cast<unsigned long long>(pace.named), static_cast<unsigned long long>(pace.hit), static_cast<unsigned long long>(pace.warmed),
                      hand.fall / each, hand.undress / each, hand.dress / each, hand.rise / each, hand.whole / each, moves ? moves->flying() : 0);
        return text;
    }

    std::atomic<int> hold_ms{0};
    void hold(int moe) {
        if (moe == moe_blocks / 2 && hold_ms.load(std::memory_order_relaxed)) std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms.exchange(0)));
    }

    std::vector<int> ahead_of;
    std::vector<PlaneView> ahead_views;
    void read_ahead(int moe, int rows, u32 tag) {
        ahead_of.clear();
        if (partial_pack || !guessing || !placed || !placed->settled() || !booked(rows)) return;
        const auto newer = [](const u32* flag, u32 want) { return static_cast<int32_t>(*static_cast<const volatile u32*>(flag) - want) >= 0; };
        const auto late = [&] { return newer(hub.h_route_flag, tag); };
        const double from = now_seconds();
        for (u32 i = 1; !newer(hub.h_guess_flag, tag); ++i) {
            if (late() || cpu_abort.load(std::memory_order_acquire) || (i % 1024u == 0u && now_seconds() - from > 0.002)) return;
            _mm_pause();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const u32* const pick = hub.guess[tag & 1u].h_pick;
        const auto at = placed->where(moe);
        ahead_views.clear();
        for (int k = 0; k < kTopK; ++k)
            for (int r = 0; r < rows; ++r) {
                const u32 e = pick[r * kTopK + k];
                if (e >= static_cast<u32>(kExperts) || at[e] || std::find(ahead_of.begin(), ahead_of.end(), static_cast<int>(e)) != ahead_of.end()) continue;
                const forge::ExpertHome h = placed->home(placed->key(moe, static_cast<int>(e)));
                if (!h.ram[0] || !h.ram[1]) continue;
                ahead_of.push_back(static_cast<int>(e));
                ahead_views.push_back({h.ram[0], h.ram[1], true});
            }
        pace.named += ahead_of.size();
        pace.warmed += cpu->warm(ahead_views, late);
    }

    void first_in_line() {
#ifdef _WIN32
        static thread_local bool done = false;
        if (std::exchange(done, true) || !seated_first) return;
        forge::cpu::Topology here{};
        forge::cpu::detect_topology(here);
        forge::cpu::pin_current_thread(forge::cpu::beside_the_pool(here, leave_cores));
        (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    }

    void cpu_worker_loop() {
#ifdef _WIN32
        if (seated_first && cpu) forge::cpu::pin_current_thread(cpu->lead());
        (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
        u64 seen = 0;
        for (;;) {
            int active_rows = 0;
            u32 moe_base = 0;
            {
                std::unique_lock<std::mutex> lk(cpu_mu);
                cpu_cv.wait(lk, [this, seen] { return cpu_stop || cpu_job_seq > seen; });
                if (cpu_stop) return;
                seen = cpu_job_seq;
                active_rows = cpu_job_rows;
                moe_base = cpu_job_moe_base;
            }
            u32 tag = moe_base;
            pace = {};
            std::string err;
            try {
                for (int bi = 0; bi < layers; ++bi) {
                    const BlockSpec& spec = kBlockSpecs[static_cast<size_t>(bi)];
                    if (spec.ffn != Ffn::Moe) continue;
                    ++tag;
                    const double tw0 = now_seconds();
                    read_ahead(spec.moe, active_rows, tag);
                    u32 spins = 0u;
                    while (static_cast<int32_t>(*static_cast<volatile u32*>(hub.h_route_flag) - tag) < 0) {
                        if (cpu_abort.load(std::memory_order_acquire)) goto job_done;
                        if ((++spins & 1023u) == 0u) {
                            if (now_seconds() - tw0 > 15.0) {
                                err = "CPU cold-expert worker timed out waiting for route_flag tag=" + std::to_string(tag);
                                *static_cast<volatile u32*>(hub.h_cold_flag) = tag;
#ifdef _WIN32
                                _mm_sfence();
#endif
                                goto job_done;
                            }
                        }
#ifdef _WIN32
                        _mm_pause();
#endif
                    }
                    const double tr0 = now_seconds();
                    pace.wait += tr0 - tw0;
                    if (tr0 - tw0 > pace.worst_wait) pace.worst_wait = tr0 - tw0, pace.wait_at = bi;
                    hold(spec.moe);
                    uint8_t gpu_held[kExperts]{};
                    if (placed) {
                        const auto at = placed->where(spec.moe);
                        std::copy(at.begin(), at.end(), gpu_held);
                    }
                    for (int i = 0; i < active_rows * kTopK; ++i) ++pace.on[std::min<int>(gpu_held[hub.h_pick[i]], 3)];
                    CpuPoolStats cs{};
                    if (uses_path) {
                        for (int i = 0; i < active_rows * kTopK; ++i) ++uses[static_cast<size_t>(spec.moe) * kExperts + hub.h_pick[i]];
                    }
                    if (moves) moves->note_rows(spec.moe, reinterpret_cast<const int*>(hub.h_pick), active_rows, kTopK, false);
                    if (drop_cold) std::fill(gpu_held, gpu_held + kExperts, uint8_t{1});
                    lane_at_work.store(calm ? 1 : 0, std::memory_order_relaxed);
                    cpu->run_layer(active_rows, kTopK, hub.h_pick, hub.h_weight, gpu_held,
                                   hub.h_lat, kRelu2Clamp, std::max(plane_cut, cold_cut), hub.h_cold, &cs, spec.moe);
                    lane_at_work.store(0, std::memory_order_relaxed);
                    cpu_folded_total += cpu->last_folded();
                    if (!ahead_of.empty())
                        for (int e = 0; e < kExperts; ++e)
                            if (!gpu_held[e] && std::find(hub.h_pick, hub.h_pick + active_rows * kTopK, static_cast<u32>(e)) != hub.h_pick + active_rows * kTopK) pace.hit += std::find(ahead_of.begin(), ahead_of.end(), e) != ahead_of.end();
                    const double tr1 = now_seconds() - tr0;
                    pace.run += tr1;
                    pace.cold += cs.cold_experts;
                    pace.pairs += cs.cold_pairs;
                    pace.both += cs.both_plane_evals;
                    if (tr1 > pace.worst_run) pace.worst_run = tr1, pace.run_at = bi;
#ifdef _WIN32
                    _mm_sfence();
#endif
                    *static_cast<volatile u32*>(hub.h_cold_flag) = tag;
#ifdef _WIN32
                    _mm_sfence();
#endif
                }
            } catch (const std::exception& ex) {
                err = std::string("CPU cold-expert exception: ") + ex.what();
                *static_cast<volatile u32*>(hub.h_cold_flag) = tag;
#ifdef _WIN32
                _mm_sfence();
#endif
            } catch (...) {
                err = "CPU cold-expert unknown exception";
                *static_cast<volatile u32*>(hub.h_cold_flag) = tag;
#ifdef _WIN32
                _mm_sfence();
#endif
            }
job_done:
            lane_at_work.store(0, std::memory_order_relaxed);
            cpu_job_err = std::move(err);
            cpu_done_seq.store(seen, std::memory_order_release);
        }
    }

    void end_cpu_worker() {
        if (cpu_done_seq.load(std::memory_order_acquire) >= cpu_job_seq) return;
        cpu_abort.store(true, std::memory_order_release);
        while (cpu_done_seq.load(std::memory_order_acquire) < cpu_job_seq) _mm_pause();
    }

    void start_cpu_worker(int active_rows, u32 moe_base) {
        if (moe_blocks <= 0) return;
        end_cpu_worker();
        {
            std::lock_guard<std::mutex> lk(cpu_mu);
            cpu_abort.store(false, std::memory_order_release);
            cpu_job_rows = active_rows;
            cpu_job_moe_base = moe_base;
            cpu_job_err.clear();
            ++cpu_job_seq;
        }
        cpu_cv.notify_one();
    }

    void wait_streams_diag(u64 pass_idx, int committed_len, int active_rows, bool commit_direct, double from, u32 moe_base) {
        std::string err;
        const bool by_word = noted && tending != 3 && !step_times.path;
        bool shut = false;
        for (Side* s : sides) {
            s->mem.here();
            if (launch_times.on) (void)hipStreamSynchronize(s->run.stream);
            const auto over = [&] { return by_word && static_cast<volatile u32*>(s->h_wait_status)[1] == s->awaited; };
            for (u32 i = 1; !over(); ++i) {
                if (by_word) {
                    tend_draft(committed_len, active_rows, moe_base);
                    if (i & 1023u) {
                        _mm_pause();
                        continue;
                    }
                    s->mem.here();
                }
                const hipError_t e = hipStreamQuery(s->run.stream);
                if (e == hipSuccess) {
                    shut = shut || (by_word && !over());
                    break;
                }
                if (e != hipErrorNotReady) {
                    err += std::string(s->name()) + "_stream=" + hipGetErrorName(e) + " ";
                    break;
                }
                if (now_seconds() - from > 20.0) {
                    err += std::string(s->name()) + "_timeout=20s ";
                    break;
                }
            }
        }
        launch_times.collect();
        const bool finished = err.empty();
        std::string cpu_err;
        if (moe_blocks > 0) {
            cpu_abort.store(true, std::memory_order_release);
            const u64 want = cpu_job_seq;
            while (cpu_done_seq.load(std::memory_order_acquire) < want) {
#ifdef _WIN32
                _mm_pause();
#endif
            }
            cpu_err = cpu_job_err;
        }
        const auto v = noted ? relay.judge(hub.h_note, twin.h_note, relay.read()) : relay.verdict();
        const u32 ws = *static_cast<volatile u32*>(hub.h_wait_status) | (twin.h_wait_status ? *static_cast<volatile u32*>(twin.h_wait_status) : 0u) | (third.h_wait_status ? *static_cast<volatile u32*>(third.h_wait_status) : 0u);
        if (!err.empty() || !v.known || !v.ok || ws != 0u || !cpu_err.empty() || shut) {
            if (shut) err += "a pass that never began ";
            stand_down();
            state_dirty = state_dirty || commit_direct || keys_sent;
            keys_sent = false;
            for (Side* s : sides) err += s->state();
            u32 told[2][4] = {};
            relay.notes(told);
            for (const auto& n : told) err += "note " + std::to_string(n[0]) + "/" + std::to_string(n[1]) + "/" + std::to_string(n[2]) + "/" + std::to_string(n[3]) + " ";
            const bool only_late = finished && cpu_err.empty();
            err += "read " + std::to_string(relay.read()) + " ";
            const std::string why =
                "hip_mistral5 pass failed pass=" + std::to_string(pass_idx) +
                " committed=" + std::to_string(committed_len) +
                " rows=" + std::to_string(active_rows) +
                " direct=" + std::to_string(commit_direct ? 1 : 0) +
                " hub_rc=" + hipGetErrorName(hub.run.status) +
                " twin_rc=" + hipGetErrorName(twin.run.status) +
                " relay_known=" + std::to_string(v.known ? 1 : 0) +
                " relay_ok=" + std::to_string(v.ok ? 1 : 0) +
                " relay_why=" + std::to_string(v.why) +
                " relay_chunk=" + std::to_string(v.chunk) +
                " relay_site=" + std::to_string(v.site) +
                " wait_status=" + std::to_string(ws) +
                " ms=" + std::to_string((now_seconds() - from) * 1000.0) + " " + pace_text() +
                (err.empty() ? "" : " " + err) +
                (cpu_err.empty() ? "" : " cpu=" + cpu_err);
            if (only_late) throw Lost(why);
            throw std::runtime_error(why);
        }
        keys_sent = false;
        if (moe_blocks > 0 && active_rows >= 1 && active_rows <= kSubBatch) {
            const float cpr = static_cast<float>(pace.cold) / static_cast<float>(active_rows);
            cold_per_row_ema = cold_per_row_ema <= 0.f ? cpr : 0.85f * cold_per_row_ema + 0.15f * cpr;
        }
        const double ms = (now_seconds() - from) * 1000.0;
        if (pass_idx < 3 || ms > 200.0 || trace) {
            std::fprintf(stderr, "hip_mistral5 pass=%llu committed=%d rows=%d direct=%d whole=%d ms=%.2f %s\n",
                         static_cast<unsigned long long>(pass_idx), committed_len, active_rows, commit_direct ? 1 : 0, noted ? 1 : 0, ms, moe_blocks > 0 ? pace_text().c_str() : "");
            std::fflush(stderr);
        }
    }

    void collect_topk(int active_rows, int logits_mode, int max_k, ForgeHipTopKRow* out_topk) {
        const double tl0 = now_seconds();
        const int want_k = std::clamp(max_k, 1, 256);
        for (int r = 0; r < active_rows; ++r) {
            ForgeHipTopKRow& row = out_topk[r];
            if (logits_mode == 1 && !scouted) {
                int best_id = 0x7fffffff;
                float best_v = -__builtin_inff();
                for (Side* s : {&hub, &twin}) {
                    for (int ch = 0; ch < 4; ++ch) {
                        const int id = s->h_arg_ids[r * 4 + ch];
                        const float v = s->h_arg_vals[r * 4 + ch];
                        if (v > best_v || (v == best_v && id < best_id)) {
                            best_v = v;
                            best_id = id;
                        }
                    }
                }
                row.count = 1;
                row.overflow = 0;
                row.ids[0] = best_id;
                row.logits[0] = best_v;
            } else {
                bool ovf = false;
                struct Pair {
                    float v;
                    int id;
                };
                Pair buf[2048];
                int n = 0;
                for (Side* s : {&hub, &twin}) {
                    const int c = s->h_tk_cnt[r];
                    if (c < 0 || c > 1024) {
                        ovf = true;
                        break;
                    }
                    const int* ids = s->h_tk_ids + r * 1024;
                    const float* vals = s->h_tk_vals + r * 1024;
                    for (int i = 0; i < c; ++i) buf[n++] = {vals[i], ids[i]};
                }
                if (ovf || n == 0) {
                    row.count = 0;
                    row.overflow = 1;
                    ++stats.topk_fallbacks;
                    continue;
                }
                const int take = std::min(n, logits_mode == 1 ? 1 : want_k);
                std::partial_sort(buf, buf + take, buf + n, [](const Pair& a, const Pair& b) {
                    return a.v > b.v || (a.v == b.v && a.id < b.id);
                });
                row.count = take;
                row.overflow = 0;
                if (scouted && scouting == 2) {
                    int best = 0x7fffffff;
                    float top = -__builtin_inff();
                    for (Side* s : {&hub, &twin})
                        for (int ch = 0; ch < 4; ++ch)
                            if (const float v = s->h_arg_vals[r * 4 + ch]; v > top || (v == top && s->h_arg_ids[r * 4 + ch] < best)) top = v, best = s->h_arg_ids[r * 4 + ch];
                    ++scout_seen;
                    scout_many += n;
                    scout_lost += best != buf[0].id;
                    if (best != buf[0].id || scout_seen % 500 == 0)
                        std::fprintf(stderr, "word search: %lld rows, %lld best words lost, %.1f candidates a row, last %d at %.4f against %d at %.4f\n", static_cast<long long>(scout_seen), static_cast<long long>(scout_lost),
                                     static_cast<double>(scout_many) / static_cast<double>(scout_seen), buf[0].id, buf[0].v, best, top);
                }
                for (int i = 0; i < take; ++i) {
                    row.ids[i] = buf[i].id;
                    row.logits[i] = buf[i].v;
                }
            }
        }
        stats.logits_ms += (now_seconds() - tl0) * 1000.0;
    }

    void execute_pass_sync(const ForgeHipBatch& batch, float* out_logits, ForgeHipTopKRow* out_topk, int max_k, bool is_replay, float* out_taps = nullptr) {
        if (is_replay) return pass_once(batch, out_logits, out_topk, max_k, true, out_taps);
        twice(batch.committed_len, std::max(0, batch.committed_len - kBatchMax),
              [&] { pass_once(batch, out_logits, out_topk, max_k, false, out_taps); });
    }

    void pass_once(const ForgeHipBatch& batch, float* out_logits, ForgeHipTopKRow* out_topk, int max_k, bool is_replay, float* out_taps) {
        if (batch.active_rows < 1 || batch.active_rows > kBatchMax) {
            throw std::invalid_argument("active_rows must be in [1, 16]");
        }
        first_in_line();
        if (batch.need_logits && !hub.head) {
            throw std::logic_error("lm_head not loaded for layers < 40");
        }
        const int logits_mode = (!batch.need_logits || !out_topk) ? 0 : (max_k == 1 ? 1 : (max_k >= 2 && max_k <= 256 ? 2 : 0));
        const int want_k = std::clamp(max_k, 1, 256);
        const bool lit = !is_replay && pass_fits(batch, logits_mode, want_k, out_taps);
        if (!lit) stand_down();
        ahead.mode = is_replay ? 0 : logits_mode;
        ahead.want = want_k;
        ahead.rows = batch.active_rows;
        ahead.wanted = !is_replay && logits_mode != 0 && !out_taps;
        if (!is_replay && !lit) {
            align_state_to(batch.committed_len);
            (void)read_rows(batch.committed_len, batch.row_tokens[0], 0, nullptr, nullptr);
        }

        if (placed && !placed->settled()) placed->settle();
        const double tl0 = now_seconds();
        double opened = tl0;
        u32 moe_base = ahead.moe_base;
        const u64 pass_idx = pass_count++;
        launch_times.rows = batch.active_rows;
        if (lit) {
            light_pass(batch);
        } else {
            write_batch_inputs(batch);
            pace_step[0] = (now_seconds() - tl0) * 1000.0;
            clear_way(batch.active_rows);
            if (!relay.begin(2, 1000000u, 4000000u)) {
                throw std::runtime_error("relay begin failed");
            }
            pace_step[1] = (now_seconds() - tl0) * 1000.0;
            const u32 key = ++tries;
            moe_base = moe_tag;
            moe_tag += static_cast<u32>(moe_blocks);
            for (Side* s : sides) s->clear_status();
#ifdef _WIN32
            _mm_sfence();
#endif

            for (Side* s : sides) s->run.status = hipSuccess;
            if (!booked(batch.active_rows)) turn_experts(batch.active_rows);
            pace_step[2] = (now_seconds() - tl0) * 1000.0;
            pace_step[3] = (now_seconds() - tl0) * 1000.0;

            if (batch.commit_direct) state_dirty = true;
            chain_rows = batch.commit_direct != 0;
            if (!chain_rows) {
                chain_rows = true;
                for (int r = 0; r < batch.active_rows; ++r) chain_rows = chain_rows && batch.anc[r] == (2u << r) - 1u;
            }
            run_pass(batch.committed_len, batch.active_rows, batch.commit_direct != 0, batch.need_logits != 0, logits_mode, want_k, moe_base, [&] {
                for (Side* s : sides) check_hip(s->run.status, "kernel launch");
                opened = now_seconds();
                start_cpu_worker(batch.active_rows, moe_base);
                for (Side* s : sides) *s->h_flag = key;
#ifdef _WIN32
                _mm_sfence();
#endif
            });
            for (Side* s : sides) {
                check_hip(s->run.status, "kernel launch");
                s->awaited = s->whole.round;
            }
            send_all();
        }
        const double from = now_seconds();
        pace_opened = (opened - tl0) * 1000.0;
        pace_sent = (from - tl0) * 1000.0;
        stats.launch_ms += pace_sent;
        tending = 0;
        wait_streams_diag(pass_idx, batch.committed_len, batch.active_rows, batch.commit_direct != 0, tl0, moe_base);
        stats.gpu_wait_ms += (now_seconds() - from) * 1000.0;
        ++stats.forwards;
        for (Side* s : sides) s->note_times();

        if (batch.commit_direct) {
            state_dirty = false;
            gdp_state_len = batch.committed_len + batch.active_rows;
            if (!is_replay) {
                committed_tokens.resize(static_cast<size_t>(batch.committed_len));
                committed_tokens.insert(committed_tokens.end(), batch.row_tokens, batch.row_tokens + batch.active_rows);
                if (gdp_state_len / kCkptStride > batch.committed_len / kCkptStride) {
                    capture_gdp_checkpoint(gdp_state_len);
                }
            }
            leave_rows(batch.committed_len, nullptr, batch.active_rows, batch.row_tokens);
        }
        if (batch.need_logits) {
            if (out_topk && logits_mode != 0) {
                collect_topk(batch.active_rows, logits_mode, max_k, out_topk);
            } else if (out_logits) {
                const double tlg = now_seconds();
                for (int r = 0; r < batch.active_rows; ++r) {
                    hub.mem.take(out_logits + static_cast<size_t>(r) * static_cast<size_t>(kVocab),
                                 hub.oh + static_cast<size_t>(r) * static_cast<size_t>(kHeadHub),
                                 static_cast<size_t>(kHeadHub) * sizeof(float));
                    twin.mem.take(out_logits + static_cast<size_t>(r) * static_cast<size_t>(kVocab) + static_cast<size_t>(kHeadHub),
                                  twin.oh + static_cast<size_t>(r) * static_cast<size_t>(kHeadTwin),
                                  static_cast<size_t>(kHeadTwin) * sizeof(float));
                }
                stats.logits_ms += (now_seconds() - tlg) * 1000.0;
            }
        }
        if (out_taps) {
            const double tt = now_seconds();
            hub.mem.take(out_taps, d_taps, static_cast<size_t>(batch.active_rows) * static_cast<size_t>(kNumTaps) * static_cast<size_t>(kDim) * sizeof(float));
            stats.tap_ms += (now_seconds() - tt) * 1000.0;
        }
    }

    void open_reader() {
        if (reader) return;
        int T = std::clamp(env_int("FORGE_M5_CHUNK", 2048), kBatchMax, 2048);
        const auto room = [](const Side& s) {
            size_t free = 0, all = 0;
            s.mem.here();
            check_hip(hipMemGetInfo(&free, &all), "hipMemGetInfo");
            return free > (96u << 20) ? free - (96u << 20) : 0;
        };
        const size_t hub_room = room(hub), twin_room = room(twin);
        while (T > 128 && (ChunkReader::hub_bytes(T) > hub_room || ChunkReader::hub_bytes(T) / 2 > twin_room)) T /= 2;
        if (lent) T = 128;
        std::vector<std::pair<size_t, size_t>> marks;
        for (Side* s : sides) marks.push_back({s->mem.kept.size(), s->mem.pinned.size()});
        auto r = std::make_unique<ChunkReader>();
        const auto settle = [&] {
            for (size_t i = 0; i < sides.size(); ++i) reader_room.emplace_back(sides[i]->mem, marks[i].first, marks[i].second);
        };
        try {
            r->open(sides, T, {state_words(hub, false) + state_words(hub, true), state_words(twin, false) + state_words(twin, true)});
        } catch (...) {
            (void)r->relay.close();
            settle();
            reader_room.clear();
            throw;
        }
        settle();
        reader = std::move(r);
        if (!lane && !partial_pack && placed) lane = std::make_unique<forge::cpu::ChunkLane<M5ExpertShape>>(std::clamp(env_int("FORGE_M5_READ_THREADS", 20) - leave_cores, 1, 28), leave_cores, seated_first);
        if (lane) open_ring();
        std::fprintf(stderr, "hip_mistral5 reads prompts %d tokens at a time (hub %.0f MiB free, twin %.0f MiB free before)\n", T,
                     static_cast<double>(hub_room) / 1048576.0, static_cast<double>(twin_room) / 1048576.0);
        std::fflush(stderr);
    }

    void open_ring() {
        std::vector<forge::RingCard> cards;
        for (size_t i = 0; i < sides.size(); ++i) {
            const auto w = std::find_if(sides[i]->layers.begin(), sides[i]->layers.end(), [](const BlockWeights& b) { return b.pool_a != nullptr; });
            if (w == sides[i]->layers.end() || placed->ring_slots(static_cast<int>(i) + 1) < 2) continue;
            reader->pool[i][0] = w->pool_a;
            reader->pool[i][1] = w->pool_b;
            cards.push_back({static_cast<int>(i) + 1, sides[i]->mem.card.dev, {reinterpret_cast<uint8_t*>(w->pool_a), reinterpret_cast<uint8_t*>(w->pool_b)}});
        }
        if (cards.empty() || ring) return;
        const double t = now_seconds();
        try {
            ring = std::make_unique<forge::ExpertRing>(*placed, cards, std::array<size_t, 2>{kPlaneABytes, kPlaneBBytes}, [](hipStream_t s, uint32_t* flag, uint32_t value) {
                StreamLaunch run{s};
                run(1, 32, k_set_flag_m5, flag, value);
                return run.status;
            }, columns ? +[](hipStream_t s, const uint8_t* from, uint8_t* to, int plane) {
                StreamLaunch run{s};
                run(static_cast<int>(((plane ? kPlaneBBytes : kPlaneABytes) + 1023u) / 1024u), 256, k_rows_from_columns_m5, reinterpret_cast<const u32*>(from), reinterpret_cast<u32*>(to), plane ? 0 : 1);
                return run.status;
            } : nullptr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hip_mistral5 streams no experts: %s\n", e.what());
        }
        std::fprintf(stderr, "hip_mistral5 streams %d + %d + %d experts a layer from %zu in RAM, ready in %.1f s\n", ring ? ring->each(1) : 0, ring ? ring->each(2) : 0, ring ? ring->each(3) : 0, ring ? ring->pinned_slots() : size_t(0), now_seconds() - t);
        std::fflush(stderr);
    }

    void be_quiet() {
        if (queued) throw std::logic_error("the cards cannot be lent while a queued-ahead pass is pending");
        for (Side* s : sides) {
            s->mem.here();
            check_hip(hipStreamSynchronize(s->run.stream), "quiet");
        }
        if (moves) moves->rest();
    }
    void drop_reader() {
        be_quiet();
        file_state();
        if (reader && !reader->relay.close()) throw std::runtime_error("the prompt relay did not close");
        reader.reset();
        reader_room.clear();
    }
    void lend_reader(bool on) {
        if (on == lent) return;
        drop_reader();
        lent = on;
        if (on) open_reader();
    }

    void open_gate() {
        if (lane_at_work.exchange(0, std::memory_order_relaxed)) lane_at_work.notify_all();
    }

    bool pump_reads = true;
    int leave_cores = 1;
    const bool seated_first = env_int("FORGE_M5_FIRST", 1) != 0;
    double lane_share = 0.0;
    double read_ended = 0.0;

    void read_lane(int T, u32 moe_base, const std::atomic<bool>& stop, std::string& err, double& busy_ms, int64_t& pairs) {
#ifdef _WIN32
        if (seated_first && lane) {
            forge::cpu::pin_current_thread(lane->lead());
            (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        }
#endif
        u32 tag = moe_base;
        try {
            for (int bi = 0; bi < layers; ++bi) {
                const BlockSpec& spec = kBlockSpecs[static_cast<size_t>(bi)];
                if (spec.ffn != Ffn::Moe) continue;
                ++tag;
                while (static_cast<int32_t>(*static_cast<volatile u32*>(hub.h_route_flag) - tag) < 0) {
                    if (stop.load(std::memory_order_acquire)) return;
                    _mm_pause();
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                hold(spec.moe);
                const double t0 = now_seconds();
                uint8_t held[kExperts]{};
                if (reader->ring) {
                    std::copy_n(ring->held(spec.moe), kExperts, held);
                } else if (placed) {
                    const auto at = placed->where(spec.moe);
                    std::copy(at.begin(), at.end(), held);
                }
                CpuPoolStats cs{};
                lane_at_work.store(calm > 1 ? 2 : 0, std::memory_order_relaxed);
                if (lane && away) {
                    uint8_t asked[kExperts]{};
                    std::vector<int> from_disk;
                    for (int i = 0; i < T * kTopK; ++i) {
                        const u32 e = reader->host.pick[i];
                        if (e >= static_cast<u32>(kExperts) || held[e] || asked[e]) continue;
                        asked[e] = 1;
                        if (const int k = placed->key(spec.moe, static_cast<int>(e)); !placed->home(k).ram[0]) from_disk.push_back(k);
                    }
                    placed->call(from_disk);
                }
                if (lane) pairs += lane->run(T, kTopK, kExperts, reader->host.pick, reader->host.weight, held, reader->host.lat, reader->host.cold,
                                             [&](int e) {
                                                 const forge::ExpertHome at = placed->home(placed->key(spec.moe, e));
                                                 if (at.ram[0]) return forge::cpu::PlanePair{at.ram[0], at.ram[1]};
                                                 const auto from_disk = placed->guest(placed->key(spec.moe, e));
                                                 return forge::cpu::PlanePair{from_disk[0], from_disk[1]};
                                             },
                                             [](float* x, int n) { CpuColdExpertPool<M5ExpertShape>::activate(x, static_cast<size_t>(n), kRelu2Clamp); }).pairs;
                else cpu->run_layer(T, kTopK, reader->host.pick, reader->host.weight, held, reader->host.lat, kRelu2Clamp, plane_cut, reader->host.cold, &cs, spec.moe);
                open_gate();
                if (moves) moves->note_rows(spec.moe, reinterpret_cast<const int*>(reader->host.pick), T, kTopK, true);
                if (ring) ring->count(spec.moe, reader->host.pick, T * kTopK);
                _mm_sfence();
                *static_cast<volatile u32*>(hub.h_cold_flag) = tag;
                _mm_sfence();
                if (moves && !reader->ring && pump_reads) moves->pump_prefill(spec.moe);
                busy_ms += (now_seconds() - t0) * 1000.0;
            }
        } catch (const std::exception& ex) {
            open_gate();
            err = ex.what();
            *static_cast<volatile u32*>(hub.h_cold_flag) = moe_base + static_cast<u32>(moe_blocks);
            _mm_sfence();
        }
    }

    void read_chunk(const int32_t* tokens, int T, int pos0, int left, bool more, bool want_logits, ForgeHipPrefillStats& out) {
        pay();
        end_cpu_worker();
        pump_reads = left <= reader->most || lane_share > 0.5;
        const double t0 = now_seconds();
        ChunkDraft draft;
        if (mtp) draft = {mtp->light ? &mtp->lane_in : nullptr, mtp->lin, mtp->lin_s, mtp->pages, mtp->norm_e, mtp->norm_h, mtp->attn_norm, &mtp->w};
        const int ahead = more ? T : T - 1;
        char lead_[4] = {};
        const bool lead = !(GetEnvironmentVariableA("FORGE_M5_READ_LEAD", lead_, sizeof lead_) == 1 && lead_[0] == '0') && gdp_layers > 0;
        const auto spell = [&](ChunkReader::Words& w, const int32_t* from, int n) {
            w.ids.clear();
            for (int r = 0; r < n; ++r) embed.embed_row(from[r], w.at + static_cast<size_t>(r) * static_cast<size_t>(kDim));
            w.ids.assign(from, from + n);
        };
        const auto spelled = [&](const ChunkReader::Words& w) { return lead && tokens[0] >= 0 && static_cast<int>(w.ids.size()) > ahead && std::equal(tokens, tokens + ahead + 1, w.ids.begin()) && std::none_of(tokens, tokens + ahead + 1, [](int32_t t) { return t < 0; }); };
        const int bank = spelled(reader->words[1]) ? 1 : 0;
        if (!spelled(reader->words[bank])) spell(reader->words[bank], tokens, ahead + 1);
        reader->host.emb = reader->words[bank].at;
        reader->seen[0].emb = reader->words[bank].dev;
        out.embed_ms += (now_seconds() - t0) * 1000.0;
        if (placed && !placed->settled()) placed->settle();
        if (placed) placed->adopt();
        away = placed && placed->on_disk() > 0;
        const u32 prompt_wait_us = static_cast<u32>(std::max(100000, env_int("FORGE_M5_PROMPT_WAIT_US", 3000000)));
        if (!reader->relay.begin(static_cast<u32>(2 * layers + 2), prompt_wait_us, 1u << 30)) throw std::runtime_error("prompt relay begin failed");
        const u32 moe_base = moe_tag;
        moe_tag += static_cast<u32>(moe_blocks);
        ++pass_count;
        for (Side* s : sides) s->clear_status();
        _mm_sfence();
        for (Side* s : sides) s->run.status = hipSuccess;
        launch_times.rows = T;
        flush_expert_patches();
        state_dirty = true;

        std::atomic<bool> stop{false};
        std::string lane_err;
        double lane_ms = 0.0;
        int64_t lane_pairs = 0;
        const double from = now_seconds();
        reader->ring = ring && T >= ring_min ? ring.get() : nullptr;
        if (reader->ring) ring->begin();
        std::jthread worker([&] { read_lane(T, moe_base, stop, lane_err, lane_ms, lane_pairs); });
        struct Stop {
            std::atomic<bool>& flag;
            ~Stop() { flag.store(true, std::memory_order_release); }
        } stopper{stop};
        {
            char v19[4] = {};
            reader->read_v19 = GetEnvironmentVariableA("FORGE_M5_READ_V19", v19, sizeof v19) == 1 && v19[0] == '1';
            char mask[4] = {};
            const int mode = GetEnvironmentVariableA("FORGE_M5_READ_MASK", mask, sizeof mask) == 1 ? mask[0] - '0' : 3;
            reader->page_scores = !reader->read_v19 && (mode & 1);
            reader->wide_lanes = !reader->read_v19 && (mode & 2);
            reader->gate_input = !reader->read_v19 && (mode & 4);
            char carry[4] = {};
            reader->carry = GetEnvironmentVariableA("FORGE_M5_READ_CARRY", carry, sizeof carry) == 1 ? carry[0] - '0' : 3;
            char turns[4] = {};
            reader->turns = !(GetEnvironmentVariableA("FORGE_M5_READ_TURN", turns, sizeof turns) == 1 && turns[0] == '0');
            reader->gate_ms = 0.0;
        }
        reader->enqueue(layers, pos0, T, moe_base, want_logits, mtp ? &draft : nullptr, ahead);
        for (Side* s : sides) {
            check_hip(s->run.status, "prompt chunk launch");
            s->mem.here();
            (void)hipStreamQuery(s->run.stream);
        }
        const double sent = now_seconds();
        file_state();
        const bool later = lead && left > 0;
        if (later) {
            send_state();
            for (Side* s : {&hub, &twin}) {
                s->mem.here();
                (void)hipStreamQuery(s->run.stream);
            }
            const int next = std::min(left, reader->most + 1);
            if (std::all_of(tokens + T, tokens + T + next, [](int32_t t) { return t >= 0 && t < kVocab; })) spell(reader->words[1 - bank], tokens + T, next);
        }
        const bool settled = reader->relay.settle(60000u);
        if (sides.size() == 3) {
            third.mem.here();
            check_hip(hipStreamSynchronize(third.run.stream), "third card prompt chunk");
        }
        stop.store(true, std::memory_order_release);
        worker.join();
        if (launch_times.on) {
            for (Side* s : sides) (void)hipStreamSynchronize(s->run.stream);
            launch_times.collect();
        }
        const auto v = reader->relay.verdict();
        const u32 late = *static_cast<volatile u32*>(hub.h_wait_status) | (third.h_wait_status ? *static_cast<volatile u32*>(third.h_wait_status) : 0u);
        std::string ring_late;
        if (reader->ring) {
            const std::string ring_why = ring->finish(settled && v.known && v.ok && !late && lane_err.empty());
            if (settled && !ring_why.empty() && lane_err.empty()) ring_late = ring_why;
        }
        if (!settled || !v.known || !v.ok || late || !lane_err.empty() || !ring_late.empty()) {
            const std::string why = "prompt chunk at " + std::to_string(pos0) + " failed: settled=" + std::to_string(settled) + " relay_why=" + std::to_string(v.why) +
                                    " step=" + std::to_string(v.chunk) + " site=" + std::to_string(v.site) + " late=" + std::to_string(late) + " lane=" + lane_err + ring_late;
            if (settled && lane_err.empty()) throw Lost(why);
            throw std::runtime_error(why);
        }
        const double ms = (now_seconds() - from) * 1000.0;
        lane_share = lane_ms / ms;
        out.gpu_wait_ms += ms;
        state_dirty = false;
        gdp_state_len = pos0 + T;
        committed_tokens.resize(static_cast<size_t>(pos0));
        committed_tokens.insert(committed_tokens.end(), tokens, tokens + T);
        if (later) reader->state_pos = gdp_state_len;
        else capture_gdp_checkpoint(gdp_state_len, true);
        if (moves) moves->finish_chunk(pump_reads);
        unread.n = 0;
        if (mtp && !more) leave_rows(pos0 + T - 1, nullptr, 1, tokens);
        std::fprintf(stderr, "hip_mistral5 read %d at %d: %.1f ms (%.1f tok/s), sent in %.1f ms, processor lane %.1f ms for %lld pairs, ring waited %.1f ms, gated %.1f ms, read mask %d, %.1f ms since the last\n", T, pos0, ms, 1000.0 * T / ms,
                     (sent - from) * 1000.0, lane_ms, static_cast<long long>(lane_pairs), reader->ring ? ring->waited_ms() : 0.0,
                     reader->gate_ms, (reader->page_scores ? 1 : 0) | (reader->wide_lanes ? 2 : 0) | (reader->gate_input ? 4 : 0), (from - std::exchange(read_ended, now_seconds())) * 1000.0);
        std::fflush(stderr);
    }

    void read_last(const ForgeHipPrefillReq& req, float* out_logits, ForgeHipPrefillStats& out) {
        const double from = now_seconds();
        const int32_t pos = req.start_pos + req.count - 1, none = -1;
        const u32 self = 1u;
        ForgeHipBatch b{};
        b.committed_len = pos;
        b.active_rows = 1;
        b.need_logits = 1;
        b.commit_direct = 1;
        b.row_tokens = req.tokens + req.count - 1;
        b.row_pos = &pos;
        b.anc = &self;
        b.write_slots_local = &none;
        execute_pass_sync(b, out_logits, nullptr, 0, false);
        out.gpu_wait_ms += (now_seconds() - from) * 1000.0;
    }

    int prefill(const ForgeHipPrefillReq& req, float* out_last_logits, ForgeHipPrefillStats& out) {
        if (queued) throw std::logic_error("prefill called while a queued-ahead pass is pending");
        if (!req.tokens || req.count < 1 || req.start_pos < 0) throw std::invalid_argument("invalid prefill request");
        if (req.start_pos + req.count > max_ctx) throw std::out_of_range("prefill exceeds the context");
        if (req.want_logits && (!hub.head || !out_last_logits)) throw std::logic_error("prefill logits need the head and a place to put them");
        const double t0 = now_seconds();
        lane_share = 0.0;
        first_in_line();
        open_reader();
        const double opened = now_seconds();
        const auto sure = [&](int at, auto&& work) { twice(at, at, work); };
        sure(req.start_pos, [&] { align_state_to(req.start_pos); });
        const double seated = now_seconds();
        (void)read_rows(req.start_pos, req.tokens[0], 0, nullptr, nullptr);
        const double drafted = now_seconds();
        if (placed && !placed->settled()) placed->settle();
        if (const double all = now_seconds() - t0; all > 0.3)
            std::fprintf(stderr, "hip_mistral5 before reading: %.0f ms (reader %.0f, chat %.0f, draft %.0f, experts still filling RAM %.0f)\n", all * 1000.0, (opened - t0) * 1000.0,
                         (seated - opened) * 1000.0, (drafted - seated) * 1000.0, (t0 + all - drafted) * 1000.0);
        while (out.tokens_done < req.count) {
            const bool cancelled = req.cancel_flag && *req.cancel_flag;
            if (out.chunks_done > 0 && (cancelled || (req.max_chunks > 0 && out.chunks_done >= req.max_chunks))) {
                out.yielded = 1;
                break;
            }
            const int T = std::min(reader->most, req.count - out.tokens_done);
            const bool last = out.tokens_done + T == req.count;
            const int apart = last && req.want_logits && one_apart ? 1 : 0;
            const int at = req.start_pos + out.tokens_done;
            if (T > apart) {
                sure(at, [&] { read_chunk(req.tokens + out.tokens_done, T - apart, at, req.count - out.tokens_done - T, !last || apart, last && req.want_logits && !apart, out); });
            }
            if (apart) read_last(req, out_last_logits, out);
            out.tokens_done += T;
            ++out.chunks_done;
            if (last && req.want_logits && !apart) {
                const double tl = now_seconds();
                hub.mem.take(out_last_logits, hub.oh, static_cast<size_t>(kHeadHub) * sizeof(float));
                twin.mem.take(out_last_logits + kHeadHub, twin.oh, static_cast<size_t>(kHeadTwin) * sizeof(float));
                out.logits_ms += (now_seconds() - tl) * 1000.0;
            }
        }
        if (out.chunks_done > 0) capture_gdp_checkpoint(gdp_state_len);
        out.total_ms = (now_seconds() - t0) * 1000.0;
        out.tok_per_s = out.total_ms > 0.0 ? 1000.0 * out.tokens_done / out.total_ms : 0.0;
        return out.yielded ? 3 : 0;
    }

    void read_taps(const int32_t* rows, int32_t count, float* out_taps) {
        if (count <= 0) return;
        if (!rows || !out_taps) throw std::invalid_argument("null args in read_taps");
        const double tt0 = now_seconds();
        constexpr size_t kFeat = static_cast<size_t>(kNumTaps) * static_cast<size_t>(kDim);
        for (int32_t i = 0; i < count; ++i) {
            const int32_t r = rows[i];
            if (r < 0 || r >= kBatchMax) throw std::out_of_range("tap row out of bounds");
            hub.mem.take(out_taps + static_cast<size_t>(i) * kFeat, d_taps + static_cast<size_t>(r) * kFeat, kFeat * sizeof(float));
        }
        stats.tap_ms += (now_seconds() - tt0) * 1000.0;
    }

    void push_taps(const int32_t* rows, int32_t count, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq) {
        if (count <= 0) return;
        if (!rows || !dst_ctx_feats || !dst_flag_dev) throw std::invalid_argument("null args in push_taps");
        if (count > kBatchMax) throw std::invalid_argument("push_taps count exceeds 16");
        const double tt0 = now_seconds();
        for (int32_t i = 0; i < count; ++i) {
            const int32_t r = rows[i];
            if (r < 0 || r >= kBatchMax) throw std::out_of_range("tap row out of bounds");
            hub.h_meta[320 + i] = r;
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        constexpr int kFeat4 = kNumTaps * kDim / 4;
        hub.mem.here();
        if (cached_flag_host != dst_flag_dev) {
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, dst_flag_dev, 0) == hipSuccess && dp) {
                cached_flag_dev = static_cast<uint32_t*>(dp);
            } else {
                cached_flag_dev = dst_flag_dev;
            }
            cached_flag_host = dst_flag_dev;
        }
        hub.run.status = hipSuccess;
        hub.go((count * kFeat4 + 255) / 256, 256, k_tap_gather_peer_m5, d_taps, hub.d_meta, count, dst_ctx_feats);
        hub.go(1, 32, k_signal_flag_m5, cached_flag_dev, seq);
        check_hip(hub.run.status, "push_taps launch");
        (void)hipStreamQuery(hub.run.stream);
        ++stats.tap_pushes;
        stats.tap_ms += (now_seconds() - tt0) * 1000.0;
    }

    void queue_ahead(int committed_len, int active_rows, int need_logits, int commit_direct,
                     int max_k) {
        if (queued) return;
        if (active_rows < 1 || active_rows > kBatchMax) throw std::invalid_argument("active_rows must be in [1, 16]");
        if (need_logits && !hub.head) throw std::logic_error("lm_head not loaded for layers < 40");
        const double tl0 = now_seconds();
        align_state_to(committed_len);
        clear_way(active_rows);
        if (!relay.begin(2, 1000000u, 4000000u)) throw std::runtime_error("relay begin failed");
        const u32 key = ++tries;
        const u32 moe_base = moe_tag;
        moe_tag += static_cast<u32>(moe_blocks);
        const u64 pass_idx = pass_count++;
        const int logits_mode = !need_logits ? 0 : (max_k == 1 ? 1 : (max_k >= 2 && max_k <= 256 ? 2 : 0));
        const int want_k = std::clamp(max_k, 1, 256);
        for (Side* s : sides) s->clear_status();
#ifdef _WIN32
        _mm_sfence();
#endif

        for (Side* s : sides) s->run.status = hipSuccess;
        if (!booked(active_rows)) turn_experts(active_rows);
        for (Side* s : sides) s->go(1, 32, k_wait_part_m5, const_cast<const u32*>(reinterpret_cast<volatile u32*>(s->d_flag)), key, kWaitHostTicks, s->d_wait_status);
        chain_rows = commit_direct != 0 || active_rows == 1;
        run_pass(committed_len, active_rows, commit_direct != 0, need_logits != 0, logits_mode, want_k, moe_base, [] {});
        for (Side* s : sides) {
            check_hip(s->run.status, "queue_ahead launch");
            s->mem.here();
            (void)hipStreamQuery(s->run.stream);
        }
        queued = true;
        q_key = key;
        q_moe_base = moe_base;
        q_pass_idx = pass_idx;
        q_committed = committed_len;
        q_active_rows = active_rows;
        q_need_logits = need_logits;
        q_direct = commit_direct;
        q_logits_mode = logits_mode;
        q_max_k = max_k;
        ++stats.queue_aheads;
        stats.launch_ms += (now_seconds() - tl0) * 1000.0;
    }

    void fire_topk(const ForgeHipBatch& batch, ForgeHipTopKRow* out_topk, int max_k) {
        if (!queued || q_committed != batch.committed_len || q_active_rows != batch.active_rows ||
            q_need_logits != batch.need_logits || q_direct != batch.commit_direct || q_max_k != max_k) {
            throw std::logic_error("fire_topk called with mismatched queue_ahead batch");
        }
        queued = false;
        write_batch_inputs(batch);
        if (batch.commit_direct) state_dirty = true;
        const double from = now_seconds();
        start_cpu_worker(batch.active_rows, q_moe_base);

        for (Side* s : sides) *s->h_flag = q_key;
#ifdef _WIN32
        _mm_sfence();
#endif
        tending = 3;
        wait_streams_diag(q_pass_idx, q_committed, q_active_rows, q_direct != 0, from, q_moe_base);
        stats.gpu_wait_ms += (now_seconds() - from) * 1000.0;
        ++stats.forwards;
        for (Side* s : sides) s->note_times();
        if (batch.commit_direct) {
            state_dirty = false;
            gdp_state_len = batch.committed_len + batch.active_rows;
            committed_tokens.resize(static_cast<size_t>(batch.committed_len));
            committed_tokens.insert(committed_tokens.end(), batch.row_tokens, batch.row_tokens + batch.active_rows);
            if (gdp_state_len / kCkptStride > batch.committed_len / kCkptStride) {
                capture_gdp_checkpoint(gdp_state_len);
            }
        }
        if (batch.need_logits && out_topk) {
            collect_topk(batch.active_rows, q_logits_mode, max_k, out_topk);
        }
    }

    struct Mtp {
        bool light = false;
        LaneMat lane_in, lane_head;
        ScoutMat scout;
        int hot = 0, pool_rows = 0;
        float *norm_e = nullptr, *norm_h = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr, *route_norm = nullptr;
        u32 *lin = nullptr, *lin_s = nullptr;
        BlockWeights w;
        u32 *hot_ids = nullptr, *head = nullptr;
        float *head_s = nullptr, *logits = nullptr;
        u32 *h_embed = nullptr, *d_embed = nullptr, *h_res = nullptr, *d_res = nullptr, *h_done = nullptr, *d_done = nullptr;
        float *h_e = nullptr, *d_e = nullptr, *cat = nullptr, *x = nullptr, *xe = nullptr, *hout = nullptr;
        int *h_slots = nullptr, *d_slots = nullptr;
        u32 *pages = nullptr, *one = nullptr;
        u32 serial = 0;
        double ms = 0;
        int64_t calls = 0;
    };
    std::unique_ptr<Mtp> mtp;

    void load_mtp(const std::string& dir) {
        const int on_card = std::min(env_int("FORGE_M5_MTP_EXPERTS", 0), kExperts);
        const std::string path = dir + (hub.light && _access((dir + "/light_mtp.pack").c_str(), 0) == 0 ? "/light_mtp.pack" : "/mtp.pack");
        if (on_card <= 0 || _access(path.c_str(), 0) != 0) return;
        const double from = now_seconds();
        auto d = std::make_unique<Mtp>();
        Memory& m = hub.mem;
        M5Pack in(path, pack_fail);
        u32 meta[6] = {};
        m.take(meta, in.load<u32>(m, 6), sizeof meta);
        if (std::memcmp(meta, "FGM5MT1", 8) != 0 || meta[2] != 1u) throw std::runtime_error("bad drafter pack");
        d->hot = static_cast<int>(meta[3]);
        d->light = meta[5] != 0u;
        const auto fp8 = [&](u32*& codes, u32*& scales, size_t rows, size_t cols) {
            codes = in.load<u32>(m, rows * cols / 4u);
            scales = in.load<u32>(m, rows * cols / 128u);
        };
        for (float** p : {&d->norm_e, &d->norm_h, &d->norm, &d->attn_norm, &d->ffn_norm, &d->route_norm}) *p = in.load<float>(m, kDim);
        BlockWeights& w = d->w;
        if (d->light) {
            d->lane_in = load_lanes(in, m, kDim, 2 * kDim);
            w.qkv = load_lanes(in, m, 4096 + 512, kDim);
            w.att_out = load_lanes(in, m, kDim, 4096);
        } else {
            fp8(d->lin, d->lin_s, kDim, 2 * kDim);
            fp8(w.aq, w.aq_s, 4096, kDim);
            fp8(w.ak, w.ak_s, 256, kDim);
            fp8(w.av, w.av_s, 256, kDim);
            fp8(w.ao, w.ao_s, kDim, 4096);
        }
        w.iqn_w = in.load<float>(m, kDim);
        w.iqn_b = in.load<float>(m, kDim);
        if (d->light) w.idx_q = load_lanes(in, m, 512, kDim);
        else fp8(w.iq, w.iq_s, 512, kDim);
        w.ik = in.load<u32>(m, 128u * kDim / 2u);
        w.ikn_w = in.load<float>(m, 128);
        w.ikn_b = in.load<float>(m, 128);
        w.iwproj = in.load<u32>(m, 4u * kDim / 2u);
        if (d->light) {
            w.route = load_lanes(in, m, kExperts + kLatent, kDim);
            w.router_bias = in.load<float>(m, kExperts);
            w.exp_upnorm = in.load<float>(m, kLatent);
            w.up = load_lanes(in, m, kDim, kLatent);
            w.ffn_in = load_lanes(in, m, kExpHidden, kDim);
            w.ffn_out = load_lanes(in, m, kDim, kExpHidden);
        } else {
            w.router_gate = in.load<u32>(m, static_cast<size_t>(kExperts) * kDim / 2u);
            w.router_bias = in.load<float>(m, kExperts);
            w.exp_down = in.load<u32>(m, static_cast<size_t>(kLatent) * kDim / 2u);
            w.exp_upnorm = in.load<float>(m, kLatent);
            w.exp_up = in.load<u32>(m, static_cast<size_t>(kDim) * kLatent / 2u);
            fp8(w.sw1, w.sw1_s, kExpHidden, kDim);
            fp8(w.sw2, w.sw2_s, kDim, kExpHidden);
        }
        const size_t hot = static_cast<size_t>(d->hot);
        d->hot_ids = in.load<u32>(m, hot);
        std::vector<u32> order(kExperts), where(static_cast<size_t>(kExperts) * 2u, kNotHeld);
        m.take(order.data(), in.load<u32>(m, kExperts), order.size() * sizeof(u32));
        if (d->light) {
            d->lane_head = load_lanes(in, m, d->hot, kDim);
            if (hub.scout.codes) d->scout = build_scout(m, d->lane_head);
        } else {
            d->head = in.load<u32>(m, hot * kDim / 4u);
            d->head_s = in.load<float>(m, hot);
        }
        for (int i = 0; i < on_card; ++i) where[order[static_cast<size_t>(i)] * 2u] = where[order[static_cast<size_t>(i)] * 2u + 1u] = static_cast<u32>(i);
        w.where_tbl = m.get<u32>(where.size());
        m.put(w.where_tbl, where.data(), where.size() * sizeof(u32));
        M5Pack pa(dir + "/mtp_a.bin", pack_fail), pb(dir + "/mtp_b.bin", pack_fail);
        w.pool_a = pa.load<u32>(m, static_cast<size_t>(on_card) * (kPlaneABytes / 4u));
        w.pool_b = pb.load<u32>(m, static_cast<size_t>(on_card) * (kPlaneBBytes / 4u));

        const size_t embed_bytes = hot * kDim * 2u;
        d->h_embed = m.shared<u32>(embed_bytes / 4u);
        d->d_embed = m.shared_dev(d->h_embed);
        int fd = -1;
        if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) throw std::runtime_error("cannot open " + path);
        forge::read_span(fd, static_cast<uint64_t>(_filelengthi64(fd)) - embed_bytes, d->h_embed, embed_bytes, path.c_str());
        _close(fd);

        const size_t rows = static_cast<size_t>(kBatchMax);
        d->pool_rows = (max_ctx + kPage - 1) / kPage * kPage + kPage;
        w.pool_K = m.get_kv<u32>(static_cast<size_t>(d->pool_rows) * kKRow);
        w.pool_V = m.get_kv<u32>(static_cast<size_t>(d->pool_rows) * kKRow);
        w.pool_IK = m.get_kv<u32>((static_cast<size_t>(d->pool_rows) / static_cast<size_t>(kPage)) * static_cast<size_t>(kIKPage));
        w.cur_K = m.get<u32>(rows * kKRow);
        w.cur_V = m.get<u32>(rows * kKRow);
        w.cur_IK = m.get<u32>(rows * kIKRow);
        std::vector<u32> pages(static_cast<size_t>(d->pool_rows / kPage));
        std::iota(pages.begin(), pages.end(), 0u);
        d->pages = m.get<u32>(pages.size());
        m.put(d->pages, pages.data(), pages.size() * sizeof(u32));
        const u32 one = 1u;
        d->one = m.get<u32>(4);
        m.put(d->one, &one, sizeof one);
        d->logits = m.get<float>(hot);
        d->cat = m.get<float>(rows * 2u * kDim);
        d->x = m.get<float>(rows * kDim);
        d->xe = m.get<float>(kDim);
        d->hout = m.get<float>(kDim);
        d->h_e = m.shared<float>(rows * kDim);
        d->d_e = m.shared_dev(d->h_e);
        d->h_slots = m.shared<int>(64);
        d->d_slots = m.shared_dev(d->h_slots);
        d->h_res = m.shared<u32>(64);
        d->d_res = m.shared_dev(d->h_res);
        d->h_done = m.shared<u32>(16);
        d->d_done = m.shared_dev(d->h_done);
        mtp = std::move(d);
        std::fprintf(stderr, "hip_mistral5 drafter: %d hot ids, %d experts, %.1f s\n", mtp->hot, on_card, now_seconds() - from);
    }

    struct Draw {
        u64 seed = 0;
        float inv_t = 0.f, cut = 0.f, bar = 0.f;
        bool last = true;
    };

    void launch_mtp_step(int rows, int row0, int pos, int depth_at, int depth, const Draw& draw) {
        Mtp& d = *mtp;
        const BlockWeights& w = d.w;
        const bool first = depth_at == 0, book = hub.whole.on;
        const size_t last = static_cast<size_t>(rows - 1);
        const int at = pos + rows - 1;
        float* const x = d.x + last * kDim;
        const Side::After top = hub.here();
        hub.block = depth_at;
        hub.whole.book.guard = book && !first;
        hub.step(0);
        hub.go(rows, 256, k_rms_m5, first ? d.d_e : d.xe, d.cat, d.norm_e, kDim, rows, kDim, 2 * kDim, kNormEps);
        const Side::After word = hub.here();
        hub.from(top);
        hub.go(rows, 256, k_rms_m5, first ? hub.xa + static_cast<size_t>(row0) * kDim : d.hout, d.cat + kDim, d.norm_h, kDim, rows, kDim, 2 * kDim, kNormEps);
        hub.whole.book.guard = false;
        hub.also(word);
        if (d.light) lanes(hub, d.lane_in, d.cat, d.x, 2 * kDim, kDim, rows);
        else hub.go((kDim + 3) / 4, 128, k_gemv_fp8_m5, d.lin, d.lin_s, d.cat, d.x, kDim, 2 * kDim, rows, 2 * kDim, kDim, 0, 0, 0.f);
        Side::After mixed = hub.here();
        hub.step(1);
        hub.go(rows, 256, k_rms_m5, d.x, hub.iqin, d.attn_norm, kDim, rows, kDim, kDim, kNormEps);
        Side::After normed = hub.here();
        const float* q = hub.q;
        hub.step(3);
        if (d.light) {
            lanes(hub, w.qkv, hub.iqin, hub.q, kDim, 4096, rows, 0, hub.kv, 4096, 512);
            q += last * 4096u;
        } else if (rows == 1) {
            hub.go((4096 + 256 + 256) / 4, 128, k_gemv_fp8_qkv_m5, w.aq, w.aq_s, w.ak, w.ak_s, w.av, w.av_s,
                   hub.iqin, hub.q, hub.kv, 4096, 256, kDim, 1, kDim);
        } else {
            hub.go(256 / 4, 128, k_gemv_fp8_m5, w.ak, w.ak_s, hub.iqin, hub.kv, 256, kDim, rows, kDim, 512, 0, 0, 0.f);
            hub.go(256 / 4, 128, k_gemv_fp8_m5, w.av, w.av_s, hub.iqin, hub.kv, 256, kDim, rows, kDim, 512, 256, 0, 0.f);
        }
        const Side::After asked = hub.here();
        hub.from(normed);
        hub.go((128 / 4) + 1, 128, k_gemv_bf16_dual_m5, w.ik, w.iwproj, hub.iqin, hub.ikwv, hub.ikwv,
               128, 4, kDim, rows, kDim, 132, 0, 132, 128);
        hub.step(5);
        hub.go(rows, 256, k_ln_m5, hub.ikwv, hub.iknv, w.ikn_w, w.ikn_b, 128, rows, 132, 128, kIdxEps);
        hub.also(asked);
        hub.step(6);
        hub.go(rows, 256, k_kvstore_paged_m5, hub.kv, hub.iknv, w.cur_K, w.cur_V, w.cur_IK, w.pool_K, w.pool_V, w.pool_IK,
               d.d_slots + (first ? 0 : 16 + depth_at), rows, 512, 128, kHeadDim, kIdxDim);
        Side::After kept = hub.here();
        if (depth == 0) return;
        if (book && rows > 1) {
            hub.end_program();
            hub.begin_program(1);
            hub.block = depth_at;
            mixed = normed = kept = {};
        }

        float* const xn = hub.iqin + last * kDim;
        if (rows > 1 && !d.light) hub.go(4096 / 4, 128, k_gemv_fp8_m5, w.aq, w.aq_s, xn, hub.q, 4096, kDim, 1, kDim, 4096, 0, 0, 0.f);
        hub.from(mixed);
        hub.step(2);
        hub.go(1, 256, k_rms_m5, x, hub.rx, d.route_norm, kDim, 1, kDim, kDim, kNormEps);
        const Side::After heard = hub.here();
        if (d.light) lanes(hub, w.route, hub.rx, hub.gdv, kDim, kExperts, 1, 0, hub.lat, kExperts, kLatent);
        else hub.go(((kExperts + 3) / 4) + ((kLatent + 3) / 4), 128, k_gemv_bf16_dual_m5, w.router_gate, w.exp_down, hub.rx, hub.gdv, hub.lat,
               kExperts, kLatent, kDim, 1, kDim, kExperts, 0, kLatent, 0);
        hub.step(4);
        hub.go(1, 32, k_route<kExperts, kTopK, 1, kBatchMax, Score::Sigmoid>, hub.gdv, hub.one_xs, w.router_bias, hub.pick, hub.weight);
        launch_moe_sub<1>(hub, w, 0);
        const Side::After cooked = hub.here();

        const u32* const cur_k = w.cur_K + last * kKRow;
        const u32* const cur_v = w.cur_V + last * kKRow;
        hub.from(normed);
        if (at + 1 > kIdxTopK) {
            hub.step(3);
            hub.go(1, 256, k_ln_m5, xn, hub.xf, w.iqn_w, w.iqn_b, kDim, 1, kDim, kDim, kIdxEps);
            hub.step(5);
            if (d.light) lanes(hub, w.idx_q, hub.xf, hub.iqv, kDim, 512, 1);
            else hub.go(512 / 4, 128, k_gemv_fp8_m5, w.iq, w.iq_s, hub.xf, hub.iqv, 512, kDim, 1, kDim, 512, 0, 0, 0.f);
            hub.also(kept);
        }
        launch_dsa_index(hub, hub.iqv, hub.ikwv + last * 132u + 128u, w.pool_IK, w.cur_IK + last * kIKRow,
                         d.pages, d.one, 1, at, 132, 8);
        hub.also(kept);
        hub.step(10);
        hub.go(kAttnHeads, 256, k_attn_paged_m5, q, w.pool_K, w.pool_V, cur_k, cur_v, d.pages, hub.sel, hub.nsel, hub.ao,
               1, at, 4096, 4096, kIdxTopK, kAttnHeads, kAttnScale);
        hub.step(12);
        if (d.light) lanes(hub, w.att_out, hub.ao, hub.u, 4096, kDim, 1);
        else hub.go(kDim / 4, 128, k_gemv_fp8_m5, w.ao, w.ao_s, hub.ao, hub.u, kDim, 4096, 1, 4096, kDim, 0, 0, 0.f);
        hub.also(heard);
        hub.step(14);
        hub.go(kDim / 1024, 256, k_add_m5, x, hub.u, static_cast<const float*>(nullptr), kDim);

        hub.go(1, 256, k_rms_m5, x, hub.xf, d.ffn_norm, kDim, 1, kDim, kDim, kNormEps);
        hub.step(15);
        if (d.light) {
            lanes(hub, w.ffn_in, hub.xf, hub.hid, kDim, kExpHidden, 1, 1);
            hub.step(17);
            lanes(hub, w.ffn_out, hub.hid, hub.sh, kExpHidden, kDim, 1);
        } else {
            hub.go((kExpHidden + 3) / 4, 128, k_gemv_fp8_m5, w.sw1, w.sw1_s, hub.xf, hub.hid, kExpHidden, kDim, 1, kDim, kExpHidden, 0, 1, kRelu2Clamp);
            hub.go((kDim + 3) / 4, 128, k_gemv_fp8_m5, w.sw2, w.sw2_s, hub.hid, hub.sh, kDim, kExpHidden, 1, kExpHidden, kDim, 0, 0, 0.f);
        }
        const Side::After dense = hub.here();
        hub.from(cooked);
        hub.step(18);
        hub.go(1, 256, k_rms_m5, hub.moe_out, hub.pn, w.exp_upnorm, kLatent, 1, kLatent, kLatent, kNormEps / (kRoutedScale * kRoutedScale));
        hub.step(19);
        if (d.light) lanes(hub, w.up, hub.pn, hub.f1, kLatent, kDim, 1);
        else hub.go((kDim + 3) / 4, 128, k_gemv_bf16_m5, w.exp_up, hub.pn, hub.f1, kDim, kLatent, 1, kLatent, kDim, 0);
        hub.also(dense);
        hub.step(20);
        hub.go(kDim / 1024, 256, k_add_m5, x, hub.f1, hub.sh, kDim);
        hub.step(21);
        hub.go(1, 256, k_rms_m5, x, d.hout, d.norm, kDim, 1, kDim, kDim, kNormEps);
        hub.step(22);
        const float reach = draw.inv_t > 0.f ? std::min(12.f, -draw.cut / draw.inv_t) : 2.f;
        const bool mtp_scout = book && d.scout.codes && scouting;
        if (mtp_scout) go_scout<1>(hub, d.scout, d.lane_head, d.hout, d.logits, 1, 48, reach, 0, hub.d_tk_ids, hub.d_tk_vals, nullptr, drafts_keep_most);
        else if (d.light) lanes(hub, d.lane_head, d.hout, d.logits, kDim, d.hot, 1);
        else hub.go((d.hot + 7) / 8, 256, k_hot_head_m5, d.head, d.head_s, d.hout, d.logits, d.hot);
        hub.step(23);
        if (mtp_scout) {
            hub.go(1, 256, k_hot_pick_scout_m5, hub.d_tk_vals, hub.d_tk_ids, hub.d_tk_cnt, d.hot_ids, d.d_embed, d.xe, d.d_res + 4 * depth_at,
                   static_cast<u32>(draw.seed), static_cast<u32>(draw.seed >> 32), static_cast<u32>(at + 2), draw.inv_t, draw.cut, draft_lean,
                   draw.inv_t > 0.f ? 1 : 0, t1_surv ? 1 : 0, depth_at,
                   book ? d.d_done : nullptr, d.serial, book && !draw.last ? &hub.whole.board->stop : nullptr, draw.bar);
        } else {
            hub.go(1, 256, k_hot_pick_m5, d.logits, d.hot_ids, d.d_embed, d.xe, d.d_res + 4 * depth_at, d.hot,
                   static_cast<u32>(draw.seed), static_cast<u32>(draw.seed >> 32), static_cast<u32>(at + 2), draw.inv_t, draw.cut, draw.inv_t > 0.f ? 1 : 0,
                   book ? d.d_done : nullptr, d.serial, book && !draw.last ? &hub.whole.board->stop : nullptr, draw.bar);
        }
    }

    float draft_bars[3] = {0.5f, 0.7f, 1.f};
    float t1_bars[3] = {0.36f, 0.34f, 0.34f};
    bool lab_bars = false;

    void draft_mtp(int row0, const int32_t* next, int rows, int pos, int depth, u64 seed, float inv_t, float cut, int32_t* tokens, float* gaps,
                   std::span<const float> bars = {}, bool lit = false) {
        if (!mtp) throw std::logic_error("no drafter is loaded");
        if (rows < 1 || row0 < 0 || row0 + rows > kBatchMax || depth < 0 || depth > 8 || pos < 0 || pos + rows + depth > mtp->pool_rows) {
            throw std::invalid_argument("drafter rows or positions out of range");
        }
        const double from = now_seconds();
        double sent_at = from, asked_at = from, thought_at = from;
        unread.n = 0;
        Mtp& d = *mtp;
        if (bars.empty() && lab_bars) bars = draft_bars;
        for (int r = 0; r < rows; ++r) {
            embed.embed_row(next[r], d.h_e + static_cast<size_t>(r) * kDim);
            d.h_slots[r] = pos + r;
        }
        for (int k = 1; k < depth; ++k) d.h_slots[16 + k] = pos + rows - 1 + k;
#ifdef _WIN32
        _mm_sfence();
#endif
        hub.mem.here();
        hub.run.status = hipSuccess;
        const auto bar = [&](int k) { return bars[std::min(static_cast<size_t>(k), bars.size() - 1)]; };
        const auto draw = [&](int k) { return Draw{seed, inv_t, cut, bars.empty() ? 0.f : bar(k), k + 1 == depth || bars.empty()}; };
        const auto send = [&](bool mark) {
            if (mark) hub.go(1, 32, k_set_flag_m5, d.d_done, ++d.serial);
            check_hip(hub.run.status, "drafter launch");
            sent_at = now_seconds();
            (void)hipStreamQuery(hub.run.stream);
            asked_at = now_seconds();
        };
        const auto hear = [&] {
            if (moves && !ahead.pass_up && !moves->thought()) moves->think();
            thought_at = now_seconds();
            for (u32 spins = 1; *static_cast<volatile u32*>(d.h_done) != d.serial; ++spins) {
#ifdef _WIN32
                _mm_pause();
#endif
                if ((spins & 65535u) == 0u) {
                    const hipError_t e = hipStreamQuery(hub.run.stream);
                    if (e != hipSuccess && e != hipErrorNotReady) check_hip(e, "drafter");
                    if (now_seconds() - from > 5.0) throw std::runtime_error("the drafter did not finish in 5 s");
                }
            }
        };
        const auto told = [&](int k) {
            tokens[k] = static_cast<int32_t>(d.h_res[4 * k]);
            std::memcpy(gaps + k, d.h_res + 4 * k + 1, sizeof(float));
            const bool on = bars.empty() || gaps[k] >= bar(k);
            if (!on) std::fill(gaps + k + 1, gaps + depth, -1.f);
            return on;
        };
        if (depth > 0 && rows <= kSubBatch && !bars.empty() && whole_on && whole_ready && d.light && !launch_times.on) {
            if (lit) {
                ahead.draft_up = false;
                ++ahead.drafts;
                Side::let_go(hub.whole.draft, rows);
                raise_pass(pos + rows, [&] { return *static_cast<volatile u32*>(d.h_done) == d.serial; });
            } else {
                ++d.serial;
                hub.begin_program(rows);
                for (int k = 0; k < depth; ++k) launch_mtp_step(k ? 1 : rows, k ? 0 : row0, k ? pos + rows + k - 1 : pos, k, depth, draw(k));
                hub.end_program();
                send(false);
            }
            hear();
            for (int k = 0; k < depth && told(k); ++k) {}
            if (!hub.whole.told.empty()) {
                check_hip(hipStreamSynchronize(hub.run.stream), "drafter times");
                hub.whole.tag = 100 + rows;
                hub.note_times();
            }
        } else {
            launch_mtp_step(rows, row0, pos, 0, depth, draw(0));
            for (int k = 0; k < depth; ++k) {
                if (k + 1 == depth || !bars.empty()) {
                    send(true);
                    hear();
                    bool on = true;
                    for (int j = bars.empty() ? 0 : k; j <= k; ++j) on = told(j);
                    if (!on) break;
                }
                if (k + 1 < depth) launch_mtp_step(1, 0, pos + rows + k, k + 1, depth, draw(k + 1));
            }
            if (depth == 0) send(false);
        }
        const double took = now_seconds() - from;
        if (took > 0.5) {
            std::fprintf(stderr, "hip_mistral5 drafter held %.0f ms: %.0f to send, %.0f to ask, %.0f to plan moves, %.0f for the card\n", took * 1e3, (sent_at - from) * 1e3,
                         (asked_at - sent_at) * 1e3, (thought_at - asked_at) * 1e3, (from + took - thought_at) * 1e3);
            std::fflush(stderr);
        }
        d.ms += took * 1000.0;
        ++d.calls;
    }

    struct Unread {
        int pos = 0, n = 0;
        int rows[kBatchMax] = {};
        int32_t next[kBatchMax] = {};
    } unread;
    u64 noise_seed = 0;
    float noise_inv_t = 0.f, noise_cut = -30.f;
    int draft_depth = std::clamp(env_int("FORGE_M5_DEPTH", 3), 0, 8);

    void leave_rows(int pos, const int* rows, int n, const int32_t* tokens) {
        unread.pos = pos;
        unread.n = n;
        for (int i = 0; i < n; ++i) {
            unread.rows[i] = rows ? rows[i] : i;
            if (i) unread.next[i - 1] = tokens[unread.rows[i]];
        }
    }

    bool read_rows(int base, int32_t next, int depth, int32_t* tokens, float* gaps, std::span<const float> bars = {}) {
        Unread u = std::exchange(unread, Unread{});
        if (!mtp || u.n == 0 || u.pos + u.n != base) return false;
        u.next[u.n - 1] = next;
        for (int from = 0, to = 0; from < u.n; from = to) {
            for (to = from + 1; to < u.n && u.rows[to] == u.rows[to - 1] + 1; ++to) {}
            if (from) check_hip(hipStreamSynchronize(hub.run.stream), "drafter rows");
            draft_mtp(u.rows[from], u.next + from, to - from, u.pos + from, to == u.n ? depth : 0, noise_seed, noise_inv_t, noise_cut, tokens, gaps, bars);
        }
        return true;
    }

    int propose(int base, int32_t anchor, int most, int32_t* tokens, float* probs) {
        const int depth = mtp ? std::min({most, draft_depth, mtp->pool_rows - base}) : 0;
        float gaps[8] = {};
        int32_t found[8] = {};
        const bool use_surv = drafts_by_odds() && unread.n > 0 && unread.n <= kSubBatch;
        std::array<float, 3> cur_bars = bars_now(use_surv);
        ahead.depth = depth;
        if (draft_fits(unread, base, depth)) {
            Unread u = std::exchange(unread, Unread{});
            u.next[u.n - 1] = anchor;
            cur_bars = ahead.bars;
            draft_mtp(0, u.next, u.n, u.pos, depth, noise_seed, noise_inv_t, noise_cut, found, gaps, cur_bars, true);
        } else {
            stand_down();
            if (depth < 1 || !read_rows(base, anchor, depth, found, gaps, cur_bars)) return 0;
        }
        int n = 0;
        for (; n < depth && gaps[n] >= cur_bars[static_cast<size_t>(std::min(n, 2))]; ++n) {
            tokens[n] = found[n];
            if (use_surv) {
                float step_p = 0.5f;
                std::memcpy(&step_p, mtp->h_res + 4 * n + 3, sizeof(float));
                probs[n] = std::clamp(step_p, 0.01f, 1.f);
            } else {
                probs[n] = 1.f / (1.f + std::exp(-gaps[n]));
            }
        }
        return n;
    }

    void commit(const ForgeHipCommit& c) {
        if (c.count <= 0) return;
        if (c.count > kBatchMax) throw std::invalid_argument("commit count exceeds B=16");
        if (state_dirty) throw std::logic_error("cannot commit while GDP state is dirty");
        const double tc0 = now_seconds();
        if (keys_owed) pay();
        for (int i = 0; i < c.count; ++i) {
            const int sr = c.src_rows[i];
            if (sr < 0 || sr >= static_cast<int>(last_batch_tokens.size())) {
                throw std::out_of_range("commit src_row out of range");
            }
        }
        std::memcpy(hub.h_meta + 64, c.src_rows, static_cast<size_t>(c.count) * sizeof(int));
        for (int g = 0; g < dsa_layers; ++g)
            for (int i = 0; i < c.count; ++i) hub.h_meta[96 + g * 16 + i] = gdp_state_len + i;
#ifdef _WIN32
        _mm_sfence();
#endif
        if (dsa_layers > 0) keys_owed = c.count;
        if (gdp_layers > 0) state_at = stage_from + c.src_rows[c.count - 1];
        for (int i = 0; i < c.count; ++i) {
            committed_tokens.push_back(last_batch_tokens[static_cast<size_t>(c.src_rows[i])]);
        }
        const int prev_len = gdp_state_len;
        gdp_state_len += c.count;
        leave_rows(prev_len, c.src_rows, c.count, last_batch_tokens.data());
        if (gdp_state_len / kCkptStride > prev_len / kCkptStride) {
            stand_down();
            (void)relay.settle(5000u);
            capture_gdp_checkpoint(gdp_state_len);
        }
        ++stats.commits;
        stats.commit_ms += (now_seconds() - tc0) * 1000.0;
    }

#if FORGE_M5_KV8
    static constexpr int kCell = 64;
#else
    static constexpr int kCell = 4;
#endif
    using Chats = forge::shelf::Chats<kCell, forge::shelf::Nothing, 1024 / kCell>;
    using Chat = Chats::One;
    using Point = forge::shelf::Point;
    using Held = forge::shelf::Held;
    Chats chats;
    size_t state_bytes = 0;
    bool bare = false;

    static u64 text_of(const std::vector<int32_t>& words, int count) {
        u64 h = 0xCBF29CE484222325ull;
        for (int i = 0; i < count; ++i) h = (h ^ static_cast<u32>(words[static_cast<size_t>(i)])) * 0x100000001B3ull;
        return h;
    }

    std::vector<forge::shelf::Piece> state_pieces(uint8_t* host) {
        std::vector<forge::shelf::Piece> all;
        const auto add = [&](const Side& s, float* card, size_t floats) {
            all.push_back({card, host, floats * sizeof(float), &s == &twin, static_cast<int>(all.size())});
            host += floats * sizeof(float);
        };
        for (const Side* s : {&hub, &twin})
            for (const int bi : s->gdp_block_ids) {
                const BlockWeights& w = s->layers[static_cast<size_t>(bi)];
                add(*s, w.gdp_H, static_cast<size_t>(s->gdp_nh) * static_cast<size_t>(kGdpElems) * 4u);
                add(*s, w.gdp_S, static_cast<size_t>(s->gdp_nh) * static_cast<size_t>(kGdpVDim) * static_cast<size_t>(kGdpQkDim));
            }
        add(hub, hub.xa, static_cast<size_t>(kBatchMax) * static_cast<size_t>(kDim));
        return all;
    }

    void open_chats(const std::string& weights) {
        for (const forge::shelf::Piece& p : state_pieces(nullptr)) state_bytes += p.bytes;
        chats.part_bytes = state_bytes + sizeof(Unread);
        const auto add = [&](const BlockWeights& w) {
            for (u32* const at : {w.pool_K, w.pool_V}) chats.columns.push_back({reinterpret_cast<uint8_t*>(at), static_cast<size_t>(kCell) * kKRow * sizeof(u32), true});
#if FORGE_M5_KV8
            chats.columns.push_back({reinterpret_cast<uint8_t*>(w.pool_IK), static_cast<size_t>(kIKPage) * sizeof(u32), true});
#else
            chats.columns.push_back({reinterpret_cast<uint8_t*>(w.pool_IK), static_cast<size_t>(kCell) * kIKRow * sizeof(u32), true});
#endif
        };
        for (const int bi : hub.dsa_block_ids) add(hub.layers[static_cast<size_t>(bi)]);
        if (mtp) add(mtp->w);
        chats.stamp = Chats::Kept::layout(chats.columns, weights);
    }

    void still() {
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            check_hip(hipStreamSynchronize(s->run.stream), "waiting before a chat moves");
        }
    }

    void quiet() {
        if (queued) throw std::logic_error("a queued pass is still open");
        if (state_dirty) throw std::runtime_error("its state was lost");
        pay();
        still();
    }

    void carry(const std::vector<forge::shelf::Piece>& all, bool in) {
        if (!chats.desk) chats.desk = hub.mem.shared<uint8_t>(Chats::DESK);
        chats.carry(all, in, [&](const forge::shelf::Piece& p, uint8_t* here, size_t bytes) {
            Side& s = p.side ? twin : hub;
            s.mem.here();
            check_hip(hipMemcpyAsync(in ? p.card : here, in ? here : p.card, bytes, in ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, s.run.stream), "a chat's copy");
        }, [&] { still(); });
    }

    Held snapshot() {
        Held& end = chats.here().end;
        const int size = static_cast<int>(committed_tokens.size());
        const u64 text = text_of(committed_tokens, size);
        if (end && end->pos == size && end->tag == text) return end;
        const Held made = std::make_shared<Point>();
        made->pos = size;
        made->tag = text;
        made->parts = forge::shelf::room(chats.part_bytes);
        carry(state_pieces(made->parts.get()), false);
        std::memcpy(made->parts.get() + state_bytes, &unread, sizeof(Unread));
        return end = made;
    }

    void stow() {
        Chat& c = chats.here();
        const int size = static_cast<int>(committed_tokens.size()), upto = Chats::cells_of(size);
        c.known = unread.n && unread.pos + unread.n == size ? unread.pos : size;
        if (upto > c.stowed) chats.lift(c, upto, [&](const auto& all, bool in) { carry(all, in); });
        c.stowed = c.known / kCell;
    }

    Held best_point(int past, int upto) const {
        Held best;
        if (bare) return best;
        const auto weigh = [&](const Held& p) {
            if (p && p->pos > past && p->pos <= upto && (!best || p->pos > best->pos) && p->tag == text_of(committed_tokens, p->pos)) best = p;
        };
        weigh(chats.here().end);
        for (const Held& p : chats.marks) weigh(p);
        return best;
    }

    void stand_on(const Point& p) {
        carry(state_pieces(p.parts.get()), true);
        std::memcpy(&unread, p.parts.get() + state_bytes, sizeof(Unread));
    }

    void park() {
        const double from = now_seconds();
        const int had = static_cast<int>(committed_tokens.size()), stowed = chats.here().stowed;
        bool broken = false;
        if (had) {
            try {
                quiet();
                (void)snapshot();
                stow();
            } catch (const std::exception& e) {
                (void)hipGetLastError();
                std::fprintf(stderr, "hip_mistral5: this chat will be read again, %s\n", e.what());
                broken = true;
            }
        }
        Chat& c = chats.here();
        c.said = std::move(committed_tokens);
        committed_tokens.clear();
        c.broken = broken;
        if (broken) c.lose();
        if (had) std::fprintf(stderr, "hip_mistral5: chat %d put away, %d words, %d of them new, %.1f ms\n", chats.seat, had, had - stowed * kCell, 1e3 * (now_seconds() - from));
    }

    void bring(int position) {
        const double from = now_seconds();
        Chat c = std::exchange(chats.here(), Chat{});
        reset_states_gpu();
        const int upto = std::min(position, static_cast<int>(c.said.size()));
        if (!upto) return;
        const bool broken = std::exchange(c.broken, false);
        committed_tokens = std::move(c.said);
        chats.here() = std::move(c);
        try {
            if (broken) {
                std::fprintf(stderr, "hip_mistral5: reading %d words again\n", upto);
                bare = true;
            } else {
                chats.lower(chats.here(), Chats::cells_of(upto), [&](const auto& all, bool in) { carry(all, in); }, [](int) {});
            }
            rewind(upto, upto);
            bare = false;
        } catch (...) {
            chats.here().lose();
            bare = state_dirty = true;
            throw;
        }
        std::fprintf(stderr, "hip_mistral5: chat %d back, %d words, %.1f ms\n", chats.seat, upto, 1e3 * (now_seconds() - from));
        std::fflush(stderr);
    }

    void seat_in(int position) {
        chats.move([&] { park(); }, [&] { bring(position); });
    }

    void make_chats(int count) {
        chats.open(count);
        if (chats.many() && !chats.desk) chats.desk = hub.mem.shared<uint8_t>(Chats::DESK);
    }

    void sit(int to) { chats.sit(to); }

    void drop(int which) {
        Chat& c = chats.at(which);
        if (which == chats.seat) reset_states_gpu();
        c = {};
    }

    void mark(int place) {
        Held& to = chats.place(place);
        if (!chats.live()) {
            const Chat& c = chats.asked();
            if (c.broken || !c.end || c.end->pos != static_cast<int>(c.said.size())) throw std::runtime_error("nothing stands there to mark");
            to = c.end;
        } else {
            if (committed_tokens.empty()) throw std::runtime_error("nothing stands there to mark");
            quiet();
            to = snapshot();
        }
    }

    void back(int place) {
        const int pos = chats.marked(place)->pos;
        twice(pos, pos, [&] { align_state_to(pos); });
    }

    void put_away(int place, const std::string& path, int count) {
        Chat& c = chats.asked();
        const bool live = chats.live();
        const std::vector<int32_t>& all = live ? committed_tokens : c.said;
        if (count < 1 || count > static_cast<int>(all.size()) || c.broken) throw std::runtime_error("that chat cannot be filed");
        if (live) {
            quiet();
            stow();
        }
        chats.file(c, path, count, std::min(count, c.known) / kCell, count == static_cast<int>(all.size()));
        if (place >= 0) chats.file_point(path, *chats.to_file(place, count), all.data());
    }

    void take_out(int place, const std::string& path, int count) {
        if (place < 0 || count < 1 || count > max_ctx) throw std::runtime_error("that chat does not fit");
        Held& to = chats.place(place);
        chats.move([&] { park(); }, [] {});
        chats.here() = {};
        reset_states_gpu();
        try {
            Chat c;
            std::vector<int32_t> words;
            const Held p = chats.fetch(c, path, count, words, [&](const auto& all, bool in) { carry(all, in); }, [](int) {});
            p->tag = text_of(words, count);
            stand_on(*p);
            c.known = unread.n && unread.pos + unread.n == count ? unread.pos : count;
            c.stowed = c.filed = c.known / kCell;
            c.file = path;
            c.end = to = p;
            committed_tokens = std::move(words);
            gdp_state_len = count;
            chats.here() = std::move(c);
        } catch (...) {
            chats.here() = {};
            reset_states_gpu();
            throw;
        }
    }

    void embed_raw(int32_t token_id, float* out_hidden) const {
        if (!out_hidden) throw std::invalid_argument("null out_hidden in embed_raw");
        embed.embed_row(token_id, out_hidden);
    }
};

#endif

}

#if !defined(FORGE_LANES) && !defined(__HIP_DEVICE_COMPILE__)

namespace forge::mistral_dll {
struct Door : HipMistralEngine {
    using HipMistralEngine::HipMistralEngine;
    int enter(forge::door::Call call) {
        if (call == forge::door::Call::Change) stand_down();
        return 0;
    }
    void left() {}
    void forward(const ForgeHipBatch& b, float* logits, float* taps) { execute_pass_sync(b, logits, nullptr, 0, false, taps); }
    void forward_topk(const ForgeHipBatch& b, ForgeHipTopKRow* out, int most, float* taps) { execute_pass_sync(b, nullptr, out, most, false, taps); }
    void queue_ahead(int filled, int rows, int logits, int direct, int, int, const uint32_t* const*, int most) { HipMistralEngine::queue_ahead(filled, rows, logits, direct, most); }
    bool direct() const { return relay.channel().direct(); }
    void noise(uint64_t seed, float inv_t, float cut) {
        noise_seed = seed;
        noise_inv_t = inv_t;
        noise_cut = cut;
    }
    void quiet() { be_quiet(); }
    void lend(bool on) { lend_reader(on); }
    void show(int count, const int32_t* ids, const float* const* rows) {
        embed.pictures.clear();
        for (int i = 0; i < count; ++i) embed.pictures[ids[i]] = rows[i];
    }
    void shelve(bool out, int place, const char* path, int, const uint32_t* const*, int count) { out ? put_away(place, path, count) : take_out(place, path, count); }
    void tell(ForgeHipInfo& to) const {
        to.layers = layers;
        to.vocab = forge::mistral::kVocab;
        to.kv_heads = forge::mistral::kKvHeads;
        to.head_dim = forge::mistral::kHeadDim;
        to.rows = kBatchMax;
        to.direct_p2p = direct() ? 1 : 0;
        to.fp16_wire = fp16_wire ? 1 : 0;
        to.hub_kv_bytes = hub.mem.kv_bytes;
        to.twin_kv_bytes = twin.mem.kv_bytes;
        to.load_seconds = load_seconds;
        to.global_layers = dsa_layers;
        to.trims_lists = 1;
    }
};
}

using MistralDoor = forge::mistral_dll::Door;
FORGE_DOOR_ENGINE(MistralDoor)
FORGE_DOOR_AHEAD(MistralDoor)
FORGE_DOOR_PREFILL(MistralDoor)
FORGE_DOOR_PROPOSE(MistralDoor)
FORGE_DOOR_LEND(MistralDoor)
FORGE_DOOR_CHATS(MistralDoor)
FORGE_DOOR_DROP(MistralDoor)
FORGE_DOOR_SHOW(MistralDoor)
FORGE_DOOR_CALL(MistralDoor, forge_hip_mtp_draft, Change, next && (depth <= 0 || (out_tokens && out_gaps)), e.draft_mtp(row0, next, rows, pos, depth, seed, inv_t, cut, out_tokens, out_gaps),
                int32_t row0, const int32_t* next, int32_t rows, int32_t pos, int32_t depth, uint64_t seed, float inv_t, float cut, int32_t* out_tokens, float* out_gaps)
extern "C" FORGE_HIP_API int forge_hip_tune(void* handle, const char* name, int value) { return handle && name && static_cast<MistralDoor*>(handle)->tune(name, value) ? 0 : 1; }
FORGE_DOOR_LENT_DRAFTER("FORGE_M5_DRAFTER_DLL", L"forge_hip_mistral5_drafter.dll")

#endif
#ifndef FORGE_LANES

namespace forge::ops {
template __global__ void k_route<forge::mistral::kExperts, forge::mistral::kTopK, 1, forge::mistral_dll::kBatchMax, Score::Sigmoid>(const float*, const float*, const float*, u32*, float*);
template __global__ void k_plane_up_coal<forge::mistral::ops::M5ExpertShape, 1>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, float*);
template __global__ void k_plane_up_coal<forge::mistral::ops::M5ExpertShape, forge::mistral_dll::kSubBatch>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, float*);
template __global__ void k_plane_down_coop_coal<forge::mistral::ops::M5ExpertShape, 1, 8, false, true>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, const float*, float*);
template __global__ void k_plane_down_coop_coal<forge::mistral::ops::M5ExpertShape, 1, 8, false, false>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, const float*, float*);
template __global__ void k_plane_down_coop_coal<forge::mistral::ops::M5ExpertShape, forge::mistral_dll::kSubBatch, 8, false, true>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, const float*, float*);
template __global__ void k_plane_down_coop_coal<forge::mistral::ops::M5ExpertShape, forge::mistral_dll::kSubBatch, 8, false, false>(const PlanHead*, const PlaneCall*, const u32*, const u32*, const u32*, const float*, const float*, const float*, float*);
}

namespace forge::ops {
using ChunkShape = forge::mistral::ops::M5ExpertShape;
template __global__ decltype(k_active_columns<1>) k_active_columns<1>;
template __global__ decltype(k_active_columns<4>) k_active_columns<4>;
template __global__ decltype(k_scout_scan<1>) k_scout_scan<1>;
template __global__ decltype(k_scout_scan<4>) k_scout_scan<4>;
template __global__ decltype(k_scout_exact<forge::mistral::kDim>) k_scout_exact<forge::mistral::kDim>;
template __global__ decltype(k_lane_rows<Grid::Fp6, 1, 2>) k_lane_rows<Grid::Fp6, 1, 2>;
template __global__ decltype(k_lane_rows<Grid::Fp6, 1, 4>) k_lane_rows<Grid::Fp6, 1, 4>;
template __global__ decltype(k_lane_rows<Grid::Fp6, 1, 8>) k_lane_rows<Grid::Fp6, 1, 8>;
template __global__ decltype(k_lane_rows<Grid::Fp6, 4, 2>) k_lane_rows<Grid::Fp6, 4, 2>;
template __global__ decltype(k_lane_rows<Grid::Fp6, 4, 4>) k_lane_rows<Grid::Fp6, 4, 4>;
template __global__ decltype(k_lane_rows<Grid::Fp6, 4, 8>) k_lane_rows<Grid::Fp6, 4, 8>;
template __global__ decltype(k_lane_rows<Grid::Fp8, 1, 2>) k_lane_rows<Grid::Fp8, 1, 2>;
template __global__ decltype(k_lane_rows<Grid::Fp8, 1, 4>) k_lane_rows<Grid::Fp8, 1, 4>;
template __global__ decltype(k_lane_rows<Grid::Fp8, 1, 8>) k_lane_rows<Grid::Fp8, 1, 8>;
template __global__ decltype(k_lane_rows<Grid::Fp8, 4, 2>) k_lane_rows<Grid::Fp8, 4, 2>;
template __global__ decltype(k_lane_rows<Grid::Fp8, 4, 4>) k_lane_rows<Grid::Fp8, 4, 4>;
template __global__ decltype(k_lane_rows<Grid::Fp8, 4, 8>) k_lane_rows<Grid::Fp8, 4, 8>;
template __global__ decltype(k_chunk_gemm<LaneReader<Grid::Fp6>, Act::None>) k_chunk_gemm<LaneReader<Grid::Fp6>, Act::None>;
template __global__ decltype(k_chunk_gemm<LaneReader<Grid::Fp6>, Act::Relu2>) k_chunk_gemm<LaneReader<Grid::Fp6>, Act::Relu2>;
template __global__ decltype(k_chunk_gemm<LaneReader<Grid::Fp8>, Act::None>) k_chunk_gemm<LaneReader<Grid::Fp8>, Act::None>;
template __global__ decltype(k_chunk_gemm<LaneReader<Grid::Fp8>, Act::Relu2>) k_chunk_gemm<LaneReader<Grid::Fp8>, Act::Relu2>;
template __global__ void k_chunk_gemm<Bf16Rows, Act::None>(const u32*, const u32*, const u32*, const float*, float*, int, int, int, int, int, int, int, int, float);
template __global__ void k_chunk_gemm<E4m3Rows, Act::None>(const u32*, const u32*, const u32*, const float*, float*, int, int, int, int, int, int, int, int, float);
template __global__ void k_chunk_gemm<E4m3Rows, Act::Relu2>(const u32*, const u32*, const u32*, const float*, float*, int, int, int, int, int, int, int, int, float);
template __global__ void k_chunk_group<forge::mistral::kExperts, forge::mistral::kTopK>(const u32*, const u32*, ChunkHead*, ChunkRun*, u32*, u32*, int, int);
template __global__ void k_chunk_up<ChunkShape, Act::Relu2>(const ChunkHead*, const ChunkRun*, const u32*, const u32*, const u32*, const u32*, const float*, u32*, int, int, float);
template __global__ void k_chunk_gather<forge::mistral::kLatent>(const u32*, const ChunkHead*, const u32*, u32*, int, int, int);
template __global__ void k_chunk_down<ChunkShape>(const ChunkHead*, const ChunkRun*, const u32*, const u32*, const u32*, const u32*, float*, int, int);
template __global__ void k_chunk_sum<forge::mistral::kLatent, forge::mistral::kTopK>(const u32*, const float*, const float*, float*, int, int, int);
}

namespace forge::mistral_dll {
template __global__ decltype(k_chunk_wide_post<forge::ops::Grid::Fp6>) k_chunk_wide_post<forge::ops::Grid::Fp6>;
template __global__ decltype(k_chunk_wide_post<forge::ops::Grid::Fp8>) k_chunk_wide_post<forge::ops::Grid::Fp8>;
}

namespace forge::mistral::ops {
template __global__ decltype(k_turn_chunk<false>) k_turn_chunk<false>;
template __global__ decltype(k_turn_chunk<true>) k_turn_chunk<true>;
template __global__ decltype(k_chunk_wide<forge::ops::Grid::Fp6, Act::None>) k_chunk_wide<forge::ops::Grid::Fp6, Act::None>;
template __global__ decltype(k_chunk_wide<forge::ops::Grid::Fp6, Act::Relu2>) k_chunk_wide<forge::ops::Grid::Fp6, Act::Relu2>;
template __global__ decltype(k_chunk_wide<forge::ops::Grid::Fp8, Act::None>) k_chunk_wide<forge::ops::Grid::Fp8, Act::None>;
template __global__ decltype(k_chunk_wide<forge::ops::Grid::Fp8, Act::Relu2>) k_chunk_wide<forge::ops::Grid::Fp8, Act::Relu2>;
template __global__ decltype(k_pass_m5<1>) k_pass_m5<1>;
template __global__ decltype(k_pass_m5<forge::mistral_dll::kSubBatch>) k_pass_m5<forge::mistral_dll::kSubBatch>;
template __global__ decltype(k_plan_and_quant_m5<kExperts, kTopK, 1>) k_plan_and_quant_m5<kExperts, kTopK, 1>;
template __global__ decltype(k_plan_and_quant_m5<kExperts, kTopK, forge::mistral_dll::kSubBatch>) k_plan_and_quant_m5<kExperts, kTopK, forge::mistral_dll::kSubBatch>;
template __global__ void k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>(const float*, const float*, const float*, const float*, float*, float*, const float*, const float*, const float*, float*, int, int, int, int, int, float);
template __global__ void k_gdp_tree_m5<kGdpQkDim, kGdpVDim, kGdpSteps>(const float*, const float*, const float*, const float*, float*, float*, const u32*, const float*, const float*, const float*, float*, int, int, int, int, int, int, int, float);
}

#endif
