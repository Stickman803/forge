#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bitplane.hpp"
#include "expert_pool.hpp"
#include "hip_mover.hpp"
#include "store.hpp"

namespace forge {

enum class PlaneMode : int {
    AOnly = 0,
    AB = 1
};

struct LayerSliceDesc {
    int card_1based = 1;
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    const uint8_t* ram_ptr = nullptr;
};

struct LayerDesc {
    std::vector<LayerSliceDesc> slices;
};

struct LayerSliceView {
    int card_1based = 1;
    void* dev_ptr = nullptr;
    uint64_t bytes = 0;
};

struct LayerView {
    int layer = -1;
    int ring_slot = -1;
    std::vector<LayerSliceView> slices;
};

struct LayerRingStats {
    uint64_t layers_acquired = 0;
    uint64_t nvme_bytes = 0;
    uint64_t ram_hit_bytes = 0;
    uint64_t h2d_bytes = 0;
    double nvme_wait_us = 0.0;
    double h2d_wait_us = 0.0;
};

class LayerRing {
  public:
    LayerRing(HipCopyEngine& engine,
              std::vector<LayerDesc> layers,
              int vram_depth = 2,
              Disk* disk = nullptr,
              int ram_depth = 0)
        : engine_(engine),
          layers_(std::move(layers)),
          vram_depth_(std::max(2, vram_depth)),
          disk_(disk),
          ram_depth_(ram_depth > 0 ? std::max(ram_depth, vram_depth_) : vram_depth_) {
        if (layers_.empty()) throw std::invalid_argument("LayerRing requires at least one layer");
        const int nc = engine_.card_count();
        card_max_bytes_.assign(size_t(nc), 0);
        for (const auto& ld : layers_) {
            if (ld.slices.empty()) throw std::invalid_argument("LayerDesc has no slices");
            std::vector<uint64_t> per_card(size_t(nc), 0);
            for (const auto& s : ld.slices) {
                if (s.card_1based < 1 || s.card_1based > nc) throw std::out_of_range("layer slice card out of range");
                per_card[size_t(s.card_1based - 1)] += s.bytes;
                if (disk_ && !s.ram_ptr) {
                    if ((s.file_offset % 4096ull) != 0 || (s.bytes % 4096ull) != 0) {
                        throw std::invalid_argument("LayerRing NVMe slice must be 4096-byte aligned");
                    }
                    if (s.bytes > (std::numeric_limits<uint32_t>::max)()) {
                        throw std::invalid_argument("LayerRing NVMe slice exceeds uint32_t");
                    }
                }
            }
            for (int ci = 0; ci < nc; ++ci) {
                card_max_bytes_[size_t(ci)] = std::max(card_max_bytes_[size_t(ci)], per_card[size_t(ci)]);
            }
        }
        vram_slots_.resize(size_t(vram_depth_));
        for (int r = 0; r < vram_depth_; ++r) {
            vram_slots_[size_t(r)].card_ptrs.resize(size_t(nc), nullptr);
            vram_slots_[size_t(r)].card_events.resize(size_t(nc));
            for (int ci = 0; ci < nc; ++ci) {
                if (card_max_bytes_[size_t(ci)] > 0) {
                    vram_slots_[size_t(r)].card_ptrs[size_t(ci)] = engine_.alloc_device(ci, size_t(card_max_bytes_[size_t(ci)]));
                }
                vram_slots_[size_t(r)].card_events[size_t(ci)] = engine_.create_event(ci);
            }
        }
        if (disk_) {
            size_t max_nvme_total = 0;
            for (const auto& ld : layers_) {
                uint64_t sum = 0;
                for (const auto& s : ld.slices) {
                    if (!s.ram_ptr && s.bytes > 0) sum += s.bytes;
                }
                max_nvme_total = std::max(max_nvme_total, size_t(sum));
            }
            const size_t slot_bytes = (max_nvme_total + 4095ull) & ~4095ull;
            if (slot_bytes > 0) {
                ram_arena_.emplace(slot_bytes, ram_depth_);
                std::vector<int> all_slots(static_cast<size_t>(ram_depth_));
                std::iota(all_slots.begin(), all_slots.end(), 0);
                if (int(ram_arena_->open(all_slots)) != ram_depth_) {
                    throw std::runtime_error("LayerRing could not VirtualLock RAM ring slots");
                }
                ram_slots_.resize(size_t(ram_depth_));
                for (int r = 0; r < ram_depth_; ++r) {
                    ram_slots_[size_t(r)].states.reserve(8);
                }
            }
        }
    }

    LayerRing(const LayerRing&) = delete;
    LayerRing& operator=(const LayerRing&) = delete;

    ~LayerRing() {
        const int nc = engine_.card_count();
        for (int ci = 0; ci < nc; ++ci) engine_.sync_card(ci);
        for (auto& rs : ram_slots_) {
            for (size_t k = 0; k < rs.used_states; ++k) {
                rs.states[k]->wait(FROM_DISK, std::memory_order_acquire);
            }
        }
        for (auto& vs : vram_slots_) {
            for (int ci = 0; ci < nc; ++ci) {
                engine_.destroy_event(ci, vs.card_events[size_t(ci)]);
                if (vs.card_ptrs[size_t(ci)]) engine_.free_device(ci, vs.card_ptrs[size_t(ci)]);
            }
        }
    }

    int layers() const { return int(layers_.size()); }
    int depth() const { return vram_depth_; }
    const LayerRingStats& stats() const { return stats_; }

    void prefetch(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= int(layers_.size())) return;
        const LayerDesc& ld = layers_[size_t(layer_idx)];
        bool needs_disk = false;
        for (const auto& s : ld.slices) {
            if (disk_ && !s.ram_ptr && s.bytes > 0) needs_disk = true;
        }
        const int vslot = layer_idx % vram_depth_;
        VramSlot& vs = vram_slots_[size_t(vslot)];
        if (vs.loaded_layer == layer_idx && (vs.nvme_started || vs.h2d_started)) return;
        if (vs.in_use || vs.loaded_layer >= 0) {
            if (needs_disk && ram_depth_ > vram_depth_ && ram_arena_) {
                const int rslot = layer_idx % ram_depth_;
                RamSlot& rs = ram_slots_[size_t(rslot)];
                if (rs.owner_layer < 0) {
                    start_ram_read(layer_idx, ld, rslot);
                }
            }
            return;
        }

        vs.loaded_layer = layer_idx;
        vs.nvme_started = false;
        vs.h2d_started = false;
        vs.ram_slot = -1;
        vs.slice_offsets.assign(ld.slices.size(), 0);
        vs.slice_card_offs.assign(ld.slices.size(), 0);

        std::vector<uint64_t> card_cursor(size_t(engine_.card_count()), 0);
        for (size_t i = 0; i < ld.slices.size(); ++i) {
            const int ci = ld.slices[i].card_1based - 1;
            vs.slice_card_offs[i] = card_cursor[size_t(ci)];
            card_cursor[size_t(ci)] += ld.slices[i].bytes;
        }

        if (needs_disk) {
            const int rslot = layer_idx % ram_depth_;
            RamSlot& rs = ram_slots_[size_t(rslot)];
            if (rs.owner_layer != layer_idx) {
                start_ram_read(layer_idx, ld, rslot);
            }
            vs.slice_offsets = rs.slice_offsets;
            vs.ram_slot = rslot;
            vs.nvme_started = true;
        } else {
            for (const auto& s : ld.slices) stats_.ram_hit_bytes += s.bytes;
            submit_h2d_for_slot(vs, ld, nullptr);
        }
    }

    void prefetch_ahead(int from_layer, int count = -1) {
        const int lim = count < 0 ? std::max(vram_depth_, ram_depth_) : std::min(count, std::max(vram_depth_, ram_depth_));
        for (int k = 0; k < lim; ++k) {
            const int l = from_layer + k;
            if (l < int(layers_.size())) prefetch(l);
        }
    }

    LayerView acquire(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= int(layers_.size())) throw std::out_of_range("layer_idx out of range");
        prefetch(layer_idx);
        const int vslot = layer_idx % vram_depth_;
        VramSlot& vs = vram_slots_[size_t(vslot)];
        if (vs.loaded_layer != layer_idx) {
            throw std::runtime_error("VRAM ring slot collision for layer " + std::to_string(layer_idx));
        }
        const LayerDesc& ld = layers_[size_t(layer_idx)];
        if (vs.nvme_started && !vs.h2d_started) {
            const auto t0 = std::chrono::steady_clock::now();
            RamSlot& rs = ram_slots_[size_t(vs.ram_slot)];
            bool any_failed = false;
            for (size_t k = 0; k < rs.used_states; ++k) {
                rs.states[k]->wait(FROM_DISK, std::memory_order_acquire);
                if (rs.states[k]->load(std::memory_order_acquire) == FAILED) any_failed = true;
            }
            const auto t1 = std::chrono::steady_clock::now();
            stats_.nvme_wait_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (any_failed) {
                throw std::runtime_error("LayerRing NVMe read failed for layer " + std::to_string(layer_idx));
            }
            submit_h2d_for_slot(vs, ld, ram_arena_->at(vs.ram_slot));
        }
        if (vs.h2d_started) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int ci = 0; ci < engine_.card_count(); ++ci) {
                if (vs.card_used[size_t(ci)]) engine_.wait_event(ci, vs.card_events[size_t(ci)]);
            }
            const auto t1 = std::chrono::steady_clock::now();
            stats_.h2d_wait_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        vs.in_use = true;
        stats_.layers_acquired += 1;

        LayerView view;
        view.layer = layer_idx;
        view.ring_slot = vslot;
        view.slices.reserve(ld.slices.size());
        for (size_t i = 0; i < ld.slices.size(); ++i) {
            const int ci = ld.slices[i].card_1based - 1;
            uint8_t* ptr = vs.card_ptrs[size_t(ci)] ? (static_cast<uint8_t*>(vs.card_ptrs[size_t(ci)]) + vs.slice_card_offs[i]) : nullptr;
            view.slices.push_back({ld.slices[i].card_1based, ptr, ld.slices[i].bytes});
        }
        return view;
    }

    void release(int layer_idx, std::span<const HipEventHandle> compute_done_events = {}) {
        if (layer_idx < 0 || layer_idx >= int(layers_.size())) return;
        const int vslot = layer_idx % vram_depth_;
        VramSlot& vs = vram_slots_[size_t(vslot)];
        if (vs.loaded_layer != layer_idx) return;
        for (size_t i = 0; i < compute_done_events.size() && int(i) < engine_.card_count(); ++i) {
            if (compute_done_events[i]) engine_.wait_event_on_h2d(int(i), compute_done_events[i]);
        }
        if (vs.ram_slot >= 0) {
            RamSlot& rs = ram_slots_[size_t(vs.ram_slot)];
            for (size_t k = 0; k < rs.used_states; ++k) {
                rs.states[k]->wait(FROM_DISK, std::memory_order_acquire);
            }
            rs.used_states = 0;
            rs.owner_layer = -1;
            vs.ram_slot = -1;
        }
        vs.in_use = false;
        vs.loaded_layer = -1;
        vs.nvme_started = false;
        vs.h2d_started = false;
        vs.card_used.clear();
    }

    void pump() {
        for (auto& vs : vram_slots_) {
            if (!vs.nvme_started || vs.h2d_started || vs.loaded_layer < 0) continue;
            RamSlot& rs = ram_slots_[size_t(vs.ram_slot)];
            bool ready = true;
            for (size_t k = 0; k < rs.used_states; ++k) {
                const int v = rs.states[k]->load(std::memory_order_acquire);
                if (v == FAILED) throw std::runtime_error("LayerRing NVMe read failed during pump");
                if (v == FROM_DISK) ready = false;
            }
            if (ready) {
                submit_h2d_for_slot(vs, layers_[size_t(vs.loaded_layer)], ram_arena_->at(vs.ram_slot));
            }
        }
    }

  private:
    struct RamSlot {
        int owner_layer = -1;
        size_t used_states = 0;
        std::vector<size_t> slice_offsets;
        std::vector<std::unique_ptr<std::atomic<int>>> states;
    };

    void start_ram_read(int layer_idx, const LayerDesc& ld, int rslot) {
        RamSlot& rs = ram_slots_[size_t(rslot)];
        for (size_t k = 0; k < rs.used_states; ++k) {
            rs.states[k]->wait(FROM_DISK, std::memory_order_acquire);
        }
        rs.owner_layer = layer_idx;
        rs.used_states = 0;
        rs.slice_offsets.assign(ld.slices.size(), 0);
        uint8_t* base = ram_arena_->at(rslot);
        size_t cursor = 0;
        for (size_t i = 0; i < ld.slices.size(); ++i) {
            const auto& s = ld.slices[i];
            if (!s.ram_ptr && s.bytes > 0) {
                rs.slice_offsets[i] = cursor;
                if (rs.used_states == rs.states.size()) {
                    rs.states.push_back(std::make_unique<std::atomic<int>>(FROM_DISK));
                } else {
                    rs.states[rs.used_states]->store(FROM_DISK, std::memory_order_relaxed);
                }
                std::atomic<int>* st = rs.states[rs.used_states].get();
                ++rs.used_states;
                try {
                    disk_->read({s.file_offset, base + cursor, uint32_t(s.bytes), st}, false);
                } catch (...) {
                    st->store(FAILED, std::memory_order_release);
                    rs.owner_layer = -1;
                    throw;
                }
                stats_.nvme_bytes += s.bytes;
                cursor += size_t(s.bytes);
            } else if (s.ram_ptr && s.bytes > 0) {
                stats_.ram_hit_bytes += s.bytes;
            }
        }
    }

    struct VramSlot {
        int loaded_layer = -1;
        int ram_slot = -1;
        bool nvme_started = false;
        bool h2d_started = false;
        bool in_use = false;
        std::vector<void*> card_ptrs;
        std::vector<HipEventHandle> card_events;
        std::vector<uint8_t> card_used;
        std::vector<size_t> slice_offsets;
        std::vector<uint64_t> slice_card_offs;
    };

    void submit_h2d_for_slot(VramSlot& vs, const LayerDesc& ld, const uint8_t* ram_base) {
        const int nc = engine_.card_count();
        vs.card_used.assign(size_t(nc), 0);
        for (size_t i = 0; i < ld.slices.size(); ++i) {
            const auto& s = ld.slices[i];
            if (s.bytes == 0) continue;
            const int ci = s.card_1based - 1;
            const uint8_t* src = s.ram_ptr ? s.ram_ptr : (ram_base + vs.slice_offsets[i]);
            uint8_t* dst = static_cast<uint8_t*>(vs.card_ptrs[size_t(ci)]) + vs.slice_card_offs[i];
            engine_.upload_chunked_async(ci, dst, src, size_t(s.bytes), vs.card_events[size_t(ci)]);
            vs.card_used[size_t(ci)] = 1;
            stats_.h2d_bytes += s.bytes;
        }
        vs.h2d_started = true;
    }

    HipCopyEngine& engine_;
    std::vector<LayerDesc> layers_;
    int vram_depth_ = 2;
    Disk* disk_ = nullptr;
    int ram_depth_ = 2;
    std::vector<uint64_t> card_max_bytes_;
    std::optional<Arena> ram_arena_;
    std::vector<RamSlot> ram_slots_;
    std::vector<VramSlot> vram_slots_;
    LayerRingStats stats_{};
};

struct ExpertStreamConfig {
    int experts = 0;
    int planes = 2;
    std::array<size_t, 2> plane_bytes{0, 0};
    uint64_t a_at = 0;
    uint64_t b_at = 0;
    uint64_t a_stride = 0;
    uint64_t b_stride = 0;
    std::vector<int> card_ring_slots;
    int ram_cache_slots = 64;
    int ring_banks = 2;
    bool urgent_shard_only = false;
};

struct StagedExpert {
    int expert = -1;
    int card_1based = 0;
    int ring_slot = -1;
    void* dev_a = nullptr;
    void* dev_b = nullptr;
    bool has_b = false;
    bool resident = false;
};

struct ExpertStreamStats {
    uint64_t waves_submitted = 0;
    uint64_t resident_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t nvme_misses = 0;
    uint64_t nvme_bytes = 0;
    uint64_t h2d_bytes = 0;
    uint64_t plane_b_skipped = 0;
};

class ExpertStream {
  public:
    ExpertStream(HipCopyEngine& engine, Disk& disk, const ExpertStreamConfig& cfg)
        : engine_(engine), disk_(disk), cfg_(cfg) {
        if (cfg_.planes < 1 || cfg_.planes > 2) throw std::invalid_argument("ExpertStream expects 1 or 2 planes");
        if (cfg_.card_ring_slots.size() != size_t(engine_.card_count())) {
            throw std::invalid_argument("ExpertStream card_ring_slots mismatch");
        }
        if (cfg_.ring_banks < 1) cfg_.ring_banks = 1;
        cfg_.ram_cache_slots = std::max(1, cfg_.ram_cache_slots);
        for (int p = 0; p < cfg_.planes; ++p) {
            if (cfg_.plane_bytes[size_t(p)] % 4096ull != 0) {
                throw std::invalid_argument("ExpertStream plane_bytes must be 4096-byte aligned");
            }
            if (cfg_.plane_bytes[size_t(p)] > (std::numeric_limits<uint32_t>::max)()) {
                throw std::invalid_argument("ExpertStream plane_bytes exceeds uint32_t");
            }
            const uint64_t stride = p ? cfg_.b_stride : cfg_.a_stride;
            if (stride < cfg_.plane_bytes[size_t(p)] || stride % 4096ull != 0) {
                throw std::invalid_argument("ExpertStream plane stride must be >= plane_bytes and 4096-byte aligned");
            }
            const int ram_n = cfg_.ram_cache_slots;
            ram_arena_[p].emplace(cfg_.plane_bytes[size_t(p)], ram_n);
            std::vector<int> slots(static_cast<size_t>(ram_n));
            std::iota(all_slots(slots).begin(), all_slots(slots).end(), 0);
            if (int(ram_arena_[p]->open(slots)) != ram_n) {
                throw std::runtime_error("ExpertStream failed to VirtualLock RAM cache");
            }
            ram_state_[p] = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(ram_n));
            ram_owner_[p].assign(size_t(ram_n), -1);
            ram_stamp_[p].assign(size_t(ram_n), 0);
            ram_pins_[p].assign(size_t(ram_n), 0);
            for (int s = 0; s < ram_n; ++s) ram_state_[p][size_t(s)].store(FULL, std::memory_order_relaxed);
        }

        const int nc = engine_.card_count();
        dev_ring_.resize(size_t(nc), {nullptr, nullptr});
        for (int ci = 0; ci < nc; ++ci) {
            const int per_bank = cfg_.card_ring_slots[size_t(ci)];
            if (per_bank <= 0) continue;
            const int total_slots = per_bank * cfg_.ring_banks;
            for (int p = 0; p < cfg_.planes; ++p) {
                dev_ring_[size_t(ci)][p] = engine_.alloc_device(ci, size_t(total_slots) * cfg_.plane_bytes[size_t(p)]);
            }
        }

        struct WeightedSlot {
            double pos;
            int card_idx;
            int local_slot;
        };
        std::vector<WeightedSlot> order;
        for (int ci = 0; ci < nc; ++ci) {
            const int n = cfg_.card_ring_slots[size_t(ci)];
            for (int s = 0; s < n; ++s) {
                order.push_back({(double(s) + 0.5) / double(n), ci, s});
            }
        }
        std::sort(order.begin(), order.end(), [](const WeightedSlot& a, const WeightedSlot& b) {
            if (a.pos != b.pos) return a.pos < b.pos;
            return a.card_idx < b.card_idx;
        });
        if (order.empty()) throw std::invalid_argument("ExpertStream total ring capacity must be > 0");
        for (const auto& ws : order) dispatch_order_.push_back({ws.card_idx, ws.local_slot});

        bank_in_use_.assign(size_t(cfg_.ring_banks), false);
    }

    ExpertStream(const ExpertStream&) = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    ~ExpertStream() {
        for (int ci = 0; ci < engine_.card_count(); ++ci) engine_.sync_card(ci);
        for (int p = 0; p < cfg_.planes; ++p) {
            for (int s = 0; s < cfg_.ram_cache_slots; ++s) {
                ram_state_[p][size_t(s)].wait(FROM_DISK, std::memory_order_acquire);
            }
        }
        for (auto& kv : pending_waves_) {
            for (auto& it : kv.second.items) {
                for (int p = 0; p < cfg_.planes; ++p) {
                    if (it.ev[p]) engine_.destroy_event(it.card_idx, it.ev[p]);
                    engine_.release_stage(it.ticket[p]);
                }
            }
        }
        for (int ci = 0; ci < engine_.card_count(); ++ci) {
            for (int p = 0; p < cfg_.planes; ++p) {
                if (dev_ring_[size_t(ci)][p]) engine_.free_device(ci, dev_ring_[size_t(ci)][p]);
            }
        }
    }

    size_t bank_capacity() const { return dispatch_order_.size(); }
    ExpertStreamStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    uint64_t submit_wave(std::span<const int> experts,
                         const uint8_t* want_both = nullptr,
                         const int* resident_place = nullptr,
                         const int* resident_slot = nullptr,
                         int preferred_bank = -1) {
        std::vector<std::pair<int, bool>> unique;
        unique.reserve(experts.size());
        std::unordered_map<int, size_t> seen;
        for (size_t i = 0; i < experts.size(); ++i) {
            const int e = experts[i];
            if (e < 0 || (cfg_.experts > 0 && e >= cfg_.experts)) throw std::out_of_range("expert id out of range");
            const bool both = (cfg_.planes > 1) && (!want_both || want_both[i] != 0);
            auto it = seen.find(e);
            if (it == seen.end()) {
                seen[e] = unique.size();
                unique.push_back({e, both});
            } else if (both) {
                unique[it->second].second = true;
            }
        }

        uint64_t wid = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            int bank = preferred_bank;
            if (bank < 0) {
                for (int b = 0; b < cfg_.ring_banks; ++b) {
                    if (!bank_in_use_[size_t(b)]) {
                        bank = b;
                        break;
                    }
                }
            }
            if (bank < 0 || bank >= cfg_.ring_banks || bank_in_use_[size_t(bank)]) {
                throw std::runtime_error("no free ExpertStream ring bank");
            }
            bank_in_use_[size_t(bank)] = true;

            Wave wave;
            wave.id = next_wave_id_++;
            wave.bank = bank;
            const auto rollback = [&]() {
                for (auto& wi : wave.items) {
                    if (wi.out.resident) continue;
                    for (int p = 0; p < cfg_.planes; ++p) {
                        if (wi.ram_slot[p] >= 0) --ram_pins_[p][size_t(wi.ram_slot[p])];
                    }
                }
                bank_in_use_[size_t(bank)] = false;
            };

            size_t cold_idx = 0;
            try {
                for (const auto& [e, need_b] : unique) {
                    const int place = resident_place ? resident_place[e] : SSD;
                    if (place > RAM) {
                        stats_.resident_hits += 1;
                        WaveItem item;
                        item.out.expert = e;
                        item.out.card_1based = place;
                        item.out.ring_slot = resident_slot ? resident_slot[e] : -1;
                        item.out.has_b = need_b;
                        item.out.resident = true;
                        wave.items.push_back(std::move(item));
                        continue;
                    }
                    if (cold_idx >= dispatch_order_.size()) {
                        throw std::runtime_error("cold experts in wave exceed ring bank capacity");
                    }
                    const auto [ci, local_slot] = dispatch_order_[cold_idx++];
                    const int global_slot = bank * cfg_.card_ring_slots[size_t(ci)] + local_slot;
                    WaveItem item;
                    item.card_idx = ci;
                    item.out.expert = e;
                    item.out.card_1based = ci + 1;
                    item.out.ring_slot = global_slot;
                    item.out.has_b = need_b;
                    item.out.resident = false;
                    item.out.dev_a = static_cast<uint8_t*>(dev_ring_[size_t(ci)][0]) + size_t(global_slot) * cfg_.plane_bytes[0];
                    if (cfg_.planes > 1 && need_b) {
                        item.out.dev_b = static_cast<uint8_t*>(dev_ring_[size_t(ci)][1]) + size_t(global_slot) * cfg_.plane_bytes[1];
                    } else if (cfg_.planes > 1) {
                        stats_.plane_b_skipped += 1;
                    }
                    for (int p = 0; p < cfg_.planes; ++p) {
                        if (p == 1 && !need_b) continue;
                        const int rs = fetch_to_ram_locked(e, p, lk);
                        item.ram_slot[p] = rs;
                    }
                    wave.items.push_back(std::move(item));
                }
            } catch (...) {
                rollback();
                throw;
            }

            wid = wave.id;
            pending_waves_.emplace(wid, std::move(wave));
            stats_.waves_submitted += 1;
        }
        pump();
        return wid;
    }

    void pump() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : pending_waves_) {
            for (auto& item : kv.second.items) {
                if (item.out.resident) continue;
                for (int p = 0; p < cfg_.planes; ++p) {
                    if (item.ram_slot[p] < 0 || item.h2d_submitted[p] || item.h2d_in_flight[p]) continue;
                    const int st = ram_state_[p][size_t(item.ram_slot[p])].load(std::memory_order_acquire);
                    if (st == FAILED) throw std::runtime_error("ExpertStream NVMe read failed");
                    if (st != FULL) continue;
                    auto ticket = engine_.try_acquire_stage(item.card_idx);
                    if (!ticket) continue;
                    const uint8_t* src = ram_arena_[p]->at(item.ram_slot[p]);
                    const size_t bytes = cfg_.plane_bytes[size_t(p)];
                    void* dst = p ? item.out.dev_b : item.out.dev_a;
                    if (bytes <= ticket->bytes) {
                        std::memcpy(ticket->ptr, src, bytes);
                        HipEventHandle ev = engine_.create_event(item.card_idx);
                        try {
                            engine_.submit_h2d_managed(item.card_idx, dst, *ticket, bytes, ev);
                        } catch (...) {
                            engine_.destroy_event(item.card_idx, ev);
                            engine_.release_stage(*ticket);
                            throw;
                        }
                        item.ev[p] = std::move(ev);
                        item.h2d_submitted[p] = true;
                        stats_.h2d_bytes += bytes;
                    } else {
                        engine_.release_stage(*ticket);
                    }
                }
            }
        }
    }

    std::vector<StagedExpert> acquire_wave(uint64_t wave_id) {
        struct PendingUpload {
            size_t item_idx;
            int plane;
            int card_idx;
            int ram_slot;
            void* dst;
            size_t bytes;
        };
        std::vector<PendingUpload> uploads;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = pending_waves_.find(wave_id);
            if (it == pending_waves_.end()) throw std::out_of_range("unknown wave_id");
            Wave& w = it->second;
            for (size_t idx = 0; idx < w.items.size(); ++idx) {
                auto& item = w.items[idx];
                if (item.out.resident) continue;
                for (int p = 0; p < cfg_.planes; ++p) {
                    if (item.ram_slot[p] < 0 || item.h2d_submitted[p] || item.h2d_in_flight[p]) continue;
                    item.h2d_in_flight[p] = true;
                    uploads.push_back({idx, p, item.card_idx, item.ram_slot[p], p ? item.out.dev_b : item.out.dev_a, cfg_.plane_bytes[size_t(p)]});
                }
            }
        }

        for (const auto& u : uploads) {
            ram_state_[u.plane][size_t(u.ram_slot)].wait(FROM_DISK, std::memory_order_acquire);
            if (ram_state_[u.plane][size_t(u.ram_slot)].load(std::memory_order_acquire) == FAILED) {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = pending_waves_.find(wave_id);
                if (it != pending_waves_.end() && u.item_idx < it->second.items.size()) {
                    it->second.items[u.item_idx].h2d_in_flight[u.plane] = false;
                }
                throw std::runtime_error("ExpertStream NVMe read failed");
            }
            const uint8_t* src = ram_arena_[u.plane]->at(u.ram_slot);
            HipEventHandle ev = engine_.create_event(u.card_idx);
            try {
                engine_.upload_chunked_async(u.card_idx, u.dst, src, u.bytes, ev);
            } catch (...) {
                engine_.destroy_event(u.card_idx, ev);
                std::lock_guard<std::mutex> lk(mu_);
                auto it = pending_waves_.find(wave_id);
                if (it != pending_waves_.end() && u.item_idx < it->second.items.size()) {
                    it->second.items[u.item_idx].h2d_in_flight[u.plane] = false;
                }
                throw;
            }
            std::lock_guard<std::mutex> lk(mu_);
            auto it = pending_waves_.find(wave_id);
            if (it != pending_waves_.end() && u.item_idx < it->second.items.size()) {
                auto& item = it->second.items[u.item_idx];
                item.ev[u.plane] = std::move(ev);
                item.h2d_submitted[u.plane] = true;
                item.h2d_in_flight[u.plane] = false;
                stats_.h2d_bytes += u.bytes;
            } else {
                engine_.wait_event(u.card_idx, ev);
                engine_.destroy_event(u.card_idx, ev);
            }
        }

        struct WaitItem {
            int card_idx;
            HipEventHandle ev;
            HipCopyEngine::StageTicket ticket;
        };
        std::vector<WaitItem> waits;
        std::vector<StagedExpert> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = pending_waves_.find(wave_id);
            if (it == pending_waves_.end()) throw std::out_of_range("unknown wave_id");
            Wave& w = it->second;
            out.reserve(w.items.size());
            for (auto& item : w.items) {
                if (!item.out.resident) {
                    for (int p = 0; p < cfg_.planes; ++p) {
                        if (item.ev[p] || item.ticket[p].slot_idx >= 0) {
                            waits.push_back({item.card_idx, std::move(item.ev[p]), item.ticket[p]});
                            item.ticket[p] = {};
                        }
                    }
                }
                out.push_back(item.out);
            }
        }
        for (auto& wi : waits) {
            if (wi.ev) {
                engine_.wait_event(wi.card_idx, wi.ev);
                engine_.destroy_event(wi.card_idx, wi.ev);
            }
            engine_.release_stage(wi.ticket);
        }
        return out;
    }

    void release_wave(uint64_t wave_id, std::span<const HipEventHandle> compute_done_events = {}) {
        for (size_t i = 0; i < compute_done_events.size() && int(i) < engine_.card_count(); ++i) {
            if (compute_done_events[i]) engine_.wait_event_on_h2d(int(i), compute_done_events[i]);
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = pending_waves_.find(wave_id);
        if (it == pending_waves_.end()) return;
        Wave& w = it->second;
        for (auto& item : w.items) {
            if (item.out.resident) continue;
            for (int p = 0; p < cfg_.planes; ++p) {
                if (item.ram_slot[p] >= 0) --ram_pins_[p][size_t(item.ram_slot[p])];
            }
        }
        bank_in_use_[size_t(w.bank)] = false;
        pending_waves_.erase(it);
    }

    const uint8_t* cached_ram_ptr(int expert, int plane) const {
        if (plane < 0 || plane >= cfg_.planes) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = ram_map_[plane].find(expert);
        if (it == ram_map_[plane].end()) return nullptr;
        const int s = it->second;
        if (ram_state_[plane][size_t(s)].load(std::memory_order_acquire) != FULL) return nullptr;
        return ram_arena_[plane]->at(s);
    }

  private:
    static std::vector<int>& all_slots(std::vector<int>& v) { return v; }

    struct WaveItem {
        StagedExpert out{};
        int card_idx = 0;
        int ram_slot[2] = {-1, -1};
        bool h2d_submitted[2] = {false, false};
        bool h2d_in_flight[2] = {false, false};
        HipCopyEngine::StageTicket ticket[2]{};
        HipEventHandle ev[2]{};
    };

    struct Wave {
        uint64_t id = 0;
        int bank = 0;
        std::vector<WaveItem> items;
    };

    int fetch_to_ram_locked(int expert, int plane, std::unique_lock<std::mutex>& lk) {
        auto& mp = ram_map_[plane];
        auto it = mp.find(expert);
        if (it != mp.end()) {
            const int s = it->second;
            if (ram_state_[plane][size_t(s)].load(std::memory_order_acquire) != FAILED) {
                ram_stamp_[plane][size_t(s)] = ++seq_;
                ++ram_pins_[plane][size_t(s)];
                stats_.ram_hits += 1;
                return s;
            }
            mp.erase(it);
            ram_owner_[plane][size_t(s)] = -1;
        }
        const int n = int(ram_owner_[plane].size());
        int victim = -1;
        int64_t oldest = INT64_MAX;
        for (int s = 0; s < n; ++s) {
            if (ram_owner_[plane][size_t(s)] < 0 && ram_pins_[plane][size_t(s)] == 0) {
                victim = s;
                break;
            }
            if (ram_pins_[plane][size_t(s)] == 0 && ram_stamp_[plane][size_t(s)] < oldest) {
                oldest = ram_stamp_[plane][size_t(s)];
                victim = s;
            }
        }
        if (victim < 0) throw std::runtime_error("ExpertStream RAM cache exhausted by pinned waves");
        const int old_e = ram_owner_[plane][size_t(victim)];
        if (old_e >= 0) mp.erase(old_e);
        ram_owner_[plane][size_t(victim)] = expert;
        ram_stamp_[plane][size_t(victim)] = ++seq_;
        ++ram_pins_[plane][size_t(victim)];
        mp[expert] = victim;
        if (ram_state_[plane][size_t(victim)].load(std::memory_order_acquire) == FROM_DISK) {
            lk.unlock();
            ram_state_[plane][size_t(victim)].wait(FROM_DISK, std::memory_order_acquire);
            lk.lock();
        }
        ram_state_[plane][size_t(victim)].store(FROM_DISK, std::memory_order_release);
        const uint64_t base_at = plane ? cfg_.b_at : cfg_.a_at;
        const uint64_t stride = plane ? cfg_.b_stride : cfg_.a_stride;
        const uint32_t bytes = uint32_t(cfg_.plane_bytes[size_t(plane)]);
        try {
            const Disk::Job job{base_at + uint64_t(expert) * stride, ram_arena_[plane]->at(victim), bytes, &ram_state_[plane][size_t(victim)]};
            if (cfg_.urgent_shard_only) disk_.read_urgent(job);
            else disk_.read(job, true);
        } catch (...) {
            ram_state_[plane][size_t(victim)].store(FAILED, std::memory_order_release);
            mp.erase(expert);
            ram_owner_[plane][size_t(victim)] = -1;
            --ram_pins_[plane][size_t(victim)];
            throw;
        }
        stats_.nvme_misses += 1;
        stats_.nvme_bytes += bytes;
        return victim;
    }

    HipCopyEngine& engine_;
    Disk& disk_;
    ExpertStreamConfig cfg_;
    mutable std::mutex mu_;
    std::optional<Arena> ram_arena_[2];
    std::unique_ptr<std::atomic<int>[]> ram_state_[2];
    std::vector<int> ram_owner_[2];
    std::vector<int64_t> ram_stamp_[2];
    std::vector<int> ram_pins_[2];
    std::unordered_map<int, int> ram_map_[2];
    std::vector<std::array<void*, 2>> dev_ring_;
    std::vector<std::pair<int, int>> dispatch_order_;
    std::vector<bool> bank_in_use_;
    std::map<uint64_t, Wave> pending_waves_;
    uint64_t next_wave_id_ = 1;
    int64_t seq_ = 0;
    ExpertStreamStats stats_{};
};

}
