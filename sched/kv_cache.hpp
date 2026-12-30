#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "prefix_cache.hpp"

namespace forge::sched {

inline constexpr int kPage = 64;
inline constexpr int kQuads = kPage / 4;
inline constexpr uint32_t kOwnPage = 0x80000000u;
inline constexpr uint32_t kNoSlot = ~0u;
inline constexpr int kMaxCtx64K = 65536;
inline constexpr int kGlimmerLayers = 52;
inline constexpr int kGlimmerWindow = 2048;
inline constexpr int kGlimmerKVHeads = 2;
inline constexpr int kGlimmerHeadDim = 128;

struct PageRef {
    uint32_t page = 0;
    int32_t base = 0;
    uint32_t rows = 0;
    uint32_t fill = 0;
};
static_assert(sizeof(PageRef) == 16);

inline constexpr uint32_t block_ref(uint32_t page, uint32_t quad, uint32_t seen) {
    return ((page * uint32_t(kQuads) + quad) << 4) | (seen & 15u);
}

inline constexpr uint32_t kv_slot_at(uint32_t page, int kv, int kv_heads, int s) {
    return (page * uint32_t(kv_heads) + uint32_t(kv)) * uint32_t(kPage) + uint32_t(s);
}

inline constexpr uint32_t kv_meta_at(uint32_t slot, int what) {
    return slot / 8u * 32u + slot % 8u + uint32_t(what) * 8u;
}

inline constexpr size_t kv_key_words(int pages, int kv_heads, int head_dim) {
    return size_t(pages) * size_t(kv_heads) * size_t(kPage) * size_t(head_dim / 4);
}

inline constexpr size_t kv_value_words(int pages, int kv_heads, int head_dim) {
    return size_t(pages) * size_t(kv_heads) * size_t(kQuads) * size_t(head_dim);
}

inline constexpr size_t kv_meta_words(int pages, int kv_heads) {
    return size_t(pages) * size_t(kv_heads) * size_t(kPage) * 4u;
}

inline std::vector<bool> glimmer_sliding_mask(int layers = kGlimmerLayers) {
    std::vector<bool> mask(size_t(layers), true);
    for (int i = 0; i < layers; ++i) mask[size_t(i)] = ((i % 4) != 3);
    return mask;
}

inline void quantize_i8_row(const float* src, int dim, int8_t* dst, float& scale_out) {
    float am = 0.0f;
    for (int i = 0; i < dim; ++i) am = std::max(am, std::fabs(src[i]));
    am = std::max(am, 1.0e-20f);
    const float inv = 127.0f / am;
    for (int i = 0; i < dim; ++i) {
        int q = int(std::nearbyint(src[i] * inv));
        q = std::clamp(q, -127, 127);
        dst[i] = int8_t(q);
    }
    scale_out = am * (1.0f / 127.0f);
}

inline void dequantize_i8_row(const int8_t* src, int dim, float scale, float* dst) {
    for (int i = 0; i < dim; ++i) dst[i] = float(src[i]) * scale;
}

inline uint64_t kv_token_hash(uint64_t prev, Token tok, int pos) {
    uint64_t h = prev ^ (uint64_t(uint32_t(tok)) + 0x9E3779B97F4A7C15ull + uint64_t(uint32_t(pos)) * 0xBF58476D1CE4E5B9ull);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

struct KVRowData {
    int32_t pos = -1;
    uint64_t hash = 0;
    std::vector<int8_t> k;
    std::vector<int8_t> v;
    std::vector<float> k_scale;
    std::vector<float> v_scale;
};

struct RingConfig {
    int window = kGlimmerWindow;
    int ring = 2176;
    int slack = 64;
    int kv_heads = kGlimmerKVHeads;
    int head_dim = kGlimmerHeadDim;
    int max_rows = 16;

    void check() const {
        if (window < 1 || ring < window || slack < 0 || kv_heads < 1 || head_dim < 1 || max_rows < 1) {
            throw std::invalid_argument("invalid ring KV config");
        }
    }
};

class SlidingRingKV {
  public:
    explicit SlidingRingKV(RingConfig cfg = {}) : cfg_(cfg), stride_(size_t(cfg.kv_heads) * size_t(cfg.head_dim)) {
        cfg_.check();
        const size_t n = size_t(cfg_.ring);
        k_.assign(n * stride_, 0);
        v_.assign(n * stride_, 0);
        k_scale_.assign(n * size_t(cfg_.kv_heads), 0.0f);
        v_scale_.assign(n * size_t(cfg_.kv_heads), 0.0f);
        slot_pos_.assign(n, -1);
        slot_hash_.assign(n, 0);
    }

    const RingConfig& config() const { return cfg_; }
    int logical_len() const { return len_; }
    int high_water() const { return top_; }
    int window_low() const { return std::max(0, len_ - cfg_.window); }
    int ring_slot(int logical_pos) const {
        const int r = cfg_.ring;
        int m = logical_pos % r;
        if (m < 0) m += r;
        return m;
    }
    bool in_draft() const { return draft_active_; }
    size_t undo_depth() const { return undo_log_.size(); }
    int64_t wrap_events() const { return wrap_events_; }
    int64_t rollback_count() const { return rollbacks_; }
    int64_t wrapped_rollback_count() const { return wrapped_rollbacks_; }

    size_t total_bytes() const {
        const size_t n = size_t(cfg_.ring);
        return n * (stride_ * 2u + size_t(cfg_.kv_heads) * 8u + 12u);
    }

    void reset() {
        std::fill(k_.begin(), k_.end(), int8_t(0));
        std::fill(v_.begin(), v_.end(), int8_t(0));
        std::fill(k_scale_.begin(), k_scale_.end(), 0.0f);
        std::fill(v_scale_.begin(), v_scale_.end(), 0.0f);
        std::fill(slot_pos_.begin(), slot_pos_.end(), -1);
        std::fill(slot_hash_.begin(), slot_hash_.end(), uint64_t(0));
        len_ = 0;
        top_ = 0;
        draft_active_ = false;
        draft_base_ = 0;
        draft_wrapped_ = false;
        draft_len_before_ = 0;
        draft_top_before_ = 0;
        undo_log_.clear();
        stage_.clear();
    }

    void write_f32(int logical_pos, uint64_t hash, const float* k_src, const float* v_src) {
        if (logical_pos < 0) throw std::invalid_argument("negative KV position");
        const int slot = ring_slot(logical_pos);
        if (logical_pos >= cfg_.ring && slot == 0) ++wrap_events_;
        const size_t base = size_t(slot) * stride_;
        const size_t mbase = size_t(slot) * size_t(cfg_.kv_heads);
        for (int h = 0; h < cfg_.kv_heads; ++h) {
            const size_t hoff = size_t(h) * size_t(cfg_.head_dim);
            quantize_i8_row(k_src + hoff, cfg_.head_dim, k_.data() + base + hoff, k_scale_[mbase + size_t(h)]);
            quantize_i8_row(v_src + hoff, cfg_.head_dim, v_.data() + base + hoff, v_scale_[mbase + size_t(h)]);
        }
        slot_pos_[size_t(slot)] = logical_pos;
        slot_hash_[size_t(slot)] = hash;
        len_ = std::max(len_, logical_pos + 1);
        top_ = std::max(top_, logical_pos + 1);
    }

    void write_raw(int logical_pos, uint64_t hash, const int8_t* k_src, const int8_t* v_src, const float* ks, const float* vs) {
        if (logical_pos < 0) throw std::invalid_argument("negative KV position");
        const int slot = ring_slot(logical_pos);
        if (logical_pos >= cfg_.ring && slot == 0) ++wrap_events_;
        const size_t base = size_t(slot) * stride_;
        const size_t mbase = size_t(slot) * size_t(cfg_.kv_heads);
        std::memcpy(k_.data() + base, k_src, stride_);
        std::memcpy(v_.data() + base, v_src, stride_);
        std::memcpy(k_scale_.data() + mbase, ks, size_t(cfg_.kv_heads) * sizeof(float));
        std::memcpy(v_scale_.data() + mbase, vs, size_t(cfg_.kv_heads) * sizeof(float));
        slot_pos_[size_t(slot)] = logical_pos;
        slot_hash_[size_t(slot)] = hash;
        len_ = std::max(len_, logical_pos + 1);
        top_ = std::max(top_, logical_pos + 1);
    }

    bool has_pos(int logical_pos) const {
        if (logical_pos < 0 || logical_pos >= len_) return false;
        return slot_pos_[size_t(ring_slot(logical_pos))] == logical_pos;
    }

    int32_t slot_logical_pos(int phys_slot) const { return slot_pos_.at(size_t(phys_slot)); }
    uint64_t slot_hash(int phys_slot) const { return slot_hash_.at(size_t(phys_slot)); }

    void read_f32(int logical_pos, float* k_dst, float* v_dst) const {
        if (!has_pos(logical_pos)) throw std::out_of_range("KV position not resident in ring");
        const int slot = ring_slot(logical_pos);
        const size_t base = size_t(slot) * stride_;
        const size_t mbase = size_t(slot) * size_t(cfg_.kv_heads);
        for (int h = 0; h < cfg_.kv_heads; ++h) {
            const size_t hoff = size_t(h) * size_t(cfg_.head_dim);
            dequantize_i8_row(k_.data() + base + hoff, cfg_.head_dim, k_scale_[mbase + size_t(h)], k_dst + hoff);
            dequantize_i8_row(v_.data() + base + hoff, cfg_.head_dim, v_scale_[mbase + size_t(h)], v_dst + hoff);
        }
    }

    KVRowData capture_slot(int phys_slot) const {
        KVRowData d;
        d.pos = slot_pos_.at(size_t(phys_slot));
        d.hash = slot_hash_.at(size_t(phys_slot));
        const size_t base = size_t(phys_slot) * stride_;
        const size_t mbase = size_t(phys_slot) * size_t(cfg_.kv_heads);
        d.k.assign(k_.begin() + std::ptrdiff_t(base), k_.begin() + std::ptrdiff_t(base + stride_));
        d.v.assign(v_.begin() + std::ptrdiff_t(base), v_.begin() + std::ptrdiff_t(base + stride_));
        d.k_scale.assign(k_scale_.begin() + std::ptrdiff_t(mbase), k_scale_.begin() + std::ptrdiff_t(mbase + size_t(cfg_.kv_heads)));
        d.v_scale.assign(v_scale_.begin() + std::ptrdiff_t(mbase), v_scale_.begin() + std::ptrdiff_t(mbase + size_t(cfg_.kv_heads)));
        return d;
    }

    void set_meta_only(bool on) { meta_only_ = on; }
    bool meta_only() const { return meta_only_; }

    void write_meta(int logical_pos, uint64_t hash) {
        if (logical_pos < 0) throw std::invalid_argument("negative KV position");
        const int slot = ring_slot(logical_pos);
        if (logical_pos >= cfg_.ring && slot == 0) ++wrap_events_;
        slot_pos_[size_t(slot)] = logical_pos;
        slot_hash_[size_t(slot)] = hash;
        len_ = std::max(len_, logical_pos + 1);
        top_ = std::max(top_, logical_pos + 1);
    }

    void begin_draft(int base_pos) {
        if (draft_active_) throw std::logic_error("nested draft transaction not allowed");
        if (base_pos < 0 || base_pos > len_) throw std::invalid_argument("draft base outside sequence");
        draft_active_ = true;
        draft_base_ = base_pos;
        draft_len_before_ = len_;
        draft_top_before_ = top_;
        draft_wrapped_ = false;
        undo_log_.clear();
        stage_.clear();
        meta_undo_count_ = 0;
        meta_stage_count_ = 0;
    }

    void write_draft_row_meta(int row_idx, int logical_pos, uint64_t hash) {
        if (!draft_active_) throw std::logic_error("begin_draft must be called first");
        if (row_idx < 0 || row_idx >= cfg_.max_rows) throw std::out_of_range("draft row out of range");
        const int phys = ring_slot(draft_base_ + row_idx);
        const int base_phys = ring_slot(draft_base_);
        if (row_idx > 0 && phys < base_phys) draft_wrapped_ = true;
        if (logical_pos >= cfg_.ring && phys == 0) ++wrap_events_;
        const int win_lo = std::max(0, draft_base_ - cfg_.window);
        const int prev_pos = slot_pos_[size_t(phys)];
        bool seen = false;
        for (int i = 0; i < meta_undo_count_; ++i) {
            if (meta_undo_[i].phys == phys) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            meta_undo_[meta_undo_count_++] = {phys, prev_pos, slot_hash_[size_t(phys)]};
        }
        if (prev_pos >= win_lo && prev_pos < draft_base_) draft_wrapped_ = true;
        meta_stage_[row_idx] = {logical_pos, hash};
        if (row_idx + 1 > meta_stage_count_) meta_stage_count_ = row_idx + 1;
        slot_pos_[size_t(phys)] = logical_pos;
        slot_hash_[size_t(phys)] = hash;
        top_ = std::max(top_, logical_pos + 1);
    }

    void write_draft_row_f32(int row_idx, int logical_pos, uint64_t hash, const float* k_src, const float* v_src) {
        if (!draft_active_) throw std::logic_error("begin_draft must be called first");
        if (row_idx < 0 || row_idx >= cfg_.max_rows) throw std::out_of_range("draft row out of range");
        const int phys = ring_slot(draft_base_ + row_idx);
        const int base_phys = ring_slot(draft_base_);
        if (row_idx > 0 && phys < base_phys) draft_wrapped_ = true;
        if (logical_pos >= cfg_.ring && phys == 0) ++wrap_events_;
        const int win_lo = std::max(0, draft_base_ - cfg_.window);
        const int prev_pos = slot_pos_[size_t(phys)];
        record_undo(phys);
        if (prev_pos >= win_lo && prev_pos < draft_base_) {
            draft_wrapped_ = true;
        }
        KVRowData row;
        row.pos = logical_pos;
        row.hash = hash;
        row.k.resize(stride_);
        row.v.resize(stride_);
        row.k_scale.resize(size_t(cfg_.kv_heads));
        row.v_scale.resize(size_t(cfg_.kv_heads));
        for (int h = 0; h < cfg_.kv_heads; ++h) {
            const size_t hoff = size_t(h) * size_t(cfg_.head_dim);
            quantize_i8_row(k_src + hoff, cfg_.head_dim, row.k.data() + hoff, row.k_scale[size_t(h)]);
            quantize_i8_row(v_src + hoff, cfg_.head_dim, row.v.data() + hoff, row.v_scale[size_t(h)]);
        }
        if (int(stage_.size()) <= row_idx) stage_.resize(size_t(row_idx + 1));
        stage_[size_t(row_idx)] = row;
        put_phys(phys, row);
        top_ = std::max(top_, logical_pos + 1);
    }

    void write_draft_row_raw(int row_idx, int logical_pos, uint64_t hash, const int8_t* k_src, const int8_t* v_src, const float* ks, const float* vs) {
        if (!draft_active_) throw std::logic_error("begin_draft must be called first");
        if (row_idx < 0 || row_idx >= cfg_.max_rows) throw std::out_of_range("draft row out of range");
        const int phys = ring_slot(draft_base_ + row_idx);
        const int base_phys = ring_slot(draft_base_);
        if (row_idx > 0 && phys < base_phys) draft_wrapped_ = true;
        if (logical_pos >= cfg_.ring && phys == 0) ++wrap_events_;
        const int win_lo = std::max(0, draft_base_ - cfg_.window);
        const int prev_pos = slot_pos_[size_t(phys)];
        record_undo(phys);
        if (prev_pos >= win_lo && prev_pos < draft_base_) {
            draft_wrapped_ = true;
        }
        KVRowData row;
        row.pos = logical_pos;
        row.hash = hash;
        row.k.assign(k_src, k_src + stride_);
        row.v.assign(v_src, v_src + stride_);
        row.k_scale.assign(ks, ks + size_t(cfg_.kv_heads));
        row.v_scale.assign(vs, vs + size_t(cfg_.kv_heads));
        if (int(stage_.size()) <= row_idx) stage_.resize(size_t(row_idx + 1));
        stage_[size_t(row_idx)] = row;
        put_phys(phys, row);
        top_ = std::max(top_, logical_pos + 1);
    }

    void rollback_draft() {
        if (!draft_active_) return;
        if (meta_only_) {
            for (int i = meta_undo_count_ - 1; i >= 0; --i) {
                slot_pos_[size_t(meta_undo_[i].phys)] = meta_undo_[i].pos;
                slot_hash_[size_t(meta_undo_[i].phys)] = meta_undo_[i].hash;
            }
            meta_undo_count_ = 0;
            meta_stage_count_ = 0;
            len_ = draft_len_before_;
            top_ = draft_top_before_;
            ++rollbacks_;
            if (draft_wrapped_) ++wrapped_rollbacks_;
            draft_active_ = false;
            draft_wrapped_ = false;
            return;
        }
        restore_undo();
        len_ = draft_len_before_;
        top_ = draft_top_before_;
        ++rollbacks_;
        if (draft_wrapped_) ++wrapped_rollbacks_;
        draft_active_ = false;
        draft_wrapped_ = false;
        stage_.clear();
    }

    void commit_draft(const std::vector<int>& path) {
        if (!draft_active_) throw std::logic_error("no active draft to commit");
        if (path.empty()) {
            rollback_draft();
            return;
        }
        if (meta_only_) {
            MetaStage keep[64];
            for (size_t i = 0; i < path.size(); ++i) {
                const int r = path[i];
                if (r < 0 || r >= meta_stage_count_ || meta_stage_[r].pos < 0) {
                    throw std::out_of_range("commit path references unwritten draft row");
                }
                keep[i] = meta_stage_[r];
            }
            const bool rejected_some = int(path.size()) < meta_stage_count_;
            for (int i = meta_undo_count_ - 1; i >= 0; --i) {
                slot_pos_[size_t(meta_undo_[i].phys)] = meta_undo_[i].pos;
                slot_hash_[size_t(meta_undo_[i].phys)] = meta_undo_[i].hash;
            }
            meta_undo_count_ = 0;
            meta_stage_count_ = 0;
            len_ = draft_len_before_;
            for (size_t i = 0; i < path.size(); ++i) {
                write_meta(draft_base_ + int(i), keep[i].hash);
            }
            len_ = draft_base_ + int(path.size());
            if (rejected_some) {
                ++rollbacks_;
                if (draft_wrapped_) ++wrapped_rollbacks_;
            }
            draft_active_ = false;
            draft_wrapped_ = false;
            return;
        }
        std::vector<KVRowData> keep;
        keep.reserve(path.size());
        for (size_t i = 0; i < path.size(); ++i) {
            const int r = path[i];
            if (r < 0 || r >= int(stage_.size()) || stage_[size_t(r)].pos < 0) {
                throw std::out_of_range("commit path references unwritten draft row");
            }
            keep.push_back(stage_[size_t(r)]);
        }
        const bool rejected_some = int(path.size()) < int(stage_.size());
        restore_undo();
        len_ = draft_len_before_;
        for (size_t i = 0; i < keep.size(); ++i) {
            const int dst_pos = draft_base_ + int(i);
            const KVRowData& row = keep[i];
            write_raw(dst_pos, row.hash, row.k.data(), row.v.data(), row.k_scale.data(), row.v_scale.data());
        }
        len_ = draft_base_ + int(keep.size());
        if (rejected_some) {
            ++rollbacks_;
            if (draft_wrapped_) ++wrapped_rollbacks_;
        }
        draft_active_ = false;
        draft_wrapped_ = false;
        stage_.clear();
    }

    std::vector<KVRowData> snapshot_window() const {
        const int lo = window_low();
        std::vector<KVRowData> out;
        out.reserve(size_t(std::max(0, len_ - lo)));
        for (int p = lo; p < len_; ++p) {
            out.push_back(capture_slot(ring_slot(p)));
        }
        return out;
    }

    void trim_to(int new_len) {
        if (draft_active_) rollback_draft();
        if (new_len < 0 || new_len > len_) throw std::invalid_argument("invalid ring trim length");
        if (new_len < window_low()) throw std::out_of_range("ring trim precedes live sliding window");
        len_ = new_len;
        top_ = std::max(top_, new_len);
    }

    void restore_window(int target_len, const std::vector<KVRowData>& saved) {
        if (draft_active_) rollback_draft();
        for (const KVRowData& row : saved) {
            if (row.pos >= 0) {
                put_phys(ring_slot(row.pos), row);
            }
        }
        len_ = target_len;
        top_ = target_len;
    }

    std::vector<PageRef> build_page_refs(int query_pos, uint32_t row_mask = 1u) const {
        if (cfg_.ring % kPage != 0) {
            throw std::invalid_argument("sliding ring size must be a multiple of kPage for build_page_refs");
        }
        const int hi = std::min(query_pos, len_ - 1);
        const int lo = std::max(0, query_pos - cfg_.window + 1);
        if (hi < lo) return {};
        std::vector<PageRef> refs;
        const int p0 = lo / kPage;
        const int p1 = hi / kPage;
        refs.reserve(size_t(p1 - p0 + 1));
        for (int lp = p0; lp <= p1; ++lp) {
            const int base = lp * kPage;
            const int phys_start = ring_slot(base);
            const int count = std::min(kPage, hi - base + 1);
            if (phys_start % kPage != 0 || phys_start + kPage > cfg_.ring) {
                throw std::logic_error("sliding ring page ref is not page-aligned");
            }
            refs.push_back({uint32_t(phys_start / kPage), base, row_mask, uint32_t(count)});
        }
        return refs;
    }

    void audit() const {
        const int lo = window_low();
        for (int p = lo; p < len_; ++p) {
            const int s = ring_slot(p);
            if (slot_pos_[size_t(s)] != p) {
                throw std::logic_error("sliding ring lost live window position " + std::to_string(p));
            }
        }
    }

  private:
    struct UndoEntry {
        int phys_slot = 0;
        KVRowData prev;
    };

    RingConfig cfg_;
    size_t stride_ = 0;
    std::vector<int8_t> k_, v_;
    std::vector<float> k_scale_, v_scale_;
    std::vector<int32_t> slot_pos_;
    std::vector<uint64_t> slot_hash_;
    int len_ = 0;
    int top_ = 0;
    bool draft_active_ = false;
    bool draft_wrapped_ = false;
    int draft_base_ = 0;
    int draft_len_before_ = 0;
    int draft_top_before_ = 0;
    std::vector<UndoEntry> undo_log_;
    std::vector<KVRowData> stage_;
    int64_t wrap_events_ = 0;
    int64_t rollbacks_ = 0;
    int64_t wrapped_rollbacks_ = 0;
    struct MetaUndo {
        int phys = 0;
        int32_t pos = -1;
        uint64_t hash = 0;
    };
    struct MetaStage {
        int32_t pos = -1;
        uint64_t hash = 0;
    };
    bool meta_only_ = false;
    MetaUndo meta_undo_[64]{};
    MetaStage meta_stage_[64]{};
    int meta_undo_count_ = 0;
    int meta_stage_count_ = 0;

    void record_undo(int phys_slot) {
        for (const UndoEntry& e : undo_log_) {
            if (e.phys_slot == phys_slot) return;
        }
        undo_log_.push_back({phys_slot, capture_slot(phys_slot)});
    }

    void put_phys(int phys_slot, const KVRowData& row) {
        const size_t base = size_t(phys_slot) * stride_;
        const size_t mbase = size_t(phys_slot) * size_t(cfg_.kv_heads);
        std::memcpy(k_.data() + base, row.k.data(), stride_);
        std::memcpy(v_.data() + base, row.v.data(), stride_);
        std::memcpy(k_scale_.data() + mbase, row.k_scale.data(), size_t(cfg_.kv_heads) * sizeof(float));
        std::memcpy(v_scale_.data() + mbase, row.v_scale.data(), size_t(cfg_.kv_heads) * sizeof(float));
        slot_pos_[size_t(phys_slot)] = row.pos;
        slot_hash_[size_t(phys_slot)] = row.hash;
    }

    void restore_undo() {
        for (auto it = undo_log_.rbegin(); it != undo_log_.rend(); ++it) {
            put_phys(it->phys_slot, it->prev);
        }
        undo_log_.clear();
    }
};

struct PagedConfig {
    int max_ctx = kMaxCtx64K;
    int pool_pages = 1024 + 64;
    int kv_heads = kGlimmerKVHeads;
    int head_dim = kGlimmerHeadDim;
    int max_rows = 16;

    void check() const {
        if (max_ctx < kPage || pool_pages < 1 || kv_heads < 1 || head_dim < 1 || max_rows < 1) {
            throw std::invalid_argument("invalid paged KV config");
        }
    }
};

class PagedFullKV {
  public:
    explicit PagedFullKV(PagedConfig cfg = {})
        : cfg_(cfg),
          page_stride_(size_t(kPage) * size_t(cfg.kv_heads) * size_t(cfg.head_dim)),
          row_stride_(size_t(cfg.kv_heads) * size_t(cfg.head_dim)),
          meta_page_stride_(size_t(kPage) * size_t(cfg.kv_heads)) {
        cfg_.check();
        const size_t np = size_t(cfg_.pool_pages);
        refcount_.assign(np, 0);
        k_allocated_.assign(np, false);
        free_list_.reserve(np);
        for (int p = cfg_.pool_pages - 1; p >= 0; --p) free_list_.push_back(uint32_t(p));
    }

    const PagedConfig& config() const { return cfg_; }
    int free_pages() const { return int(free_list_.size()); }
    int allocated_pages() const { return cfg_.pool_pages - int(free_list_.size()); }
    int page_refcount(uint32_t phys_page) const { return refcount_.at(size_t(phys_page)); }
    int logical_len(int seq_id) const { return int(seq_at(seq_id).len); }
    int64_t cow_copies() const { return cow_copies_; }

    size_t allocated_bytes() const {
        size_t live = 0;
        for (size_t i = 0; i < k_allocated_.size(); ++i) {
            if (k_allocated_[i] && refcount_[i] > 0) {
                live += page_stride_ * 2u + meta_page_stride_ * 8u + size_t(kPage) * 12u;
            }
        }
        return live;
    }

    void set_meta_only(bool on) { meta_only_ = on; }
    bool meta_only() const { return meta_only_; }

    void write_meta(int seq_id, int logical_pos, uint64_t hash) {
        if (logical_pos < 0 || logical_pos >= cfg_.max_ctx) throw std::out_of_range("paged KV position exceeds max_ctx");
        SeqState& s = seq_at(seq_id);
        const int lp = logical_pos / kPage;
        const int off = logical_pos % kPage;
        while (int(s.pages.size()) <= lp) s.pages.push_back(alloc_page_meta());
        const uint32_t phys = s.pages[size_t(lp)];
        slot_pos_[size_t(phys)][size_t(off)] = logical_pos;
        slot_hash_[size_t(phys)][size_t(off)] = hash;
        s.len = std::max(s.len, logical_pos + 1);
    }

    int create_sequence() {
        const int id = int(seqs_.size());
        seqs_.emplace_back();
        return id;
    }

    void free_sequence(int seq_id) {
        SeqState& s = seq_at(seq_id);
        if (s.draft_active) rollback_draft(seq_id);
        for (uint32_t p : s.pages) release_page(p);
        s.pages.clear();
        s.len = 0;
    }

    void share_prefix(int src_seq, int dst_seq, int prefix_tokens) {
        SeqState& src = seq_at(src_seq);
        SeqState& dst = seq_at(dst_seq);
        if (prefix_tokens < 0 || prefix_tokens > src.len) throw std::invalid_argument("prefix exceeds source length");
        free_sequence(dst_seq);
        const int whole_pages = prefix_tokens / kPage;
        for (int lp = 0; lp < whole_pages; ++lp) {
            const uint32_t phys = src.pages[size_t(lp)];
            ++refcount_[size_t(phys)];
            dst.pages.push_back(phys);
        }
        const int tail = prefix_tokens % kPage;
        if (tail > 0) {
            const uint32_t phys = alloc_page();
            copy_page_contents(src.pages[size_t(whole_pages)], phys);
            ++cow_copies_;
            dst.pages.push_back(phys);
        }
        dst.len = prefix_tokens;
    }

    void trim_to(int seq_id, int new_len) {
        SeqState& s = seq_at(seq_id);
        if (s.draft_active) rollback_draft(seq_id);
        if (new_len < 0 || new_len > s.len) throw std::invalid_argument("invalid trim length");
        const int need_pages = (new_len + kPage - 1) / kPage;
        while (int(s.pages.size()) > need_pages) {
            release_page(s.pages.back());
            s.pages.pop_back();
        }
        if (new_len % kPage != 0 && !s.pages.empty()) {
            const uint32_t last = ensure_unique_page(s, int(s.pages.size()) - 1);
            for (int off = new_len % kPage; off < kPage; ++off) {
                slot_pos_[size_t(last)][size_t(off)] = -1;
                slot_hash_[size_t(last)][size_t(off)] = 0;
            }
        }
        s.len = new_len;
    }

    void write_f32(int seq_id, int logical_pos, uint64_t hash, const float* k_src, const float* v_src) {
        if (logical_pos < 0 || logical_pos >= cfg_.max_ctx) throw std::out_of_range("paged KV position exceeds max_ctx");
        SeqState& s = seq_at(seq_id);
        const int lp = logical_pos / kPage;
        const int off = logical_pos % kPage;
        while (int(s.pages.size()) <= lp) s.pages.push_back(alloc_page());
        const uint32_t phys = ensure_unique_page(s, lp);
        const size_t base = size_t(off) * row_stride_;
        const size_t mbase = size_t(off) * size_t(cfg_.kv_heads);
        for (int h = 0; h < cfg_.kv_heads; ++h) {
            const size_t hoff = size_t(h) * size_t(cfg_.head_dim);
            quantize_i8_row(k_src + hoff, cfg_.head_dim, k_pages_[size_t(phys)].data() + base + hoff, k_scales_[size_t(phys)][mbase + size_t(h)]);
            quantize_i8_row(v_src + hoff, cfg_.head_dim, v_pages_[size_t(phys)].data() + base + hoff, v_scales_[size_t(phys)][mbase + size_t(h)]);
        }
        slot_pos_[size_t(phys)][size_t(off)] = logical_pos;
        slot_hash_[size_t(phys)][size_t(off)] = hash;
        s.len = std::max(s.len, logical_pos + 1);
    }

    bool has_pos(int seq_id, int logical_pos) const {
        const SeqState& s = seq_at(seq_id);
        if (logical_pos < 0 || logical_pos >= s.len) return false;
        const int lp = logical_pos / kPage;
        if (lp >= int(s.pages.size())) return false;
        return slot_pos_[size_t(s.pages[size_t(lp)])][size_t(logical_pos % kPage)] == logical_pos;
    }

    uint32_t physical_page(int seq_id, int logical_page) const {
        return seq_at(seq_id).pages.at(size_t(logical_page));
    }

    uint64_t hash_at(int seq_id, int logical_pos) const {
        const SeqState& s = seq_at(seq_id);
        const uint32_t phys = s.pages.at(size_t(logical_pos / kPage));
        return slot_hash_[size_t(phys)][size_t(logical_pos % kPage)];
    }

    void read_f32(int seq_id, int logical_pos, float* k_dst, float* v_dst) const {
        if (!has_pos(seq_id, logical_pos)) throw std::out_of_range("paged KV position missing");
        const SeqState& s = seq_at(seq_id);
        const uint32_t phys = s.pages[size_t(logical_pos / kPage)];
        const int off = logical_pos % kPage;
        const size_t base = size_t(off) * row_stride_;
        const size_t mbase = size_t(off) * size_t(cfg_.kv_heads);
        for (int h = 0; h < cfg_.kv_heads; ++h) {
            const size_t hoff = size_t(h) * size_t(cfg_.head_dim);
            dequantize_i8_row(k_pages_[size_t(phys)].data() + base + hoff, cfg_.head_dim, k_scales_[size_t(phys)][mbase + size_t(h)], k_dst + hoff);
            dequantize_i8_row(v_pages_[size_t(phys)].data() + base + hoff, cfg_.head_dim, v_scales_[size_t(phys)][mbase + size_t(h)], v_dst + hoff);
        }
    }

    void begin_draft(int seq_id, int base_pos) {
        SeqState& s = seq_at(seq_id);
        if (s.draft_active) throw std::logic_error("nested paged draft");
        if (base_pos < 0 || base_pos > s.len) throw std::invalid_argument("paged draft base out of range");
        s.draft_active = true;
        s.draft_base = base_pos;
        s.draft_page = meta_only_ ? alloc_page_meta() : alloc_page();
        s.draft_rows.clear();
        s.draft_meta_count = 0;
    }

    void write_draft_row_meta(int seq_id, int row_idx, int logical_pos, uint64_t hash) {
        SeqState& s = seq_at(seq_id);
        if (!s.draft_active) throw std::logic_error("begin_draft required");
        if (row_idx < 0 || row_idx >= cfg_.max_rows || row_idx >= kPage) throw std::out_of_range("draft row out of range");
        slot_pos_[size_t(s.draft_page)][size_t(row_idx)] = logical_pos;
        slot_hash_[size_t(s.draft_page)][size_t(row_idx)] = hash;
        s.draft_meta_valid[row_idx] = true;
        if (row_idx + 1 > s.draft_meta_count) s.draft_meta_count = row_idx + 1;
    }

    void write_draft_row_f32(int seq_id, int row_idx, int logical_pos, uint64_t hash, const float* k_src, const float* v_src) {
        SeqState& s = seq_at(seq_id);
        if (!s.draft_active) throw std::logic_error("begin_draft required");
        if (row_idx < 0 || row_idx >= cfg_.max_rows || row_idx >= kPage) throw std::out_of_range("draft row out of range");
        const size_t base = size_t(row_idx) * row_stride_;
        const size_t mbase = size_t(row_idx) * size_t(cfg_.kv_heads);
        for (int h = 0; h < cfg_.kv_heads; ++h) {
            const size_t hoff = size_t(h) * size_t(cfg_.head_dim);
            quantize_i8_row(k_src + hoff, cfg_.head_dim, k_pages_[size_t(s.draft_page)].data() + base + hoff, k_scales_[size_t(s.draft_page)][mbase + size_t(h)]);
            quantize_i8_row(v_src + hoff, cfg_.head_dim, v_pages_[size_t(s.draft_page)].data() + base + hoff, v_scales_[size_t(s.draft_page)][mbase + size_t(h)]);
        }
        slot_pos_[size_t(s.draft_page)][size_t(row_idx)] = logical_pos;
        slot_hash_[size_t(s.draft_page)][size_t(row_idx)] = hash;
        if (int(s.draft_rows.size()) <= row_idx) s.draft_rows.resize(size_t(row_idx + 1), false);
        s.draft_rows[size_t(row_idx)] = true;
    }

    void rollback_draft(int seq_id) {
        SeqState& s = seq_at(seq_id);
        if (!s.draft_active) return;
        release_page(s.draft_page);
        s.draft_page = kNoSlot;
        s.draft_active = false;
        s.draft_rows.clear();
        std::memset(s.draft_meta_valid, 0, sizeof(s.draft_meta_valid));
        s.draft_meta_count = 0;
    }

    void commit_draft(int seq_id, const std::vector<int>& path) {
        SeqState& s = seq_at(seq_id);
        if (!s.draft_active) throw std::logic_error("no active paged draft");
        const uint32_t dp = s.draft_page;
        if (meta_only_) {
            for (size_t i = 0; i < path.size(); ++i) {
                const int r = path[i];
                if (r < 0 || r >= s.draft_meta_count || !s.draft_meta_valid[r]) {
                    throw std::out_of_range("paged commit path references missing row");
                }
                const int dst_pos = s.draft_base + int(i);
                if (dst_pos >= cfg_.max_ctx) throw std::out_of_range("paged commit exceeds max_ctx");
                const int lp = dst_pos / kPage;
                const int off = dst_pos % kPage;
                while (int(s.pages.size()) <= lp) s.pages.push_back(alloc_page_meta());
                const uint32_t phys = s.pages[size_t(lp)];
                slot_pos_[size_t(phys)][size_t(off)] = dst_pos;
                slot_hash_[size_t(phys)][size_t(off)] = slot_hash_[size_t(dp)][size_t(r)];
            }
            s.len = s.draft_base + int(path.size());
            release_page(dp);
            s.draft_page = kNoSlot;
            s.draft_active = false;
            std::memset(s.draft_meta_valid, 0, sizeof(s.draft_meta_valid));
            s.draft_meta_count = 0;
            return;
        }
        for (size_t i = 0; i < path.size(); ++i) {
            const int r = path[i];
            if (r < 0 || r >= int(s.draft_rows.size()) || !s.draft_rows[size_t(r)]) {
                throw std::out_of_range("paged commit path references missing row");
            }
            const int dst_pos = s.draft_base + int(i);
            if (dst_pos >= cfg_.max_ctx) throw std::out_of_range("paged commit exceeds max_ctx");
            const int lp = dst_pos / kPage;
            const int off = dst_pos % kPage;
            while (int(s.pages.size()) <= lp) s.pages.push_back(alloc_page());
            const uint32_t phys = ensure_unique_page(s, lp);
            const size_t src_b = size_t(r) * row_stride_;
            const size_t dst_b = size_t(off) * row_stride_;
            const size_t src_m = size_t(r) * size_t(cfg_.kv_heads);
            const size_t dst_m = size_t(off) * size_t(cfg_.kv_heads);
            std::memcpy(k_pages_[size_t(phys)].data() + dst_b, k_pages_[size_t(dp)].data() + src_b, row_stride_);
            std::memcpy(v_pages_[size_t(phys)].data() + dst_b, v_pages_[size_t(dp)].data() + src_b, row_stride_);
            std::memcpy(k_scales_[size_t(phys)].data() + dst_m, k_scales_[size_t(dp)].data() + src_m, size_t(cfg_.kv_heads) * sizeof(float));
            std::memcpy(v_scales_[size_t(phys)].data() + dst_m, v_scales_[size_t(dp)].data() + src_m, size_t(cfg_.kv_heads) * sizeof(float));
            slot_pos_[size_t(phys)][size_t(off)] = dst_pos;
            slot_hash_[size_t(phys)][size_t(off)] = slot_hash_[size_t(dp)][size_t(r)];
        }
        s.len = s.draft_base + int(path.size());
        release_page(dp);
        s.draft_page = kNoSlot;
        s.draft_active = false;
        s.draft_rows.clear();
    }

    std::vector<PageRef> build_page_refs(int seq_id, uint32_t row_mask = 1u, bool include_draft = false) const {
        const SeqState& s = seq_at(seq_id);
        std::vector<PageRef> refs;
        refs.reserve(s.pages.size() + (include_draft && s.draft_active ? 1u : 0u));
        for (size_t lp = 0; lp < s.pages.size(); ++lp) {
            const int base = int(lp) * kPage;
            const int fill = std::clamp(s.len - base, 0, kPage);
            if (fill > 0) refs.push_back({s.pages[lp], base, row_mask, uint32_t(fill)});
        }
        if (include_draft && s.draft_active) {
            refs.push_back({s.draft_page, s.draft_base, row_mask, uint32_t(s.draft_rows.size()) | kOwnPage});
        }
        return refs;
    }

    void audit() const {
        int counted = 0;
        for (int p = 0; p < cfg_.pool_pages; ++p) {
            if (refcount_[size_t(p)] < 0) throw std::logic_error("negative page refcount");
            if (refcount_[size_t(p)] == 0) ++counted;
        }
        if (counted != int(free_list_.size())) throw std::logic_error("page pool free list mismatch");
    }

  private:
    struct SeqState {
        std::vector<uint32_t> pages;
        int len = 0;
        bool draft_active = false;
        int draft_base = 0;
        uint32_t draft_page = kNoSlot;
        std::vector<bool> draft_rows;
        bool draft_meta_valid[64]{};
        int draft_meta_count = 0;
    };

    bool meta_only_ = false;

    PagedConfig cfg_;
    size_t page_stride_ = 0;
    size_t row_stride_ = 0;
    size_t meta_page_stride_ = 0;
    std::vector<std::vector<int8_t>> k_pages_, v_pages_;
    std::vector<std::vector<float>> k_scales_, v_scales_;
    std::vector<std::vector<int32_t>> slot_pos_;
    std::vector<std::vector<uint64_t>> slot_hash_;
    std::vector<bool> k_allocated_;
    std::vector<int> refcount_;
    std::vector<uint32_t> free_list_;
    std::vector<SeqState> seqs_;
    int64_t cow_copies_ = 0;

    SeqState& seq_at(int id) { return seqs_.at(size_t(id)); }
    const SeqState& seq_at(int id) const { return seqs_.at(size_t(id)); }

    void ensure_storage(uint32_t p) {
        const size_t need = size_t(p) + 1u;
        if (k_pages_.size() < need) {
            k_pages_.resize(need);
            v_pages_.resize(need);
            k_scales_.resize(need);
            v_scales_.resize(need);
            slot_pos_.resize(need);
            slot_hash_.resize(need);
        }
        if (!k_allocated_[size_t(p)]) {
            k_pages_[size_t(p)].assign(page_stride_, 0);
            v_pages_[size_t(p)].assign(page_stride_, 0);
            k_scales_[size_t(p)].assign(meta_page_stride_, 0.0f);
            v_scales_[size_t(p)].assign(meta_page_stride_, 0.0f);
            slot_pos_[size_t(p)].assign(kPage, -1);
            slot_hash_[size_t(p)].assign(kPage, 0);
            k_allocated_[size_t(p)] = true;
        }
    }

    void ensure_storage_meta(uint32_t p) {
        const size_t need = size_t(p) + 1u;
        if (slot_pos_.size() < need) {
            slot_pos_.resize(need);
            slot_hash_.resize(need);
        }
        if (k_allocated_.size() < need) k_allocated_.resize(need, false);
        if (slot_pos_[size_t(p)].empty()) {
            slot_pos_[size_t(p)].assign(kPage, -1);
            slot_hash_[size_t(p)].assign(kPage, 0);
        }
        k_allocated_[size_t(p)] = true;
    }

    uint32_t alloc_page_meta() {
        if (free_list_.empty()) throw std::runtime_error("paged KV pool exhausted");
        const uint32_t p = free_list_.back();
        free_list_.pop_back();
        ensure_storage_meta(p);
        std::fill(slot_pos_[size_t(p)].begin(), slot_pos_[size_t(p)].end(), -1);
        std::fill(slot_hash_[size_t(p)].begin(), slot_hash_[size_t(p)].end(), uint64_t(0));
        refcount_[size_t(p)] = 1;
        return p;
    }

    uint32_t alloc_page() {
        if (free_list_.empty()) throw std::runtime_error("paged KV pool exhausted");
        const uint32_t p = free_list_.back();
        free_list_.pop_back();
        ensure_storage(p);
        std::fill(slot_pos_[size_t(p)].begin(), slot_pos_[size_t(p)].end(), -1);
        std::fill(slot_hash_[size_t(p)].begin(), slot_hash_[size_t(p)].end(), uint64_t(0));
        refcount_[size_t(p)] = 1;
        return p;
    }

    void release_page(uint32_t p) {
        int& rc = refcount_.at(size_t(p));
        if (rc <= 0) throw std::logic_error("double free of KV page");
        if (--rc == 0) free_list_.push_back(p);
    }

    void copy_page_contents(uint32_t src, uint32_t dst) {
        ensure_storage(dst);
        std::memcpy(k_pages_[size_t(dst)].data(), k_pages_[size_t(src)].data(), page_stride_);
        std::memcpy(v_pages_[size_t(dst)].data(), v_pages_[size_t(src)].data(), page_stride_);
        std::memcpy(k_scales_[size_t(dst)].data(), k_scales_[size_t(src)].data(), meta_page_stride_ * sizeof(float));
        std::memcpy(v_scales_[size_t(dst)].data(), v_scales_[size_t(src)].data(), meta_page_stride_ * sizeof(float));
        slot_pos_[size_t(dst)] = slot_pos_[size_t(src)];
        slot_hash_[size_t(dst)] = slot_hash_[size_t(src)];
    }

    uint32_t ensure_unique_page(SeqState& s, int lp) {
        const uint32_t old = s.pages[size_t(lp)];
        if (refcount_[size_t(old)] == 1) return old;
        const uint32_t fresh = alloc_page();
        copy_page_contents(old, fresh);
        release_page(old);
        s.pages[size_t(lp)] = fresh;
        ++cow_copies_;
        return fresh;
    }
};

struct HybridKVConfig {
    std::vector<bool> is_sliding = glimmer_sliding_mask();
    int max_ctx = kMaxCtx64K;
    int window = kGlimmerWindow;
    int ring = 2176;
    int slack = 64;
    int kv_heads = kGlimmerKVHeads;
    int head_dim = kGlimmerHeadDim;
    int max_rows = 16;
    int paged_pool_pages = 1024 + 64;
};

class ModelKVCache {
  public:
    explicit ModelKVCache(HybridKVConfig cfg = {}) : cfg_(std::move(cfg)) {
        const RingConfig rcfg{cfg_.window, cfg_.ring, cfg_.slack, cfg_.kv_heads, cfg_.head_dim, cfg_.max_rows};
        const PagedConfig pcfg{cfg_.max_ctx, cfg_.paged_pool_pages, cfg_.kv_heads, cfg_.head_dim, cfg_.max_rows};
        for (size_t l = 0; l < cfg_.is_sliding.size(); ++l) {
            if (cfg_.is_sliding[l]) {
                layer_idx_.push_back(int(sliding_.size()));
                sliding_.emplace_back(rcfg);
            } else {
                layer_idx_.push_back(int(full_.size()));
                full_.emplace_back(pcfg);
                full_seq_.push_back(full_.back().create_sequence());
            }
        }
    }

    int layers() const { return int(cfg_.is_sliding.size()); }
    bool is_sliding(int layer) const { return cfg_.is_sliding.at(size_t(layer)); }
    int logical_len() const { return len_; }
    size_t sliding_layers() const { return sliding_.size(); }
    size_t full_layers() const { return full_.size(); }

    SlidingRingKV& sliding(int layer) {
        if (!is_sliding(layer)) throw std::logic_error("layer is full attention");
        return sliding_[size_t(layer_idx_[size_t(layer)])];
    }
    const SlidingRingKV& sliding(int layer) const {
        if (!is_sliding(layer)) throw std::logic_error("layer is full attention");
        return sliding_[size_t(layer_idx_[size_t(layer)])];
    }
    PagedFullKV& full(int layer) {
        if (is_sliding(layer)) throw std::logic_error("layer is sliding attention");
        return full_[size_t(layer_idx_[size_t(layer)])];
    }
    const PagedFullKV& full(int layer) const {
        if (is_sliding(layer)) throw std::logic_error("layer is sliding attention");
        return full_[size_t(layer_idx_[size_t(layer)])];
    }
    int full_seq_id(int layer) const { return full_seq_.at(size_t(layer_idx_.at(size_t(layer)))); }

    void reset() {
        for (auto& s : sliding_) s.reset();
        for (size_t i = 0; i < full_.size(); ++i) full_[i].free_sequence(full_seq_[i]);
        len_ = 0;
    }

    void trim_to(int new_len) {
        if (new_len == 0) {
            reset();
            return;
        }
        for (auto& s : sliding_) s.trim_to(new_len);
        for (size_t i = 0; i < full_.size(); ++i) full_[i].trim_to(full_seq_[i], new_len);
        len_ = new_len;
    }

    void set_meta_only(bool on) {
        meta_only_ = on;
        for (auto& s : sliding_) s.set_meta_only(on);
        for (auto& f : full_) f.set_meta_only(on);
    }

    void step_back(int new_len) {
        if (new_len < 0 || new_len > len_) throw std::invalid_argument("a step back must stay inside the text");
        for (auto& s : sliding_) s.restore_window(new_len, {});
        for (size_t i = 0; i < full_.size(); ++i) full_[i].trim_to(full_seq_[i], new_len);
        len_ = new_len;
    }
    void sit(int seat) {
        if (seat == seat_) return;
        if (int(away_.size()) <= std::max(seat, seat_)) away_.resize(size_t(std::max(seat, seat_)) + 1);
        away_[size_t(seat_)] = Seat{true, std::move(sliding_), std::move(full_seq_), len_};
        Seat& to = away_[size_t(seat)];
        if (!to.made) {
            const RingConfig rcfg{cfg_.window, cfg_.ring, cfg_.slack, cfg_.kv_heads, cfg_.head_dim, cfg_.max_rows};
            for (bool slides : cfg_.is_sliding)
                if (slides) {
                    to.sliding.emplace_back(rcfg);
                    to.sliding.back().set_meta_only(meta_only_);
                }
            for (auto& f : full_) to.full_seq.push_back(f.create_sequence());
        }
        sliding_ = std::move(to.sliding);
        full_seq_ = std::move(to.full_seq);
        len_ = to.len;
        seat_ = seat;
    }
    int free_pages() const {
        int least = std::numeric_limits<int>::max();
        for (const auto& f : full_) least = std::min(least, f.free_pages());
        return least;
    }
    bool meta_only() const { return meta_only_; }

    void write_meta(int layer, int logical_pos, uint64_t hash) {
        if (is_sliding(layer)) {
            sliding(layer).write_meta(logical_pos, hash);
        } else {
            full(layer).write_meta(full_seq_id(layer), logical_pos, hash);
        }
        len_ = std::max(len_, logical_pos + 1);
    }

    void write_draft_row_meta(int layer, int row_idx, int logical_pos, uint64_t hash) {
        if (is_sliding(layer)) {
            sliding(layer).write_draft_row_meta(row_idx, logical_pos, hash);
        } else {
            full(layer).write_draft_row_meta(full_seq_id(layer), row_idx, logical_pos, hash);
        }
    }

    void write_f32(int layer, int logical_pos, uint64_t hash, const float* k_src, const float* v_src) {
        if (is_sliding(layer)) {
            sliding(layer).write_f32(logical_pos, hash, k_src, v_src);
        } else {
            full(layer).write_f32(full_seq_id(layer), logical_pos, hash, k_src, v_src);
        }
        len_ = std::max(len_, logical_pos + 1);
    }

    void begin_draft(int base_pos) {
        for (auto& s : sliding_) s.begin_draft(base_pos);
        for (size_t i = 0; i < full_.size(); ++i) full_[i].begin_draft(full_seq_[i], base_pos);
    }

    void write_draft_row_f32(int layer, int row_idx, int logical_pos, uint64_t hash, const float* k_src, const float* v_src) {
        if (is_sliding(layer)) {
            sliding(layer).write_draft_row_f32(row_idx, logical_pos, hash, k_src, v_src);
        } else {
            full(layer).write_draft_row_f32(full_seq_id(layer), row_idx, logical_pos, hash, k_src, v_src);
        }
    }

    void commit_draft(const std::vector<int>& path) {
        int base = len_;
        if (!sliding_.empty()) {
            sliding_[0].commit_draft(path);
            base = sliding_[0].logical_len();
            for (size_t i = 1; i < sliding_.size(); ++i) sliding_[i].commit_draft(path);
        }
        for (size_t i = 0; i < full_.size(); ++i) {
            full_[i].commit_draft(full_seq_[i], path);
            base = full_[i].logical_len(full_seq_[i]);
        }
        len_ = base;
    }

    void rollback_draft() {
        for (auto& s : sliding_) s.rollback_draft();
        for (size_t i = 0; i < full_.size(); ++i) full_[i].rollback_draft(full_seq_[i]);
    }

    size_t total_bytes() const {
        size_t total = 0;
        for (const auto& s : sliding_) total += s.total_bytes();
        for (const auto& f : full_) total += f.allocated_bytes();
        return total;
    }

    int64_t wrapped_rollbacks() const {
        int64_t n = 0;
        for (const auto& s : sliding_) n = std::max(n, s.wrapped_rollback_count());
        return n;
    }

    void audit() const {
        for (const auto& s : sliding_) s.audit();
        for (const auto& f : full_) f.audit();
    }

  private:
    HybridKVConfig cfg_;
    std::vector<int> layer_idx_;
    std::vector<SlidingRingKV> sliding_;
    std::vector<PagedFullKV> full_;
    std::vector<int> full_seq_;
    int len_ = 0;
    bool meta_only_ = false;
    struct Seat {
        bool made = false;
        std::vector<SlidingRingKV> sliding;
        std::vector<int> full_seq;
        int len = 0;
    };
    std::vector<Seat> away_;
    int seat_ = 0;
};

}
