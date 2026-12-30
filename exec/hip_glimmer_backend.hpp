#pragma once
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "../forge_paths.hpp"
#include <windows.h>
#endif

#include <io.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "../sched/kv_cache.hpp"
#include "forge_engine_hip_abi.h"

namespace forge::exec {

struct HipBackendOptions {
    std::string hub_pack = forge::model_path("forge/hub-52.pack");
    std::string twin_pack = forge::model_path("forge/twin-52.pack");
    std::string model_dir = forge::model_path("muse-glimmer-1.5/int4");
    std::string dll_path;
    int ctx = 65536;
    int window = 2048;
    int ring = 2176;
    int layers = 52;
    int pool_pages = 1040;
    bool fp16_wire = true;
    int bus_hub = 3;
    int bus_twin = 6;
    std::string drafter_dir;
    std::string drafter_order;
    bool use_reader = false;
};

class HipGlimmerRuntime {
  public:
    explicit HipGlimmerRuntime(const HipBackendOptions& opts) : opts_(opts) {
        if (_access(opts_.hub_pack.c_str(), 0) != 0) {
            throw std::runtime_error("HIP backend missing hub pack: " + opts_.hub_pack);
        }
        if (_access(opts_.twin_pack.c_str(), 0) != 0) {
            throw std::runtime_error("HIP backend missing twin pack: " + opts_.twin_pack);
        }
        const std::string dll = resolve_dll_path(opts_.dll_path);
        if (dll.empty()) {
            if (!opts_.dll_path.empty()) {
                throw std::runtime_error("HIP backend DLL not found: " + opts_.dll_path);
            }
            throw std::runtime_error("HIP backend DLL forge_hip_glimmer.dll not found; build with build_hip_bridge.bat");
        }
        if (opts_.dll_path.empty()) {
            const std::string shard = opts_.model_dir + "/model-00001-of-00004.safetensors";
            if (_access(shard.c_str(), 0) != 0) {
                throw std::runtime_error("HIP backend missing embedding shard: " + shard);
            }
        }
        load_library(dll);
#ifdef _WIN32
        if (!opts_.drafter_dir.empty())
            if (const auto begin = reinterpret_cast<void (*)(const char*, const char*, const char*)>(GetProcAddress(mod_, "forge_drafter_begin"))) begin(opts_.drafter_dir.c_str(), opts_.model_dir.c_str(), opts_.drafter_order.c_str());
        if (opts_.use_reader)
            if (const auto expect = reinterpret_cast<void (*)()>(GetProcAddress(mod_, "forge_hip_expect_reader"))) expect();
#endif

        ForgeHipConfig cfg{};
        cfg.hub_pack = opts_.hub_pack.c_str();
        cfg.twin_pack = opts_.twin_pack.c_str();
        cfg.model_dir = opts_.model_dir.c_str();
        cfg.ctx = opts_.ctx;
        cfg.window = opts_.window;
        cfg.ring = opts_.ring;
        cfg.layers = opts_.layers;
        cfg.pool_pages = opts_.pool_pages;
        cfg.use_fp16_wire = opts_.fp16_wire ? 1 : 0;
        cfg.bus_hub = opts_.bus_hub;
        cfg.bus_twin = opts_.bus_twin;

        char err[512] = {};
        const int rc = fn_create_(&cfg, &handle_, err, sizeof(err));
        if (rc != 0 || !handle_) {
            unload();
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_create failed");
        }
        fn_info_(handle_, &info_);
    }

    HipGlimmerRuntime(const HipGlimmerRuntime&) = delete;
    HipGlimmerRuntime& operator=(const HipGlimmerRuntime&) = delete;

    ~HipGlimmerRuntime() { unload(); }

    const ForgeHipInfo& info() const { return info_; }
    void* native_handle() const { return handle_; }

    int embed_raw(int32_t token_id, float* out_hidden) const {
        if (!fn_embed_raw_) return -1;
        char err[256] = {};
        return fn_embed_raw_(handle_, token_id, out_hidden, err, sizeof(err));
    }

    static int embed_raw_trampoline(void* ctx, int32_t token_id, float* out_hidden) {
        return static_cast<const HipGlimmerRuntime*>(ctx)->embed_raw(token_id, out_hidden);
    }

    bool supports_taps() const { return fn_forward_taps_ != nullptr && fn_read_taps_ != nullptr; }
    bool supports_topk() const { return fn_forward_topk_ != nullptr; }
    bool supports_queue_ahead() const { return fn_queue_ahead_ != nullptr && fn_fire_topk_ != nullptr; }
    bool supports_peer_taps() const { return fn_push_taps_ != nullptr && fn_get_streams_ != nullptr; }
    bool drafts() const { return fn_propose_ != nullptr; }

    int propose(int base_pos, forge::sched::Token anchor, int most, forge::sched::Token* tokens, float* probs) {
        int32_t count = 0;
        char err[512] = {};
        if (fn_propose_ && fn_propose_(handle_, base_pos, anchor, most, tokens, probs, &count, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_propose failed");
        }
        return count;
    }

    bool share_noise(uint64_t seed, float inv_t, float cut) {
        char err[512] = {};
        if (!fn_noise_) return false;
        if (fn_noise_(handle_, seed, inv_t, cut, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_noise failed");
        }
        return true;
    }

    void keep_point() {
        char err[512] = {};
        if (fn_keep_point_ && fn_keep_point_(handle_, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_keep_point failed");
        }
    }

    bool supports_prefill() const { return fn_prefill_ != nullptr || reads_; }
    bool reads_with_taps() const { return reads_; }

    bool open_reader() {
        if (!fn_open_reader_) return false;
        char err[512] = {};
        const bool opened = fn_open_reader_(handle_, err, sizeof(err)) == 0;
        if (!opened) std::fprintf(stderr, "forge reader not opened: %s\n", err);
        return reads_ = opened && has_tap_reader();
    }
    void close_reader() {
        if (!fn_close_reader_ || (has_tap_reader() && !reads_)) return;
        reads_ = false;
        plain(fn_close_reader_, "forge_hip_close_reader");
    }
    void quiet() {
        if (fn_quiet_) plain(fn_quiet_, "forge_hip_quiet");
    }
    bool chats(int count) {
        if (!fn_chats_ || !fn_sit_) return false;
        number(fn_chats_, count, "forge_hip_chats");
        return true;
    }
    void sit(int chat) { number(fn_sit_, chat, "forge_hip_sit"); }
    bool pairs() const { return info_.rows == 16 && fn_sit_two_ && fn_queue_two_ && fn_commit_two_ && fn_fire_topk_; }
    void sit_two(int one, int two) {
        char err[512] = {};
        if (fn_sit_two_(handle_, one, two, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_hip_sit_two failed");
    }
    void stage_two(int which, int committed_len, const forge::sched::ModelKVCache& kv) {
        const uint32_t* const* tables = nullptr;
        pair_.committed_len[which] = committed_len;
        prepare_page_tables(committed_len, kv, pair_.num_global_layers, pair_.num_global_pages[which], tables);
        pair_tables_[which].swap(page_tables_);
        pair_ptrs_[which] = pt_ptrs_;
        pair_.global_page_tables[which] = pair_ptrs_[which].data();
    }
    void queue_two(int max_k) {
        char err[512] = {};
        if (fn_queue_two_(handle_, &pair_, max_k, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_hip_queue_two failed");
    }
    const ForgeHipTopKRow* fire_two(const std::vector<forge::sched::Token>& row_tokens, const std::vector<int>& row_pos, const std::vector<uint32_t>& anc, int max_k) {
        ForgeHipBatch batch{};
        batch.committed_len = pair_.committed_len[0];
        batch.active_rows = int32_t(row_tokens.size());
        batch.need_logits = 1;
        batch.row_tokens = row_tokens.data();
        batch.row_pos = row_pos.data();
        batch.anc = anc.data();
        if (topk_buf_.size() < row_tokens.size()) topk_buf_.resize(row_tokens.size());
        char err[512] = {};
        if (fn_fire_topk_(handle_, &batch, topk_buf_.data(), max_k, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_hip_fire_topk failed");
        return topk_buf_.data();
    }
    void commit_two(const std::vector<int>& src_rows, const std::vector<int32_t>& local, const std::vector<std::vector<int32_t>>& global, int first_of_two) {
        std::vector<const int32_t*> to;
        for (const std::vector<int32_t>& g : global) to.push_back(g.data());
        const ForgeHipCommit c{int32_t(src_rows.size()), src_rows.data(), local.data(), int32_t(to.size()), to.data()};
        char err[512] = {};
        if (fn_commit_two_(handle_, &c, first_of_two, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_hip_commit_two failed");
    }
    void drop(int chat) {
        if (fn_drop_) number(fn_drop_, chat, "forge_hip_drop");
    }
    bool drops() const { return fn_drop_ != nullptr; }
    bool marks() const { return fn_mark_ && fn_back_; }
    void mark(int place) { number(fn_mark_, place, "forge_hip_mark"); }
    void back(int place) { number(fn_back_, place, "forge_hip_back"); }
    bool shelves() const { return fn_shelve_ != nullptr; }
    void shelve(bool out, int place, const std::string& path, const forge::sched::ModelKVCache& kv, int count) {
        int layers = 0, pages = 0;
        const uint32_t* const* tables = nullptr;
        prepare_page_tables(count, kv, layers, pages, tables);
        char err[512] = {};
        if (fn_shelve_(handle_, out, place, path.c_str(), layers, tables, count, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_hip_shelve failed");
    }
    bool shows() const { return fn_show_ != nullptr || fn_show_at_ != nullptr; }
    bool wants_grid() const { return fn_show_at_ != nullptr; }
    void show(const std::vector<int32_t>& ids, const std::vector<const float*>& rows, const std::vector<int32_t>& places) {
        char err[512] = {};
        const int32_t count = int32_t(ids.size());
        if ((fn_show_at_ ? fn_show_at_(handle_, count, ids.data(), rows.data(), places.data(), err, sizeof(err)) : fn_show_(handle_, count, ids.data(), rows.data(), err, sizeof(err))) != 0) throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_show failed");
    }
    void place_taps(int first_pos, int count) {
        char err[512] = {};
        if (fn_place_taps_(handle_, first_pos, count, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_place_taps failed");
    }

    int prefill(
        const std::vector<forge::sched::Token>& tokens,
        int start_pos,
        const forge::sched::ModelKVCache& kv,
        bool want_logits,
        int max_chunks,
        const volatile int32_t* cancel_flag,
        std::vector<float>* out_last_logits,
        ForgeHipPrefillStats* out_stats,
        int tap_from) {
        if (!supports_prefill()) throw std::runtime_error("HIP backend DLL missing forge_hip_prefill");
        if (tokens.empty()) {
            if (out_stats) *out_stats = {};
            return 0;
        }
        const int cover_len = start_pos + int(tokens.size());
        int gl = 0, np = 0;
        const uint32_t* const* pts = nullptr;
        prepare_page_tables(cover_len, kv, gl, np, pts);
        ForgeHipPrefillReq req{};
        req.tokens = tokens.data();
        req.count = int32_t(tokens.size());
        req.start_pos = int32_t(start_pos);
        req.num_global_layers = gl;
        req.num_global_pages = np;
        req.global_page_tables = pts;
        req.want_logits = want_logits ? 1 : 0;
        req.max_chunks = max_chunks;
        req.cancel_flag = cancel_flag;
        if (want_logits && out_last_logits) out_last_logits->resize(size_t(info_.vocab));
        ForgeHipPrefillStats st{};
        char err[512] = {};
        const int rc = reads_ ? fn_read_(handle_, &req, int32_t(tap_from), &st, err, sizeof(err)) : fn_prefill_(
            handle_,
            &req,
            (want_logits && out_last_logits) ? out_last_logits->data() : nullptr,
            &st,
            err,
            sizeof(err));
        if (out_stats) *out_stats = st;
        if (rc == 0 || rc == 3) return rc;
        throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_prefill failed");
    }

    void get_streams(void** out_hub_stream, void** out_twin_stream, int32_t* out_direct_p2p) const {
        if (!fn_get_streams_) {
            if (out_hub_stream) *out_hub_stream = nullptr;
            if (out_twin_stream) *out_twin_stream = nullptr;
            if (out_direct_p2p) *out_direct_p2p = 0;
            return;
        }
        fn_get_streams_(handle_, out_hub_stream, out_twin_stream, out_direct_p2p);
    }

    ForgeHipStats stats() const {
        ForgeHipStats s{};
        if (fn_stats_) fn_stats_(handle_, &s);
        return s;
    }

    void push_taps(const std::vector<int>& rows, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq) {
        if (rows.empty()) return;
        if (!fn_push_taps_) throw std::runtime_error("HIP backend DLL missing forge_hip_push_taps");
        r32_buf_.assign(rows.begin(), rows.end());
        char err[512] = {};
        if (fn_push_taps_(handle_, r32_buf_.data(), int32_t(r32_buf_.size()), dst_ctx_feats, dst_flag_dev, seq, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_push_taps failed");
        }
    }

    void read_taps(const std::vector<int>& rows, std::vector<float>& out_taps) {
        if (rows.empty()) {
            out_taps.clear();
            return;
        }
        if (!fn_read_taps_) throw std::runtime_error("HIP backend DLL missing forge_hip_read_taps");
        constexpr size_t kFeat = 5u * 6656u;
        out_taps.resize(rows.size() * kFeat);
        r32_buf_.assign(rows.begin(), rows.end());
        char err[512] = {};
        if (fn_read_taps_(handle_, r32_buf_.data(), int32_t(r32_buf_.size()), out_taps.data(), err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_read_taps failed");
        }
    }

    void prepare_page_tables(int cover_len, const forge::sched::ModelKVCache& kv, int& out_gl, int& out_pages, const uint32_t* const*& out_ptrs) {
        if (global_layer_ids_.empty()) {
            for (int l = 0; l < kv.layers(); ++l) {
                if (!kv.is_sliding(l)) global_layer_ids_.push_back(l);
            }
        }
        const int global_layers = int(global_layer_ids_.size());
        page_tables_.resize(size_t(global_layers));
        pt_ptrs_.resize(size_t(global_layers), nullptr);
        const int num_pages = cover_len > 0 ? (cover_len + forge::sched::kPage - 1) / forge::sched::kPage : 0;
        for (int g = 0; g < global_layers; ++g) {
            const int l = global_layer_ids_[size_t(g)];
            const auto& full = kv.full(l);
            const int seq = kv.full_seq_id(l);
            auto& pt = page_tables_[size_t(g)];
            pt.resize(size_t(num_pages));
            for (int lp = 0; lp < num_pages; ++lp) pt[size_t(lp)] = full.physical_page(seq, lp);
            pt_ptrs_[size_t(g)] = pt.data();
        }
        out_gl = global_layers;
        out_pages = num_pages;
        out_ptrs = pt_ptrs_.empty() ? nullptr : pt_ptrs_.data();
    }

    void build_batch(
        int committed_len,
        const std::vector<forge::sched::Token>& row_tokens,
        const std::vector<int>& row_pos,
        const std::vector<int>& parents,
        const forge::sched::ModelKVCache& kv,
        bool commit_direct,
        bool need_logits,
        ForgeHipBatch& batch) {
        const int rows = int(row_tokens.size());
        if (rows < 1 || rows > info_.rows) {
            throw std::invalid_argument("HIP forward_batch rows outside [1, 16]");
        }
        if (int(row_pos.size()) != rows) {
            throw std::invalid_argument("HIP forward_batch row_pos size mismatch");
        }
        anc_buf_.assign(size_t(rows), 0u);
        for (int r = 0; r < rows; ++r) {
            uint32_t m = 1u << r;
            if (commit_direct && parents.empty()) {
                m = (1u << (r + 1)) - 1u;
            } else if (r > 0) {
                const int p = parents.at(size_t(r - 1));
                if (p < 0 || p >= r) throw std::invalid_argument("invalid parent index in HIP forward_batch");
                m |= anc_buf_[size_t(p)];
            }
            anc_buf_[size_t(r)] = m;
        }
        int cover_len = committed_len;
        if (commit_direct && info_.head_dim == 256) {
            for (int r = 0; r < rows; ++r) {
                cover_len = std::max(cover_len, row_pos[size_t(r)] + 1);
            }
        }
        int gl = 0, np = 0;
        const uint32_t* const* pts = nullptr;
        prepare_page_tables(cover_len, kv, gl, np, pts);
        wl_buf_.assign(size_t(rows), -1);
        wg_buf_.assign(size_t(rows), -1);
        if (commit_direct) {
            const int first_global = global_layer_ids_.empty() ? -1 : global_layer_ids_[0];
            for (int r = 0; r < rows; ++r) {
                const int p = row_pos[size_t(r)];
                wl_buf_[size_t(r)] = p % opts_.ring;
                if (first_global >= 0) {
                    const auto& full = kv.full(first_global);
                    const int seq = kv.full_seq_id(first_global);
                    wg_buf_[size_t(r)] = int32_t(full.physical_page(seq, p / forge::sched::kPage) * uint32_t(forge::sched::kPage) + uint32_t(p % forge::sched::kPage));
                }
            }
        }
        batch = {};
        batch.committed_len = committed_len;
        batch.active_rows = rows;
        batch.need_logits = need_logits ? 1 : 0;
        batch.commit_direct = commit_direct ? 1 : 0;
        batch.row_tokens = row_tokens.data();
        batch.row_pos = row_pos.data();
        batch.anc = anc_buf_.data();
        batch.write_slots_local = wl_buf_.data();
        batch.write_slots_global = wg_buf_.data();
        batch.num_global_layers = gl;
        batch.num_global_pages = np;
        batch.global_page_tables = pts;
    }

    void queue_ahead(int committed_len, int active_rows, bool need_logits, bool commit_direct, const forge::sched::ModelKVCache& kv, int max_k) {
        if (!fn_queue_ahead_) return;
        int gl = 0, np = 0;
        const uint32_t* const* pts = nullptr;
        prepare_page_tables(committed_len, kv, gl, np, pts);
        char err[512] = {};
        if (fn_queue_ahead_(handle_, committed_len, active_rows, need_logits ? 1 : 0, commit_direct ? 1 : 0, gl, np, pts, max_k, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_queue_ahead failed");
        }
    }

    const ForgeHipTopKRow* forward_batch_topk(
        int committed_len,
        const std::vector<forge::sched::Token>& row_tokens,
        const std::vector<int>& row_pos,
        const std::vector<int>& parents,
        const forge::sched::ModelKVCache& kv,
        bool commit_direct,
        bool need_logits,
        int max_k,
        bool fired_queued,
        std::vector<float>* out_taps = nullptr) {
        ForgeHipBatch batch{};
        build_batch(committed_len, row_tokens, row_pos, parents, kv, commit_direct, need_logits, batch);
        if (topk_buf_.size() < size_t(batch.active_rows)) topk_buf_.resize(size_t(batch.active_rows));
        if (out_taps) out_taps->resize(size_t(batch.active_rows) * 5u * 6656u);
        char err[512] = {};
        int rc = 0;
        if (fired_queued) {
            rc = fn_fire_topk_(handle_, &batch, need_logits ? topk_buf_.data() : nullptr, max_k, err, sizeof(err));
        } else {
            rc = fn_forward_topk_(handle_, &batch, need_logits ? topk_buf_.data() : nullptr, max_k, out_taps ? out_taps->data() : nullptr, err, sizeof(err));
        }
        if (rc != 0) throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_forward_topk failed");
        return need_logits ? topk_buf_.data() : nullptr;
    }

    std::vector<std::vector<float>> forward_batch(
        int committed_len,
        const std::vector<forge::sched::Token>& row_tokens,
        const std::vector<int>& row_pos,
        const std::vector<int>& parents,
        const forge::sched::ModelKVCache& kv,
        bool commit_direct,
        bool need_logits,
        std::vector<float>* out_taps = nullptr) {
        ForgeHipBatch batch{};
        build_batch(committed_len, row_tokens, row_pos, parents, kv, commit_direct, need_logits, batch);
        const int rows = batch.active_rows;
        if (need_logits) flat_logits_.resize(size_t(rows) * size_t(info_.vocab));
        if (out_taps) {
            if (!fn_forward_taps_) throw std::runtime_error("HIP backend DLL missing forge_hip_forward_taps");
            out_taps->resize(size_t(rows) * 5u * 6656u);
        }
        char err[512] = {};
        const int rc = out_taps
            ? fn_forward_taps_(handle_, &batch, need_logits ? flat_logits_.data() : nullptr, out_taps->data(), err, sizeof(err))
            : fn_forward_(handle_, &batch, need_logits ? flat_logits_.data() : nullptr, err, sizeof(err));
        if (rc != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_forward failed");
        }
        std::vector<std::vector<float>> out;
        if (need_logits) {
            out.resize(size_t(rows));
            for (int r = 0; r < rows; ++r) {
                const float* src = flat_logits_.data() + size_t(r) * size_t(info_.vocab);
                out[size_t(r)].assign(src, src + info_.vocab);
            }
        }
        return out;
    }

    void sync_commit(const std::vector<int>& src_rows, const std::vector<int>& target_pos, const forge::sched::ModelKVCache& kv) {
        const int count = int(src_rows.size());
        if (count <= 0) return;
        if (int(target_pos.size()) != count) throw std::invalid_argument("sync_commit target_pos mismatch");
        commit_dst_local_.resize(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) commit_dst_local_[size_t(i)] = target_pos[size_t(i)] % opts_.ring;
        if (global_layer_ids_.empty()) {
            for (int l = 0; l < kv.layers(); ++l) {
                if (!kv.is_sliding(l)) global_layer_ids_.push_back(l);
            }
        }
        const int global_layers = int(global_layer_ids_.size());
        commit_dst_global_.resize(static_cast<size_t>(global_layers));
        commit_dst_ptrs_.resize(size_t(global_layers), nullptr);
        for (int g = 0; g < global_layers; ++g) {
            const int l = global_layer_ids_[size_t(g)];
            const auto& full = kv.full(l);
            const int seq = kv.full_seq_id(l);
            auto& dg = commit_dst_global_[size_t(g)];
            dg.resize(size_t(count));
            for (int i = 0; i < count; ++i) {
                const int p = target_pos[size_t(i)];
                dg[size_t(i)] = int32_t(full.physical_page(seq, p / forge::sched::kPage) * uint32_t(forge::sched::kPage) + uint32_t(p % forge::sched::kPage));
            }
            commit_dst_ptrs_[size_t(g)] = dg.data();
        }
        ForgeHipCommit c{};
        c.count = count;
        c.src_rows = src_rows.data();
        c.dst_slots_local = commit_dst_local_.data();
        c.num_global_layers = global_layers;
        c.dst_slots_global = commit_dst_ptrs_.empty() ? nullptr : commit_dst_ptrs_.data();
        char err[512] = {};
        if (fn_commit_(handle_, &c, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_hip_commit_kv failed");
        }
    }

  private:
    HipBackendOptions opts_;
    void* handle_ = nullptr;
    ForgeHipInfo info_{};
#ifdef _WIN32
    HMODULE mod_ = nullptr;
    HMODULE hip_mod_ = nullptr;
    std::vector<DLL_DIRECTORY_COOKIE> dll_dirs_;
#endif
    ForgeHipCreateFn fn_create_ = nullptr;
    ForgeHipDestroyFn fn_destroy_ = nullptr;
    ForgeHipForwardFn fn_forward_ = nullptr;
    ForgeHipForwardTapsFn fn_forward_taps_ = nullptr;
    ForgeHipForwardTopKFn fn_forward_topk_ = nullptr;
    ForgeHipQueueAheadFn fn_queue_ahead_ = nullptr;
    ForgeHipFireTopKFn fn_fire_topk_ = nullptr;
    ForgeHipReadTapsFn fn_read_taps_ = nullptr;
    ForgeHipPushTapsFn fn_push_taps_ = nullptr;
    ForgeHipGetStreamsFn fn_get_streams_ = nullptr;
    ForgeHipEmbedRawFn fn_embed_raw_ = nullptr;
    ForgeHipCommitFn fn_commit_ = nullptr;
    ForgeHipInfoFn fn_info_ = nullptr;
    ForgeHipStatsFn fn_stats_ = nullptr;
    ForgeHipPrefillFn fn_prefill_ = nullptr;
    ForgeHipProposeFn fn_propose_ = nullptr;
    ForgeHipKeepPointFn fn_keep_point_ = nullptr;
    ForgeHipNoiseFn fn_noise_ = nullptr;
    ForgeHipPlainFn fn_open_reader_ = nullptr, fn_close_reader_ = nullptr, fn_quiet_ = nullptr;
    ForgeHipShelveFn fn_shelve_ = nullptr;
    ForgeHipNumberFn fn_chats_ = nullptr, fn_sit_ = nullptr, fn_drop_ = nullptr, fn_mark_ = nullptr, fn_back_ = nullptr;
    ForgeHipReadFn fn_read_ = nullptr;
    ForgeHipTwoNumbersFn fn_sit_two_ = nullptr;
    ForgeHipQueueTwoFn fn_queue_two_ = nullptr;
    ForgeHipCommitTwoFn fn_commit_two_ = nullptr;
    ForgeHipPlaceTapsFn fn_place_taps_ = nullptr;
    ForgeHipShowFn fn_show_ = nullptr;
    ForgeHipShowAtFn fn_show_at_ = nullptr;
    bool reads_ = false;
    std::vector<int> global_layer_ids_;
    std::vector<uint32_t> anc_buf_;
    std::vector<int32_t> wl_buf_, wg_buf_, r32_buf_;
    std::vector<std::vector<uint32_t>> page_tables_;
    std::vector<const uint32_t*> pt_ptrs_;
    ForgeHipPair pair_{};
    std::vector<std::vector<uint32_t>> pair_tables_[2];
    std::vector<const uint32_t*> pair_ptrs_[2];
    std::vector<int32_t> commit_dst_local_;
    std::vector<std::vector<int32_t>> commit_dst_global_;
    std::vector<const int32_t*> commit_dst_ptrs_;
    std::vector<float> flat_logits_;
    std::vector<ForgeHipTopKRow> topk_buf_;

    bool has_tap_reader() const { return fn_read_ && fn_place_taps_; }
    void plain(ForgeHipPlainFn fn, const char* what) {
        char err[512] = {};
        if (fn(handle_, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : what);
    }
    void number(ForgeHipNumberFn fn, int n, const char* what) {
        char err[512] = {};
        if (fn(handle_, n, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : what);
    }

    static std::string resolve_dll_path(const std::string& explicit_path) {
        if (!explicit_path.empty()) {
            return _access(explicit_path.c_str(), 0) == 0 ? explicit_path : "";
        }
#ifdef _WIN32
        char exe_buf[MAX_PATH] = {};
        const DWORD n = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            const std::filesystem::path beside = std::filesystem::path(exe_buf).parent_path() / "forge_hip_glimmer.dll";
            if (std::filesystem::exists(beside)) return beside.string();
        }
#endif
        return {};
    }

    void load_library(const std::string& dll_path) {
#ifdef _WIN32
        for (const auto& dir : forge::hip_dirs()) {
            const auto hip_bin = dir / L"amdhip64_7.dll";
            if (std::filesystem::exists(hip_bin)) {
                hip_mod_ = LoadLibraryExW(hip_bin.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                if (hip_mod_) break;
            }
        }
        for (const auto& dir : forge::hip_dirs()) {
            if (std::filesystem::exists(dir)) {
                if (DLL_DIRECTORY_COOKIE c = AddDllDirectory(dir.c_str())) dll_dirs_.push_back(c);
            }
        }
        const std::wstring wpath(dll_path.begin(), dll_path.end());
        mod_ = LoadLibraryExW(wpath.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!mod_) {
            const DWORD err = GetLastError();
            throw std::runtime_error("failed to load " + dll_path + " (win32 error " + std::to_string(err) + ")");
        }
        fn_create_ = reinterpret_cast<ForgeHipCreateFn>(GetProcAddress(mod_, "forge_hip_create"));
        fn_destroy_ = reinterpret_cast<ForgeHipDestroyFn>(GetProcAddress(mod_, "forge_hip_destroy"));
        fn_forward_ = reinterpret_cast<ForgeHipForwardFn>(GetProcAddress(mod_, "forge_hip_forward"));
        fn_forward_taps_ = reinterpret_cast<ForgeHipForwardTapsFn>(GetProcAddress(mod_, "forge_hip_forward_taps"));
        fn_forward_topk_ = reinterpret_cast<ForgeHipForwardTopKFn>(GetProcAddress(mod_, "forge_hip_forward_topk"));
        fn_queue_ahead_ = reinterpret_cast<ForgeHipQueueAheadFn>(GetProcAddress(mod_, "forge_hip_queue_ahead"));
        fn_fire_topk_ = reinterpret_cast<ForgeHipFireTopKFn>(GetProcAddress(mod_, "forge_hip_fire_topk"));
        fn_read_taps_ = reinterpret_cast<ForgeHipReadTapsFn>(GetProcAddress(mod_, "forge_hip_read_taps"));
        fn_push_taps_ = reinterpret_cast<ForgeHipPushTapsFn>(GetProcAddress(mod_, "forge_hip_push_taps"));
        fn_get_streams_ = reinterpret_cast<ForgeHipGetStreamsFn>(GetProcAddress(mod_, "forge_hip_get_streams"));
        fn_embed_raw_ = reinterpret_cast<ForgeHipEmbedRawFn>(GetProcAddress(mod_, "forge_hip_embed_raw"));
        fn_commit_ = reinterpret_cast<ForgeHipCommitFn>(GetProcAddress(mod_, "forge_hip_commit_kv"));
        fn_info_ = reinterpret_cast<ForgeHipInfoFn>(GetProcAddress(mod_, "forge_hip_info"));
        fn_stats_ = reinterpret_cast<ForgeHipStatsFn>(GetProcAddress(mod_, "forge_hip_stats"));
        fn_prefill_ = reinterpret_cast<ForgeHipPrefillFn>(GetProcAddress(mod_, "forge_hip_prefill"));
        fn_propose_ = reinterpret_cast<ForgeHipProposeFn>(GetProcAddress(mod_, "forge_hip_propose"));
        fn_keep_point_ = reinterpret_cast<ForgeHipKeepPointFn>(GetProcAddress(mod_, "forge_hip_keep_point"));
        fn_noise_ = reinterpret_cast<ForgeHipNoiseFn>(GetProcAddress(mod_, "forge_hip_noise"));
        fn_open_reader_ = reinterpret_cast<ForgeHipPlainFn>(GetProcAddress(mod_, "forge_hip_open_reader"));
        fn_close_reader_ = reinterpret_cast<ForgeHipPlainFn>(GetProcAddress(mod_, "forge_hip_close_reader"));
        fn_quiet_ = reinterpret_cast<ForgeHipPlainFn>(GetProcAddress(mod_, "forge_hip_quiet"));
        fn_chats_ = reinterpret_cast<ForgeHipNumberFn>(GetProcAddress(mod_, "forge_hip_chats"));
        fn_sit_ = reinterpret_cast<ForgeHipNumberFn>(GetProcAddress(mod_, "forge_hip_sit"));
        fn_sit_two_ = reinterpret_cast<ForgeHipTwoNumbersFn>(GetProcAddress(mod_, "forge_hip_sit_two"));
        fn_queue_two_ = reinterpret_cast<ForgeHipQueueTwoFn>(GetProcAddress(mod_, "forge_hip_queue_two"));
        fn_commit_two_ = reinterpret_cast<ForgeHipCommitTwoFn>(GetProcAddress(mod_, "forge_hip_commit_two"));
        fn_drop_ = reinterpret_cast<ForgeHipNumberFn>(GetProcAddress(mod_, "forge_hip_drop"));
        fn_shelve_ = reinterpret_cast<ForgeHipShelveFn>(GetProcAddress(mod_, "forge_hip_shelve"));
        fn_mark_ = reinterpret_cast<ForgeHipNumberFn>(GetProcAddress(mod_, "forge_hip_mark"));
        fn_back_ = reinterpret_cast<ForgeHipNumberFn>(GetProcAddress(mod_, "forge_hip_back"));
        fn_show_ = reinterpret_cast<ForgeHipShowFn>(GetProcAddress(mod_, "forge_hip_show"));
        fn_show_at_ = reinterpret_cast<ForgeHipShowAtFn>(GetProcAddress(mod_, "forge_hip_show_at"));
        fn_read_ = reinterpret_cast<ForgeHipReadFn>(GetProcAddress(mod_, "forge_hip_read"));
        fn_place_taps_ = reinterpret_cast<ForgeHipPlaceTapsFn>(GetProcAddress(mod_, "forge_hip_place_taps"));
        if (!fn_create_ || !fn_destroy_ || !fn_forward_ || !fn_commit_ || !fn_info_) {
            unload();
            throw std::runtime_error("missing exported symbols in " + dll_path);
        }
#else
        (void)dll_path;
        throw std::runtime_error("HIP DLL loader implemented for Windows only");
#endif
    }

    void unload() {
        if (handle_ && fn_destroy_) {
            fn_destroy_(handle_);
            handle_ = nullptr;
        }
#ifdef _WIN32
        if (mod_) {
            FreeLibrary(mod_);
            mod_ = nullptr;
        }
        if (hip_mod_) {
            FreeLibrary(hip_mod_);
            hip_mod_ = nullptr;
        }
        for (DLL_DIRECTORY_COOKIE c : dll_dirs_) RemoveDllDirectory(c);
        dll_dirs_.clear();
#endif
    }
};

}
