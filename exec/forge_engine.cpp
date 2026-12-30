#include "../forge_paths.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <future>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "prefix_cache.hpp"
#include "kv_cache.hpp"
#include "sampler.hpp"
#include "spec_decode.hpp"
#include "forge_drafter.hpp"
#include "hip_glimmer_backend.hpp"
#include "picture_shelf.hpp"
#include "chat_shelf.hpp"
#include "../mem/paced_loader.hpp"

namespace forge::exec {

using forge::sched::Bookmarks;
using forge::sched::CopyIndex;
using forge::sched::DraftProposal;
using forge::sched::HybridKVConfig;
using forge::sched::ModelKVCache;
using forge::sched::Open;
using forge::sched::StateSpec;
using forge::sched::Token;
using forge::sched::Tokens;
using forge::sched::VerifyResult;
using forge::sched::glimmer_sliding_mask;
using forge::sched::kv_token_hash;

struct EngineConfig {
    int ctx = 65536;
    int rows = 16;
    int window = 2048;
    int ring = 2176;
    int slack = 64;
    int layers = 4;
    int global_layers = 0;
    int kv_heads = 2;
    int head_dim = 16;
    int vocab = 256;
    bool layers_set = false;
    bool kv_heads_set = false;
    bool head_dim_set = false;
    bool vocab_set = false;
    bool rows_set = false;
    int copy_match = 6;
    int copy_least = 3;
    bool spec = true;
    bool use_copy = true;
    bool use_drafter = false;
    std::string backend = "deterministic";
    std::string hub_pack = forge::model_path("forge/hub-52.pack");
    std::string twin_pack = forge::model_path("forge/twin-52.pack");
    std::string model_dir = forge::model_path("muse-glimmer-1.5/int4");
    std::string hip_dll;
    std::string drafter_dir = forge::model_path("muse-glimmer-1.5/int4-assistant");
    std::string drafter_dll;
    std::string drafter_vocab_order = forge::model_path("muse-glimmer-1.5/vocab_order.bin");
    int drafter_bus = 6;
    int drafter_head_n = -1;
    int drafter_xcap = 2048;
    int drafter_help_bus = -1;
    int drafter_fs = 9984;
    int drafter_hs = 24576;
    bool drafter_kv_fp16 = true;
    bool use_topk = true;
    bool use_queue_ahead = true;
    bool use_peer_taps = true;
    int prefill_max_chunks = 8;
    int shared_chunks = 0;
    bool use_reader = true;
    int reader_least = 256;
    int slots = 0;
    int chats = 0;
    int marks = -1;
    int write_run = 12;
    int pair_run = 0;
    bool share = true;
    int read_run = 12;
    std::string openings;
    int openings_gb = 16;
    int openings_after = 3000;
    int chat_tokens = 0;
    double drafter_tau = 1.5;
    bool drafter_shares = true;
    bool recurrent = false;
    bool fp16_wire = true;
    int bus_hub = 3;
    int bus_twin = 6;
    std::vector<Token> script_tokens{};
    int pace_ms = 0;
    int fail_after = -1;
    std::string fail_mark{};
};

inline uint64_t hash_mix(uint64_t h, Token tok) {
    return ((h ^ uint64_t(uint32_t(tok) + 0x9E3779B9u)) * 0x100000001B3ull + 0x51ED27ull);
}

class EngineBackend {
  public:
    virtual ~EngineBackend() = default;
    virtual const char* name() const = 0;
    virtual bool is_batched_gpu() const { return false; }
    virtual void fill_kv(int layer, int pos, Token tok, uint64_t h, std::vector<float>& k, std::vector<float>& v) const = 0;
    virtual std::vector<float> logits(uint64_t h, Token prev, Token curr, int pos, const std::vector<Token>& script) const = 0;
    virtual std::vector<std::pair<Token, double>> draft_next(uint64_t h, Token prev, Token curr, const std::vector<Token>& script) const = 0;
    virtual std::vector<std::vector<float>> forward_batch(
        int committed_len,
        const Tokens& row_tokens,
        const std::vector<int>& row_pos,
        const std::vector<int>& parents,
        const ModelKVCache& kv,
        bool commit_direct,
        bool need_logits,
        std::vector<float>* out_taps = nullptr) {
        (void)committed_len;
        (void)row_tokens;
        (void)row_pos;
        (void)parents;
        (void)kv;
        (void)commit_direct;
        (void)need_logits;
        (void)out_taps;
        throw std::logic_error("forward_batch not supported by this backend");
    }
    virtual void read_taps(const std::vector<int>& rows, std::vector<float>& out_taps) {
        (void)rows;
        out_taps.clear();
    }
    virtual bool supports_fast_path() const { return false; }
    virtual bool supports_queue_ahead() const { return false; }
    virtual bool supports_peer_taps() const { return false; }
    virtual bool supports_prefill() const { return false; }
    virtual int prefill(
        const Tokens&, int, const ModelKVCache&, bool, int,
        const volatile int32_t*, std::vector<float>*, ForgeHipPrefillStats*, int = -1) {
        throw std::logic_error("prefill not supported by this backend");
    }
    virtual bool drafts() const { return false; }
    virtual int propose(int, Token, int, Token*, float*) { return 0; }
    virtual void keep_point() {}
    virtual bool share_noise(uint64_t, float, float) { return false; }
    virtual bool reads_with_taps() const { return false; }
    virtual bool open_reader() { return false; }
    virtual void close_reader() {}
    virtual void quiet() {}
    virtual bool chats(int) { return false; }
    virtual void sit(int) {}
    virtual bool pairs() const { return false; }
    virtual void sit_two(int, int) {}
    virtual void stage_two(int, int, const ModelKVCache&) {}
    virtual void queue_two(int) {}
    virtual const ForgeHipTopKRow* fire_two(const Tokens&, const std::vector<int>&, const std::vector<uint32_t>&, int) { return nullptr; }
    virtual void commit_two(const std::vector<int>&, const std::vector<int32_t>&, const std::vector<std::vector<int32_t>>&, int) {}
    virtual void drop(int) {}
    virtual bool one_state() const { return false; }
    virtual bool marks() const { return false; }
    virtual void mark(int) {}
    virtual void back(int) {}
    virtual bool shelves() const { return false; }
    virtual void shelve(bool, int, const std::string&, const ModelKVCache&, int) {}
    virtual bool shows() const { return false; }
    virtual bool wants_grid() const { return false; }
    virtual void show(const std::vector<int32_t>&, const std::vector<const float*>&, const std::vector<int32_t>&) {}
    virtual void place_taps(int, int) {}
    virtual void get_streams(void**, void**, int32_t*) const {}
    virtual void push_taps(const std::vector<int>&, float*, uint32_t*, uint32_t) {}
    virtual void queue_ahead(int, int, bool, bool, const ModelKVCache&, int) {}
    virtual const ForgeHipTopKRow* forward_batch_topk(
        int, const Tokens&, const std::vector<int>&, const std::vector<int>&,
        const ModelKVCache&, bool, bool, int, bool, std::vector<float>* = nullptr) {
        return nullptr;
    }
    virtual ForgeHipStats gpu_stats() const { return {}; }
    virtual bool has_hip_info() const { return false; }
    virtual ForgeHipInfo hip_info() const { return {}; }
    virtual ForgeEmbedRawFn raw_embed_fn() const { return nullptr; }
    virtual void* raw_embed_ctx() const { return nullptr; }
    virtual void sync_commit(const std::vector<int>& src_rows, const std::vector<int>& target_pos, const ModelKVCache& kv) {
        (void)src_rows;
        (void)target_pos;
        (void)kv;
    }
};

class DeterministicBackend final : public EngineBackend {
  public:
    explicit DeterministicBackend(int vocab, int kv_heads, int head_dim)
        : vocab_(vocab), kv_heads_(kv_heads), head_dim_(head_dim) {}

    const char* name() const override { return "deterministic"; }
    bool chats(int) override { return true; }
    bool shows() const override { return true; }
    bool open_reader() override { return reader_ = true; }
    void close_reader() override { reader_ = false; }
    bool reads_with_taps() const override { return reader_; }

    void fill_kv(int layer, int pos, Token tok, uint64_t h, std::vector<float>& k, std::vector<float>& v) const override {
        const size_t dim = size_t(kv_heads_) * size_t(head_dim_);
        k.resize(dim);
        v.resize(dim);
        uint64_t s = h ^ (uint64_t(layer + 1) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(pos + 1) * 0xBF58476D1CE4E5B9ull) ^ uint64_t(uint32_t(tok));
        for (size_t i = 0; i < dim; ++i) {
            s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull;
            s = (s ^ (s >> 27)) * 0x94D049BB133111EBull;
            s ^= (s >> 31);
            const float x = float(int(s & 0xFFFFu) - 32768) / 32768.0f;
            const float y = float(int((s >> 16) & 0xFFFFu) - 32768) / 32768.0f;
            k[i] = x;
            v[i] = y;
        }
    }

    std::vector<float> logits(uint64_t h, Token prev, Token curr, int pos, const std::vector<Token>& script) const override {
        std::vector<float> out(size_t(vocab_), -2.0f);
        if (!script.empty()) {
            const Token t = script[size_t(pos) % script.size()];
            out[size_t(std::clamp(t, 0, vocab_ - 1))] = 20.0f;
            return out;
        }
        const int a = int((uint64_t(std::max(prev, 0)) * 31u + uint64_t(std::max(curr, 0)) * 17u + 7u) % uint64_t(vocab_));
        const int b = int((uint64_t(a) * 5u + 3u) % uint64_t(vocab_));
        const int c = int((h >> 8) % uint64_t(vocab_));
        out[size_t(c)] = 1.5f;
        out[size_t(b)] = 3.0f;
        out[size_t(a)] = 5.0f;
        return out;
    }

    std::vector<std::pair<Token, double>> draft_next(uint64_t, Token prev, Token curr, const std::vector<Token>& script) const override {
        if (!script.empty()) return {};
        const int a = int((uint64_t(std::max(prev, 0)) * 31u + uint64_t(std::max(curr, 0)) * 17u + 7u) % uint64_t(vocab_));
        const int b = int((uint64_t(a) * 5u + 3u) % uint64_t(vocab_));
        if (a == b) return {{a, 0.90}};
        return {{a, 0.80}, {b, 0.14}};
    }

  private:
    int vocab_;
    int kv_heads_;
    int head_dim_;
    bool reader_ = false;
};

inline int pool_of(const EngineConfig& c) {
    const int room = c.chats <= 1 ? c.ctx : !c.recurrent ? c.ctx + c.ctx / 4 : std::max(c.ctx + c.ctx / 4, c.chat_tokens ? c.chat_tokens : c.ctx * 2);
    return (room + forge::sched::kPage - 1) / forge::sched::kPage + 16;
}

class HipGlimmerBackend final : public EngineBackend {
  public:
    explicit HipGlimmerBackend(const EngineConfig& cfg) {
        if (cfg.hip_dll.empty()) {
            if (cfg.layers != 52 || cfg.vocab != 202048 || cfg.kv_heads != 2 || cfg.head_dim != 128) {
                throw std::invalid_argument("HIP Glimmer backend requires layers=52, kv_heads=2, head_dim=128, vocab=202048");
            }
            if (cfg.rows != 16) {
                throw std::invalid_argument("HIP Glimmer backend requires rows=16");
            }
        }
        HipBackendOptions opts;
        opts.hub_pack = cfg.hub_pack;
        opts.twin_pack = cfg.twin_pack;
        opts.model_dir = cfg.model_dir;
        opts.dll_path = cfg.hip_dll;
        opts.ctx = cfg.ctx;
        opts.window = cfg.window;
        opts.ring = cfg.ring;
        opts.layers = cfg.layers;
        opts.pool_pages = pool_of(cfg);
        opts.fp16_wire = cfg.fp16_wire;
        opts.bus_hub = cfg.bus_hub;
        opts.bus_twin = cfg.bus_twin;
        opts.use_reader = cfg.use_reader;
        if (cfg.spec && cfg.use_drafter && !cfg.drafter_dll.empty() && cfg.drafter_dll == cfg.hip_dll) {
            opts.drafter_dir = cfg.drafter_dir;
            opts.drafter_order = cfg.drafter_vocab_order;
        }
        rt_ = std::make_unique<HipGlimmerRuntime>(opts);
        const ForgeHipInfo& hi = rt_->info();
        if ((cfg.layers_set && cfg.layers != hi.layers) ||
            (cfg.kv_heads_set && cfg.kv_heads != hi.kv_heads) ||
            (cfg.head_dim_set && cfg.head_dim != hi.head_dim) ||
            (cfg.vocab_set && cfg.vocab != hi.vocab) ||
            (cfg.rows_set && cfg.rows != hi.rows)) {
            throw std::invalid_argument("HIP DLL geometry mismatch with requested engine flags");
        }
    }

    const char* name() const override { return "hip"; }
    bool is_batched_gpu() const override { return true; }

    void fill_kv(int, int, Token, uint64_t, std::vector<float>&, std::vector<float>&) const override {
        throw std::logic_error("fill_kv not used on batched HIP backend");
    }

    std::vector<float> logits(uint64_t, Token, Token, int, const std::vector<Token>&) const override {
        throw std::logic_error("scalar logits not used on batched HIP backend");
    }

    std::vector<std::pair<Token, double>> draft_next(uint64_t, Token, Token, const std::vector<Token>&) const override {
        return {};
    }

    std::vector<std::vector<float>> forward_batch(
        int committed_len,
        const Tokens& row_tokens,
        const std::vector<int>& row_pos,
        const std::vector<int>& parents,
        const ModelKVCache& kv,
        bool commit_direct,
        bool need_logits,
        std::vector<float>* out_taps = nullptr) override {
        return rt_->forward_batch(committed_len, row_tokens, row_pos, parents, kv, commit_direct, need_logits, out_taps);
    }

    void read_taps(const std::vector<int>& rows, std::vector<float>& out_taps) override {
        rt_->read_taps(rows, out_taps);
    }

    bool supports_fast_path() const override { return rt_->supports_topk(); }
    bool supports_queue_ahead() const override { return rt_->supports_queue_ahead(); }
    bool supports_peer_taps() const override { return rt_->supports_peer_taps(); }
    bool supports_prefill() const override { return rt_->supports_prefill(); }

    int prefill(
        const Tokens& tokens, int start_pos, const ModelKVCache& kv,
        bool want_logits, int max_chunks, const volatile int32_t* cancel_flag,
        std::vector<float>* out_last_logits, ForgeHipPrefillStats* out_stats, int tap_from) override {
        return rt_->prefill(tokens, start_pos, kv, want_logits, max_chunks, cancel_flag, out_last_logits, out_stats, tap_from);
    }
    bool reads_with_taps() const override { return rt_->reads_with_taps(); }
    bool open_reader() override { return rt_->open_reader(); }
    void close_reader() override { rt_->close_reader(); }
    void quiet() override { rt_->quiet(); }
    bool chats(int count) override { return rt_->chats(count); }
    void sit(int chat) override { rt_->sit(chat); }
    bool pairs() const override { return rt_->pairs(); }
    void sit_two(int one, int two) override { rt_->sit_two(one, two); }
    void stage_two(int which, int committed_len, const ModelKVCache& kv) override { rt_->stage_two(which, committed_len, kv); }
    void queue_two(int max_k) override { rt_->queue_two(max_k); }
    const ForgeHipTopKRow* fire_two(const Tokens& tokens, const std::vector<int>& pos, const std::vector<uint32_t>& anc, int max_k) override { return rt_->fire_two(tokens, pos, anc, max_k); }
    void commit_two(const std::vector<int>& rows, const std::vector<int32_t>& local, const std::vector<std::vector<int32_t>>& global, int first_of_two) override { rt_->commit_two(rows, local, global, first_of_two); }
    void drop(int chat) override { rt_->drop(chat); }
    bool one_state() const override { return rt_->drops(); }
    bool marks() const override { return rt_->marks(); }
    void mark(int place) override { rt_->mark(place); }
    void back(int place) override { rt_->back(place); }
    bool shelves() const override { return rt_->shelves(); }
    void shelve(bool out, int place, const std::string& path, const ModelKVCache& kv, int count) override { rt_->shelve(out, place, path, kv, count); }
    bool shows() const override { return rt_->shows(); }
    bool wants_grid() const override { return rt_->wants_grid(); }
    void show(const std::vector<int32_t>& ids, const std::vector<const float*>& rows, const std::vector<int32_t>& places) override { rt_->show(ids, rows, places); }
    void place_taps(int first_pos, int count) override { rt_->place_taps(first_pos, count); }

    bool drafts() const override { return rt_->drafts(); }
    int propose(int base_pos, Token anchor, int most, Token* tokens, float* probs) override { return rt_->propose(base_pos, anchor, most, tokens, probs); }
    void keep_point() override { rt_->keep_point(); }
    bool share_noise(uint64_t seed, float inv_t, float cut) override { return rt_->share_noise(seed, inv_t, cut); }

    void get_streams(void** out_hub, void** out_twin, int32_t* out_p2p) const override {
        rt_->get_streams(out_hub, out_twin, out_p2p);
    }

    void push_taps(const std::vector<int>& rows, float* dst_feats, uint32_t* dst_flag_dev, uint32_t seq) override {
        rt_->push_taps(rows, dst_feats, dst_flag_dev, seq);
    }

    void queue_ahead(int committed_len, int active_rows, bool need_logits, bool commit_direct, const ModelKVCache& kv, int max_k) override {
        rt_->queue_ahead(committed_len, active_rows, need_logits, commit_direct, kv, max_k);
    }

    const ForgeHipTopKRow* forward_batch_topk(
        int committed_len, const Tokens& row_tokens, const std::vector<int>& row_pos,
        const std::vector<int>& parents, const ModelKVCache& kv, bool commit_direct,
        bool need_logits, int max_k, bool fired_queued, std::vector<float>* out_taps = nullptr) override {
        return rt_->forward_batch_topk(committed_len, row_tokens, row_pos, parents, kv, commit_direct, need_logits, max_k, fired_queued, out_taps);
    }

    ForgeHipStats gpu_stats() const override { return rt_->stats(); }
    bool has_hip_info() const override { return true; }
    ForgeHipInfo hip_info() const override { return rt_->info(); }

    ForgeEmbedRawFn raw_embed_fn() const override { return &HipGlimmerRuntime::embed_raw_trampoline; }
    void* raw_embed_ctx() const override { return rt_.get(); }

    void sync_commit(const std::vector<int>& src_rows, const std::vector<int>& target_pos, const ModelKVCache& kv) override {
        rt_->sync_commit(src_rows, target_pos, kv);
    }

  private:
    std::unique_ptr<HipGlimmerRuntime> rt_;
};

struct RequestOptions {
    int branches = 1;
    Tokens stops;
    bool background = false;
    std::string chat;
    Tokens source;
    float min_p = 0.0f;
    int opening = 0;
};

struct GenRequest {
    int64_t id = 0;
    int max_new = 0;
    SamplingParams sampling;
    Tokens prompt;
    RequestOptions opts;
    std::vector<PictureRef> pictures = {};
    std::vector<int32_t> picture_ids = {};
    std::string refused = {};
};

class ForgeEngine {
  public:
    explicit ForgeEngine(EngineConfig cfg)
        : cfg_(normalize_config(std::move(cfg))),
          backend_(make_backend(cfg_)),
          state_spec_(make_state_spec(sync_cfg_from_backend(cfg_, *backend_))),
          bookmarks_(state_spec_),
          kv_(make_kv_config(cfg_)),
          spec_(SpecConfig{cfg_.rows, cfg_.copy_match, cfg_.copy_least, cfg_.use_copy}),
          zero_kv_(size_t(cfg_.kv_heads) * size_t(cfg_.head_dim), 0.0f) {
        std::future<std::unique_ptr<NeuralDrafter>> coming = std::async(std::launch::async, [this] { return make_drafter(cfg_, *backend_); });
        bool seated = true;
        if (backend_->is_batched_gpu()) {
            seated = cfg_.chats <= 1 || backend_->chats(cfg_.chats);
            if (cfg_.use_reader) backend_->open_reader();
        }
        drafter_ = coming.get();
        if (backend_->is_batched_gpu()) {
            kv_.set_meta_only(true);
            if (drafter_ && drafter_->supports_peer_runtime() && backend_->supports_peer_taps()) {
                void *hs = nullptr, *ts = nullptr;
                int32_t direct_p2p = 0;
                backend_->get_streams(&hs, &ts, &direct_p2p);
                peer_taps_ok_ = cfg_.use_peer_taps && (direct_p2p != 0);
                drafter_->bind_runtime(ts, hs, direct_p2p, &peer_ctx_feats_, &peer_tap_flag_);
                streams_bound_ = (ts != nullptr);
            }
            if (cfg_.chats > 1 && (!seated || (drafter_ && !drafter_->chats(cfg_.chats)))) {
                std::fprintf(stderr, "this engine DLL holds one chat\n");
                cfg_.slots = cfg_.chats = 1;
            }
            if (backend_->marks() && (!drafter_ || drafter_->marks()))
                for (int i = cfg_.marks >= 0 ? cfg_.marks : cfg_.recurrent ? std::max(4, 3 * cfg_.chats) : 12; i > 0; --i) free_places_.push_back(i - 1);
            if (!cfg_.openings.empty() && !free_places_.empty() && backend_->shelves() && (!drafter_ || drafter_->shelves())) cfg_.recurrent ? find_talks() : find_openings();
        }
    }

    void set_drafter(std::unique_ptr<NeuralDrafter> drafter) { drafter_ = std::move(drafter); }

    void emit_ready() const {
        std::printf(
            "R {\"ctx\":%d,\"rows\":%d,\"window\":%d,\"ring\":%d,\"slots\":%d,\"pictures\":%s,\"paged_kv\":true,\"spec_draft\":%s,\"options\":true,\"forms\":[\"plain\"],\"backend\":\"%s\",\"drafter\":\"%s\",\"prefill_128\":%s,\"vocab\":%d,\"layers\":%d}\n",
            cfg_.ctx, cfg_.rows, cfg_.window, cfg_.ring, std::max(1, cfg_.slots), backend_->shows() ? "true" : "false", cfg_.spec ? "true" : "false", backend_->name(),
            drafter_ ? drafter_->name() : backend_->drafts() ? "backend" : "none", backend_->supports_prefill() ? "true" : "false", cfg_.vocab, cfg_.layers);
        std::fflush(stdout);
    }

    void handle_line(const std::string& line) {
        if (line.empty()) return;
        if (line == "Q") {
            quit_.store(true);
            return;
        }
        const size_t sp = line.find(' ');
        const std::string head = sp == std::string::npos ? line : line.substr(0, sp);
        const std::string rest = sp == std::string::npos ? "" : line.substr(sp + 1);
        const size_t at = head.find('@');
        if (at == std::string::npos) return;
        const std::string kind = head.substr(0, at);
        const std::string tag = head.substr(at + 1);

        if (kind == "X") {
            record_cancel(tag);
            return;
        }
        const size_t dot = tag.find('.');
        const int64_t id = std::stoll(dot == std::string::npos ? tag : tag.substr(0, dot));
        if (kind == "O") {
            enroll(id);
            options_[id] = parse_options(rest);
            return;
        }
        if (kind == "S") {
            enroll(id);
            int n = 0;
            Tokens src;
            const char* const end = rest.data() + rest.size();
            if (const char* const at = next_int(rest.data(), end, n)) {
                src.reserve(std::min(size_t(std::max(n, 0)), rest.size()));
                read_ints({at, end}, src);
            }
            options_[id].source = std::move(src);
            return;
        }
        if (kind == "M") {
            enroll(id);
            take_picture(id, rest);
            return;
        }
        if (kind == "G") {
            enroll(id);
            const struct Leaving {
                ForgeEngine& engine;
                int64_t id;
                ~Leaving() { engine.retire(id); }
            } leaving{*this, id};
            const GenRequest req = whole_request(id, rest);
            run_request(req);
        }
    }

    void take_picture(int64_t id, const std::string& rest) {
        int rows = 0, at = 0;
        const bool named = std::sscanf(rest.c_str(), "%d %n", &rows, &at) >= 1;
        pictures_[id].push_back(named ? shelf_.meet(rest.substr(size_t(at)), rows, sight_.width) : PictureRef{});
    }
    GenRequest whole_request(int64_t id, const std::string& rest) {
        GenRequest req = parse_gen(id, rest);
        if (auto it = options_.find(id); it != options_.end()) {
            req.opts = std::move(it->second);
            req.sampling.min_p = req.opts.min_p;
            options_.erase(it);
        }
        if (auto it = pictures_.find(id); it != pictures_.end()) {
            req.pictures = std::move(it->second);
            pictures_.erase(it);
        }
        for (const PictureRef& picture : req.pictures) {
            for (int row = 0; row < picture.count; ++row) req.picture_ids.push_back(-1 - int32_t(hash_mix(picture.mark, Token(row)) & 0x3FFFFFFFu));
            if (!picture.count) req.refused = kUnread;
            else if (!picture.nx && backend_->wants_grid()) req.refused = "a picture came without its grid";
        }
        size_t used = 0, last = 0;
        auto at = req.pictures.begin();
        for (Token& t : req.prompt) {
            if (t != sight_.patch || used++ >= req.picture_ids.size()) continue;
            t = req.picture_ids[used - 1];
            while (used > last + size_t(at->count)) last += size_t(at++->count);
            at->end = int(&t - req.prompt.data()) + 1;
        }
        if (!req.picture_ids.empty() && used != req.picture_ids.size() && req.refused.empty()) req.refused = "the prompt has " + std::to_string(used) + " picture rows and " + std::to_string(req.picture_ids.size()) + " were sent";
        if (!req.picture_ids.empty() && !backend_->shows()) req.refused = "this engine DLL reads no pictures";
        return req;
    }
    void look(const GenRequest& req, bool on) {
        if (req.picture_ids.empty() || !backend_->shows()) return;
        if (on) {
            looking_.push_back({&req, std::vector<std::shared_ptr<const Picture>>(req.pictures.size())});
            if (cfg_.recurrent || backend_->wants_grid()) see(req, 0);
            return;
        }
        const auto mine = std::find_if(looking_.begin(), looking_.end(), [&](const Looking& l) { return l.req == &req; });
        if (mine == looking_.end()) return;
        const bool shown = std::any_of(mine->rows.begin(), mine->rows.end(), [](const auto& p) { return p != nullptr; });
        const Looking gone = std::move(*mine);
        looking_.erase(mine);
        if (shown) show_pictures();
    }
    void see(const GenRequest& req, int from) {
        const auto mine = std::find_if(looking_.begin(), looking_.end(), [&](const Looking& l) { return l.req == &req; });
        if (mine == looking_.end()) return;
        bool more = false;
        const auto wanted = [&](size_t i) { return req.pictures[i].end > from && !mine->rows[i]; };
        for (size_t i = 0; i < req.pictures.size(); ++i)
            if (wanted(i) && (mine->rows[i] = shelf_.kept(req.pictures[i]))) more = true;
        for (size_t i = 0; i < req.pictures.size(); ++i) {
            if (!wanted(i)) continue;
            mine->rows[i] = shelf_.rows(req.pictures[i], sight_.width);
            if (!mine->rows[i]) throw UnreadPicture(kUnread);
            more = true;
        }
        for (const PictureRef& picture : req.pictures) picture.held.reset();
        if (more) show_pictures();
    }
    void show_pictures() {
        std::vector<int32_t> ids;
        std::vector<const float*> rows;
        std::vector<int32_t> places;
        for (const Looking& l : looking_) {
            const int32_t* id = l.req->picture_ids.data();
            for (size_t i = 0; i < l.rows.size(); ++i) {
                const PictureRef& picture = l.req->pictures[i];
                if (l.rows[i]) {
                    ids.insert(ids.end(), id, id + picture.count);
                    const int32_t nx = std::max(picture.nx, 1);
                    for (int32_t row = 0; row < picture.count; ++row) {
                        rows.push_back(l.rows[i]->rows.data() + size_t(row) * size_t(sight_.width));
                        for (const int32_t n : {row / nx, row % nx, std::max(picture.nx, picture.ny)}) places.push_back(n);
                    }
                }
                id += picture.count;
            }
        }
        backend_->show(ids, rows, places);
    }

    void admit(GenRequest req) {
        {
            std::lock_guard<std::mutex> lk(desk_mu_);
            backlog_.push_back(std::move(req));
        }
        if (in_prefill_.load()) set_prefill_cancel_flag(1);
        desk_cv_.notify_all();
    }
    template <class Do> void step_in(Do act) {
        std::unique_lock<std::mutex> lk(desk_mu_);
        ++entering_;
        if (in_prefill_.load()) set_prefill_cancel_flag(1);
        desk_cv_.wait(lk, [&] { return !taken_; });
        --entering_;
        desk_cv_.notify_all();
        act();
    }
    void lend(const std::string& line) {
        int on = 0, n = 0;
        (void)std::sscanf(line.c_str() + 1, "%d %d", &on, &n);
        const auto t0 = std::chrono::steady_clock::now();
        step_in([&] {
            if (line[0] == 'H') {
                if (on) backend_->quiet();
                held_ = on != 0;
            } else if (on) {
                back_ = false;
                backend_->close_reader();
            } else {
                back_ = cfg_.use_reader && !backend_->reads_with_taps();
            }
            std::printf("V {\"n\": %d, \"stages\": %s, \"held\": %s, \"ms\": %.0f}\n", n, backend_->reads_with_taps() ? "true" : "false", held_ ? "true" : "false",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
        });
    }
    void sit(int to) {
        if (to == seat_) return;
        host_sit(to);
        backend_->sit(to);
        if (drafter_) drafter_->sit(to);
    }
    void host_sit(int to) {
        if (to == seat_) return;
        const auto swap = [&](Seat& s) {
            std::swap(cached_seq_, s.cached_seq);
            std::swap(cached_hashes_, s.cached_hashes);
            std::swap(bookmarks_, s.bookmarks);
            std::swap(spec_, s.spec);
            std::swap(steps_, s.steps);
            std::swap(filed_, s.filed);
        };
        swap(seats_[size_t(seat_)]);
        swap(seats_[size_t(to)]);
        kv_.sit(to);
        seat_ = to;
    }
private:
    struct RunResult;
public:
    struct Writing {
        const GenRequest& req;
        int branch, seat, room, topk_want;
        bool stream_out, shares;
        const SamplingParams& sp;
        SharedDraw& draws;
        Tokens& context;
        CopyIndex &ctx_index, &src_index;
        RunResult& out;
        uint64_t& h;
        Token anchor;
        bool done = false, alone = false;
        std::exception_ptr failed = nullptr;
        double draft_ms = 0.0, queue_ms = 0.0, target_ms = 0.0, tap_ms = 0.0, host_ms = 0.0;
        int left() const { return room - int(out.tokens.size()); }
    };
    static constexpr int kSharePages = 8;
    Writing* partner(const Writing& me) {
        if (!me.shares || me.alone || kv_.free_pages() < kSharePages) return nullptr;
        std::lock_guard<std::mutex> lk(desk_mu_);
        if (someone_enters() || line_.empty() || line_.front().second) return nullptr;
        Writing* const with = seats_[size_t(line_.front().first)].writing;
        return with && with->shares && !with->alone && !with->done && !with->failed ? with : nullptr;
    }
    void name_writing(int seat, Writing* w) {
        if (seats_.empty()) return;
        std::lock_guard<std::mutex> lk(desk_mu_);
        seats_[size_t(seat)].writing = w;
    }
    void sit_alone(int seat) {
        host_sit(seat);
        backend_->sit(seat);
        drafter_->sit(seat);
    }
    bool others_wait() {
        std::lock_guard<std::mutex> lk(desk_mu_);
        return line_.size() > 1;
    }
    void share(Writing& one, Writing& two) {
        try {
            backend_->sit_two(one.seat, two.seat);
            drafter_->sit_two(one.seat, two.seat);
            for (int passes = 0; !one.done && !two.done && !one.alone && !two.alone && !is_cancelled(one.req.id, one.branch) && !newcomer() && kv_.free_pages() >= kSharePages; ++passes) {
                if (passes >= cfg_.write_run && others_wait()) break;
                two.done = is_cancelled(two.req.id, two.branch);
                if (!two.done) pass_for_two(one, two);
            }
            sit_alone(one.seat);
        } catch (...) {
            two.failed = std::current_exception();
            for (const Writing* w : {&two, &one}) {
                host_sit(w->seat);
                kv_.rollback_draft();
            }
            try {
                backend_->quiet();
                sit_alone(one.seat);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "forge chats: after a shared pass failed: %s\n", e.what());
            }
            throw;
        }
    }
    void pass_for_two(Writing& one, Writing& two) {
        Writing* const who[2] = {&one, &two};
        const int first[2] = {0, FORGE_HIP_CUT}, most[2] = {FORGE_HIP_CUT, cfg_.rows - FORGE_HIP_CUT}, want = std::max(one.topk_want, two.topk_want);
        const int base[2] = {int(one.context.size()), int(two.context.size())};
        DraftProposal draft[2];
        VerifyResult vr[2];
        auto clock = std::chrono::steady_clock::now();
        const auto lap = [&](double Writing::*to) {
            const auto now = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - clock).count();
            for (Writing* w : who) w->*to += ms;
            clock = now;
        };
        drafter_->submit_two(base[0], one.anchor, base[1], two.anchor);
        lap(&Writing::draft_ms);
        for (int i = 0; i < 2; ++i) {
            host_sit(who[i]->seat);
            backend_->stage_two(i, base[i], kv_);
        }
        backend_->queue_two(want);
        lap(&Writing::queue_ms);
        for (int i = 0; i < 2; ++i) {
            Writing& w = *who[i];
            host_sit(w.seat);
            const int max_draft = std::min(most[i], w.left()) - 1;
            if (cfg_.use_copy && max_draft >= 1) draft[i] = spec_.propose_copy(w.ctx_index, w.req.opts.source.empty() ? nullptr : &w.src_index, max_draft, w.anchor);
        }
        drafter_->collect_two(outs_[0], outs_[1]);
        lap(&Writing::draft_ms);
        row_tokens_buf_.assign(size_t(cfg_.rows), 0);
        row_pos_buf_.assign(size_t(cfg_.rows), 0);
        anc_two_.resize(size_t(cfg_.rows));
        for (int r = 0; r < cfg_.rows; ++r) anc_two_[size_t(r)] = 1u << r;
        for (int i = 0; i < 2; ++i) {
            Writing& w = *who[i];
            const int max_draft = std::min(most[i], w.left()) - 1;
            w.draws.pos = base[i];
            if (draft[i].tokens.empty() && max_draft >= 1) draft[i] = build_tree_proposal(*drafter_, outs_[i], w.anchor, max_draft, cfg_.drafter_tau, w.draws);
            draft[i].check();
            const std::vector<int> depths = draft[i].depths();
            row_h_buf_.resize(size_t(draft[i].rows()));
            host_sit(w.seat);
            kv_.begin_draft(base[i]);
            for (int r = 0; r < draft[i].rows(); ++r) {
                const size_t at = size_t(first[i] + r);
                const int up = r ? draft[i].parents[size_t(r - 1)] : 0;
                row_tokens_buf_[at] = r ? draft[i].tokens[size_t(r - 1)] : w.anchor;
                row_pos_buf_[at] = base[i] + depths[size_t(r)];
                if (r) anc_two_[at] |= anc_two_[size_t(first[i] + up)];
                row_h_buf_[size_t(r)] = hash_mix(r ? row_h_buf_[size_t(up)] : w.h, row_tokens_buf_[at]);
                for (int l = 0; l < kv_.layers(); ++l) kv_.write_draft_row_meta(l, r, row_pos_buf_[at], row_h_buf_[size_t(r)]);
            }
        }
        lap(&Writing::host_ms);
        const ForgeHipTopKRow* const tk = backend_->fire_two(row_tokens_buf_, row_pos_buf_, anc_two_, want);
        lap(&Writing::target_ms);
        for (int i = 0; i < 2; ++i)
            for (int r = 0; r < draft[i].rows(); ++r) who[i]->alone |= tk[first[i] + r].overflow || tk[first[i] + r].count <= 0;
        if (one.alone || two.alone) {
            for (const Writing* w : who) {
                host_sit(w->seat);
                kv_.rollback_draft();
            }
            return;
        }
        path_two_.clear();
        local_two_.clear();
        global_two_.resize(kv_.full_layers());
        for (std::vector<int32_t>& g : global_two_) g.clear();
        for (int i = 0; i < 2; ++i) {
            Writing& w = *who[i];
            vr[i] = forge::sched::verify(
                draft[i],
                [&](int row, int next_pos) -> Token {
                    const ForgeHipTopKRow& t = tk[first[i] + row];
                    return Sampler::sample_topk(t.ids, t.logits, t.count, w.sp, uint64_t(next_pos));
                },
                base[i], w.left(), w.req.opts.stops);
            host_sit(w.seat);
            const int drafted = int(draft[i].tokens.size()), accepted = int(vr[i].path.size()) - 1;
            const int64_t wrapped = kv_.wrapped_rollbacks();
            kv_.commit_draft(vr[i].path);
            spec_.record_external(draft[i].rows(), drafted, accepted, accepted < drafted, kv_.wrapped_rollbacks() - wrapped);
            for (size_t k = 0; k < vr[i].path.size(); ++k) {
                const int pos = base[i] + int(k), page = pos / forge::sched::kPage, off = pos % forge::sched::kPage;
                path_two_.push_back(first[i] + vr[i].path[k]);
                local_two_.push_back(pos % cfg_.ring);
                size_t g = 0;
                for (int l = 0; l < kv_.layers(); ++l)
                    if (!kv_.is_sliding(l)) global_two_[g++].push_back(int32_t(kv_.full(l).physical_page(kv_.full_seq_id(l), page)) * forge::sched::kPage + off);
            }
        }
        const int kept[2] = {int(vr[0].path.size()), int(vr[1].path.size())};
        lap(&Writing::host_ms);
        backend_->commit_two(path_two_, local_two_, global_two_, kept[0]);
        backend_->push_taps(path_two_, peer_ctx_feats_, peer_tap_flag_, ++tap_seq_);
        drafter_->ctx_put_two(base[0], kept[0], base[1], kept[1]);
        lap(&Writing::tap_ms);
        for (int i = 0; i < 2; ++i) {
            host_sit(who[i]->seat);
            take_words(*who[i], draft[i], vr[i]);
        }
        lap(&Writing::host_ms);
    }
    void take_words(Writing& w, const DraftProposal& draft, const VerifyResult& vr) {
        kept_inputs_buf_.clear();
        kept_inputs_buf_.reserve(vr.path.size());
        kept_inputs_buf_.push_back(w.anchor);
        for (size_t i = 1; i < vr.path.size(); ++i) kept_inputs_buf_.push_back(draft.tokens[size_t(vr.path[i] - 1)]);
        for (Token tok : kept_inputs_buf_) {
            w.h = hash_mix(w.h, tok);
            w.context.push_back(tok);
            cached_seq_.push_back(tok);
            cached_hashes_.push_back(w.h);
            w.ctx_index.extend(&tok, &tok + 1);
        }
        bookmarks_.wrote(int(w.context.size()) - int(kept_inputs_buf_.size()), int(kept_inputs_buf_.size()));
        bookmarks_.extend(kept_inputs_buf_.begin(), kept_inputs_buf_.end());
        for (Token tok : vr.out) w.out.tokens.push_back(tok);
        if (drafter_ && !vr.out.empty()) drafter_->on_tokens_seen(vr.out.data(), int(vr.out.size()));
        if (w.stream_out) emit_words(w.req, w.branch, vr.out.data(), vr.out.size());
        w.done = vr.ended || w.left() <= 0;
        if (!w.done) w.anchor = vr.out.back();
    }
    void emit_words(const GenRequest& req, int branch, const Token* toks, size_t ntoks) {
        if (ntoks == 0) return;
        if (req.opts.branches > 1) {
            std::printf("T@%lld.%d", static_cast<long long>(req.id), branch);
        } else {
            std::printf("T@%lld", static_cast<long long>(req.id));
        }
        for (size_t i = 0; i < ntoks; ++i) std::printf(" %d", toks[i]);
        std::putchar('\n');
        std::fflush(stdout);
        emitted_total_ += int(ntoks);
        if (cfg_.fail_after >= 0 && emitted_total_ >= cfg_.fail_after) {
            if (!cfg_.fail_mark.empty()) {
                if (FILE* f = std::fopen(cfg_.fail_mark.c_str(), "rb")) {
                    std::fclose(f);
                } else if (FILE* fw = std::fopen(cfg_.fail_mark.c_str(), "wb")) {
                    std::fclose(fw);
                    std::fflush(stdout);
                    std::_Exit(9);
                }
            } else {
                std::fflush(stdout);
                std::_Exit(9);
            }
        }
    }
    int choose_seat(const Tokens& prompt) {
        if (cfg_.recurrent) return choose_talk_seat(prompt);
        const Opening* known = shelves_ ? opening_of(prompt) : nullptr;
        const size_t on_disk = known ? known->ids.size() + kLeastMark : 0;
        int best = -1;
        size_t most = 0;
        for (int i = 0; i < int(seats_.size()); ++i) {
            const Seat& s = seats_[size_t(i)];
            if (s.busy) continue;
            const Tokens& had = i == seat_ ? cached_seq_ : s.cached_seq;
            const size_t same = size_t(std::mismatch(had.begin(), had.end(), prompt.begin(), prompt.end()).first - had.begin());
            const size_t worth = same >= 64 && (same >= on_disk || had.size() <= same + kLeastMark) ? same : 0;
            if (best < 0 || worth > most || (worth == most && s.used < seats_[size_t(best)].used)) {
                best = i;
                most = worth;
            }
        }
        return best;
    }
    void serve() {
        std::unique_lock<std::mutex> lk(desk_mu_);
        for (;;) {
            if (keep_idle_talk(lk)) continue;
            desk_cv_.wait(lk, [&] { return !backlog_.empty() || closing_ || (back_ && !held_ && !taken_ && idle_ == cfg_.slots); });
            if (backlog_.empty()) {
                if (closing_) {
                    keep_all_talks(lk);
                    return;
                }
                back_ = false;
                taken_ = true;
                lk.unlock();
                backend_->open_reader();
                lk.lock();
                taken_ = false;
                desk_cv_.notify_all();
                continue;
            }
            const GenRequest req = std::move(backlog_.front());
            backlog_.pop_front();
            --idle_;
            ++entering_;
            desk_cv_.wait(lk, [&] { return !taken_ && !held_; });
            --entering_;
            taken_ = true;
            const int mine = choose_seat(req.prompt);
            seats_[size_t(mine)].busy = true;
            seats_[size_t(mine)].used = ++uses_;
            lk.unlock();
            try {
                sit(mine);
                run_request(req);
            } catch (const std::exception& e) {
                engine_error(req.id, e.what());
            }
            retire(req.id);
            lk.lock();
            seats_[size_t(mine)].busy = false;
            ++idle_;
            taken_ = false;
            desk_cv_.notify_all();
        }
    }
    bool someone_enters() const { return entering_ > 0 || (!backlog_.empty() && idle_ > 0); }
    bool turn_due(int passes) {
        if (seats_.empty()) return false;
        std::lock_guard<std::mutex> lk(desk_mu_);
        return someone_enters() || (!line_.empty() && passes >= (line_.front().second ? cfg_.write_run : cfg_.pair_run));
    }
    bool newcomer() {
        if (seats_.empty()) return false;
        std::lock_guard<std::mutex> lk(desk_mu_);
        return someone_enters();
    }
    bool should_share(int left) const {
        return someone_enters() || (!line_.empty() && !(left > 0 && left <= kShortRead && line_.front().second > left));
    }
    bool shared_cards(int left) {
        if (seats_.empty()) return false;
        std::lock_guard<std::mutex> lk(desk_mu_);
        return should_share(left);
    }
    void take_back(int left) {
        {
            std::lock_guard<std::mutex> lk(desk_mu_);
            if (!back_ || held_ || left < kWorthReader) return;
            back_ = false;
        }
        backend_->open_reader();
    }
    void turn_over(int left) {
        std::unique_lock<std::mutex> lk(desk_mu_);
        if (!should_share(left)) return;
        const int mine = seat_;
        line_.push_back({mine, left});
        taken_ = false;
        desk_cv_.notify_all();
        desk_cv_.wait(lk, [&] { return !taken_ && !held_ && !someone_enters() && line_.front().first == mine; });
        line_.pop_front();
        taken_ = true;
        lk.unlock();
        sit(mine);
        went_on(int(cached_seq_.size()));
    }
    void make_room(int pages) {
        if (seats_.empty()) return;
        while (kv_.free_pages() < pages) {
            int idle = -1;
            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(desk_mu_);
                for (int i = 0; i < int(seats_.size()); ++i) {
                    if (i == seat_) continue;
                    if (seats_[size_t(i)].busy) busy = true;
                    else if (!seats_[size_t(i)].cached_seq.empty() && (idle < 0 || std::pair(owes(i), seats_[size_t(i)].used) < std::pair(owes(idle), seats_[size_t(idle)].used))) idle = i;
                }
                if (idle < 0 && (!busy || ++starving_ > 1)) {
                    if (busy) --starving_;
                    throw std::out_of_range("no room for this chat beside the other");
                }
            }
            if (idle >= 0) {
                const int mine = seat_;
                sit(idle);
                save_talk(Keep::now);
                reset_or_trim_to(0);
                backend_->drop(idle);
                sit(mine);
                continue;
            }
            turn_over(std::numeric_limits<int>::max());
            std::lock_guard<std::mutex> lk(desk_mu_);
            --starving_;
        }
    }
    bool take_line(const std::string& line) {
        if (line == "Q") return false;
        if (line[0] == 'V' || line[0] == 'H') {
            lend(line);
            return true;
        }
        const size_t sp = line.find(' ');
        if (line.rfind("G@", 0) != 0 || sp == std::string::npos) {
            handle_line(line);
            return true;
        }
        const int64_t id = std::stoll(line.substr(2, sp - 2));
        enroll(id);
        try {
            admit(whole_request(id, line.substr(sp + 1)));
        } catch (...) {
            retire(id);
            throw;
        }
        return true;
    }
    void run_slots_loop() {
        for (int i = 0; i < cfg_.chats; ++i) seats_.push_back(Seat{{}, {}, Bookmarks(state_spec_), spec_, {}, false, 0});
        idle_ = cfg_.slots;
        std::vector<std::thread> workers;
        for (int i = 0; i < cfg_.slots; ++i) workers.emplace_back([this] { serve(); });
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            try {
                if (!take_line(line)) break;
            } catch (const std::exception& e) {
                std::printf("E@%s {\"error\":\"request\",\"message\":\"%s\"}\n", line.substr(line.find('@') + 1, line.find(' ') - line.find('@') - 1).c_str(), e.what());
                std::fflush(stdout);
            }
        }
        {
            std::lock_guard<std::mutex> lk(desk_mu_);
            closing_ = true;
            close_by_ = std::chrono::steady_clock::now() + kClosing;
            held_ = false;
            leaving_.store(true);
            set_prefill_cancel_flag(1);
        }
        desk_cv_.notify_all();
        for (std::thread& t : workers) t.join();
        drafter_.reset();
        backend_.reset();
        sweep_scraps();
    }

    bool submit_stdin_line(const std::string& line) {
        if (line.empty()) return true;
        if (line.rfind("X@", 0) == 0 && line.find(' ') == std::string::npos) {
            record_cancel(line.substr(2));
            return true;
        }
        if (line.size() > 2 && line[1] == '@' && std::strchr("OSMG", line[0]))
            if (const auto named = parse_cancel_tag(line.substr(2, line.find(' ') - 2))) enroll(named->first);
        bool wake_prefill = false;
        {
            std::lock_guard<std::mutex> lk(cmd_mu_);
            cmd_queue_.push_back(line);
            if (line.rfind("G@", 0) == 0 && in_prefill_.load() && preempt_depth_.load() == 0) {
                wake_prefill = true;
            }
        }
        if (wake_prefill) set_prefill_cancel_flag(1);
        cmd_cv_.notify_one();
        return line != "Q";
    }

    void notify_eof() {
        {
            std::lock_guard<std::mutex> lk(cmd_mu_);
            eof_ = true;
        }
        cmd_cv_.notify_all();
    }

    void run_stdio_loop() {
        if (cfg_.slots > 0) return run_slots_loop();
        std::thread reader([this]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!submit_stdin_line(line)) break;
            }
            notify_eof();
        });
        for (;;) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(cmd_mu_);
                cmd_cv_.wait(lk, [&]() { return !cmd_queue_.empty() || eof_; });
                if (cmd_queue_.empty()) break;
                line = std::move(cmd_queue_.front());
                cmd_queue_.pop_front();
            }
            handle_line(line);
            if (should_quit()) break;
        }
        reader.join();
    }

    bool should_quit() const { return quit_.load(); }

    int run_self_test() {
        const Tokens p1 = {1, 2, 3, 4, 5, 6, 7, 8};
        GenRequest r1{1, 12, {0.0f, 1.0f, 0, 0.0f, 1.0f, 0.0f, 42, 0}, p1, {1, {}, false, "", {}}};
        const auto res1 = generate_internal(r1, false);
        Tokens p2 = p1;
        p2.insert(p2.end(), {9, 10});
        GenRequest r2{2, 8, {0.0f, 1.0f, 0, 0.0f, 1.0f, 0.0f, 42, 0}, p2, {1, {}, false, "", {}}};
        const auto res2 = generate_internal(r2, false);
        const bool ok = (res1.cached_n == 0 && res2.cached_n == int(p1.size()) && res1.tokens.size() == 12 && res2.tokens.size() == 8);
        std::printf("SELF_TEST %s cached1=%d cached2=%d out1=%zu out2=%zu kv_bytes=%zu\n",
                    ok ? "PASS" : "FAIL", res1.cached_n, res2.cached_n, res1.tokens.size(), res2.tokens.size(), kv_.total_bytes());
        return ok ? 0 : 1;
    }

  private:
    struct RunResult {
        int cached_n = 0;
        double prompt_ms = 0.0;
        double predicted_ms = 0.0;
        int predicted_n = 0;
        int64_t passes = 0;
        int64_t drafted = 0;
        int64_t accepted = 0;
        int64_t rollbacks = 0;
        int64_t wrapped_rollbacks = 0;
        double target_ms = 0.0;
        double tap_ms = 0.0;
        double ctx_ms = 0.0;
        double draft_ms = 0.0;
        double head_ms = 0.0;
        double host_ms = 0.0;
        double queue_ms = 0.0;
        double commit_ms = 0.0;
        double embed_ms = 0.0;
        double launch_ms = 0.0;
        int prefill_tokens = 0;
        int prefill_chunks = 0;
        bool prefill_yielded = false;
        double prefill_ms = 0.0;
        Tokens tokens;
    };

    bool streams_bound_ = false;
    bool peer_taps_ok_ = false;
    float* peer_ctx_feats_ = nullptr;
    uint32_t* peer_tap_flag_ = nullptr;
    uint32_t tap_seq_ = 0;
    std::vector<int> tap_rows_buf_;
    std::vector<int> target_pos_buf_;
    std::vector<Token> row_tokens_buf_;
    std::vector<int> row_pos_buf_;
    std::vector<int> parents_buf_;
    std::vector<uint64_t> row_h_buf_;
    std::vector<Token> kept_inputs_buf_;
    std::vector<Token> pf_toks_buf_;
    std::vector<uint64_t> pf_hashes_buf_;
    Tokens chunk_toks_buf_;
    std::vector<int> chunk_pos_buf_;

    EngineConfig cfg_;
    std::unique_ptr<EngineBackend> backend_;
    std::unique_ptr<NeuralDrafter> drafter_;
    StateSpec state_spec_;
    Bookmarks bookmarks_;
    ModelKVCache kv_;
    SpecDecoder spec_;
    std::vector<float> zero_kv_;
    std::vector<float> tap_scratch_;
    Tokens cached_seq_;
    std::vector<uint64_t> cached_hashes_;
    std::unordered_map<int64_t, RequestOptions> options_;
    mutable std::mutex cancel_mu_;
    std::atomic<size_t> cancel_count_{0};
    std::unordered_set<int64_t> admitted_;
    std::unordered_set<int64_t> cancelled_all_;
    std::unordered_map<int64_t, std::unordered_set<int>> cancelled_branches_;
    mutable std::mutex cmd_mu_;
    std::condition_variable cmd_cv_;
    std::deque<std::string> cmd_queue_;
    bool eof_ = false;
    std::atomic<bool> quit_{false};
    std::atomic<int64_t> active_req_id_{-1};
    std::atomic<int> active_branch_{0};
    struct Step {
        int pos = 0, place = 0;
        uint64_t used = 0;
    };
    std::atomic<bool> leaving_{false};
    std::vector<Step> steps_;
    std::vector<int> free_places_;
    struct Opening {
        Tokens ids;
        std::string path;
        std::filesystem::file_time_type used;
    };
    bool shelves_ = false;
    uint64_t stamp_ = 0;
    std::vector<Opening> openings_;
    struct Talk {
        Tokens ids;
        std::vector<int> stops;
        std::string path;
        std::filesystem::file_time_type used;
        uintmax_t bytes = 0;
    };
    struct Filed {
        std::string path;
        std::vector<int> stops;
        int upto = 0;
        bool torn = false;
        void cut(int pos) {
            std::erase_if(stops, [&](int s) { return s > pos; });
            if (upto > pos) {
                upto = 0;
                torn = true;
            }
        }
    };
    struct Reach {
        int pos = 0, anchor = 0;
    };
    bool talks_on_ = false;
    forge::shelf::Sealer sealer_;
    std::vector<Talk> talks_;
    Filed filed_;
    struct Seat {
        Tokens cached_seq;
        std::vector<uint64_t> cached_hashes;
        Bookmarks bookmarks;
        SpecDecoder spec;
        std::vector<Step> steps;
        bool busy = false;
        uint64_t used = 0;
        Filed filed = {};
        Writing* writing = nullptr;
    };
    DrafterOut outs_[2];
    std::vector<uint32_t> anc_two_;
    std::vector<int> path_two_;
    std::vector<int32_t> local_two_;
    std::vector<std::vector<int32_t>> global_two_;
    enum class Keep { now, idle, closing };
    static constexpr int kTalkStride = 16384, kIdleStride = 2048, kStops = 5, kClosingStops = 2;
    static constexpr double kDiskWords = 16384, kDiskStop = 0.35;
    static constexpr std::chrono::milliseconds kClosing{2500};
    std::chrono::steady_clock::time_point close_by_{};
    std::vector<std::string> scraps_;
    static constexpr uintmax_t kSpareDisk = uintmax_t(20) << 30;
    static constexpr int kLeastMark = 1024, kMarksAChat = 4, kLeastOpening = 2048, kOpenings = 8;
    const Sight sight_ = sight_of(cfg_.vocab);
    static constexpr int kShortRead = 4096;
    static constexpr int kWorthReader = 1024;
    static constexpr int kPastHelp = 77;
    struct Looking {
        const GenRequest* req;
        std::vector<std::shared_ptr<const Picture>> rows;
    };
    struct UnreadPicture : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    static constexpr const char* kUnread = "a picture's file could not be read";
    static constexpr const char* kBlank = " \t\n\v\f\r";
    PictureShelf shelf_{cfg_.recurrent || backend_->wants_grid()};
    std::unordered_map<int64_t, std::vector<PictureRef>> pictures_;
    std::vector<Looking> looking_;
    std::vector<Seat> seats_;
    int live_ = -1, live_from_ = 0;
    int seat_ = 0, idle_ = 0, entering_ = 0, starving_ = 0;
    uint64_t uses_ = 0;
    bool taken_ = false, held_ = false, back_ = false, closing_ = false;
    std::mutex desk_mu_;
    std::condition_variable desk_cv_;
    std::deque<GenRequest> backlog_;
    std::deque<std::pair<int, int>> line_;
    std::atomic<bool> in_prefill_{false};
    std::atomic<int> preempt_depth_{0};
    volatile int32_t prefill_cancel_flag_ = 0;
    int emitted_total_ = 0;

    void set_prefill_cancel_flag(int32_t v) {
        __atomic_store_n(&prefill_cancel_flag_, v, __ATOMIC_SEQ_CST);
    }

    bool has_waiting_gen() const {
        std::lock_guard<std::mutex> lk(cmd_mu_);
        for (const std::string& ln : cmd_queue_) {
            if (ln.rfind("G@", 0) == 0) return true;
        }
        return false;
    }

    std::optional<std::string> take_preempt_batch(std::vector<std::string>& prefix_cmds) {
        prefix_cmds.clear();
        std::lock_guard<std::mutex> lk(cmd_mu_);
        bool has_g = false;
        for (const std::string& ln : cmd_queue_) {
            if (ln.rfind("G@", 0) == 0) {
                has_g = true;
                break;
            }
        }
        if (!has_g) return std::nullopt;
        std::deque<std::string> kept;
        std::optional<std::string> gen_line;
        while (!cmd_queue_.empty()) {
            std::string ln = std::move(cmd_queue_.front());
            cmd_queue_.pop_front();
            if (gen_line.has_value() || ln == "Q") {
                kept.push_back(std::move(ln));
                continue;
            }
            if (ln.rfind("G@", 0) == 0) {
                gen_line = std::move(ln);
                continue;
            }
            prefix_cmds.push_back(std::move(ln));
        }
        cmd_queue_ = std::move(kept);
        return gen_line;
    }

    static std::optional<std::pair<int64_t, std::optional<int>>> parse_cancel_tag(const std::string& tag) {
        if (tag.empty()) return std::nullopt;
        const size_t dot = tag.find('.');
        try {
            size_t pos = 0;
            const std::string id_str = dot == std::string::npos ? tag : tag.substr(0, dot);
            if (id_str.empty()) return std::nullopt;
            const int64_t id = std::stoll(id_str, &pos);
            if (pos != id_str.size()) return std::nullopt;
            if (dot == std::string::npos) return std::make_pair(id, std::optional<int>{});
            const std::string br_str = tag.substr(dot + 1);
            if (br_str.empty()) return std::nullopt;
            size_t bpos = 0;
            const int br = std::stoi(br_str, &bpos);
            if (bpos != br_str.size() || br < 0) return std::nullopt;
            return std::make_pair(id, std::optional<int>{br});
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }

    void record_cancel(const std::string& tag) {
        const auto parsed = parse_cancel_tag(tag);
        if (!parsed) return;
        {
            std::lock_guard<std::mutex> lk(cancel_mu_);
            if (!admitted_.contains(parsed->first)) return;
            if (parsed->second.has_value()) {
                cancelled_branches_[parsed->first].insert(*parsed->second);
            } else {
                cancelled_all_.insert(parsed->first);
            }
            cancel_count_.store(cancelled_all_.size() + cancelled_branches_.size(), std::memory_order_release);
        }
        if (active_req_id_.load() == parsed->first &&
            (!parsed->second.has_value() || active_branch_.load() == *parsed->second)) {
            set_prefill_cancel_flag(1);
        }
    }

    bool is_cancelled(int64_t id, int branch) const {
        if (leaving_.load(std::memory_order_acquire)) return true;
        if (cancel_count_.load(std::memory_order_acquire) == 0) return false;
        std::lock_guard<std::mutex> lk(cancel_mu_);
        if (cancelled_all_.count(id) > 0) return true;
        if (auto it = cancelled_branches_.find(id); it != cancelled_branches_.end()) {
            return it->second.count(branch) > 0;
        }
        return false;
    }

    void enroll(int64_t id) {
        std::lock_guard<std::mutex> lk(cancel_mu_);
        admitted_.insert(id);
    }

    void retire(int64_t id) {
        std::lock_guard<std::mutex> lk(cancel_mu_);
        admitted_.erase(id);
        cancelled_all_.erase(id);
        cancelled_branches_.erase(id);
        cancel_count_.store(cancelled_all_.size() + cancelled_branches_.size(), std::memory_order_release);
    }

    static EngineConfig& sync_cfg_from_backend(EngineConfig& c, const EngineBackend& backend) {
        if (backend.has_hip_info()) {
            const ForgeHipInfo hi = backend.hip_info();
            if (hi.layers > 0) c.layers = hi.layers;
            if (hi.kv_heads > 0) c.kv_heads = hi.kv_heads;
            if (hi.head_dim > 0) c.head_dim = hi.head_dim;
            if (hi.vocab > 0) c.vocab = hi.vocab;
            if (hi.rows > 0) c.rows = hi.rows;
            c.global_layers = hi.global_layers;
            c.recurrent = backend.one_state() || (hi.layers == 40 && hi.head_dim == 256 && hi.vocab == 248320);
        }
        return c;
    }

    static EngineConfig normalize_config(EngineConfig c) {
        if (c.backend == "hip") {
            if (!c.layers_set) c.layers = 52;
            if (!c.kv_heads_set) c.kv_heads = 2;
            if (!c.head_dim_set) c.head_dim = 128;
            if (!c.vocab_set) c.vocab = 202048;
        }
        if (c.slots > 0) c.chats = std::max(c.slots, c.chats ? c.chats : c.slots > 1 ? 4 : 1);
        return c;
    }

    static std::unique_ptr<EngineBackend> make_backend(const EngineConfig& c) {
        if (c.backend == "deterministic") {
            return std::make_unique<DeterministicBackend>(c.vocab, c.kv_heads, c.head_dim);
        }
        if (c.backend == "hip") {
            return std::make_unique<HipGlimmerBackend>(c);
        }
        throw std::invalid_argument("unknown backend: " + c.backend + " (expected deterministic or hip)");
    }

    static std::unique_ptr<NeuralDrafter> make_drafter(const EngineConfig& c, const EngineBackend& backend) {
        if (!c.spec || !c.use_drafter) return nullptr;
        if (c.backend != "hip") return nullptr;
        DrafterConfig dc;
        dc.drafter_dir = c.drafter_dir;
        dc.model_dir = c.model_dir;
        dc.vocab_order_file = c.drafter_vocab_order;
        dc.dll_path = c.drafter_dll;
        if (c.drafter_head_n < 0) {
            dc.head_n = (_access(c.drafter_vocab_order.c_str(), 0) == 0) ? 49152 : 0;
        } else {
            dc.head_n = c.drafter_head_n;
        }
        dc.xcap = c.drafter_xcap;
        dc.bus = c.drafter_bus;
        dc.help_bus = c.drafter_help_bus;
        dc.fs = c.drafter_fs;
        dc.hs = c.drafter_hs;
        dc.kv_fp16 = c.drafter_kv_fp16;
        dc.tree_nodes = std::max(0, c.rows - 1);
        dc.tree_tau = c.drafter_tau;
        return std::make_unique<HipDrafterClient>(dc, backend.raw_embed_fn(), backend.raw_embed_ctx());
    }

    static StateSpec make_state_spec(const EngineConfig& c) {
        StateSpec s;
        if (c.recurrent) {
            s.slack = 0;
            s.fold = 1;
            s.check();
            return s;
        }
        s.ring = c.global_layers > 0 ? 0 : c.ring;
        s.window = c.global_layers > 0 ? 0 : c.window;
        s.slack = c.slack;
        s.block = 32;
        s.check();
        return s;
    }

    static HybridKVConfig make_kv_config(const EngineConfig& c) {
        HybridKVConfig kv;
        kv.is_sliding = c.recurrent ? std::vector<bool>(1, false) : glimmer_sliding_mask(c.layers);
        if (c.global_layers > 0) {
            kv.is_sliding.assign(size_t(c.global_layers), false);
        }
        kv.max_ctx = c.ctx;
        kv.window = c.window;
        kv.ring = c.ring;
        kv.slack = c.slack;
        kv.kv_heads = c.kv_heads;
        kv.head_dim = c.head_dim;
        kv.max_rows = c.rows;
        kv.paged_pool_pages = pool_of(c);
        return kv;
    }

    static bool is_stop(const Tokens& stops, Token t) {
        return std::find(stops.begin(), stops.end(), t) != stops.end();
    }

    static RequestOptions parse_options(const std::string& json) {
        RequestOptions opts;
        if (auto p = json.find("\"branches\""); p != std::string::npos) {
            if (auto c = json.find(':', p); c != std::string::npos) opts.branches = std::max(1, std::atoi(json.c_str() + c + 1));
        }
        if (auto p = json.find("\"min_p\""); p != std::string::npos) {
            if (auto c = json.find(':', p); c != std::string::npos) opts.min_p = std::clamp(float(std::atof(json.c_str() + c + 1)), 0.0f, 1.0f);
        }
        if (auto p = json.find("\"opening\""); p != std::string::npos) {
            if (auto c = json.find(':', p); c != std::string::npos) opts.opening = std::max(0, std::atoi(json.c_str() + c + 1));
        }
        if (auto p = json.find("\"stops\""); p != std::string::npos) {
            if (auto lb = json.find('[', p); lb != std::string::npos) {
                if (auto rb = json.find(']', lb); rb != std::string::npos) {
                    std::string inside = json.substr(lb + 1, rb - lb - 1);
                    for (char& ch : inside) {
                        if (ch == ',') ch = ' ';
                    }
                    std::istringstream iss(inside);
                    for (Token t; iss >> t;) opts.stops.push_back(t);
                }
            }
        }
        return opts;
    }

    static GenRequest parse_gen(int64_t id, const std::string& rest) {
        GenRequest req;
        req.id = id;
        size_t head = 0;
        for (int field = 0; field < 6 && head != std::string::npos; ++field) head = rest.find_first_of(kBlank, rest.find_first_not_of(kBlank, head));
        std::istringstream iss(rest.substr(0, head));
        int count = 0;
        uint64_t seed = 0;
        if (!(iss >> req.max_new >> req.sampling.temperature >> req.sampling.top_p >> req.sampling.top_k >> seed >> count)) {
            throw std::invalid_argument("malformed G command");
        }
        req.sampling.seed = seed;
        req.prompt.reserve(std::min(size_t(std::max(count, 0)), rest.size()));
        const size_t at = iss.eof() ? std::min(head, rest.size()) : size_t(iss.tellg());
        read_ints(std::string_view(rest).substr(at), req.prompt);
        if (int(req.prompt.size()) != count) throw std::invalid_argument("G prompt token count mismatch");
        return req;
    }

    void write_token_kv(int pos, Token tok, uint64_t h) {
        if (backend_->is_batched_gpu()) {
            for (int l = 0; l < kv_.layers(); ++l) {
                kv_.write_meta(l, pos, h);
            }
            return;
        }
        std::vector<float> k, v;
        for (int l = 0; l < kv_.layers(); ++l) {
            backend_->fill_kv(l, pos, tok, h, k, v);
            kv_.write_f32(l, pos, h, k.data(), v.data());
        }
    }

    int free_from(int seat) const { return cfg_.global_layers > 0 && seat == live_ ? live_from_ : std::numeric_limits<int>::max(); }
    void went_on(int from) {
        live_from_ = live_ == seat_ ? std::min(live_from_, from) : from;
        live_ = seat_;
    }
    int compute_keep(const Tokens& prompt, bool batched_gpu) {
        const int shared = std::min(forge::sched::common(cached_seq_, prompt), int(prompt.size()) - 1);
        if (cfg_.recurrent && shared < int(cached_seq_.size())) bookmarks_.spec.fold = shared < free_from(seat_);
        const Open plan = bookmarks_.open(prompt);
        int keep = plan.keep;
        if (keep > int(cached_seq_.size())) keep = int(cached_seq_.size());
        while (keep > 0 && cached_seq_[size_t(keep - 1)] != prompt[size_t(keep - 1)]) --keep;
        if (batched_gpu) {
            if (keep == int(prompt.size())) keep = std::max(0, keep - 1);
            if (!cfg_.recurrent && keep > 0 && kv_.sliding_layers() > 0 && kv_.logical_len() > cfg_.ring && keep < kv_.logical_len() - (cfg_.ring - cfg_.window)) keep = 0;
        } else {
            if (keep > 0 && keep < std::max(0, kv_.logical_len() - cfg_.window)) keep = 0;
        }
        return keep;
    }

    void drop_steps(int beyond) {
        for (const Step& s : steps_)
            if (s.pos > beyond) free_places_.push_back(s.place);
        std::erase_if(steps_, [&](const Step& s) { return s.pos > beyond; });
    }
    void find_openings() {
        namespace fs = std::filesystem;
        std::error_code bad;
        fs::create_directories(cfg_.openings, bad);
        stamp_ = 0x466F726765303031ull;
        for (const int n : {cfg_.ring, cfg_.window, cfg_.layers, cfg_.kv_heads, cfg_.head_dim}) stamp_ = hash_mix(stamp_, n);
        for (const std::string& pack : {cfg_.hub_pack, cfg_.twin_pack}) {
            stamp_ = hash_mix(stamp_, Token(fs::file_size(pack, bad) >> 6));
            stamp_ = hash_mix(stamp_, Token(fs::last_write_time(pack, bad).time_since_epoch().count() >> 24));
        }
        for (const fs::directory_entry& e : fs::directory_iterator(cfg_.openings, bad)) {
            if (e.path().extension() != ".ids") continue;
            std::ifstream in(e.path(), std::ios::binary);
            uint64_t head[2] = {};
            if (!in.read(reinterpret_cast<char*>(head), sizeof head) || head[0] != stamp_ || head[1] < 1 || head[1] > uint64_t(cfg_.ctx)) continue;
            Opening o{Tokens(size_t(head[1])), fs::path(e.path()).replace_extension().string(), e.last_write_time(bad)};
            if (in.read(reinterpret_cast<char*>(o.ids.data()), std::streamsize(o.ids.size() * sizeof(Token)))) openings_.push_back(std::move(o));
        }
        shelves_ = fs::is_directory(cfg_.openings, bad);
        std::fprintf(stderr, "forge openings: %d kept in %s\n", int(openings_.size()), cfg_.openings.c_str());
    }
    Opening* opening_of(const Tokens& prompt) {
        Opening* best = nullptr;
        for (Opening& o : openings_)
            if (o.ids.size() < prompt.size() && (!best || o.ids.size() > best->ids.size()) && std::equal(o.ids.begin(), o.ids.end(), prompt.begin())) best = &o;
        return best;
    }
    int opening_end(const GenRequest& req) const {
        const int n = int(req.prompt.size());
        if (n < 2 || (!shelves_ && !talks_on_ && seats_.empty())) return 0;
        const auto neg = std::find_if(req.prompt.begin(), req.prompt.end(), [](Token t) { return t < 0; });
        const int clean = int(neg - req.prompt.begin());
        if (req.opts.opening > 0) return std::min({req.opts.opening, clean, n - 1});
        if (cfg_.vocab == 248320) {
            int at = 0;
            while (at + 2 < clean && req.prompt[size_t(at)] == 248045 && (req.prompt[size_t(at + 1)] == 8678 || req.prompt[size_t(at + 1)] == 33259)) {
                int end = at + 2;
                while (end < clean && req.prompt[size_t(end)] != 248046) ++end;
                if (end >= clean) break;
                int next = end + 1;
                if (next < clean && req.prompt[size_t(next)] != 248045 && next + 1 < clean && req.prompt[size_t(next + 1)] == 248045) ++next;
                at = next;
            }
            if (at > 0 && at < n) return at;
        } else if (cfg_.vocab == 262144) {
            if (clean > 2 && req.prompt[0] == 1 && (req.prompt[1] == 17 || req.prompt[1] == 5 || req.prompt[1] == 36)) {
                int at = 2;
                while (at < clean && req.prompt[size_t(at)] != 3) ++at;
                if (at < clean) return at;
            }
        } else if (cfg_.vocab == 202048) {
            int at = req.prompt[0] == 200000 ? 1 : 0, found = 0;
            while (at + 2 < clean && req.prompt[size_t(at)] == 200022 && (req.prompt[size_t(at + 1)] == 15651 || req.prompt[size_t(at + 1)] == 54018)) {
                int end = at + 2;
                while (end < clean && req.prompt[size_t(end)] != 200008) ++end;
                if (end >= clean) break;
                at = found = end + 1;
            }
            if (found > 0 && found < n) return found;
        }
        if (!shelves_) return 0;
        const auto stop = std::find_if(req.prompt.begin(), neg, [&](Token t) { return std::find(req.opts.stops.begin(), req.opts.stops.end(), t) != req.opts.stops.end(); });
        return stop == neg ? 0 : int(stop - req.prompt.begin());
    }
    void drop_opening(const std::string& path) {
        std::error_code bad;
        for (const char* end : {".ids", ".hub", ".twin", ".draft"}) std::filesystem::remove(path + end, bad);
        std::erase_if(openings_, [&](const Opening& o) { return o.path == path; });
    }
    void keep_opening() {
        const int count = int(cached_seq_.size());
        const auto step = std::find_if(steps_.begin(), steps_.end(), [&](const Step& s) { return s.pos == count; });
        if (step == steps_.end()) return;
        const auto began = std::chrono::steady_clock::now();
        char name[24];
        std::snprintf(name, sizeof name, "%016llx", static_cast<unsigned long long>(cached_hashes_.back()));
        const std::string path = (std::filesystem::path(cfg_.openings) / name).string();
        try {
            drop_opening(path);
            backend_->shelve(true, step->place, path, kv_, count);
            if (drafter_) drafter_->shelve(true, step->place, path, count);
            const uint64_t head[2] = {stamp_, uint64_t(count)};
            std::ofstream out(path + ".ids", std::ios::binary);
            out.write(reinterpret_cast<const char*>(head), sizeof head);
            out.write(reinterpret_cast<const char*>(cached_seq_.data()), std::streamsize(cached_seq_.size() * sizeof(Token)));
            out.close();
            if (!out) throw std::runtime_error("cannot write " + path);
            openings_.push_back({cached_seq_, path, std::filesystem::file_time_type::clock::now()});
            while (int(openings_.size()) > kOpenings) drop_opening(std::string(std::min_element(openings_.begin(), openings_.end(), [](const Opening& a, const Opening& b) { return a.used < b.used; })->path));
            std::fprintf(stderr, "forge opening kept: %d tokens, %.0f ms\n", count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "forge opening not kept: %s\n", e.what());
            drop_opening(path);
        }
    }
    void bring_opening(const Tokens& prompt) {
        Opening* o = opening_of(prompt);
        if (!o) return;
        const int count = int(o->ids.size()), shared = std::min(forge::sched::common(cached_seq_, prompt), int(prompt.size()) - 1);
        int reach = compute_keep(prompt, true);
        for (const Step& s : steps_)
            if (s.pos <= shared) reach = std::max(reach, s.pos);
        if (count < reach + kLeastMark) return;
        const auto began = std::chrono::steady_clock::now();
        const std::string path = o->path;
        const Tokens ids = o->ids;
        reset_or_trim_to(0);
        make_room(count / forge::sched::kPage + 3);
        const int place = take_place();
        if (place < 0) return;
        uint64_t h = 1;
        for (int p = 0; p < count; ++p) {
            h = hash_mix(h, ids[size_t(p)]);
            cached_hashes_.push_back(h);
            for (int l = 0; l < kv_.layers(); ++l)
                if (!kv_.is_sliding(l) || p >= count - cfg_.ring) kv_.write_meta(l, p, h);
        }
        cached_seq_ = ids;
        bookmarks_.wrote(0, count);
        bookmarks_.extend(ids.begin(), ids.end());
        steps_.push_back({count, place, ++uses_});
        try {
            backend_->shelve(false, place, path, kv_, count);
            if (drafter_) drafter_->shelve(false, place, path, count);
            std::error_code bad;
            o->used = std::filesystem::file_time_type::clock::now();
            std::filesystem::last_write_time(path + ".ids", o->used, bad);
            std::fprintf(stderr, "forge opening back: %d tokens, %.0f ms\n", count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "forge opening not read: %s\n", e.what());
            drop_opening(path);
            reset_or_trim_to(0);
        }
    }
    static Reach reach_of(const Tokens& had, const Bookmarks& b, const std::vector<Step>& steps, const Tokens& prompt, int from, int most = std::numeric_limits<int>::max()) {
        const int size = int(had.size()), shared = std::min(forge::sched::common(had, prompt), int(prompt.size()) - 1);
        Reach r{shared == size ? size : 0, b.marks.empty() ? size : b.marks.back().pos};
        for (const auto& m : b.marks)
            if (m.pos <= shared) r.pos = std::max(r.pos, m.pos);
        for (const Step& s : steps)
            if (s.pos <= shared) r.pos = std::max(r.pos, s.pos);
        if (shared >= from && r.anchor - shared < most) r.pos = shared;
        return r;
    }
    std::pair<const Talk*, int> talk_for(const Tokens& prompt) const {
        std::pair<const Talk*, int> best{nullptr, 0};
        for (const Talk& t : talks_) {
            const int shared = std::min(forge::sched::common(t.ids, prompt), int(prompt.size()) - 1);
            for (const int s : t.stops)
                if (s <= shared && s > best.second) best = {&t, s};
        }
        return best;
    }
    int most_alike(const Tokens& prompt) const {
        int best = forge::sched::common(cached_seq_, prompt);
        for (int i = 0; i < int(seats_.size()); ++i)
            if (i != seat_) best = std::max(best, forge::sched::common(seats_[size_t(i)].cached_seq, prompt));
        for (const Talk& t : talks_) best = std::max(best, forge::sched::common(t.ids, prompt));
        return std::min(best, int(prompt.size()) - 1);
    }
    int choose_talk_seat(const Tokens& prompt) {
        const int on_disk = talk_for(prompt).second;
        int best = -1, most = 0;
        std::pair<int, uint64_t> least{};
        for (int i = 0; i < int(seats_.size()); ++i) {
            const Seat& s = seats_[size_t(i)];
            if (s.busy) continue;
            const bool here = i == seat_;
            const Tokens& had = here ? cached_seq_ : s.cached_seq;
            const Reach r = reach_of(had, here ? bookmarks_ : s.bookmarks, here ? steps_ : s.steps, prompt, free_from(i), kLeastMark);
            const bool own = r.pos >= r.anchor, most_of_it = r.pos > on_disk && size_t(r.pos) * 2 >= had.size();
            const int worth = r.pos >= 64 && (own || most_of_it) && on_disk < r.pos + kLeastMark ? r.pos : 0;
            const std::pair<int, uint64_t> loss{owes(i), had.empty() ? 0 : s.used};
            if (best < 0 || worth > most || (worth == most && loss < least)) {
                best = i;
                most = worth;
                least = loss;
            }
        }
        return best;
    }
    bool asked() {
        std::lock_guard<std::mutex> lk(desk_mu_);
        return !backlog_.empty() || entering_ > 0 || closing_;
    }
    bool on_disk(Keep how, const std::string& file) {
        if (how == Keep::now) return true;
        sealer_.pour(file);
        if (how == Keep::closing) return sealer_.still(close_by_);
        while (!sealer_.still(std::chrono::steady_clock::now() + std::chrono::milliseconds(10)))
            if (asked()) return false;
        return !asked();
    }
    int owes(int seat) const {
        const Seat& s = seats_[size_t(seat)];
        const Filed& filed = seat == seat_ ? filed_ : s.filed;
        const int size = int((seat == seat_ ? cached_seq_ : s.cached_seq).size());
        if (!talks_on_ || size < kLeastOpening || filed.upto == size) return 0;
        return filed.torn || filed.path.empty() ? size : size - std::min(filed.upto, size);
    }
    bool fits_closing(int fresh) const {
        return std::chrono::duration<double>(close_by_ - std::chrono::steady_clock::now()).count() > double(fresh) / kDiskWords + kClosingStops * kDiskStop;
    }
    int unsaved_seat(bool closing = false) const {
        int best = -1;
        for (int i = 0; i < int(seats_.size()); ++i) {
            const Seat& s = seats_[size_t(i)];
            const int fresh = owes(i);
            if (!s.busy && fresh && (!closing || fits_closing(fresh)) && (best < 0 || s.used > seats_[size_t(best)].used)) best = i;
        }
        return best;
    }
    bool cards_idle() const { return !taken_ && !held_ && !back_ && idle_ == cfg_.slots; }
    void keep_talk_of(std::unique_lock<std::mutex>& lk, int seat, Keep how) {
        taken_ = true;
        lk.unlock();
        try {
            sit(seat);
            save_talk(how);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "forge chat not kept: %s\n", e.what());
        }
        lk.lock();
        taken_ = false;
        desk_cv_.notify_all();
    }
    bool keep_idle_talk(std::unique_lock<std::mutex>& lk) {
        if (closing_ || !backlog_.empty() || !cards_idle() || unsaved_seat() < 0) return false;
        if (desk_cv_.wait_for(lk, std::chrono::milliseconds(cfg_.openings_after), [&] { return !backlog_.empty() || closing_; })) return false;
        const int seat = unsaved_seat();
        if (seat < 0 || !cards_idle()) return false;
        keep_talk_of(lk, seat, Keep::idle);
        return true;
    }
    void keep_all_talks(std::unique_lock<std::mutex>& lk) {
        for (int seat; !taken_ && idle_ == cfg_.slots && (seat = unsaved_seat(true)) >= 0;) keep_talk_of(lk, seat, Keep::closing);
        scraps_ = sealer_.stop(close_by_);
        if (unsaved_seat() >= 0 || !scraps_.empty()) std::fprintf(stderr, "forge chats: closing, not every chat is kept\n");
        scraps_.push_back(filed_.path);
        for (const Seat& s : seats_) scraps_.push_back(s.filed.path);
    }
    void sweep_scraps() {
        namespace fs = std::filesystem;
        std::error_code bad;
        for (const std::string& path : scraps_) {
            if (path.empty() || fs::exists(path + ".ids", bad)) continue;
            std::vector<fs::path> all;
            for (const fs::directory_entry& e : fs::directory_iterator(cfg_.openings, bad))
                if (e.path().stem() == fs::path(path).filename()) all.push_back(e.path());
            for (const fs::path& p : all) fs::remove(p, bad);
        }
    }
    static std::vector<std::string> talk_files(const Talk& t) {
        std::vector<std::string> all{t.path + ".ids", t.path + ".hub", t.path + ".draft"};
        for (const int s : t.stops) all.push_back(t.path + "." + std::to_string(s));
        return all;
    }
    static uintmax_t weigh(const Talk& t) {
        uintmax_t all = 0;
        for (const std::string& f : talk_files(t)) {
            std::error_code bad;
            const uintmax_t n = std::filesystem::file_size(f, bad);
            if (!bad) all += n;
        }
        return all;
    }
    void find_talks() {
        namespace fs = std::filesystem;
        std::error_code bad;
        fs::create_directories(cfg_.openings, bad);
        stamp_ = 0x466F726765303174ull;
        for (const int n : {cfg_.layers, cfg_.kv_heads, cfg_.head_dim, cfg_.vocab}) stamp_ = hash_mix(stamp_, n);
        for (const std::string& pack : {cfg_.hub_pack, cfg_.twin_pack}) {
            std::vector<std::pair<std::string, uint64_t>> parts;
            const auto weigh_in = [&](const fs::path& p) {
                std::error_code no;
                parts.push_back({p.filename().string(), uint64_t(fs::file_size(p, no) >> 6) * 31 + uint64_t(fs::last_write_time(p, no).time_since_epoch().count() >> 24)});
            };
            if (!fs::is_directory(pack, bad)) weigh_in(pack);
            else
                for (const fs::directory_entry& e : fs::directory_iterator(pack, bad))
                    if (e.is_regular_file(bad)) weigh_in(e.path());
            std::sort(parts.begin(), parts.end());
            for (const auto& [name, mark] : parts) stamp_ = hash_mix(hash_mix(stamp_, Token(mark)), Token(mark >> 32));
        }
        std::unordered_set<std::string> known;
        std::vector<fs::path> all;
        for (const fs::directory_entry& e : fs::directory_iterator(cfg_.openings, bad))
            if (e.path().filename().string().rfind("chat-", 0) == 0) all.push_back(e.path());
        for (const fs::path& p : all) {
            if (p.extension() != ".ids") continue;
            std::ifstream in(p, std::ios::binary);
            uint64_t head[3] = {};
            if (!in.read(reinterpret_cast<char*>(head), sizeof head) || head[0] != stamp_ || head[1] < 1 || head[1] > uint64_t(cfg_.ctx) || head[2] < 1 || head[2] > 64) continue;
            Talk t{Tokens(size_t(head[1])), std::vector<int>(size_t(head[2])), fs::path(p).replace_extension().string(), fs::last_write_time(p, bad)};
            if (!in.read(reinterpret_cast<char*>(t.stops.data()), std::streamsize(t.stops.size() * sizeof(int))) ||
                !in.read(reinterpret_cast<char*>(t.ids.data()), std::streamsize(t.ids.size() * sizeof(Token)))) continue;
            std::erase_if(t.stops, [&](int s) { return s < 1 || s > int(t.ids.size()) || !fs::exists(t.path + "." + std::to_string(s), bad); });
            if (t.stops.empty() || !fs::exists(t.path + ".hub", bad)) continue;
            for (const std::string& f : talk_files(t)) known.insert(fs::path(f).filename().string());
            t.bytes = weigh(t);
            talks_.push_back(std::move(t));
        }
        for (const fs::path& p : all)
            if (!known.count(p.filename().string()) && fs::last_write_time(p, bad) < fs::file_time_type::clock::now() - std::chrono::hours(24)) fs::remove(p, bad);
        talks_on_ = fs::is_directory(cfg_.openings, bad);
        uintmax_t bytes = 0;
        for (const Talk& t : talks_) bytes += t.bytes;
        std::fprintf(stderr, "forge chats: %d kept in %s, %.1f GB of %d\n", int(talks_.size()), cfg_.openings.c_str(), double(bytes) / double(1 << 30), cfg_.openings_gb);
        make_disk_room(0);
    }
    void drop_talk(const std::string path) {
        const auto t = std::find_if(talks_.begin(), talks_.end(), [&](const Talk& o) { return o.path == path; });
        if (t == talks_.end()) return;
        sealer_.forget(path);
        for (const std::string& f : talk_files(*t)) {
            std::error_code bad;
            std::filesystem::remove(f, bad);
        }
        talks_.erase(t);
        if (filed_.path == path) filed_ = {};
        for (Seat& s : seats_)
            if (s.filed.path == path) s.filed = {{}, {}, s.filed.upto, false};
    }
    bool make_disk_room(uintmax_t coming) {
        for (;;) {
            uintmax_t bytes = coming;
            const Talk* oldest = nullptr;
            for (const Talk& t : talks_) {
                bytes += t.bytes;
                if (t.path != filed_.path && (!oldest || t.used < oldest->used)) oldest = &t;
            }
            std::error_code bad;
            const auto disk = std::filesystem::space(cfg_.openings, bad);
            const bool fits = bytes <= uintmax_t(cfg_.openings_gb) << 30, spare = bad || disk.available >= kSpareDisk + coming;
            if (fits && spare) return true;
            if (!oldest) return false;
            drop_talk(oldest->path);
        }
    }
    void write_talk(const Talk& t) {
        const uint64_t head[3] = {stamp_, uint64_t(t.ids.size()), uint64_t(t.stops.size())};
        forge::shelf::Sealer::Job job{t.path, {t.path + ".hub"}, {}};
        for (const int s : t.stops) job.files.push_back(t.path + "." + std::to_string(s));
        std::error_code bad;
        if (std::filesystem::exists(t.path + ".draft", bad)) job.files.push_back(t.path + ".draft");
        const auto put = [&](const void* from, size_t bytes) { job.words.insert(job.words.end(), static_cast<const uint8_t*>(from), static_cast<const uint8_t*>(from) + bytes); };
        put(head, sizeof head);
        put(t.stops.data(), t.stops.size() * sizeof(int));
        put(t.ids.data(), t.ids.size() * sizeof(Token));
        sealer_.add(std::move(job));
    }
    bool save_talk(Keep how) {
        const int count = int(cached_seq_.size());
        if (!talks_on_ || count < kLeastOpening || filed_.upto == count) return true;
        const auto began = std::chrono::steady_clock::now();
        const auto known = [&] { return std::find_if(talks_.begin(), talks_.end(), [&](const Talk& t) { return t.path == filed_.path; }); };
        std::error_code bad;
        try {
            put_mark();
            if (std::none_of(steps_.begin(), steps_.end(), [&](const Step& s) { return s.pos == count; })) throw std::runtime_error("no bookmark is free");
            if (!make_disk_room(uintmax_t(count) * 12288 + (uintmax_t(512) << 20))) throw std::runtime_error("the disk has no room");
            if (filed_.path.empty()) {
                char name[32];
                std::snprintf(name, sizeof name, "chat-%016llx", static_cast<unsigned long long>(cached_hashes_.back() ^ uint64_t(std::chrono::system_clock::now().time_since_epoch().count())));
                filed_ = {(std::filesystem::path(cfg_.openings) / name).string(), {}, 0, false};
            }
            const std::string path = filed_.path;
            if (filed_.torn) {
                sealer_.forget(path);
                std::filesystem::remove(path + ".ids", bad);
                if (const auto was = known(); was != talks_.end()) {
                    for (const int s : was->stops)
                        if (std::find(filed_.stops.begin(), filed_.stops.end(), s) == filed_.stops.end()) std::filesystem::remove(path + "." + std::to_string(s), bad);
                    talks_.erase(was);
                }
                filed_.torn = false;
            }
            const int stride = how == Keep::idle ? kIdleStride : kTalkStride;
            for (int at = std::min(stride, count);; at = std::min(at + stride, count)) {
                backend_->shelve(true, -1, path, kv_, at);
                if (!on_disk(how, path + ".hub")) return false;
                if (at == count) break;
            }
            Talk t{cached_seq_, {}, path, std::filesystem::file_time_type::clock::now()};
            std::sort(steps_.begin(), steps_.end(), [](const Step& a, const Step& b) { return a.pos < b.pos; });
            for (const Step& s : steps_) {
                if (how == Keep::closing && steps_.data() + steps_.size() - &s > kClosingStops) continue;
                if (std::find(filed_.stops.begin(), filed_.stops.end(), s.pos) == filed_.stops.end()) {
                    backend_->shelve(true, s.place, path, kv_, s.pos);
                    filed_.stops.push_back(s.pos);
                    if (!on_disk(how, path + "." + std::to_string(s.pos)) && s.pos != count) return false;
                }
            }
            t.stops = filed_.stops;
            std::sort(t.stops.begin(), t.stops.end());
            std::vector<int> gone;
            for (; int(t.stops.size()) > kStops; t.stops.erase(t.stops.begin() + 1)) gone.push_back(t.stops[1]);
            write_talk(t);
            for (const int s : gone) std::filesystem::remove(path + "." + std::to_string(s), bad);
            std::erase_if(talks_, [&](const Talk& o) { return o.path == path; });
            t.bytes = weigh(t);
            filed_.stops = t.stops;
            filed_.upto = count;
            talks_.push_back(std::move(t));
            make_disk_room(0);
            std::fprintf(stderr, "forge chat kept: %d tokens, %.0f ms\n", count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "forge chat not kept: %s\n", e.what());
            if (!filed_.path.empty() && known() == talks_.end()) {
                sealer_.forget(filed_.path);
                for (const std::string& f : talk_files({{}, filed_.stops, filed_.path, {}, 0})) std::filesystem::remove(f, bad);
            }
            filed_ = {};
            filed_.upto = count;
        }
        return true;
    }
    void ready_talk(const Tokens& prompt) {
        if (const Talk* wanted = talk_for(prompt).first) talks_[size_t(wanted - talks_.data())].used = std::filesystem::file_time_type::clock::now();
        const Reach r = reach_of(cached_seq_, bookmarks_, steps_, prompt, free_from(seat_));
        const int had = int(cached_seq_.size());
        if (had && (r.pos < r.anchor || talk_for(prompt).second >= r.pos + kLeastMark)) {
            if (had - r.pos >= kLeastMark) save_talk(Keep::now);
            filed_ = {};
        }
        const auto [talk, count] = talk_for(prompt);
        if (!talk || count < r.pos + kLeastMark) return;
        const auto began = std::chrono::steady_clock::now();
        const std::string path = talk->path;
        const Tokens ids(talk->ids.begin(), talk->ids.begin() + count);
        const std::vector<int> stops = talk->stops;
        const int whole = int(talk->ids.size()), last = stops.size() > 1 ? stops[stops.size() - 2] : stops.back();
        reset_or_trim_to(0);
        make_room((int(prompt.size()) + cfg_.rows) / forge::sched::kPage + 3);
        live_ = -1;
        const int place = take_place();
        if (place < 0) return;
        uint64_t h = 1;
        for (int p = 0; p < count; ++p) {
            h = hash_mix(h, ids[size_t(p)]);
            cached_hashes_.push_back(h);
            write_token_kv(p, ids[size_t(p)], h);
        }
        cached_seq_ = ids;
        bookmarks_.wrote(0, count);
        bookmarks_.extend(ids.begin(), ids.end());
        steps_.push_back({count, place, ++uses_});
        try {
            backend_->shelve(false, place, path, kv_, count);
            const bool taken = std::any_of(seats_.begin(), seats_.end(), [&](const Seat& s) { return s.filed.path == path; });
            if (count >= last && !taken) {
                filed_ = {path, stops, whole, false};
                filed_.cut(count);
            }
            for (Talk& t : talks_)
                if (t.path == path) {
                    t.used = std::filesystem::file_time_type::clock::now();
                    std::error_code bad;
                    std::filesystem::last_write_time(path + ".ids", t.used, bad);
                }
            std::fprintf(stderr, "forge chat back: %d tokens, %.0f ms\n", count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "forge chat not read: %s\n", e.what());
            if (std::string(e.what()).find(path) != std::string::npos) drop_talk(path);
            reset_or_trim_to(0);
        }
    }
    int take_place() {
        const auto stale = [](const Step& a, const Step& b) { return a.used < b.used; };
        std::vector<Step>* from = int(steps_.size()) >= kMarksAChat ? &steps_ : nullptr;
        if (!from && free_places_.empty()) {
            from = steps_.empty() ? nullptr : &steps_;
            for (Seat& s : seats_)
                if (!s.steps.empty() && (!from || std::min_element(s.steps.begin(), s.steps.end(), stale)->used < std::min_element(from->begin(), from->end(), stale)->used)) from = &s.steps;
            if (!from) return -1;
        }
        if (from) {
            const auto oldest = std::min_element(from->begin(), from->end(), stale);
            free_places_.push_back(oldest->place);
            from->erase(oldest);
        }
        const int place = free_places_.back();
        free_places_.pop_back();
        return place;
    }
    void put_mark() {
        const int pos = int(cached_seq_.size());
        if (pos < kLeastMark || (free_places_.empty() && steps_.empty() && seats_.empty()) || (cfg_.recurrent && !bookmarks_.spec.fold)) return;
        for (Step& s : steps_)
            if (s.pos == pos) {
                s.used = ++uses_;
                return;
            }
        const int place = take_place();
        if (place < 0) return;
        try {
            backend_->mark(place);
            if (drafter_) drafter_->mark(place);
        } catch (const std::exception& e) {
            free_places_.push_back(place);
            if (!cfg_.recurrent) throw;
            std::fprintf(stderr, "forge chat not marked: %s\n", e.what());
            return;
        }
        steps_.push_back({pos, place, ++uses_});
    }
    int step_back(int shared, int keep) {
        drop_steps(shared);
        Step* best = nullptr;
        for (Step& s : steps_)
            if (s.pos > keep && (!best || s.pos > best->pos)) best = &s;
        if (!best) return keep;
        best->used = ++uses_;
        kv_.step_back(best->pos);
        cached_seq_.resize(size_t(best->pos));
        cached_hashes_.resize(size_t(best->pos));
        filed_.cut(best->pos);
        bookmarks_.seq = cached_seq_;
        bookmarks_.top = best->pos;
        bookmarks_.low = std::max(0, best->pos - cfg_.window);
        backend_->back(best->place);
        if (drafter_) drafter_->back(best->place);
        return best->pos;
    }

    void reset_or_trim_to(int keep) {
        if (keep == 0) {
            drop_steps(0);
            kv_.reset();
            cached_seq_.clear();
            cached_hashes_.clear();
            bookmarks_.forget();
            filed_ = {};
            if (drafter_) drafter_->reset();
        } else {
            kv_.trim_to(keep);
            cached_seq_.resize(size_t(keep));
            cached_hashes_.resize(size_t(keep));
            filed_.cut(keep);
            if (bookmarks_.size() > keep) bookmarks_.seq.resize(size_t(keep));
            if (drafter_) drafter_->rewind(keep);
        }
    }

    void give_taps(int from, int to, bool peer) {
        for (int p = from; p < to; p += cfg_.rows) {
            const int n = std::min(cfg_.rows, to - p);
            backend_->place_taps(p, n);
            tap_rows_buf_.resize(size_t(n));
            for (int i = 0; i < n; ++i) tap_rows_buf_[size_t(i)] = i;
            if (peer) {
                const uint32_t seq = ++tap_seq_;
                backend_->push_taps(tap_rows_buf_, peer_ctx_feats_, peer_tap_flag_, seq);
                drafter_->ctx_put_peer(p, n, seq, p + n < to);
            } else {
                backend_->read_taps(tap_rows_buf_, tap_scratch_);
                drafter_->ctx_put(p, n, tap_scratch_.data());
            }
        }
    }

    RunResult generate_internal(const GenRequest& req, bool stream_out, int branch = 0) {
        const auto t_start = std::chrono::steady_clock::now();
        RunResult out;
        if (req.prompt.empty()) return out;
        if (int(req.prompt.size()) + cfg_.rows > cfg_.ctx) {
            throw std::out_of_range("prompt exceeds engine ctx");
        }

        const bool batched_gpu = backend_->is_batched_gpu();
        if (batched_gpu && shelves_) bring_opening(req.prompt);
        if (batched_gpu && cfg_.recurrent) ready_talk(req.prompt);
        const int shared = std::min(forge::sched::common(cached_seq_, req.prompt), int(req.prompt.size()) - 1);
        const int keep = step_back(shared, compute_keep(req.prompt, batched_gpu));
        const int opened = keep + std::max(0, opening_end(req) - keep) / 128 * 128;
        const Opening* known = shelves_ ? opening_of(req.prompt) : nullptr;
        const int known_at = shelves_ ? (known ? int(known->ids.size()) : 0) : talks_on_ ? talk_for(req.prompt).second : 0;
        const int keep_at = (shelves_ || talks_on_ || !seats_.empty()) && opened >= kLeastOpening && opened >= std::max(keep, known_at) + kLeastMark ? opened : -1;
        const int alike = cfg_.recurrent && batched_gpu ? most_alike(req.prompt) : 0;
        const int learn_at = keep_at > 0 ? keep_at : alike >= kLeastOpening && alike - keep >= kLeastMark ? keep + (alike - keep) / 128 * 128 : cfg_.recurrent ? -1 : shared - keep >= kLeastMark && (!free_places_.empty() || !steps_.empty() || !seats_.empty()) ? keep + (shared - keep) / 128 * 128 : -1;
        out.cached_n = keep;
        reset_or_trim_to(keep);
        make_room((int(req.prompt.size()) - keep + cfg_.rows) / forge::sched::kPage + 3);
        went_on(keep);
        see(req, keep);
        if (drafter_) drafter_->on_tokens_seen(req.prompt.data(), int(req.prompt.size()));

        uint64_t h = cached_hashes_.empty() ? 1ull : cached_hashes_.back();
        const bool greedy = req.sampling.temperature <= 0.0f || req.sampling.top_k == 1;
        const bool use_topk_fast = batched_gpu && cfg_.use_topk && backend_->supports_fast_path() && req.sampling.repetition_penalty == 1.0f &&
                                   (greedy || (req.sampling.top_k > 0 && req.sampling.top_k <= 256) || backend_->hip_info().trims_lists != 0);
        const int topk_want = greedy ? 1 : req.sampling.top_k <= 0 ? 256 : std::min(req.sampling.top_k, 256);
        SamplingParams sp = req.sampling;
        sp.seed = forge::sched::lane_seed(req.sampling.seed, branch);
        sp.stream = 0;
        const auto tell_noise = [&] {
            if (!batched_gpu || drafter_) return;
            const float cut = sp.min_p > 0.0f ? std::log(sp.min_p) : -30.0f;
            sp.shared_noise = backend_->share_noise(sp.seed, greedy ? 0.0f : 1.0f / sp.temperature, cut);
        };
        tell_noise();
        SharedDraw draws;
        if (batched_gpu && drafter_ && cfg_.drafter_shares && !greedy) {
            draws.on = sp.shared_noise = true;
            draws.seed = sp.seed;
            draws.inv_t = 1.0 / double(sp.temperature);
        }
        const bool can_peer_taps = peer_taps_ok_ && drafter_ && peer_ctx_feats_ && peer_tap_flag_;
        std::vector<float> first_logits;
        Token first_anchor_fast = 0;
        bool have_first_anchor_fast = false;
        int b16_start = keep;
        take_back(int(req.prompt.size()) - keep);
        if (batched_gpu) {
            const int prompt_len = int(req.prompt.size());
            const int max_chunk = std::min(cfg_.rows, std::max(1, cfg_.ring - cfg_.window + 1));
            const int tap_from = drafter_ ? std::max(keep, prompt_len - drafter_->window_size() - cfg_.rows) : prompt_len;
            const bool reads = backend_->reads_with_taps();
            const int prefill_end = reads ? prompt_len - (prompt_len - keep - 1) % cfg_.rows - 1 : drafter_ ? tap_from : prompt_len;
            const int least = cfg_.recurrent && !cfg_.global_layers ? 1 : 128;
            if (backend_->supports_prefill() && (prefill_end - keep) >= (reads ? cfg_.reader_least : least)) {
                int p0 = keep;
                while (p0 < prefill_end && ((prefill_end - p0) >= least || (!reads && p0 > keep))) {
                    if (stream_out && is_cancelled(req.id, branch)) {
                        out.prefill_yielded = true;
                        out.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                        return out;
                    }
                    const int stop_at = (reads || cfg_.recurrent) && learn_at > p0 && learn_at < prefill_end ? learn_at : prefill_end;
                    const int want_count = stop_at - p0;
                    const int taps_at = drafter_ && stop_at != prefill_end ? std::max(keep, stop_at - drafter_->window_size() - cfg_.rows) : tap_from;
                    const bool want_logits = !reads && (prefill_end == prompt_len) && (!cfg_.recurrent || stop_at == prefill_end);
                    pf_toks_buf_.assign(req.prompt.begin() + p0, req.prompt.begin() + stop_at);
                    pf_hashes_buf_.clear();
                    pf_hashes_buf_.reserve(size_t(want_count));
                    uint64_t h_tmp = h;
                    for (int i = 0; i < want_count; ++i) {
                        h_tmp = hash_mix(h_tmp, pf_toks_buf_[size_t(i)]);
                        pf_hashes_buf_.push_back(h_tmp);
                        for (int l = 0; l < kv_.layers(); ++l) {
                            if (!kv_.is_sliding(l)) kv_.full(l).write_meta(kv_.full_seq_id(l), p0 + i, h_tmp);
                        }
                    }
                    set_prefill_cancel_flag(0);
                    active_req_id_.store(req.id);
                    active_branch_.store(branch);
                    in_prefill_.store(true);
                    if (is_cancelled(req.id, branch) || (stream_out && (newcomer() || (preempt_depth_.load() == 0 && has_waiting_gen())))) {
                        set_prefill_cancel_flag(1);
                    }
                    ForgeHipPrefillStats pf_stats{};
                    int rc = 0;
                    const bool with_others = shared_cards(want_count);
                    const int most_chunks = with_others && cfg_.shared_chunks > 0 ? cfg_.shared_chunks : reads && !with_others ? 0 : cfg_.prefill_max_chunks;
                    const auto forget_from = [&] {
                        for (int l = 0; l < kv_.layers(); ++l) {
                            if (!kv_.is_sliding(l)) kv_.full(l).trim_to(kv_.full_seq_id(l), p0);
                        }
                        bookmarks_.wrote(p0, want_count);
                    };
                    try {
                        rc = backend_->prefill(
                            pf_toks_buf_, p0, kv_, want_logits, most_chunks,
                            &prefill_cancel_flag_, want_logits ? &first_logits : nullptr, &pf_stats, drafter_ ? taps_at : -1);
                    } catch (...) {
                        in_prefill_.store(false);
                        set_prefill_cancel_flag(0);
                        active_req_id_.store(-1);
                        forget_from();
                        if (drafter_) drafter_->rewind(p0);
                        throw;
                    }
                    in_prefill_.store(false);
                    set_prefill_cancel_flag(0);
                    active_req_id_.store(-1);

                    const int done = std::clamp(pf_stats.tokens_done, 0, want_count);
                    if (rc == 0 && done != want_count) {
                        forget_from();
                        throw std::runtime_error("forge_hip_prefill returned 0 with incomplete tokens_done");
                    }
                    for (int l = 0; l < kv_.layers(); ++l) {
                        if (!kv_.is_sliding(l)) kv_.full(l).trim_to(kv_.full_seq_id(l), p0 + done);
                    }
                    if (done > 0) {
                        const int slide_from = std::max(0, done - cfg_.ring);
                        for (int i = slide_from; i < done; ++i) {
                            const int pos = p0 + i;
                            const uint64_t hh = pf_hashes_buf_[size_t(i)];
                            for (int l = 0; l < kv_.layers(); ++l) {
                                if (kv_.is_sliding(l)) kv_.write_meta(l, pos, hh);
                            }
                        }
                        if (kv_.sliding_layers() == 0) {
                            for (int l = 0; l < kv_.layers(); ++l) {
                                kv_.write_meta(l, p0 + done - 1, pf_hashes_buf_[size_t(done - 1)]);
                            }
                        }
                        cached_seq_.insert(cached_seq_.end(), pf_toks_buf_.begin(), pf_toks_buf_.begin() + done);
                        cached_hashes_.insert(cached_hashes_.end(), pf_hashes_buf_.begin(), pf_hashes_buf_.begin() + done);
                        h = cached_hashes_.back();
                        bookmarks_.wrote(p0, done);
                        bookmarks_.extend(pf_toks_buf_.begin(), pf_toks_buf_.begin() + done);
                        bookmarks_.spec = state_spec_;
                    }
                    if (reads && drafter_) {
                        const int t0 = std::max(p0, taps_at);
                        const int fed = std::clamp(pf_stats.taps_fed, 0, std::max(0, p0 + done - t0));
                        if (fed > 0) drafter_->note_ctx_put(t0, fed);
                        give_taps(t0 + fed, p0 + done, can_peer_taps);
                    }
                    p0 += done;
                    out.prefill_tokens += done;
                    out.prefill_chunks += pf_stats.chunks_done;
                    out.prefill_ms += pf_stats.total_ms;
                    if (rc == 0 && stop_at == prefill_end) break;
                    if (rc == 0) {
                        put_mark();
                        if (p0 == keep_at) {
                            if (shelves_) {
                                const Opening* had = opening_of(req.prompt);
                                if (!had || int(had->ids.size()) < keep_at) keep_opening();
                            } else if (talks_on_ && talk_for(req.prompt).second < keep_at) {
                                save_talk(Keep::now);
                            }
                        }
                        continue;
                    }
                    out.prefill_yielded = true;
                    if (stream_out) {
                        std::printf("P {\"requests\":[{\"id\":%lld,\"phase\":\"reading\",\"read\":%d,\"prompt\":%d}],\"util\":{\"cpu\":1.0}}\n",
                                    static_cast<long long>(req.id), p0, prompt_len);
                        std::fflush(stdout);
                    }
                    if (stream_out && is_cancelled(req.id, branch)) {
                        out.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                        return out;
                    }
                    if (!seats_.empty()) {
                        turn_over(prefill_end - p0);
                        tell_noise();
                        take_back(prefill_end - p0);
                        if (reads && !backend_->reads_with_taps()) break;
                        continue;
                    }
                    bool did_preempt = false;
                    if (stream_out && preempt_depth_.load() == 0 && has_waiting_gen()) {
                        std::vector<std::string> prefix_cmds;
                        if (auto gen_line = take_preempt_batch(prefix_cmds)) {
                            did_preempt = true;
                            const int64_t saved_id = active_req_id_.load();
                            const int saved_br = active_branch_.load();
                            ++preempt_depth_;
                            try {
                                for (const std::string& pln : prefix_cmds) handle_line(pln);
                                handle_line(*gen_line);
                            } catch (...) {
                                --preempt_depth_;
                                active_req_id_.store(saved_id);
                                active_branch_.store(saved_br);
                                throw;
                            }
                            --preempt_depth_;
                            active_req_id_.store(saved_id);
                            active_branch_.store(saved_br);
                            if (is_cancelled(req.id, branch)) {
                                out.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                                return out;
                            }
                            const int rkeep = compute_keep(req.prompt, true);
                            p0 = std::min(rkeep, prefill_end - 1);
                            reset_or_trim_to(p0);
                            see(req, p0);
                            if (p0 == 0 && drafter_) drafter_->on_tokens_seen(req.prompt.data(), int(req.prompt.size()));
                            h = cached_hashes_.empty() ? 1ull : cached_hashes_.back();
                            tell_noise();
                        }
                    }
                    if (done == 0 && !did_preempt) break;
                }
                b16_start = p0;
            }
            int steps_here = 0;
            for (int p0 = b16_start; p0 < prompt_len; p0 += max_chunk) {
                if (stream_out && is_cancelled(req.id, branch)) {
                    bookmarks_.wrote(b16_start, p0 - b16_start);
                    bookmarks_.extend(req.prompt.begin() + b16_start, req.prompt.begin() + p0);
                    out.prefill_yielded = true;
                    out.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                    return out;
                }
                if (newcomer() || ++steps_here > cfg_.read_run) {
                    turn_over(prompt_len - p0);
                    tell_noise();
                    steps_here = 0;
                }
                const int chunk = std::min(max_chunk, prompt_len - p0);
                bookmarks_.spec = state_spec_;
                chunk_toks_buf_.clear();
                chunk_pos_buf_.clear();
                chunk_toks_buf_.reserve(size_t(chunk));
                chunk_pos_buf_.reserve(size_t(chunk));
                for (int i = 0; i < chunk; ++i) {
                    const int p = p0 + i;
                    const Token tok = req.prompt[size_t(p)];
                    h = hash_mix(h, tok);
                    write_token_kv(p, tok, h);
                    cached_seq_.push_back(tok);
                    cached_hashes_.push_back(h);
                    chunk_toks_buf_.push_back(tok);
                    chunk_pos_buf_.push_back(p);
                }
                const bool is_last = (p0 + chunk == prompt_len);
                const bool want_taps = drafter_ && (p0 + chunk > tap_from);
                const int skip = std::max(0, tap_from - p0);
                if (use_topk_fast) {
                    const ForgeHipTopKRow* tk = backend_->forward_batch_topk(
                        p0, chunk_toks_buf_, chunk_pos_buf_, {}, kv_, true, is_last, topk_want, false,
                        (want_taps && !can_peer_taps) ? &tap_scratch_ : nullptr);
                    if (want_taps) {
                        if (can_peer_taps) {
                            tap_rows_buf_.resize(size_t(chunk - skip));
                            for (int i = 0; i < chunk - skip; ++i) tap_rows_buf_[size_t(i)] = skip + i;
                            const uint32_t seq = ++tap_seq_;
                            backend_->push_taps(tap_rows_buf_, peer_ctx_feats_, peer_tap_flag_, seq);
                            drafter_->ctx_put_peer(p0 + skip, chunk - skip, seq, is_last);
                        } else {
                            drafter_->ctx_put(p0 + skip, chunk - skip, tap_scratch_.data() + size_t(skip) * size_t(kDrafterFeat));
                        }
                    }
                    if (is_last && tk && !tk[chunk - 1].overflow && tk[chunk - 1].count > 0) {
                        SamplingParams sp_first = req.sampling;
                        sp_first.seed = forge::sched::lane_seed(req.sampling.seed, branch);
                        sp_first.stream = 0;
                        first_anchor_fast = Sampler::sample_topk(tk[chunk - 1].ids, tk[chunk - 1].logits, tk[chunk - 1].count, sp_first, uint64_t(cached_seq_.size()));
                        have_first_anchor_fast = true;
                    } else if (is_last) {
                        const auto fb = backend_->forward_batch(p0, chunk_toks_buf_, chunk_pos_buf_, {}, kv_, true, true, nullptr);
                        first_logits = fb.back();
                    }
                } else {
                    const auto batch_logits = backend_->forward_batch(p0, chunk_toks_buf_, chunk_pos_buf_, {}, kv_, true, is_last, want_taps ? &tap_scratch_ : nullptr);
                    if (want_taps) {
                        drafter_->ctx_put(p0 + skip, chunk - skip, tap_scratch_.data() + size_t(skip) * size_t(kDrafterFeat));
                    }
                    if (is_last) first_logits = batch_logits.back();
                }
            }
        } else {
            for (int p = keep; p < int(req.prompt.size()); ++p) {
                const Token tok = req.prompt[size_t(p)];
                h = hash_mix(h, tok);
                write_token_kv(p, tok, h);
                cached_seq_.push_back(tok);
                cached_hashes_.push_back(h);
            }
        }
        if (b16_start < int(req.prompt.size())) {
            bookmarks_.wrote(b16_start, int(req.prompt.size()) - b16_start);
            bookmarks_.extend(req.prompt.begin() + b16_start, req.prompt.end());
        }

        const auto t_prefill = std::chrono::steady_clock::now();
        out.prompt_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();

        if (stream_out) {
            std::printf("P {\"requests\":[{\"id\":%lld,\"phase\":\"writing\",\"read\":%zu,\"prompt\":%zu}],\"util\":{\"cpu\":1.0}}\n",
                        static_cast<long long>(req.id), req.prompt.size(), req.prompt.size());
            std::fflush(stdout);
        }

        if (stream_out && is_cancelled(req.id, branch)) {
            const auto t_end = std::chrono::steady_clock::now();
            out.predicted_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
            return out;
        }

        const int room = req.max_new > 0 ? std::min(req.max_new, cfg_.ctx - int(req.prompt.size())) : (cfg_.ctx - int(req.prompt.size()));
        Tokens context = cached_seq_;
        CopyIndex ctx_index(context);
        CopyIndex src_index(req.opts.source);
        spec_.reset_stats();

        int script_done = 0;
        if (!cfg_.script_tokens.empty()) {
            const int max_n = int(std::min(cfg_.script_tokens.size(), req.prompt.size()));
            for (int n = max_n; n >= 1; --n) {
                bool match = true;
                for (int i = 0; i < n; ++i) {
                    if (req.prompt[req.prompt.size() - size_t(n) + size_t(i)] != cfg_.script_tokens[size_t(i)]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    script_done = n;
                    break;
                }
            }
        }
        if (!batched_gpu) {
            Token first_prev = context.size() >= 2 ? context[context.size() - 2] : 0;
            Token first_curr = context.back();
            first_logits = backend_->logits(h, first_prev, first_curr, script_done, cfg_.script_tokens);
        }
        Token anchor = have_first_anchor_fast
            ? first_anchor_fast
            : Sampler::sample(first_logits, sp, uint64_t(context.size()), context);

        out.tokens.push_back(anchor);
        if (stream_out) emit_words(req, branch, &anchor, 1);
        if (batched_gpu) {
            backend_->keep_point();
            if (cfg_.recurrent) {
                bookmarks_.marks.clear();
                bookmarks_.mark({bookmarks_.size(), 0});
            }
        }
        if (batched_gpu) put_mark();
        if (int(out.tokens.size()) >= room || is_stop(req.opts.stops, anchor) || is_cancelled(req.id, branch)) {
            const auto t_end = std::chrono::steady_clock::now();
            out.predicted_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
            out.predicted_n = int(out.tokens.size());
            return out;
        }

        const int script_offset = script_done + 1;
        const auto gpu_before = backend_->is_batched_gpu() ? backend_->gpu_stats() : ForgeHipStats{};
        const auto dr_before = drafter_ ? drafter_->stats() : ForgeDrafterStats{};
        const bool shares = cfg_.share && !seats_.empty() && batched_gpu && use_topk_fast && drafter_ && can_peer_taps && streams_bound_ && cfg_.spec && cfg_.use_queue_ahead && drafter_->pairs() && backend_->pairs();
        Writing me{req, branch, seat_, room, topk_want, stream_out, shares, sp, draws, context, ctx_index, src_index, out, h, anchor};
        name_writing(me.seat, &me);
        const struct Leaving {
            ForgeEngine& engine;
            int seat;
            ~Leaving() { engine.name_writing(seat, nullptr); }
        } leaving{*this, me.seat};
        double &sum_draft_ms = me.draft_ms, &sum_queue_ms = me.queue_ms, &sum_target_ms = me.target_ms, &sum_tap_ms = me.tap_ms, &sum_host_ms = me.host_ms;
        DrafterOut dr_out;
        const bool queue_short = !cfg_.recurrent && cfg_.vocab == 202048 && cfg_.rows == 16;
        int passes_here = 0;
        while (!me.done && int(out.tokens.size()) < room && !is_cancelled(req.id, branch)) {
            if (Writing* const with = partner(me)) {
                share(me, *with);
                passes_here = 0;
                if (me.done || with->done || with->alone || me.alone || !others_wait()) continue;
                {
                    std::lock_guard<std::mutex> lk(desk_mu_);
                    std::rotate(line_.begin(), line_.begin() + 1, line_.end());
                }
                turn_over(0);
                if (me.failed) std::rethrow_exception(me.failed);
                continue;
            }
            if (turn_due(passes_here++)) {
                turn_over(0);
                passes_here = 0;
                if (me.failed) std::rethrow_exception(me.failed);
                if (me.done) break;
            }
            const Token anchor = me.anchor;
            make_room(4);
            tell_noise();
            const int left = room - int(out.tokens.size());
            const int queue_rows = std::min(cfg_.rows, left);
            const int max_draft = queue_rows - 1;
            const int base_pos = int(context.size());
            draws.pos = base_pos;
            DraftProposal draft;
            bool did_queue_ahead = false;
            const auto t_d0 = std::chrono::steady_clock::now();
            if (cfg_.spec && max_draft >= 1) {
                DraftProposal copied;
                if (cfg_.use_copy) {
                    copied = spec_.propose_copy(ctx_index, req.opts.source.empty() ? nullptr : &src_index, max_draft, anchor);
                }
                if (drafter_) {
                    const bool try_qa = batched_gpu && use_topk_fast && cfg_.use_queue_ahead &&
                                        streams_bound_ && backend_->supports_queue_ahead() &&
                                        drafter_->supports_peer_runtime() && (queue_short || max_draft == cfg_.rows - 1);
                    if (try_qa && drafter_->submit_block(base_pos, anchor)) {
                        const auto t_q0 = std::chrono::steady_clock::now();
                        backend_->queue_ahead(base_pos, queue_rows, true, false, kv_, topk_want);
                        const auto t_q1 = std::chrono::steady_clock::now();
                        sum_queue_ms += std::chrono::duration<double, std::milli>(t_q1 - t_q0).count();
                        did_queue_ahead = true;
                        drafter_->collect_block(dr_out);
                        const auto t_d1 = std::chrono::steady_clock::now();
                        sum_draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count() -
                                        std::chrono::duration<double, std::milli>(t_q1 - t_q0).count();
                        const auto t_h0 = std::chrono::steady_clock::now();
                        draft = build_tree_proposal(*drafter_, dr_out, anchor, max_draft, cfg_.drafter_tau, draws);
                        sum_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();
                    } else {
                        if (drafter_->draft_block(base_pos, anchor, dr_out)) {
                            const auto t_d1 = std::chrono::steady_clock::now();
                            sum_draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                            const auto t_h0 = std::chrono::steady_clock::now();
                            draft = build_tree_proposal(*drafter_, dr_out, anchor, max_draft, cfg_.drafter_tau, draws);
                            sum_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();
                        }
                    }
                }
                draft = draft.joined(copied, max_draft);
                if (draft.tokens.empty() && !drafter_ && backend_->drafts()) {
                    Token words[16]{};
                    float sure[16]{};
                    const int n = backend_->propose(base_pos, anchor, std::min(max_draft, 16), words, sure);
                    const std::vector<double> chances(sure, sure + n);
                    if (n > 0) draft = DraftProposal::chain(Tokens(words, words + n), chances);
                    sum_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
                }
                if (!batched_gpu && draft.tokens.empty() && cfg_.script_tokens.empty()) {
                    const uint64_t h0 = hash_mix(h, anchor);
                    const Token p0 = context.back();
                    draft = DraftProposal::grow(
                        [&](const Tokens& path) {
                            Token prev = p0, curr = anchor;
                            uint64_t hp = h0;
                            for (Token t : path) {
                                prev = curr;
                                curr = t;
                                hp = hash_mix(hp, t);
                            }
                            return backend_->draft_next(hp, prev, curr, cfg_.script_tokens);
                        },
                        max_draft,
                        std::min(max_draft, 6));
                }
            }

            VerifyResult vr;
            bool step_direct = false;
            if (batched_gpu && use_topk_fast) {
                draft.check();
                const int real_rows = draft.rows();
                const int eval_rows = did_queue_ahead ? queue_rows : real_rows;
                step_direct = !did_queue_ahead && real_rows == 1 && (base_pos % forge::sched::kPage != 0);
                row_tokens_buf_.assign(size_t(eval_rows), 0);
                row_pos_buf_.assign(size_t(eval_rows), base_pos);
                parents_buf_.assign(size_t(std::max(0, eval_rows - 1)), 0);
                int depths_stack[64]{};
                row_tokens_buf_[0] = anchor;
                row_pos_buf_[0] = base_pos;
                if (real_rows <= 64) {
                    depths_stack[0] = 0;
                    for (int i = 0; i < int(draft.tokens.size()); ++i) {
                        const int d = depths_stack[draft.parents[size_t(i)]] + 1;
                        depths_stack[i + 1] = d;
                        row_tokens_buf_[size_t(i + 1)] = draft.tokens[size_t(i)];
                        row_pos_buf_[size_t(i + 1)] = base_pos + d;
                        parents_buf_[size_t(i)] = draft.parents[size_t(i)];
                    }
                } else {
                    const auto depths = draft.depths();
                    for (int i = 0; i < int(draft.tokens.size()); ++i) {
                        row_tokens_buf_[size_t(i + 1)] = draft.tokens[size_t(i)];
                        row_pos_buf_[size_t(i + 1)] = base_pos + depths[size_t(i + 1)];
                        parents_buf_[size_t(i)] = draft.parents[size_t(i)];
                    }
                }
                row_h_buf_.resize(size_t(real_rows));
                for (int r = 0; r < real_rows; ++r) {
                    const uint64_t ph = r == 0 ? h : row_h_buf_[size_t(draft.parents[size_t(r - 1)])];
                    row_h_buf_[size_t(r)] = hash_mix(ph, row_tokens_buf_[size_t(r)]);
                }
                const int64_t wrapped_before = kv_.wrapped_rollbacks();
                kv_.begin_draft(base_pos);
                for (int r = 0; r < real_rows; ++r) {
                    for (int l = 0; l < kv_.layers(); ++l) {
                        kv_.write_draft_row_meta(l, r, row_pos_buf_[size_t(r)], row_h_buf_[size_t(r)]);
                    }
                }
                const auto t_tgt0 = std::chrono::steady_clock::now();
                const ForgeHipTopKRow* tk = nullptr;
                try {
                    tk = backend_->forward_batch_topk(
                        base_pos, row_tokens_buf_, row_pos_buf_, parents_buf_, kv_,
                        step_direct, true, topk_want, did_queue_ahead, nullptr);
                } catch (...) {
                    kv_.rollback_draft();
                    throw;
                }
                const auto t_tgt1 = std::chrono::steady_clock::now();
                sum_target_ms += std::chrono::duration<double, std::milli>(t_tgt1 - t_tgt0).count();

                const auto t_v0 = std::chrono::steady_clock::now();
                bool any_ovf = !tk;
                if (tk) {
                    for (int r = 0; r < real_rows; ++r) {
                        if (tk[r].overflow || tk[r].count <= 0) {
                            any_ovf = true;
                            break;
                        }
                    }
                }
                if (any_ovf) {
                    const auto fb = backend_->forward_batch(base_pos, row_tokens_buf_, row_pos_buf_, parents_buf_, kv_, step_direct, true);
                    vr = forge::sched::verify(
                        draft,
                        [&](int row, int next_pos) -> Token {
                            return Sampler::sample(fb[size_t(row)], sp, uint64_t(next_pos));
                        },
                        base_pos, left, req.opts.stops);
                } else {
                    vr = forge::sched::verify(
                        draft,
                        [&](int row, int next_pos) -> Token {
                            return Sampler::sample_topk(tk[row].ids, tk[row].logits, tk[row].count, sp, uint64_t(next_pos));
                        },
                        base_pos, left, req.opts.stops);
                }
                const int drafted_n = int(draft.tokens.size());
                const int accepted_n = std::max(0, int(vr.path.size()) - 1);
                kv_.commit_draft(vr.path);
                spec_.record_external(real_rows, drafted_n, accepted_n, accepted_n < drafted_n, kv_.wrapped_rollbacks() - wrapped_before);
                sum_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
            } else {
                const int gen_base = int(out.tokens.size()) - 1 + script_offset;
                int depths_fb_stack[64]{};
                std::vector<int> depths_fb_vec;
                const int* depths_fb = depths_fb_stack;
                if (draft.rows() <= 64) {
                    depths_fb_stack[0] = 0;
                    for (int i = 0; i < int(draft.tokens.size()); ++i) {
                        depths_fb_stack[i + 1] = depths_fb_stack[draft.parents[size_t(i)]] + 1;
                    }
                } else {
                    depths_fb_vec = draft.depths();
                    depths_fb = depths_fb_vec.data();
                }
                const auto t_tgt0 = std::chrono::steady_clock::now();
                vr = spec_.step(
                    kv_,
                    context,
                    anchor,
                    draft,
                    sp,
                    left,
                    req.opts.stops,
                    [&](ModelKVCache& kv, const Tokens& row_tokens, const std::vector<int>& row_pos, const std::vector<int>& parents) {
                        const size_t nrows = row_tokens.size();
                        std::vector<uint64_t> row_h(nrows, 0);
                        for (size_t r = 0; r < nrows; ++r) {
                            const uint64_t ph = r == 0 ? h : row_h[size_t(parents[r - 1])];
                            row_h[r] = hash_mix(ph, row_tokens[r]);
                        }
                        if (batched_gpu) {
                            for (size_t r = 0; r < nrows; ++r) {
                                for (int l = 0; l < kv.layers(); ++l) {
                                    kv.write_draft_row_meta(l, int(r), row_pos[r], row_h[r]);
                                }
                            }
                            step_direct = (nrows == 1) && (base_pos % forge::sched::kPage != 0);
                            return backend_->forward_batch(base_pos, row_tokens, row_pos, parents, kv, step_direct, true);
                        }
                        std::vector<std::vector<float>> row_logits(nrows);
                        std::vector<float> kbuf, vbuf;
                        for (size_t r = 0; r < nrows; ++r) {
                            const Token prev = r == 0 ? context.back() : row_tokens[size_t(parents[r - 1])];
                            for (int l = 0; l < kv.layers(); ++l) {
                                backend_->fill_kv(l, row_pos[r], row_tokens[r], row_h[r], kbuf, vbuf);
                                kv.write_draft_row_f32(l, int(r), row_pos[r], row_h[r], kbuf.data(), vbuf.data());
                            }
                            const int sp_pos = gen_base + depths_fb[r];
                            row_logits[r] = backend_->logits(row_h[r], prev, row_tokens[r], sp_pos, cfg_.script_tokens);
                        }
                        return row_logits;
                    });
                sum_target_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tgt0).count();
            }

            const auto t_tap0 = std::chrono::steady_clock::now();
            if (batched_gpu && (did_queue_ahead || draft.rows() > 1 || !step_direct)) {
                target_pos_buf_.resize(vr.path.size());
                for (size_t i = 0; i < vr.path.size(); ++i) target_pos_buf_[i] = base_pos + int(i);
                backend_->sync_commit(vr.path, target_pos_buf_, kv_);
            }
            if (batched_gpu && drafter_ && !vr.path.empty()) {
                if (can_peer_taps) {
                    const uint32_t seq = ++tap_seq_;
                    backend_->push_taps(vr.path, peer_ctx_feats_, peer_tap_flag_, seq);
                    drafter_->ctx_put_peer(base_pos, int(vr.path.size()), seq, true);
                } else {
                    backend_->read_taps(vr.path, tap_scratch_);
                    drafter_->ctx_put(base_pos, int(vr.path.size()), tap_scratch_.data());
                }
            }
            sum_tap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tap0).count();

            const auto t_post0 = std::chrono::steady_clock::now();
            take_words(me, draft, vr);
            me.alone = false;
            sum_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_post0).count();
        }

        const auto t_end = std::chrono::steady_clock::now();
        out.predicted_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
        out.predicted_n = int(out.tokens.size());
        out.passes = spec_.stats().passes;
        out.drafted = spec_.stats().drafted;
        out.accepted = spec_.stats().accepted;
        out.rollbacks = spec_.stats().rollbacks;
        out.wrapped_rollbacks = spec_.stats().wrapped_rollbacks;
        if (out.passes > 0) {
            const double inv_p = 1.0 / double(out.passes);
            const auto gpu_after = backend_->is_batched_gpu() ? backend_->gpu_stats() : ForgeHipStats{};
            const auto dr_after = drafter_ ? drafter_->stats() : ForgeDrafterStats{};
            out.target_ms = sum_target_ms * inv_p;
            out.tap_ms = sum_tap_ms * inv_p;
            out.draft_ms = sum_draft_ms * inv_p;
            out.queue_ms = sum_queue_ms * inv_p;
            out.host_ms = sum_host_ms * inv_p;
            out.head_ms = (gpu_after.logits_ms - gpu_before.logits_ms) * inv_p;
            out.commit_ms = (gpu_after.commit_ms - gpu_before.commit_ms) * inv_p;
            out.embed_ms = (gpu_after.embed_ms - gpu_before.embed_ms) * inv_p;
            out.launch_ms = (gpu_after.launch_ms - gpu_before.launch_ms) * inv_p;
            out.ctx_ms = (dr_after.ctx_put_ms - dr_before.ctx_put_ms) * inv_p;
            if (batched_gpu) {
                std::fprintf(stderr,
                             "STAGE_MS passes=%lld ms_per_pass=%.2f target_ms=%.2f tap_ms=%.2f ctx_ms=%.2f draft_ms=%.2f head_ms=%.2f host_ms=%.2f queue_ms=%.2f commit_ms=%.2f embed_ms=%.2f launch_ms=%.2f dr_wait_ms=%.2f dr_host_ms=%.2f dr_pair_ms=%.2f\n",
                             static_cast<long long>(out.passes), out.predicted_ms * inv_p,
                             out.target_ms, out.tap_ms, out.ctx_ms, out.draft_ms, out.head_ms, out.host_ms,
                             out.queue_ms, out.commit_ms, out.embed_ms, out.launch_ms,
                             (dr_after.draft_wait_ms - dr_before.draft_wait_ms) * inv_p,
                             (dr_after.draft_host_ms - dr_before.draft_host_ms) * inv_p,
                             (dr_after.pair_ms - dr_before.pair_ms) * inv_p);
                std::fflush(stderr);
            }
        }
        return out;
    }

    static bool past_help(const std::string& what) {
        for (const char* sign : {FORGE_HIP_STUCK, "hipErrorLaunchFailure", "hipErrorLaunchTimeOut", "hipErrorIllegalAddress", "hipErrorContextIsDestroyed", "hipErrorECCNotCorrectable", "hipErrorUnknown"})
            if (what.find(sign) != std::string::npos) return true;
        return false;
    }
    static void engine_error(int64_t id, const char* what) {
        std::printf("E@%lld {\"error\":\"engine\",\"message\":\"%s\"}\n", static_cast<long long>(id), what);
        std::fflush(stdout);
        if (!past_help(what)) return;
        std::fprintf(stderr, "forge ends itself, code %d, for a clean start: %s\n", kPastHelp, what);
        std::fflush(stderr);
        TerminateProcess(GetCurrentProcess(), UINT(kPastHelp));
    }

    void run_request(const GenRequest& req) {
        if (!req.refused.empty()) {
            std::printf("E@%lld {\"error\":\"request\",\"message\":\"%s\"}\n", static_cast<long long>(req.id), req.refused.c_str());
            std::fflush(stdout);
            return;
        }
        try {
            look(req, true);
            const int branches = std::max(1, req.opts.branches);
            for (int b = 0; b < branches; ++b) {
                const RunResult res = is_cancelled(req.id, b) ? RunResult{} : generate_internal(req, true, b);
                if (branches > 1) {
                    std::printf("E@%lld.%d ", static_cast<long long>(req.id), b);
                } else {
                    std::printf("E@%lld ", static_cast<long long>(req.id));
                }
                std::printf(
                    "{\"cached_n\":%d,\"prompt_ms\":%.3f,\"predicted_n\":%d,\"predicted_ms\":%.3f,\"passes\":%lld,\"drafted\":%lld,\"accepted\":%lld,\"rollbacks\":%lld,\"wrapped_rollbacks\":%lld,\"kv_bytes\":%zu,\"target_ms\":%.3f,\"tap_ms\":%.3f,\"ctx_ms\":%.3f,\"draft_ms\":%.3f,\"head_ms\":%.3f,\"host_ms\":%.3f,\"queue_ms\":%.3f,\"commit_ms\":%.3f,\"embed_ms\":%.3f,\"launch_ms\":%.3f,\"prefill_tokens\":%d,\"prefill_chunks\":%d,\"prefill_yielded\":%s,\"prefill_ms\":%.3f,\"prefill_tok_s\":%.2f}\n",
                    res.cached_n,
                    res.prompt_ms,
                    res.predicted_n,
                    res.predicted_ms,
                    static_cast<long long>(res.passes),
                    static_cast<long long>(res.drafted),
                    static_cast<long long>(res.accepted),
                    static_cast<long long>(res.rollbacks),
                    static_cast<long long>(res.wrapped_rollbacks),
                    kv_.total_bytes(),
                    res.target_ms,
                    res.tap_ms,
                    res.ctx_ms,
                    res.draft_ms,
                    res.head_ms,
                    res.host_ms,
                    res.queue_ms,
                    res.commit_ms,
                    res.embed_ms,
                    res.launch_ms,
                    res.prefill_tokens,
                    res.prefill_chunks,
                    res.prefill_yielded ? "true" : "false",
                    res.prefill_ms,
                    res.prefill_ms > 0.0 ? (double(res.prefill_tokens) / (res.prefill_ms * 1e-3)) : 0.0);
                std::fflush(stdout);
            }
        } catch (const UnreadPicture& e) {
            std::printf("E@%lld {\"error\":\"request\",\"message\":\"%s\"}\n", static_cast<long long>(req.id), e.what());
            std::fflush(stdout);
        } catch (const std::out_of_range& e) {
            std::printf("E@%lld {\"error\":\"context\",\"message\":\"%s\"}\n", static_cast<long long>(req.id), e.what());
            std::fflush(stdout);
        } catch (const std::exception& e) {
            engine_error(req.id, e.what());
            if (cfg_.recurrent) reset_or_trim_to(0);
        }
        look(req, false);
    }
};

}

static std::vector<forge::EarlyRange> packs_first(const forge::exec::EngineConfig& cfg) {
    if (std::filesystem::exists(cfg.model_dir + "/pack-gptq/native_experts.txt")) return {};
    const std::filesystem::path beside = std::filesystem::path(cfg.hub_pack).parent_path();
    std::vector<forge::EarlyRange> all{{cfg.hub_pack, forge::Priority::Small}, {cfg.twin_pack, forge::Priority::Small}, {cfg.model_dir + "/embed.bin", forge::Priority::Small}};
    for (const char* name : {"embed.bin", "light_mtp.pack", "mtp_a.bin", "mtp_b.bin"}) all.push_back({beside / name, forge::Priority::Bulk});
    return all;
}

int main(int argc, char** argv) {
    forge::exec::EngineConfig cfg;
    bool self_test = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--ctx") cfg.ctx = std::stoi(next());
        else if (arg == "--rows") {
            cfg.rows = std::stoi(next());
            cfg.rows_set = true;
        } else if (arg == "--window") cfg.window = std::stoi(next());
        else if (arg == "--ring") cfg.ring = std::stoi(next());
        else if (arg == "--slack") cfg.slack = std::stoi(next());
        else if (arg == "--layers") {
            cfg.layers = std::stoi(next());
            cfg.layers_set = true;
        } else if (arg == "--kv-heads") {
            cfg.kv_heads = std::stoi(next());
            cfg.kv_heads_set = true;
        } else if (arg == "--head-dim") {
            cfg.head_dim = std::stoi(next());
            cfg.head_dim_set = true;
        } else if (arg == "--vocab") {
            cfg.vocab = std::stoi(next());
            cfg.vocab_set = true;
        } else if (arg == "--backend") cfg.backend = next();
        else if (arg == "--hub-pack") cfg.hub_pack = next();
        else if (arg == "--twin-pack") cfg.twin_pack = next();
        else if (arg == "--model-dir") cfg.model_dir = next();
        else if (arg == "--hip-dll") cfg.hip_dll = next();
        else if (arg == "--fp32-wire") cfg.fp16_wire = false;
        else if (arg == "--bus-hub") cfg.bus_hub = std::stoi(next());
        else if (arg == "--bus-twin") cfg.bus_twin = std::stoi(next());
        else if (arg == "--drafter") cfg.use_drafter = true;
        else if (arg == "--drafter-dir") cfg.drafter_dir = next();
        else if (arg == "--drafter-dll") cfg.drafter_dll = next();
        else if (arg == "--drafter-vocab-order") cfg.drafter_vocab_order = next();
        else if (arg == "--drafter-bus") cfg.drafter_bus = std::stoi(next());
        else if (arg == "--drafter-head-n") cfg.drafter_head_n = std::stoi(next());
        else if (arg == "--drafter-xcap") cfg.drafter_xcap = std::stoi(next());
        else if (arg == "--drafter-help-bus") cfg.drafter_help_bus = std::stoi(next());
        else if (arg == "--drafter-fs") cfg.drafter_fs = std::stoi(next());
        else if (arg == "--drafter-hs") cfg.drafter_hs = std::stoi(next());
        else if (arg == "--drafter-tau") cfg.drafter_tau = std::stod(next());
        else if (arg == "--drafter-own-draws") cfg.drafter_shares = false;
        else if (arg == "--drafter-kv32") cfg.drafter_kv_fp16 = false;
        else if (arg == "--no-topk") cfg.use_topk = false;
        else if (arg == "--no-queue-ahead") cfg.use_queue_ahead = false;
        else if (arg == "--no-peer-taps") cfg.use_peer_taps = false;
        else if (arg == "--prefill-max-chunks") cfg.prefill_max_chunks = std::stoi(next());
        else if (arg == "--shared-chunks") cfg.shared_chunks = std::stoi(next());
        else if (arg == "--slots") cfg.slots = std::max(1, std::stoi(next()));
        else if (arg == "--chats") cfg.chats = std::max(1, std::stoi(next()));
        else if (arg == "--openings") cfg.openings = next();
        else if (arg == "--openings-gb") cfg.openings_gb = std::max(1, std::stoi(next()));
        else if (arg == "--openings-after") cfg.openings_after = std::max(0, std::stoi(next()));
        else if (arg == "--chat-tokens") cfg.chat_tokens = std::max(0, std::stoi(next()));
        else if (arg == "--marks") cfg.marks = std::max(0, std::stoi(next()));
        else if (arg == "--write-run") cfg.write_run = std::stoi(next());
        else if (arg == "--pair-run") cfg.pair_run = std::stoi(next());
        else if (arg == "--no-share") cfg.share = false;
        else if (arg == "--read-run") cfg.read_run = std::stoi(next());
        else if (arg == "--no-reader") cfg.use_reader = false;
        else if (arg == "--reader-least") cfg.reader_least = std::stoi(next());
        else if (arg == "--no-copy") cfg.use_copy = false;
        else if (arg == "--no-spec") cfg.spec = false;
        else if (arg == "--fail-after") cfg.fail_after = std::stoi(next());
        else if (arg == "--fail-mark") cfg.fail_mark = next();
        else if (arg == "--script") {
            std::string s = next();
            for (char& ch : s) {
                if (ch == ',') ch = ' ';
            }
            std::istringstream iss(s);
            for (int t; iss >> t;) cfg.script_tokens.push_back(t);
        } else if (arg == "--self-test") {
            self_test = true;
        } else {
            std::fprintf(stderr, "unknown flag: %s\n", arg.c_str());
            return 2;
        }
    }
    try {
        std::optional<forge::EarlyPrefetcher> early;
        if (cfg.backend == "hip") early.emplace(packs_first(cfg));
        forge::exec::ForgeEngine engine(cfg);
        early.reset();
        if (self_test) return engine.run_self_test();
        engine.emit_ready();
        engine.run_stdio_loop();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "forge_engine error: %s\n", e.what());
        return 2;
    }
}
