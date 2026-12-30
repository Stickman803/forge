#pragma once
#include "../forge_paths.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

#include "../mem/tensor_file.hpp"
#include "../sched/kv_cache.hpp"
#include "../sched/scheduler.hpp"
#include "forge_engine_hip_abi.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <fcntl.h>
#include <io.h>

namespace forge::exec {

inline constexpr int kDrafterHidden = 6656;
inline constexpr int kDrafterTaps = 5;
inline constexpr int kDrafterFeat = kDrafterTaps * kDrafterHidden;
inline constexpr int kDrafterBlock = 16;
inline constexpr int kDrafterTopK = 16;
inline constexpr int kDrafterSel = 256;
inline constexpr int kDrafterWindow = 2048;
inline constexpr int kDrafterVocab = 202048;
inline constexpr int kDrafterLayers = 5;
inline constexpr int kDrafterMaskId = 201818;
inline constexpr int kDrafterTapLayers[kDrafterTaps] = {1, 13, 25, 37, 49};

using BufferedSafetensors = TensorFile;

class WindowTracker {
  public:
    explicit WindowTracker(int window = kDrafterWindow) : win_(window) {
        if (win_ < 1) throw std::invalid_argument("drafter window must be positive");
    }

    int window() const { return win_; }
    int dend() const { return dend_; }
    int jmin() const { return jmin_; }

    void reset() {
        dend_ = 0;
        jmin_ = 0;
    }

    void record_put(int pos0, int count) {
        if (count <= 0) return;
        if (pos0 < 0) throw std::invalid_argument("negative drafter ctx position");
        if (pos0 > dend_) jmin_ = std::max(jmin_, pos0);
        dend_ = pos0 + count;
        jmin_ = std::max(jmin_, dend_ - win_);
    }

    void rewind(int cp) {
        if (cp <= 0) {
            reset();
            return;
        }
        if (cp < dend_) {
            jmin_ = std::min(cp, std::max(jmin_, dend_ - win_));
            dend_ = cp;
        }
    }

    int slot_for(int pos) const {
        const int r = pos % win_;
        return r < 0 ? r + win_ : r;
    }

    bool is_visible(int anchor, int b, int slot) const {
        if (slot < 0 || slot >= win_ || anchor <= 0) return false;
        const int back = ((anchor - 1 - slot) % win_ + win_) % win_;
        const int j = anchor - 1 - back;
        return j >= jmin_ && (anchor + b - j) < win_;
    }

    int logical_pos_in_slot(int anchor, int slot) const {
        const int back = ((anchor - 1 - slot) % win_ + win_) % win_;
        return anchor - 1 - back;
    }

  private:
    int win_ = kDrafterWindow;
    int dend_ = 0;
    int jmin_ = 0;
};

struct DrafterOut {
    int top_k = kDrafterTopK;
    int cand[kDrafterBlock][kDrafterTopK]{};
    float unary[kDrafterBlock][kDrafterTopK]{};
    float score[kDrafterBlock][kDrafterTopK]{};
    float hp[kDrafterBlock][kDrafterSel]{};
    int path[kDrafterBlock]{};
    int pick[kDrafterBlock]{};
};

struct DrafterConfig {
    std::string drafter_dir = forge::model_path("muse-glimmer-1.5/int4-assistant");
    std::string model_dir = forge::model_path("muse-glimmer-1.5/int4");
    std::string vocab_order_file = forge::model_path("muse-glimmer-1.5/vocab_order.bin");
    std::string dll_path;
    int head_n = 0;
    int xcap = 2048;
    int bus = 6;
    int help_bus = -1;
    int fs = 9984;
    int hs = 24576;
    bool kv_fp16 = true;
    bool use_i8_kp = true;
    int mask_id = kDrafterMaskId;
    float rope_theta = 500000.0f;
    int tree_nodes = 15;
    double tree_tau = 1.5;
};

class NeuralDrafter {
  public:
    virtual ~NeuralDrafter() = default;
    virtual const char* name() const = 0;
    virtual int window_size() const { return kDrafterWindow; }
    virtual int context_end() const = 0;
    virtual int window_min() const = 0;
    virtual void reset() = 0;
    virtual void rewind(int new_len) = 0;
    virtual void ctx_put(int pos0, int count, const float* taps) = 0;
    virtual bool supports_peer_runtime() const { return false; }
    virtual bool has_helper() const { return false; }
    virtual void bind_runtime(void*, void*, int, float**, uint32_t**) {}
    virtual void ctx_put_peer(int, int, uint32_t, bool) {
        throw std::logic_error("ctx_put_peer not supported by this drafter");
    }
    virtual void note_ctx_put(int, int) {}
    virtual bool draft_block(int anchor_pos, int anchor_tok, DrafterOut& out) = 0;
    virtual bool submit_block(int anchor_pos, int anchor_tok) {
        (void)anchor_pos;
        (void)anchor_tok;
        return false;
    }
    virtual bool collect_block(DrafterOut& out) {
        (void)out;
        return false;
    }
    virtual bool chats(int) { return false; }
    virtual void sit(int) {}
    virtual bool pairs() const { return false; }
    virtual void sit_two(int, int) {}
    virtual void submit_two(int, int, int, int) {}
    virtual void collect_two(DrafterOut&, DrafterOut&) {}
    virtual void ctx_put_two(int, int, int, int) {}
    virtual bool marks() const { return false; }
    virtual void mark(int) {}
    virtual void back(int) {}
    virtual bool shelves() const { return false; }
    virtual void shelve(bool, int, const std::string&, int) {}
    virtual ForgeDrafterStats stats() const { return {}; }
    virtual void pair_scores(int pred_tok, const int* cand, const float* hp, float* out_pair) const = 0;
    virtual void on_tokens_seen(const int* toks, int count) {
        (void)toks;
        (void)count;
    }
};

struct SharedDraw {
    bool on = false;
    uint64_t seed = 0;
    int pos = 0;
    double inv_t = 1.0;
    double trust = 0.72;
    double luck = 0.52;
};

inline forge::sched::DraftProposal build_tree_proposal(
    const NeuralDrafter& drafter,
    const DrafterOut& out,
    int anchor_tok,
    int max_draft,
    double tau = 1.5,
    const SharedDraw& draw = {}) {
    const int want = std::clamp(max_draft, 0, kDrafterBlock - 1);
    if (want <= 0) return {};
    const int k = std::clamp(out.top_k, 1, kDrafterTopK);
    const double scale = draw.on ? draw.trust * draw.inv_t : 1.0 / (tau > 1e-6 ? tau : 1.0);

    struct TreeNode {
        int tok = 0;
        int parent = -1;
        int depth = 0;
        double lp = 0.0;
        double reach = 1.0;
        int ord[kDrafterTopK]{};
        double lq[kDrafterTopK]{};
        bool expanded = false;
    };
    TreeNode tn[kDrafterBlock]{};
    tn[0].tok = anchor_tok;
    tn[0].parent = -1;
    tn[0].depth = 0;
    tn[0].lp = 0.0;
    tn[0].reach = 1.0;
    int nn = 1;

    auto expand = [&](int nd) {
        TreeNode& t = tn[nd];
        if (t.expanded) return;
        t.expanded = true;
        const int b = t.depth + 1;
        if (b >= kDrafterBlock) return;
        float pr[kDrafterTopK]{};
        drafter.pair_scores(t.tok, out.cand[b], out.hp[b], pr);
        double s[kDrafterTopK]{};
        double m = -1e300;
        for (int i = 0; i < k; ++i) {
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (out.cand[b][j] == out.cand[b][i]) {
                    dup = true;
                    break;
                }
            }
            if (!dup && out.unary[b][i] > -1e29f && std::isfinite(out.unary[b][i]) && std::isfinite(pr[i])) {
                s[i] = (double(out.unary[b][i]) + double(pr[i])) * scale;
                if (draw.on) s[i] += draw.luck * double(forge::sched::gumbel(draw.seed, uint32_t(draw.pos + b), uint32_t(out.cand[b][i])));
                m = std::max(m, s[i]);
            } else {
                s[i] = -1e300;
            }
            t.ord[i] = i;
            t.lq[i] = -1e300;
        }
        double z = 0.0;
        for (int i = 0; i < k; ++i) {
            if (s[i] > -1e299) z += std::exp(s[i] - m);
        }
        if (z > 0.0 && std::isfinite(z)) {
            const double logz = m + std::log(z);
            for (int i = 0; i < k; ++i) {
                if (s[i] > -1e299) t.lq[i] = s[i] - logz;
            }
        }
        std::sort(t.ord, t.ord + k, [&](int a, int c) {
            return t.lq[a] != t.lq[c] ? t.lq[a] > t.lq[c] : a < c;
        });
    };

    struct HeapEntry {
        double lp;
        int nd;
        int rank;
        bool operator<(const HeapEntry& r) const {
            return lp != r.lp ? lp < r.lp : std::tie(nd, rank) > std::tie(r.nd, r.rank);
        }
    };
    constexpr size_t kMaxHeap = static_cast<size_t>(kDrafterBlock) * 2u + 4u;
    HeapEntry hq[kMaxHeap]{};
    size_t hq_n = 0;
    auto push = [&](int nd, int rank) {
        if (tn[nd].depth + 1 >= kDrafterBlock || rank >= k || hq_n >= kMaxHeap) return;
        expand(nd);
        const double lq = tn[nd].lq[tn[nd].ord[rank]];
        if (lq > -1e299) {
            hq[hq_n++] = {tn[nd].lp + lq, nd, rank};
            std::push_heap(hq, hq + hq_n);
        }
    };

    push(0, 0);
    while (hq_n > 0 && nn - 1 < want) {
        std::pop_heap(hq, hq + hq_n);
        const HeapEntry e = hq[--hq_n];
        TreeNode& t = tn[nn];
        t.parent = e.nd;
        t.depth = tn[e.nd].depth + 1;
        t.tok = out.cand[t.depth][tn[e.nd].ord[e.rank]];
        t.lp = e.lp;
        const double q = std::min(1.0, std::max(0.0, std::exp(tn[e.nd].lq[tn[e.nd].ord[e.rank]])));
        t.reach = std::min(tn[e.nd].reach, tn[e.nd].reach * q);
        t.expanded = false;
        ++nn;
        push(e.nd, e.rank + 1);
        push(nn - 1, 0);
    }

    forge::sched::DraftProposal d;
    d.source = forge::sched::Source::model;
    d.tokens.reserve(size_t(nn - 1));
    d.parents.reserve(size_t(nn - 1));
    d.reach.reserve(size_t(nn - 1));
    for (int r = 1; r < nn; ++r) {
        d.tokens.push_back(tn[r].tok);
        d.parents.push_back(tn[r].parent);
        d.reach.push_back(tn[r].reach);
    }
    d.check();
    return d;
}

inline forge::sched::DraftProposal propose_neural_tree(
    NeuralDrafter& drafter,
    int anchor_pos,
    int anchor_tok,
    int max_draft,
    double tau = 1.5) {
    if (max_draft < 1) return {};
    DrafterOut out;
    if (!drafter.draft_block(anchor_pos, anchor_tok, out)) return {};
    return build_tree_proposal(drafter, out, anchor_tok, max_draft, tau);
}

class HipDrafterClient final : public NeuralDrafter {
  public:
    explicit HipDrafterClient(const DrafterConfig& cfg, ForgeEmbedRawFn embed_fn = nullptr, void* embed_ctx = nullptr)
        : cfg_(cfg) {
        const std::string safetensors = cfg_.drafter_dir + "/model.safetensors";
        if (_access(safetensors.c_str(), 0) != 0) {
            throw std::runtime_error("HIP drafter missing weights: " + safetensors);
        }
        if (!embed_fn) {
            const std::string shard = cfg_.model_dir + "/model-00001-of-00004.safetensors";
            if (_access(shard.c_str(), 0) != 0) {
                throw std::runtime_error("HIP drafter missing target shard: " + shard);
            }
        }
        const std::string dll = resolve_dll_path(cfg_.dll_path);
        if (dll.empty()) {
            throw std::runtime_error("HIP drafter DLL forge_hip_drafter.dll not found; build with build_hip_bridge.bat");
        }
        load_library(dll);

        ForgeHipDrafterConfig c{};
        c.drafter_dir = cfg_.drafter_dir.c_str();
        c.model_dir = cfg_.model_dir.c_str();
        c.vocab_order_file = cfg_.vocab_order_file.c_str();
        c.head_n = cfg_.head_n;
        c.xcap = cfg_.xcap;
        c.bus = cfg_.bus;
        c.kv_fp16 = cfg_.kv_fp16 ? 1 : 0;
        c.use_i8_kp = cfg_.use_i8_kp ? 1 : 0;
        c.mask_id = cfg_.mask_id;
        c.rope_theta = cfg_.rope_theta;
        c.embed_fn = embed_fn;
        c.embed_ctx = embed_ctx;
        c.help_bus = cfg_.help_bus;
        c.fs = cfg_.fs;
        c.hs = cfg_.hs;

        char err[512] = {};
        if (fn_create_(&c, &handle_, err, sizeof(err)) != 0 || !handle_) {
            unload();
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_create failed");
        }
        fn_info_(handle_, &info_);
    }

    HipDrafterClient(const HipDrafterClient&) = delete;
    HipDrafterClient& operator=(const HipDrafterClient&) = delete;
    ~HipDrafterClient() override { unload(); }

    const char* name() const override { return "glimmer-dflash2-hip"; }
    int window_size() const override { return info_.window > 0 ? info_.window : kDrafterWindow; }
    int context_end() const override { return win_.dend(); }
    int window_min() const override { return win_.jmin(); }
    const ForgeDrafterInfo& info() const { return info_; }

    void reset() override {
        char err[512] = {};
        if (fn_reset_(handle_, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_reset failed");
        }
        win_.reset();
    }

    void rewind(int new_len) override {
        char err[512] = {};
        if (fn_rewind_(handle_, new_len, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_rewind failed");
        }
        win_.rewind(new_len);
    }

    void ctx_put(int pos0, int count, const float* taps) override {
        if (count <= 0) return;
        for (int off = 0; off < count; off += kDrafterBlock) {
            const int n = std::min(kDrafterBlock, count - off);
            char err[512] = {};
            if (fn_ctx_put_(handle_, pos0 + off, n, taps + size_t(off) * size_t(kDrafterFeat), err, sizeof(err)) != 0) {
                throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_ctx_put failed");
            }
            win_.record_put(pos0 + off, n);
        }
    }

    bool supports_peer_runtime() const override {
        return fn_bind_ && fn_ctx_put_peer_ && fn_submit_ && fn_collect_;
    }

    bool has_helper() const override { return has_helper_; }

    void bind_runtime(void* drafter_stream, void* helper_stream, int direct_p2p,
                      float** out_ctx_feats, uint32_t** out_tap_flag_dev) override {
        if (!fn_bind_) return;
        char err[512] = {};
        uint32_t has_h = 0;
        if (fn_bind_(handle_, drafter_stream, helper_stream, direct_p2p, out_ctx_feats, out_tap_flag_dev, &has_h, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_bind_runtime failed");
        }
        has_helper_ = (has_h != 0);
    }

    void ctx_put_peer(int pos0, int count, uint32_t seq, bool nosync) override {
        if (count <= 0) return;
        char err[512] = {};
        if (fn_ctx_put_peer_(handle_, pos0, count, seq, nosync ? 1 : 0, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_ctx_put_peer failed");
        }
        win_.record_put(pos0, count);
    }

    void note_ctx_put(int pos0, int count) override {
        if (count > 0) win_.record_put(pos0, count);
    }

    bool submit_block(int anchor_pos, int anchor_tok) override {
        if (!fn_submit_) return false;
        char err[512] = {};
        if (fn_submit_(handle_, anchor_pos, anchor_tok, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_submit failed");
        }
        return true;
    }

    bool collect_block(DrafterOut& out) override {
        if (!fn_collect_) return false;
        ForgeHipDraftOut raw{};
        char err[512] = {};
        if (fn_collect_(handle_, &raw, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_collect failed");
        }
        out.top_k = raw.top_k;
        std::memcpy(out.cand, raw.cand, sizeof(out.cand));
        std::memcpy(out.unary, raw.unary, sizeof(out.unary));
        std::memcpy(out.score, raw.score, sizeof(out.score));
        std::memcpy(out.hp, raw.hp, sizeof(out.hp));
        std::memcpy(out.path, raw.path, sizeof(out.path));
        std::memcpy(out.pick, raw.pick, sizeof(out.pick));
        return true;
    }

    bool chats(int count) override {
        if (!fn_chats_ || !fn_sit_) return false;
        char err[512] = {};
        if (fn_chats_(handle_, count, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_chats failed");
        away_.assign(size_t(count), WindowTracker{kDrafterWindow});
        return true;
    }
    bool marks() const override { return fn_mark_ && fn_back_; }
    void mark(int place) override {
        char err[512] = {};
        if (fn_mark_(handle_, place, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_mark failed");
        if (int(marked_.size()) <= place) marked_.resize(size_t(place) + 1, WindowTracker{kDrafterWindow});
        marked_[size_t(place)] = win_;
    }
    void back(int place) override {
        char err[512] = {};
        if (fn_back_(handle_, place, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_back failed");
        win_ = marked_.at(size_t(place));
    }
    bool shelves() const override { return fn_shelve_ != nullptr && marks(); }
    void shelve(bool out, int place, const std::string& path, int end) override {
        char err[512] = {};
        if (fn_shelve_(handle_, out, place, path.c_str(), err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_shelve failed");
        if (out) return;
        if (int(marked_.size()) <= place) marked_.resize(size_t(place) + 1, WindowTracker{kDrafterWindow});
        win_ = WindowTracker{kDrafterWindow};
        win_.record_put(std::max(0, end - kDrafterWindow), std::min(end, kDrafterWindow));
        marked_[size_t(place)] = win_;
    }
    void sit(int chat) override {
        char err[512] = {};
        if (fn_sit_(handle_, chat, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_sit failed");
        move_to(chat);
    }
    bool pairs() const override { return fn_sit_two_ && fn_submit_two_ && fn_ctx_put_two_ && fn_collect_; }
    void sit_two(int one, int two) override {
        char err[512] = {};
        if (fn_sit_two_(handle_, one, two, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_sit_two failed");
        move_to(one);
        chat_two_ = two;
    }
    void submit_two(int anchor_pos, int anchor_tok, int other_pos, int other_tok) override {
        char err[512] = {};
        if (fn_submit_two_(handle_, anchor_pos, anchor_tok, other_pos, other_tok, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_submit_two failed");
    }
    void collect_two(DrafterOut& one, DrafterOut& two) override {
        ForgeHipDraftOut raw{};
        char err[512] = {};
        if (fn_collect_(handle_, &raw, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_collect failed");
        part_of(raw, 0, FORGE_HIP_CUT, one);
        part_of(raw, FORGE_HIP_CUT, kDrafterBlock - FORGE_HIP_CUT, two);
    }
    void ctx_put_two(int pos0, int count, int other_pos0, int other_count) override {
        char err[512] = {};
        if (fn_ctx_put_two_(handle_, pos0, count, other_pos0, other_count, err, sizeof(err)) != 0) throw std::runtime_error(err[0] ? err : "forge_drafter_ctx_put_two failed");
        win_.record_put(pos0, count);
        away_[size_t(chat_two_)].record_put(other_pos0, other_count);
    }

    ForgeDrafterStats stats() const override {
        ForgeDrafterStats s{};
        if (fn_stats_) fn_stats_(handle_, &s);
        return s;
    }

    bool draft_block(int anchor_pos, int anchor_tok, DrafterOut& out) override {
        ForgeHipDraftOut raw{};
        char err[512] = {};
        if (fn_draft_(handle_, anchor_pos, anchor_tok, &raw, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_draft failed");
        }
        out.top_k = raw.top_k;
        std::memcpy(out.cand, raw.cand, sizeof(out.cand));
        std::memcpy(out.unary, raw.unary, sizeof(out.unary));
        std::memcpy(out.score, raw.score, sizeof(out.score));
        std::memcpy(out.hp, raw.hp, sizeof(out.hp));
        std::memcpy(out.path, raw.path, sizeof(out.path));
        std::memcpy(out.pick, raw.pick, sizeof(out.pick));
        return true;
    }

    void pair_scores(int pred_tok, const int* cand, const float* hp, float* out_pair) const override {
        char err[512] = {};
        if (fn_pair_(handle_, pred_tok, cand, hp, out_pair, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_pair failed");
        }
    }

    void on_tokens_seen(const int* toks, int count) override {
        if (count <= 0 || info_.head_n <= 0) return;
        char err[512] = {};
        if (fn_head_add_(handle_, toks, count, err, sizeof(err)) != 0) {
            throw std::runtime_error(err[0] ? std::string(err) : "forge_drafter_head_add failed");
        }
    }

  private:
    DrafterConfig cfg_;
    WindowTracker win_{kDrafterWindow};
    std::vector<WindowTracker> away_;
    int chat_ = 0, chat_two_ = 0;
    void move_to(int chat) {
        away_[size_t(chat_)] = win_;
        win_ = away_[size_t(chat)];
        chat_ = chat;
    }
    static void part_of(const ForgeHipDraftOut& raw, int from, int rows, DrafterOut& to) {
        to.top_k = raw.top_k;
        for (auto& row : to.unary) std::fill(std::begin(row), std::end(row), -1e30f);
        const size_t n = size_t(rows);
        std::memcpy(to.cand, raw.cand + from, n * sizeof(to.cand[0]));
        std::memcpy(to.unary, raw.unary + from, n * sizeof(to.unary[0]));
        std::memcpy(to.score, raw.score + from, n * sizeof(to.score[0]));
        std::memcpy(to.hp, raw.hp + from, n * sizeof(to.hp[0]));
        std::memcpy(to.path, raw.path + from, n * sizeof(to.path[0]));
        std::memcpy(to.pick, raw.pick + from, n * sizeof(to.pick[0]));
    }
    std::vector<WindowTracker> marked_;
    ForgeDrafterShelveFn fn_shelve_ = nullptr;
    ForgeHipTwoNumbersFn fn_sit_two_ = nullptr;
    ForgeDrafterFourNumbersFn fn_submit_two_ = nullptr, fn_ctx_put_two_ = nullptr;
    ForgeHipNumberFn fn_chats_ = nullptr, fn_sit_ = nullptr, fn_mark_ = nullptr, fn_back_ = nullptr;
    void* handle_ = nullptr;
    ForgeDrafterInfo info_{};
#ifdef _WIN32
    HMODULE mod_ = nullptr;
    HMODULE hip_mod_ = nullptr;
    std::vector<DLL_DIRECTORY_COOKIE> dll_dirs_;
#endif
    ForgeDrafterCreateFn fn_create_ = nullptr;
    ForgeDrafterDestroyFn fn_destroy_ = nullptr;
    ForgeDrafterResetFn fn_reset_ = nullptr;
    ForgeDrafterRewindFn fn_rewind_ = nullptr;
    ForgeDrafterBindRuntimeFn fn_bind_ = nullptr;
    ForgeDrafterCtxPutFn fn_ctx_put_ = nullptr;
    ForgeDrafterCtxPutPeerFn fn_ctx_put_peer_ = nullptr;
    ForgeDrafterDraftFn fn_draft_ = nullptr;
    ForgeDrafterSubmitFn fn_submit_ = nullptr;
    ForgeDrafterCollectFn fn_collect_ = nullptr;
    ForgeDrafterPairFn fn_pair_ = nullptr;
    ForgeDrafterHeadAddFn fn_head_add_ = nullptr;
    ForgeDrafterInfoFn fn_info_ = nullptr;
    ForgeDrafterStatsFn fn_stats_ = nullptr;
    bool has_helper_ = false;

    static std::string resolve_dll_path(const std::string& explicit_path) {
        if (!explicit_path.empty()) {
            return _access(explicit_path.c_str(), 0) == 0 ? explicit_path : "";
        }
#ifdef _WIN32
        char exe_buf[MAX_PATH] = {};
        const DWORD n = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            const std::filesystem::path beside = std::filesystem::path(exe_buf).parent_path() / "forge_hip_drafter.dll";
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
        auto sym = [this](const char* name, auto& fn) {
            FARPROC p = GetProcAddress(mod_, name);
            static_assert(sizeof(fn) == sizeof(p));
            std::memcpy(&fn, &p, sizeof(fn));
        };
        sym("forge_drafter_create", fn_create_);
        sym("forge_drafter_destroy", fn_destroy_);
        sym("forge_drafter_reset", fn_reset_);
        sym("forge_drafter_rewind", fn_rewind_);
        sym("forge_drafter_bind_runtime", fn_bind_);
        sym("forge_drafter_ctx_put", fn_ctx_put_);
        sym("forge_drafter_ctx_put_peer", fn_ctx_put_peer_);
        sym("forge_drafter_draft", fn_draft_);
        sym("forge_drafter_submit", fn_submit_);
        sym("forge_drafter_collect", fn_collect_);
        sym("forge_drafter_pair", fn_pair_);
        sym("forge_drafter_head_add", fn_head_add_);
        sym("forge_drafter_info", fn_info_);
        sym("forge_drafter_stats", fn_stats_);
        sym("forge_drafter_chats", fn_chats_);
        sym("forge_drafter_sit", fn_sit_);
        sym("forge_drafter_sit_two", fn_sit_two_);
        sym("forge_drafter_submit_two", fn_submit_two_);
        sym("forge_drafter_ctx_put_two", fn_ctx_put_two_);
        sym("forge_drafter_shelve", fn_shelve_);
        sym("forge_drafter_mark", fn_mark_);
        sym("forge_drafter_back", fn_back_);
        if (!fn_create_ || !fn_destroy_ || !fn_reset_ || !fn_rewind_ || !fn_ctx_put_ ||
            !fn_draft_ || !fn_pair_ || !fn_head_add_ || !fn_info_) {
            unload();
            throw std::runtime_error("missing exported symbols in " + dll_path);
        }
#else
        (void)dll_path;
        throw std::runtime_error("HIP drafter DLL loader implemented for Windows only");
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
