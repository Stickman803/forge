#pragma once
#include "forge_engine_hip_abi.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <exception>
#include <type_traits>

namespace forge::door {

enum class Call { Look, Step, Change };

struct Quiet {
    int enter(Call) { return 0; }
    void left() {}
};

inline void forget() {
#ifndef FORGE_LANES
    (void) hipGetLastError();
#endif
}
inline int say(char* to, size_t cap, int rc, const char* what) {
    if (to && cap) std::snprintf(to, cap, "%s", what);
    return rc;
}

template <class E, class F> int answer(void* handle, char* err_buf, size_t err_cap, Call call, F&& work) {
    try {
        E& e = *static_cast<E*>(handle);
        [[maybe_unused]] const auto held = e.enter(call);
        int rc = 0;
        if constexpr (std::is_void_v<decltype(work(e))>) work(e);
        else rc = work(e);
        e.left();
        return rc;
    } catch (const std::exception& x) {
        forget();
        return say(err_buf, err_cap, 2, x.what());
    }
}

template <class E, class C> int make(const C* cfg, void** out_handle, char* err_buf, size_t err_cap) {
    if (out_handle) *out_handle = nullptr;
    if (!cfg || !out_handle) return say(err_buf, err_cap, 1, "null arguments to create");
    try {
        *out_handle = new E(*cfg);
        return 0;
    } catch (const std::exception& x) {
        forget();
        return say(err_buf, err_cap, 2, x.what());
    }
}

}

#define FORGE_DOOR_OPEN(...) __VA_ARGS__

#define FORGE_DOOR_CALL(E, NAME, KIND, GOOD, WORK, ...)                                                                                     \
    extern "C" FORGE_HIP_API int NAME(void* handle __VA_OPT__(, ) __VA_ARGS__, char* err_buf, size_t err_cap) {                             \
        if (!handle || !(GOOD)) return forge::door::say(err_buf, err_cap, 1, handle ? "bad arguments to " #NAME : "null handle in " #NAME); \
        return forge::door::answer<E>(handle, err_buf, err_cap, forge::door::Call::KIND, [&](E& e) { return WORK; });                       \
    }

#define FORGE_DOOR_LOOK(E, NAME, GOOD, WORK, ...)                                                                    \
    extern "C" FORGE_HIP_API int NAME(void* handle, __VA_ARGS__) {                                                   \
        if (!handle || !(GOOD)) return 1;                                                                            \
        return forge::door::answer<E>(handle, nullptr, 0, forge::door::Call::Look, [&](E& e) { WORK; });              \
    }

#define FORGE_DOOR_ENGINE(E)                                                                                                                                                     \
    extern "C" FORGE_HIP_API int forge_hip_create(const ForgeHipConfig* cfg, void** out_handle, char* err_buf, size_t err_cap) {                                                 \
        return forge::door::make<E>(cfg, out_handle, err_buf, err_cap);                                                                                                          \
    }                                                                                                                                                                            \
    extern "C" FORGE_HIP_API void forge_hip_destroy(void* handle) { delete static_cast<E*>(handle); }                                                                            \
    FORGE_DOOR_CALL(E, forge_hip_forward, Step, batch, e.forward(*batch, out_logits, nullptr), const ForgeHipBatch* batch, float* out_logits)                                    \
    FORGE_DOOR_CALL(E, forge_hip_forward_topk, Step, batch, e.forward_topk(*batch, out_topk, max_k, out_taps), const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk,            \
                    int32_t max_k, float* out_taps)                                                                                                                              \
    FORGE_DOOR_CALL(E, forge_hip_commit_kv, Step, commit, e.commit(*commit), const ForgeHipCommit* commit)                                                                       \
    FORGE_DOOR_CALL(E, forge_hip_embed_raw, Look, out_hidden, e.embed_raw(token_id, out_hidden), int32_t token_id, float* out_hidden)                                            \
    FORGE_DOOR_LOOK(E, forge_hip_info, info, *info = {}; e.tell(*info), ForgeHipInfo* info)                                                                                      \
    FORGE_DOOR_LOOK(E, forge_hip_stats, stats, *stats = e.stats, ForgeHipStats* stats)

#define FORGE_DOOR_AHEAD(E)                                                                                                                                                      \
    FORGE_DOOR_CALL(E, forge_hip_forward_taps, Step, batch, e.forward(*batch, out_logits, out_taps), const ForgeHipBatch* batch, float* out_logits, float* out_taps)             \
    FORGE_DOOR_CALL(E, forge_hip_queue_ahead, Change, true,                                                                                                                      \
                    e.queue_ahead(committed_len, active_rows, need_logits, commit_direct, num_global_layers, num_global_pages, global_page_tables, max_k), int32_t committed_len, \
                    int32_t active_rows, int32_t need_logits, int32_t commit_direct, int32_t num_global_layers, int32_t num_global_pages,                                        \
                    const uint32_t* const* global_page_tables, int32_t max_k)                                                                                                    \
    FORGE_DOOR_CALL(E, forge_hip_fire_topk, Change, batch, e.fire_topk(*batch, out_topk, max_k), const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk, int32_t max_k)           \
    FORGE_DOOR_CALL(E, forge_hip_read_taps, Change, count <= 0 || (rows && out_taps), e.read_taps(rows, count, out_taps), const int32_t* rows, int32_t count, float* out_taps)   \
    FORGE_DOOR_CALL(E, forge_hip_push_taps, Change, count <= 0 || (rows && dst_ctx_feats && dst_flag_dev), e.push_taps(rows, count, dst_ctx_feats, dst_flag_dev, seq),           \
                    const int32_t* rows, int32_t count, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq)                                                              \
    extern "C" FORGE_HIP_API int forge_hip_get_streams(void* handle, void** out_hub_stream, void** out_twin_stream, int32_t* out_direct_p2p) {                                   \
        if (!handle) return 1;                                                                                                                                                   \
        const E& e = *static_cast<const E*>(handle);                                                                                                                             \
        if (out_hub_stream) *out_hub_stream = e.hub.run.stream;                                                                                                                  \
        if (out_twin_stream) *out_twin_stream = e.twin.run.stream;                                                                                                               \
        if (out_direct_p2p) *out_direct_p2p = e.direct() ? 1 : 0;                                                                                                                \
        return 0;                                                                                                                                                                \
    }

#define FORGE_DOOR_PREFILL(E)                                                                                                                                                    \
    FORGE_DOOR_CALL(E, forge_hip_prefill, Change, req && out_stats && (req->count <= 0 || req->tokens), (*out_stats = {}, e.prefill(*req, out_last_logits, *out_stats)),         \
                    const ForgeHipPrefillReq* req, float* out_last_logits, ForgeHipPrefillStats* out_stats)

#define FORGE_DOOR_PROPOSE(E)                                                                                                                                                    \
    FORGE_DOOR_CALL(E, forge_hip_propose, Step, out_tokens && out_probs && out_count, (void) (*out_count = e.propose(base_pos, anchor, most, out_tokens, out_probs)),            \
                    int32_t base_pos, int32_t anchor, int32_t most, int32_t* out_tokens, float* out_probs, int32_t* out_count)                                                   \
    FORGE_DOOR_CALL(E, forge_hip_noise, Look, inv_t >= 0.f, e.noise(seed, inv_t, cut), uint64_t seed, float inv_t, float cut)

#define FORGE_DOOR_LEND(E)                                                 \
    FORGE_DOOR_CALL(E, forge_hip_quiet, Change, true, e.quiet())           \
    FORGE_DOOR_CALL(E, forge_hip_open_reader, Change, true, e.lend(false)) \
    FORGE_DOOR_CALL(E, forge_hip_close_reader, Change, true, e.lend(true))

#define FORGE_DOOR_CHATS(E)                                                                                                                                                      \
    FORGE_DOOR_CALL(E, forge_hip_chats, Change, true, e.make_chats(count), int32_t count)                                                                                        \
    FORGE_DOOR_CALL(E, forge_hip_sit, Change, true, e.sit(chat), int32_t chat)                                                                                                   \
    FORGE_DOOR_CALL(E, forge_hip_mark, Change, true, e.mark(place), int32_t place)                                                                                               \
    FORGE_DOOR_CALL(E, forge_hip_back, Change, true, e.back(place), int32_t place)                                                                                               \
    FORGE_DOOR_CALL(E, forge_hip_shelve, Change, path && *path, e.shelve(out != 0, place, path, num_global_layers, global_page_tables, count), int32_t out, int32_t place,       \
                    const char* path, int32_t num_global_layers, const uint32_t* const* global_page_tables, int32_t count)

#define FORGE_DOOR_DROP(E) FORGE_DOOR_CALL(E, forge_hip_drop, Change, true, e.drop(chat), int32_t chat)

#define FORGE_DOOR_SHOW(E)                                                                                                                                          \
    FORGE_DOOR_CALL(E, forge_hip_show, Change, count <= 0 || (ids && rows), e.show(count, ids, rows), int32_t count, const int32_t* ids, const float* const* rows)

#define FORGE_DOOR_SHOW_AT(E)                                                                                                                                                    \
    FORGE_DOOR_CALL(E, forge_hip_show_at, Change, count <= 0 || (ids && rows && places), e.show(count, ids, rows, places), int32_t count, const int32_t* ids,                    \
                    const float* const* rows, const int32_t* places)

#define FORGE_DRAFTER_CALLS(X, D)                                                                                                                                                \
    X(D, reset, true, (), ())                                                                                                                                                    \
    X(D, rewind, true, (int32_t new_len), (new_len))                                                                                                                             \
    X(D, bind_runtime, true, (void* drafter_stream, void* helper_stream, int32_t direct_p2p, float** out_ctx_feats, uint32_t** out_tap_flag_dev, uint32_t* out_has_helper),      \
      (drafter_stream, helper_stream, direct_p2p, out_ctx_feats, out_tap_flag_dev, out_has_helper))                                                                              \
    X(D, ctx_put, taps || count <= 0, (int32_t pos0, int32_t count, const float* taps), (pos0, count, taps))                                                                     \
    X(D, ctx_put_peer, true, (int32_t pos0, int32_t count, uint32_t seq, int32_t nosync), (pos0, count, seq, nosync))                                                            \
    X(D, draft, out, (int32_t anchor_pos, int32_t anchor_tok, ForgeHipDraftOut* out), (anchor_pos, anchor_tok, out))                                                             \
    X(D, submit, true, (int32_t anchor_pos, int32_t anchor_tok), (anchor_pos, anchor_tok))                                                                                       \
    X(D, collect, out, (ForgeHipDraftOut* out), (out))                                                                                                                           \
    X(D, pair, cand && hp && out_pair, (int32_t pred_tok, const int32_t* cand, const float* hp, float* out_pair), (pred_tok, cand, hp, out_pair))                                \
    X(D, head_add, true, (const int32_t* toks, int32_t count), (toks, count))

#define FORGE_DRAFTER_OWN_ONE(D, NAME, GOOD, PARAMS, ARGS) FORGE_DOOR_CALL(D, forge_drafter_##NAME, Step, GOOD, e.NAME ARGS, FORGE_DOOR_OPEN PARAMS)

#define FORGE_DOOR_DRAFTER(D)                                                                                                             \
    extern "C" FORGE_HIP_API int forge_drafter_create(const ForgeHipDrafterConfig* cfg, void** out_handle, char* err_buf, size_t err_cap) { \
        return forge::door::make<D>(cfg, out_handle, err_buf, err_cap);                                                                   \
    }                                                                                                                                     \
    extern "C" FORGE_HIP_API void forge_drafter_destroy(void* handle) { delete static_cast<D*>(handle); }                                 \
    FORGE_DRAFTER_CALLS(FORGE_DRAFTER_OWN_ONE, D)                                                                                         \
    FORGE_DOOR_LOOK(D, forge_drafter_info, info, *info = {}; e.tell(*info), ForgeDrafterInfo* info)                                       \
    FORGE_DOOR_LOOK(D, forge_drafter_stats, stats, *stats = e.stats, ForgeDrafterStats* stats)
