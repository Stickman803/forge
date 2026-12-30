#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#ifdef FORGE_HIP_BUILD_DLL
#define FORGE_HIP_API __declspec(dllexport)
#else
#define FORGE_HIP_API __declspec(dllimport)
#endif
#else
#define FORGE_HIP_API
#endif

enum { FORGE_HIP_CUT = 12 };
#define FORGE_HIP_STUCK "the reader is stuck"

struct ForgeHipConfig {
    const char* hub_pack;
    const char* twin_pack;
    const char* model_dir;
    int32_t ctx;
    int32_t window;
    int32_t ring;
    int32_t layers;
    int32_t pool_pages;
    int32_t use_fp16_wire;
    int32_t bus_hub;
    int32_t bus_twin;
};

struct ForgeHipBatch {
    int32_t committed_len;
    int32_t active_rows;
    int32_t need_logits;
    int32_t commit_direct;
    const int32_t* row_tokens;
    const int32_t* row_pos;
    const uint32_t* anc;
    const int32_t* write_slots_local;
    const int32_t* write_slots_global;
    int32_t num_global_layers;
    int32_t num_global_pages;
    const uint32_t* const* global_page_tables;
};

struct ForgeHipCommit {
    int32_t count;
    const int32_t* src_rows;
    const int32_t* dst_slots_local;
    int32_t num_global_layers;
    const int32_t* const* dst_slots_global;
};

struct ForgeHipPair {
    int32_t committed_len[2];
    int32_t num_global_layers;
    int32_t num_global_pages[2];
    const uint32_t* const* global_page_tables[2];
};

struct ForgeHipInfo {
    int32_t layers;
    int32_t vocab;
    int32_t kv_heads;
    int32_t head_dim;
    int32_t rows;
    int32_t direct_p2p;
    int32_t fp16_wire;
    uint64_t hub_kv_bytes;
    uint64_t twin_kv_bytes;
    double load_seconds;
    int32_t global_layers;
    int32_t trims_lists;
};

struct ForgeHipTopKRow {
    int32_t count;
    int32_t overflow;
    int32_t ids[256];
    float logits[256];
};

struct ForgeHipStats {
    double embed_ms;
    double launch_ms;
    double gpu_wait_ms;
    double logits_ms;
    double commit_ms;
    double tap_ms;
    int64_t forwards;
    int64_t queue_aheads;
    int64_t commits;
    int64_t tap_pushes;
    int64_t topk_fallbacks;
};

struct ForgeHipPrefillReq {
    const int32_t* tokens;
    int32_t count;
    int32_t start_pos;
    int32_t num_global_layers;
    int32_t num_global_pages;
    const uint32_t* const* global_page_tables;
    int32_t want_logits;
    int32_t max_chunks;
    const volatile int32_t* cancel_flag;
};

struct ForgeHipPrefillStats {
    int32_t tokens_done;
    int32_t chunks_done;
    int32_t yielded;
    int32_t taps_fed;
    double total_ms;
    double tok_per_s;
    double embed_ms;
    double gpu_wait_ms;
    double logits_ms;
};

typedef int (*ForgeEmbedRawFn)(void* user_ctx, int32_t token_id, float* out_hidden);

struct ForgeHipDrafterConfig {
    const char* drafter_dir;
    const char* model_dir;
    const char* vocab_order_file;
    int32_t head_n;
    int32_t xcap;
    int32_t bus;
    int32_t kv_fp16;
    int32_t use_i8_kp;
    int32_t mask_id;
    float rope_theta;
    ForgeEmbedRawFn embed_fn;
    void* embed_ctx;
    int32_t help_bus;
    int32_t fs;
    int32_t hs;
};

struct ForgeDrafterStats {
    double ctx_put_ms;
    double draft_embed_ms;
    double draft_launch_ms;
    double draft_wait_ms;
    double draft_host_ms;
    double pair_ms;
    double head_add_ms;
    int64_t draft_calls;
    int64_t ctx_put_calls;
    int64_t head_adds;
};

struct ForgeHipDraftOut {
    int32_t top_k;
    int32_t rows;
    int32_t cand[16][16];
    float unary[16][16];
    float score[16][16];
    float hp[16][256];
    int32_t path[16];
    int32_t pick[16];
};

struct ForgeDrafterInfo {
    int32_t vocab;
    int32_t hidden;
    int32_t layers;
    int32_t window;
    int32_t block_size;
    int32_t top_k;
    int32_t head_n;
    int32_t head_extra;
    int32_t dend;
    int32_t jmin;
    int32_t kv_fp16;
    uint64_t vram_bytes;
    double load_seconds;
};

typedef int (*ForgeHipCreateFn)(const struct ForgeHipConfig*, void**, char*, size_t);
typedef void (*ForgeHipDestroyFn)(void*);
typedef int (*ForgeHipForwardFn)(void*, const struct ForgeHipBatch*, float*, char*, size_t);
typedef int (*ForgeHipForwardTapsFn)(void*, const struct ForgeHipBatch*, float*, float*, char*, size_t);
typedef int (*ForgeHipForwardTopKFn)(void*, const struct ForgeHipBatch*, struct ForgeHipTopKRow*, int32_t, float*, char*, size_t);
typedef int (*ForgeHipQueueAheadFn)(void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, const uint32_t* const*, int32_t, char*, size_t);
typedef int (*ForgeHipFireTopKFn)(void*, const struct ForgeHipBatch*, struct ForgeHipTopKRow*, int32_t, char*, size_t);
typedef int (*ForgeHipReadTapsFn)(void*, const int32_t*, int32_t, float*, char*, size_t);
typedef int (*ForgeHipPushTapsFn)(void*, const int32_t*, int32_t, float*, uint32_t*, uint32_t, char*, size_t);
typedef int (*ForgeHipGetStreamsFn)(void*, void**, void**, int32_t*);
typedef int (*ForgeHipEmbedRawFn)(void*, int32_t, float*, char*, size_t);
typedef int (*ForgeHipCommitFn)(void*, const struct ForgeHipCommit*, char*, size_t);
typedef int (*ForgeHipInfoFn)(void*, struct ForgeHipInfo*);
typedef int (*ForgeHipStatsFn)(void*, struct ForgeHipStats*);
typedef int (*ForgeHipPrefillFn)(void*, const struct ForgeHipPrefillReq*, float*, struct ForgeHipPrefillStats*, char*, size_t);

typedef int (*ForgeHipProposeFn)(void*, int32_t, int32_t, int32_t, int32_t*, float*, int32_t*, char*, size_t);
typedef int (*ForgeHipKeepPointFn)(void*, char*, size_t);
typedef int (*ForgeHipNoiseFn)(void*, uint64_t, float, float, char*, size_t);
typedef int (*ForgeHipPlainFn)(void*, char*, size_t);
typedef int (*ForgeHipNumberFn)(void*, int32_t, char*, size_t);
typedef int (*ForgeHipTwoNumbersFn)(void*, int32_t, int32_t, char*, size_t);
typedef int (*ForgeHipQueueTwoFn)(void*, const struct ForgeHipPair*, int32_t, char*, size_t);
typedef int (*ForgeHipCommitTwoFn)(void*, const struct ForgeHipCommit*, int32_t, char*, size_t);
typedef int (*ForgeDrafterFourNumbersFn)(void*, int32_t, int32_t, int32_t, int32_t, char*, size_t);
typedef int (*ForgeHipReadFn)(void*, const struct ForgeHipPrefillReq*, int32_t, struct ForgeHipPrefillStats*, char*, size_t);
typedef int (*ForgeHipPlaceTapsFn)(void*, int32_t, int32_t, char*, size_t);
typedef int (*ForgeHipShelveFn)(void*, int32_t, int32_t, const char*, int32_t, const uint32_t* const*, int32_t, char*, size_t);
typedef int (*ForgeDrafterShelveFn)(void*, int32_t, int32_t, const char*, char*, size_t);
typedef int (*ForgeHipShowFn)(void*, int32_t, const int32_t*, const float* const*, char*, size_t);
typedef int (*ForgeHipShowAtFn)(void*, int32_t, const int32_t*, const float* const*, const int32_t*, char*, size_t);

typedef int (*ForgeDrafterCreateFn)(const struct ForgeHipDrafterConfig*, void**, char*, size_t);
typedef void (*ForgeDrafterDestroyFn)(void*);
typedef int (*ForgeDrafterResetFn)(void*, char*, size_t);
typedef int (*ForgeDrafterRewindFn)(void*, int32_t, char*, size_t);
typedef int (*ForgeDrafterBindRuntimeFn)(void*, void*, void*, int32_t, float**, uint32_t**, uint32_t*, char*, size_t);
typedef int (*ForgeDrafterCtxPutFn)(void*, int32_t, int32_t, const float*, char*, size_t);
typedef int (*ForgeDrafterCtxPutPeerFn)(void*, int32_t, int32_t, uint32_t, int32_t, char*, size_t);
typedef int (*ForgeDrafterDraftFn)(void*, int32_t, int32_t, struct ForgeHipDraftOut*, char*, size_t);
typedef int (*ForgeDrafterSubmitFn)(void*, int32_t, int32_t, char*, size_t);
typedef int (*ForgeDrafterCollectFn)(void*, struct ForgeHipDraftOut*, char*, size_t);
typedef int (*ForgeDrafterPairFn)(void*, int32_t, const int32_t*, const float*, float*, char*, size_t);
typedef int (*ForgeDrafterHeadAddFn)(void*, const int32_t*, int32_t, char*, size_t);
typedef int (*ForgeDrafterInfoFn)(void*, struct ForgeDrafterInfo*);
typedef int (*ForgeDrafterStatsFn)(void*, struct ForgeDrafterStats*);

FORGE_HIP_API int forge_hip_create(const struct ForgeHipConfig* cfg, void** out_handle, char* err_buf, size_t err_cap);
FORGE_HIP_API void forge_hip_destroy(void* handle);
FORGE_HIP_API int forge_hip_forward(void* handle, const struct ForgeHipBatch* batch, float* out_logits, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_forward_taps(void* handle, const struct ForgeHipBatch* batch, float* out_logits, float* out_taps, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_forward_topk(void* handle, const struct ForgeHipBatch* batch, struct ForgeHipTopKRow* out_topk, int32_t max_k, float* out_taps, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_queue_ahead(void* handle, int32_t committed_len, int32_t active_rows, int32_t need_logits, int32_t commit_direct, int32_t num_global_layers, int32_t num_global_pages, const uint32_t* const* global_page_tables, int32_t max_k, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_fire_topk(void* handle, const struct ForgeHipBatch* batch, struct ForgeHipTopKRow* out_topk, int32_t max_k, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_read_taps(void* handle, const int32_t* rows, int32_t count, float* out_taps, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_push_taps(void* handle, const int32_t* rows, int32_t count, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_get_streams(void* handle, void** out_hub_stream, void** out_twin_stream, int32_t* out_direct_p2p);
FORGE_HIP_API int forge_hip_embed_raw(void* handle, int32_t token_id, float* out_hidden, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_commit_kv(void* handle, const struct ForgeHipCommit* commit, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_info(void* handle, struct ForgeHipInfo* info);
FORGE_HIP_API int forge_hip_stats(void* handle, struct ForgeHipStats* stats);
FORGE_HIP_API int forge_hip_prefill(void* handle, const struct ForgeHipPrefillReq* req, float* out_last_logits, struct ForgeHipPrefillStats* out_stats, char* err_buf, size_t err_cap);

FORGE_HIP_API int forge_hip_propose(void* handle, int32_t base_pos, int32_t anchor, int32_t most, int32_t* out_tokens, float* out_probs, int32_t* out_count, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_keep_point(void* handle, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_noise(void* handle, uint64_t seed, float inv_t, float cut, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_open_reader(void* handle, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_close_reader(void* handle, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_quiet(void* handle, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_chats(void* handle, int32_t count, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_show(void* handle, int32_t count, const int32_t* ids, const float* const* rows, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_show_at(void* handle, int32_t count, const int32_t* ids, const float* const* rows, const int32_t* places, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_mark(void* handle, int32_t place, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_back(void* handle, int32_t place, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_shelve(void* handle, int32_t out, int32_t place, const char* path, int32_t num_global_layers, const uint32_t* const* global_page_tables, int32_t count, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_shelve(void* handle, int32_t out, int32_t place, const char* path, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_mark(void* handle, int32_t place, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_back(void* handle, int32_t place, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_sit(void* handle, int32_t chat, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_sit_two(void* handle, int32_t one, int32_t two, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_queue_two(void* handle, const struct ForgeHipPair* pair, int32_t max_k, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_commit_two(void* handle, const struct ForgeHipCommit* commit, int32_t first_of_two, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_sit_two(void* handle, int32_t one, int32_t two, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_submit_two(void* handle, int32_t anchor_pos, int32_t anchor_tok, int32_t other_pos, int32_t other_tok, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_ctx_put_two(void* handle, int32_t pos0, int32_t count, int32_t other_pos0, int32_t other_count, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_drop(void* handle, int32_t chat, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_chats(void* handle, int32_t count, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_sit(void* handle, int32_t chat, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_read(void* handle, const struct ForgeHipPrefillReq* req, int32_t tap_from, struct ForgeHipPrefillStats* out_stats, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_hip_place_taps(void* handle, int32_t first_pos, int32_t count, char* err_buf, size_t err_cap);

FORGE_HIP_API int forge_drafter_create(const struct ForgeHipDrafterConfig* cfg, void** out_handle, char* err_buf, size_t err_cap);
FORGE_HIP_API void forge_drafter_destroy(void* handle);
FORGE_HIP_API int forge_drafter_reset(void* handle, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_rewind(void* handle, int32_t new_len, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_bind_runtime(void* handle, void* drafter_stream, void* helper_stream, int32_t direct_p2p, float** out_ctx_feats, uint32_t** out_tap_flag_dev, uint32_t* out_has_helper, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_ctx_put(void* handle, int32_t pos0, int32_t count, const float* taps, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_ctx_put_peer(void* handle, int32_t pos0, int32_t count, uint32_t seq, int32_t nosync, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_draft(void* handle, int32_t anchor_pos, int32_t anchor_tok, struct ForgeHipDraftOut* out, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_submit(void* handle, int32_t anchor_pos, int32_t anchor_tok, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_collect(void* handle, struct ForgeHipDraftOut* out, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_pair(void* handle, int32_t pred_tok, const int32_t* cand, const float* hp, float* out_pair, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_head_add(void* handle, const int32_t* toks, int32_t count, char* err_buf, size_t err_cap);
FORGE_HIP_API int forge_drafter_info(void* handle, struct ForgeDrafterInfo* info);
FORGE_HIP_API int forge_drafter_stats(void* handle, struct ForgeDrafterStats* stats);

#ifdef __cplusplus
}
#endif
