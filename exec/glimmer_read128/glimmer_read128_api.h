#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#ifdef FORGE_READ128_BUILD_DLL
#define FORGE_READ128_API __declspec(dllexport)
#elif defined(FORGE_READ128_BUILD_EXE)
#define FORGE_READ128_API
#else
#define FORGE_READ128_API __declspec(dllimport)
#endif
#else
#define FORGE_READ128_API
#endif

struct ForgeRead128Config {
    const char* hub_pack;
    const char* twin_pack;
    const char* model_dir;
    int32_t stage_count;
    int32_t stage_layers[3];
    int32_t buses[3];
    int32_t ctx;
    int32_t window;
    int32_t ring;
    int32_t fp16_interstage;
    int32_t attn_splits_local;
    int32_t attn_splits_global;
    int32_t load_head;
};

struct ForgeRead128Info {
    int32_t stage_count;
    int32_t stage_layers[3];
    int32_t stage_buses[3];
    int32_t stage_is_gfx1032[3];
    int32_t stage_coop_wg_limit[3];
    int32_t chunk_rows;
    int32_t layers;
    int32_t ctx;
    int32_t window;
    int32_t ring;
    int32_t vocab;
    uint64_t stage_vram_bytes[3];
    double load_seconds;
};

struct ForgeRead128Stats {
    int32_t chunks;
    int32_t tokens;
    double total_ms;
    double tok_per_s;
    double host_fill_ms;
    double stage_busy_ms[3];
    double head_ms;
};

FORGE_READ128_API int forge_read128_create(const struct ForgeRead128Config* cfg, void** out_handle, char* err_buf, size_t err_cap);
FORGE_READ128_API void forge_read128_destroy(void* handle);
FORGE_READ128_API int forge_read128_info(void* handle, struct ForgeRead128Info* info);
FORGE_READ128_API int forge_read128_prefill(
    void* handle, const int32_t* tokens, int32_t count, int32_t start_pos,
    int32_t want_logits, float* out_last_logits, struct ForgeRead128Stats* out_stats,
    char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
