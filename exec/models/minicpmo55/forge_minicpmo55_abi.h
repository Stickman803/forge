#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#ifdef FORGE_HIP_BUILD_DLL
#define FORGE_MO55_API __declspec(dllexport)
#else
#define FORGE_MO55_API __declspec(dllimport)
#endif
#else
#define FORGE_MO55_API
#endif

enum { FORGE_MO55_ABI = 1, FORGE_MO55_OK = 0, FORGE_MO55_FULL = 1, FORGE_MO55_BAD = 2, FORGE_MO55_DEVICE = 3 };

struct ForgeMo55Config {
    const char* pack;
    int32_t ctx;
    int32_t bus_first;
    int32_t bus_second;
    int32_t split;
    int32_t snapshots;
};

struct ForgeMo55Info {
    int32_t abi;
    int32_t width;
    int32_t vocab;
    int32_t layers;
    int32_t split;
    int32_t ctx;
    int32_t snapshots;
    int32_t spare;
    uint64_t bytes_first;
    uint64_t bytes_second;
    double load_seconds;
};

struct ForgeMo55Batch {
    int32_t count;
    const int32_t* tokens;
    const float* embeddings;
    const int32_t* positions;
    const int8_t* want_logits;
    float* logits;
    float* hidden;
};

struct ForgeMo55Stats {
    int64_t passes;
    int64_t rows;
    int64_t launches;
    double last_ms;
    double total_ms;
};

FORGE_MO55_API int forge_mo55_create(const struct ForgeMo55Config* config, void** engine, char* why, int why_cap);
FORGE_MO55_API void forge_mo55_destroy(void* engine);
FORGE_MO55_API int forge_mo55_info(void* engine, struct ForgeMo55Info* info);
FORGE_MO55_API int forge_mo55_stats(void* engine, struct ForgeMo55Stats* stats);

FORGE_MO55_API int forge_mo55_decode(void* engine, const struct ForgeMo55Batch* batch, char* why, int why_cap);

FORGE_MO55_API int forge_mo55_clear(void* engine, char* why, int why_cap);
FORGE_MO55_API int forge_mo55_kv_remove(void* engine, int32_t from, int32_t to, char* why, int why_cap);
FORGE_MO55_API int forge_mo55_kv_shift(void* engine, int32_t from, int32_t to, int32_t by, char* why, int why_cap);
FORGE_MO55_API int forge_mo55_kv_range(void* engine, int32_t* low, int32_t* high, int32_t* live);
FORGE_MO55_API int forge_mo55_state_save(void* engine, int32_t slot, char* why, int why_cap);
FORGE_MO55_API int forge_mo55_state_load(void* engine, int32_t slot, char* why, int why_cap);

#ifdef __cplusplus
}
#endif
