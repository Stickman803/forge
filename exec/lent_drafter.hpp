#pragma once
#include "door.hpp"
#include <windows.h>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace forge::door {

inline HMODULE lender = nullptr;

inline std::string borrow(const char* env, const wchar_t* dll) {
    if (lender) return {};
    std::filesystem::path at = dll;
    if (const char* said = std::getenv(env); said && *said) at = said;
    else {
        HMODULE self = nullptr;
        wchar_t here[MAX_PATH] = {};
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&lender), &self);
        if (self && GetModuleFileNameW(self, here, MAX_PATH)) at = std::filesystem::path(here).parent_path() / dll;
    }
    const HMODULE m = LoadLibraryExW(at.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!m) return "failed to load " + at.string() + " err=" + std::to_string(GetLastError());
    for (const char* name : {"create", "destroy", "reset", "rewind", "bind_runtime", "ctx_put", "ctx_put_peer", "draft", "submit", "collect", "pair", "head_add", "info", "stats"})
        if (!GetProcAddress(m, (std::string("forge_drafter_") + name).c_str())) {
            FreeLibrary(m);
            return at.string() + " has no forge_drafter_" + name;
        }
    lender = m;
    return {};
}
template <class F> F* lent(F*, const char* name) { return reinterpret_cast<F*>(reinterpret_cast<void*>(GetProcAddress(lender, name))); }

}

#define FORGE_LENT(NAME) static auto* const there = forge::door::lent(&NAME, #NAME)
#define FORGE_DOOR_MORE(...) __VA_OPT__(, ) __VA_ARGS__

#define FORGE_DRAFTER_LENT_FN(NAME, ARGS, ...)                                                                  \
    extern "C" FORGE_HIP_API int NAME(void* handle __VA_OPT__(, ) __VA_ARGS__, char* err_buf, size_t err_cap) { \
        if (!handle) return forge::door::say(err_buf, err_cap, 1, "null handle in " #NAME);                     \
        FORGE_LENT(NAME);                                                                                       \
        return there(handle FORGE_DOOR_MORE ARGS, err_buf, err_cap);                                            \
    }
#define FORGE_DRAFTER_LENT_ONE(D, NAME, GOOD, PARAMS, ARGS) FORGE_DRAFTER_LENT_FN(forge_drafter_##NAME, ARGS, FORGE_DOOR_OPEN PARAMS)
#define FORGE_DRAFTER_LENT_LOOK(NAME, OUT)                     \
    extern "C" FORGE_HIP_API int NAME(void* handle, OUT* to) { \
        if (!handle || !to) return 1;                          \
        FORGE_LENT(NAME);                                      \
        return there(handle, to);                              \
    }

#define FORGE_DOOR_LENT_DRAFTER(ENV, DLL)                                                                                                 \
    extern "C" FORGE_HIP_API int forge_drafter_create(const ForgeHipDrafterConfig* cfg, void** out_handle, char* err_buf, size_t err_cap) { \
        if (out_handle) *out_handle = nullptr;                                                                                            \
        if (!cfg || !out_handle) return forge::door::say(err_buf, err_cap, 1, "null arguments to forge_drafter_create");                  \
        if (const std::string why = forge::door::borrow(ENV, DLL); !why.empty()) return forge::door::say(err_buf, err_cap, 1, why.c_str()); \
        FORGE_LENT(forge_drafter_create);                                                                                                 \
        return there(cfg, out_handle, err_buf, err_cap);                                                                                  \
    }                                                                                                                                     \
    extern "C" FORGE_HIP_API void forge_drafter_destroy(void* handle) {                                                                   \
        if (!handle) return;                                                                                                              \
        FORGE_LENT(forge_drafter_destroy);                                                                                                \
        there(handle);                                                                                                                    \
    }                                                                                                                                     \
    FORGE_DRAFTER_CALLS(FORGE_DRAFTER_LENT_ONE, )                                                                                         \
    FORGE_DRAFTER_LENT_LOOK(forge_drafter_info, ForgeDrafterInfo)                                                                         \
    FORGE_DRAFTER_LENT_LOOK(forge_drafter_stats, ForgeDrafterStats)
