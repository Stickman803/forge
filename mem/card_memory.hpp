#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef FORGE_LANES
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef near
#undef far
#include <map>
#include <stdexcept>
#else
#include "../core/bus_select.hpp"
#include "wddm_arena.hpp"
#include <mutex>
#include <utility>
#endif

namespace forge {

struct MemoryRules {
    size_t clear_under = (size_t) 4 << 20;
    bool none_is_null = false;
};

#ifdef FORGE_LANES
template <MemoryRules RULES = MemoryRules{}> struct CardMemory {
    std::vector<std::vector<uint8_t>> kept;
    std::map<uint8_t*, uint8_t*> rooms;
    void here() const {}
    uint8_t* open(size_t bytes) {
        constexpr size_t PAGE = 4096;
        const size_t held = (bytes + PAGE - 1) / PAGE * PAGE;
        uint8_t* const base = (uint8_t*) VirtualAlloc(nullptr, held + PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        DWORD was = 0;
        if (!base || !VirtualProtect(base + held, PAGE, PAGE_NOACCESS, &was)) throw std::runtime_error("no room in host memory");
        std::memset(base, 0xFF, held);
        uint8_t* const to = base + held - (bytes + 255) / 256 * 256;
        rooms[to] = base;
        return to;
    }
    void shut(uint8_t* p) {
        VirtualFree(rooms.at(p), 0, MEM_RELEASE);
        rooms.erase(p);
    }
    template <class T> T* get(size_t n) {
        if (RULES.none_is_null && !n) return nullptr;
        kept.emplace_back(n * sizeof(T) + 4096);
        return (T*) (((uintptr_t) kept.back().data() + 255) & ~(uintptr_t) 255);
    }
    template <class T> T* apart(size_t n) { return get<T>(n); }
    template <class T> T* shared(size_t n) { return get<T>(n); }
    void put(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void take(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void settle() const {}
    void zero(void* p, size_t bytes) {
        if (p) std::memset(p, 0, bytes);
    }
};
#else
template <MemoryRules RULES = MemoryRules{}> struct CardMemory {
    bus::Card card;
    std::vector<void*> kept, pinned, rooms;
    std::mutex book;

    CardMemory() = default;
    CardMemory(const CardMemory&) = delete;
    CardMemory& operator=(const CardMemory&) = delete;
    ~CardMemory() {
        if (!rooms.empty()) (void) hipSetDevice(card.dev);
        for (void* const p : rooms) (void) hipFree(p);
        free_from(0, 0);
    }

    void here() const { check_hip(hipSetDevice(card.dev), "hipSetDevice"); }
    arena::StaticSlabPool& pool() const { return arena::pool_on(card.dev); }
    template <class T> T* get(size_t n, arena::Tier tier = arena::Tier::decode) {
        if (RULES.none_is_null && !n) return nullptr;
        here();
        const size_t bytes = std::max<size_t>(16, n * sizeof(T));
        void* const p = pool().take(bytes, tier);
        if (!p) check_hip(hipErrorOutOfMemory, "card memory");
        {
            const std::lock_guard<std::mutex> hold(book);
            kept.push_back(p);
        }
        if (bytes < RULES.clear_under) check_hip(hipMemset(p, 0, bytes), "hipMemset");
        return static_cast<T*>(p);
    }
    template <class T> T* apart(size_t n) { return get<T>(n, arena::Tier::state); }
    template <class T> T* shared(size_t n) {
        here();
        void* p = nullptr;
        const size_t bytes = std::max<size_t>(16, n * sizeof(T));
        check_hip(hipHostMalloc(&p, bytes, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable), "hipHostMalloc");
        std::memset(p, 0, bytes);
        const std::lock_guard<std::mutex> hold(book);
        pinned.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T> T* shared_dev(T* host) const {
        here();
        void* p = nullptr;
        check_hip(hipHostGetDevicePointer(&p, host, 0), "hipHostGetDevicePointer");
        return static_cast<T*>(p);
    }
    void drop(void* p) {
        const std::lock_guard<std::mutex> hold(book);
        if (std::erase(kept, p) && !pool().drop(p)) check_hip(hipErrorInvalidValue, "a piece of card memory could not be given back");
    }
    uint8_t* open(size_t bytes) {
        here();
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess || !p) {
            (void) hipGetLastError();
            return nullptr;
        }
        rooms.push_back(p);
        return static_cast<uint8_t*>(p);
    }
    void shut(uint8_t* p) {
        here();
        check_hip(hipFree(p), "hipFree");
        std::erase(rooms, p);
    }
    void put(void* to, const void* from, size_t bytes) const {
        here();
        check_hip(hipMemcpy(to, from, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    void take(void* to, const void* from, size_t bytes) const {
        here();
        check_hip(hipMemcpy(to, from, bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
    }
    void settle() const {
        here();
        check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
    }
    void zero(void* p, size_t bytes) const {
        if (!p) return;
        here();
        check_hip(hipMemset(p, 0, bytes), "hipMemset");
    }
    void free_from(size_t kept_at, size_t pinned_at) {
        if (kept.size() > kept_at) (void) hipSetDevice(card.dev);
        for (; kept.size() > kept_at; kept.pop_back()) (void) pool().drop(kept.back());
        for (; pinned.size() > pinned_at; pinned.pop_back()) (void) hipHostFree(pinned.back());
    }
    void lend_from(CardMemory& from, size_t kept_at, size_t pinned_at) {
        card = from.card;
        kept.assign(from.kept.begin() + (ptrdiff_t) kept_at, from.kept.end());
        pinned.assign(from.pinned.begin() + (ptrdiff_t) pinned_at, from.pinned.end());
        from.kept.resize(kept_at);
        from.pinned.resize(pinned_at);
    }
};
#endif

}
