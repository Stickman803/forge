#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifdef FORGE_LANES
#include <immintrin.h>

#include <atomic>
#include <chrono>
#endif

namespace forge::tp {

typedef volatile uint32_t V;
typedef volatile uint32_t __attribute__((address_space(3))) LV;
typedef uint32_t v4 __attribute__((ext_vector_type(4)));

#ifndef FENCE
#ifdef FORGE_LANES
#define FENCE std::atomic_thread_fence(std::memory_order_seq_cst)
#else
#define FENCE asm volatile("s_waitcnt_vscnt null, 0" ::: "memory")
#endif
#endif

constexpr uint32_t kTicksPerUs = 100;
constexpr uint32_t kCellBytes = 16;
constexpr uint32_t kCellPayloadBytes = 12;
constexpr uint32_t kLeadBig = 6 * kTicksPerUs;
constexpr uint32_t kMaxLead = 1000 * kTicksPerUs;

struct Bound {
    uint32_t polls;
    uint32_t ticks;
};
constexpr Bound kWait{300000u, 20000000u};

constexpr uint32_t cells_for(size_t bytes) { return (uint32_t) ((bytes + kCellPayloadBytes - 1) / kCellPayloadBytes); }
constexpr size_t slot_bytes_for(size_t bytes) { return ((size_t) cells_for(bytes) * kCellBytes + 4095) & ~(size_t) 4095; }
static_assert(cells_for(12) == 1 && cells_for(13) == 2 && slot_bytes_for(4096) == 8192);

#ifdef FORGE_LANES
inline void own_only(const volatile void* p) {
#ifdef FORGE_SIM_HIP
    if (!sim::readable(p)) lanes::fail("a card read the other card's memory");
#else
    (void) p;
#endif
}
inline void sent_to(const volatile void* p) {
#ifdef FORGE_SIM_HIP
    sim::wrote(p);
#else
    (void) p;
#endif
}
inline uint64_t rtc() { return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() / 10; }
inline uint32_t ldv(V* p) {
    own_only(p);
    return *p;
}
inline uint32_t ldl2(V* p) { return ldv(p); }
inline v4 ld4(V* p) {
    own_only(p);
    return __builtin_bit_cast(v4, _mm_load_si128((const __m128i*) p));
}
inline void stv(V* p, uint32_t v) {
    sent_to(p);
    *p = v;
}
inline void st4(V* p, v4 x) {
    sent_to(p);
    _mm_store_si128((__m128i*) p, __builtin_bit_cast(__m128i, x));
}
inline void nap() {
    ++lanes::moves;
    lanes::yield();
}
#else
__device__ __forceinline__ uint64_t rtc() {
    uint64_t v;
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory");
    return v;
}
__device__ __forceinline__ uint32_t ldv(V* p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ldl2(V* p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc dlc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ v4 ld4(V* p) {
    v4 x;
    asm volatile("global_load_dwordx4 %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)" : "=v"(x) : "v"(p) : "memory");
    return x;
}
__device__ __forceinline__ void stv(V* p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc slc dlc" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void st4(V* p, v4 x) {
    asm volatile("global_store_dwordx4 %0, %1, off glc slc dlc" :: "v"(p), "v"(x) : "memory");
}
__device__ __forceinline__ void nap() { __builtin_amdgcn_s_sleep(1); }
#endif

template <class T> class WriteOnlyPeerPtr {
    T* address_;
public:
    __host__ __device__ constexpr WriteOnlyPeerPtr() : address_(nullptr) {}
    __host__ __device__ explicit constexpr WriteOnlyPeerPtr(T* p) : address_(p) {}
    __host__ __device__ WriteOnlyPeerPtr operator+(size_t n) const { return WriteOnlyPeerPtr(address_ + n); }
    __host__ T* argument() const { return address_; }
    __device__ __forceinline__ void store(uint32_t x) const { stv(address_, x); }
    __device__ __forceinline__ void store(v4 x) const { st4(address_, x); }
};
using Tx = WriteOnlyPeerPtr<V>;

struct Endpoint {
    V* rx = nullptr;
    Tx tx;
    V* rx_stop = nullptr;
    Tx tx_stop, tap_word;
};

__device__ __forceinline__ void tap_before(Tx tap, uint64_t handoff, uint32_t tag) {
    const uint64_t at = handoff - kLeadBig, now = rtc();
    if (at > now && at - now <= kMaxLead)
        while (rtc() < at) nap();
    tap.store(tag);
}

enum Mode { kModeTagged, kModeBulkPeer };
constexpr size_t kTaggedLimit = 32 * 1024;
constexpr uint32_t kMaxGroups = 16, kFlagStride = 32;
__host__ __device__ constexpr Mode mode_for(size_t bytes, bool direct) {
    return direct && bytes > kTaggedLimit ? kModeBulkPeer : kModeTagged;
}
static_assert(mode_for(32768, true) == kModeTagged && mode_for(32772, true) == kModeBulkPeer);
static_assert(mode_for(1048576, false) == kModeTagged);

enum Route { kHostRam, kPeerWrite };
constexpr size_t kPeerMinBytes = 16 * 1024;
constexpr Route route_for(size_t bytes, bool direct, size_t peer_min = kPeerMinBytes) { return direct && bytes >= peer_min ? kPeerWrite : kHostRam; }
static_assert(route_for(16383, true) == kHostRam && route_for(16384, true) == kPeerWrite && route_for(1048576, false) == kHostRam);

#if !defined(FORGE_LANES) || defined(FORGE_SIM_HIP)
class PeerChannel {
    int dev_[2]{};
    uint32_t* vram_[2]{};
    uint32_t* host_ = nullptr;
    size_t words_ = 0;
    uint32_t epoch_ = 1;
    Endpoint ep_[2]{};
    struct Ledger {
        int device;
        uint32_t* at;
        bool mapped;
    } ledgers_[4]{};
    int kept_ = 0;

    bool quiet() const {
        for (int d : dev_)
            if (hipSetDevice(d) != hipSuccess || hipDeviceSynchronize() != hipSuccess) return false;
        for (int i = 0; i < kept_; ++i)
            if (hipSetDevice(ledgers_[i].device) != hipSuccess || hipDeviceSynchronize() != hipSuccess) return false;
        return true;
    }
    bool clear() {
        if (!quiet()) return false;
        if (host_) std::memset(host_, 0, 2 * words_ * sizeof(uint32_t));
        else for (int i = 0; i < 2; ++i)
            if (hipSetDevice(dev_[i]) != hipSuccess || hipMemset(vram_[i], 0, words_ * 4) != hipSuccess) return false;
        for (int i = 0; i < kept_; ++i) {
            const Ledger& l = ledgers_[i];
            if (l.mapped) std::memset(l.at, 0, kLedgerBytes);
            else if (hipSetDevice(l.device) != hipSuccess || hipMemset(l.at, 0, kLedgerBytes) != hipSuccess) return false;
        }
        if (!quiet()) return false;
        epoch_ = 1;
        return true;
    }
    bool init(int a, int b, size_t bytes, size_t fallback, bool allow_peer) {
        if (a == b || !bytes || bytes > SIZE_MAX / 8 - 4096) return false;
        dev_[0] = a;
        dev_[1] = b;
        int can[2]{};
        for (int i = 0; i < 2; ++i)
            if (hipDeviceCanAccessPeer(can + i, dev_[i], dev_[1-i]) != hipSuccess) return false;
        const bool peer = allow_peer && can[0] && can[1];
        if (!peer && fallback) bytes = fallback;
        if (bytes > SIZE_MAX / 8 - 4096) return false;
        const size_t end = ((bytes + 4095) & ~size_t(4095)) / 4;
        words_ = end + 64;
        if (peer) {
            for (int i = 0; i < 2; ++i) {
                if (hipSetDevice(dev_[i]) != hipSuccess) return false;
                const auto e = hipDeviceEnablePeerAccess(dev_[1-i], 0);
                if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) return false;
                if (hipMalloc((void**) &vram_[i], words_ * 4) != hipSuccess) return false;
            }
        } else {
            const unsigned fl = hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable;
            if (hipHostMalloc((void**) &host_, 2 * words_ * 4, fl) != hipSuccess) return false;
        }
        for (int i = 0; i < 2; ++i) {
            uint32_t* base = nullptr;
            if (!peer && (hipSetDevice(dev_[i]) != hipSuccess ||
                          hipHostGetDevicePointer((void**) &base, host_, 0) != hipSuccess)) return false;
            V* rx = peer ? vram_[i] : base + i * words_;
            Tx tx(peer ? vram_[1-i] : base + (1-i) * words_);
            ep_[i] = {rx, tx, rx + end, tx + end, tx + (end + 32)};
        }
        return clear();
    }
public:
    PeerChannel() = default;
    PeerChannel(const PeerChannel&) = delete;
    PeerChannel& operator=(const PeerChannel&) = delete;
    bool open(int a, int b, size_t bytes, size_t fallback = 0, bool allow_peer = true) {
        close();
        if (init(a, b, bytes, fallback, allow_peer)) return true;
        close();
        return false;
    }
    bool direct() const { return vram_[0] != nullptr; }
    size_t pinned_bytes() const { return host_ ? 2 * words_ * 4 : 0; }
    const Endpoint& operator[](int i) const { return ep_[i]; }
    static constexpr size_t kLedgerBytes = 16;
    bool keep(int device, uint32_t* ledger, bool mapped = false) {
        if (!words_ || !ledger || kept_ == (int) (sizeof(ledgers_) / sizeof(ledgers_[0]))) return false;
        ledgers_[kept_++] = {device, ledger, mapped};
        return true;
    }
    size_t words() const { return words_; }
    bool reset() { return words_ && clear(); }
    bool rolls(uint32_t rounds) const { return epoch_ > 0xf0000000u - rounds; }
    uint32_t reserve(uint32_t rounds) {
        if (!rounds || rounds >= 0xf0000000u || !words_) return 0;
        if (rolls(rounds) && !clear()) return 0;
        const uint32_t e = epoch_;
        epoch_ += rounds;
        return e;
    }
    void close() {
        if (host_) (void) hipHostFree(host_);
        host_ = nullptr;
        for (int i = 0; i < 2; ++i) {
            if (vram_[i]) {
                (void) hipSetDevice(dev_[i]);
                (void) hipFree(vram_[i]);
                vram_[i] = nullptr;
            }
            ep_[i] = {};
        }
        words_ = 0;
        kept_ = 0;
    }
};
#endif

}
