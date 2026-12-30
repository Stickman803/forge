#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace forge::cpu {

#if (defined(__clang__) || defined(__GNUC__)) && (defined(__x86_64__) || defined(_M_X64))
#define FORGE_CPU_PREFETCH_T0(ptr) \
    __asm__ __volatile__("prefetcht0 (%0)" : : "r"(static_cast<const void*>(ptr)) : "memory")
#define FORGE_CPU_PREFETCH_T1(ptr) \
    __asm__ __volatile__("prefetcht1 (%0)" : : "r"(static_cast<const void*>(ptr)) : "memory")
#define FORGE_CPU_PREFETCH_NTA(ptr) \
    __asm__ __volatile__("prefetchnta (%0)" : : "r"(static_cast<const void*>(ptr)) : "memory")
#define FORGE_CPU_PAUSE() __asm__ __volatile__("pause" : : : "memory")
#elif defined(_M_X64)
#define FORGE_CPU_PREFETCH_T0(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), 3)
#define FORGE_CPU_PREFETCH_T1(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), 2)
#define FORGE_CPU_PREFETCH_NTA(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), 0)
#define FORGE_CPU_PAUSE() _mm_pause()
#else
#define FORGE_CPU_PREFETCH_T0(ptr) ((void)(ptr))
#define FORGE_CPU_PREFETCH_T1(ptr) ((void)(ptr))
#define FORGE_CPU_PREFETCH_NTA(ptr) ((void)(ptr))
#define FORGE_CPU_PAUSE() ((void)0)
#endif

inline void prefetch_t0(const void* ptr) noexcept {
    FORGE_CPU_PREFETCH_T0(ptr);
}

inline void prefetch_t1(const void* ptr) noexcept {
    FORGE_CPU_PREFETCH_T1(ptr);
}

inline void prefetch_nta(const void* ptr) noexcept {
    FORGE_CPU_PREFETCH_NTA(ptr);
}

inline void spin_pause() noexcept {
    FORGE_CPU_PAUSE();
}

static constexpr uint32_t kCacheLine = 64;
static constexpr uint32_t kMaxWorkers = 64;

enum class PoolProfile : uint32_t {
    HybridPhys = 0,
    HybridAll = 1,
    POnlyPhys = 2,
    POnlySMT = 3,
    EOnly = 4
};

enum class SplitMode : uint32_t {
    Weighted = 0,
    Equal = 1,
    Dynamic = 2
};

struct alignas(16) CoreSlot {
    uint64_t mask = 0;
    uint8_t logical_id = 0;
    uint8_t core_index = 0;
    uint8_t is_p_core = 0;
    uint8_t smt_index = 0;
    uint8_t pad[4] = {};
};
static_assert(sizeof(CoreSlot) == 16);

struct alignas(kCacheLine) Topology {
    uint32_t total_slots = 0;
    uint32_t p_cores = 0;
    uint32_t p_logical = 0;
    uint32_t e_cores = 0;
    uint32_t e_logical = 0;
    uint32_t pad[11] = {};
    CoreSlot slots[kMaxWorkers] = {};
};

inline bool detect_topology(Topology& out) noexcept {
    out = Topology{};
#if defined(_WIN32)
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (bytes == 0 || bytes > 16384u) {
        for (uint32_t i = 0; i < 16u && out.total_slots < kMaxWorkers; ++i) {
            CoreSlot& s = out.slots[out.total_slots++];
            s.mask = 1ull << i;
            s.logical_id = static_cast<uint8_t>(i);
            s.core_index = static_cast<uint8_t>(i >> 1);
            s.is_p_core = 1;
            s.smt_index = static_cast<uint8_t>(i & 1u);
        }
        out.p_cores = 8;
        out.p_logical = 16;
        for (uint32_t i = 16u; i < 28u && out.total_slots < kMaxWorkers; ++i) {
            CoreSlot& s = out.slots[out.total_slots++];
            s.mask = 1ull << i;
            s.logical_id = static_cast<uint8_t>(i);
            s.core_index = static_cast<uint8_t>(8u + (i - 16u));
            s.is_p_core = 0;
            s.smt_index = 0;
        }
        out.e_cores = 12;
        out.e_logical = 12;
        return false;
    }
    uint8_t* buf_ptr = nullptr;
    alignas(8) uint8_t stack_buf[2048];
    bool heap_buf = false;
    if (bytes <= sizeof(stack_buf)) {
        buf_ptr = stack_buf;
    } else {
        buf_ptr = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!buf_ptr) return false;
        heap_buf = true;
    }
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf_ptr),
            &bytes)) {
        if (heap_buf) VirtualFree(buf_ptr, 0, MEM_RELEASE);
        return false;
    }
    uint8_t max_eff = 0;
    uint32_t offset = 0;
    while (offset < bytes) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf_ptr + offset);
        if (info->Relationship == RelationProcessorCore && info->Processor.EfficiencyClass > max_eff) {
            max_eff = info->Processor.EfficiencyClass;
        }
        offset += info->Size;
    }
    offset = 0;
    uint32_t core_idx = 0;
    while (offset < bytes) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf_ptr + offset);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
            const KAFFINITY mask = info->Processor.GroupMask[0].Mask;
            const bool is_p = (info->Processor.EfficiencyClass == max_eff);
            if (is_p) ++out.p_cores;
            else ++out.e_cores;
            uint8_t smt = 0;
            for (uint32_t bit = 0; bit < 64u && out.total_slots < kMaxWorkers; ++bit) {
                const uint64_t m = 1ull << bit;
                if ((mask & m) != 0) {
                    CoreSlot& s = out.slots[out.total_slots++];
                    s.mask = m;
                    s.logical_id = static_cast<uint8_t>(bit);
                    s.core_index = static_cast<uint8_t>(core_idx);
                    s.is_p_core = is_p ? 1u : 0u;
                    s.smt_index = smt++;
                    if (is_p) ++out.p_logical;
                    else ++out.e_logical;
                }
            }
            ++core_idx;
        }
        offset += info->Size;
    }
    if (heap_buf) VirtualFree(buf_ptr, 0, MEM_RELEASE);
    return out.total_slots > 0;
#else
    return false;
#endif
}

inline bool left_alone(const Topology& topo, const CoreSlot& s, int leave) noexcept {
    if (!s.is_p_core || leave <= 0) return false;
    int before = 0;
    for (uint32_t i = 0; i < topo.total_slots; ++i) {
        const CoreSlot& o = topo.slots[i];
        before += o.is_p_core && o.smt_index == 0 && o.core_index < s.core_index;
    }
    return before < leave;
}

inline uint64_t beside_the_pool(const Topology& topo, int leave) noexcept {
    uint64_t mask = 0;
    for (uint32_t i = 0; i < topo.total_slots; ++i) {
        const CoreSlot& s = topo.slots[i];
        if (s.is_p_core && s.smt_index && !left_alone(topo, s, leave)) mask |= s.mask;
    }
    return mask;
}

inline uint32_t select_slots(const Topology& topo, PoolProfile profile, CoreSlot* dst, uint32_t cap) noexcept {
    uint32_t n = 0;
    for (uint32_t i = 0; i < topo.total_slots && n < cap; ++i) {
        const CoreSlot& s = topo.slots[i];
        bool keep = false;
        switch (profile) {
            case PoolProfile::HybridPhys:
                keep = (s.smt_index == 0);
                break;
            case PoolProfile::HybridAll:
                keep = true;
                break;
            case PoolProfile::POnlyPhys:
                keep = (s.is_p_core != 0 && s.smt_index == 0);
                break;
            case PoolProfile::POnlySMT:
                keep = (s.is_p_core != 0);
                break;
            case PoolProfile::EOnly:
                keep = (s.is_p_core == 0);
                break;
        }
        if (keep) dst[n++] = s;
    }
    return n;
}

inline void pin_current_thread(uint64_t mask) noexcept {
#if defined(_WIN32)
    if (mask != 0) {
        (void)SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(mask));
    }
#else
    (void)mask;
#endif
}

struct ChunkRange {
    uint32_t begin = 0;
    uint32_t end = 0;
};

inline ChunkRange compute_weighted_range(
    uint32_t total_items,
    uint32_t worker_id,
    uint32_t worker_count,
    const CoreSlot* slots,
    uint32_t p_weight,
    uint32_t e_weight) noexcept {
    if (total_items == 0 || worker_count == 0 || worker_id >= worker_count) {
        return ChunkRange{0, 0};
    }
    uint64_t total_w = 0;
    uint64_t prefix_w = 0;
    uint64_t my_w = 0;
    for (uint32_t i = 0; i < worker_count; ++i) {
        const uint32_t w = (slots[i].is_p_core != 0) ? (p_weight ? p_weight : 1u) : (e_weight ? e_weight : 1u);
        if (i < worker_id) prefix_w += w;
        if (i == worker_id) my_w = w;
        total_w += w;
    }
    const uint64_t b = (static_cast<uint64_t>(total_items) * prefix_w) / total_w;
    const uint64_t e = (static_cast<uint64_t>(total_items) * (prefix_w + my_w)) / total_w;
    return ChunkRange{static_cast<uint32_t>(b), static_cast<uint32_t>(e)};
}

template <size_t Bytes>
struct alignas(kCacheLine) StaticArena {
    static constexpr size_t kCapacity = Bytes;
    alignas(kCacheLine) uint8_t data[Bytes] = {};
    size_t offset = 0;

    void reset() noexcept {
        offset = 0;
    }

    void* alloc(size_t bytes, size_t align = kCacheLine) noexcept {
        const size_t mask = align - 1;
        const size_t aligned = (offset + mask) & ~mask;
        if (aligned + bytes > Bytes) return nullptr;
        void* p = data + aligned;
        offset = aligned + bytes;
        return p;
    }
};

struct LargePageStatus {
    bool priv_present = false;
    bool priv_enabled = false;
    size_t large_page_min = 0;
    unsigned long priv_error = 0;
    unsigned long alloc_error = 0;
};

inline bool enable_lock_memory_privilege(LargePageStatus* st = nullptr) noexcept {
#if defined(_WIN32)
    LargePageStatus local{};
    local.large_page_min = static_cast<size_t>(GetLargePageMinimum());
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
        local.priv_error = GetLastError();
        if (st) *st = local;
        return false;
    }
    LUID luid{};
    if (!LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &luid)) {
        local.priv_error = GetLastError();
        CloseHandle(tok);
        if (st) *st = local;
        return false;
    }
    local.priv_present = true;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Luid = luid;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    SetLastError(0);
    const BOOL ok = AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), nullptr, nullptr);
    const DWORD err = GetLastError();
    CloseHandle(tok);
    local.priv_error = err;
    local.priv_enabled = (ok != 0 && err == ERROR_SUCCESS);
    if (st) *st = local;
    return local.priv_enabled;
#else
    if (st) *st = LargePageStatus{};
    return false;
#endif
}

struct AlignedArena {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    size_t page_bytes = 4096;
    bool used_large_pages = false;
    bool locked = false;
    unsigned long last_error = 0;

    bool allocate(size_t req_bytes, bool try_large_pages, bool try_virtual_lock) noexcept {
        release();
        if (req_bytes == 0) return false;
#if defined(_WIN32)
        last_error = 0;
        if (try_large_pages) {
            LargePageStatus st{};
            const bool priv = enable_lock_memory_privilege(&st);
            const size_t lp = st.large_page_min;
            if (priv && lp > 0 && req_bytes <= (std::numeric_limits<size_t>::max)() - (lp - 1)) {
                const size_t rounded = (req_bytes + lp - 1) & ~(lp - 1);
                void* p = VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
                if (p != nullptr) {
                    ptr = static_cast<uint8_t*>(p);
                    bytes = rounded;
                    page_bytes = lp;
                    used_large_pages = true;
                    locked = true;
                    last_error = 0;
                    return true;
                }
                last_error = GetLastError();
            } else if (priv && lp > 0) {
                last_error = ERROR_ARITHMETIC_OVERFLOW;
            } else {
                last_error = st.priv_error;
            }
        }
        if (req_bytes > (std::numeric_limits<size_t>::max)() - 4095u) {
            last_error = ERROR_ARITHMETIC_OVERFLOW;
            return false;
        }
        const size_t rounded = (req_bytes + 4095u) & ~static_cast<size_t>(4095u);
        void* p = VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p == nullptr) {
            last_error = GetLastError();
            return false;
        }
        ptr = static_cast<uint8_t*>(p);
        bytes = rounded;
        page_bytes = 4096;
        used_large_pages = false;
        if (try_virtual_lock) {
            locked = (VirtualLock(ptr, bytes) != 0);
            if (!locked && last_error == 0) {
                last_error = GetLastError();
            }
        }
        return true;
#else
        (void)try_large_pages;
        (void)try_virtual_lock;
        return false;
#endif
    }

    void release() noexcept {
#if defined(_WIN32)
        if (ptr != nullptr) {
            if (locked && !used_large_pages) {
                (void)VirtualUnlock(ptr, bytes);
            }
            (void)VirtualFree(ptr, 0, MEM_RELEASE);
        }
#endif
        ptr = nullptr;
        bytes = 0;
        page_bytes = 4096;
        used_large_pages = false;
        locked = false;
    }

    ~AlignedArena() {
        release();
    }

    AlignedArena() = default;
    AlignedArena(const AlignedArena&) = delete;
    AlignedArena& operator=(const AlignedArena&) = delete;
};

using TaskFn = void (*)(void* ctx, uint32_t worker_id, uint32_t begin, uint32_t end);

struct alignas(kCacheLine) WorkerAck {
    std::atomic<uint64_t> done_epoch{0};
    uint8_t pad[kCacheLine - sizeof(std::atomic<uint64_t>)] = {};
};

struct alignas(kCacheLine) DispatchState {
    std::atomic<uint64_t> epoch{0};
    std::atomic<uint32_t> stop{0};
    uint32_t total_items = 0;
    uint32_t grain = 1;
    SplitMode mode = SplitMode::Weighted;
    uint32_t p_weight = 200;
    uint32_t e_weight = 100;
    TaskFn fn = nullptr;
    void* ctx = nullptr;
    uint32_t async_job = 0;
    uint8_t pad[kCacheLine - 52] = {};
};
static_assert(sizeof(DispatchState) == kCacheLine);
static_assert(sizeof(WorkerAck) == kCacheLine);

struct alignas(kCacheLine) SharedCursor {
    std::atomic<uint32_t> next{0};
    uint8_t pad[kCacheLine - sizeof(std::atomic<uint32_t>)] = {};
};
static_assert(sizeof(SharedCursor) == kCacheLine);

class HeteroSpinPool {
  public:
    static constexpr uint32_t kDefaultSpinIters = 8192u;

    HeteroSpinPool() = default;
    ~HeteroSpinPool() {
        shutdown();
    }

    HeteroSpinPool(const HeteroSpinPool&) = delete;
    HeteroSpinPool& operator=(const HeteroSpinPool&) = delete;

    bool init(
        PoolProfile profile = PoolProfile::HybridPhys,
        uint32_t p_weight = 200,
        uint32_t e_weight = 100,
        bool pin_caller = true,
        bool high_priority = false,
        uint32_t max_workers = 0,
        int leave = 0) noexcept {
        shutdown();
        detect_topology(topo_);
        worker_count_ = select_slots(topo_, profile, slots_, kMaxWorkers);
        worker_count_ = uint32_t(std::remove_if(slots_, slots_ + worker_count_, [&](const CoreSlot& s) { return left_alone(topo_, s, leave); }) - slots_);
        if (max_workers > 0 && max_workers < worker_count_) worker_count_ = max_workers;
        if (worker_count_ == 0) return false;
        p_weight_ = p_weight ? p_weight : 1u;
        e_weight_ = e_weight ? e_weight : 1u;
        state_.epoch.store(0, std::memory_order_relaxed);
        state_.stop.store(0, std::memory_order_relaxed);
        state_.async_job = 0;
        active_async_epoch_.store(0, std::memory_order_relaxed);
        sleeping_count_.store(0, std::memory_order_relaxed);
        done_waiters_.store(0, std::memory_order_relaxed);
        for (uint32_t i = 0; i < kMaxWorkers; ++i) {
            acks_[i].done_epoch.store(0, std::memory_order_relaxed);
        }
        if (pin_caller) {
            pin_current_thread(slots_[0].mask);
        }
#if defined(_WIN32)
        for (uint32_t i = 1; i < worker_count_; ++i) {
            args_[i].pool = this;
            args_[i].worker_id = i;
            args_[i].mask = slots_[i].mask;
            args_[i].high_priority = high_priority ? 1u : 0u;
            unsigned tid = 0;
            uintptr_t h = _beginthreadex(nullptr, 0, &HeteroSpinPool::thread_entry, &args_[i], 0, &tid);
            if (h == 0) {
                shutdown();
                return false;
            }
            handles_[i] = reinterpret_cast<HANDLE>(h);
        }
        while (ready_count_.load(std::memory_order_acquire) + 1u < worker_count_) {
            spin_pause();
        }
#else
        (void)high_priority;
        return false;
#endif
        initialized_ = true;
        return true;
    }

    void shutdown() noexcept {
        if (initialized_ && worker_count_ > 1) {
            wait_done();
        }
#if defined(_WIN32)
        if (worker_count_ > 1) {
            state_.stop.store(1u, std::memory_order_release);
            state_.async_job = 0;
            const uint64_t next_ep = state_.epoch.load(std::memory_order_relaxed) + 1ull;
            state_.epoch.store(next_ep, std::memory_order_seq_cst);
            wake_sleepers();
            for (uint32_t i = 1; i < worker_count_; ++i) {
                if (handles_[i] != nullptr) {
                    WaitForSingleObject(handles_[i], INFINITE);
                    CloseHandle(handles_[i]);
                    handles_[i] = nullptr;
                }
            }
        }
#endif
        worker_count_ = 0;
        ready_count_.store(0, std::memory_order_relaxed);
        active_async_epoch_.store(0, std::memory_order_relaxed);
        sleeping_count_.store(0, std::memory_order_relaxed);
        done_waiters_.store(0, std::memory_order_relaxed);
        initialized_ = false;
    }

    bool initialized() const noexcept { return initialized_; }
    uint64_t seat(uint32_t who) const noexcept { return slots_[who].mask; }
    uint32_t worker_count() const noexcept { return worker_count_; }
    const Topology& topology() const noexcept { return topo_; }
    const CoreSlot* slots() const noexcept { return slots_; }

    void set_weights(uint32_t p_weight, uint32_t e_weight) noexcept {
        p_weight_ = p_weight ? p_weight : 1u;
        e_weight_ = e_weight ? e_weight : 1u;
    }

    void set_spin_iters(uint32_t iters) noexcept {
        spin_iters_.store(iters, std::memory_order_relaxed);
    }

    void dispatch(
        uint32_t total_items,
        TaskFn fn,
        void* ctx,
        SplitMode mode = SplitMode::Weighted,
        uint32_t grain = 1) noexcept {
        if (!initialized_ || total_items == 0 || fn == nullptr || worker_count_ == 0) return;
        wait_done();
        if (worker_count_ == 1) {
            fn(ctx, 0, 0, total_items);
            return;
        }
        state_.total_items = total_items;
        state_.grain = grain ? grain : 1u;
        state_.mode = mode;
        state_.p_weight = p_weight_;
        state_.e_weight = e_weight_;
        state_.fn = fn;
        state_.ctx = ctx;
        state_.async_job = 0;
        if (mode == SplitMode::Dynamic) {
            cursor_.next.store(0, std::memory_order_relaxed);
        }
        const uint64_t ep = state_.epoch.load(std::memory_order_relaxed) + 1ull;
        state_.epoch.store(ep, std::memory_order_seq_cst);
        wake_sleepers();

        execute_worker(0, 0, worker_count_, slots_, total_items, state_.grain, mode, p_weight_, e_weight_, fn, ctx);

        const uint32_t max_spin = spin_iters_.load(std::memory_order_relaxed);
        for (uint32_t i = 1; i < worker_count_; ++i) {
            uint32_t spins = 0u;
            while (acks_[i].done_epoch.load(std::memory_order_acquire) < ep) {
                if (max_spin != 0u && ++spins >= max_spin) {
#if defined(_WIN32)
                    SwitchToThread();
#endif
                    spins = 0u;
                } else {
                    spin_pause();
                }
            }
        }
    }

    uint64_t submit_async(
        uint32_t total_items,
        TaskFn fn,
        void* ctx,
        SplitMode mode = SplitMode::Weighted,
        uint32_t grain = 1) noexcept {
        if (!initialized_ || total_items == 0 || fn == nullptr || worker_count_ == 0) return 0;
        wait_done();
        if (worker_count_ == 1) {
            fn(ctx, 0, 0, total_items);
            return 0;
        }
        state_.total_items = total_items;
        state_.grain = grain ? grain : 1u;
        state_.mode = mode;
        state_.p_weight = p_weight_;
        state_.e_weight = e_weight_;
        state_.fn = fn;
        state_.ctx = ctx;
        state_.async_job = 1u;
        if (mode == SplitMode::Dynamic) {
            cursor_.next.store(0, std::memory_order_relaxed);
        }
        const uint64_t ep = state_.epoch.load(std::memory_order_relaxed) + 1ull;
        active_async_epoch_.store(ep, std::memory_order_release);
        state_.epoch.store(ep, std::memory_order_seq_cst);
        wake_sleepers();
        return ep;
    }

    template <typename Fn>
    uint64_t submit_async(
        uint32_t total_items,
        Fn& fn,
        SplitMode mode = SplitMode::Weighted,
        uint32_t grain = 1) noexcept {
        auto thunk = [](void* p, uint32_t wid, uint32_t b, uint32_t e) {
            (*static_cast<Fn*>(p))(wid, b, e);
        };
        return submit_async(total_items, thunk, &fn, mode, grain);
    }

    bool is_done(uint64_t ticket = 0) const noexcept {
        const uint64_t target = ticket ? ticket : active_async_epoch_.load(std::memory_order_acquire);
        if (target == 0 || worker_count_ <= 1) return true;
        return all_workers_acked(target);
    }

    void wait_done(uint64_t ticket = 0) noexcept {
        const uint64_t target = ticket ? ticket : active_async_epoch_.load(std::memory_order_acquire);
        if (target == 0 || worker_count_ <= 1) return;
        const uint32_t spins = spin_iters_.load(std::memory_order_relaxed);
        for (uint32_t s = 0; s < spins; ++s) {
            if (all_workers_acked(target)) {
                clear_active_epoch(target);
                return;
            }
            spin_pause();
        }
        if (!all_workers_acked(target)) {
            done_waiters_.fetch_add(1u, std::memory_order_seq_cst);
            if (!all_workers_acked(target)) {
                std::unique_lock<std::mutex> lk(done_mu_);
                done_cv_.wait(lk, [&] { return all_workers_acked(target); });
            }
            done_waiters_.fetch_sub(1u, std::memory_order_release);
        }
        clear_active_epoch(target);
    }

    template <typename Fn>
    void parallel_for(
        uint32_t total_items,
        Fn&& fn,
        SplitMode mode = SplitMode::Weighted,
        uint32_t grain = 1) noexcept {
        auto thunk = [](void* p, uint32_t wid, uint32_t b, uint32_t e) {
            (*static_cast<Fn*>(p))(wid, b, e);
        };
        dispatch(total_items, thunk, &fn, mode, grain);
    }

  private:
    struct WorkerArg {
        HeteroSpinPool* pool = nullptr;
        uint32_t worker_id = 0;
        uint64_t mask = 0;
        uint32_t high_priority = 0;
    };

    bool all_workers_acked(uint64_t target) const noexcept {
        for (uint32_t i = 1; i < worker_count_; ++i) {
            if (acks_[i].done_epoch.load(std::memory_order_acquire) < target) return false;
        }
        return true;
    }

    void clear_active_epoch(uint64_t target) noexcept {
        uint64_t cur = active_async_epoch_.load(std::memory_order_acquire);
        while (cur != 0 && cur <= target && !active_async_epoch_.compare_exchange_weak(cur, 0, std::memory_order_release, std::memory_order_acquire)) {
        }
    }

    void wake_sleepers() noexcept {
        if (sleeping_count_.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(idle_mu_);
            idle_cv_.notify_all();
        }
    }

    void execute_worker(
        uint32_t wid,
        uint32_t part_wid,
        uint32_t part_count,
        const CoreSlot* part_slots,
        uint32_t total_items,
        uint32_t grain,
        SplitMode mode,
        uint32_t p_weight,
        uint32_t e_weight,
        TaskFn fn,
        void* ctx) noexcept {
        if (mode == SplitMode::Dynamic) {
            for (;;) {
                const uint32_t b = cursor_.next.fetch_add(grain, std::memory_order_relaxed);
                if (b >= total_items) break;
                const uint32_t e = (b + grain <= total_items) ? (b + grain) : total_items;
                fn(ctx, wid, b, e);
            }
            return;
        }
        ChunkRange r{};
        if (mode == SplitMode::Equal) {
            const uint32_t b = static_cast<uint32_t>((static_cast<uint64_t>(total_items) * part_wid) / part_count);
            const uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(total_items) * (part_wid + 1u)) / part_count);
            r = ChunkRange{b, e};
        } else {
            r = compute_weighted_range(total_items, part_wid, part_count, part_slots, p_weight, e_weight);
        }
        if (r.begin < r.end) {
            fn(ctx, wid, r.begin, r.end);
        }
    }

    void worker_loop(uint32_t wid, uint64_t mask, uint32_t high_priority) noexcept {
        pin_current_thread(mask);
#if defined(_WIN32)
        if (high_priority) {
            (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        }
#else
        (void)high_priority;
#endif
        ready_count_.fetch_add(1u, std::memory_order_release);
        uint64_t seen = 0;
        for (;;) {
            uint64_t ep = state_.epoch.load(std::memory_order_acquire);
            if (ep == seen) {
                const uint32_t spins = spin_iters_.load(std::memory_order_relaxed);
                for (uint32_t s = 0; s < spins; ++s) {
                    spin_pause();
                    ep = state_.epoch.load(std::memory_order_acquire);
                    if (ep != seen) break;
                }
            }
            if (ep == seen) {
                sleeping_count_.fetch_add(1u, std::memory_order_seq_cst);
                ep = state_.epoch.load(std::memory_order_acquire);
                if (ep == seen) {
                    std::unique_lock<std::mutex> lk(idle_mu_);
                    idle_cv_.wait(lk, [&] { return state_.epoch.load(std::memory_order_acquire) != seen; });
                    ep = state_.epoch.load(std::memory_order_acquire);
                }
                sleeping_count_.fetch_sub(1u, std::memory_order_release);
            }
            seen = ep;
            if (state_.stop.load(std::memory_order_acquire) != 0u) {
                acks_[wid].done_epoch.store(ep, std::memory_order_seq_cst);
                if (done_waiters_.load(std::memory_order_seq_cst) > 0u) {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    done_cv_.notify_all();
                }
                return;
            }
            const bool is_async = (state_.async_job != 0u);
            if (is_async) {
                execute_worker(
                    wid,
                    wid - 1u,
                    worker_count_ - 1u,
                    slots_ + 1,
                    state_.total_items,
                    state_.grain,
                    state_.mode,
                    state_.p_weight,
                    state_.e_weight,
                    state_.fn,
                    state_.ctx);
                acks_[wid].done_epoch.store(ep, std::memory_order_seq_cst);
                if (done_waiters_.load(std::memory_order_seq_cst) > 0u) {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    done_cv_.notify_all();
                }
            } else {
                execute_worker(
                    wid,
                    wid,
                    worker_count_,
                    slots_,
                    state_.total_items,
                    state_.grain,
                    state_.mode,
                    state_.p_weight,
                    state_.e_weight,
                    state_.fn,
                    state_.ctx);
                acks_[wid].done_epoch.store(ep, std::memory_order_release);
            }
        }
    }

#if defined(_WIN32)
    static unsigned __stdcall thread_entry(void* p) noexcept {
        const WorkerArg* a = static_cast<const WorkerArg*>(p);
        a->pool->worker_loop(a->worker_id, a->mask, a->high_priority);
        return 0;
    }
    HANDLE handles_[kMaxWorkers] = {};
#endif

    Topology topo_{};
    CoreSlot slots_[kMaxWorkers] = {};
    WorkerArg args_[kMaxWorkers] = {};
    alignas(kCacheLine) DispatchState state_{};
    alignas(kCacheLine) SharedCursor cursor_{};
    alignas(kCacheLine) WorkerAck acks_[kMaxWorkers] = {};
    alignas(kCacheLine) std::atomic<uint32_t> ready_count_{0};
    alignas(kCacheLine) std::atomic<uint64_t> active_async_epoch_{0};
    std::atomic<uint32_t> sleeping_count_{0};
    std::atomic<uint32_t> done_waiters_{0};
    std::atomic<uint32_t> spin_iters_{kDefaultSpinIters};
    std::mutex idle_mu_;
    std::condition_variable idle_cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    uint32_t worker_count_ = 0;
    uint32_t p_weight_ = 200;
    uint32_t e_weight_ = 100;
    bool initialized_ = false;
};

}
