#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#if !defined(FORGE_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#ifndef FORGE_HOST_ONLY
#define FORGE_HOST_ONLY 1
#endif
#endif

#if !defined(FORGE_HOST_ONLY)
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "store.hpp"

namespace forge {

enum class HostPinMode : int {
    VirtualAllocRegister = 0,
    HipHostMalloc = 1,
    PinnedAuto = 2
};

struct HipCardConfig {
    int device_id = 0;
    int card_slots = 0;
    size_t staging_slots = 8;
    size_t staging_bytes = 0;
    double link_gbs = 26.5;
    void* streams[2] = {};
};

struct HipMoverConfig {
    std::vector<HipCardConfig> cards;
    std::array<size_t, 2> plane_bytes{0, 0};
    int planes = 1;
    HostPinMode pin_mode = HostPinMode::VirtualAllocRegister;
    bool high_priority_streams = true;
    size_t max_pinned_bytes = 512ull << 20;
    bool alloc_device_slots = true;
    double mock_base_latency_us = 0.0;
};

struct CopyStreamStats {
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    uint64_t h2d_copies = 0;
    uint64_t d2h_copies = 0;
    uint64_t ring_waits = 0;
    int h2d_priority = 0;
    int d2h_priority = 0;
    int least_priority = 0;
    int greatest_priority = 0;
    size_t pinned_bytes = 0;
    size_t staging_slots = 0;
    HostPinMode effective_pin_mode = HostPinMode::VirtualAllocRegister;
};

#if defined(FORGE_HOST_ONLY)

struct MockStream;
struct MockEvent {
    std::atomic<bool> ready{true};
    std::mutex mu;
    std::condition_variable cv;
    uint64_t expected_seq = 0;
    uint64_t completed_seq = 0;
    uint64_t mark_pending() {
        std::lock_guard<std::mutex> lk(mu);
        ++expected_seq;
        ready.store(false, std::memory_order_release);
        return expected_seq;
    }
    void mark_ready(uint64_t token) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (token > completed_seq) completed_seq = token;
            if (completed_seq >= expected_seq) ready.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return ready.load(std::memory_order_acquire); });
    }
};

struct MockTask {
    std::function<void()> fn;
    std::vector<std::shared_ptr<MockEvent>> wait_events;
    std::shared_ptr<MockEvent> signal_event;
    uint64_t signal_token = 0;
    std::chrono::nanoseconds delay{0};
};

struct MockStream {
    int device_id = 0;
    int priority = 0;
    unsigned int flags = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<MockTask> queue;
    bool stop = false;
    std::thread worker;

    MockStream(int dev, unsigned int f, int prio) : device_id(dev), priority(prio), flags(f) {
        worker = std::thread([this] { run(); });
    }
    ~MockStream() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }
    void push(MockTask task) {
        {
            std::lock_guard<std::mutex> lk(mu);
            queue.push_back(std::move(task));
        }
        cv.notify_one();
    }
    void sync() {
        auto ev = std::make_shared<MockEvent>();
        const uint64_t tok = ev->mark_pending();
        push({{}, {}, ev, tok, std::chrono::nanoseconds{0}});
        ev->wait();
    }

  private:
    void run() {
        for (;;) {
            MockTask task;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !queue.empty(); });
                if (stop && queue.empty()) return;
                task = std::move(queue.front());
                queue.pop_front();
            }
            for (const auto& ev : task.wait_events) {
                if (ev) ev->wait();
            }
            if (task.delay.count() > 0) {
                std::this_thread::sleep_for(task.delay);
            }
            if (task.fn) task.fn();
            if (task.signal_event) task.signal_event->mark_ready(task.signal_token);
        }
    }
};

using HipStreamHandle = MockStream*;
using HipEventHandle = std::shared_ptr<MockEvent>;

class HipBackend {
  public:
    static constexpr bool kIsMock = true;

    explicit HipBackend(size_t pin_cap_bytes = 0, double mock_base_latency_us = 0.0)
        : pin_cap_(pin_cap_bytes), base_latency_us_(mock_base_latency_us) {}

    void set_device(int dev) { current_device_.store(dev, std::memory_order_relaxed); }
    int current_device() const { return current_device_.load(std::memory_order_relaxed); }

    void set_device_bandwidth(int dev, double gbs) {
        std::lock_guard<std::mutex> lk(mu_);
        dev_gbs_[dev] = gbs;
    }

    void set_pin_cap(size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        pin_cap_ = bytes;
    }

    void set_fail_va_register(bool fail) {
        std::lock_guard<std::mutex> lk(mu_);
        fail_va_register_ = fail;
    }

    void set_mock_latency_us(double us) {
        std::lock_guard<std::mutex> lk(mu_);
        base_latency_us_ = us;
    }

    void get_stream_priority_range(int* least, int* greatest) const {
        if (least) *least = 0;
        if (greatest) *greatest = -1;
    }

    HipStreamHandle create_stream(unsigned int flags, int priority) {
        auto* s = new MockStream(current_device_, flags, priority);
        std::lock_guard<std::mutex> lk(mu_);
        stream_priorities_.push_back({current_device_, priority});
        return s;
    }

    void destroy_stream(HipStreamHandle s) { delete s; }

    void sync_stream(HipStreamHandle s) {
        if (s) s->sync();
    }

    HipEventHandle create_event() { return std::make_shared<MockEvent>(); }

    void destroy_event(HipEventHandle&) {}

    void record_event(HipEventHandle& ev, HipStreamHandle s) {
        if (!ev) ev = std::make_shared<MockEvent>();
        const uint64_t tok = ev->mark_pending();
        if (!s) {
            ev->mark_ready(tok);
            return;
        }
        s->push({{}, {}, ev, tok, std::chrono::nanoseconds{0}});
    }

    void stream_wait_event(HipStreamHandle s, const HipEventHandle& ev) {
        if (!s || !ev) return;
        s->push({{}, {ev}, nullptr, 0, std::chrono::nanoseconds{0}});
    }

    bool event_ready(const HipEventHandle& ev) const {
        return !ev || ev->ready.load(std::memory_order_acquire);
    }

    void wait_event(const HipEventHandle& ev) const {
        if (ev) ev->wait();
    }

    void* alloc_device(size_t bytes) {
        const size_t n = std::max<size_t>(1, bytes);
        void* p = _aligned_malloc(n, 4096);
        if (!p) throw std::runtime_error("mock device alloc failed");
        std::lock_guard<std::mutex> lk(mu_);
        dev_allocs_[p] = n;
        total_dev_bytes_ += n;
        return p;
    }

    void free_device(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = dev_allocs_.find(p);
        if (it != dev_allocs_.end()) {
            total_dev_bytes_ -= it->second;
            dev_allocs_.erase(it);
        }
        _aligned_free(p);
    }

    void* alloc_host_malloc(size_t bytes) {
        const size_t n = std::max<size_t>(1, bytes);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pin_cap_ > 0 && pinned_bytes_ + n > pin_cap_) return nullptr;
            pinned_bytes_ += n;
            peak_pinned_bytes_ = std::max(peak_pinned_bytes_, pinned_bytes_);
        }
        void* p = _aligned_malloc(n, 4096);
        if (!p) {
            std::lock_guard<std::mutex> lk(mu_);
            pinned_bytes_ -= n;
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu_);
        host_mallocs_[p] = n;
        return p;
    }

    void free_host_malloc(void* p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = host_mallocs_.find(p);
        if (it != host_mallocs_.end()) {
            pinned_bytes_ -= it->second;
            host_mallocs_.erase(it);
        }
        _aligned_free(p);
    }

    bool host_register(void* ptr, size_t bytes) {
        if (!ptr || !bytes) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (fail_va_register_) return false;
        if (pin_cap_ > 0 && pinned_bytes_ + bytes > pin_cap_) return false;
        registered_[ptr] = bytes;
        pinned_bytes_ += bytes;
        peak_pinned_bytes_ = std::max(peak_pinned_bytes_, pinned_bytes_);
        return true;
    }

    void host_unregister(void* ptr) {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = registered_.find(ptr);
        if (it != registered_.end()) {
            pinned_bytes_ -= it->second;
            registered_.erase(it);
        }
    }

    void memcpy_h2d_async(void* dst, const void* src, size_t bytes, HipStreamHandle s) {
        submit_copy(dst, src, bytes, s, true);
    }

    void memcpy_d2h_async(void* dst, const void* src, size_t bytes, HipStreamHandle s) {
        submit_copy(dst, src, bytes, s, false);
    }

    void memcpy_d2d_async(void* dst, const void* src, size_t bytes, HipStreamHandle s) {
        submit_copy(dst, src, bytes, s, true);
    }

    size_t pinned_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pinned_bytes_;
    }

    size_t peak_pinned_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return peak_pinned_bytes_;
    }

    size_t registered_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return registered_.size();
    }

    size_t host_malloc_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return host_mallocs_.size();
    }

    size_t device_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_dev_bytes_;
    }

    std::vector<std::pair<int, int>> stream_priorities() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stream_priorities_;
    }

  private:
    void submit_copy(void* dst, const void* src, size_t bytes, HipStreamHandle s, bool is_h2d) {
        double delay_ns = 0.0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (base_latency_us_ > 0.0) {
                const int dev = s ? s->device_id : current_device_.load(std::memory_order_relaxed);
                const auto it = dev_gbs_.find(dev);
                const double gbs = (it != dev_gbs_.end() && it->second > 0.0) ? it->second : 26.5;
                delay_ns = base_latency_us_ * 1000.0 + double(bytes) / gbs;
            }
            if (is_h2d) h2d_ops_ += 1;
            else d2h_ops_ += 1;
        }
        if (!s) {
            if (bytes > 0) std::memcpy(dst, src, bytes);
            return;
        }
        s->push({[dst, src, bytes] {
                     if (bytes > 0) std::memcpy(dst, src, bytes);
                 },
                 {},
                 nullptr,
                 0,
                 std::chrono::nanoseconds(int64_t(delay_ns))});
    }

    std::atomic<int> current_device_{0};
    size_t pin_cap_ = 0;
    double base_latency_us_ = 0.0;
    bool fail_va_register_ = false;
    mutable std::mutex mu_;
    size_t pinned_bytes_ = 0;
    size_t peak_pinned_bytes_ = 0;
    size_t total_dev_bytes_ = 0;
    uint64_t h2d_ops_ = 0;
    uint64_t d2h_ops_ = 0;
    std::unordered_map<int, double> dev_gbs_;
    std::unordered_map<void*, size_t> dev_allocs_;
    std::unordered_map<void*, size_t> host_mallocs_;
    std::unordered_map<void*, size_t> registered_;
    std::vector<std::pair<int, int>> stream_priorities_;
};

#else

using HipStreamHandle = hipStream_t;
using HipEventHandle = hipEvent_t;

class HipBackend {
  public:
    static constexpr bool kIsMock = false;

    explicit HipBackend(size_t pin_cap_bytes = 0, double = 0.0) : pin_cap_(pin_cap_bytes) {}

    static void check(hipError_t err, const char* what) {
        if (err != hipSuccess) {
            throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
        }
    }

    void set_device(int dev) { check(hipSetDevice(dev), "hipSetDevice"); }

    void set_device_bandwidth(int, double) {}

    void get_stream_priority_range(int* least, int* greatest) const {
        int l = 0, g = 0;
        check(hipDeviceGetStreamPriorityRange(&l, &g), "hipDeviceGetStreamPriorityRange");
        if (least) *least = l;
        if (greatest) *greatest = g;
    }

    HipStreamHandle create_stream(unsigned int flags, int priority) {
        hipStream_t s = nullptr;
        check(hipStreamCreateWithPriority(&s, flags, priority), "hipStreamCreateWithPriority");
        return s;
    }

    void destroy_stream(HipStreamHandle s) {
        if (s) (void) hipStreamDestroy(s);
    }

    void sync_stream(HipStreamHandle s) {
        if (s) check(hipStreamSynchronize(s), "hipStreamSynchronize");
    }

    HipEventHandle create_event() {
        hipEvent_t ev = nullptr;
        check(hipEventCreateWithFlags(&ev, hipEventDisableTiming), "hipEventCreateWithFlags");
        return ev;
    }

    void destroy_event(HipEventHandle& ev) {
        if (ev) {
            (void) hipEventDestroy(ev);
            ev = nullptr;
        }
    }

    void record_event(HipEventHandle& ev, HipStreamHandle s) {
        check(hipEventRecord(ev, s), "hipEventRecord");
    }

    void stream_wait_event(HipStreamHandle s, const HipEventHandle& ev) {
        if (s && ev) check(hipStreamWaitEvent(s, ev, 0), "hipStreamWaitEvent");
    }

    bool event_ready(const HipEventHandle& ev) const {
        if (!ev) return true;
        const hipError_t rc = hipEventQuery(ev);
        if (rc == hipSuccess) return true;
        if (rc == hipErrorNotReady) return false;
        check(rc, "hipEventQuery");
        return false;
    }

    void wait_event(const HipEventHandle& ev) const {
        if (ev) check(hipEventSynchronize(ev), "hipEventSynchronize");
    }

    void* alloc_device(size_t bytes) {
        void* p = nullptr;
        check(hipMalloc(&p, std::max<size_t>(1, bytes)), "hipMalloc");
        return p;
    }

    void free_device(void* p) {
        if (p) (void) hipFree(p);
    }

    void* alloc_host_malloc(size_t bytes) {
        const size_t n = std::max<size_t>(1, bytes);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pin_cap_ > 0 && pinned_bytes_ + n > pin_cap_) return nullptr;
            pinned_bytes_ += n;
        }
        void* p = nullptr;
        if (hipHostMalloc(&p, n, hipHostMallocDefault | hipHostMallocPortable) != hipSuccess) {
            std::lock_guard<std::mutex> lk(mu_);
            pinned_bytes_ -= n;
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu_);
        host_mallocs_[p] = n;
        return p;
    }

    void free_host_malloc(void* p) {
        if (!p) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = host_mallocs_.find(p);
            if (it != host_mallocs_.end()) {
                pinned_bytes_ -= it->second;
                host_mallocs_.erase(it);
            }
        }
        (void) hipHostFree(p);
    }

    bool host_register(void* ptr, size_t bytes) {
        if (!ptr || !bytes) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pin_cap_ > 0 && pinned_bytes_ + bytes > pin_cap_) return false;
            pinned_bytes_ += bytes;
        }
        if (hipHostRegister(ptr, bytes, hipHostRegisterDefault | hipHostRegisterPortable) != hipSuccess) {
            std::lock_guard<std::mutex> lk(mu_);
            pinned_bytes_ -= bytes;
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        registered_[ptr] = bytes;
        return true;
    }

    void host_unregister(void* ptr) {
        if (!ptr) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = registered_.find(ptr);
            if (it != registered_.end()) {
                pinned_bytes_ -= it->second;
                registered_.erase(it);
            }
        }
        (void) hipHostUnregister(ptr);
    }

    void memcpy_h2d_async(void* dst, const void* src, size_t bytes, HipStreamHandle s) {
        if (bytes > 0) check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, s), "hipMemcpyAsync H2D");
    }

    void memcpy_d2h_async(void* dst, const void* src, size_t bytes, HipStreamHandle s) {
        if (bytes > 0) check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, s), "hipMemcpyAsync D2H");
    }

    void memcpy_d2d_async(void* dst, const void* src, size_t bytes, HipStreamHandle s) {
        if (bytes > 0) check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, s), "hipMemcpyAsync D2D");
    }

    size_t pinned_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pinned_bytes_;
    }

  private:
    size_t pin_cap_ = 0;
    mutable std::mutex mu_;
    size_t pinned_bytes_ = 0;
    std::unordered_map<void*, size_t> host_mallocs_;
    std::unordered_map<void*, size_t> registered_;
};

#endif

class PinnedHostBuf {
  public:
    PinnedHostBuf() = default;

    PinnedHostBuf(HipBackend& backend, size_t bytes, HostPinMode mode) : backend_(&backend), bytes_(align4k(bytes)) {
        if (bytes_ == 0) return;
        auto try_va = [&]() -> bool {
            void* p = VirtualAlloc(nullptr, bytes_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!p) return false;
            std::memset(p, 0, bytes_);
            if (!backend_->host_register(p, bytes_)) {
                VirtualFree(p, 0, MEM_RELEASE);
                return false;
            }
            ptr_ = static_cast<uint8_t*>(p);
            is_va_ = true;
            effective_mode_ = HostPinMode::VirtualAllocRegister;
            return true;
        };
        auto try_hm = [&]() -> bool {
            void* p = backend_->alloc_host_malloc(bytes_);
            if (!p) return false;
            ptr_ = static_cast<uint8_t*>(p);
            is_va_ = false;
            effective_mode_ = HostPinMode::HipHostMalloc;
            return true;
        };

        bool ok = false;
        if (mode == HostPinMode::VirtualAllocRegister) {
            ok = try_va();
        } else if (mode == HostPinMode::HipHostMalloc) {
            ok = try_hm();
        } else {
            ok = try_va();
            if (!ok) ok = try_hm();
        }
        if (!ok) throw std::runtime_error("failed to allocate pinned staging buffer of " + std::to_string(bytes_) + " bytes");
    }

    PinnedHostBuf(const PinnedHostBuf&) = delete;
    PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;

    PinnedHostBuf(PinnedHostBuf&& o) noexcept
        : backend_(o.backend_), ptr_(o.ptr_), bytes_(o.bytes_), is_va_(o.is_va_), effective_mode_(o.effective_mode_) {
        o.backend_ = nullptr;
        o.ptr_ = nullptr;
        o.bytes_ = 0;
    }

    PinnedHostBuf& operator=(PinnedHostBuf&& o) noexcept {
        if (this != &o) {
            reset();
            backend_ = o.backend_;
            ptr_ = o.ptr_;
            bytes_ = o.bytes_;
            is_va_ = o.is_va_;
            effective_mode_ = o.effective_mode_;
            o.backend_ = nullptr;
            o.ptr_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }

    ~PinnedHostBuf() { reset(); }

    void reset() {
        if (ptr_ && backend_) {
            if (is_va_) {
                backend_->host_unregister(ptr_);
                VirtualFree(ptr_, 0, MEM_RELEASE);
            } else {
                backend_->free_host_malloc(ptr_);
            }
        }
        ptr_ = nullptr;
        bytes_ = 0;
        backend_ = nullptr;
    }

    uint8_t* data() const { return ptr_; }
    size_t size() const { return bytes_; }
    HostPinMode effective_mode() const { return effective_mode_; }

  private:
    static size_t align4k(size_t n) {
        if (n > (std::numeric_limits<size_t>::max)() - 4095ull) {
            throw std::overflow_error("PinnedHostBuf size overflow");
        }
        return n ? ((n + 4095ull) & ~4095ull) : 0;
    }
    HipBackend* backend_ = nullptr;
    uint8_t* ptr_ = nullptr;
    size_t bytes_ = 0;
    bool is_va_ = false;
    HostPinMode effective_mode_ = HostPinMode::VirtualAllocRegister;
};

class HipCopyEngine {
  public:
    struct StageTicket {
        int card_idx = -1;
        int slot_idx = -1;
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        HipEventHandle event{};
    };

    explicit HipCopyEngine(const HipMoverConfig& cfg)
        : backend_(cfg.max_pinned_bytes, cfg.mock_base_latency_us),
          max_pinned_bytes_(cfg.max_pinned_bytes),
          pin_mode_(cfg.pin_mode),
          high_priority_(cfg.high_priority_streams) {
        if (cfg.cards.empty()) throw std::invalid_argument("HipCopyEngine requires at least one card");
        const size_t default_slot_bytes = std::max<size_t>(4096, std::max(cfg.plane_bytes[0], cfg.plane_bytes[1]));
        cards_.reserve(cfg.cards.size());
        size_t budget_left = max_pinned_bytes_;
        for (size_t i = 0; i < cfg.cards.size(); ++i) {
            const HipCardConfig& cc = cfg.cards[i];
            auto card = std::make_unique<CardState>();
            card->device_id = cc.device_id;
            card->slots_cap = std::max<size_t>(1, cc.staging_slots);
            card->slot_bytes = cc.staging_bytes > 0 ? ((cc.staging_bytes + 4095ull) & ~4095ull) : ((default_slot_bytes + 4095ull) & ~4095ull);
            card->link_gbs = cc.link_gbs;
            backend_.set_device(cc.device_id);
            backend_.set_device_bandwidth(cc.device_id, cc.link_gbs);
            backend_.get_stream_priority_range(&card->stats.least_priority, &card->stats.greatest_priority);
            const int prio = high_priority_ ? card->stats.greatest_priority : card->stats.least_priority;
            card->stats.h2d_priority = prio;
            card->stats.d2h_priority = prio;
            card->h2d_stream = cc.streams[0] ? static_cast<HipStreamHandle>(cc.streams[0]) : backend_.create_stream(1u, prio);
            card->d2h_stream = cc.streams[1] ? static_cast<HipStreamHandle>(cc.streams[1]) : backend_.create_stream(1u, prio);
            const size_t ring_bytes = card->slots_cap * card->slot_bytes;
            if (max_pinned_bytes_ > 0 && ring_bytes > budget_left) {
                const size_t shrunk = budget_left / card->slot_bytes;
                if (shrunk == 0) {
                    throw std::runtime_error("pinned staging cap too small for card " + std::to_string(cc.device_id));
                }
                card->slots_cap = shrunk;
            }
            const size_t actual_bytes = card->slots_cap * card->slot_bytes;
            card->staging = PinnedHostBuf(backend_, actual_bytes, pin_mode_);
            card->stats.pinned_bytes = card->staging.size();
            card->stats.staging_slots = card->slots_cap;
            card->stats.effective_pin_mode = card->staging.effective_mode();
            total_pinned_bytes_ += card->staging.size();
            if (max_pinned_bytes_ > 0) budget_left = (budget_left > card->staging.size()) ? (budget_left - card->staging.size()) : 0;
            card->stage_events.resize(card->slots_cap);
            for (size_t s = 0; s < card->slots_cap; ++s) {
                card->stage_events[s] = backend_.create_event();
                card->free_slots.push_back(int(card->slots_cap - 1 - s));
            }
            cards_.push_back(std::move(card));
        }
    }

    HipCopyEngine(const HipCopyEngine&) = delete;
    HipCopyEngine& operator=(const HipCopyEngine&) = delete;

    ~HipCopyEngine() {
        for (auto& c : cards_) {
            backend_.set_device(c->device_id);
            backend_.sync_stream(c->h2d_stream);
            backend_.sync_stream(c->d2h_stream);
            for (auto& ev : c->stage_events) backend_.destroy_event(ev);
            if (c->d2h_stream != c->h2d_stream) backend_.destroy_stream(c->d2h_stream);
            backend_.destroy_stream(c->h2d_stream);
            c->staging.reset();
        }
    }

    int card_count() const { return int(cards_.size()); }
    size_t total_pinned_bytes() const { return total_pinned_bytes_; }
    size_t max_pinned_bytes() const { return max_pinned_bytes_; }
    size_t staging_slot_bytes(int card_idx) const { return cards_.at(size_t(card_idx))->slot_bytes; }
    size_t staging_slot_count(int card_idx) const { return cards_.at(size_t(card_idx))->slots_cap; }
    int h2d_priority(int card_idx) const { return cards_.at(size_t(card_idx))->stats.h2d_priority; }
    int d2h_priority(int card_idx) const { return cards_.at(size_t(card_idx))->stats.d2h_priority; }
    double link_gbs(int card_idx) const { return cards_.at(size_t(card_idx))->link_gbs; }

    HipBackend& backend() { return backend_; }
    const HipBackend& backend() const { return backend_; }

    HipStreamHandle h2d_stream(int card_idx) const { return cards_.at(size_t(card_idx))->h2d_stream; }
    HipStreamHandle d2h_stream(int card_idx) const { return cards_.at(size_t(card_idx))->d2h_stream; }

    void* alloc_device(int card_idx, size_t bytes) {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        return backend_.alloc_device(bytes);
    }

    void free_device(int card_idx, void* ptr) {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        backend_.free_device(ptr);
    }

    HipEventHandle create_event(int card_idx) {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        return backend_.create_event();
    }

    void destroy_event(int card_idx, HipEventHandle& ev) {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        backend_.destroy_event(ev);
    }

    bool event_ready(int card_idx, const HipEventHandle& ev) {
        auto& c = *cards_.at(size_t(card_idx));
        backend_.set_device(c.device_id);
        return backend_.event_ready(ev);
    }

    void wait_event(int card_idx, const HipEventHandle& ev) {
        auto& c = *cards_.at(size_t(card_idx));
        backend_.set_device(c.device_id);
        backend_.wait_event(ev);
    }

    void wait_event_on_h2d(int card_idx, const HipEventHandle& ev) {
        if (!ev) return;
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        backend_.stream_wait_event(c.h2d_stream, ev);
    }

    void sync_card(int card_idx) {
        auto& c = *cards_.at(size_t(card_idx));
        backend_.set_device(c.device_id);
        backend_.sync_stream(c.h2d_stream);
        backend_.sync_stream(c.d2h_stream);
    }

    StageTicket acquire_stage(int card_idx) {
        StageTicket t;
        acquire_stages(card_idx, {&t, 1});
        return t;
    }

    void acquire_stages(int card_idx, std::span<StageTicket> out) {
        auto& c = *cards_.at(size_t(card_idx));
        if (out.size() > c.slots_cap) throw std::runtime_error("more staging slots asked for at once than card " + std::to_string(c.device_id) + " has");
        std::unique_lock<std::mutex> lk(c.mu);
        for (;;) {
            reclaim_stages_locked(c);
            if (c.free_slots.size() >= out.size()) break;
            c.stats.ring_waits += 1;
            if (!c.pending_stages.empty()) {
                HipEventHandle ev = c.pending_stages.front().event;
                lk.unlock();
                backend_.set_device(c.device_id);
                backend_.wait_event(ev);
                lk.lock();
                continue;
            }
            c.cv.wait(lk, [&] { return c.free_slots.size() >= out.size() || !c.pending_stages.empty(); });
        }
        for (StageTicket& t : out) t = take_stage_locked(c, card_idx);
    }

    std::optional<StageTicket> try_acquire_stage(int card_idx) {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        reclaim_stages_locked(c);
        if (c.free_slots.empty()) return std::nullopt;
        return take_stage_locked(c, card_idx);
    }

    void release_stage(StageTicket& ticket) {
        if (ticket.card_idx < 0 || ticket.slot_idx < 0) return;
        auto& c = *cards_.at(size_t(ticket.card_idx));
        {
            std::lock_guard<std::mutex> lk(c.mu);
            c.free_slots.push_back(ticket.slot_idx);
        }
        c.cv.notify_all();
        ticket = {};
    }

    void submit_h2d(int card_idx, void* dev_dst, const void* pinned_src, size_t bytes, HipEventHandle& done_ev, const HipEventHandle& wait_ev = {}) {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        if (wait_ev) backend_.stream_wait_event(c.h2d_stream, wait_ev);
        backend_.memcpy_h2d_async(dev_dst, pinned_src, bytes, c.h2d_stream);
        backend_.record_event(done_ev, c.h2d_stream);
        c.stats.h2d_bytes += bytes;
        c.stats.h2d_copies += 1;
    }

    void submit_h2d_managed(int card_idx, void* dev_dst, StageTicket& ticket, size_t bytes, HipEventHandle& done_ev, const HipEventHandle& wait_ev = {}) {
        auto& c = *cards_.at(size_t(card_idx));
        const int slot_idx = ticket.slot_idx;
        {
            std::lock_guard<std::mutex> lk(c.mu);
            backend_.set_device(c.device_id);
            if (wait_ev) backend_.stream_wait_event(c.h2d_stream, wait_ev);
            backend_.memcpy_h2d_async(dev_dst, ticket.ptr, bytes, c.h2d_stream);
            HipEventHandle& stage_ev = c.stage_events[size_t(slot_idx)];
            backend_.record_event(stage_ev, c.h2d_stream);
            if (done_ev) backend_.record_event(done_ev, c.h2d_stream);
            c.pending_stages.push_back({slot_idx, stage_ev});
            c.stats.h2d_bytes += bytes;
            c.stats.h2d_copies += 1;
        }
        c.cv.notify_all();
        ticket = {};
    }

    void submit_d2h(int card_idx, void* pinned_dst, const void* dev_src, size_t bytes, HipEventHandle& done_ev, const HipEventHandle& wait_ev = {}) {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        if (wait_ev) backend_.stream_wait_event(c.d2h_stream, wait_ev);
        backend_.memcpy_d2h_async(pinned_dst, dev_src, bytes, c.d2h_stream);
        backend_.record_event(done_ev, c.d2h_stream);
        c.stats.d2h_bytes += bytes;
        c.stats.d2h_copies += 1;
    }

    void upload_chunked_async(int card_idx, void* dev_dst, const void* host_src, size_t bytes, HipEventHandle& final_ev, const HipEventHandle& wait_ev = {}) {
        if (bytes == 0) {
            auto& c = *cards_.at(size_t(card_idx));
            std::lock_guard<std::mutex> lk(c.mu);
            backend_.set_device(c.device_id);
            if (wait_ev) backend_.stream_wait_event(c.h2d_stream, wait_ev);
            backend_.record_event(final_ev, c.h2d_stream);
            return;
        }
        const uint8_t* src = static_cast<const uint8_t*>(host_src);
        uint8_t* dst = static_cast<uint8_t*>(dev_dst);
        size_t off = 0;
        bool first = true;
        while (off < bytes) {
            StageTicket t = acquire_stage(card_idx);
            const size_t n = std::min(t.bytes, bytes - off);
            std::memcpy(t.ptr, src + off, n);
            HipEventHandle no_ev{};
            submit_h2d_managed(card_idx, dst + off, t, n, no_ev, first ? wait_ev : HipEventHandle{});
            first = false;
            off += n;
        }
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        backend_.set_device(c.device_id);
        backend_.record_event(final_ev, c.h2d_stream);
    }

    void upload_sync(int card_idx, void* dev_dst, const void* host_src, size_t bytes) {
        HipEventHandle ev = create_event(card_idx);
        upload_chunked_async(card_idx, dev_dst, host_src, bytes, ev);
        wait_event(card_idx, ev);
        destroy_event(card_idx, ev);
    }

    void download_sync(int card_idx, void* host_dst, const void* dev_src, size_t bytes) {
        uint8_t* dst = static_cast<uint8_t*>(host_dst);
        const uint8_t* src = static_cast<const uint8_t*>(dev_src);
        size_t off = 0;
        while (off < bytes) {
            StageTicket t = acquire_stage(card_idx);
            const size_t n = std::min(t.bytes, bytes - off);
            submit_d2h(card_idx, t.ptr, src + off, n, t.event);
            wait_event(card_idx, t.event);
            std::memcpy(dst + off, t.ptr, n);
            release_stage(t);
            off += n;
        }
    }

    CopyStreamStats stats(int card_idx) const {
        auto& c = *cards_.at(size_t(card_idx));
        std::lock_guard<std::mutex> lk(c.mu);
        return c.stats;
    }

  private:
    struct PendingStage {
        int slot_idx = -1;
        HipEventHandle event{};
    };

    struct CardState {
        int device_id = 0;
        size_t slots_cap = 0;
        size_t slot_bytes = 0;
        double link_gbs = 0.0;
        HipStreamHandle h2d_stream = nullptr;
        HipStreamHandle d2h_stream = nullptr;
        PinnedHostBuf staging;
        std::vector<HipEventHandle> stage_events;
        std::vector<int> free_slots;
        std::vector<PendingStage> pending_stages;
        CopyStreamStats stats{};
        mutable std::mutex mu;
        std::condition_variable cv;
    };

    static StageTicket take_stage_locked(CardState& c, int card_idx) {
        const int slot = c.free_slots.back();
        c.free_slots.pop_back();
        StageTicket t;
        t.card_idx = card_idx;
        t.slot_idx = slot;
        t.ptr = c.staging.data() + size_t(slot) * c.slot_bytes;
        t.bytes = c.slot_bytes;
        t.event = c.stage_events[size_t(slot)];
        return t;
    }

    void reclaim_stages_locked(CardState& c) {
        size_t kept = 0;
        for (auto& p : c.pending_stages) {
            backend_.set_device(c.device_id);
            if (backend_.event_ready(p.event)) {
                c.free_slots.push_back(p.slot_idx);
            } else {
                c.pending_stages[kept++] = std::move(p);
            }
        }
        c.pending_stages.resize(kept);
    }

    HipBackend backend_;
    size_t max_pinned_bytes_ = 0;
    size_t total_pinned_bytes_ = 0;
    HostPinMode pin_mode_ = HostPinMode::VirtualAllocRegister;
    bool high_priority_ = true;
    std::vector<std::unique_ptr<CardState>> cards_;
};

class HipMover : public Mover {
  public:
    explicit HipMover(const HipMoverConfig& cfg)
        : planes_(cfg.planes),
          plane_bytes_(cfg.plane_bytes),
          owns_engine_(true),
          owned_engine_(std::make_unique<HipCopyEngine>(make_engine_cfg(cfg))),
          engine_(*owned_engine_) {
        init(cfg);
    }

    HipMover(HipCopyEngine& engine, const HipMoverConfig& cfg)
        : planes_(cfg.planes),
          plane_bytes_(cfg.plane_bytes),
          owns_engine_(false),
          engine_(engine) {
        init(cfg);
    }

    ~HipMover() override {
        for (int ci = 0; ci < engine_.card_count(); ++ci) {
            engine_.sync_card(ci);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& kv : flights_) {
                release_flight_locked(kv.second);
            }
            flights_.clear();
        }
        for (size_t ci = 0; ci < dev_mem_.size(); ++ci) {
            for (int p = 0; p < planes_; ++p) {
                if (dev_mem_[ci][p] && dev_mem_owned_[ci][p]) engine_.free_device(int(ci), dev_mem_[ci][p]);
            }
        }
        for (auto& kv : events_pool_) {
            for (auto& ev : kv.second) engine_.destroy_event(kv.first, ev);
        }
        (void) owns_engine_;
    }

    HipCopyEngine& engine() { return engine_; }
    const HipCopyEngine& engine() const { return engine_; }

    uint8_t* device_slot_ptr(int card_1based, int slot, int plane) const {
        const size_t ci = size_t(card_1based - 1);
        if (ci >= dev_mem_.size() || plane < 0 || plane >= planes_ || !dev_mem_[ci][plane]) return nullptr;
        return static_cast<uint8_t*>(dev_mem_[ci][plane]) + size_t(slot) * plane_bytes_[size_t(plane)];
    }

    void bind_external_device_memory(int card_1based, int plane, void* ptr) {
        const size_t ci = size_t(card_1based - 1);
        if (ci >= dev_mem_.size() || plane < 0 || plane >= planes_) throw std::out_of_range("invalid card/plane");
        if (dev_mem_[ci][plane] && dev_mem_owned_[ci][plane]) {
            engine_.free_device(int(ci), dev_mem_[ci][plane]);
        }
        dev_mem_[ci][plane] = ptr;
        dev_mem_owned_[ci][plane] = false;
    }

    void seed(int card, int slot, const uint8_t* const plane[2]) override {
        const int ci = card - 1;
        if (ci < 0 || ci >= engine_.card_count()) throw std::out_of_range("seed card out of range");
        for (int p = 0; p < planes_; ++p) {
            if (!plane[p] || plane_bytes_[size_t(p)] == 0) continue;
            uint8_t* dst = device_slot_ptr(card, slot, p);
            if (!dst) throw std::runtime_error("missing device memory for seed");
            engine_.upload_sync(ci, dst, plane[p], plane_bytes_[size_t(p)]);
        }
    }

    void start(const Swap& swap, uint8_t* const to[2], const uint8_t* const from[2]) override {
        const int ci = swap.card - 1;
        if (ci < 0 || ci >= engine_.card_count()) throw std::out_of_range("swap card out of range");

        Flight f;
        f.swap = swap;
        f.card_idx = ci;
        f.state = (swap.out < 0) ? OLD_IN_RAM : 0;
        for (int p = 0; p < 2; ++p) {
            f.to[p] = to[p];
            f.from[p] = from[p];
        }

        const bool need_d2h = (swap.out >= 0);
        size_t need_tickets = 0;
        for (int p = 0; p < planes_; ++p) {
            if (plane_bytes_[size_t(p)] == 0) continue;
            if (plane_bytes_[size_t(p)] > engine_.staging_slot_bytes(ci)) {
                throw std::runtime_error("HipMover plane_bytes exceeds staging slot bytes");
            }
            if (need_d2h && to[p]) ++need_tickets;
            if (from[p]) ++need_tickets;
        }
        if (engine_.staging_slot_count(ci) < need_tickets) {
            throw std::runtime_error("HipMover staging_slots too small for swap");
        }
        for (int p = 0; p < planes_; ++p) {
            if (plane_bytes_[size_t(p)] == 0) continue;
            uint8_t* dev_ptr = device_slot_ptr(swap.card, swap.slot, p);
            if (!dev_ptr) throw std::runtime_error("missing device slot memory");
            HipEventHandle d2h_done;
            if (need_d2h && to[p]) {
                f.d2h_ticket[p] = acquire_with_poll(ci);
                d2h_done = pop_event(ci);
                engine_.submit_d2h(ci, f.d2h_ticket[p].ptr, dev_ptr, plane_bytes_[size_t(p)], d2h_done);
                f.d2h_event[p] = d2h_done;
            }
            if (from[p]) {
                f.h2d_ticket[p] = acquire_with_poll(ci);
                std::memcpy(f.h2d_ticket[p].ptr, from[p], plane_bytes_[size_t(p)]);
                HipEventHandle h2d_done = pop_event(ci);
                engine_.submit_h2d(ci, dev_ptr, f.h2d_ticket[p].ptr, plane_bytes_[size_t(p)], h2d_done, d2h_done);
                f.h2d_event[p] = h2d_done;
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        flights_.emplace(swap.id, std::move(f));
    }

    int landed(int id) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = flights_.find(id);
        if (it == flights_.end()) return OLD_IN_RAM | NEW_ON_CARD;
        Flight& f = it->second;
        advance_locked(f);
        const int st = f.state;
        if (st == (OLD_IN_RAM | NEW_ON_CARD)) {
            release_flight_locked(f);
            flights_.erase(it);
        }
        return st;
    }

    size_t inflight_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return flights_.size();
    }

  private:
    struct Flight {
        Swap swap{};
        int card_idx = 0;
        int state = 0;
        uint8_t* to[2] = {};
        const uint8_t* from[2] = {};
        std::array<HipCopyEngine::StageTicket, 2> d2h_ticket{};
        std::array<HipCopyEngine::StageTicket, 2> h2d_ticket{};
        std::array<HipEventHandle, 2> d2h_event{};
        std::array<HipEventHandle, 2> h2d_event{};
        std::array<bool, 2> d2h_done{};
        std::array<bool, 2> h2d_done{};
    };

    static HipMoverConfig make_engine_cfg(HipMoverConfig cfg) {
        const size_t max_plane = std::max(cfg.plane_bytes[0], cfg.plane_bytes[1]);
        for (auto& cc : cfg.cards) {
            if (cc.staging_bytes == 0) cc.staging_bytes = max_plane;
            const size_t min_slots = size_t(std::max(1, cfg.planes) * 4);
            if (cc.staging_slots < min_slots) cc.staging_slots = min_slots;
        }
        return cfg;
    }

    void init(const HipMoverConfig& cfg) {
        if (planes_ < 1 || planes_ > 2) throw std::invalid_argument("HipMover expects 1 or 2 planes");
        if (int(cfg.cards.size()) != engine_.card_count()) throw std::invalid_argument("HipMover card count mismatch");
        dev_mem_.resize(cfg.cards.size(), {nullptr, nullptr});
        dev_mem_owned_.resize(cfg.cards.size(), {false, false});
        if (cfg.alloc_device_slots) {
            for (size_t ci = 0; ci < cfg.cards.size(); ++ci) {
                for (int p = 0; p < planes_; ++p) {
                    const size_t bytes = size_t(std::max(1, cfg.cards[ci].card_slots)) * plane_bytes_[size_t(p)];
                    if (bytes > 0) {
                        dev_mem_[ci][p] = engine_.alloc_device(int(ci), bytes);
                        dev_mem_owned_[ci][p] = true;
                    }
                }
            }
        }
    }

    HipEventHandle pop_event(int ci) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto& v = events_pool_[ci];
            if (!v.empty()) {
                HipEventHandle ev = std::move(v.back());
                v.pop_back();
                return ev;
            }
        }
        return engine_.create_event(ci);
    }

    void push_event_locked(int ci, HipEventHandle& ev) {
        if (!ev) return;
        events_pool_[ci].push_back(std::move(ev));
    }

    void advance_locked(Flight& f) {
        if (!(f.state & OLD_IN_RAM)) {
            bool all_down = true;
            for (int p = 0; p < planes_; ++p) {
                if (!f.d2h_event[p] || f.d2h_done[p]) continue;
                if (engine_.event_ready(f.card_idx, f.d2h_event[p])) {
                    if (f.to[p]) std::memcpy(f.to[p], f.d2h_ticket[p].ptr, plane_bytes_[size_t(p)]);
                    engine_.release_stage(f.d2h_ticket[p]);
                    f.d2h_done[p] = true;
                } else {
                    all_down = false;
                }
            }
            if (all_down) f.state |= OLD_IN_RAM;
        }
        if (!(f.state & NEW_ON_CARD)) {
            bool all_up = true;
            for (int p = 0; p < planes_; ++p) {
                if (!f.h2d_event[p] || f.h2d_done[p]) continue;
                if (engine_.event_ready(f.card_idx, f.h2d_event[p])) {
                    engine_.release_stage(f.h2d_ticket[p]);
                    f.h2d_done[p] = true;
                } else {
                    all_up = false;
                }
            }
            if (all_up) f.state |= NEW_ON_CARD;
        }
    }

    void release_flight_locked(Flight& f) {
        for (int p = 0; p < planes_; ++p) {
            if (f.d2h_event[p]) {
                engine_.wait_event(f.card_idx, f.d2h_event[p]);
                push_event_locked(f.card_idx, f.d2h_event[p]);
            }
            if (f.h2d_event[p]) {
                engine_.wait_event(f.card_idx, f.h2d_event[p]);
                push_event_locked(f.card_idx, f.h2d_event[p]);
            }
            engine_.release_stage(f.d2h_ticket[p]);
            engine_.release_stage(f.h2d_ticket[p]);
        }
    }

    HipCopyEngine::StageTicket acquire_with_poll(int ci) {
        if (auto t = engine_.try_acquire_stage(ci)) return *t;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto it = flights_.begin(); it != flights_.end();) {
                    if (it->second.card_idx == ci) {
                        advance_locked(it->second);
                        if (it->second.state == (OLD_IN_RAM | NEW_ON_CARD)) {
                            release_flight_locked(it->second);
                            it = flights_.erase(it);
                            continue;
                        }
                    }
                    ++it;
                }
            }
            if (auto t = engine_.try_acquire_stage(ci)) return *t;
            std::this_thread::yield();
        }
    }

    int planes_ = 1;
    std::array<size_t, 2> plane_bytes_{0, 0};
    bool owns_engine_ = false;
    std::unique_ptr<HipCopyEngine> owned_engine_;
    HipCopyEngine& engine_;
    std::vector<std::array<void*, 2>> dev_mem_;
    std::vector<std::array<bool, 2>> dev_mem_owned_;
    mutable std::mutex mu_;
    std::unordered_map<int, Flight> flights_;
    std::unordered_map<int, std::vector<HipEventHandle>> events_pool_;
};

}
