#pragma once
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#include <hip/hip_runtime.h>

namespace forge::minicpmo55 {

inline void lanes_range(int first, int last, int blocks, int width, const std::function<void()>& f) {
    using namespace lanes;
    static thread_local std::vector<Lane> pool;
    if (!home) home = ConvertThreadToFiber(nullptr);
    while ((int) pool.size() < width) pool.push_back({CreateFiberEx(1 << 16, 1 << 20, FIBER_FLAG_FLOAT_SWITCH, (LPFIBER_START_ROUTINE) entry, nullptr), false});
    all = &pool;
    body = &f;
    grid = {(uint32_t) blocks, 1, 1};
    lanes::size = {(uint32_t) width, 1, 1};
    for (int b = first; b < last; ++b) {
        Team t;
        t.wave.resize((size_t) width / 32);
        t.size = t.live = width;
        team = &t;
        for (int i = 0; i < width; ++i) pool[(size_t) i].done = false;
        for (int left = width; left;) {
            const uint64_t before = moves;
            left = 0;
            for (int w = 0; w < width; w += 32)
                for (uint64_t was = moves - 1; was != moves;) {
                    was = moves;
                    for (int i = w; i < w + 32; ++i) {
                        if (pool[(size_t) i].done) continue;
                        cur = i;
                        tid = {(uint32_t) i, 0, 0};
                        bid = {(uint32_t) b, 0, 0};
                        SwitchToFiber(pool[(size_t) i].fiber);
                    }
                }
            for (int i = 0; i < width; ++i) left += !pool[(size_t) i].done;
            if (left && moves == before) fail("deadlock: lanes wait for each other", left, t.at_barrier);
        }
        if (t.at_barrier) fail("lanes left at a barrier", t.at_barrier);
    }
}

class LanePool {
    std::vector<std::thread> crew_;
    std::mutex door_;
    std::condition_variable wake_, idle_;
    const std::function<void()>* job_ = nullptr;
    std::atomic<int> next_{0};
    int blocks_ = 0, width_ = 0, grain_ = 1, busy_ = 0;
    uint64_t turn_ = 0;
    bool stop_ = false;

    void work() {
        for (int b; (b = next_.fetch_add(grain_)) < blocks_;) lanes_range(b, std::min(blocks_, b + grain_), blocks_, width_, *job_);
    }

public:
    explicit LanePool(int n = 0) {
        for (int i = n ? n : (int) std::thread::hardware_concurrency() - 4; i-- > 0;)
            crew_.emplace_back([this] {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                for (uint64_t seen = 0;;) {
                    {
                        std::unique_lock<std::mutex> hold(door_);
                        wake_.wait(hold, [&] { return stop_ || turn_ != seen; });
                        if (stop_) return;
                        seen = turn_;
                    }
                    work();
                    const std::lock_guard<std::mutex> hold(door_);
                    if (!--busy_) idle_.notify_one();
                }
            });
    }
    ~LanePool() {
        {
            const std::lock_guard<std::mutex> hold(door_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : crew_) t.join();
    }
    void run(int blocks, int width, const std::function<void()>& f) {
        {
            const std::lock_guard<std::mutex> hold(door_);
            job_ = &f;
            blocks_ = blocks;
            width_ = width;
            grain_ = std::max(1, blocks / ((int) crew_.size() * 8));
            next_ = 0;
            busy_ = (int) crew_.size();
            ++turn_;
        }
        wake_.notify_all();
        std::unique_lock<std::mutex> hold(door_);
        idle_.wait(hold, [&] { return !busy_; });
    }
    static LanePool& shared() {
        static LanePool one;
        return one;
    }
};

struct CallersCard {
    CallersCard() {}
};

struct LaneCard {
    std::vector<std::vector<uint8_t>> kept;
    long launches = 0;

    void open(int) {}
    template <class... P> void run(int blocks, int threads, void (*kernel)(P...), std::type_identity_t<P>... args) {
        static_assert(((std::is_pointer_v<P> || std::is_arithmetic_v<P>) && ...));
        ++launches;
        LanePool::shared().run(blocks, threads, [&] { kernel(args...); });
    }
    template <class T> T* get(size_t n) {
        kept.emplace_back(n * sizeof(T) + 512);
        return (T*) (((uintptr_t) kept.back().data() + 255) & ~(uintptr_t) 255);
    }
    template <class T> T* pinned(size_t n) { return get<T>(n); }
    template <class T> T* here(T* host) { return host; }
    void put(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }
    void copy(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }
    void zero(void* p, size_t n) { std::memset(p, 0, n); }
    void kick() {}
    void settle() {}
    bool idle() { return true; }
    size_t held() const {
        size_t n = 0;
        for (const auto& k : kept) n += k.size();
        return n;
    }
};

}
