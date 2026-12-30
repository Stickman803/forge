#pragma once
#include "cpu_pool.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

namespace forge::cpu {

class Crew {
  public:
    explicit Crew(int most, std::chrono::microseconds patience = std::chrono::milliseconds(8), int leave = 0) : patience_(patience) {
        Topology topo{};
        detect_topology(topo);
        masks_ = seats(topo, most, leave);
        for (size_t i = 1; i < masks_.size(); ++i) hands_.emplace_back([this, i] { live(int(i)); });
    }
    Crew(const Crew&) = delete;
    Crew& operator=(const Crew&) = delete;
    ~Crew() {
        stop_.store(true);
        post(0);
        for (std::thread& t : hands_) t.join();
    }

    static std::vector<uint64_t> seats(const Topology& topo, int most, int leave = 0) {
        const size_t want = size_t(std::max(1, most));
        std::vector<uint64_t> out;
        for (int rank = 0; rank < 3; ++rank)
            for (uint32_t i = 0; i < topo.total_slots && out.size() < want; ++i) {
                const CoreSlot& s = topo.slots[i];
                if (left_alone(topo, s, leave)) continue;
                if ((s.smt_index ? 2 : s.is_p_core ? 0 : 1) == rank) out.push_back(s.mask);
            }
        if (out.empty()) out.push_back(0);
        return out;
    }

    int size() const { return int(masks_.size()); }
    uint64_t seat(int who) const { return masks_[size_t(who)]; }

    template <class Fn>
    void run(int tasks, Fn&& fn) {
        if (tasks <= 0) return;
        if (tasks >= int(kMost)) throw std::invalid_argument("too many tasks for one round");
        using Bare = std::remove_reference_t<Fn>;
        call_ = [](void* f, int who, int task) { (*static_cast<Bare*>(f))(who, task); };
        with_ = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
        left_.store(tasks, std::memory_order_relaxed);
        post(uint64_t(tasks));
        work(0);
        while (left_.load(std::memory_order_acquire) != 0) spin_pause();
    }

  private:
    static constexpr int kBits = 20;
    static constexpr uint64_t kMost = 1ull << kBits;

    void settle(int who) {
        pin_current_thread(masks_[size_t(who)]);
#if defined(_WIN32)
        (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
#endif
    }

    void post(uint64_t tasks) {
        ticket_.store(++round_ << (2 * kBits) | tasks << kBits);
        if (parked_.load() != 0) ticket_.notify_all();
    }

    uint64_t work(int who) {
        for (uint64_t t = ticket_.load(std::memory_order_acquire);;) {
            const uint64_t next = t & (kMost - 1);
            if (next >= (t >> kBits & (kMost - 1))) return t;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
            call_(with_, who, int(next));
            left_.fetch_sub(1, std::memory_order_release);
            t = ticket_.load(std::memory_order_acquire);
        }
    }

    void live(int who) {
        settle(who);
        using Clock = std::chrono::steady_clock;
        while (!stop_.load(std::memory_order_acquire)) {
            const uint64_t seen = work(who);
            const auto from = Clock::now();
            for (uint32_t i = 1; ticket_.load(std::memory_order_acquire) == seen; ++i) {
                spin_pause();
                if (i % 64 || Clock::now() - from < patience_) continue;
                parked_.fetch_add(1);
                if (!stop_.load()) ticket_.wait(seen);
                parked_.fetch_sub(1);
                break;
            }
        }
    }

    std::chrono::microseconds patience_;
    std::vector<uint64_t> masks_;
    std::vector<std::thread> hands_;
    void (*call_)(void*, int, int) = nullptr;
    void* with_ = nullptr;
    uint64_t round_ = 0;
    alignas(64) std::atomic<uint64_t> ticket_{0};
    alignas(64) std::atomic<int> left_{0};
    alignas(64) std::atomic<int> parked_{0};
    std::atomic<bool> stop_{false};
};

}
