#pragma once
#include "placement.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <immintrin.h>

namespace forge {

struct RingCard {
    int card = 0;
    int dev = 0;
    uint8_t* pool[2] = {};
};

class ExpertRing {
  public:
    using Signal = hipError_t (*)(hipStream_t stream, uint32_t* flag, uint32_t value);
    using Land = hipError_t (*)(hipStream_t stream, const uint8_t* from, uint8_t* to, int plane);

    ExpertRing(const ExpertPlacement& placed, std::span<const RingCard> cards, std::array<size_t, 2> bytes, Signal signal, Land land = nullptr)
        : placed_(placed), bytes_(bytes), signal_(signal), land_(land), layers_(placed.layers()), experts_(placed.experts()) {
        heat_.assign(size_t(layers_) * size_t(experts_), 0.f);
        const auto order = placed.hottest_first();
        for (size_t i = 0; i < order.size(); ++i) heat_[size_t(order[i])] = 1.f - float(i) / float(order.size());
        plans_.resize(size_t(layers_ + AHEAD));
        for (Plan& p : plans_) p.held.assign(size_t(experts_), 0);
        for (const RingCard& c : cards) {
            const int each = placed.ring_slots(c.card) / AHEAD;
            if (each < 1) continue;
            Lane& l = lanes_.emplace_back();
            l.at = c;
            l.each = each;
            l.first = placed.ring_first(c.card);
        }
        if (lanes_.empty()) return;
        try {
            pinned_slots_ = room();
            for (int p = 0; p < 2; ++p) pin(p);
            for (Lane& l : lanes_) {
                on(l);
                int low = 0, high = 0;
                need(hipDeviceGetStreamPriorityRange(&low, &high), "ring stream priority");
                need(hipStreamCreateWithPriority(&l.stream, hipStreamNonBlocking, high), "ring stream");
                void* m = nullptr;
                need(hipHostMalloc(&m, FLAG_BYTES + AHEAD * table_bytes(), hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable), "ring flags");
                l.host = static_cast<uint32_t*>(m);
                std::memset(m, 0, FLAG_BYTES + AHEAD * table_bytes());
                need(hipHostGetDevicePointer(&m, l.host, 0), "ring flags on the card");
                l.seen = static_cast<uint32_t*>(m);
                need(hipMalloc(&m, AHEAD * table_bytes()), "ring tables");
                l.table = static_cast<uint32_t*>(m);
                if (!land_) continue;
                need(hipMalloc(&m, STAGE * (bytes_[0] + bytes_[1])), "ring stage");
                l.stage = static_cast<uint8_t*>(m);
            }
        } catch (...) {
            shut();
            throw;
        }
    }
    ExpertRing(const ExpertRing&) = delete;
    ExpertRing& operator=(const ExpertRing&) = delete;
    ~ExpertRing() { shut(); }

    bool open() const { return !lanes_.empty(); }
    bool on_card(int card) const { return find(card) != nullptr; }
    int each(int card) const {
        const Lane* l = find(card);
        return l ? l->each : 0;
    }
    uint32_t serial(int layer) const { return base_ + uint32_t(layer) + 1u; }
    const uint32_t* table(int card, int layer) const { return find(card)->table + size_t(serial(layer) % AHEAD) * table_words(); }
    uint32_t* ready(int card) const { return find(card)->seen + READY; }
    uint32_t* released(int card) const { return find(card)->seen + RELEASED; }
    uint32_t* late(int card) const { return find(card)->seen + LATE; }
    const uint8_t* held(int layer) const { return plan(serial(layer)).held.data(); }

    void begin() {
        if (!open()) return;
        for (uint32_t s = base_ + 1u; s != planned_ + 1u; ++s) {
            if (plan(s).generation == placed_.generation(int((s - 1u) % uint32_t(layers_)))) continue;
            rewind();
            break;
        }
        for (const uint32_t to = base_ + uint32_t(layers_ + AHEAD); planned_ != to;) draw(++planned_);
        stop_.store(false, std::memory_order_release);
        for (Lane& l : lanes_) {
            l.why.clear();
            l.wait_ms = 0;
            l.worker = std::thread([this, &l, to = planned_] { feed(l, to); });
        }
    }

    void count(int layer, const uint32_t* pick, int n) {
        float* const h = heat_.data() + size_t(layer) * size_t(experts_);
        for (int e = 0; e < experts_; ++e) h[e] *= 0.5f;
        for (int i = 0; i < n; ++i) h[pick[i]] += 1.f;
    }

    std::string finish(bool good) {
        std::string why;
        if (!open()) return why;
        if (!good) stop_.store(true, std::memory_order_release);
        for (Lane& l : lanes_) {
            if (l.worker.joinable()) l.worker.join();
            if (!l.why.empty()) why = l.why;
            if (word(l, LATE)) why = "a card waited too long for its experts";
        }
        base_ += uint32_t(layers_);
        if (!good || !why.empty()) rewind();
        return why;
    }

    size_t pinned_slots() const { return pinned_slots_; }
    double waited_ms() const {
        double most = 0;
        for (const Lane& l : lanes_) most = std::max(most, l.wait_ms);
        return most;
    }

  private:
    static constexpr uint32_t AHEAD = 2;
    static constexpr size_t STAGE = 16;
    static constexpr size_t READY = 0, RELEASED = 16, LATE = 32, FLAG_BYTES = 4096;

    struct Plan {
        std::vector<uint8_t> held;
        std::vector<std::vector<int>> give;
        uint64_t generation = 0;
    };
    struct Lane {
        RingCard at;
        int each = 0, first = 0;
        hipStream_t stream = nullptr;
        uint32_t *host = nullptr, *seen = nullptr, *table = nullptr;
        uint8_t* stage = nullptr;
        uint32_t loaded = 0;
        double wait_ms = 0;
        std::string why;
        std::thread worker;
    };

    static void need(hipError_t e, const char* what) {
        if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorName(e));
    }
    static void on(const Lane& l) { need(hipSetDevice(l.at.dev), "ring card"); }
    static volatile uint32_t& word(Lane& l, size_t at) { return *static_cast<volatile uint32_t*>(l.host + at); }

    size_t table_words() const { return size_t(experts_) * 2u; }
    size_t table_bytes() const { return table_words() * sizeof(uint32_t); }
    const Plan& plan(uint32_t s) const { return plans_[s % uint32_t(plans_.size())]; }
    const Lane* find(int card) const {
        for (const Lane& l : lanes_)
            if (l.at.card == card) return &l;
        return nullptr;
    }

    void rewind() {
        planned_ = base_;
        for (Lane& l : lanes_) {
            on(l);
            (void) hipStreamSynchronize(l.stream);
            l.loaded = base_;
            word(l, READY) = base_;
            word(l, RELEASED) = base_;
            word(l, LATE) = 0;
        }
        _mm_sfence();
    }

    void draw(uint32_t s) {
        Plan& p = plans_[s % uint32_t(plans_.size())];
        const int layer = int((s - 1u) % uint32_t(layers_));
        const auto where = placed_.where(layer);
        const float* const h = heat_.data() + size_t(layer) * size_t(experts_);
        std::copy(where.begin(), where.end(), p.held.begin());
        p.generation = placed_.generation(layer);
        p.give.assign(lanes_.size(), {});
        cold_.clear();
        for (int e = 0; e < experts_; ++e)
            if (!where[size_t(e)] && reachable(placed_.key(layer, e))) cold_.push_back(e);
        std::sort(cold_.begin(), cold_.end(), [h](int a, int b) { return h[a] > h[b]; });
        for (int e : cold_) {
            int best = -1;
            float least = 1.f;
            for (size_t i = 0; i < lanes_.size(); ++i) {
                const float full = float(p.give[i].size()) / float(lanes_[i].each);
                if (full < least) least = full, best = int(i);
            }
            if (best < 0) break;
            p.give[size_t(best)].push_back(e);
            p.held[size_t(e)] = uint8_t(lanes_[size_t(best)].at.card);
        }
    }

    void feed(Lane& l, uint32_t to) {
        try {
            on(l);
            while (l.loaded != to) {
                const uint32_t s = l.loaded + 1u;
                const auto t = std::chrono::steady_clock::now();
                while (int32_t(word(l, RELEASED) - (s - AHEAD)) < 0) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    _mm_pause();
                }
                l.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                load(l, s);
                l.loaded = s;
            }
        } catch (const std::exception& e) {
            l.why = e.what();
        }
    }

    uint8_t* staged(const Lane& l, size_t i, int p) const { return l.stage + (p ? STAGE * bytes_[0] : 0) + i % STAGE * bytes_[size_t(p)]; }

    void load(Lane& l, uint32_t s) {
        const int layer = int((s - 1u) % uint32_t(layers_)), half = int(s % AHEAD);
        const std::vector<int>& give = plan(s).give[size_t(&l - lanes_.data())];
        uint32_t* const table = l.host + FLAG_BYTES / sizeof(uint32_t) + size_t(half) * table_words();
        const auto fixed = placed_.table(l.at.card, layer);
        std::copy(fixed.begin(), fixed.end(), table);
        for (size_t i = 0; i < give.size(); ++i) {
            const auto seat = placed_.seat(l.at.card, uint32_t(l.first + half * l.each + int(i)));
            const ExpertHome home = placed_.home(placed_.key(layer, give[i]));
            for (int p = 0; p < 2; ++p) {
                if (!home.ram[p]) throw std::runtime_error("a streamed expert is not in locked memory");
                need(hipMemcpyAsync(land_ ? staged(l, i, p) : l.at.pool[p] + size_t(seat[size_t(p)]) * bytes_[size_t(p)], home.ram[p], bytes_[size_t(p)], hipMemcpyHostToDevice, l.stream), "ring copy");
            }
            std::copy(seat.begin(), seat.end(), table + size_t(give[i]) * 2);
            if (!land_ || ((i + 1) % STAGE && i + 1 < give.size())) continue;
            for (size_t k = i / STAGE * STAGE; k <= i; ++k)
                for (int p = 0; p < 2; ++p)
                    need(land_(l.stream, staged(l, k, p), l.at.pool[p] + size_t(placed_.seat(l.at.card, uint32_t(l.first + half * l.each + int(k)))[size_t(p)]) * bytes_[size_t(p)], p), "ring landing");
            (void) hipStreamQuery(l.stream);
        }
        _mm_sfence();
        need(hipMemcpyAsync(l.table + size_t(half) * table_words(), table, table_bytes(), hipMemcpyHostToDevice, l.stream), "ring table");
        need(signal_(l.stream, l.seen + READY, s), "ring flag");
        (void) hipStreamQuery(l.stream);
    }

    size_t room() const {
        int cards = 0;
        need(hipGetDeviceCount(&cards), "ring cards");
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof m;
        if (!GlobalMemoryStatusEx(&m)) return 0;
        const size_t each = size_t(m.ullTotalPhys) / 4 * 3 / size_t(std::max(1, cards)), margin = size_t(2) << 30;
        const size_t a = ExpertPlacement::slot_bytes(bytes_[0]), b = ExpertPlacement::slot_bytes(bytes_[1]);
        return std::min({each > margin ? (each - margin) / (a + b) : 0, placed_.ram(0).size() / a, placed_.ram(1).size() / b});
    }
    bool reachable(int k) const {
        for (int p = 0; p < 2; ++p)
            if (const int s = placed_.ram_slot(k, p); s < 0 || size_t(s) >= pinned_slots_) return false;
        return true;
    }

    void pin(int p) {
        const size_t slot = ExpertPlacement::slot_bytes(bytes_[size_t(p)]);
        const std::span<uint8_t> all = placed_.ram(p).first(pinned_slots_ * slot);
        const size_t piece = std::max<size_t>(1, (size_t(1) << 30) / slot) * slot;
        for (size_t at = 0; at < all.size(); at += piece) {
            need(hipHostRegister(all.data() + at, std::min(piece, all.size() - at), hipHostRegisterPortable | hipHostRegisterMapped), "locked memory for the ring");
            pinned_.push_back(all.data() + at);
        }
    }

    void shut() {
        stop_.store(true, std::memory_order_release);
        for (Lane& l : lanes_) {
            if (l.worker.joinable()) l.worker.join();
            (void) hipSetDevice(l.at.dev);
            if (l.stream) {
                (void) hipStreamSynchronize(l.stream);
                (void) hipStreamDestroy(l.stream);
            }
            if (l.table) (void) hipFree(l.table);
            if (l.stage) (void) hipFree(l.stage);
            if (l.host) (void) hipHostFree(l.host);
        }
        lanes_.clear();
        for (uint8_t* p : pinned_) (void) hipHostUnregister(p);
        pinned_.clear();
    }

    const ExpertPlacement& placed_;
    std::array<size_t, 2> bytes_;
    Signal signal_;
    Land land_;
    int layers_, experts_;
    uint32_t base_ = 0, planned_ = 0;
    std::vector<float> heat_;
    std::vector<int> cold_;
    std::vector<Plan> plans_;
    std::vector<Lane> lanes_;
    std::vector<uint8_t*> pinned_;
    size_t pinned_slots_ = 0;
    std::atomic<bool> stop_{false};
};

}
