#pragma once
#include "../core/card_room.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIP__) || defined(__CUDACC__)
#define FORGE_SLAB_FN __host__ __device__
#else
#define FORGE_SLAB_FN
#endif

namespace forge::slab {

constexpr uint64_t MiB = 1ull << 20;

using room::CardRoom;
using room::card_room;
using room::not_on_card;

struct Headroom {
    uint64_t windows_keeps = room::kKeptBack;
    uint64_t margin = 500 * MiB;
    uint64_t later = 0;
};

constexpr uint64_t less(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

constexpr uint64_t headroom_bytes(const CardRoom& u, const Headroom& h = {}) {
    if (!u.known) return 0;
    const uint64_t physical = std::min(u.free, less(u.holds, u.used + u.idle));
    const uint64_t card = less(physical, h.windows_keeps + h.margin + h.later);
    const uint64_t process = u.budget ? less(u.budget, u.mine + h.later) : card;
    return std::min(card, process);
}

constexpr const char* kHipCache = "GPU_RESOURCE_CACHE_SIZE";
constexpr int kHipCacheMiB = 64;

inline int hip_keeps_mib() {
    char v[32] = {};
    const DWORD n = GetEnvironmentVariableA(kHipCache, v, sizeof v);
    return n && n < sizeof v ? std::atoi(v) : -1;
}
inline int hip_keeps_little() {
    if (hip_keeps_mib() < 0) (void)SetEnvironmentVariableA(kHipCache, std::to_string(kHipCacheMiB).c_str());
    return hip_keeps_mib();
}

template <class Read>
int64_t card_headroom_mib(int pci_bus, const Headroom& h, Read&& read) {
    return static_cast<int64_t>(headroom_bytes(read(pci_bus), h) / MiB);
}
inline int64_t card_headroom_mib(int pci_bus, const Headroom& h = {}) { return card_headroom_mib(pci_bus, h, card_room); }

struct Plan {
    size_t items = 0, stride = 0, count = 0;
    uint32_t shift = 0;
    size_t first(size_t slab) const { return slab << shift; }
    size_t held(size_t slab) const { return std::min(size_t(1) << shift, items - first(slab)); }
    size_t bytes(size_t slab) const { return held(slab) * stride; }
};

constexpr Plan plan_slabs(size_t items, size_t stride, size_t most) {
    if (!items || !stride || !most || items > UINT32_MAX || stride > (SIZE_MAX >> 1) / items) return {};
    const size_t fit = std::max<size_t>(1, most / stride), each = std::min(size_t(1) << 31, items <= fit ? std::bit_ceil(items) : std::bit_floor(fit));
    Plan p;
    p.items = items;
    p.stride = stride;
    p.shift = static_cast<uint32_t>(std::countr_zero(each));
    p.count = (items + each - 1) >> p.shift;
    return p;
}

struct SlabView {
    uint8_t* base = nullptr;
    const uint64_t* table = nullptr;
    size_t stride = 0;
    uint32_t shift = 0;
    FORGE_SLAB_FN uint8_t* at(uint32_t item) const { return base + (table[item >> shift] + size_t(item & ((1u << shift) - 1u)) * stride); }
    template <class T> FORGE_SLAB_FN T* as(uint32_t item) const { return reinterpret_cast<T*>(at(item)); }
};

enum class Check { none, placement, speed };

struct Options {
    size_t slab = 128 * MiB;
    Check check = Check::placement;
    double least_gbs = 50.0;
    int mends = 2;
    const Headroom* within = nullptr;
};

struct Report {
    size_t bytes = 0, slabs = 0, replaced = 0;
    bool landed = true;
    uint64_t in_ram = 0;
    double slowest_gbs = 0;
    std::string why;
};

template <class Driver>
class BasicVramSlab {
public:
    BasicVramSlab() = default;
    explicit BasicVramSlab(Driver d) : driver_(std::move(d)) {}
    BasicVramSlab(const BasicVramSlab&) = delete;
    BasicVramSlab& operator=(const BasicVramSlab&) = delete;
    BasicVramSlab(BasicVramSlab&& o) noexcept { take(o); }
    BasicVramSlab& operator=(BasicVramSlab&& o) noexcept {
        if (this != &o) {
            (void)close();
            take(o);
        }
        return *this;
    }
    ~BasicVramSlab() { (void)close(); }

    bool open(int device, size_t items, size_t stride, const Options& o = {}) {
        (void)close();
        report_ = {};
        const Plan p = plan_slabs(items, stride, o.slab);
        if (!p.count) return fail("no slabs for " + std::to_string(items) + " items of " + std::to_string(stride) + " bytes");
        const Here here(driver_, device);
        if (!here.ok) return fail("the card cannot be selected");
        const int bus = driver_.bus(device);
        const CardRoom before = driver_.usage(bus);
        const size_t want = items * stride;
        if (o.within && before.known && headroom_bytes(before, *o.within) < want)
            return fail("bus " + std::to_string(bus) + " has room for " + std::to_string(headroom_bytes(before, *o.within) / MiB) + " MiB, " + std::to_string(want / MiB) + " were asked for");
        plan_ = p;
        device_ = device;
        for (size_t i = 0; i < plan_.count; ++i) {
            uint8_t* const at = static_cast<uint8_t*>(driver_.get(plan_.bytes(i)));
            if (!at) return give_up("no memory for slab " + std::to_string(i) + " of " + std::to_string(plan_.count));
            slabs_.push_back(at);
        }
        report_.bytes = want;
        report_.slabs = plan_.count;
        if (o.check != Check::none) {
            report_.in_ram = not_on_card(before, driver_.usage(bus), want);
            report_.landed = report_.in_ram == 0;
            if (!report_.landed || o.check == Check::speed) mend(o);
        }
        base_ = *std::min_element(slabs_.begin(), slabs_.end());
        std::vector<uint64_t> away;
        for (uint8_t* p : slabs_) away.push_back(static_cast<uint64_t>(p - base_));
        table_ = static_cast<uint64_t*>(driver_.get(away.size() * sizeof(uint64_t)));
        if (!table_ || !driver_.put(table_, away.data(), away.size() * sizeof(uint64_t))) return give_up("no memory for the slab table");
        return true;
    }

    bool close() {
        if (slabs_.empty() && !table_) return true;
        const Here here(driver_, device_);
        bool clean = here.ok;
        if (table_) clean = driver_.drop(table_) && clean;
        for (size_t i = slabs_.size(); i-- > 0;) clean = driver_.drop(slabs_[i]) && clean;
        table_ = nullptr;
        base_ = nullptr;
        slabs_.clear();
        plan_ = {};
        report_ = {};
        return clean;
    }

    explicit operator bool() const { return table_ != nullptr; }
    SlabView view() const { return {base_, table_, plan_.stride, plan_.shift}; }
    uint8_t* at(size_t item) const { return slabs_[item >> plan_.shift] + (item - plan_.first(item >> plan_.shift)) * plan_.stride; }
    size_t together(size_t item) const { return plan_.first(item >> plan_.shift) + plan_.held(item >> plan_.shift) - item; }
    size_t size() const { return report_.bytes; }
    const Plan& plan() const { return plan_; }
    const Report& report() const { return report_; }
    Driver& driver() { return driver_; }

private:
    struct Here {
        Driver& d;
        int was;
        bool ok;
        Here(Driver& driver, int device) : d(driver), was(driver.current()), ok(was == device || driver.select(device)) {}
        ~Here() {
            if (was >= 0 && d.current() != was) (void)d.select(was);
        }
    };

    bool fail(std::string why) {
        report_.why = std::move(why);
        return false;
    }
    bool give_up(std::string why) {
        (void)close();
        return fail(std::move(why));
    }

    double speed(uint8_t* at, size_t bytes, double enough) {
        double best = 0;
        for (int turn = 0; turn < 4 && (turn < 2 || best < enough); ++turn) best = std::max(best, driver_.fill_gbs(at, bytes));
        return best;
    }

    void mend(const Options& o) {
        std::vector<double> gbs(slabs_.size());
        for (size_t i = 0; i < slabs_.size(); ++i) gbs[i] = speed(slabs_[i], plan_.bytes(i), o.least_gbs);
        std::vector<uint8_t*> aside;
        for (int turn = 0; turn < o.mends; ++turn)
            for (size_t i = 0; i < slabs_.size(); ++i) {
                if (gbs[i] >= o.least_gbs) continue;
                uint8_t* const fresh = static_cast<uint8_t*>(driver_.get(plan_.bytes(i)));
                if (!fresh) continue;
                const double g = speed(fresh, plan_.bytes(i), o.least_gbs);
                const bool better = g >= o.least_gbs;
                aside.push_back(better ? std::exchange(slabs_[i], fresh) : fresh);
                if (better) gbs[i] = g, ++report_.replaced;
            }
        for (uint8_t* p : aside) (void)driver_.drop(p);
        report_.in_ram = 0;
        for (size_t i = 0; i < slabs_.size(); ++i)
            if (gbs[i] < o.least_gbs) report_.in_ram += plan_.bytes(i);
        report_.landed = report_.in_ram == 0;
        report_.slowest_gbs = *std::min_element(gbs.begin(), gbs.end());
    }

    void take(BasicVramSlab& o) {
        driver_ = o.driver_;
        device_ = o.device_;
        plan_ = std::exchange(o.plan_, {});
        slabs_ = std::exchange(o.slabs_, {});
        table_ = std::exchange(o.table_, nullptr);
        base_ = std::exchange(o.base_, nullptr);
        report_ = std::exchange(o.report_, {});
    }

    Driver driver_{};
    int device_ = -1;
    Plan plan_{};
    std::vector<uint8_t*> slabs_;
    uint64_t* table_ = nullptr;
    uint8_t* base_ = nullptr;
    Report report_;
};

}

#if __has_include(<hip/hip_runtime.h>)
#include <hip/hip_runtime.h>

namespace forge::slab {

inline const int hip_cache_mib = hip_keeps_little();

struct HipDriver {
    int current() const {
        int d = -1;
        return hipGetDevice(&d) == hipSuccess ? d : -1;
    }
    bool select(int device) const { return hipSetDevice(device) == hipSuccess; }
    int bus(int device) const {
        hipDeviceProp_t p{};
        return hipGetDeviceProperties(&p, device) == hipSuccess ? p.pciBusID : -1;
    }
    CardRoom usage(int bus) const { return card_room(bus); }
    void* get(size_t bytes) const {
        void* at = nullptr;
        return hipMalloc(&at, bytes) == hipSuccess ? at : nullptr;
    }
    bool drop(void* at) const { return hipFree(at) == hipSuccess; }
    bool put(void* to, const void* from, size_t bytes) const { return hipMemcpy(to, from, bytes, hipMemcpyHostToDevice) == hipSuccess; }
    double fill_gbs(void* at, size_t bytes) const {
        if (hipDeviceSynchronize() != hipSuccess) return 0;
        const auto t = std::chrono::steady_clock::now();
        if (hipMemset(at, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) return 0;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        return s > 0 ? static_cast<double>(bytes) / 1e9 / s : 0;
    }
};

using VramSlab = BasicVramSlab<HipDriver>;

}
#endif
