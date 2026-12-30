#pragma once
#pragma push_macro("small")
#pragma push_macro("IN")
#pragma push_macro("OUT")
#pragma push_macro("near")
#pragma push_macro("far")
#include "../core/card_room.hpp"
#include <dxgi1_4.h>
#pragma pop_macro("small")
#pragma pop_macro("IN")
#pragma pop_macro("OUT")
#pragma pop_macro("near")
#pragma pop_macro("far")
#undef FAR
#define FAR
#undef NEAR
#define NEAR

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#pragma comment(lib, "dxgi.lib")

namespace forge::arena {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t kStep = 256, kPooled = 4 * MiB, kGrain = 64 << 10;

constexpr size_t round_up(size_t n, size_t to) { return (n + to - 1) / to * to; }
constexpr size_t charged(size_t n) { return !n ? 0 : n < kPooled ? std::bit_ceil(std::max(n, kStep)) : round_up(n, kGrain); }

inline bool said(const char* name, long& value) {
    char text[32] = {};
    const DWORD n = GetEnvironmentVariableA(name, text, sizeof text);
    if (!n || n >= sizeof text) return false;
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (end == text) return false;
    value = v;
    return true;
}
inline bool hold_asked() {
    long v = 0;
    return said("FORGE_ARENA_HOLD", v) && v != 0;
}

inline int flat_words(int fallback = 256) {
    long v = 0;
    return said("FORGE_ARENA_FLAT", v) && v >= 0 && v <= 1 << 20 ? static_cast<int>(v) : fallback;
}

enum class Tier : uint8_t { decode, state };

struct Habit {
    size_t slab = 8 * MiB, guard = 0;
};
inline Habit habit;

struct SlabShape {
    size_t slab = 8 * MiB, alone = kPooled;
    static SlabShape asked() {
        SlabShape s;
        s.slab = habit.slab;
        long mib = 0;
        if (said("FORGE_ARENA_SLAB_MIB", mib) && mib >= 0 && mib <= 1024) s.slab = static_cast<size_t>(mib) * MiB;
        return s;
    }
    bool packs(size_t n) const { return n < alone && n <= slab; }
};

struct PoolLedger {
    size_t pieces = 0, blocks = 0, asked = 0, held = 0, windows = 0, unpacked = 0, late = 0;
    size_t slack() const { return held - asked; }
    int64_t saved() const { return static_cast<int64_t>(unpacked) - static_cast<int64_t>(windows); }
};

template <class Driver>
class BasicSlabPool {
public:
    explicit BasicSlabPool(Driver d = {}, SlabShape s = SlabShape::asked()) : driver_(std::move(d)), shape_(s) {}
    BasicSlabPool(const BasicSlabPool&) = delete;
    BasicSlabPool& operator=(const BasicSlabPool&) = delete;
    ~BasicSlabPool() { (void)close(); }

    void* take(size_t bytes, Tier tier = Tier::decode) {
        const std::lock_guard<std::mutex> alone(book_);
        if (bytes > SIZE_MAX / 2) return nullptr;
        const size_t n = round_up(std::max<size_t>(bytes, 1), kStep);
        if (tier == Tier::decode && others_) ++late_;
        if (tier != Tier::decode) others_ = true;
        if (!shape_.packs(n)) {
            Block* const b = grow(n, tier, true);
            if (!b) return nullptr;
            b->pieces.emplace(size_t(0), n);
            return b->base;
        }
        Block* best = nullptr;
        size_t at = 0, room = SIZE_MAX;
        for (auto& [base, b] : blocks_) {
            if (b.lone || b.tier != tier) continue;
            for (const auto& [from, size] : b.holes)
                if (size >= n && size < room) best = &b, at = from, room = size;
        }
        if (!best) {
            best = grow(shape_.slab, tier, false);
            if (!best) return nullptr;
            best->holes.emplace(size_t(0), shape_.slab);
            at = 0;
            room = shape_.slab;
        }
        best->holes.erase(at);
        if (room > n) best->holes.emplace(at + n, room - n);
        best->pieces.emplace(at, n);
        return best->base + at;
    }

    bool drop(void* p) {
        const std::lock_guard<std::mutex> alone(book_);
        const auto k = block_of(p);
        if (k == blocks_.end()) return false;
        Block& b = k->second;
        const auto piece = b.pieces.find(static_cast<size_t>(static_cast<uint8_t*>(p) - b.base));
        if (piece == b.pieces.end()) return false;
        if (b.pieces.size() == 1) {
            if (!driver_.drop(b.base)) return false;
            blocks_.erase(k);
            return true;
        }
        if (!driver_.settle()) return false;
        size_t from = piece->first, size = piece->second;
        b.pieces.erase(piece);
        auto next = b.holes.lower_bound(from);
        if (next != b.holes.end() && next->first == from + size) {
            size += next->second;
            next = b.holes.erase(next);
        }
        if (next != b.holes.begin()) {
            const auto before = std::prev(next);
            if (before->first + before->second == from) {
                from = before->first;
                size += before->second;
                b.holes.erase(before);
            }
        }
        b.holes.emplace(from, size);
        return true;
    }

    bool owns(const void* p) {
        const std::lock_guard<std::mutex> alone(book_);
        const auto k = block_of(p);
        return k != blocks_.end() && k->second.pieces.count(static_cast<size_t>(static_cast<const uint8_t*>(p) - k->second.base)) != 0;
    }

    bool close() {
        const std::lock_guard<std::mutex> alone(book_);
        bool clean = true;
        for (auto& [base, b] : blocks_) clean = driver_.drop(b.base) && clean;
        blocks_.clear();
        others_ = false;
        late_ = 0;
        return clean;
    }

    PoolLedger ledger() {
        const std::lock_guard<std::mutex> alone(book_);
        PoolLedger l;
        l.late = late_;
        for (const auto& [base, b] : blocks_) {
            ++l.blocks;
            l.held += b.bytes;
            l.windows += charged(b.bytes);
            for (const auto& [from, size] : b.pieces) {
                ++l.pieces;
                l.asked += size;
                l.unpacked += charged(size);
            }
        }
        return l;
    }
    Driver& driver() { return driver_; }
    const SlabShape& shape() const { return shape_; }

private:
    struct Block {
        uint8_t* base = nullptr;
        size_t bytes = 0;
        Tier tier = Tier::decode;
        bool lone = false;
        std::map<size_t, size_t> pieces, holes;
    };
    using Blocks = std::map<uintptr_t, Block>;

    typename Blocks::iterator block_of(const void* p) {
        const uintptr_t at = reinterpret_cast<uintptr_t>(p);
        auto k = blocks_.upper_bound(at);
        if (k == blocks_.begin()) return blocks_.end();
        --k;
        return at - k->first < k->second.bytes ? k : blocks_.end();
    }
    Block* grow(size_t bytes, Tier tier, bool lone) {
        uint8_t* const base = static_cast<uint8_t*>(driver_.get(bytes));
        if (!base) return nullptr;
        Block& b = blocks_[reinterpret_cast<uintptr_t>(base)];
        b.base = base;
        b.bytes = bytes;
        b.tier = tier;
        b.lone = lone;
        return &b;
    }

    Driver driver_;
    SlabShape shape_;
    std::mutex book_;
    Blocks blocks_;
    bool others_ = false;
    size_t late_ = 0;
};

struct Reading {
    bool known = false, card_known = false;
    uint64_t budget = 0, mine = 0, mine_shared = 0;
    uint64_t used = 0, idle = 0, free = 0;
    uint64_t under() const { return budget > mine ? budget - mine : 0; }
    uint64_t left() const { return card_known ? free : under(); }
};

class DxgiCard {
public:
    static DxgiCard at_bus(int bus) {
        DxgiCard c;
        c.bus_ = bus;
        D3DKMT_ENUMADAPTERS2 e{};
        if (D3DKMTEnumAdapters2(&e) != 0 || !e.NumAdapters) return c;
        std::vector<D3DKMT_ADAPTERINFO> list(e.NumAdapters);
        e.pAdapters = list.data();
        if (D3DKMTEnumAdapters2(&e) != 0) return c;
        list.resize(e.NumAdapters);
        bool found = false;
        for (const D3DKMT_ADAPTERINFO& a : list) {
            UINT count = 0;
            if (!found && room::ask(a.hAdapter, KMTQAITYPE_PHYSICALADAPTERCOUNT, count))
                for (UINT p = 0; p < count && !found; ++p)
                    if (room::bus_of_adapter(a.hAdapter, p, count) == bus) {
                        found = true;
                        c.luid_ = a.AdapterLuid;
                        c.node_ = p;
                    }
            D3DKMT_CLOSEADAPTER close{a.hAdapter};
            D3DKMTCloseAdapter(&close);
        }
        IDXGIFactory4* const f = found ? factory() : nullptr;
        if (f && FAILED(f->EnumAdapterByLuid(c.luid_, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&c.card_)))) c.card_ = nullptr;
        return c;
    }
    DxgiCard() = default;
    DxgiCard(DxgiCard&& o) noexcept : card_(std::exchange(o.card_, nullptr)), luid_(o.luid_), node_(o.node_), bus_(o.bus_) {}
    DxgiCard& operator=(DxgiCard&& o) noexcept {
        std::swap(card_, o.card_);
        luid_ = o.luid_;
        node_ = o.node_;
        bus_ = o.bus_;
        return *this;
    }
    DxgiCard(const DxgiCard&) = delete;
    DxgiCard& operator=(const DxgiCard&) = delete;
    ~DxgiCard() {
        if (card_) card_->Release();
    }

    explicit operator bool() const { return card_ != nullptr; }
    int bus() const { return bus_; }
    UINT node() const { return node_; }

    bool own(Reading& r) const {
        DXGI_QUERY_VIDEO_MEMORY_INFO local{}, shared{};
        r.known = card_ && SUCCEEDED(card_->QueryVideoMemoryInfo(node_, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) &&
                  SUCCEEDED(card_->QueryVideoMemoryInfo(node_, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared));
        r.budget = local.Budget;
        r.mine = local.CurrentUsage;
        r.mine_shared = shared.CurrentUsage;
        return r.known;
    }
    Reading read() const {
        Reading r;
        if (!own(r)) return r;
        D3DKMT_QUERYSTATISTICS_MEMORY_USAGE all{};
        r.card_known = room::usage(luid_, node_, D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL, all);
        r.used = all.AllocatedBytes;
        r.idle = all.ModifiedBytes + all.StandbyBytes;
        r.free = all.FreeBytes + all.ZeroBytes;
        return r;
    }

private:
    static IDXGIFactory4* factory() {
        static IDXGIFactory4* const one = [] {
            IDXGIFactory4* f = nullptr;
            return SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&f))) ? f : nullptr;
        }();
        return one;
    }
    IDXGIAdapter3* card_ = nullptr;
    LUID luid_{};
    UINT node_ = 0;
    int bus_ = -1;
};

enum class Fit : uint8_t { unknown, good, tight, over };

class WddmHeadroomGuard {
public:
    using Look = std::function<Reading()>;
    using Say = std::function<void(const std::string&)>;
    struct Limits {
        uint64_t margin = 256 * MiB;
        uint64_t sway = 160 * MiB;
        uint64_t spare = 0;
    };

    WddmHeadroomGuard() = default;
    WddmHeadroomGuard(std::string name, Look look, Limits limits, Say say = {}) : name_(std::move(name)), look_(std::move(look)), limits_(limits), say_(std::move(say)) {}
    static WddmHeadroomGuard at_bus(int bus, std::string name) { return at_bus(bus, std::move(name), Limits{}); }
    static WddmHeadroomGuard at_bus(int bus, std::string name, Limits limits) {
        auto card = std::make_shared<DxgiCard>(DxgiCard::at_bus(bus));
        return {std::move(name), [card] { return card->read(); }, limits};
    }

    explicit operator bool() const { return static_cast<bool>(look_); }
    Reading now() const { return look_ ? look_() : Reading{}; }

    Fit judge(const Reading& r, uint64_t bytes) const {
        if (!r.known) return Fit::unknown;
        const uint64_t left = r.left() + kept_;
        if (bytes > left) return Fit::over;
        return bytes + limits_.margin > std::min(left, r.under() + kept_) ? Fit::tight : Fit::good;
    }
    Fit before(uint64_t bytes) {
        if (!look_) return Fit::unknown;
        was_ = now();
        recount(was_);
        if (kept_ && !told_kept_) {
            told_kept_ = true;
            tell("the HIP runtime keeps memory it was given back, start the engine with GPU_RESOURCE_CACHE_SIZE=64", was_, kept_);
        }
        coming_ = bytes > kept_ ? bytes - kept_ : 0;
        const Fit f = judge(was_, bytes);
        if (f != told_ && (f == Fit::over || f == Fit::tight)) tell(f == Fit::over ? "WARNING, Windows will move card memory to RAM" : "tight", was_, bytes);
        return told_ = f;
    }
    uint64_t after() {
        if (!look_) return 0;
        const Reading r = now();
        uint64_t gone = 0;
        if (was_.known && r.known && was_.card_known && r.card_known) {
            const uint64_t grew = r.used > was_.used ? r.used - was_.used : 0;
            if (grew + limits_.sway < coming_) gone = coming_ - grew;
        }
        else if (r.known && r.mine > r.budget) gone = r.mine - r.budget;
        if (gone) tell("WARNING, not on the card", r, gone);
        spilled_ = gone;
        coming_ = 0;
        kept_ = 0;
        return gone;
    }
    uint64_t gave_back(uint64_t bytes, const Reading& before) {
        if (!look_ || !before.known) return 0;
        const Reading r = now();
        if (!r.known) return 0;
        const uint64_t returned = before.mine > r.mine ? before.mine - r.mine : 0;
        kept_ = bytes > returned ? bytes - returned : 0;
        if (kept_ <= limits_.sway && kept_ * 2 <= bytes) kept_ = 0;
        mine_then_ = r.mine;
        return kept_;
    }
    uint64_t kept() const { return kept_; }
    template <class Cost> int fit_down(int want, int least, Cost&& cost) {
        if (!look_) return want;
        const Reading r = now();
        recount(r);
        while (want > least && r.known && cost(want) + limits_.spare > r.left() + kept_) want = std::max(least, want / 2);
        return want;
    }
    uint64_t landed(uint64_t bytes) {
        coming_ = bytes;
        return after();
    }
    uint64_t spilled() const { return spilled_; }
    int warnings() const { return warnings_; }

private:
    void recount(const Reading& r) {
        if (!kept_ || !r.known || r.mine >= mine_then_) return;
        kept_ -= std::min(kept_, mine_then_ - r.mine);
        mine_then_ = r.mine;
        if (kept_ <= limits_.sway) kept_ = 0;
    }
    void tell(const char* what, const Reading& r, uint64_t bytes) {
        ++warnings_;
        const auto mib = [](uint64_t b) { return static_cast<unsigned long long>(b / MiB); };
        char line[320];
        std::snprintf(line, sizeof line, "wddm arena %s: %s: %llu MiB asked, %llu left (this program %llu of a budget of %llu, whole card %llu used, %llu free, %llu of ours shared)", name_.c_str(), what,
                      mib(bytes), mib(r.left()), mib(r.mine), mib(r.budget), mib(r.used), mib(r.free), mib(r.mine_shared));
        if (say_) return say_(line);
        std::fprintf(stderr, "%s\n", line);
        std::fflush(stderr);
    }
    std::string name_;
    Look look_;
    Limits limits_{};
    Say say_;
    Reading was_;
    uint64_t coming_ = 0, spilled_ = 0, kept_ = 0, mine_then_ = 0;
    int warnings_ = 0;
    bool told_kept_ = false;
    Fit told_ = Fit::unknown;
};

enum class Clear : uint8_t { none, little, all };

struct RoomShape {
    size_t block = 96 * MiB, step = 4096, little = 4 * MiB;
    Clear clear = Clear::little;
    bool settled = true;
};

struct RoomPlan {
    std::vector<size_t> size, clear, in, at;
    size_t total() const {
        size_t n = 0;
        for (size_t s : size) n += s;
        return n;
    }
};

inline RoomPlan plan_room(const std::vector<size_t>& bytes, const RoomShape& s) {
    RoomPlan p;
    p.size.assign(1, 0);
    p.clear.assign(1, 0);
    p.in.assign(bytes.size(), 0);
    p.at.assign(bytes.size(), 0);
    for (const bool under : {true, false})
        for (size_t i = 0; i < bytes.size(); ++i) {
            if ((bytes[i] < s.little) != under) continue;
            if (p.size.back() >= s.block) p.size.push_back(0), p.clear.push_back(0);
            p.in[i] = p.size.size() - 1;
            p.at[i] = p.size.back();
            p.size.back() += round_up(bytes[i], s.step);
            if (s.clear == Clear::all || (under && s.clear == Clear::little)) p.clear.back() = p.size.back();
        }
    if (const size_t end = p.size.size() - 1; end && p.size[end] < s.block) {
        for (size_t i = 0; i < bytes.size(); ++i)
            if (p.in[i] == end) p.at[i] += p.size[end - 1], --p.in[i];
        if (p.clear[end]) p.clear[end - 1] = p.size[end - 1] + p.clear[end];
        p.size[end - 1] += p.size[end];
        p.size.pop_back();
        p.clear.pop_back();
    }
    if (!p.size.back()) p.size.clear(), p.clear.clear();
    return p;
}

struct Tenant {
    std::function<void(uint8_t*)> seat;
    std::function<size_t(int, int)> bytes;
};

template <class Driver>
class BasicTransientRoom {
public:
    using Stream = typename Driver::Stream;
    explicit BasicTransientRoom(Driver d = {}, RoomShape s = {}) : driver_(std::move(d)), shape_(s), hold_(hold_asked()) {}
    BasicTransientRoom(const BasicTransientRoom&) = delete;
    BasicTransientRoom& operator=(const BasicTransientRoom&) = delete;
    ~BasicTransientRoom() {
        guard_ = nullptr;
        if (!blocks_.empty() && finish()) give_back(false);
    }

    void lodge(Tenant t) { tenants_.push_back(std::move(t)); }
    template <class T> void lodge(T*& p, size_t n) {
        if (n) lodge(Tenant{[&p](uint8_t* at) { p = reinterpret_cast<T*>(at); }, [n](int, int) { return n * sizeof(T); }});
    }
    void evict() { tenants_.clear(); }
    size_t needs(int from, int upto) const { return plan_room(sizes(from, upto), shape_).total(); }

    bool acquire(int from, int upto, Stream owner) {
        if (busy_) return false;
        const std::vector<size_t> want = sizes(from, upto);
        if (!blocks_.empty()) {
            if (owner_ != owner && !finish()) return false;
            if (!plain_ && fits(want)) return seated(owner);
            if (!finish()) return false;
            give_back(true);
        }
        const RoomPlan p = plan_room(want, shape_);
        if (!open(p, owner)) return false;
        had_ = want;
        plain_ = false;
        for (size_t i = 0; i < tenants_.size(); ++i) tenants_[i].seat(blocks_.empty() ? nullptr : blocks_[p.in[i]].at + p.at[i]);
        return true;
    }
    void* acquire(size_t bytes, Stream owner) {
        if (busy_ || !bytes) return nullptr;
        const size_t n = round_up(bytes, shape_.step);
        if (!blocks_.empty()) {
            if (owner_ != owner && !finish()) return nullptr;
            if (plain_ && blocks_[0].bytes >= n) {
                if (shape_.clear != Clear::none && (!driver_.zero(blocks_[0].at, n, owner) || (shape_.settled && !driver_.finish(owner)))) return nullptr;
                (void)seated(owner);
                return blocks_[0].at;
            }
            if (!finish()) return nullptr;
            give_back(true);
        }
        RoomPlan p;
        p.size = {n};
        p.clear = {shape_.clear == Clear::none ? 0 : n};
        if (!open(p, owner)) return nullptr;
        plain_ = true;
        return blocks_[0].at;
    }
    bool join(Stream other) {
        if (!busy_ || !driver_.follow(other, owner_)) return false;
        if (other != owner_ && std::find(joined_.begin(), joined_.end(), other) == joined_.end()) joined_.push_back(other);
        return true;
    }
    bool release(Stream by, bool keep = false) {
        if (blocks_.empty()) {
            busy_ = false;
            return true;
        }
        if (by != owner_) return false;
        if (hold_ || keep) {
            busy_ = false;
            return true;
        }
        if (!finish()) return false;
        give_back(true);
        return true;
    }

    void hold(bool on) { hold_ = on; }
    bool holds() const { return hold_; }
    bool is_open() const { return !blocks_.empty(); }
    size_t bytes() const {
        size_t n = 0;
        for (const Block& b : blocks_) n += b.bytes;
        return n;
    }
    size_t blocks() const { return blocks_.size(); }
    void watch(WddmHeadroomGuard* g) { guard_ = g; }
    Driver& driver() { return driver_; }
    const RoomShape& shape() const { return shape_; }

private:
    struct Block {
        uint8_t* at;
        size_t bytes;
    };
    std::vector<size_t> sizes(int from, int upto) const {
        std::vector<size_t> n(tenants_.size());
        for (size_t i = 0; i < n.size(); ++i) n[i] = tenants_[i].bytes(from, upto);
        return n;
    }
    bool fits(const std::vector<size_t>& want) const {
        if (want.size() != had_.size()) return false;
        for (size_t i = 0; i < want.size(); ++i)
            if (want[i] > had_[i]) return false;
        return true;
    }
    bool seated(Stream owner) {
        owner_ = owner;
        joined_.clear();
        return busy_ = true;
    }
    bool finish() {
        bool idle = driver_.finish(owner_);
        for (const Stream s : joined_) idle = driver_.finish(s) && idle;
        return idle;
    }
    void give_back(bool seats) {
        if (seats && !plain_)
            for (const Tenant& t : tenants_) t.seat(nullptr);
        const Reading before = guard_ ? guard_->now() : Reading{};
        const size_t gone = bytes();
        for (; !blocks_.empty(); blocks_.pop_back()) (void)driver_.drop(blocks_.back().at);
        if (guard_) (void)guard_->gave_back(gone, before);
        joined_.clear();
        had_.clear();
        busy_ = false;
    }
    bool open(const RoomPlan& p, Stream owner) {
        if (guard_) (void)guard_->before(p.total());
        owner_ = owner;
        plain_ = true;
        for (size_t i = 0; i < p.size.size(); ++i) {
            uint8_t* const at = static_cast<uint8_t*>(driver_.get(p.size[i]));
            const bool taken = at != nullptr;
            if (taken) blocks_.push_back({at, p.size[i]});
            if (!taken || (p.clear[i] && !driver_.zero(at, p.clear[i], owner))) {
                (void)driver_.finish(owner);
                give_back(false);
                return false;
            }
        }
        if (shape_.settled && !driver_.finish(owner)) {
            give_back(false);
            return false;
        }
        if (guard_) (void)guard_->after();
        return seated(owner);
    }

    Driver driver_;
    RoomShape shape_;
    std::vector<Tenant> tenants_;
    std::vector<Block> blocks_;
    std::vector<size_t> had_;
    std::vector<Stream> joined_;
    Stream owner_{};
    WddmHeadroomGuard* guard_ = nullptr;
    bool hold_ = false, busy_ = false, plain_ = false;
};

}

#if defined(__HIP__)
#include "vram_slab.hpp"

namespace forge::arena {

struct HipDriver {
    using Stream = hipStream_t;
    int dev = -1;
    bool here() const { return dev >= 0 && hipSetDevice(dev) == hipSuccess; }
    void* get(size_t bytes) const {
        void* p = nullptr;
        if (here() && hipMalloc(&p, bytes + habit.guard) == hipSuccess && p) return p;
        (void)hipGetLastError();
        return nullptr;
    }
    bool drop(void* p) const { return here() && hipFree(p) == hipSuccess; }
    bool settle() const { return here() && hipDeviceSynchronize() == hipSuccess; }
    bool zero(void* p, size_t bytes, Stream s) const { return here() && hipMemsetAsync(p, 0, bytes, s) == hipSuccess; }
    bool finish(Stream s) const { return s ? here() && hipStreamSynchronize(s) == hipSuccess : settle(); }
    bool follow(Stream who, Stream whom) const {
        if (who == whom) return true;
        hipEvent_t e = nullptr;
        if (!here() || hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess) return false;
        const bool ok = hipEventRecord(e, whom) == hipSuccess && hipStreamWaitEvent(who, e, 0) == hipSuccess;
        return hipEventDestroy(e) == hipSuccess && ok;
    }
};

using StaticSlabPool = BasicSlabPool<HipDriver>;
using TransientRoom = BasicTransientRoom<HipDriver>;

inline StaticSlabPool& pool_on(int dev) {
    static std::mutex door;
    static auto& pools = *new std::map<int, std::unique_ptr<StaticSlabPool>>;
    const std::lock_guard<std::mutex> alone(door);
    std::unique_ptr<StaticSlabPool>& p = pools[dev];
    if (!p) p = std::make_unique<StaticSlabPool>(HipDriver{dev});
    return *p;
}

}
#endif
