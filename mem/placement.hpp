#pragma once
#include "expert_pool.hpp"
#include "paced_loader.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>

namespace forge {

struct ExpertHome {
    int card = SSD;
    int slot = -1;
    const uint8_t* ram[2] = {};
};

struct PlacementConfig {
    int layers = 0;
    int experts = 0;
    int planes = 2;
    std::array<size_t, 2> plane_bytes{};
    std::array<std::filesystem::path, 2> files;
    std::vector<int> hottest_first;
    std::vector<int> card_slots;
    std::vector<int> ring_slots;
    std::vector<int> spare_slots;
    std::vector<std::array<std::vector<uint32_t>, 2>> seats;
    int ram_slots = -1;
    int64_t ram_reserve = 12 * GIB;
    std::vector<uint8_t*> scratch;
    std::vector<uint8_t*> copy_scratch;
    std::shared_ptr<void> scratch_owner;
    std::vector<std::array<std::filesystem::path, 2>> copies;
    bool ram_later = false;
    int64_t heal_slack = 256ll << 20;
    int lock_hands = 4;
    std::function<int64_t()> free = free_ram;
    std::function<void(int card, int slot, int plane, const uint8_t* bytes)> seed;
    std::function<void(uint8_t* const planes[2])> dress;
};

class ExpertPlacement {
  public:
    static constexpr uint32_t NONE = ~0u;
    static constexpr size_t PAGE = 4096;

    static size_t slot_bytes(size_t plane) { return (plane + PAGE - 1) & ~(PAGE - 1); }
    static size_t scratch_bytes(size_t plane) { return slot_bytes(plane) + PAGE; }

    explicit ExpertPlacement(PlacementConfig cfg) : cfg_(std::move(cfg)) {
        const int n = cfg_.layers * cfg_.experts;
        if (cfg_.layers < 1 || cfg_.experts < 1 || cfg_.planes < 1 || cfg_.planes > 2) throw std::invalid_argument("placement shape");
        if (int(cfg_.hottest_first.size()) != n) throw std::invalid_argument("the heat order must name every expert once");
        cfg_.ring_slots.resize(cfg_.card_slots.size(), 0);
        cfg_.spare_slots.resize(cfg_.card_slots.size(), 0);
        cfg_.seats.resize(cfg_.card_slots.size());
        for (int s : cfg_.spare_slots) ram_spares_ += s;
        std::vector<Card> cards;
        int on_cards = 0;
        for (int& s : cfg_.card_slots) {
            s = std::clamp(s, 0, n - on_cards);
            on_cards += s;
            cards.push_back({s, 0});
        }
        size_t pair = 0;
        for (int p = 0; p < cfg_.planes; ++p) pair += slot_bytes(cfg_.plane_bytes[p]);
        pair_ = int64_t(pair);
        free_at_load_ = cfg_.free();
        const int64_t room = std::max<int64_t>(0, free_at_load_ - cfg_.ram_reserve);
        const int full = (cfg_.ram_slots < 0 ? n - on_cards : std::min(cfg_.ram_slots, n - on_cards)) + ram_spares_;
        const int want = int(std::min<int64_t>(full, room / pair_));
        for (int p = 0; p < cfg_.planes; ++p) arena_[p].emplace(slot_bytes(cfg_.plane_bytes[p]), std::max(1, full));
        last_slot_ = full;
        cards_ = cards;
        spares_most_ = ram_spares_;
        divide(cfg_.ram_later ? want : lock(want));
        table_.assign(cards.size(), std::vector<uint32_t>(size_t(n) * 2, NONE));
        where_.assign(size_t(n), 0);
        generation_.assign(size_t(cfg_.layers), 0);
        for (int e = 0; e < n; ++e) {
            const int c = pool_->place(e);
            if (c <= RAM) continue;
            sit(c, e, uint32_t(pool_->card_slot(e)));
            where_[size_t(e)] = uint8_t(c);
        }
        load();
        for (int e : cfg_.hottest_first)
            if (pool_->place(e) == SSD) lacking_.push_back(e);
        lacking_.resize(std::min(lacking_.size(), size_t(last_slot_ - next_slot_)));
        if (!lacking_.empty()) healer_ = std::thread([this] { heal(); });
    }

    ExpertPlacement(const ExpertPlacement&) = delete;
    ExpertPlacement& operator=(const ExpertPlacement&) = delete;
    ~ExpertPlacement() {
        stop_.store(true);
        for (std::thread& t : readers_) t.join();
        if (healer_.joinable()) healer_.join();
    }

    bool settled() const { return settled_.load(std::memory_order_acquire); }
    void settle() {
        std::unique_lock<std::mutex> hold(door_);
        moved_.wait(hold, [this] { return settled() || !why_.empty(); });
        if (!why_.empty()) throw std::runtime_error(why_);
    }

    int adopt() {
        if (!healed_.load(std::memory_order_acquire)) return 0;
        std::lock_guard<std::mutex> hold(heal_door_);
        for (const auto& [k, slot] : arrived_) pool_->admit(k, slot);
        const int n = int(arrived_.size());
        arrived_.clear();
        healed_.store(0, std::memory_order_release);
        told_ += n;
        if (const int left = on_disk(); !left || told_ >= 200) {
            std::fprintf(stderr, "%d experts came into RAM, %d still on disk, %.1f GB of RAM free\n", told_, left, double(cfg_.free()) / double(GIB));
            std::fflush(stderr);
            told_ = 0;
            if (!left) guest_room_.clear();
        }
        return n;
    }
    int64_t ram_short() const { return int64_t(on_disk()) * pair_; }
    int64_t free_at_load() const { return free_at_load_; }

    void call(std::span<const int> keys) {
        guest_of_.assign(keys.begin(), keys.end());
        if (keys.empty()) return;
        const size_t each[2] = {scratch_bytes(cfg_.plane_bytes[0]), cfg_.planes > 1 ? scratch_bytes(cfg_.plane_bytes[1]) : 0};
        if (guest_room_.size() < keys.size()) guest_room_.resize(keys.size());
        guest_at_.assign(keys.size(), {});
        std::atomic<size_t> next{0};
        const auto work = [&] {
            Handle f[2];
            open(f);
            for (size_t i; (i = next.fetch_add(1)) < keys.size();) {
                if (!guest_room_[i]) guest_room_[i].reset(static_cast<uint8_t*>(VirtualAlloc(nullptr, each[0] + each[1], MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)));
                if (!guest_room_[i]) throw std::runtime_error("no memory for an expert read from disk");
                uint8_t* const to[2] = {guest_room_[i].get(), guest_room_[i].get() + each[0]};
                for (int p = 0; p < cfg_.planes; ++p) guest_at_[i][size_t(p)] = read(f[p].h, p, keys[i], to[p], Priority::Small);
            }
        };
        std::vector<std::future<void>> hands;
        for (size_t t = 1; t < std::min<size_t>(6, keys.size()); ++t) hands.push_back(std::async(std::launch::async, work));
        std::exception_ptr bad;
        try {
            work();
        } catch (...) {
            bad = std::current_exception();
        }
        for (auto& h : hands)
            try {
                h.get();
            } catch (...) {
                bad = std::current_exception();
            }
        if (bad) std::rethrow_exception(bad);
    }
    std::array<const uint8_t*, 2> guest(int k) const {
        const auto at = std::find(guest_of_.begin(), guest_of_.end(), k);
        return at == guest_of_.end() ? std::array<const uint8_t*, 2>{} : guest_at_[size_t(at - guest_of_.begin())];
    }

    int layers() const { return cfg_.layers; }
    int experts() const { return cfg_.experts; }
    int cards() const { return int(table_.size()); }
    int key(int layer, int expert) const { return layer * cfg_.experts + expert; }

    ExpertHome home(int k) const {
        ExpertHome h;
        h.card = pool_->place(k);
        h.slot = pool_->card_slot(k);
        for (int p = 0; p < cfg_.planes; ++p)
            if (const int s = pool_->ram_slot(k, p); s >= 0) h.ram[p] = arena_[p]->at(s);
        if (h.ram[0] && !settled()) await(k);
        return h;
    }

    std::span<const uint8_t> where(int layer) const { return std::span<const uint8_t>(where_).subspan(size_t(layer) * size_t(cfg_.experts), size_t(cfg_.experts)); }
    std::span<const uint32_t> table(int card, int layer) const {
        return std::span<const uint32_t>(table_[size_t(card - 1)]).subspan(size_t(layer) * size_t(cfg_.experts) * 2, size_t(cfg_.experts) * 2);
    }

    std::array<uint32_t, 2> seat(int card, uint32_t slot) const {
        const auto& s = cfg_.seats[size_t(card - 1)];
        if (slot == NONE) return {NONE, NONE};
        return {s[0].empty() ? slot : s[0].at(slot), s[1].empty() ? slot : s[1].at(slot)};
    }

    void exchange(int in, int out, int slot, int ram) {
        const int card = pool_->place(out);
        pool_->exchange(in, out, slot, {ram, ram});
        sit(card, out, NONE);
        sit(card, in, uint32_t(slot));
        where_[size_t(out)] = 0;
        where_[size_t(in)] = uint8_t(card);
        changed(in, out);
    }

    void trade(int one, int two, int one_to, int two_to) {
        const int a = pool_->place(one), b = pool_->place(two);
        pool_->trade(one, two, one_to, two_to);
        sit(a, one, NONE);
        sit(b, two, NONE);
        sit(b, one, uint32_t(one_to));
        sit(a, two, uint32_t(two_to));
        where_[size_t(one)] = uint8_t(b);
        where_[size_t(two)] = uint8_t(a);
        changed(one, two);
    }

    uint64_t generation(int layer) const { return generation_[size_t(layer)]; }

    int card(int k) const { return where_[size_t(k)]; }
    std::span<const int> ram_spares() const { return spares_; }
    uint8_t* ram_at(int slot, int p) const { return arena_[p]->at(slot); }
    int ram_slot(int k, int p = 0) const { return pool_->ram_slot(k, p); }
    size_t plane_bytes(int p) const { return cfg_.plane_bytes[size_t(p)]; }
    int planes() const { return cfg_.planes; }
    std::span<const int> hottest_first() const { return cfg_.hottest_first; }
    int spare_first(int card) const { return ring_first(card) + ring_slots(card); }
    int spare_slots(int card) const { return cfg_.spare_slots[size_t(card - 1)]; }

    std::span<uint8_t> ram(int plane) const {
        return arena_[plane] ? std::span<uint8_t>(arena_[plane]->at(0), size_t(arena_[plane]->held()) * arena_[plane]->slot_bytes()) : std::span<uint8_t>();
    }

    int card_slots(int card) const { return cfg_.card_slots[size_t(card - 1)]; }
    int ring_first(int card) const { return cfg_.card_slots[size_t(card - 1)]; }
    int ring_slots(int card) const { return cfg_.ring_slots[size_t(card - 1)]; }
    int in_ram() const { return arena_[0] ? std::min(pool_->ram_open(0), pool_->experts() - on_cards()) : 0; }
    int on_cards() const { return int(std::count_if(where_.begin(), where_.end(), [](uint8_t c) { return c != 0; })); }
    int from_copies() const { return from_copies_.load(); }
    int on_disk() const { return pool_->experts() - on_cards() - in_ram(); }

  private:
    enum State : uint8_t { WAITING, TAKEN, LANDED };

    int lock(int want) {
        for (int p = 0; p < cfg_.planes; ++p) want = arena_[p]->open_first(want, cfg_.lock_hands);
        std::vector<int> all(static_cast<size_t>(last_slot_));
        std::iota(all.begin(), all.end(), 0);
        for (int p = 0; p < cfg_.planes; ++p) arena_[p]->close(std::span<const int>(all).first(size_t(arena_[p]->held())).subspan(size_t(want)));
        return want;
    }

    void divide(int slots) {
        next_slot_ = slots;
        ram_spares_ = std::min(spares_most_, slots);
        slots -= ram_spares_;
        spares_.clear();
        for (int s = 0; s < ram_spares_; ++s) spares_.push_back(slots + s);
        const std::vector<int> ram(size_t(cfg_.planes), slots);
        pool_.emplace(cfg_.hottest_first, cards_, ram, 0);
    }

    void queue_ram() {
        for (int k : cfg_.hottest_first)
            if (!where_[size_t(k)] && pool_->ram_slot(k) >= 0) jobs_.push_back(k);
    }

    void open_ram() {
        const int planned = next_slot_, got = lock(planned);
        std::unique_lock<std::mutex> hold(door_);
        if (got < planned) {
            moved_.wait(hold, [this] { return cards_ready_.load() || !why_.empty(); });
            if (!why_.empty()) return;
            divide(got);
            jobs_.resize(cards_due_);
            queue_ram();
        }
        ram_open_.store(true, std::memory_order_release);
        if (done_.load() == jobs_.size()) settled_.store(true, std::memory_order_release);
        moved_.notify_all();
    }

    void sit(int card, int k, uint32_t slot) {
        const auto s = seat(card, slot);
        std::copy(s.begin(), s.end(), table_[size_t(card - 1)].begin() + ptrdiff_t(k) * 2);
    }

    void changed(int one, int two) {
        ++generation_[size_t(one / cfg_.experts)];
        ++generation_[size_t(two / cfg_.experts)];
    }

    struct Handle {
        HANDLE h = INVALID_HANDLE_VALUE;
        Handle() = default;
        explicit Handle(HANDLE of) : h(of) {}
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        ~Handle() {
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
    };

    void open(Handle (&f)[2]) const {
        for (int p = 0; p < cfg_.planes; ++p) {
            f[p].h = CreateFileW(cfg_.files[p].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            if (f[p].h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + cfg_.files[p].string());
        }
    }

    bool open_copy(size_t i, Handle (&f)[2]) const {
        for (int p = 0; p < cfg_.planes; ++p) {
            const Handle own{CreateFileW(cfg_.files[p].c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr)};
            f[p].h = CreateFileW(cfg_.copies[i][p].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            LARGE_INTEGER size[2]{};
            FILETIME written[2]{};
            if (own.h == INVALID_HANDLE_VALUE || f[p].h == INVALID_HANDLE_VALUE || !GetFileSizeEx(own.h, &size[0]) || !GetFileSizeEx(f[p].h, &size[1]) || size[0].QuadPart != size[1].QuadPart ||
                !GetFileTime(own.h, nullptr, nullptr, &written[0]) || !GetFileTime(f[p].h, nullptr, nullptr, &written[1]) || CompareFileTime(&written[0], &written[1])) {
                std::fprintf(stderr, "experts are not read from %s: it is missing or not the same file\n", cfg_.copies[i][p].string().c_str());
                return false;
            }
        }
        return true;
    }

    const uint8_t* read(HANDLE f, int p, int k, uint8_t* scratch, Priority rank = Priority::Bulk, int copy = -1) const {
        const uint64_t at = uint64_t(k) * cfg_.plane_bytes[p], from = at & ~uint64_t(PAGE - 1);
        const size_t lead = size_t(at - from), bytes = (lead + cfg_.plane_bytes[p] + PAGE - 1) & ~(PAGE - 1);
        OVERLAPPED o{};
        o.Offset = DWORD(from);
        o.OffsetHigh = DWORD(from >> 32);
        DWORD got = 0;
        PacedPool::Turn turn;
        if (copy < 0) turn = PacedPool::shared().enter(rank);
        if (!ReadFile(f, scratch, DWORD(bytes), &got, &o) || got < lead + cfg_.plane_bytes[p])
            throw std::runtime_error("expert " + std::to_string(k) + " could not be read from " + (copy >= 0 ? cfg_.copies[size_t(copy)][p] : cfg_.files[p]).string() + " (error " + std::to_string(GetLastError()) + ")");
        return scratch + lead;
    }

    void await(int k) const {
        std::atomic<uint8_t>& s = state_[size_t(k)];
        if (s.load(std::memory_order_acquire) == LANDED) return;
        std::unique_lock<std::mutex> hold(door_);
        if (s.load(std::memory_order_acquire) == WAITING) asked_.push_back(k);
        moved_.wait(hold, [&] { return s.load(std::memory_order_acquire) == LANDED || !why_.empty(); });
        if (!why_.empty()) throw std::runtime_error(why_);
    }

    int claim() {
        const auto take = [this](int k) {
            uint8_t was = WAITING;
            return state_[size_t(k)].compare_exchange_strong(was, TAKEN);
        };
        if (cards_ready_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> hold(door_);
            while (!asked_.empty()) {
                const int k = asked_.back();
                asked_.pop_back();
                if (take(k)) return k;
            }
        }
        for (;;) {
            const size_t i = next_.fetch_add(1);
            if (i >= cards_due_ && !ram_open_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> hold(door_);
                moved_.wait(hold, [this] { return ram_open_.load() || stop_.load() || !why_.empty(); });
                if (!ram_open_.load()) return -1;
            }
            if (i >= jobs_.size()) return -1;
            if (take(jobs_[i])) return jobs_[i];
        }
    }

    void fetch(const HANDLE (&f)[2], int k, uint8_t* scratch, int copy) {
        const int card = where_[size_t(k)];
        const auto read = [&](HANDLE h, int p, int k, uint8_t* scratch) { return this->read(h, p, k, scratch, Priority::Bulk, copy); };
        if (card) {
            for (int p = 0; p < cfg_.planes; ++p) cfg_.seed(card, int(seat(card, uint32_t(pool_->card_slot(k)))[size_t(p)]), p, read(f[p], p, k, scratch));
            return;
        }
        uint8_t* to[2] = {};
        for (int p = 0; p < cfg_.planes; ++p) {
            to[p] = arena_[p]->at(pool_->ram_slot(k, p));
            std::memcpy(to[p], read(f[p], p, k, scratch), cfg_.plane_bytes[p]);
        }
        if (cfg_.dress) cfg_.dress(to);
    }

    void landed(int k, bool on_card) {
        const size_t have = done_.fetch_add(1) + 1;
        std::lock_guard<std::mutex> hold(door_);
        state_[size_t(k)].store(LANDED, std::memory_order_release);
        if (on_card && ++cards_done_ == cards_due_) cards_ready_.store(true, std::memory_order_release);
        if (ram_open_.load() && have == jobs_.size()) settled_.store(true, std::memory_order_release);
        moved_.notify_all();
    }

    void reader(uint8_t* scratch, int copy) {
        try {
            Handle f[2], other[2];
            open(f);
            bool from_copy = copy >= 0 && open_copy(size_t(copy), other);
            if (copy >= 0 && !from_copy) return;
            const HANDLE h[2] = {f[0].h, f[1].h}, c[2] = {other[0].h, other[1].h};
            for (int k; !stop_.load(std::memory_order_relaxed) && (k = claim()) >= 0;) {
                try {
                    fetch(from_copy ? c : h, k, scratch, from_copy ? copy : -1);
                    from_copies_ += from_copy;
                } catch (const std::exception& e) {
                    if (!from_copy) throw;
                    std::fprintf(stderr, "%s; the first file is read instead\n", e.what());
                    from_copy = false;
                    fetch(h, k, scratch, -1);
                }
                landed(k, where_[size_t(k)] != 0);
                if (copy >= 0 && !from_copy) return;
            }
        } catch (const std::exception& e) {
            stop_.store(true);
            std::lock_guard<std::mutex> hold(door_);
            if (why_.empty()) why_ = e.what();
            moved_.notify_all();
        }
    }

    void heal() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        try {
            const auto rest = [this](int ms) {
                for (; ms > 0 && !stop_.load(std::memory_order_relaxed); ms -= 50) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                return !stop_.load(std::memory_order_relaxed);
            };
            while (!settled())
                if (!rest(50)) return;
            Handle f[2];
            open(f);
            size_t most = 0;
            for (int p = 0; p < cfg_.planes; ++p) most = std::max(most, scratch_bytes(cfg_.plane_bytes[p]));
            const Pages scratch(static_cast<uint8_t*>(VirtualAlloc(nullptr, most, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)));
            if (!scratch) return;
            for (size_t at = 0; at < lacking_.size() && !stop_.load(std::memory_order_relaxed);) {
                const int64_t fits = (cfg_.free() - cfg_.ram_reserve - cfg_.heal_slack) / pair_;
                std::vector<int> slots(size_t(std::clamp<int64_t>(fits, 0, std::min<int64_t>(16, int64_t(lacking_.size() - at)))));
                std::iota(slots.begin(), slots.end(), next_slot_);
                size_t got = slots.size();
                for (int p = 0; p < cfg_.planes && got; ++p) {
                    const size_t now = arena_[p]->open(std::span<const int>(slots).first(got));
                    for (int q = 0; q < p; ++q) arena_[q]->close(std::span<const int>(slots).first(got).subspan(now));
                    got = now;
                }
                if (!got) {
                    if (!rest(500)) return;
                    continue;
                }
                for (size_t i = 0; i < got; ++i, ++at, ++next_slot_) {
                    uint8_t* to[2] = {};
                    for (int p = 0; p < cfg_.planes; ++p) {
                        to[p] = arena_[p]->at(next_slot_);
                        std::memcpy(to[p], read(f[p].h, p, lacking_[at], scratch.get()), cfg_.plane_bytes[p]);
                    }
                    if (cfg_.dress) cfg_.dress(to);
                    std::lock_guard<std::mutex> hold(heal_door_);
                    arrived_.push_back({lacking_[at], next_slot_});
                    healed_.store(int(arrived_.size()), std::memory_order_release);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "experts left on disk stay there: %s\n", e.what());
        }
    }

    void load() {
        state_ = std::make_unique<std::atomic<uint8_t>[]>(size_t(pool_->experts()));
        for (int k = 0; k < pool_->experts(); ++k)
            if (where_[size_t(k)]) jobs_.push_back(k);
        cards_due_ = jobs_.size();
        if (cfg_.ram_later) {
            queue_ram();
        } else {
            for (int k = 0; k < pool_->experts(); ++k)
                if (!where_[size_t(k)] && pool_->ram_slot(k) >= 0) jobs_.push_back(k);
            std::sort(jobs_.begin(), jobs_.end());
        }
        cards_ready_.store(!cards_due_);
        ram_open_.store(!cfg_.ram_later);
        settled_.store(jobs_.empty());
        if (jobs_.empty()) {
            ram_open_.store(true);
            return;
        }
        if (cfg_.scratch.empty()) throw std::invalid_argument("placement needs a scratch buffer a reader");
        for (uint8_t* s : cfg_.scratch) readers_.emplace_back([this, s] { reader(s, -1); });
        for (size_t i = 0; i < cfg_.copy_scratch.size() && !cfg_.copies.empty(); ++i) readers_.emplace_back([this, i] { reader(cfg_.copy_scratch[i], int(i % cfg_.copies.size())); });
        if (cfg_.ram_later) open_ram();
        bool failed = false;
        {
            std::unique_lock<std::mutex> hold(door_);
            moved_.wait(hold, [this] { return !why_.empty() || (cfg_.ram_later ? cards_ready_.load() : settled()); });
            failed = !why_.empty();
        }
        if (!failed && cfg_.ram_later) return;
        for (std::thread& t : readers_) t.join();
        readers_.clear();
        if (!why_.empty()) throw std::runtime_error(why_);
    }

    PlacementConfig cfg_;
    std::optional<Arena> arena_[2];
    std::optional<ExpertPool> pool_;
    std::vector<std::vector<uint32_t>> table_;
    std::vector<uint8_t> where_;
    std::vector<uint64_t> generation_;
    std::vector<int> spares_;
    int ram_spares_ = 0;
    std::vector<int> jobs_;
    std::unique_ptr<std::atomic<uint8_t>[]> state_;
    std::atomic<size_t> next_{0}, done_{0};
    std::atomic<int> from_copies_{0};
    std::atomic<bool> stop_{false}, cards_ready_{false}, ram_open_{false}, settled_{false};
    std::vector<Card> cards_;
    int spares_most_ = 0;
    size_t cards_done_ = 0, cards_due_ = 0;
    mutable std::mutex door_;
    mutable std::condition_variable moved_;
    mutable std::vector<int> asked_;
    std::string why_;
    std::vector<std::thread> readers_;
    struct Freed {
        void operator()(uint8_t* p) const { VirtualFree(p, 0, MEM_RELEASE); }
    };
    using Pages = std::unique_ptr<uint8_t, Freed>;
    int64_t pair_ = 1, free_at_load_ = 0;
    int next_slot_ = 0, last_slot_ = 0, told_ = 0;
    std::vector<int> lacking_;
    std::mutex heal_door_;
    std::vector<std::pair<int, int>> arrived_;
    std::atomic<int> healed_{0};
    std::vector<int> guest_of_;
    std::vector<Pages> guest_room_;
    std::vector<std::array<const uint8_t*, 2>> guest_at_;
    std::thread healer_;
};

}
