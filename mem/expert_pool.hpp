#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace forge {

constexpr int64_t GIB = 1ll << 30;
constexpr int SSD = -1, RAM = 0;

struct Card {
    int slots = 0, swaps = 0;
};

struct Swap {
    int id, out, into, card, slot;
    int from[2], to[2];
};

struct Read {
    int expert, plane, slot;
};

using Slots = std::array<int, 2>;

struct RamLock {
    int planes = 1;
    std::array<int64_t, 2> plane_bytes{};
    Slots most{}, least{};
    std::array<double, 2> mix{1, 1};
    int64_t reserve = 12 * GIB, slack = GIB;

    Slots start(int64_t avail) const { return slots(avail - reserve); }

    Slots follow(int64_t avail, Slots have) const {
        if (avail >= reserve && avail <= reserve + slack) return have;
        int64_t held = 0;
        for (int p = 0; p < planes; ++p) held += have[p] * plane_bytes[p];
        return slots(held + avail - reserve - (avail > reserve ? slack : 0));
    }

    Slots slots(int64_t budget) const {
        budget = std::max<int64_t>(0, budget);
        double unit = 0;
        for (int p = 0; p < planes; ++p) unit += mix[p] * double(plane_bytes[p]);
        Slots n{};
        const auto add = [&](int p, int64_t more) { n[p] = int(std::max<int64_t>(least[p], std::min<int64_t>(most[p], n[p] + more))); };
        for (int p = 0; p < planes; ++p) add(p, int64_t(double(budget) * mix[p] / unit));
        for (int p = 0; p < planes; ++p) {
            int64_t left = budget;
            for (int q = 0; q < planes; ++q) left -= n[q] * plane_bytes[q];
            add(p, left >= 0 ? left / plane_bytes[p] : -((plane_bytes[p] - 1 - left) / plane_bytes[p]));
        }
        return n;
    }
};

inline int64_t free_ram() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    return GlobalMemoryStatusEx(&m) ? int64_t(m.ullAvailPhys) : 0;
}

class Arena {
  public:
    Arena(size_t slot_bytes, int most) : bytes_(slot_bytes), most_(most) {
        if (slot_bytes % 4096) throw std::invalid_argument("a RAM slot is whole 4 KiB pages");
        base_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, std::max<size_t>(1, bytes_ * size_t(most)), MEM_RESERVE, PAGE_NOACCESS));
        if (!base_) throw std::runtime_error("no address space for the RAM slots");
        room(MARGIN);
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    ~Arena() {
        VirtualFree(base_, 0, MEM_RELEASE);
        room(-held_ * int64_t(bytes_) - MARGIN);
    }

    uint8_t* at(int slot) const { return base_ + size_t(slot) * bytes_; }
    int held() const { return held_.load(std::memory_order_acquire); }
    int most() const { return most_; }
    size_t slot_bytes() const { return bytes_; }

    size_t open(std::span<const int> slots) {
        room(int64_t(slots.size()) * int64_t(bytes_));
        size_t done = 0;
        for (; done < slots.size(); ++done) {
            uint8_t* p = at(slots[done]);
            if (slots[done] >= most_ || !VirtualAlloc(p, bytes_, MEM_COMMIT, PAGE_READWRITE)) break;
            if (!VirtualLock(p, bytes_)) {
                VirtualFree(p, bytes_, MEM_DECOMMIT);
                break;
            }
            ++held_;
        }
        room(-int64_t(slots.size() - done) * int64_t(bytes_));
        return done;
    }

    int open_first(int count, int hands) {
        count = std::clamp(count, 0, most_);
        hands = std::clamp(hands, 1, std::max(1, count));
        room(int64_t(count) * int64_t(bytes_));
        std::vector<int> done(size_t(hands), 0);
        const auto first = [&](int h) { return int(int64_t(count) * h / hands); };
        const auto work = [&](int h) {
            for (int s = first(h); s < first(h + 1); ++s, ++done[size_t(h)]) {
                if (!VirtualAlloc(at(s), bytes_, MEM_COMMIT, PAGE_READWRITE)) return;
                if (!VirtualLock(at(s), bytes_)) {
                    VirtualFree(at(s), bytes_, MEM_DECOMMIT);
                    return;
                }
            }
        };
        std::vector<std::thread> crew;
        for (int h = 1; h < hands; ++h) crew.emplace_back(work, h);
        work(0);
        for (std::thread& t : crew) t.join();
        int whole = 0, h = 0;
        while (h < hands && done[size_t(h)] == first(h + 1) - first(h)) whole += done[size_t(h++)];
        if (h < hands) whole += done[size_t(h)];
        for (++h; h < hands; ++h)
            for (int s = first(h); s < first(h) + done[size_t(h)]; ++s) {
                VirtualUnlock(at(s), bytes_);
                VirtualFree(at(s), bytes_, MEM_DECOMMIT);
            }
        held_ += whole;
        room(-int64_t(count - whole) * int64_t(bytes_));
        return whole;
    }

    void close(std::span<const int> slots) {
        for (int s : slots) {
            VirtualUnlock(at(s), bytes_);
            VirtualFree(at(s), bytes_, MEM_DECOMMIT);
            --held_;
        }
        room(-int64_t(slots.size()) * int64_t(bytes_));
    }

  private:
    static constexpr int64_t MARGIN = 64ll << 20;

    static void room(int64_t change) {
        SIZE_T low = 0, high = 0;
        DWORD flags = 0;
        const HANDLE me = GetCurrentProcess();
        if (!change || !GetProcessWorkingSetSizeEx(me, &low, &high, &flags)) return;
        const int64_t want = std::max<int64_t>(204800, int64_t(low) + change);
        SetProcessWorkingSetSizeEx(me, SIZE_T(want), std::max<SIZE_T>(high, SIZE_T(want) + (SIZE_T(512) << 20)), QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    }

    size_t bytes_;
    int most_;
    std::atomic<int> held_{0};
    uint8_t* base_ = nullptr;
};

class ExpertPool {
  public:
    ExpertPool(std::span<const int> hottest_first, std::span<const Card> cards, std::span<const int> ram_slots, int spare = 6, int admit = 2, int halve = 64)
        : order_(hottest_first.begin(), hottest_first.end()), cards_{Card{}}, planes_(int(ram_slots.size())), admit_(admit), halve_(halve) {
        const int n = int(order_.size());
        std::vector<int> rank(n, -1);
        for (int i = 0; i < n; ++i) {
            if (order_[i] < 0 || order_[i] >= n || rank[order_[i]] >= 0) throw std::invalid_argument("hottest_first must name every expert once");
            rank[order_[i]] = i;
        }
        if (planes_ < 1 || planes_ > 2) throw std::invalid_argument("one or two kinds of RAM slot");
        cards_.insert(cards_.end(), cards.begin(), cards.end());
        place_.assign(n, SSD);
        card_slot_.assign(n, -1);
        uses_.assign(n, 0);
        moving_.assign(n, 0);
        arriving_.assign(n, 0);
        seen_.assign(n, 0);
        pins_.assign(n, 0);
        bool swaps = false;
        for (const Card& c : cards_) {
            card_owner_.emplace_back(c.slots, -1);
            swaps |= c.swaps > 0;
        }
        spare = std::min({swaps ? spare : 0, n, *std::min_element(ram_slots.begin(), ram_slots.end())});
        for (int p = 0; p < planes_; ++p) {
            ram_[p].assign(n, -1);
            ram_owner_[p].assign(ram_slots[p], -1);
            open_[p].assign(ram_slots[p], 1);
            stamp_[p].resize(n);
            for (int e = 0; e < n; ++e) stamp_[p][e] = n - 1 - rank[e];
            for (int s = ram_slots[p] - 1; s >= spare; --s) free_[p].push_back(s);
            for (int s = spare - 1; s >= 0; --s) spare_[p].push_back(s);
        }
        seq_ = step_start_ = n;
        settle();
    }

    int experts() const { return int(order_.size()); }
    int planes() const { return planes_; }
    int cards() const { return int(cards_.size()) - 1; }
    int place(int e) const { return place_[e]; }
    int card_slot(int e) const { return card_slot_[e]; }
    int ram_slot(int e, int p = 0) const { return ram_[p][e]; }
    int64_t stamp(int e, int p = 0) const { return stamp_[p][e]; }
    int card_owner(int card, int slot) const { return card_owner_[card][slot]; }
    int ram_owner(int slot, int p = 0) const { return ram_owner_[p][slot]; }
    int ram_open(int p = 0) const { return int(std::count(open_[p].begin(), open_[p].end(), 1)); }
    std::span<const int> waits() const { return waits_; }
    std::span<const int> changed() const { return changed_; }
    std::span<const int> hottest_first() const { return order_; }

    std::span<const Swap> begin_step() {
        changed_.clear();
        commit();
        plan();
        wanted_.clear();
        if (++steps_ % halve_ == 0)
            for (int64_t& u : uses_) u >>= 1;
        step_start_ = seq_;
        return swaps_;
    }

    void landed(int id, bool down = true, bool up = true) {
        for (Flight& f : flights_)
            if (f.swap.id == id) {
                f.down |= down;
                f.up |= up;
            }
    }

    void done(int stage = 0) {
        if (stage >= int(in_use_.size())) in_use_.resize(size_t(stage) + 1);
        for (int e : in_use_[stage]) --pins_[e];
        in_use_[stage].clear();
    }

    std::span<const Read> serve(std::span<const int> experts, const uint8_t* both = nullptr, int stage = 0) {
        done(stage);
        in_use_[stage].assign(experts.begin(), experts.end());
        reads_.clear();
        waits_.clear();
        for (size_t i = 0; i < experts.size(); ++i, ++seq_) {
            const int e = experts[i];
            ++pins_[e];
            stamp_[0][e] = seq_;
            if (planes_ > 1 && (!both || both[i])) stamp_[1][e] = seq_;
        }
        ++epoch_;
        for (int e : experts) {
            if (place_[e] > RAM) continue;
            ++uses_[e];
            wanted_.push_back(e);
            if (arriving_[e] && first_time(e)) waits_.push_back(e);
        }
        for (int p = 0; p < planes_; ++p) {
            ++epoch_;
            missing_.clear();
            for (size_t i = 0; i < experts.size(); ++i) {
                const int e = experts[i];
                if (place_[e] <= RAM && ram_[p][e] < 0 && (p == 0 || !both || both[i]) && first_time(e)) missing_.push_back(e);
            }
            if (!missing_.empty()) load(p);
        }
        return reads_;
    }

    std::vector<int> shut_slots(int k, int p = 0) const {
        std::vector<int> shut;
        for (int s = 0; int(shut.size()) < k; ++s)
            if (s >= int(open_[p].size()) || !open_[p][s]) shut.push_back(s);
        return shut;
    }

    std::vector<int> resize_ram(int slots, int p = 0) {
        const int have = ram_open(p);
        std::vector<int> changed;
        if (slots < have) {
            const size_t k = size_t(have - slots);
            while (changed.size() < k && !free_[p].empty()) changed.push_back(pop(free_[p]));
            for (int s : coldest(ram_owner_[p], p, k - changed.size(), seq_)) {
                drop(p, s);
                changed.push_back(s);
            }
            for (int s : changed) open_[p][s] = 0;
            return changed;
        }
        changed = shut_slots(slots - have, p);
        if (!changed.empty() && changed.back() >= int(open_[p].size())) {
            open_[p].resize(size_t(changed.back()) + 1, 0);
            ram_owner_[p].resize(size_t(changed.back()) + 1, -1);
        }
        for (int s : changed) open_[p][s] = 1;
        free_[p].insert(free_[p].end(), changed.rbegin(), changed.rend());
        return changed;
    }

    void exchange(int in, int out, int slot, Slots ram) {
        const int card = place_[out];
        card_owner_[card][card_slot_[out]] = -1;
        card_slot_[out] = -1;
        for (int p = 0; p < planes_; ++p) {
            const int left = ram_[p][in];
            open_[p][left] = 0;
            ram_owner_[p][left] = -1;
            ram_[p][in] = -1;
            if (ram[p] >= int(open_[p].size())) {
                open_[p].resize(size_t(ram[p]) + 1, 0);
                ram_owner_[p].resize(size_t(ram[p]) + 1, -1);
            }
            open_[p][ram[p]] = 1;
            house(p, out, ram[p]);
        }
        if (slot >= int(card_owner_[card].size())) card_owner_[card].resize(size_t(slot) + 1, -1);
        seat(in, card, slot);
    }

    void admit(int e, int slot) {
        if (place_[e] != SSD) throw std::logic_error("only an expert left on disk can be admitted");
        for (int p = 0; p < planes_; ++p) {
            if (slot >= int(open_[p].size())) {
                open_[p].resize(size_t(slot) + 1, 0);
                ram_owner_[p].resize(size_t(slot) + 1, -1);
            }
            open_[p][slot] = 1;
        }
        for (int p = planes_ - 1; p >= 0; --p) house(p, e, slot);
    }

    void trade(int one, int two, int one_to, int two_to) {
        const int a = place_[one], b = place_[two];
        card_owner_[a][card_slot_[one]] = card_owner_[b][card_slot_[two]] = -1;
        if (one_to >= int(card_owner_[b].size())) card_owner_[b].resize(size_t(one_to) + 1, -1);
        if (two_to >= int(card_owner_[a].size())) card_owner_[a].resize(size_t(two_to) + 1, -1);
        seat(one, b, one_to);
        seat(two, a, two_to);
    }

    std::vector<Read> fill(int limit, int p = 0) {
        std::vector<Read> reads;
        for (int e : order_) {
            if (int(reads.size()) >= limit || free_[p].empty()) break;
            if (place_[e] > RAM || ram_[p][e] >= 0) continue;
            reads.push_back({e, p, pop(free_[p])});
            house(p, e, reads.back().slot);
        }
        return reads;
    }

  private:
    struct Flight {
        Swap swap;
        bool down, up = false, settled = false;
    };

    static int pop(std::vector<int>& v) {
        const int s = v.back();
        v.pop_back();
        return s;
    }

    bool first_time(int e) {
        if (seen_[e] == epoch_) return false;
        seen_[e] = epoch_;
        return true;
    }

    void seat(int e, int card, int slot) {
        place_[e] = int8_t(card);
        card_slot_[e] = slot;
        card_owner_[card][slot] = e;
    }

    void house(int p, int e, int slot) {
        ram_[p][e] = slot;
        ram_owner_[p][slot] = e;
        if (p == 0) place_[e] = RAM;
    }

    void drop(int p, int slot) {
        const int e = ram_owner_[p][slot];
        if (e < 0) return;
        ram_[p][e] = ram_owner_[p][slot] = -1;
        if (p == 0 && place_[e] == RAM) place_[e] = SSD;
    }

    void settle() {
        std::vector<int> fill(cards_.size(), 0);
        size_t i = 0;
        for (bool swaps : {false, true})
            for (; i < order_.size(); ++i) {
                int best = 0;
                for (int c = 1; c < int(cards_.size()); ++c) {
                    if ((cards_[c].swaps > 0) != swaps || fill[c] >= cards_[c].slots) continue;
                    if (!best || double(fill[c]) / cards_[c].slots < double(fill[best]) / cards_[best].slots) best = c;
                }
                if (!best) break;
                seat(order_[i], best, fill[best]++);
            }
        for (int p = 0; p < planes_; ++p)
            for (size_t j = i; j < order_.size() && !free_[p].empty(); ++j) house(p, order_[j], pop(free_[p]));
    }

    std::vector<int> coldest(const std::vector<int>& owner, int p, size_t k, int64_t before) {
        std::vector<int> out;
        if (!k) return out;
        const std::vector<int64_t>& stamp = stamp_[p];
        for (int s = 0; s < int(owner.size()); ++s) {
            const int e = owner[s];
            if (e >= 0 && stamp[e] < before && !pins_[e] && !moving_[e] && !arriving_[e]) out.push_back(s);
        }
        const auto older = [&](int a, int b) { return stamp[owner[a]] < stamp[owner[b]]; };
        if (k < out.size()) {
            std::nth_element(out.begin(), out.begin() + ptrdiff_t(k), out.end(), older);
            out.resize(k);
        }
        std::sort(out.begin(), out.end(), older);
        return out;
    }

    void commit() {
        size_t kept = 0;
        for (Flight& f : flights_) {
            const Swap& s = f.swap;
            if (f.down && !f.settled) {
                f.settled = true;
                if (s.out >= 0) arriving_[s.out] = 0;
            }
            if (!(f.down && f.up) || pins_[s.into]) {
                flights_[kept++] = f;
                continue;
            }
            for (int p = 0; p < planes_; ++p) {
                drop(p, s.from[p]);
                (s.out >= 0 ? spare_ : free_)[p].push_back(s.from[p]);
            }
            moving_[s.into] = 0;
            seat(s.into, s.card, s.slot);
            changed_.push_back(s.into);
        }
        flights_.resize(kept);
    }

    void plan() {
        swaps_.clear();
        std::vector<int> keys;
        ++epoch_;
        for (int e : wanted_) {
            bool ok = first_time(e) && uses_[e] >= admit_ && place_[e] == RAM && !moving_[e] && !arriving_[e];
            for (int p = 0; p < planes_; ++p) ok = ok && ram_[p][e] >= 0;
            if (ok) keys.push_back(e);
        }
        std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return uses_[a] > uses_[b]; });
        size_t next = 0;
        for (int c = 1; c < int(cards_.size()); ++c) {
            std::vector<uint8_t> flying(cards_[c].slots, 0);
            int room = cards_[c].swaps;
            for (const Flight& f : flights_)
                if (f.swap.card == c) {
                    flying[f.swap.slot] = 1;
                    --room;
                }
            if (room <= 0 || next == keys.size()) continue;
            std::vector<int>& owner = card_owner_[c];
            std::vector<int> empty;
            for (int s = 0; s < int(owner.size()); ++s)
                if (owner[s] < 0 && !flying[s]) empty.push_back(s);
            const std::vector<int> cold = coldest(owner, 0, size_t(room), step_start_);
            size_t at_empty = 0, at_cold = 0;
            const auto spares = [&] { return !spare_[0].empty() && (planes_ < 2 || !spare_[1].empty()); };
            for (; next < keys.size() && room > 0 && (at_empty < empty.size() || (at_cold < cold.size() && spares())); --room) {
                const int e = keys[next++];
                Swap w{swap_count_++, -1, e, c, -1, {-1, -1}, {-1, -1}};
                if (at_empty < empty.size()) {
                    w.slot = empty[at_empty++];
                } else {
                    w.slot = cold[at_cold++];
                    w.out = owner[w.slot];
                    owner[w.slot] = card_slot_[w.out] = -1;
                    arriving_[w.out] = 1;
                    uses_[w.out] = 0;
                    changed_.push_back(w.out);
                    for (int p = 0; p < planes_; ++p) {
                        w.to[p] = pop(spare_[p]);
                        house(p, w.out, w.to[p]);
                    }
                }
                moving_[e] = 1;
                for (int p = 0; p < planes_; ++p) w.from[p] = ram_[p][e];
                flights_.push_back({w, w.out < 0});
                swaps_.push_back(w);
            }
        }
    }

    void load(int p) {
        const size_t have = free_[p].size();
        const std::vector<int> victims = coldest(ram_owner_[p], p, missing_.size() > have ? missing_.size() - have : 0, seq_);
        size_t next = 0;
        for (int e : missing_) {
            const int slot = !free_[p].empty() ? pop(free_[p]) : next < victims.size() ? victims[next++] : -1;
            if (slot >= 0) {
                drop(p, slot);
                house(p, e, slot);
            }
            reads_.push_back({e, p, slot});
        }
    }

    std::vector<int> order_;
    std::vector<Card> cards_;
    int planes_, admit_, halve_;
    std::vector<int8_t> place_;
    std::vector<int> card_slot_;
    std::vector<std::vector<int>> card_owner_;
    std::array<std::vector<int>, 2> ram_, ram_owner_, free_, spare_;
    std::array<std::vector<uint8_t>, 2> open_;
    std::array<std::vector<int64_t>, 2> stamp_;
    std::vector<int64_t> uses_;
    std::vector<uint8_t> moving_, arriving_;
    std::vector<uint32_t> seen_;
    std::vector<int> wanted_, waits_, missing_, changed_;
    std::vector<int> pins_;
    std::vector<std::vector<int>> in_use_;
    std::vector<Flight> flights_;
    std::vector<Swap> swaps_;
    std::vector<Read> reads_;
    int64_t seq_ = 0, step_start_ = 0, steps_ = 0;
    int swap_count_ = 0;
    uint32_t epoch_ = 0;
};

}
