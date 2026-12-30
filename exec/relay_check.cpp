#include "relay.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace forge::relay;

namespace {

constexpr u32 kLanes = 8, kLayers = 6, kWords = 100, kCells = cells_of(kWords), kStop = 2 * kLayers * kCells * 4;
int bad = 0;

struct PlainTag {
    u32 tag;
    explicit PlainTag(const Handoff& h) : tag(h.tag) {}
    u32 operator()(u32, u32, u32, u32) const { return tag; }
};

struct Faults {
    bool tear = false, reorder = false, mute_stop = false, frozen = false;
    int lose_card = -1, lose_cell = -1;
    u32 lose_chunk = 0, lose_layer = 0, late_ms = 0;
};
struct Late {
    u32 at;
    Cell v;
};
struct Host {
    std::vector<std::atomic<u32>> words = std::vector<std::atomic<u32>>(kStop + 1);
    std::atomic<u32> taken[2][kLayers] = {};
};

u64 ticks() { return (u64) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() / 10; }

struct Truth {
    std::vector<std::vector<u32>> after;
    Truth(u32 read, u32 chunks) {
        std::vector<u32> s(kLayers * kWords);
        for (u32 c = 0; c < chunks; ++c) {
            for (u32 l = 0; l < kLayers; ++l) work(s.data() + l * kWords, read + c, l);
            after.push_back(s);
        }
    }
    static void work(u32* s, u32 tag, u32 l) {
        for (u32 i = 0; i < kWords; ++i) s[i] = i % 5 ? stir(s[i] + i, tag * 31 + l) : s[i];
    }
};

struct ThreadPort {
    Host& host;
    const Faults& f;
    u32 base;
    std::mt19937& dice;
    u32 (&ledger)[4];
    u32* data;
    bool lose;
    std::vector<Late>& held;

    bool dead(u32 read) const { return ledger[0] == read; }
    bool halted(u32 read) const { return host.words[kStop].load(std::memory_order_relaxed) == read; }
    void halt(u32 read) const {
        if (!f.mute_stop) host.words[kStop].store(read, std::memory_order_relaxed);
    }
    void fail(u32 read, u32 why, u32 tag, u32 site) const {
        if (ledger[0] == read) return;
        ledger[0] = read;
        ledger[1] = why;
        ledger[2] = tag;
        ledger[3] = site;
    }
    u64 now() const { return f.frozen ? 0 : ticks(); }
    void nap() const { std::this_thread::yield(); }
    u32 word(u32 i) const { return data[i]; }
    void land(u32 i, u32 v) const { data[i] = v; }
    Cell load(u32 c) const {
        u32 v[4], order[4] = {0, 1, 2, 3};
        if (f.tear) std::shuffle(order, order + 4, dice);
        for (u32 i : order) v[i] = host.words[base + c * 4 + i].load(std::memory_order_relaxed);
        return {v[0], v[1], v[2], v[3]};
    }
    void put(u32 at, Cell v) const {
        const u32 w[4] = {v.x, v.y, v.z, v.w};
        u32 order[4] = {0, 1, 2, 3};
        if (f.tear) std::shuffle(order, order + 4, dice);
        for (u32 i : order) {
            host.words[at + i].store(w[i], std::memory_order_relaxed);
            if (f.tear && dice() % 4 == 0) std::this_thread::yield();
        }
    }
    void store(u32 c, Cell v) const {
        const u32 at = base + c * 4;
        if (lose && (f.lose_cell < 0 || (u32) f.lose_cell == c)) {
            if (f.late_ms) held.push_back({at, v});
            return;
        }
        if (f.reorder) held.push_back({at, v});
        else put(at, v);
    }
};

struct Outcome {
    bool ok[2] = {}, wrong = false, overrun = false;
    u32 note[2][4] = {};
    double ms = 0;
    std::vector<u32> state[2];
    std::vector<Late> late[2];
    bool late_at(int card, const Faults& f) const {
        const u32 chunk = note[card][2] - note[card][0];
        return note[card][1] == kLate && note[card][3] == f.lose_layer && (chunk == f.lose_chunk || chunk == f.lose_chunk + 1);
    }
};

template <class Mark = Seal>
Outcome relay(Host& host, u32 read, u32 chunks, const Faults& f, u32 seed, u32 wait_ms) {
    Outcome out;
    const Truth truth(read, chunks);
    std::atomic<int> ready{0};
    std::atomic<bool> wrong{false}, overrun{false};
    for (auto& side : host.taken)
        for (auto& t : side) t = 0;
    const u64 began = ticks();
    const auto card = [&](u32 me) {
        std::mt19937 dice(seed * 2 + me);
        u32 ledger[4] = {};
        std::vector<u32>& state = out.state[me];
        state.assign(kLayers * kWords, 0);
        ++ready;
        while (ready.load() < 2) std::this_thread::yield();
        const auto each_lane = [&](auto&& body) {
            u32 lanes[kLanes];
            for (u32 i = 0; i < kLanes; ++i) lanes[i] = i;
            std::shuffle(lanes, lanes + kLanes, dice);
            for (u32 i : lanes) body(i);
        };
        run_legs(me, chunks, kLayers, [&](Leg leg) {
            u32* const data = state.data() + leg.layer * kWords;
            if (leg.kind == Leg::Work) {
                Truth::work(data, read + leg.chunk, leg.layer);
                return true;
            }
            const bool lose = leg.kind == Leg::Give && (int) me == f.lose_card && leg.chunk == f.lose_chunk && leg.layer == f.lose_layer;
            std::vector<Late> held;
            const u32 side = leg.chunk & 1u;
            const ThreadPort port{host, f, (side * kLayers + leg.layer) * kCells * 4, dice, ledger, data, lose, held};
            const Handoff h{read, read + leg.chunk, leg.layer, kWords, wait_ms * 100000u, f.frozen ? 20000u : ~0u};
            if (leg.kind == Leg::Give) {
                if (!port.dead(read) && leg.chunk >= 2 && host.taken[side][leg.layer].load() != read + leg.chunk - 2) overrun = true;
                each_lane([&](u32 lane) { give<Mark>(port, h, lane, kCells, kLanes); });
                if (lose) out.late[me] = held;
                else {
                    std::shuffle(held.begin(), held.end(), dice);
                    for (const Late& x : held) port.put(x.at, x.v);
                }
            } else {
                each_lane([&](u32 lane) { take<Mark>(port, h, lane, kCells, kLanes); });
                if (ledger[0] != read) {
                    const u32* want = truth.after[leg.chunk].data() + leg.layer * kWords;
                    if (!std::equal(want, want + kWords, data)) wrong = true;
                    host.taken[side][leg.layer] = read + leg.chunk;
                }
            }
            return true;
        });
        out.ok[me] = ledger[0] != read;
        std::copy(ledger, ledger + 4, out.note[me]);
    };
    std::thread a(card, 0u), b(card, 1u);
    a.join();
    b.join();
    out.ms = (double) (ticks() - began) / 1e5;
    out.wrong = wrong;
    out.overrun = overrun;
    for (u32 me = 0; me < 2; ++me)
        if (out.ok[me] && out.state[me] != truth.after.back()) out.wrong = true;
    return out;
}

void expect(const std::string& name, bool ok, const std::string& more = "") {
    if (!ok) ++bad;
    printf("%s %-66s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
    fflush(stdout);
}

void healthy(const std::string& name, Faults f, int runs) {
    Host host;
    u32 read = 1;
    int wrong = 0, failed = 0, overrun = 0;
    for (int i = 0; i < runs; ++i) {
        const u32 chunks = 1 + (u32) i % 9;
        const Outcome o = relay(host, read, chunks, f, (u32) i, 5000);
        read += chunks;
        wrong += o.wrong;
        overrun += o.overrun;
        failed += !(o.ok[0] && o.ok[1]);
    }
    expect(name, !wrong && !failed && !overrun, std::to_string(runs) + " reads, " + std::to_string(wrong) + " wrong, " + std::to_string(failed) + " failed, " + std::to_string(overrun) + " overrun");
}

void broken(const std::string& name, const std::function<Faults(std::mt19937&, u32)>& make, int runs) {
    constexpr u32 wait_ms = 150;
    std::mt19937 dice(7);
    int wrong = 0, passed = 0, again = 0, unnamed = 0;
    double longest = 0;
    for (int i = 0; i < runs; ++i) {
        Host host;
        const u32 chunks = 2 + (u32) i % 6;
        const Faults f = make(dice, chunks);
        const Outcome o = relay(host, 1, chunks, f, (u32) i, wait_ms);
        wrong += o.wrong;
        passed += o.ok[0] && o.ok[1];
        unnamed += !(o.late_at(1, f) || o.late_at(0, f));
        longest = std::max(longest, o.ms);
        u32 ledger[4] = {};
        std::vector<Late> none;
        const ThreadPort port{host, f, 0, dice, ledger, nullptr, false, none};
        const bool two = i % 2;
        std::thread straggler([&] {
            for (const auto& late : o.late)
                for (const Late& x : late) {
                    port.put(x.at, x.v);
                    if (two) std::this_thread::yield();
                }
        });
        if (!two) straggler.join();
        const Outcome next = relay(host, 1 + chunks, chunks, Faults{}, (u32) i, two ? 100 : 5000);
        if (two) straggler.join();
        wrong += next.wrong;
        again += !two && !(next.ok[0] && next.ok[1]);
    }
    const double limit = 5000;
    expect(name, !wrong && !passed && !again && unnamed * 10 <= runs && longest < limit, std::to_string(runs) + " reads, " + std::to_string(wrong) + " wrong, " + std::to_string(passed) + " passed, " + std::to_string(again) + " failed after, " + std::to_string(unnamed) + " misnamed, longest " + std::to_string((int) longest) + " ms of " + std::to_string((int) limit));
}

void seals() {
    std::mt19937 dice(3);
    int through = 0, stale = 0, moved = 0;
    for (u32 n = 0; n < 2000000; ++n) {
        const Handoff h{1, dice(), dice() % 64, 3, 0, 0}, old{1, h.tag - 1 - dice() % 8, h.site, 3, 0, 0};
        const Seal now(h), before(old);
        u32 v[3] = {dice(), dice(), dice()};
        const u32 c = dice() % 100000, w = now(c, v[0], v[1], v[2]);
        stale += before(c, v[0], v[1], v[2]) == w;
        moved += now(c + 1, v[0], v[1], v[2]) == w;
        v[n % 3] ^= 1u << dice() % 32;
        through += now(c, v[0], v[1], v[2]) == w;
    }
    expect("seal: one old word, an old tag, a neighbour's cell", !through && !stale && !moved, std::to_string(through) + ", " + std::to_string(stale) + ", " + std::to_string(moved) + " of 2000000 accepted");
}

Faults lost(std::mt19937& dice, u32 chunks) {
    Faults f;
    f.lose_chunk = dice() % chunks;
    f.lose_card = (int) (f.lose_chunk & 1u);
    f.lose_layer = dice() % kLayers;
    return f;
}

}

int main() {
    seals();
    healthy("relay: clean wire", {}, 400);
    Faults torn;
    torn.tear = true;
    healthy("relay: torn cells", torn, 400);
    Faults mixed;
    mixed.reorder = true;
    healthy("relay: cells in any order", mixed, 400);
    mixed.tear = true;
    healthy("relay: torn and in any order", mixed, 400);
    broken("relay: one cell never comes", [](std::mt19937& d, u32 n) {
        Faults f = lost(d, n);
        f.lose_cell = (int) (d() % kCells);
        return f;
    }, 30);
    broken("relay: a whole hand-off never comes", lost, 30);
    broken("relay: never comes, and the stop word is lost too", [](std::mt19937& d, u32 n) {
        Faults f = lost(d, n);
        f.mute_stop = true;
        return f;
    }, 30);
    broken("relay: comes after the wait, into the next read", [](std::mt19937& d, u32 n) {
        Faults f = lost(d, n);
        f.late_ms = 1;
        f.tear = f.reorder = true;
        return f;
    }, 30);
    broken("relay: never comes, and the clock stands still", [](std::mt19937& d, u32 n) {
        Faults f = lost(d, n);
        f.frozen = true;
        return f;
    }, 10);
    {
        int wrong = 0;
        Host host;
        for (u32 i = 0, read = 1; i < 400; ++i, read += 9) wrong += relay<PlainTag>(host, read, 9, torn, i, 5000).wrong;
        expect("control: a plain tag lets torn cells through", wrong > 0, std::to_string(wrong) + " of 400 reads wrong");
    }
    printf("%s\n", bad ? "RELAY_CHECK FAILED" : "RELAY_CHECK OK");
    return bad ? 1 : 0;
}
