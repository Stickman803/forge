#include "wddm_arena.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <random>
#include <set>
#include <thread>

using namespace forge::arena;

static int bad = 0, all = 0;
static void expect(const std::string& name, bool ok, const std::string& more = "") {
    ++all;
    bad += !ok;
    std::printf("%s %-92s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
}

struct Card {
    using Stream = int;
    struct Job {
        uint8_t* at;
        size_t bytes;
    };
    std::mutex mu;
    int id = 0;
    bool real = true, idle = true;
    int gets = 0, fail_at = -1, finishes = 0, settles = 0, foreign = 0, busy_frees = 0;
    size_t now = 0, peak = 0, room = SIZE_MAX, spilled = 0;
    uint8_t* top = nullptr;
    std::map<uint8_t*, size_t> blocks;
    std::map<uint8_t*, std::unique_ptr<uint8_t[]>> store;
    std::map<Stream, std::deque<Job>> queued;
    std::set<std::pair<Stream, Stream>> follows;
    std::vector<size_t> asked;

    void run(Stream s) {
        for (const Job& j : queued[s])
            if (real) std::memset(j.at, 0, j.bytes);
        queued[s].clear();
    }
    bool raced(Stream by, const uint8_t* at, size_t bytes) {
        for (const auto& [s, jobs] : queued)
            if (s != by && !follows.count({by, s}))
                for (const Job& j : jobs)
                    if (at < j.at + j.bytes && j.at < at + bytes) return true;
        return false;
    }
};
struct Fake {
    using Stream = int;
    std::shared_ptr<Card> c = std::make_shared<Card>();
    void* get(size_t n) const {
        const std::lock_guard<std::mutex> l(c->mu);
        if (c->gets++ == c->fail_at) return nullptr;
        uint8_t* p;
        if (c->real) {
            auto store = std::make_unique<uint8_t[]>(n + 256);
            std::memset(store.get(), 0xFF, n + 256);
            p = reinterpret_cast<uint8_t*>(round_up(reinterpret_cast<uintptr_t>(store.get()), 256));
            c->store.emplace(p, std::move(store));
        } else {
            if (!c->top) c->top = reinterpret_cast<uint8_t*>(uintptr_t(c->id + 1) << 42);
            p = c->top;
            c->top += round_up(n, 65536) + 65536;
        }
        c->blocks.emplace(p, n);
        c->asked.push_back(n);
        c->now += n;
        c->peak = std::max(c->peak, c->now);
        c->spilled = c->now > c->room ? c->now - c->room : 0;
        return p;
    }
    bool drop(void* p) const {
        const std::lock_guard<std::mutex> l(c->mu);
        const auto b = c->blocks.find(static_cast<uint8_t*>(p));
        if (b == c->blocks.end()) return ++c->foreign, false;
        for (const auto& [s, jobs] : c->queued)
            for (const Card::Job& j : jobs)
                if (j.at >= b->first && j.at < b->first + b->second) ++c->busy_frees;
        c->now -= b->second;
        c->spilled = c->now > c->room ? c->now - c->room : 0;
        c->store.erase(b->first);
        c->blocks.erase(b);
        return true;
    }
    bool settle() const { return ++c->settles, c->idle; }
    bool zero(void* p, size_t n, Stream s) const { return c->queued[s].push_back({static_cast<uint8_t*>(p), n}), true; }
    bool finish(Stream s) const {
        ++c->finishes;
        if (!c->idle) return false;
        c->run(s);
        return true;
    }
    bool follow(Stream who, Stream whom) const { return c->follows.insert({who, whom}), true; }
};
using Pool = BasicSlabPool<Fake>;
using Room = BasicTransientRoom<Fake>;

static Fake far_card(int id = 0) {
    Fake f;
    f.c->real = false;
    f.c->id = id;
    return f;
}

static void cost() {
    expect("a block under 4 MiB is charged a power of two, one of 4 MiB or more what it holds", charged(MiB) == MiB && charged(MiB + 4096) == 2 * MiB && charged(3 * MiB) == 4 * MiB && charged(4 * MiB) == 4 * MiB && charged(4 * MiB + 1) == 4 * MiB + kGrain && charged(13 * MiB + 4096) == 13 * MiB + kGrain && !charged(0));
    expect("4,096 bytes added to a 2 MiB weight cost 2 MiB", charged(2 * MiB + 4096) - charged(2 * MiB) == 2 * MiB);
    struct {
        double mib;
        int many;
        double took;
    } const recorded[] = {{1.0039, 24, 64.2}, {6.5039, 12, 79.1}, {11.3789, 12, 137.8}, {22.7539, 12, 274.8}, {52.0039, 12, 627.2}};
    bool near_all = true;
    for (const auto& t : recorded) {
        const size_t each = charged(static_cast<size_t>(t.mib * static_cast<double>(MiB))) * static_cast<size_t>(t.many);
        const double says = static_cast<double>(each) / static_cast<double>(MiB) * (257.0 / 256.0);
        near_all = near_all && (t.mib < 4 ? says <= t.took : std::abs(says - t.took) < 1.0);
    }
    expect("the charge agrees with what Windows showed on the cards", near_all);
}

static void placing() {
    Fake f;
    Pool p(f, {64 << 10, 32 << 10});
    std::mt19937 rng(7);
    std::map<uint8_t*, size_t> live;
    bool straight = true, apart = true, inside = true, kept = true;
    std::map<uint8_t*, uint8_t> mark;
    size_t n = 0;
    for (int i = 0; i < 60000; ++i) {
        if (live.size() < 40 || (live.size() < 400 && rng() % 2)) {
            const size_t bytes = 1 + rng() % (rng() % 16 ? 9000 : 50000);
            uint8_t* const at = static_cast<uint8_t*>(p.take(bytes, rng() % 3 ? Tier::decode : Tier::state));
            straight = straight && at && reinterpret_cast<uintptr_t>(at) % 256 == 0;
            const auto next = live.lower_bound(at);
            apart = apart && (next == live.end() || at + bytes <= next->first) && (next == live.begin() || std::prev(next)->first + std::prev(next)->second <= at);
            auto b = f.c->blocks.upper_bound(at);
            inside = inside && b != f.c->blocks.begin() && (--b, at + bytes <= b->first + b->second);
            mark[at] = static_cast<uint8_t>(++n);
            std::memset(at, mark[at], bytes);
            live[at] = bytes;
        } else {
            auto k = live.begin();
            std::advance(k, static_cast<long>(rng() % live.size()));
            for (size_t j = 0; j < k->second; j += 97) kept = kept && k->first[j] == mark[k->first];
            kept = kept && k->first[k->second - 1] == mark[k->first] && p.drop(k->first);
            mark.erase(k->first);
            live.erase(k);
        }
    }
    expect("60,000 takes and drops: every piece starts on 256 bytes", straight);
    expect("no two pieces overlap and none leaves its block", apart && inside);
    expect("no piece was written over by another", kept);
    const PoolLedger l = p.ledger();
    size_t want = 0;
    for (const auto& [at, bytes] : live) want += round_up(bytes, 256);
    expect("the ledger is exact to the byte", l.pieces == live.size() && l.asked == want && l.held == f.c->now && l.blocks == f.c->blocks.size());
    for (const auto& [at, bytes] : live) (void)p.drop(at);
    expect("the last piece out gives every block back", f.c->blocks.empty() && f.c->now == 0 && !f.c->foreign);
    expect("a stranger's pointer and a second drop are refused", !p.drop(&n) && !p.drop(live.begin()->first) && !p.owns(&n));
    expect("a size that wraps is refused", !p.take(SIZE_MAX) && f.c->blocks.empty());
}

static void growing() {
    const Fake f = far_card();
    Pool p(f, SlabShape{});
    std::vector<uint8_t*> at;
    for (int i = 0; i < 8; ++i) at.push_back(static_cast<uint8_t*>(p.take(MiB)));
    expect("eight pieces of 1 MiB fill one slab of 8 with nothing added", f.c->blocks.size() == 1 && f.c->now == 8 * MiB && at[7] == at[0] + 7 * MiB && p.ledger().slack() == 0);
    (void)p.take(256);
    expect("the ninth opens a second slab", f.c->blocks.size() == 2 && f.c->now == 16 * MiB);
    (void)p.take(4 * MiB);
    (void)p.take(52 * MiB);
    expect("4 MiB and up get a block of exactly their size", f.c->asked[2] == 4 * MiB && f.c->asked[3] == 52 * MiB);
    expect("a dropped piece is used again, after the card has settled", p.drop(at[3]) && f.c->settles == 1 && p.take(MiB) == at[3]);
    expect("neighbouring holes join", p.drop(at[1]) && p.drop(at[3]) && p.drop(at[2]) && p.take(3 * MiB) == at[1]);
    const Fake g = far_card();
    Pool wide(g, {64 * MiB, 64 * MiB});
    for (int i = 0; i < 22; ++i) (void)wide.take(3 * MiB);
    expect("slabs of 64 MiB when asked for: 21 pieces of 3 MiB, then a new one", g.c->blocks.size() == 2 && g.c->now == 128 * MiB);
    const Fake h = far_card();
    Pool none(h, {0, kPooled});
    for (int i = 0; i < 5; ++i) (void)none.take(MiB);
    expect("a slab size of 0 turns packing off: one block a piece", h.c->blocks.size() == 5 && h.c->now == 5 * MiB);
    (void)SetEnvironmentVariableA("FORGE_ARENA_SLAB_MIB", "64");
    const bool set = SlabShape::asked().slab == 64 * MiB;
    (void)SetEnvironmentVariableA("FORGE_ARENA_SLAB_MIB", "junk");
    const bool junk = SlabShape::asked().slab == 8 * MiB;
    (void)SetEnvironmentVariableA("FORGE_ARENA_SLAB_MIB", nullptr);
    expect("FORGE_ARENA_SLAB_MIB sets the size, nonsense leaves it", set && junk && SlabShape::asked().slab == 8 * MiB);
    const Fake k = far_card();
    Pool two(k, SlabShape{});
    for (int i = 0; i < 100; ++i) (void)two.take(2 * MiB + 4096);
    const PoolLedger l = two.ledger();
    expect("a hundred weights of 2 MiB and 4 KB: 400 MiB one by one, under 280 packed", l.unpacked == 400 * MiB && l.windows < 280 * MiB && l.saved() > int64_t(120 * MiB), std::to_string(l.windows / MiB) + " MiB");
}

static void tiers() {
    const Fake f = far_card();
    Pool p(f, SlabShape{});
    uint8_t* const hot = static_cast<uint8_t*>(p.take(MiB, Tier::decode));
    uint8_t* const drafter = static_cast<uint8_t*>(p.take(MiB, Tier::decode));
    uint8_t* const state = static_cast<uint8_t*>(p.take(MiB, Tier::state));
    expect("writing and drafter weights share a slab, chat state gets its own", drafter == hot + MiB && f.c->blocks.size() == 2 && (state < hot || state >= hot + 8 * MiB));
    expect("weights taken first are not late", p.ledger().late == 0);
    (void)p.take(MiB, Tier::decode);
    expect("a weight taken after chat state is counted", p.ledger().late == 1);
}

static void failing() {
    for (int at : {0, 1, 7}) {
        const Fake f = far_card();
        f.c->fail_at = at;
        Pool p(f, SlabShape{});
        std::vector<void*> got;
        void* one = nullptr;
        while ((one = p.take(5 * MiB)) != nullptr) got.push_back(one);
        const bool stopped = static_cast<int>(got.size()) == at && p.ledger().pieces == got.size();
        expect("block " + std::to_string(at) + " cannot be had: said with a null, the rest stands, the next try works", stopped && p.take(5 * MiB) && f.c->blocks.size() == got.size() + 1);
    }
    const Fake f = far_card();
    {
        Pool p(f, SlabShape{});
        for (int i = 0; i < 50; ++i) (void)p.take(3 * MiB);
        (void)p.take(300);
    }
    expect("going out of scope gives everything back", f.c->blocks.empty() && !f.c->foreign);
    Fake g;
    Pool p(g, {64 << 10, 32 << 10});
    void* const a = p.take(1000);
    void* const b = p.take(1000);
    g.c->idle = false;
    const bool held = !p.drop(a) && p.owns(a);
    g.c->idle = true;
    expect("a card that does not go idle keeps the piece", held && p.drop(a) && p.drop(b));
}

static void many_cards() {
    std::vector<Fake> f{far_card(0), far_card(1), far_card(2)};
    std::vector<std::unique_ptr<Pool>> p;
    for (Fake& k : f) p.push_back(std::make_unique<Pool>(k, SlabShape{}));
    std::vector<std::vector<uint8_t*>> got(3);
    std::vector<std::thread> hands;
    for (int c = 0; c < 3; ++c)
        hands.emplace_back([&, c] {
            for (int i = 0; i < 3000; ++i) got[static_cast<size_t>(c)].push_back(static_cast<uint8_t*>(p[static_cast<size_t>(c)]->take(static_cast<size_t>(1 + (i * 7919) % (3 << 20)))));
        });
    for (std::thread& t : hands) t.join();
    bool own = true, foreign = false;
    for (size_t c = 0; c < 3; ++c)
        for (uint8_t* at : got[c]) {
            own = own && reinterpret_cast<uintptr_t>(at) >> 42 == c + 1 && p[c]->owns(at);
            foreign = foreign || p[(c + 1) % 3]->owns(at) || p[(c + 1) % 3]->drop(at);
        }
    expect("three cards filled at once from three threads: each address on its own card", own);
    expect("no card owns or frees another card's piece", !foreign && !f[0].c->foreign && !f[1].c->foreign && !f[2].c->foreign);
    Fake one;
    Pool shared(one, {64 << 10, 32 << 10});
    std::atomic<int> wrong{0};
    hands.clear();
    for (int h = 0; h < 8; ++h)
        hands.emplace_back([&, h] {
            std::mt19937 rng(static_cast<unsigned>(h));
            std::vector<std::pair<uint8_t*, size_t>> mine;
            for (int i = 0; i < 4000; ++i) {
                if (mine.size() < 20 || rng() % 2) {
                    const size_t n = 1 + rng() % 7000;
                    uint8_t* const at = static_cast<uint8_t*>(shared.take(n));
                    std::memset(at, h + 1, n);
                    mine.push_back({at, n});
                } else {
                    const auto [at, n] = mine.back();
                    mine.pop_back();
                    for (size_t j = 0; j < n; j += 61) wrong += at[j] != h + 1;
                    wrong += !shared.drop(at);
                }
            }
            for (const auto& [at, n] : mine) wrong += !shared.drop(at);
        });
    for (std::thread& t : hands) t.join();
    expect("one card, eight threads: no byte crossed, nothing left over", !wrong && one.c->blocks.empty());
}

struct OldPlan {
    std::vector<size_t> size{0}, clear{0}, at, in;
    explicit OldPlan(const std::vector<size_t>& bytes) : at(bytes.size()), in(bytes.size()) {
        constexpr size_t STEP = 4096, BLOCK = size_t(96) << 20, CLEAR = size_t(4) << 20;
        for (const bool little : {true, false})
            for (size_t i = 0; i < bytes.size(); ++i) {
                if ((bytes[i] < CLEAR) != little) continue;
                if (size.back() >= BLOCK) size.push_back(0), clear.push_back(0);
                in[i] = size.size() - 1;
                at[i] = size.back();
                size.back() += (bytes[i] + STEP - 1) / STEP * STEP;
                if (little) clear.back() = size.back();
            }
        if (const size_t end = size.size() - 1; end && size[end] < BLOCK) {
            for (size_t i = 0; i < bytes.size(); ++i)
                if (in[i] == end) at[i] += size[end - 1], --in[i];
            size[end - 1] += size[end];
            size.pop_back();
        }
    }
};

static void planning() {
    std::mt19937 rng(11);
    bool same = true, whole = true, big = true, cleared = true;
    for (int turn = 0; turn < 4000; ++turn) {
        std::vector<size_t> bytes(1 + rng() % 90);
        for (size_t& b : bytes) b = rng() % 4 ? 1 + rng() % (3 << 20) : 1 + rng() % (40 << 20);
        const RoomPlan p = plan_room(bytes, {});
        const OldPlan old(bytes);
        same = same && p.size == old.size && p.at == old.at && p.in == old.in;
        std::map<std::pair<size_t, size_t>, size_t> seat;
        for (size_t i = 0; i < bytes.size(); ++i) {
            whole = whole && p.at[i] + bytes[i] <= p.size[p.in[i]] && seat.emplace(std::pair{p.in[i], p.at[i]}, bytes[i]).second;
            cleared = cleared && (bytes[i] >= 4 * MiB || p.at[i] + bytes[i] <= p.clear[p.in[i]]);
        }
        size_t in = SIZE_MAX, to = 0;
        for (const auto& [k, n] : seat) {
            if (k.first != in) in = k.first, to = 0;
            whole = whole && k.second >= to;
            to = k.second + n;
        }
        for (size_t s : p.size) big = big && (p.size.size() == 1 || s >= 96 * MiB);
    }
    expect("4,000 random rooms: the same layout as Qwen 4 v8's own packing", same);
    expect("no tenants overlap, none leaves its block", whole);
    expect("every small tenant lies in what is cleared", cleared);
    expect("no block is under 96 MiB unless it is the only one", big);
    expect("no tenants is no memory", plan_room({}, {}).size.empty() && plan_room({}, {}).total() == 0);
}

static void rooms() {
    Fake f;
    Room r(f, {.block = 64 << 10, .step = 256, .little = 16 << 10});
    float* few = nullptr;
    uint32_t* large = nullptr;
    uint8_t* grows = nullptr;
    r.lodge(few, 1000);
    r.lodge(large, 12000);
    r.lodge({[&](uint8_t* at) { grows = at; }, [](int, int upto) { return static_cast<size_t>(upto) * 100; }});
    bool clean = true, back = true;
    for (int turn = 0; turn < 2000; ++turn) {
        clean = clean && r.acquire(0, 1 + turn % 300, 5) && few && large && grows;
        for (int i = 0; i < 1000; ++i) clean = clean && few[i] == 0.f;
        std::memset(few, 0xAB, 4000);
        std::memset(large, 0xCD, 48000);
        std::memset(grows, 0xEF, static_cast<size_t>(1 + turn % 300) * 100);
        back = back && r.release(5) && !few && !large && !grows && f.c->blocks.empty() && f.c->now == 0;
    }
    expect("2,000 reads: small buffers start at zero although the last read left them dirty", clean);
    expect("after each one every byte is back and every pointer is null", back && !f.c->foreign);
    expect("the room follows the length of the prompt", r.needs(0, 300) - r.needs(0, 100) == round_up(30000, 256) - round_up(10000, 256));
    expect("a room in use is not handed out twice", r.acquire(0, 10, 5) && !r.acquire(0, 10, 5) && !r.acquire(size_t(100), 5));
    expect("only the stream that took it gives it back", !r.release(6) && r.is_open() && few);
    f.c->idle = false;
    const bool stays = !r.release(5) && r.is_open() && few;
    f.c->idle = true;
    expect("cards that do not go idle keep the room, and it goes back later", stays && r.release(5) && f.c->blocks.empty());
    f.c->fail_at = f.c->gets + 1;
    Room two(f, {.block = 1 << 10, .step = 256, .little = 16 << 10});
    float *a = nullptr, *b = nullptr;
    two.lodge(a, 1000);
    two.lodge(b, 8000);
    expect("the second block cannot be had: the first goes back, no pointer is set", !two.acquire(0, 1, 1) && !a && !b && f.c->blocks.empty() && !two.is_open());
    expect("and the next try works", two.acquire(0, 1, 1) && a && b && two.blocks() == 2 && two.release(1));
    {
        Room gone(f, {});
        (void)gone.acquire(size_t(5000), 3);
    }
    expect("an open room that goes out of scope is waited for and given back", f.c->blocks.empty() && f.c->busy_frees == 0);
}

static void racing() {
    const auto write = [](Fake& f, int by, uint8_t* at, size_t n) {
        const bool race = f.c->raced(by, at, n);
        std::memset(at, 0x77, n);
        f.c->run(1);
        bool kept = true;
        for (size_t i = 0; i < n; ++i) kept = kept && at[i] == 0x77;
        return std::pair{race, kept};
    };
    {
        Fake f;
        Room r(f, {.settled = false});
        uint8_t* const at = static_cast<uint8_t*>(r.acquire(size_t(4096), 1));
        const auto [race, kept] = write(f, 2, at, 4096);
        expect("the check sees a race: a second stream writing before the clearing ran loses its bytes", race && !kept);
    }
    {
        Fake f;
        Room r(f, {.settled = false});
        uint8_t* const at = static_cast<uint8_t*>(r.acquire(size_t(4096), 1));
        expect("a second stream that joins is ordered behind the clearing", r.join(2) && !f.c->raced(2, at, 4096));
        const int before = f.c->finishes;
        expect("and is waited for before the memory goes back", r.release(1) && f.c->finishes - before == 2 && f.c->busy_frees == 0);
    }
    {
        Fake f;
        Room r(f, {});
        uint8_t* const at = static_cast<uint8_t*>(r.acquire(size_t(4096), 1));
        const auto [race, kept] = write(f, 2, at, 4096);
        expect("as it comes, the clearing is over when the room is handed out: no stream can race it", !race && kept && f.c->finishes == 1);
        expect("a stream cannot join a room nobody holds", r.release(1) && !r.join(2));
    }
    {
        Fake f;
        Room r(f, {.settled = false});
        r.hold(true);
        (void)r.acquire(size_t(4096), 1);
        (void)r.release(1);
        const int before = f.c->finishes;
        uint8_t* const at = static_cast<uint8_t*>(r.acquire(size_t(4096), 2));
        expect("a held room that changes streams waits for the old one first", at && f.c->finishes == before + 1 && f.c->queued[1].empty() && f.c->queued[2].size() == 1);
        r.hold(false);
        expect("then it goes back", r.release(2) && f.c->blocks.empty() && !f.c->busy_frees);
    }
}

static void holding() {
    (void)SetEnvironmentVariableA("FORGE_ARENA_HOLD", "1");
    Fake f;
    Room r(f, {.block = 64 << 10, .step = 256, .little = 16 << 10});
    (void)SetEnvironmentVariableA("FORGE_ARENA_HOLD", nullptr);
    uint8_t* p = nullptr;
    r.lodge({[&](uint8_t* at) { p = at; }, [](int, int upto) { return static_cast<size_t>(upto); }});
    (void)r.acquire(0, 8000, 1);
    uint8_t* const first = p;
    std::memset(p, 0x5A, 8000);
    const bool kept = r.release(1) && p == first && r.is_open();
    expect("FORGE_ARENA_HOLD=1 keeps the memory, the pointers and the bytes between reads", kept && r.acquire(0, 5000, 1) && p == first && p[4999] == 0x5A && f.c->gets == 1);
    expect("a longer prompt than ever before gets a larger room, cleared", r.release(1) && r.acquire(0, 9000, 1) && f.c->gets == 2 && f.c->blocks.size() == 1 && p[4999] == 0);
    {
        const Fake k = far_card();
        Room r(k, {});
        float* few = nullptr;
        r.lodge(few, 1000);
        const bool kept = r.acquire(0, 100, 1) && r.release(1, true) && r.is_open() && few;
        const size_t opened = k.c->now;
        const bool again = r.acquire(0, 100, 1) && k.c->now == opened;
        expect("a short read may leave its room for the next one, a long one gives it back", kept && again && r.release(1) && !r.is_open() && !few && k.c->now == 0);
        long flat = 0;
        SetEnvironmentVariableA("FORGE_ARENA_FLAT", "700");
        flat = forge::arena::flat_words();
        SetEnvironmentVariableA("FORGE_ARENA_FLAT", "words");
        const bool plain = forge::arena::flat_words() == 256;
        SetEnvironmentVariableA("FORGE_ARENA_FLAT", nullptr);
        expect("where short ends is 256 words unless FORGE_ARENA_FLAT says otherwise", flat == 700 && plain && forge::arena::flat_words() == 256);
    }
    expect("without the word nothing is held", !Room(f, {}).holds());
    {
        Fake k;
        int looks = 0;
        struct Side {
            std::unique_ptr<Room> room;
            WddmHeadroomGuard guard;
        };
        auto side = std::make_unique<Side>();
        side->room = std::make_unique<Room>(k, RoomShape{});
        side->guard = WddmHeadroomGuard("side", [&looks] { return ++looks, Reading{}; }, {});
        side->room->watch(&side->guard);
        float* p = nullptr;
        side->room->lodge(p, 1000);
        const bool open = side->room->acquire(0, 100, 1) && side->room->release(1, true) && side->room->is_open();
        const int then = looks;
        side.reset();
        expect("a room left open at the end is freed without asking a guard that is gone", open && k.c->now == 0 && looks == then);
    }
}

static Reading seen(uint64_t used, uint64_t mine, uint64_t budget = 11474, uint64_t card = 12241) {
    return {.known = true, .card_known = true, .budget = budget * MiB, .mine = mine * MiB, .mine_shared = 0, .used = used * MiB, .idle = 0, .free = (card - used) * MiB};
}

static void guarding() {
    Reading r = seen(11623, 11337);
    std::vector<std::string> heard;
    WddmHeadroomGuard g("hub", [&] { return r; }, {}, [&](const std::string& s) { heard.push_back(s); });
    expect("what is really free on the card counts, the budget only where the card is not known", r.left() == 618 * MiB && r.under() == 137 * MiB && seen(12000, 5000).left() == 241 * MiB);
    expect("872 MiB for a long read on a full card: warned before a byte is taken", g.before(872 * MiB) == Fit::over && heard.size() == 1 && heard[0].find("WARNING") != std::string::npos, heard.empty() ? "" : heard[0]);
    r = seen(10250, 9964);
    expect("after the cure the same read fits", g.before(872 * MiB) == Fit::good && heard.size() == 1);
    expect("within 256 MiB of the edge is called tight", g.before(1400 * MiB) == Fit::tight && heard.size() == 2);
    r = seen(10250, 9964);
    (void)g.before(872 * MiB);
    r = seen(11122, 10836);
    expect("what landed raises no alarm", g.after() == 0 && g.spilled() == 0);
    r = seen(703, 154, 7378, 8146);
    (void)g.before(5999 * MiB);
    r = seen(3903, 6153, 7378, 8146);
    expect("recorded: DXGI counts all 5,999 MiB as ours on the card, the card itself grew 3,200: 2,799 are missing", g.after() == 2799 * MiB && g.warnings() == 3);
    {
        Reading small = seen(7554, 7517, 7378, 8146);
        int lines = 0;
        WddmHeadroomGuard third("third card", [&] { return small; }, {}, [&](const std::string&) { ++lines; });
        const auto room = [](int n) { return static_cast<uint64_t>(n) * MiB / 20; };
        bool whole = true;
        for (int i = 0; i < 56; ++i) {
            small = seen(7554, 7517, 7378, 8146);
            whole = whole && third.fit_down(2048, 128, room) == 2048 && third.before(102 * MiB) == Fit::tight;
            small = seen(7656, 7618, 7378, 8146);
            whole = whole && third.after() == 0;
        }
        expect("recorded: over its budget with 591 MiB really free, the reader keeps its whole chunk and one line is said", whole && lines == 1, std::to_string(lines) + " lines");
        Reading blind = seen(0, 7600, 7378, 8146);
        blind.card_known = false;
        WddmHeadroomGuard dark("dark", [&] { return blind; }, {}, [](const std::string&) {});
        expect("where the card is not known, a program over its budget is told", (void(dark.before(0)), dark.after() == 222 * MiB));
    }
    r = seen(10250, 9964);
    const auto rows = [](int t) { return static_cast<uint64_t>(t) * MiB; };
    expect("a chunk that fits stays, one that does not is halved until it does", g.fit_down(1024, 128, rows) == 1024 && g.fit_down(2048, 128, rows) == 1024 && g.fit_down(1991, 128, rows) == 1991 && g.fit_down(1992, 128, rows) == 996 && (r = seen(12100, 11400), g.fit_down(2048, 128, rows)) == 128);
    r = seen(11000, 10700);
    const Reading full = r;
    const int told = g.warnings();
    const bool quiet = g.gave_back(900 * MiB, full) == 900 * MiB && g.warnings() == told;
    expect("a runtime that keeps freed memory is told on once, at the next read, and that memory counts as ours to use again",
           quiet && g.before(1500 * MiB) == Fit::tight && g.warnings() == told + 2 && g.before(1500 * MiB) == Fit::tight && g.warnings() == told + 2 && g.fit_down(1200, 128, rows) == 1200);
    r = seen(11600, 11300);
    expect("and taking it again raises no alarm", g.after() == 0 && g.kept() == 0);
    r = seen(10400, 10100);
    expect("memory that did go back is not counted twice", g.gave_back(900 * MiB, seen(11300, 11000)) == 0 && g.fit_down(2048, 128, rows) == 1024);
    r = seen(11300, 11000);
    const int calm = g.warnings();
    const bool late = g.gave_back(900 * MiB, r) == 900 * MiB;
    r = seen(10400, 10100);
    expect("memory that goes back a moment later is no alarm", late && g.before(100 * MiB) == Fit::good && g.kept() == 0 && g.warnings() == calm);
    const int warned = g.warnings();
    r.known = false;
    expect("a card Windows does not know stops nothing and claims nothing", g.fit_down(2048, 128, rows) == 2048 && g.before(5000 * MiB) == Fit::unknown && g.after() == 0 && g.warnings() == warned);
    WddmHeadroomGuard none;
    expect("no guard is no guard", !none && none.before(MiB) == Fit::unknown && none.after() == 0 && none.fit_down(9, 1, rows) == 9);
}

static void desktop_moves() {
    for (const bool cured : {false, true}) {
        const Fake f = far_card();
        f.c->room = 11474 * MiB;
        Pool weights(f, SlabShape{});
        for (int i = 0; i < 1400; ++i) (void)weights.take(7 * MiB);
        Room r(f, {});
        r.hold(!cured);
        float* scratch = nullptr;
        r.lodge(scratch, 1600 * MiB / 4);
        std::vector<std::string> told;
        WddmHeadroomGuard g("hub", [&] { return seen(f.c->now / MiB, f.c->now / MiB); }, {}, [&](const std::string& line) { told.push_back(line); });
        r.watch(&g);
        const bool read = r.acquire(0, 44000, 1) && r.release(1);
        f.c->room -= 300 * MiB;
        const size_t over = f.c->now > f.c->room ? (f.c->now - f.c->room) / MiB : 0;
        const std::string note = std::to_string(over) + " MiB out, " + std::to_string(told.size()) + " warnings";
        if (cured) expect("the desktop takes 300 MiB while writing: with the room given back all 9,800 MiB of weights stay", read && over == 0 && f.c->now == 9800 * MiB && told.size() == 1, note);
        else expect("held for good, the same 300 MiB push 226 MiB of card memory out", read && over == 226 && f.c->now == 11400 * MiB && told.size() == 1, note);
    }
}

static void this_pc() {
    int found = 0;
    std::map<int, UINT> node;
    for (int bus : {3, 6, 12}) {
        const DxgiCard c = DxgiCard::at_bus(bus);
        if (!c) continue;
        ++found;
        node[bus] = c.node();
        Reading r = c.read();
        const forge::room::CardRoom k = forge::room::card_room(bus);
        double least_own = 1e9, least_all = 1e9;
        for (int i = 0; i < 200; ++i) {
            const auto a = std::chrono::steady_clock::now();
            Reading t;
            (void)c.own(t);
            const auto b = std::chrono::steady_clock::now();
            (void)c.read();
            const auto d = std::chrono::steady_clock::now();
            least_own = std::min(least_own, std::chrono::duration<double, std::micro>(b - a).count());
            least_all = std::min(least_all, std::chrono::duration<double, std::micro>(d - b).count());
        }
        char line[260];
        std::snprintf(line, sizeof line, "node %u, budget %llu MiB, this program %llu, card %llu used, %llu free, %llu left to take; %.1f us, whole card too %.1f us", c.node(), static_cast<unsigned long long>(r.budget / MiB),
                      static_cast<unsigned long long>(r.mine / MiB), static_cast<unsigned long long>(r.used / MiB), static_cast<unsigned long long>(r.free / MiB), static_cast<unsigned long long>(r.left() / MiB), least_own, least_all);
        expect("live, bus " + std::to_string(bus) + ": DXGI answers, and its budget is the kernel's", r.known && r.card_known && r.budget > 4096 * MiB && r.budget == k.budget, line);
        expect("live, bus " + std::to_string(bus) + ": asked in under a millisecond", least_all < 1000);
    }
    if (node.count(3) && node.count(6)) expect("live: the two RX 6700 XT are two nodes of one adapter, not both node 0", node[3] != node[6]);
    expect("live: a bus with no card is unknown", !DxgiCard::at_bus(250) && !DxgiCard::at_bus(250).read().known);
    std::printf("%d of 3 cards found\n", found);
}

int main() {
    cost();
    placing();
    growing();
    tiers();
    failing();
    many_cards();
    planning();
    rooms();
    racing();
    holding();
    guarding();
    desktop_moves();
    this_pc();
    std::printf("%d of %d passed\n%s\n", all - bad, all, bad ? "FAILED" : "all good");
    return bad != 0;
}
