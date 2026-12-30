#include "vram_slab.hpp"

#include <cstring>
#include <map>
#include <memory>
#include <set>

using namespace forge::slab;

static int bad = 0, all = 0;
static void expect(const std::string& name, bool ok, const std::string& more = "") {
    ++all;
    bad += !ok;
    std::printf("%s %-78s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
}

constexpr size_t kPlane = 1769728;

struct Machine {
    int now = 0;
    bool select = true, put = true;
    int gets = 0, fail_at = -1, frees = 0, fills = 0, jitter = 0;
    std::set<int> spill;
    bool spill_all = false;
    CardRoom card{.bus = 12, .known = true, .holds = 8146 * MiB, .used = 935 * MiB, .free = 7211 * MiB, .budget = 7342 * MiB};
    struct Block {
        size_t bytes;
        bool in_ram;
        int device;
        std::vector<uint8_t> real;
    };
    std::map<uint8_t*, Block> blocks;
    uint8_t* top = reinterpret_cast<uint8_t*>(uintptr_t(1) << 40);
};

struct Fake {
    std::shared_ptr<Machine> m = std::make_shared<Machine>();
    int current() const { return m->now; }
    bool select(int d) const { return m->select ? (m->now = d, true) : false; }
    int bus(int d) const { return d == 2 ? 12 : d == 1 ? 6 : 3; }
    CardRoom usage(int) const { return m->card; }
    void* get(size_t b) const {
        const int n = m->gets++;
        if (n == m->fail_at) return nullptr;
        Machine::Block k{b, m->spill_all || m->spill.count(n) != 0, m->now, {}};
        uint8_t* at = m->top += (m->gets % 3 ? 7 : -5) * int64_t(b + 65536);
        if (b < 65536) {
            k.real.resize(b);
            at = k.real.data();
        }
        (k.in_ram ? m->card.shared : m->card.used) += b;
        m->card.free -= k.in_ram ? 0 : b;
        m->blocks.emplace(at, std::move(k));
        return at;
    }
    bool drop(void* at) const {
        const auto k = m->blocks.find(static_cast<uint8_t*>(at));
        if (k == m->blocks.end() || k->second.device != m->now) return false;
        (k->second.in_ram ? m->card.shared : m->card.used) -= k->second.bytes;
        m->card.free += k->second.in_ram ? 0 : k->second.bytes;
        m->blocks.erase(k);
        ++m->frees;
        return true;
    }
    bool put(void* to, const void* from, size_t b) const {
        if (!m->put || m->now != 2) return false;
        std::memcpy(to, from, b);
        return true;
    }
    double fill_gbs(void* at, size_t b) const {
        const auto k = m->blocks.find(static_cast<uint8_t*>(at));
        if (k == m->blocks.end() || k->second.bytes != b) return -1;
        return k->second.in_ram ? 4 : m->fills++ < m->jitter ? 22 : 180;
    }
};
using Slab = BasicVramSlab<Fake>;

static void splitting() {
    const Plan m = plan_slabs(1882, kPlane, 128 * MiB);
    expect("Mistral's 1,882 first planes: 30 slabs of 64, the last holds 26", m.shift == 6 && m.count == 30 && m.held(29) == 26 && m.bytes(0) == 64 * kPlane, std::to_string(m.bytes(0) / MiB) + " MiB each");
    const Plan six = plan_slabs(6144, MiB, 64 * MiB);
    expect("6 GiB in 64 MiB slabs is 96 of them", six.count == 96 && six.shift == 6 && six.bytes(95) == 64 * MiB);
    expect("what fits in one slab is one slab", plan_slabs(100, MiB, 128 * MiB).count == 1 && plan_slabs(128, MiB, 128 * MiB).count == 1 && plan_slabs(129, MiB, 128 * MiB).count == 2);
    expect("one item is one slab", plan_slabs(1, 4096, 128 * MiB).count == 1 && plan_slabs(1, 4096, 128 * MiB).bytes(0) == 4096);
    expect("an item larger than a slab gets one to itself", plan_slabs(3, 200 * MiB, 128 * MiB).count == 3 && plan_slabs(3, 200 * MiB, 128 * MiB).bytes(1) == 200 * MiB);
    expect("no items, no stride, no slab or a size that wraps gives no plan", !plan_slabs(0, 1, 1).count && !plan_slabs(1, 0, 1).count && !plan_slabs(1, 1, 0).count && !plan_slabs(1u << 20, SIZE_MAX / 1024, MiB).count && !plan_slabs(size_t(1) << 33, 1, MiB).count);
    expect("more than 2^31 items still split", plan_slabs(3000000000u, 1, size_t(1) << 40).count == 2 && plan_slabs(3000000000u, 1, size_t(1) << 40).shift == 31);
    bool whole = true;
    for (size_t items = 1; items < 60000; items = items * 2 + 3)
        for (size_t stride : {size_t(256), size_t(4096), kPlane, size_t(3342592)})
            for (size_t most : {1 * MiB, 64 * MiB, 128 * MiB}) {
                const Plan p = plan_slabs(items, stride, most);
                size_t sum = 0;
                for (size_t i = 0; i < p.count; ++i) {
                    whole = whole && p.first(i) == sum && p.held(i) > 0 && (p.bytes(i) <= most || p.held(i) == 1) && (i + 1 == p.count || p.held(i) == size_t(1) << p.shift);
                    sum += p.held(i);
                }
                whole = whole && sum == items;
            }
    expect("over many shapes every item has one slab and no slab is over its size", whole);
}

static CardRoom card(uint64_t total, uint64_t others, uint64_t idle, uint64_t mine, uint64_t budget) {
    CardRoom u{.bus = 12, .known = true, .holds = total * MiB, .used = (others + mine) * MiB, .idle = idle * MiB, .mine = mine * MiB, .budget = budget * MiB};
    u.free = u.holds - u.used - u.idle;
    return u;
}

static void freed_blocks() {
    (void)SetEnvironmentVariableA(kHipCache, nullptr);
    expect("nothing said: HIP is told to keep 64 MiB of what is freed", hip_keeps_mib() == -1 && hip_keeps_little() == 64 && hip_keeps_mib() == 64);
    (void)SetEnvironmentVariableA(kHipCache, "256");
    expect("what the launcher said stays", hip_keeps_little() == 256);
    (void)SetEnvironmentVariableA(kHipCache, "0");
    expect("zero is an answer too", hip_keeps_little() == 0);
    (void)SetEnvironmentVariableA(kHipCache, nullptr);
}

static void headroom() {
    const auto mib = [](const CardRoom& u, const Headroom& h = {}) { return card_headroom_mib(12, h, [&](int) { return u; }); };
    const CardRoom rx6600 = card(8146, 935, 0, 0, 7342), xt6700 = card(12242, 935, 0, 0, 11438);
    expect("RX 6600 with 935 MiB of desktop: 6,135 MiB", mib(rx6600) == 8146 - 935 - 576 - 500, std::to_string(mib(rx6600)));
    expect("RX 6700 XT with 935 MiB of desktop: 10,231 MiB", mib(xt6700) == 12242 - 935 - 576 - 500, std::to_string(mib(xt6700)));
    expect("the process budget alone would have promised 1,207 MiB too much", int64_t(rx6600.budget / MiB) - mib(rx6600) == 1207);
    expect("what programs have let go of does not count as free", mib(card(8146, 635, 300, 0, 7342)) == mib(rx6600));
    expect("a budget below the card's room wins", mib(card(8146, 100, 0, 1000, 5000)) == 4000);
    expect("no budget known leaves the card's own room", mib(card(8146, 935, 0, 0, 0)) == mib(rx6600));
    expect("what this engine takes later is held back", mib(rx6600, {.later = 200 * MiB}) == mib(rx6600) - 200);
    expect("the margin is the caller's", mib(rx6600, {.margin = 0}) == mib(rx6600) + 500 && mib(rx6600, {.windows_keeps = 300 * MiB}) == mib(rx6600) + 276);
    expect("a full card has none and does not wrap", mib(card(8146, 7900, 0, 0, 7342)) == 0 && mib(card(8146, 0, 0, 7400, 7342)) == 0);
    expect("a card Windows does not know has none", mib({}) == 0 && card_headroom_mib(250) == 0);
}

static void looking_up() {
    Fake f;
    Slab s(f);
    expect("1,882 planes open on the card, the caller's card as it was", s.open(2, 1882, kPlane) && s.report().slabs == 30 && s.report().landed && f.m->now == 0 && s.size() == 1882 * kPlane);
    const SlabView v = s.view();
    bool same = true, inside = true, apart = true;
    std::set<uint8_t*> seen;
    for (uint32_t i = 0; i < 1882; ++i) {
        uint8_t* p = v.at(i);
        same = same && p == s.at(i) && reinterpret_cast<uint8_t*>(v.as<uint32_t>(i)) == p;
        auto b = f.m->blocks.upper_bound(p);
        inside = inside && b != f.m->blocks.begin() && (--b, p + kPlane <= b->first + b->second.bytes && size_t(p - b->first) % kPlane == 0);
        apart = apart && seen.insert(p).second;
    }
    expect("the table a kernel reads and the host agree on all 1,882", same);
    expect("each item lies whole inside one slab, and no two share a place", inside && apart);
    expect("items that lie together are known, for one copy of many", s.together(0) == 64 && s.together(63) == 1 && s.together(64) == 64 && s.together(1856) == 26 && s.together(1881) == 1);
}

static void giving_back() {
    Fake f;
    Machine& m = *f.m;
    const uint64_t used = m.card.used;
    {
        Slab s(f);
        expect("the slabs and one small table are all it takes", s.open(2, 1882, kPlane) && m.blocks.size() == 31 && m.card.used - used == 1882 * kPlane + 30 * sizeof(uint64_t));
        Slab t = std::move(s);
        expect("moving it hands over the memory", !s && s.close() && t && t.report().slabs == 30 && m.blocks.size() == 31);
        expect("closing gives everything back, and the caller's card", t.close() && m.blocks.empty() && m.card.used == used && m.now == 0);
        expect("closing twice does nothing", t.close() && !t && m.frees == 31);
        expect("opening again gives back what it held", t.open(2, 1882, kPlane) && t.open(2, 64, kPlane) && m.blocks.size() == 2);
    }
    expect("going out of scope gives everything back", m.blocks.empty() && m.card.used == used);
}

static void failing() {
    for (int at : {0, 17, 29, 30}) {
        Fake f;
        f.m->fail_at = at;
        const uint64_t used = f.m->card.used;
        Slab s(f);
        const bool refused = !s.open(2, 1882, kPlane) && !s && f.m->blocks.empty() && f.m->card.used == used && f.m->now == 0;
        const std::string why = s.report().why;
        f.m->fail_at = -1;
        expect("allocation " + std::to_string(at) + " fails: all go back, it says why, and it can be tried again", refused && !why.empty() && s.open(2, 1882, kPlane), why);
    }
    Fake f;
    f.m->put = false;
    Slab s(f);
    expect("a table that cannot be written is a refusal", !s.open(2, 1882, kPlane) && f.m->blocks.empty());
    expect("nothing asked for is refused", !s.open(2, 0, kPlane) && !s.open(2, 5, 0) && f.m->blocks.empty());
    f.m->select = false;
    expect("a card that cannot be selected is refused", !s.open(2, 1882, kPlane) && f.m->blocks.empty());
    const Headroom room;
    Fake g;
    Slab t(g);
    expect("more than the card has room for is refused before anything is taken", !t.open(2, 6200, MiB, {.within = &room}) && g.m->gets == 0, t.report().why);
    expect("what fits is taken", t.open(2, 6100, MiB, {.within = &room}) && t.report().landed);
}

static void mending() {
    {
        Fake f;
        f.m->spill = {3, 11, 12, 20, 28};
        const uint64_t used = f.m->card.used, shared = f.m->card.shared;
        Slab s(f);
        expect("five slabs land in RAM, as recorded: all five are replaced", s.open(2, 1882, kPlane) && s.report().landed && s.report().replaced == 5 && s.report().in_ram == 0 && f.m->card.shared == shared);
        bool good = true;
        for (uint32_t i = 0; i < 1882; ++i) good = good && s.view().at(i) == s.at(i) && f.m->blocks.count(s.at(i & ~63u)) == 1;
        expect("the table points at the replacements, the old five are given back", good && f.m->blocks.size() == 31);
        expect("and closing leaves nothing", s.close() && f.m->blocks.empty() && f.m->card.used == used);
    }
    {
        Fake f;
        f.m->spill = {3, 11, 12, 20, 28, 30, 32};
        Slab s(f);
        expect("a replacement that lands in RAM too is tried once more", s.open(2, 1882, kPlane) && s.report().landed && s.report().replaced == 5 && f.m->blocks.size() == 31);
    }
    {
        Fake f;
        f.m->spill_all = true;
        Slab s(f);
        expect("when nothing lands it opens, says how much is in RAM, and keeps no spares", s.open(2, 1882, kPlane) && !s.report().landed && s.report().in_ram == 1882 * kPlane && s.report().slowest_gbs == 4 && f.m->blocks.size() == 31);
        expect("no mending when told not to", s.open(2, 1882, kPlane, {.mends = 0}) && !s.report().landed && s.report().replaced == 0);
        expect("and no look at all when told not to", s.open(2, 1882, kPlane, {.check = Check::none}) && s.report().landed);
    }
    {
        Fake f;
        f.m->jitter = 3;
        Slab s(f);
        expect("the speed check waits out a slow moment", s.open(2, 1882, kPlane, {.check = Check::speed}) && s.report().landed && s.report().slowest_gbs == 180 && s.report().replaced == 0);
        f.m->card.known = false;
        expect("a card Windows does not know raises no alarm", s.open(2, 1882, kPlane) && s.report().landed);
    }
    const auto seen = [](uint64_t used, uint64_t mine) { return card(8146, used - mine, 0, mine, 7342); };
    expect("recorded: 2,799 of 5,999 MiB in two blocks were in ordinary memory", not_on_card(seen(703, 154), seen(3903, 154), 5999 * MiB) == 2799 * MiB);
    expect("recorded: 128 MiB blocks were on the card", not_on_card(seen(703, 154), seen(6683, 154), 5999 * MiB) == 0);
    expect("recorded: blocks taken right after a miss were partly in ordinary memory", not_on_card(seen(703, 154), seen(6040, 154), 5999 * MiB) == 662 * MiB);
}

static void real_cards() {
    for (int bus : {3, 6, 12}) {
        const CardRoom u = card_room(bus);
        if (!u.known) continue;
        const int64_t room = card_headroom_mib(bus);
        char line[200];
        std::snprintf(line, sizeof line, "%llu MiB, used %llu, let go %llu, budget %llu, headroom %lld", u.holds / MiB, u.used / MiB, u.idle / MiB, u.budget / MiB, static_cast<long long>(room));
        expect("bus " + std::to_string(bus) + " adds up", u.holds > 4096 * MiB && u.used <= u.holds && u.budget && room >= 0 && uint64_t(room) * MiB <= u.free, line);
    }
}

int main() {
    splitting();
    freed_blocks();
    headroom();
    looking_up();
    giving_back();
    failing();
    mending();
    real_cards();
    std::printf("%d of %d passed\n%s\n", all - bad, all, bad ? "FAILED" : "all good");
    return bad != 0;
}
