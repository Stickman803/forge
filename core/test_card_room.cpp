#include "card_blocks.hpp"
#include "../mem/paced_loader.hpp"
#include "card_room.hpp"

using namespace forge::room;

static int bad = 0;
static void expect(const std::string& name, bool ok, const std::string& more = "") {
    bad += !ok;
    std::printf("%s %-72s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
}

constexpr uint64_t MIB = 1ull << 20;

static CardRoom card(uint64_t others, uint64_t mine) {
    CardRoom r;
    r.bus = 12;
    r.known = true;
    r.holds = 8146 * MIB;
    r.mine = mine * MIB;
    r.used = (others + mine) * MIB;
    r.free = r.holds - r.used;
    return r;
}

int main() {
    const auto needs = [](int most) { return SlotNeeds{.slot_bytes = 3 * MIB, .extra = 32, .later = 200 * MIB, .safe = 1850, .most = most}; };
    const SlotChoice a = slots_that_fit(card(900, 446), needs(14336));
    expect("the slots fill what is free less the margin and the spare slots", a.measured && a.slots == (6800 - 576 - 200 - 500) / 3 - 32, a.say);
    const SlotChoice b = slots_that_fit(card(1400, 446), needs(14336));
    expect("500 MiB more in other programs take 500 MiB of slots", a.slots - b.slots == 166 || a.slots - b.slots == 167, b.say);
    const SlotChoice full = slots_that_fit(card(7600, 446), needs(14336));
    expect("a full card gets no slots", full.measured && full.slots == 0, full.say);
    const SlotChoice few = slots_that_fit(card(900, 446), needs(700));
    expect("never more slots than there are experts left", few.slots == 700, few.say);
    CardRoom idle = card(900, 446);
    idle.idle = 300 * MIB;
    idle.free -= idle.idle;
    expect("memory its owner has let go of does not count as free", slots_that_fit(idle, needs(14336)).slots == a.slots - 100);

    const auto mistral = [](uint64_t used, uint64_t let_go, uint64_t left) {
        CardRoom r;
        r.bus = 12;
        r.known = true;
        r.holds = 8146 * MIB;
        r.used = used * MIB;
        r.idle = let_go * MIB;
        r.free = left * MIB;
        return slots_that_fit(r, {.slot_bytes = 3342592, .extra = 32, .later = 200 * MIB, .safe = 1850, .most = 9766}).slots;
    };
    const int one = mistral(716, 231, 7199), two = mistral(541, 388, 7217), three = mistral(492, 452, 7203);
    expect("the three recorded loads stay well under the 2,030 that spilled", std::max({one, two, three}) < 1900 && std::min({one, two, three}) > 1750,
           std::to_string(one) + " " + std::to_string(two) + " " + std::to_string(three));

    const CardRoom none = card_room(250);
    const SlotChoice safe = slots_that_fit(none, needs(14336));
    expect("a card Windows does not know gets the safe count and says so", !none.known && !safe.measured && safe.slots == 1850, safe.say);

    const auto seen = [](uint64_t used, uint64_t mine) {
        CardRoom r;
        r.known = true;
        r.used = used * MIB;
        r.mine = mine * MIB;
        return r;
    };
    expect("a block in ordinary memory is seen although Windows counts it as ours", not_on_card(seen(703, 154), seen(3903, 6153), 5999 * MIB) == 2799 * MIB);
    expect("a block on the card counts as there, with the desktop giving some back", not_on_card(seen(700, 154), seen(6604, 6153), 5999 * MIB) == 0);
    expect("a card Windows does not know raises no alarm", not_on_card(none, none, 5999 * MIB) == 0);

    LARGE_INTEGER hz, from, to;
    QueryPerformanceFrequency(&hz);
    int found = 0;
    {
        const std::vector<SlotBlock> blocks{{0x90000, 3}, {0x10000, 2}, {0xffff0, 1}};
        const Seating s = seating(blocks, 0x3000);
        bool in = s.base == 0x10000 && s.seat.size() == 6 && s.seat[3] == 0;
        for (size_t i = 0, b = 0, k = 0; in && i < s.seat.size(); ++i) {
            const uintptr_t at = s.base + s.seat[i] * uintptr_t(0x3000);
            in = at >= blocks[b].at && at + 0x3000 <= blocks[b].at + (blocks[b].slots + 1) * 0x3000 && (k == 0 || s.seat[i] == s.seat[i - 1] + 1);
            if (++k == blocks[b].slots) ++b, k = 0;
        }
        expect("every slot lies whole in its own block, a whole number of slots from the first", in);
        expect("blocks too far apart are refused", seating({{0x10000, 1}, {uintptr_t(1) << 47, 1}}, 0x3000).seat.empty());
    }
    for (int bus : {3, 6, 12}) {
        QueryPerformanceCounter(&from);
        const CardRoom r = card_room(bus);
        QueryPerformanceCounter(&to);
        const double ms = static_cast<double>(to.QuadPart - from.QuadPart) * 1000.0 / static_cast<double>(hz.QuadPart);
        if (!r.known) continue;
        ++found;
        expect("bus " + std::to_string(bus) + ": used, idle and free add up to a real card", r.holds > 4096 * MIB && r.holds < 65536 * MIB && r.used <= r.holds && r.mine <= r.used,
               slots_that_fit(r, needs(14336)).say);
        expect("bus " + std::to_string(bus) + ": asked in under 20 ms", ms < 20.0, std::to_string(ms) + " ms");
    }
    std::printf("%d of 3 cards found\n%s\n", found, bad ? "FAILED" : "all good");
    return bad != 0;
}
