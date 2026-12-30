#include "chat_shelf.hpp"

#include <cstdio>
#include <filesystem>
#include <random>

using namespace forge::shelf;

static void check(bool fine, const char* what) {
    if (fine) return;
    std::fprintf(stderr, "FAILED %s\n", what);
    std::exit(1);
}

static std::atomic<int> flushed{0}, held{0};
static std::atomic<bool> stuck{false};

static void slow_flush(const std::string& path) {
    ++held;
    while (stuck) std::this_thread::yield();
    settle(path);
    ++flushed;
}

static Sealer::Clock::time_point soon() { return Sealer::Clock::now() + std::chrono::seconds(20); }

static void seals(const std::string& path) {
    namespace fs = std::filesystem;
    const auto file = [](const std::string& name, size_t bytes) { Sheet(name, true, true).put(std::string(bytes, 'x').data(), bytes); };
    const auto hold_one = [&](Sealer& s, std::vector<uint8_t> words) {
        const int before = held;
        stuck = true;
        s.add({path, {path + ".hub"}, std::move(words)});
        while (held == before) std::this_thread::yield();
    };
    file(path + ".hub", 5000);
    check(holds(path + ".hub", 5000) && !holds(path + ".hub", 5001) && !holds(path + ".gone", 0), "a short or missing file is seen");
    {
        Sealer s(slow_flush);
        hold_one(s, {1, 2, 3});
        check(!fs::exists(path + ".ids"), "the words wait for the disk");
        s.add({path, {path + ".hub"}, {4}});
        s.add({path, {path + ".hub"}, {5, 6}});
        stuck = false;
        check(s.still(soon()), "the queue empties");
        check(fs::file_size(path + ".ids") == 2 && flushed == 4, "the newest save stands and one that waited is left out");
        fs::remove(path + ".ids");
        hold_one(s, {7});
        s.forget(path);
        fs::remove(path + ".hub");
        check(!fs::exists(path + ".hub"), "a file goes while it is flushed");
        stuck = false;
        s.still(soon());
        check(!fs::exists(path + ".ids") && !fs::exists(path + ".new"), "a chat that was let go is not sealed");
        s.add({path, {path + ".hub"}, {8}});
        s.still(soon());
        check(!fs::exists(path + ".ids"), "a chat without its keys is not sealed");
        file(path + ".hub", 10);
        s.add({path, {path + ".hub"}, {9}});
    }
    check(fs::exists(path + ".ids"), "leaving waits for what was saved");
    fs::remove(path + ".ids");
    {
        Sealer s(slow_flush);
        const int before = held;
        stuck = true;
        s.pour(path + ".hub");
        while (held == before) std::this_thread::yield();
        check(!s.still(Sealer::Clock::now() + std::chrono::milliseconds(20)), "a slow disk is waited for no longer than told");
        s.add({path, {path + ".hub"}, {1}});
        const std::vector<std::string> left = s.stop(Sealer::Clock::now() + std::chrono::milliseconds(20));
        check(left == std::vector<std::string>{path}, "a save the disk did not get to is named");
        stuck = false;
    }
    check(!fs::exists(path + ".ids") && !fs::exists(path + ".new"), "a save that was stopped does not count");
    {
        Sealer s(slow_flush);
        hold_one(s, {2});
        check(s.stop(Sealer::Clock::now()) == std::vector<std::string>{path}, "a save in the middle of its flush is named");
        stuck = false;
    }
    check(!fs::exists(path + ".ids") && !fs::exists(path + ".new"), "a save stopped in the middle does not count");
    fs::remove(path + ".hub");
}

int main() {
    constexpr int BLOCKS = 700;
    const std::vector<size_t> strides{2048, 2048, 64, 64, 512, 2048, 64};
    std::vector<std::vector<uint8_t>> live;
    std::vector<Column> columns;
    std::mt19937 dice(7);
    for (const size_t s : strides) live.emplace_back((size_t) BLOCKS * s);
    for (auto& v : live)
        for (auto& b : v) b = (uint8_t) dice();
    for (size_t i = 0; i < strides.size(); ++i) columns.push_back({live[i].data(), strides[i], i == 4});
    const auto was = live;
    const auto card = [](const std::vector<Piece>& all, bool in) {
        for (const Piece& p : all) std::memcpy(in ? p.card : p.host, in ? p.host : p.card, p.bytes);
    };
    Cells cells;
    int stowed = 0;
    for (const int upto : {1, 255, 256, 257, 600, BLOCKS}) {
        cells.grow(columns, upto);
        cells.trade(columns, stowed, upto, false);
        card(cells.pieces(columns, stowed, upto, true), false);
        stowed = upto;
    }
    check(cells.slabs.size() == 3, "three slabs hold 700 blocks");
    std::vector<uint8_t> desk(1u << 20), copy(live[0].size());
    std::vector<Piece> many;
    for (size_t i = 0; i < 40; ++i) many.push_back({live[0].data() + i * 30000, copy.data() + i * 30000, 30000 - i % 3, 0, (int) (i / 7)});
    int trips = 0;
    const auto carry = [&](bool in) {
        return [&, in](const Piece& p, uint8_t* here, size_t bytes) {
            check((uint8_t*) p.card + bytes <= live[0].data() + (((size_t) p.home + 1) * 7) * 30000, "a copy stays inside its array");
            std::memcpy(in ? p.card : here, in ? here : p.card, bytes);
        };
    };
    ferry(desk.data(), desk.size(), many, false, carry(false), [&] { ++trips; });
    const auto had = live[0];
    std::fill(live[0].begin(), live[0].end(), uint8_t(0));
    ferry(desk.data(), desk.size(), many, true, carry(true), [&] { ++trips; });
    for (const Piece& p : many) check(!std::memcmp(p.card, had.data() + ((uint8_t*) p.card - live[0].data()), p.bytes), "the ferry brings back what it took");
    check(trips == 4, "two loads each way");
    live[0] = had;
    auto other = columns;
    other[4].stride = 128;
    other.push_back({live[0].data(), 4, true});
    check(Cells::layout(columns, "a.pack") == Cells::layout(std::vector<Column>(columns), "a.pack") && Cells::layout(columns, "a.pack") != Cells::layout(other, "a.pack") && Cells::layout(columns, "a.pack") != Cells::layout(columns, "b.pack"), "a file of another layout or of other weights is known");
    std::vector<Column> two{{live[0].data(), 1024, true}, {live[0].data() + 256 * 1024, 1024, true}};
    const std::vector<Piece> both = cells.pieces(two, 0, 256, true);
    check(both.size() == 2 && (uint8_t*) both[0].card + both[0].bytes == both[1].card && both[0].home != both[1].home, "two arrays that touch stay two copies");
    for (auto& v : live) std::fill(v.begin(), v.end(), uint8_t(0));
    cells.trade(columns, 0, 601, true);
    card(cells.pieces(columns, 0, 601, true), true);
    for (size_t i = 0; i < strides.size(); ++i) {
        const size_t n = 601 * strides[i];
        check(std::equal(live[i].begin(), live[i].begin() + (ptrdiff_t) n, was[i].begin()), "the blocks come back as they were");
        check(std::all_of(live[i].begin() + (ptrdiff_t) n, live[i].end(), [](uint8_t b) { return b == 0; }), "nothing past the asked blocks is touched");
    }
    const std::string path = (std::filesystem::temp_directory_path() / "forge-chat-shelf.test").string();
    const size_t slab = Cells::slab_bytes(columns);
    {
        const Sheet out(path, true, true);
        for (size_t s = 0; s < cells.slabs.size(); ++s) out.put(cells.slabs[s].get(), slab);
    }
    {
        const Sheet out(path, true);
        out.at(slab);
        out.put(cells.slabs[1].get(), slab);
    }
    std::vector<uint8_t> all(3 * slab - 100);
    read_wide(path, 100, all.data(), all.size());
    for (size_t i = 0; i < all.size(); ++i) check(all[i] == cells.slabs[(i + 100) / slab][(i + 100) % slab], "the file holds the slabs");
    bool told = false;
    try {
        read_wide(path, 200, all.data(), all.size());
    } catch (const std::exception&) {
        told = true;
    }
    check(told, "a short file is told");
    CellsOf<16> thin;
    std::vector<Column> pages{{live[0].data(), 512, true}, {live[1].data(), 32, true}};
    std::fill(live[0].begin(), live[0].end(), uint8_t(7));
    thin.grow(pages, 40);
    card(thin.pieces(pages, 0, 40, true), false);
    std::fill(live[0].begin(), live[0].end(), uint8_t(0));
    card(thin.pieces(pages, 0, 40, true), true);
    check(thin.slabs.size() == 3 && CellsOf<16>::slab_bytes(pages) * 16 == Cells::slab_bytes(pages), "sixteen large blocks make a small piece");
    check(std::all_of(live[0].begin(), live[0].begin() + 40 * 512, [](uint8_t b) { return b == 7; }) && live[0][40 * 512] == 0, "small pieces bring back what they took");
    std::filesystem::remove(path);
    told = false;
    try {
        spread(50, [](int i) {
            if (i == 31) throw std::runtime_error("no");
        });
    } catch (const std::exception&) {
        told = true;
    }
    check(told, "a failed share of the work is told");
    seals(path);
    std::puts("chat_shelf: PASS");
}
