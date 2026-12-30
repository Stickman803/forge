#include "saved_chats.hpp"

#include <cstdio>

using namespace forge::shelf;

static void check(bool fine, const char* what) {
    if (fine) return;
    std::fprintf(stderr, "FAILED %s\n", what);
    std::exit(1);
}

template <class E, class F> static bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

struct Kept {
    int turns = 0;
};

template <int BLOCKS> struct Toy {
    using Desk = Chats<4, Kept, BLOCKS>;
    static constexpr int CONTEXT = 6000;
    std::vector<uint8_t> hub = std::vector<uint8_t>(CONTEXT / 4 * 64), host = std::vector<uint8_t>(CONTEXT / 4 * 16), room = std::vector<uint8_t>(Desk::DESK);
    uint64_t state = 1;
    std::vector<int32_t> said;
    Desk chats;
    int copies = 0, seated = 0;

    Toy() {
        chats.columns = {{hub.data(), 64, true}, {host.data(), 16, false}};
        chats.part_bytes = sizeof state;
        chats.stamp = Desk::Kept::layout(chats.columns, "toy");
        chats.desk = room.data();
    }
    void carry(const std::vector<Piece>& all, bool in) {
        chats.carry(all, in, [&](const Piece& p, uint8_t* at, size_t bytes) {
            std::memcpy(in ? p.card : at, in ? at : p.card, bytes);
            ++copies;
        }, [] {});
    }
    void say(int32_t word) {
        const int i = (int) said.size();
        state = state * 31 + (uint32_t) word;
        for (int b = 0; b < 16; ++b) hub[(size_t) i * 16 + (size_t) b] = (uint8_t) (word * 7 + b);
        for (int b = 0; b < 4; ++b) host[(size_t) i * 4 + (size_t) b] = (uint8_t) (word * 5 + b);
        said.push_back(word);
    }
    void read(int count, int seed) {
        for (int i = 0; i < count; ++i) say(seed * 1000 + i % 777);
    }
    Held point() {
        const Held p = std::make_shared<Point>();
        p->pos = (int) said.size();
        p->parts = room_for();
        return p;
    }
    Bytes room_for() {
        Bytes b = forge::shelf::room(sizeof state);
        std::memcpy(b.get(), &state, sizeof state);
        return b;
    }
    void stow() {
        auto& c = chats.here();
        const int upto = Desk::cells_of((int) said.size());
        if (upto > c.stowed) chats.lift(c, upto, [&](const auto& all, bool in) { carry(all, in); });
        c.stowed = (int) said.size() / 4;
    }
    void park() {
        stow();
        chats.here().end = point();
        chats.here().said = std::move(said);
        said.clear();
        std::fill(hub.begin(), hub.end(), uint8_t(0xEE));
        std::fill(host.begin(), host.end(), uint8_t(0xEE));
        state = 0;
    }
    void bring() {
        auto& c = chats.here();
        said = std::move(c.said);
        chats.lower(c, Desk::cells_of((int) said.size()), [&](const auto& all, bool in) { carry(all, in); }, [&](int n) { seated = n; });
        if (c.end) std::memcpy(&state, c.end->parts.get(), sizeof state);
        else state = 1;
    }
    void to(int which) {
        chats.sit(which);
        chats.move([&] { park(); }, [&] { bring(); });
    }
    bool same(const Toy& o) const {
        const size_t n = said.size();
        return said == o.said && state == o.state && std::equal(hub.begin(), hub.begin() + (ptrdiff_t) (n * 16), o.hub.begin()) && std::equal(host.begin(), host.begin() + (ptrdiff_t) (n * 4), o.host.begin());
    }
    void file(int place, const std::string& path, int count) {
        auto& c = chats.asked();
        if (chats.live()) stow();
        const auto& all = chats.live() ? said : c.said;
        chats.file(c, path, count, count / 4, count == (int) all.size());
        chats.file_point(path, *chats.to_file(place, count), all.data(), 42);
    }
};

template <int BLOCKS> static void run() {
    using Toy = ::Toy<BLOCKS>;
    Toy a, plain_one, plain_two;
    check(throws<std::out_of_range>([&] { a.chats.sit(1); }), "a chat that is not there cannot be sat in");
    check(throws<std::invalid_argument>([&] { a.chats.open(0); }), "no chats is refused");
    a.chats.open(2);
    check(throws<std::logic_error>([&] { a.chats.open(1); }), "chats are not taken away");
    check(a.chats.many() && a.chats.live(), "two chats, the first one seated");

    a.read(2503, 1), plain_one.read(2503, 1);
    a.to(1);
    check(a.said.empty() && a.chats.seat == 1, "a new chat starts empty");
    a.read(1101, 2), plain_two.read(1101, 2);
    a.to(0);
    check(a.same(plain_one) && a.seated == 626, "the first chat comes back whole");
    a.read(5, 3), plain_one.read(5, 3);
    const int before = a.copies;
    a.to(1);
    check(a.same(plain_two), "so does the second");
    check(a.copies - before <= 2, "only what is new goes out");
    a.to(0);
    check(a.same(plain_one), "a chat that went on comes back whole");

    check(throws<std::runtime_error>([&] {
        a.chats.sit(1);
        a.chats.move([] { throw std::runtime_error("no"); }, [] {});
    }) && a.chats.seat == 0 && a.chats.wanted == 1, "a chat that cannot leave keeps its seat");
    a.chats.sit(0);

    check(throws<std::invalid_argument>([&] { a.chats.place(-1); }) && throws<std::out_of_range>([&] { a.chats.marked(3); }), "marks that are not there");
    const std::string path = (std::filesystem::temp_directory_path() / "forge-saved-chats.test").string();
    const auto clean = [&] {
        for (const auto& f : std::filesystem::directory_iterator(std::filesystem::temp_directory_path()))
            if (f.path().filename().string().starts_with("forge-saved-chats.test")) std::filesystem::remove(f.path());
    };
    clean();
    a.chats.place(2) = a.point();
    a.file(2, path, 2508);
    a.read(700, 4), plain_one.read(700, 4);
    check(throws<std::runtime_error>([&] { a.file(2, path, 3208); }), "a mark of another place is not filed");
    a.chats.place(0) = a.point();
    a.file(0, path, 3208);
    check(a.chats.here().filed == 802, "whole cells count as filed");

    Toy b;
    const auto fetch = [&](Toy& t, int count) {
        typename Toy::Desk::One c;
        const Held p = t.chats.fetch(c, path, count, t.said, [&](const auto& all, bool in) { t.carry(all, in); }, [&](int n) { t.seated = n; });
        std::memcpy(&t.state, p->parts.get(), sizeof t.state);
        check(p->pos == count && p->tag == 42, "the point says where it stands");
    };
    fetch(b, 3208);
    check(b.same(plain_one) && b.seated == 802, "another engine takes the chat out of its files");
    Toy early, plain_early;
    plain_early.read(2503, 1), plain_early.read(5, 3);
    fetch(early, 2508);
    check(early.same(plain_early), "an earlier point of the same file still stands");
    Toy other;
    other.chats.stamp ^= 1;
    check(throws<std::runtime_error>([&] { fetch(other, 3208); }), "a file of other weights is refused");

    a.chats.cut(1002);
    check(a.chats.here().stowed == 250 && a.chats.here().filed == 250 && !a.chats.here().end, "a step back forgets what lies past it");
    a.chats.here().lose();
    check(a.chats.here().cells.slabs.empty() && !a.chats.here().stowed, "a lost chat keeps nothing");
    clean();
}

int main() {
    run<256>();
    run<16>();
    std::puts("saved_chats: PASS");
}
