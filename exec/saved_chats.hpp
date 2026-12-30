#pragma once
#include "chat_shelf.hpp"

#include <immintrin.h>
#include <utility>

namespace forge::shelf {

struct Point {
    int pos = 0;
    uint64_t tag = 0;
    Bytes parts;
};
using Held = std::shared_ptr<Point>;

struct Nothing {};

template <class MORE = Nothing, class KEPT = Cells> struct Chat : MORE {
    std::vector<int32_t> said;
    KEPT cells;
    int stowed = 0, filed = 0, known = 0;
    std::string file;
    Held end;
    bool broken = false;

    void lose() {
        cells.slabs.clear();
        stowed = filed = 0;
        end.reset();
    }
};

template <int CELL, class MORE = Nothing, int BLOCKS = Cells::SLAB> struct Chats {
    using Kept = CellsOf<BLOCKS>;
    using One = Chat<MORE, Kept>;
    static constexpr size_t DESK = (size_t) 64 << 20;

    std::vector<One> all = std::vector<One>(1);
    std::vector<Held> marks;
    std::vector<Column> columns;
    int seat = 0, wanted = 0;
    uint8_t* desk = nullptr;
    size_t part_bytes = 0;
    uint64_t stamp = 0;

    static int cells_of(int words) { return (words + CELL - 1) / CELL; }
    One& here() { return all[(size_t) seat]; }
    const One& here() const { return all[(size_t) seat]; }
    One& asked() { return all[(size_t) wanted]; }
    bool live() const { return wanted == seat; }
    bool many() const { return all.size() > 1; }

    void open(int count) {
        if (count < 1) throw std::invalid_argument("at least one chat");
        if (count < (int) all.size()) throw std::logic_error("the chats are already seated");
        all.resize((size_t) count);
    }
    One& at(int which) {
        if (which < 0 || which >= (int) all.size()) throw std::out_of_range("no such chat");
        return all[(size_t) which];
    }
    void sit(int to) {
        (void) at(to);
        wanted = to;
    }
    template <class Park, class Bring> void move(Park&& park, Bring&& bring) {
        if (live()) return;
        const int to = std::exchange(wanted, seat);
        try {
            park();
        } catch (...) {
            wanted = to;
            throw;
        }
        wanted = seat = to;
        bring();
    }

    Held& place(int which) {
        if (which < 0) throw std::invalid_argument("no such place for a mark");
        if ((int) marks.size() <= which) marks.resize((size_t) which + 1);
        return marks[(size_t) which];
    }
    Held marked(int which) const {
        if (which < 0 || which >= (int) marks.size() || !marks[(size_t) which]) throw std::out_of_range("nothing is marked there");
        return marks[(size_t) which];
    }
    void cut(int pos) {
        One& c = here();
        c.stowed = std::min(c.stowed, pos / CELL);
        c.filed = std::min(c.filed, pos / CELL);
        if (c.end && c.end->pos > pos) c.end.reset();
    }

    template <class Copy, class Wait> void carry(const std::vector<Piece>& pieces, bool in, Copy&& copy, Wait&& wait) { ferry(desk, DESK, pieces, in, copy, wait); }
    template <class Carry> void lift(One& c, int upto, Carry&& carry) {
        c.cells.grow(columns, upto);
        c.cells.trade(columns, c.stowed, upto, false);
        carry(c.cells.pieces(columns, c.stowed, upto, true), false);
    }
    template <class Carry, class Seat> void lower(const One& c, int blocks, Carry&& carry, Seat&& seated) {
        c.cells.trade(columns, 0, blocks, true);
        _mm_sfence();
        seated(blocks);
        carry(c.cells.pieces(columns, 0, blocks, true), true);
    }

    void file(One& c, const std::string& path, int count, int full, bool whole) {
        const size_t slab = Kept::slab_bytes(columns);
        if (c.file != path || !holds(path + ".hub", (uint64_t) Kept::slabs_for(c.filed) * slab)) {
            c.file = path;
            c.filed = 0;
        }
        if (full <= c.filed && !whole && c.filed) return;
        const Sheet to(path + ".hub", true);
        for (int s = c.filed / Kept::SLAB; s < Kept::slabs_for(cells_of(count)); ++s) {
            to.at((uint64_t) s * slab);
            to.put(c.cells.slabs.at((size_t) s).get(), slab);
        }
        c.filed = std::max(c.filed, full);
    }
    Held to_file(int which, int count) const {
        const Held p = which < (int) marks.size() ? marks[(size_t) which] : nullptr;
        if (!p || p->pos != count) throw std::runtime_error("no mark stands at " + std::to_string(count));
        return p;
    }
    void file_point(const std::string& path, const Point& p, const int32_t* words, uint64_t turn = 0) const {
        write_whole(path + "." + std::to_string(p.pos), {Head::POINT, (uint64_t) p.pos, part_bytes, stamp, turn}, words, p.parts.get());
    }
    template <class Carry, class Seat> Held fetch(One& c, const std::string& path, int count, std::vector<int32_t>& words, Carry&& carry, Seat&& seated) const {
        const std::string state = path + "." + std::to_string(count);
        const Head head = read_head(state, words);
        if (head.magic != Head::POINT || head.words != (uint64_t) count || head.bytes != part_bytes || head.extra != stamp) throw std::runtime_error(state + " is of another engine");
        const Held p = std::make_shared<Point>();
        p->pos = count;
        p->tag = head.turn;
        auto parts = std::async(std::launch::async, [&] { p->parts = read_body(state, head); });
        const int blocks = cells_of(count);
        const size_t slab = Kept::slab_bytes(columns);
        c.cells.grow(columns, blocks);
        spread(Kept::slabs_for(blocks), [&](int s) {
            const Sheet from(path + ".hub", false);
            from.at((uint64_t) s * slab);
            from.get(c.cells.slabs[(size_t) s].get(), slab);
            for (const Piece& piece : c.cells.pieces(columns, s * Kept::SLAB, std::min(blocks, (s + 1) * Kept::SLAB), false)) std::memcpy(piece.card, piece.host, piece.bytes);
        });
        _mm_sfence();
        seated(blocks);
        carry(c.cells.pieces(columns, 0, blocks, true), true);
        parts.get();
        return p;
    }
};

}
