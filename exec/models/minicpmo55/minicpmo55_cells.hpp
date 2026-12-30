#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include "minicpmo55_shape.hpp"

namespace forge::minicpmo55 {

struct TurnAsk {
    uint32_t slot, fresh;
    int32_t by, spare;
};
struct MoveAsk {
    uint32_t from, to;
};

class Cells {
    struct Cell {
        int32_t pos = 0, want = 0, applied = 0;
        bool live = false, kept = false;
    };
    std::vector<Cell> cell_;
    std::vector<int> live_in_, free_, order_;
    int fill_ = PAGE_SLOTS, live_ = 0;

    void release(size_t at) {
        free_.push_back(order_[at]);
        if (at + 1 == order_.size()) fill_ = PAGE_SLOTS;
        order_.erase(order_.begin() + (ptrdiff_t) at);
    }

public:
    explicit Cells(int slots) : cell_((size_t) (slots + PAGE_SLOTS - 1) / PAGE_SLOTS * PAGE_SLOTS), live_in_(cell_.size() / PAGE_SLOTS) { clear(); }
    void clear() {
        std::fill(cell_.begin(), cell_.end(), Cell{});
        std::fill(live_in_.begin(), live_in_.end(), 0);
        order_.clear();
        free_.clear();
        for (int p = (int) live_in_.size(); p-- > 0;) free_.push_back(p);
        fill_ = PAGE_SLOTS;
        live_ = 0;
    }
    int live() const { return live_; }
    int slots() const { return (int) cell_.size(); }
    int room() const { return (PAGE_SLOTS - fill_) + (int) free_.size() * PAGE_SLOTS; }
    const std::vector<int>& pages() const { return order_; }

    int32_t top() const {
        int32_t m = std::numeric_limits<int32_t>::min();
        for (const Cell& c : cell_)
            if (c.live) m = std::max(m, c.pos);
        return live_ ? m : -1;
    }
    int32_t low() const {
        int32_t m = std::numeric_limits<int32_t>::max();
        for (const Cell& c : cell_)
            if (c.live) m = std::min(m, c.pos);
        return live_ ? m : -1;
    }

    struct Seat {
        uint32_t slot;
        int32_t order;
    };
    Seat sit(int32_t pos) {
        if (fill_ == PAGE_SLOTS) {
            if (free_.empty()) throw std::runtime_error("the context is full");
            order_.push_back(free_.back());
            free_.pop_back();
            fill_ = 0;
        }
        const int page = order_.back(), s = fill_++;
        Cell& c = cell_[(size_t) page * PAGE_SLOTS + s];
        c = {pos, 0, 0, true, false};
        ++live_in_[page];
        ++live_;
        return {(uint32_t) (page * PAGE_SLOTS + s), (int32_t) ((order_.size() - 1) * PAGE_SLOTS + s)};
    }

    std::vector<uint32_t> remove(int32_t from, int32_t to) {
        std::vector<uint32_t> gone;
        for (size_t i = 0; i < cell_.size(); ++i)
            if (cell_[i].live && cell_[i].pos >= from && cell_[i].pos < to) {
                cell_[i].live = false;
                --live_in_[i / PAGE_SLOTS];
                --live_;
                gone.push_back((uint32_t) i);
            }
        for (size_t at = order_.size(); at-- > 0;)
            if (!live_in_[order_[at]]) release(at);
        std::vector<bool> held(live_in_.size());
        for (const int p : order_) held[p] = true;
        std::erase_if(gone, [&](uint32_t s) { return !held[s / PAGE_SLOTS]; });
        return gone;
    }

    void add(int32_t from, int32_t to, int32_t by) {
        for (Cell& c : cell_)
            if (c.live && c.pos >= from && c.pos < to) {
                c.pos += by;
                c.want += by;
            }
    }

    std::vector<TurnAsk> turns() {
        std::vector<TurnAsk> all;
        for (size_t i = 0; i < cell_.size(); ++i) {
            Cell& c = cell_[i];
            if (!c.live || c.want == c.applied) continue;
            all.push_back({(uint32_t) i, c.kept ? 0u : 1u, c.want, 0});
            c.kept = true;
            c.applied = c.want;
        }
        return all;
    }

    std::vector<MoveAsk> compact() {
        const int whole = live_ / PAGE_SLOTS, rest = live_ % PAGE_SLOTS, stay = whole + (rest > 0);
        std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return live_in_[a] > live_in_[b]; });
        std::vector<uint32_t> from, to;
        for (size_t i = 0; i < order_.size(); ++i) {
            const int keep = (int) i < whole ? PAGE_SLOTS : (int) i < stay ? rest : 0;
            for (int s = 0; s < PAGE_SLOTS; ++s) {
                const uint32_t at = (uint32_t) (order_[i] * PAGE_SLOTS + s);
                if (cell_[at].live && s >= keep) from.push_back(at);
                if (!cell_[at].live && s < keep) to.push_back(at);
            }
        }
        std::vector<MoveAsk> moves;
        for (size_t i = 0; i < from.size(); ++i) {
            Cell& a = cell_[from[i]];
            cell_[to[i]] = {a.pos, a.want - a.applied, 0, true, false};
            a.live = false;
            --live_in_[from[i] / PAGE_SLOTS];
            ++live_in_[to[i] / PAGE_SLOTS];
            moves.push_back({from[i], to[i]});
        }
        for (size_t i = (size_t) stay; i < order_.size(); ++i) free_.push_back(order_[i]);
        order_.resize((size_t) stay);
        fill_ = rest ? rest : PAGE_SLOTS;
        return moves;
    }
};

}
