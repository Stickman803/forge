#pragma once
#include "graph_exec.hpp"

#include <deque>
#include <limits>
#include <optional>
#include <random>

namespace forge::exec {

struct SimWork {
    int slot = 0;
    bool open = true;
    int id = 0;
};

struct SimLoad {
    std::vector<double> stage_us;
    double jitter = 0, wire_us = 100, launch_us = 120;
    u64 seed = 1;
    int broken_card = -1;
    int broken_after = 0;
    bool wedge = false;
};

struct SimSpan {
    int card = 0, id = 0;
    u32 seq = 0;
    double began = 0, waited = 0, ended = 0;
};

class SimCards {
public:
    using Work = SimWork;

    SimCards(const Plan& plan, SimLoad load) : load_(std::move(load)), dice_(load_.seed), lanes_(plan.cards.size()) {}

    int count() const { return static_cast<int>(lanes_.size()); }
    Board& board() { return board_; }
    bool wire(int, const Plan::Edge& edge, int slots) {
        slots_.emplace_back(static_cast<size_t>(slots), 0u);
        return edge.p2p;
    }
    bool queue(int card, const ReadJob<Work>& job) {
        lanes_[card].held.push_back({job, now_ + load_.launch_us});
        return true;
    }
    bool queue(int, const StepJob&) { return false; }
    bool flush(int card) {
        Lane& l = lanes_[card];
        l.ready.insert(l.ready.end(), l.held.begin(), l.held.end());
        l.held.clear();
        return true;
    }
    bool drained(int card) { return flush(card) && !lanes_[card].run && lanes_[card].ready.empty(); }
    i64 now_us() const { return static_cast<i64>(now_); }
    double ticks_per_us() const { return 1; }
    int bells() const { return 0; }
    void pause() {
        if (move()) return;
        double next = std::numeric_limits<double>::infinity();
        for (const Lane& l : lanes_) {
            if (l.run) next = std::min(next, l.run->until);
            else if (!l.ready.empty()) next = std::min(next, l.ready.front().from);
        }
        now_ = next < std::numeric_limits<double>::infinity() ? std::max(now_, next) : now_ + 1000;
        move();
    }

    double clock() const { return now_; }
    const std::vector<SimSpan>& spans() const { return spans_; }
    int overwritten() const { return overwritten_; }
    double longest_wait_us() const { return longest_wait_; }

private:
    struct Held {
        ReadJob<Work> job;
        double from = 0;
    };
    struct Run {
        ReadJob<Work> job;
        int block = 0;
        bool waiting = true;
        double asked = 0, until = 0, began = 0, waited = 0;
    };
    struct Lane {
        std::deque<Held> held, ready;
        std::optional<Run> run;
        int finished = 0;
    };

    double drawn(double us) { return us * (1 + load_.jitter * std::uniform_real_distribution<double>(-1, 1)(dice_)); }
    bool dead() const { return board_.gate.dead.load() != 0; }
    void fail(u32 why) {
        board_.gate.why = why;
        board_.gate.dead = 1;
    }
    bool move() {
        bool any = false;
        for (bool again = true; again;) {
            again = false;
            for (size_t c = 0; c < lanes_.size(); ++c) again = step(static_cast<int>(c)) || again;
            any = any || again;
        }
        return any;
    }
    bool step(int card) {
        Lane& l = lanes_[card];
        if (!l.run) {
            if (l.ready.empty() || l.ready.front().from > now_) return false;
            Run r;
            r.job = l.ready.front().job;
            r.asked = r.began = now_;
            r.until = now_ + 1000.0 * r.job.wait_ms;
            l.ready.pop_front();
            if (dead()) return true;
            l.run = r;
            return true;
        }
        Run& r = *l.run;
        if (l.run->job.lands && load_.wedge && card == load_.broken_card && l.finished >= load_.broken_after) {
            r.until = std::numeric_limits<double>::infinity();
            return false;
        }
        if (dead()) return l.run.reset(), true;
        const ReadJob<Work>& j = r.job;
        if (r.waiting) {
            if (j.in && slots_[j.in.edge][j.in.slot + r.block] != j.in.tag) {
                if (now_ < r.until) return false;
                fail(kInputNeverCame);
                return true;
            }
            const double waited = now_ - r.asked;
            r.waited += waited;
            longest_wait_ = std::max(longest_wait_, waited);
            if (j.in) board_.taken[j.in.edge].v = j.round;
            r.waiting = false;
            r.until = now_ + (j.in ? load_.wire_us : 0) + drawn(load_.stage_us[card]) / j.handoffs;
            return true;
        }
        if (now_ < r.until) return false;
        if (card == load_.broken_card && l.finished >= load_.broken_after) {
            load_.broken_card = -1;
            fail(kPeerNeverCame);
            return true;
        }
        if (j.out) {
            u32& slot = slots_[j.out.edge][j.out.slot + r.block];
            if (j.handoffs == 1 && slot != 0 && !reached(board_.taken[j.out.edge].v, slot)) ++overwritten_;
            slot = j.out.tag;
        }
        if (++r.block < j.handoffs) {
            r.waiting = true;
            r.asked = now_;
            r.until = now_ + 1000.0 * j.wait_ms;
            return true;
        }
        Span& s = board_.span[card][j.round % kSpans];
        s.began = static_cast<u64>(r.began);
        s.ended = static_cast<u64>(now_);
        s.waited = static_cast<u64>(r.waited);
        spans_.push_back({card, j.work->id, j.seq, r.began, r.waited, now_});
        board_.done[card].v = j.round;
        ++l.finished;
        l.run.reset();
        return true;
    }

    SimLoad load_;
    std::mt19937_64 dice_;
    Board board_;
    std::vector<Lane> lanes_;
    std::vector<std::vector<u32>> slots_;
    std::vector<SimSpan> spans_;
    double now_ = 0, longest_wait_ = 0;
    int overwritten_ = 0;
};
static_assert(CardSet<SimCards>);

struct SimRun {
    bool finished = false, wedged = false, in_order = true;
    int landed = 0, failures = 0;
    double us = 0;
    std::vector<double> busy_us;
};
inline SimRun simulate(const Plan& plan, SimCards& cards, const std::vector<SimWork>& works) {
    Crew<SimCards> crew(cards, plan);
    Reader<SimCards> reader(crew);
    SimRun out;
    size_t next = 0;
    for (int tries = 0; out.landed < static_cast<int>(works.size());) {
        while (next < works.size() && reader.takes(works[next])) reader.feed(works[next++]);
        switch (reader.poll()) {
            case Reader<SimCards>::Event::none: cards.pause(); break;
            case Reader<SimCards>::Event::landed:
                out.in_order = out.in_order && reader.landed().id == works[static_cast<size_t>(out.landed)].id;
                ++out.landed;
                tries = 0;
                break;
            case Reader<SimCards>::Event::failed:
                ++out.failures;
                if (!crew.settle() || ++tries > kTries) {
                    out.wedged = crew.wedged();
                    out.us = cards.clock();
                    return out;
                }
                reader.forget();
                next = static_cast<size_t>(out.landed);
        }
    }
    out.finished = true;
    out.us = cards.clock();
    out.busy_us = crew.busy_us();
    return out;
}

}
