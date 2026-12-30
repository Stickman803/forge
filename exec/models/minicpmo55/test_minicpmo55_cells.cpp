#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include "minicpmo55_cells.hpp"

using namespace forge::minicpmo55;

#define NEED(x) ((x) ? (void) 0 : (std::printf("line %d: %s\n", __LINE__, #x), std::exit(1)))

struct Twin {
    int pos, angle, kept_angle;
    bool seen;
};

int main() {
    std::mt19937 rng(7);
    long moved = 0, turned = 0, full = 0, sat = 0;
    for (int game = 0; game < 300; ++game) {
        Cells c(64 * (2 + (int) (rng() % 7)));
        std::map<uint32_t, Twin> card;
        std::map<int, int> truth;
        int next = 0;
        for (int step = 0; step < 120; ++step) {
            const int what = (int) (rng() % 10), span = std::max(1, next);
            if (what < 6) {
                const int rows = 1 + (int) (rng() % 90);
                if (c.live() + rows > c.slots()) {
                    c.clear(), card.clear(), truth.clear(), next = 0, ++full;
                    continue;
                }
                for (const TurnAsk& t : c.turns()) {
                    Twin& w = card.at(t.slot);
                    if (t.fresh) w.kept_angle = w.angle;
                    w.angle = w.kept_angle + t.by, ++turned;
                }
                if (c.room() < rows)
                    for (const MoveAsk& m : c.compact()) {
                        NEED(card.count(m.from) && card[m.from].seen);
                        NEED(!card.count(m.to) || !card[m.to].seen);
                        card[m.to] = card[m.from], card[m.from].seen = false, ++moved;
                    }
                NEED(c.room() >= rows);
                for (int r = 0; r < rows; ++r) {
                    const auto s = c.sit(next);
                    NEED(!card.count(s.slot) || !card[s.slot].seen);
                    NEED(c.pages()[(size_t) s.order / 64] == (int) s.slot / 64 && s.order % 64 == (int) s.slot % 64);
                    card[s.slot] = {next, next, 0, true};
                    ++truth[next++], ++sat;
                }
            } else {
                int a = (int) (rng() % span), b = a + 1 + (int) (rng() % 60);
                if (b > next) b = next;
                if (a >= b) continue;
                const auto gone = c.remove(a, b);
                std::vector<bool> held(c.slots() / 64);
                for (int p : c.pages()) held[p] = true;
                for (auto& [slot, w] : card)
                    if (w.seen && w.pos >= a && w.pos < b) {
                        const bool told = std::find(gone.begin(), gone.end(), slot) != gone.end();
                        NEED(told == held[slot / 64]);
                        w.seen = false;
                    }
                for (int p = a; p < b; ++p) truth.erase(p);
                if (what < 9) {
                    c.add(b, next, a - b);
                    std::map<int, int> after;
                    for (const auto& [p, n] : truth) after[p >= b ? p + a - b : p] += n;
                    truth = after;
                    for (auto& [slot, w] : card)
                        if (w.seen && w.pos >= b) w.pos += a - b;
                    next += a - b;
                }
            }
            int live = 0;
            for (const auto& [slot, w] : card) live += w.seen;
            NEED(live == c.live() && live == (int) truth.size());
            NEED(c.top() == (truth.empty() ? -1 : truth.rbegin()->first) && c.low() == (truth.empty() ? -1 : truth.begin()->first));
        }
        for (const TurnAsk& t : c.turns()) {
            Twin& w = card.at(t.slot);
            if (t.fresh) w.kept_angle = w.angle;
            w.angle = w.kept_angle + t.by;
        }
        for (const auto& [slot, w] : card) NEED(!w.seen || w.angle == w.pos);
    }
    std::printf("cells: 300 games, %ld rows sat, %ld turned, %ld moved, %ld times full: every key ends at the angle of its position\n", sat, turned, moved, full);
}
