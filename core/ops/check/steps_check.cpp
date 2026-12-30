#include "host_check.hpp"
#include "../../steps.cuh"

using namespace forge;
using namespace forge::steps;

namespace check {
namespace {

enum Op : u32 { kMark = 1, kBreak, kOver };
constexpr uint32_t kFailedStep = 0x57000000u;

struct Probe {
    static void run(u32 op, const ops::Spot& at, int, const unsigned char FORGE_AS4* body, ops::LdsWord* broken = nullptr) {
        Args<void(u32*, u32*)>::call(body, [&](u32* ran, u32* stop) {
            if (at.tid == 0) ++*ran;
            if (at.tid == 0 && op == kOver && !*stop) *stop = kEnough;
            if (at.tid == 37 && op == kBreak && broken) *broken = 1u;
        });
    }
};

struct Pass {
    Board& board;
    Book book;
    u32 ran[4] = {}, words[2] = {};
    u32& late = words[0];
    explicit Pass(Board& b) : board(b) { memset((void*) &board, 0, sizeof(Board)); }
    void add(u32 op, int jobs) {
        u32* const mine = ran + book.steps.size();
        book.add(op, jobs, jobs, [&](unsigned char* to) { Args<void(u32*, u32*)>::pack(to, mine, &board.stop); });
    }
    void run(u32 eager, u32 round = 0) {
        book.close();
        static u32 lds[kControl + 4];
        lanes::run(3, 256, [&] { run_steps<Probe>(book.steps.data(), &board, nullptr, words, book.mains, eager, (u32) book.steps.size(), (ops::LdsWord*) lds, round); }, rng.u());
    }
    bool clean() const {
        bool ok = !board.left && !board.front[0] && !board.front[1];
        for (size_t i = 0; i < book.steps.size(); ++i) ok = ok && !board.done[i * kLine] && !board.done[i * kLine + 1];
        return ok;
    }
    std::string told() const {
        char s[96];
        snprintf(s, sizeof s, "ran %u %u %u, stop %u, why %u, late %08x", ran[0], ran[1], ran[2], board.stop, board.why, late);
        return s;
    }
};

}

void steps() {
    static Board board;
    for (const u32 eager : {0u, 1u, 2u}) {
        Pass p(board);
        p.add(kMark, 1);
        p.book.aside = true;
        p.add(kMark, 2);
        p.book.aside = false;
        p.add(kMark, 1);
        p.run(eager);
        expect("steps, " + std::to_string(eager) + " of 3 groups in order: the first group on the card alone finishes a side step", p.ran[0] == 1 && p.ran[1] == 2 && p.ran[2] == 1 && !board.stop && p.clean(), p.told());
    }
    for (const u32 eager : {0u, 3u}) {
        const std::string how = eager ? "steps, eager: " : "steps: ";
        {
            Pass p(board);
            p.add(kMark, 2);
            p.add(kMark, 3);
            p.add(kMark, 1);
            p.run(eager);
            expect(how + "a sound pass runs every job once", p.ran[0] == 2 && p.ran[1] == 3 && p.ran[2] == 1 && !board.stop && !p.late && p.clean(), p.told());
        }
        {
            Pass p(board);
            p.add(kMark, 2);
            p.add(kBreak, 3);
            p.add(kMark, 1);
            p.run(eager);
            expect(how + "nothing runs on what a failed job left", p.ran[2] == 0, p.told());
            expect(how + "one lane's failure is the whole pass's", board.stop == kLate && board.why == 2 && p.late == kFailedStep + 1 && p.clean(), p.told());
        }
        {
            Pass p(board);
            p.add(kBreak, 1);
            p.book.after.clear();
            p.add(kBreak, 1);
            p.run(eager);
            expect(how + "the first failure keeps its name", p.ran[1] == 1 && board.stop == kLate && board.why == 1 && p.late == kFailedStep, p.told());
        }
        {
            Pass p(board);
            p.add(kOver, 1);
            p.add(kBreak, 1);
            p.run(eager);
            expect(how + "a failure outranks an early end", board.stop == kLate && board.why == 2 && p.late == kFailedStep + 1, p.told());
        }
        for (const u32 op : {kMark, kBreak}) {
            Pass p(board);
            p.add(kMark, 2);
            p.add(op, 3);
            p.run(eager);
            const bool quiet = !p.words[1];
            p.run(eager, 9);
            expect(how + (op == kBreak ? "a failed pass" : "a sound pass") + " tells the host that it is over, when asked", quiet && p.words[1] == 9 && p.clean(), p.told());
        }
        {
            Pass p(board);
            p.late = 7;
            p.add(kBreak, 1);
            p.run(eager);
            expect(how + "a cause already told is kept", board.stop == kLate && board.why == 1 && p.late == 7, p.told());
        }
    }
}

}
