#pragma once
#include "ops/rdna2_norms.cuh"
#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

namespace forge::steps {

constexpr int kDeps = 6, kBody = 176, kMost = 1536, kLine = 32, kControl = 16, kTeam = 256;
constexpr u32 kPatience = 100000000u, kLate = 1u, kEnough = 2u, kNone = 0xffffffffu;

struct alignas(16) Step {
    u32 op, blocks, jobs, deps, dep[kDeps], want[kDeps], pad[4];
    alignas(16) unsigned char body[kBody];
};
static_assert(sizeof(Step) == 256 && sizeof(Step) % 16 == 0);

struct Board {
    u32 left, spare, stop, why, began, ended, front[2], pad[kLine - 8];
    u32 done[kMost * kLine];
};
struct Marks {
    u32 claim[kMost], pass[kMost], end[kMost], busy[kMost];
};

template <class T> struct Bring {
    FORGE_FI static T from(const unsigned char FORGE_AS4* p) { return *(const T FORGE_AS4*) p; }
};
template <class T> struct Bring<T*> {
    FORGE_FI static T* from(const unsigned char FORGE_AS4* p) { return (T*) (Gptr<T>) *(T* const FORGE_AS4*) p; }
};
template <class F> struct Args;
template <class... A> struct Args<void(A...)> {
    static constexpr int count = sizeof...(A);
    struct Where {
        int at[count + 1];
    };
    static constexpr Where where() {
        Where w{};
        constexpr int size[count] = {(int) sizeof(A)...};
        int at = 0;
        for (int i = 0; i < count; ++i) {
            at = (at + size[i] - 1) / size[i] * size[i];
            w.at[i] = at;
            at += size[i];
        }
        w.at[count] = at;
        return w;
    }
    static constexpr int bytes = where().at[count];
    static_assert(bytes <= kBody);
    template <int I> static constexpr int offset = where().at[I];

    __host__ static void pack(unsigned char* to, A... a) { pack_at(to, std::index_sequence_for<A...>{}, a...); }
    template <class Fn> FORGE_FI static void call(const unsigned char FORGE_AS4* from, Fn&& fn) { call_at(from, static_cast<Fn&&>(fn), std::index_sequence_for<A...>{}); }

private:
    template <size_t... I> __host__ static void pack_at(unsigned char* to, std::index_sequence<I...>, A... a) { (__builtin_memcpy(to + offset<(int) I>, &a, sizeof(A)), ...); }
    template <class Fn, size_t... I> FORGE_FI static void call_at(const unsigned char FORGE_AS4* from, Fn&& fn, std::index_sequence<I...>) { fn(Bring<A>::from(from + offset<(int) I>)...); }
};

#ifdef FORGE_LANES
FORGE_FI void meet() { lanes::barrier(1); }
FORGE_FI u32 look(const u32* p) { return *p; }
FORGE_FI u32 ticks() { return 0u; }
FORGE_FI void nap() {}
FORGE_FI int fresh(int v) { return v; }
FORGE_FI void settle() {}
FORGE_FI void refresh() {}
#else
FORGE_FI void meet() { ops::lds_barrier(); }
FORGE_FI u32 look(const u32* p) {
    u32 v;
    asm volatile("global_load_dword %0, %1, off glc dlc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
    return v;
}
FORGE_FI u32 ticks() {
    u64 v;
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory");
    return (u32) v;
}
FORGE_FI void nap() { __builtin_amdgcn_s_sleep(1); }
FORGE_FI int fresh(int v) {
    asm volatile("" : "+v"(v));
    return v;
}
FORGE_FI void settle() { asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory"); }
FORGE_FI void refresh() { asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_dcache_inv" ::: "memory"); }
#endif

FORGE_FI void ping(u32* p) {
#ifdef FORGE_LANES
    *p = 0u;
#else
    asm volatile("global_store_dword %0, %1, off glc slc dlc" :: "v"(p), "v"(0u) : "memory");
#endif
}
FORGE_FI void post(u32* p, u32 v) {
#ifdef FORGE_LANES
    *p = v;
#else
    asm volatile("global_store_dword %0, %1, off glc slc dlc" :: "v"(p), "v"(v) : "memory");
#endif
}
FORGE_FI void nudge_job(int tid, u32* peer, u32* ram, u32 times, u32 gap) {
    if (tid) return;
    u32 last = ticks();
#pragma nounroll
    for (u32 i = 0; i < times; ++i) {
        if (peer) ping(peer);
        if (ram) ping(ram);
#pragma nounroll
        for (u32 n = 0; i + 1u < times && n < 4096u && ticks() - last < gap; ++n) nap();
        last = ticks();
    }
}

#if defined(FORGE_M5_KV8) && FORGE_M5_KV8
enum Control : int { kJob, kAt, kNext, kNextAside, kEnd, kEndAside, kEager, kClaimed, kMet, kMetAside, kBroken, kRound };
#else
enum Control : int { kJob, kAt, kNext, kNextAside, kEnd, kEndAside, kEager, kClaimed, kMet, kMetAside, kBroken };
#endif

FORGE_FI bool all_done(const Step* s, const Board* board, u32& k) {
    const u32 deps = s->deps;
#pragma nounroll
    for (; k < deps; ++k)
        if (look(board->done + (size_t) s->dep[k] * kLine) < s->want[k]) return false;
    return true;
}
FORGE_FI bool sides_claimed(const Step* s, const Board* board, u32 mains) {
    const u32 deps = s->deps;
#pragma nounroll
    for (u32 k = 0; k < deps; ++k) {
        const u32 on = s->dep[k];
        if (on >= mains && look(board->done + (size_t) on * kLine + 1u) < s->want[k]) return false;
    }
    return true;
}
FORGE_FI void latch(Board* board, u32* late, u32 at, bool over_enough) {
    u32 was = atomicCAS(&board->stop, 0u, kLate);
    if (over_enough && was == kEnough && atomicCAS(&board->stop, kEnough, kLate) == kEnough) was = 0u;
    if (was) return;
    board->why = at + 1u;
    if (!look(late)) *late = 0x57000000u + at;
}
FORGE_FI bool given_up(Board* board, u32* late, u32 at, u32 i, u32 from) {
    if ((i & 7u) == 1u && look(&board->stop)) return true;
#ifdef FORGE_LANES
    lanes::fail("a step waits for one that cannot have run", (int) at, 0);
#endif
    if ((i & 255u) == 0u && ticks() - from > kPatience) {
        latch(board, late, at, false);
        return true;
    }
    nap();
    return false;
}
FORGE_FI void pick(const Step* steps, Board* board, u32* late, bool timed, ops::LdsWord* control) {
    const u32 from = ticks();
    u32 at = kNone, job = 0u, met = 0u;
#pragma nounroll
    for (u32 i = 1; at == kNone; ++i) {
        const bool eager = control[kEager] != 0u;
        bool left = false, beaten = false;
#pragma nounroll
        for (int n = 0; n < 2; ++n) {
            const int q = eager ? n : 1 - n;
            const u32 end = control[kEnd + q], start = q ? (u32) control[kEnd] : 0u;
            u32 k = control[kNext + q], done = control[kMet + q];
            if (k >= end) continue;
            if (!eager || q || i > 1u) {
                const u32 front = start + look(&board->front[q]);
                if (front > k) k = front, done = 0u;
            }
            bool ready = k < end;
            left |= ready;
            if (ready) ready = eager && !q ? sides_claimed(steps + k, board, control[kEnd]) : all_done(steps + k, board, done);
            if (ready) {
                const u32 jobs = steps[k].jobs;
                job = atomicAdd(board->done + (size_t) k * kLine + 1u, 1u);
                if (job + 1u == jobs) (void) atomicMax(&board->front[q], k + 1u - start);
                if (job < jobs) {
                    at = k;
                    met = done;
                } else {
                    beaten = true;
                    ++k;
                    done = 0u;
                }
            }
            control[kNext + q] = k;
            control[kMet + q] = done;
            if (at != kNone) break;
        }
        if (at != kNone) break;
        if (beaten) continue;
        if (!left) break;
        if (given_up(board, late, control[kNext], i, from)) break;
    }
    if (at == 0u && job == 0u) board->began = from;
    if (timed) control[kClaimed] = ticks();
    if (at != kNone) {
        bool ok = true;
#pragma nounroll
        for (u32 i = 1; ok && !all_done(steps + at, board, met); ++i) ok = !given_up(board, late, at, i, from);
        if (ok && steps[at].pad[1] && look(&board->stop)) ok = false;
        if (!ok) at = kNone;
    }
    control[kJob] = job;
    control[kAt] = at;
}

template <class Ops>
FORGE_FI void run_steps(const Step* steps_, Board* board, Marks* marks, u32* late, u32 mains, u32 eager, u32 count, ops::LdsWord* lds, u32 round = 0u) {
    ops::LdsWord* const control = lds;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        control[kNext] = 0u;
        control[kNextAside] = mains;
        control[kEnd] = mains;
        control[kEndAside] = count;
        control[kEager] = blockIdx.x + eager >= gridDim.x ? 1u : 0u;
        control[kMet] = 0u;
        control[kMetAside] = 0u;
        control[kBroken] = 0u;
#if defined(FORGE_M5_KV8) && FORGE_M5_KV8
        control[kRound] = round;
#endif
    }
    refresh();
#pragma nounroll
    for (;;) {
        if (tid == 0) {
            if (control[kBroken]) control[kAt] = kNone;
            else pick(steps_, board, late, marks != nullptr, control);
        }
        meet();
        const u32 at = (u32) rfl((int) control[kAt]);
        if (at == kNone) break;
        refresh();
        const u32 passed = marks ? ticks() : 0u;
        const Step FORGE_AS4* const s = (const Step FORGE_AS4*) uni(steps_) + at;
        Ops::run(s->op, ops::Spot{rfl((int) control[kJob]) + (int) s->pad[2], fresh(tid), lds + kControl}, (int) s->blocks, s->body, control + kBroken);
        settle();
        meet();
        if (tid == 0) {
            if (marks) {
                const u32 end = ticks();
                (void) atomicMax(&marks->claim[at], ~(u32) control[kClaimed]);
                (void) atomicMax(&marks->pass[at], ~passed);
                (void) atomicMax(&marks->end[at], end);
                (void) atomicAdd(&marks->busy[at], end - passed);
            }
            if (control[kBroken]) latch(board, late, at, true);
            else (void) atomicAdd(board->done + (size_t) at * kLine, 1u);
        }
    }
    if (tid == 0 && atomicAdd(&board->left, 1u) + 1u == gridDim.x) {
#if defined(FORGE_M5_KV8) && FORGE_M5_KV8
        const u32 end_count = control[kEndAside], end_round = control[kRound];
#pragma nounroll
        for (u32 i = 0; i < end_count; ++i) board->done[(size_t) i * kLine] = board->done[(size_t) i * kLine + 1u] = 0u;
        if (look(&board->stop) == kEnough) board->stop = 0u;
        board->ended = ticks();
        board->front[0] = board->front[1] = 0u;
        board->left = 0u;
        if (end_round) {
            settle();
            post(late + 1, end_round);
        }
#else
#pragma nounroll
        for (u32 i = 0; i < count; ++i) board->done[(size_t) i * kLine] = board->done[(size_t) i * kLine + 1u] = 0u;
        if (look(&board->stop) == kEnough) board->stop = 0u;
        board->ended = ticks();
        board->front[0] = board->front[1] = 0u;
        board->left = 0u;
        if (round) {
            settle();
            post(late + 1, round);
        }
#endif
    }
    settle();
}

#if !defined(__HIP_DEVICE_COMPILE__)
struct After {
    u32 many = 0, step[32];

    After() = default;
    After(std::initializer_list<u32> s) {
        for (const u32 i : s) push_back(i);
    }
    size_t size() const { return many; }
    void clear() { many = 0; }
    const u32* begin() const { return step; }
    const u32* end() const { return step + many; }
    u32 operator[](size_t i) const { return step[i]; }
    void push_back(u32 i) {
        if (many == std::size(step)) throw std::runtime_error("a step waits for too many others");
        step[many++] = i;
    }
};
struct Book {
    std::vector<Step> steps;
    std::vector<int> rank;
    std::vector<char> off;
    After after;
    int slot = 0;
    bool guard = false, aside = false;
    u32 mains = 0;

    template <class Fill> void add(u32 op, int blocks, int jobs, Fill&& fill, int from = 0) {
        if (steps.size() >= (size_t) kMost) throw std::runtime_error("a pass has more steps than its board");
        if (after.size() > (size_t) kDeps) throw std::runtime_error("a step waits for too many others");
        const u32 at = (u32) steps.size();
        Step& s = steps.emplace_back();
        s.op = op;
        s.blocks = (u32) blocks;
        s.jobs = (u32) jobs;
        s.pad[0] = (u32) slot;
        s.pad[1] = guard ? 1u : 0u;
        s.pad[2] = (u32) from;
        s.deps = (u32) after.size();
        for (size_t i = 0; i < after.size(); ++i) s.dep[i] = after[i];
        fill(s.body);
        after = {at};
        rank.push_back(slot);
        off.push_back(aside ? 1 : 0);
    }
    template <class Fill> void split(u32 op, int blocks, int jobs, int cut, int late, Fill&& fill) {
        if (cut <= 0 || cut >= jobs) return add(op, blocks, jobs, fill);
        const After had = after;
        const int now = slot;
        add(op, blocks, cut, fill);
        const u32 first = after[0];
        after = had;
        slot = late;
        add(op, blocks, jobs - cut, fill, cut);
        slot = now;
        after.push_back(first);
    }
    void put(Step* out) {
        const size_t n = steps.size();
        Line* line = std::find_if(std::begin(lines), std::end(lines), [&](const Line& l) { return l.ranked == rank && l.parted == off; });
        const bool known = line != std::end(lines);
        if (!known) line = lines + (next_line++ % std::size(lines));
        auto& [ranked, parted, order, to, turn, first_aside] = *line;
        if (!known) {
            order.resize(n);
            to.resize(n);
            turn.resize(n);
            for (size_t i = 0; i < n; ++i) order[i] = (u32) i;
            std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) { return rank[a] < rank[b]; });
            for (size_t i = 0; i < n; ++i) turn[order[i]] = (u32) i;
            first_aside = (u32) (std::stable_partition(order.begin(), order.end(), [&](u32 a) { return !off[a]; }) - order.begin());
            for (size_t i = 0; i < n; ++i) to[order[i]] = (u32) i;
            ranked = rank;
            parted = off;
        }
        mains = first_aside;
        for (size_t i = 0; i < n; ++i) {
            Step& s = steps[order[i]];
            for (u32 k = 0; k < s.deps; ++k) {
                s.want[k] = steps[s.dep[k]].jobs;
                if (turn[s.dep[k]] >= turn[order[i]]) throw std::runtime_error("a step is ordered before one it waits for");
                s.dep[k] = to[s.dep[k]];
            }
            out[i] = s;
        }
    }
    void close() {
        std::vector<Step> sorted(steps.size());
        put(sorted.data());
        steps = std::move(sorted);
    }
    void clear() {
        steps.clear();
        rank.clear();
        off.clear();
        after.clear();
        guard = aside = false;
    }

private:
    struct Line {
        std::vector<int> ranked;
        std::vector<char> parted;
        std::vector<u32> order, to, turn;
        u32 first_aside = 0;
    } lines[6];
    size_t next_line = 0;
};
#endif

}
