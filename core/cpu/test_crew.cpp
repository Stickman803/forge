#include "crew.hpp"

#include <cstdio>
#include <mutex>
#include <set>
#include <string>

using namespace forge::cpu;

static int bad = 0;
static void expect(const std::string& name, bool ok, const std::string& more = "") {
    bad += !ok;
    std::printf("%s %-64s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
}

static uint64_t affinity() {
    const DWORD_PTR was = SetThreadAffinityMask(GetCurrentThread(), 1);
    if (was) SetThreadAffinityMask(GetCurrentThread(), was);
    return was;
}

static void caller() {
    const uint64_t before = affinity();
    const int rank = GetThreadPriority(GetCurrentThread());
    {
        Crew crew(4);
        std::atomic<int> done{0};
        crew.run(64, [&](int, int) { done.fetch_add(1); });
        expect("the crew did its work", done.load() == 64);
        expect("the caller still runs where it did", affinity() == before, std::to_string(std::popcount(affinity())) + " of " + std::to_string(std::popcount(before)) + " processors");
        expect("the caller keeps its own priority", GetThreadPriority(GetCurrentThread()) == rank, std::to_string(GetThreadPriority(GetCurrentThread())));
    }
    expect("and so once the crew is gone", affinity() == before && GetThreadPriority(GetCurrentThread()) == rank);
    SetThreadAffinityMask(GetCurrentThread(), before);
    SetThreadPriority(GetCurrentThread(), rank);
}

static void workers(const Topology& here, int most) {
    const auto core = [&](uint64_t mask) {
        for (uint32_t i = 0; i < here.total_slots; ++i)
            if (here.slots[i].mask == mask) return int(here.slots[i].core_index);
        return -1;
    };
    std::mutex door;
    std::set<int> who, cores;
    Crew crew(most);
    for (int round = 0; round < 200 && int(who.size()) < crew.size() - 1; ++round)
        crew.run(crew.size() * 4, [&](int w, int) {
            if (w) {
                const int c = core(affinity());
                std::lock_guard<std::mutex> hold(door);
                who.insert(w);
                cores.insert(c);
            }
            Sleep(1);
        });
    expect("workers of a crew of " + std::to_string(most) + " have a core each", crew.size() == most && int(who.size()) == most - 1 && cores.size() == who.size() && !cores.count(-1),
           std::to_string(who.size()) + " workers on " + std::to_string(cores.size()) + " cores");
}

static void seats() {
    Topology t{};
    const auto put = [&](int core, bool p, int smt) {
        CoreSlot& s = t.slots[t.total_slots];
        s.mask = 1ull << t.total_slots++;
        s.core_index = uint8_t(core);
        s.is_p_core = p;
        s.smt_index = uint8_t(smt);
    };
    for (int c = 0; c < 8; ++c)
        for (int smt = 0; smt < 2; ++smt) put(c, true, smt);
    for (int c = 8; c < 20; ++c) put(c, false, 0);
    t.p_cores = 8;
    t.p_logical = 16;
    t.e_cores = t.e_logical = 12;
    for (const int most : {1, 8, 9, 12, 16, 20, 24, 28, 40}) {
        const std::vector<uint64_t> got = Crew::seats(t, most);
        const int want = std::min(most, 28);
        std::set<uint64_t> masks(got.begin(), got.end());
        std::set<int> cores;
        int fast = 0;
        for (const uint64_t m : got) {
            const CoreSlot& s = t.slots[std::countr_zero(m)];
            cores.insert(s.core_index);
            fast += s.is_p_core && !s.smt_index;
        }
        expect("8 fast and 12 small cores, " + std::to_string(most) + " asked", int(got.size()) == want && int(masks.size()) == want && int(cores.size()) == std::min(want, 20) && fast == std::min(want, 8),
               std::to_string(got.size()) + " seats on " + std::to_string(cores.size()) + " cores, " + std::to_string(fast) + " fast");
    }
    expect("a machine that tells nothing seats one", Crew::seats(Topology{}, 6) == std::vector<uint64_t>{0});
}

static void left(const Topology& here) {
    if (here.p_cores < 2) return;
    uint64_t first = 0;
    int core = 256;
    for (uint32_t i = 0; i < here.total_slots; ++i)
        if (here.slots[i].is_p_core) core = std::min<int>(core, here.slots[i].core_index);
    for (uint32_t i = 0; i < here.total_slots; ++i)
        if (here.slots[i].core_index == core) first |= here.slots[i].mask;
    const std::vector<uint64_t> got = Crew::seats(here, int(here.p_cores) - 1, 1);
    uint64_t pool = 0;
    for (const uint64_t m : got) pool |= m;
    const uint64_t beside = beside_the_pool(here, 1);
    expect("a fast core left alone has no pool thread", got.size() == here.p_cores - 1 && !(pool & first), std::to_string(got.size()) + " seats");
    expect("nor the thread beside the pool, which shares no processor with it", !(beside & first) && !(beside & pool), std::to_string(std::popcount(beside)) + " processors");
    HeteroSpinPool lanes;
    const bool up = lanes.init(PoolProfile::HybridPhys, 200, 100, false, true, 64, 1);
    uint64_t all = 0;
    for (uint32_t i = 0; i < lanes.worker_count(); ++i) all |= lanes.seat(i);
    expect("the reading pool leaves it alone too", up && lanes.worker_count() == here.p_cores + here.e_cores - 1 && !(all & first), std::to_string(lanes.worker_count()) + " threads");
}

int main() {
    Topology here{};
    detect_topology(here);
    caller();
    for (const int most : {4, 8, 12, 16, 20})
        if (uint32_t(most) <= here.p_cores + here.e_cores) workers(here, most);
    seats();
    left(here);
    std::printf(bad ? "CREW FAILED\n" : "CREW OK\n");
    return bad ? 1 : 0;
}
