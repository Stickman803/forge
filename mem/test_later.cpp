#ifndef FORGE_HOST_ONLY
#define FORGE_HOST_ONLY 1
#endif
#include "placement.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <psapi.h>

using namespace forge;

static uint8_t mark(int key, int plane, size_t at) { return uint8_t(key * 31 + plane * 17 + int(at / 512) * 7 + key / 256); }

static void most_memory(size_t more) {
    static const HANDLE job = [] {
        const HANDLE j = CreateJobObjectW(nullptr, nullptr);
        if (!j || !AssignProcessToJobObject(j, GetCurrentProcess())) std::abort();
        return j;
    }();
    PROCESS_MEMORY_COUNTERS_EX now{};
    now.cb = sizeof now;
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&now), sizeof now);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    if (more) {
        limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        limit.ProcessMemoryLimit = now.PrivateUsage + more;
    }
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof limit)) std::abort();
}

static bool made = false;

enum Copy { NONE, SAME, OLDER, GONE };

static int run(bool later, bool broken, bool tight = false, Copy copy = NONE) {
    constexpr int LAYERS = 8, EXPERTS = 256, N = LAYERS * EXPERTS, READERS = 4;
    const std::array<size_t, 2> bytes{61440, 40960};
    const auto dir = std::filesystem::temp_directory_path();
    const std::array<std::filesystem::path, 2> files{dir / "forge_later_a.bin", dir / "forge_later_b.bin"};
    for (int p = 0; p < 2; ++p) {
        std::error_code none;
        const uintmax_t whole = uintmax_t(N) * bytes[size_t(p)], have = std::filesystem::file_size(files[size_t(p)], none);
        if (broken && !none && have >= whole - 40 * bytes[size_t(p)]) {
            std::filesystem::resize_file(files[size_t(p)], whole - 40 * bytes[size_t(p)]);
            continue;
        }
        if (made && !broken && !none && have == whole) continue;
        std::ofstream f(files[size_t(p)], std::ios::binary);
        std::vector<char> one(bytes[size_t(p)]);
        for (int k = 0; k < (broken ? N - 40 : N); ++k) {
            for (size_t i = 0; i < one.size(); ++i) one[i] = char(mark(k, p, i));
            f.write(one.data(), std::streamsize(one.size()));
        }
    }
    made = true;
    const auto there = dir / "forge_later_copy";
    const std::array<std::filesystem::path, 2> twins{there / "a.bin", there / "b.bin"};
    if (copy == SAME || copy == OLDER) {
        std::filesystem::create_directories(there);
        for (size_t p = 0; p < 2; ++p) {
            std::filesystem::copy_file(files[p], twins[p], std::filesystem::copy_options::overwrite_existing);
            std::filesystem::last_write_time(twins[p], std::filesystem::last_write_time(files[p]) - std::chrono::seconds(copy == OLDER ? 60 : 0));
        }
    }
    const std::vector<int> own{300, 200};
    std::vector<std::array<std::vector<uint8_t>, 2>> pools(2);
    for (size_t c = 0; c < 2; ++c)
        for (size_t p = 0; p < 2; ++p) pools[c][p].resize(size_t(own[c]) * bytes[p]);
    struct Free { void operator()(void* p) const { VirtualFree(p, 0, MEM_RELEASE); } };
    const size_t each = ExpertPlacement::scratch_bytes(bytes[0]) + ExpertPlacement::PAGE;
    std::shared_ptr<void> room(VirtualAlloc(nullptr, each * (READERS + 2), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE), Free{});
    PlacementConfig c;
    c.layers = LAYERS;
    c.experts = EXPERTS;
    c.plane_bytes = bytes;
    c.files = files;
    for (int k = 0; k < N; ++k) c.hottest_first.push_back(k);
    std::shuffle(c.hottest_first.begin(), c.hottest_first.end(), std::mt19937(3));
    if (broken) std::sort(c.hottest_first.begin(), c.hottest_first.end());
    c.card_slots = own;
    c.ram_reserve = 0;
    c.ram_later = later;
    c.scratch_owner = room;
    for (int r = 0; r < READERS; ++r) c.scratch.push_back(static_cast<uint8_t*>(room.get()) + each * size_t(r));
    if (copy != NONE) c.copies = {twins};
    for (int r = READERS; r < READERS + 2 && copy != NONE; ++r) c.copy_scratch.push_back(static_cast<uint8_t*>(room.get()) + each * size_t(r));
    std::atomic<int> seeded{0};
    c.seed = [&](int card, int slot, int plane, const uint8_t* from) {
        std::memcpy(pools[size_t(card - 1)][size_t(plane)].data() + size_t(slot) * bytes[size_t(plane)], from, bytes[size_t(plane)]);
        ++seeded;
    };
    c.dress = [&](uint8_t* const planes[2]) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        for (size_t p = 0; p < 2; ++p)
            for (size_t i = 0; i < bytes[p]; ++i) planes[p][i] ^= 0x5a;
    };
    room.reset();
    int bad = 0;
    bool threw = false, early = false;
    int held = 0, from_copies = 0;
    if (tight) most_memory(size_t(1548) * 61440 + (size_t(45) << 20));
    try {
        ExpertPlacement placed(std::move(c));
        if (tight) most_memory(0);
        held = placed.in_ram();
        early = !placed.settled();
        if (seeded != 1000) ++bad;
        std::atomic<int> wrong{0}, thrown{0};
        std::vector<std::thread> askers;
        for (int t = 0; t < 6; ++t)
            askers.emplace_back([&, t] {
                std::mt19937 rng(unsigned(t) + 11);
                try {
                    for (int i = 0; i < 3000; ++i) {
                        const int k = int(rng() % N);
                        const ExpertHome h = placed.home(k);
                        if (h.card == SSD && tight) continue;
                        for (int p = 0; p < 2; ++p) {
                            const uint8_t* at = h.card > RAM ? pools[size_t(h.card - 1)][size_t(p)].data() + size_t(h.slot) * bytes[size_t(p)] : h.ram[p];
                            if (!at) { ++wrong; continue; }
                            const uint8_t mask = h.card > RAM ? 0 : 0x5a;
                            for (size_t b = 0; b < bytes[size_t(p)]; b += 509) wrong += uint8_t(at[b] ^ mask) != mark(k, p, b);
                        }
                    }
                } catch (const std::exception&) {
                    ++thrown;
                }
            });
        for (auto& t : askers) t.join();
        placed.settle();
        bad += wrong + thrown;
        if (copy == SAME ? placed.from_copies() < 1 : placed.from_copies() != 0) ++bad;
        from_copies = placed.from_copies();
    } catch (const std::exception& e) {
        threw = true;
    }
    if (tight) most_memory(0);
    if (threw != broken || (!broken && early != later) || (!broken && (tight ? held < 1 || held > 1500 : held != 1548))) ++bad;
    std::error_code gone;
    std::filesystem::remove_all(there, gone);
    std::printf("copy %d, %d read from it; ", copy, from_copies);
    std::printf("later %d, broken file %d, tight %d: %d in RAM, opened early %d, threw %d, bad %d\n", later, broken, tight, held, early, threw, bad);
    return bad;
}

int main() {
    int bad = 0;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (int round = 0; round < 5; ++round)
        for (bool later : {false, true}) bad += run(later, false);
    for (int round = 0; round < 5; ++round) bad += run(round % 2 == 0, false, true);
    for (int round = 0; round < 3; ++round)
        for (Copy copy : {SAME, OLDER, GONE}) bad += run(round != 1, false, false, copy);
    for (int round = 0; round < 5; ++round)
        for (bool later : {false, true}) bad += run(later, true);
    for (const char* name : {"forge_later_a.bin", "forge_later_b.bin"}) std::filesystem::remove(std::filesystem::temp_directory_path() / name);
    std::printf(bad ? "FAILED\n" : "OK\n");
    return bad ? 1 : 0;
}
