#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "mmap_table.hpp"
#include "placement.hpp"

#include <psapi.h>

#include <cstdio>
#include <fstream>

using namespace forge;

static int bad = 0;
static void expect(const std::string& name, bool ok, const std::string& more = "") {
    bad += !ok;
    std::printf("%s %-64s %s\n", ok ? "ok  " : "FAIL", name.c_str(), more.c_str());
}

static std::filesystem::path made(const char* name, size_t bytes) {
    const auto path = std::filesystem::temp_directory_path() / (std::string(name) + std::to_string(GetCurrentProcessId()));
    std::ofstream(path, std::ios::binary) << std::string(bytes, 'x');
    return path;
}

static void ranges() {
    const auto path = made("forge_edges_table_", 65536);
    {
        MmapTable t({path, 8192, 8, 4096});
        const uint64_t size = 8 * 4096, top = ~uint64_t(0);
        expect("a range inside the table is asked for", t.prefetch_bytes(0, size) && t.prefetch_bytes(size - 1, 1));
        expect("a range past its end is refused", !t.prefetch_bytes(1, size) && !t.prefetch_bytes(size + 1, 0));
        expect("a range whose end wraps round is refused", !t.prefetch_bytes(top - 4095, 8192) && !t.prefetch_bytes(8192, top - 4095));
    }
    std::filesystem::remove(path);
}

static void shortfall() {
    constexpr int N = 256;
    constexpr size_t BYTES = 65536;
    const std::array<std::filesystem::path, 2> files{made("forge_edges_a_", N * BYTES), made("forge_edges_b_", N * BYTES)};
    alignas(4096) static uint8_t scratch[BYTES + 4096];
    PlacementConfig c;
    c.layers = 1;
    c.experts = N;
    c.plane_bytes = {BYTES, BYTES};
    c.files = files;
    for (int k = 0; k < N; ++k) c.hottest_first.push_back(k);
    c.ram_reserve = 0;
    c.scratch = {scratch};
    const HANDLE job = CreateJobObjectW(nullptr, nullptr);
    const auto cap = [&](size_t bytes) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
        limit.BasicLimitInformation.LimitFlags = bytes ? JOB_OBJECT_LIMIT_PROCESS_MEMORY : 0;
        limit.ProcessMemoryLimit = bytes;
        return SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof limit) != 0;
    };
    PROCESS_MEMORY_COUNTERS now{};
    GetProcessMemoryInfo(GetCurrentProcess(), &now, sizeof now);
    const bool held = AssignProcessToJobObject(job, GetCurrentProcess()) && cap(now.PagefileUsage + N * BYTES * 3 / 2);
    expect("the test can cap its own memory", held);
    try {
        ExpertPlacement placed(c);
        const size_t a = placed.ram(0).size() / BYTES, b = placed.ram(1).size() / BYTES;
        expect("the second kind of slot fell short", b > 0 && b < size_t(N), std::to_string(b) + " of " + std::to_string(N));
        expect("no first half is held without its second", a == b && placed.in_ram() == int(b), std::to_string(a) + " against " + std::to_string(b));
    } catch (const std::exception& e) {
        expect("a placement short of memory still stands", false, e.what());
    }
    cap(0);
    CloseHandle(job);
    for (const auto& f : files) std::filesystem::remove(f);
}

int main() {
    ranges();
    shortfall();
    std::printf(bad ? "EDGES FAILED\n" : "EDGES OK\n");
    return bad ? 1 : 0;
}
