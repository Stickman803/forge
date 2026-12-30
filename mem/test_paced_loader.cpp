#include "paced_loader.hpp"
#ifdef _WIN32
#include "scatter_read.hpp"
#include <psapi.h>
#include <share.h>
#include <fcntl.h>
#endif

#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <random>

namespace fs = std::filesystem;
using namespace forge;
using Clock = std::chrono::steady_clock;

#if defined(_WIN32) && defined(PACED_MODULE)
extern "C" __declspec(dllexport) int module_inflight() { return PacedPool::shared().inflight(); }
extern "C" __declspec(dllexport) void* module_hold() { return new PacedPool::Turn(PacedPool::shared().enter(Priority::Bulk)); }
extern "C" __declspec(dllexport) void module_drop(void* turn) { delete static_cast<PacedPool::Turn*>(turn); }
extern "C" __declspec(dllexport) void module_early(const char* path) {
    EarlyPrefetcher early({{path, Priority::Small}, {path, Priority::Bulk}}, EarlyConfig{});
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
}
#else

static int checks = 0, failures = 0;
static void check(bool ok, const char* what, int line) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check(bool(x), #x, __LINE__)

static double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static void nap(double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }
static bool soon(const std::function<bool()>& done, double ms = 10000) {
    const auto from = Clock::now();
    while (!done())
        if (since(from) > ms) return false;
        else nap(.2);
    return true;
}
static void put_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

static uint64_t word_at(uint64_t i) {
    uint64_t z = i * 0x9e3779b97f4a7c15ull + 0x632be59bd9b4e019ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static bool right(uint64_t at, const char* got, size_t bytes) {
    for (size_t i = 0; i < bytes;) {
        const uint64_t w = word_at((at + i) / 8);
        const size_t skip = size_t((at + i) % 8), n = std::min(8 - skip, bytes - i);
        if (std::memcmp(reinterpret_cast<const char*>(&w) + skip, got + i, n)) return false;
        i += n;
    }
    return true;
}
static void make(const fs::path& at, uint64_t bytes) {
    std::ofstream f(at, std::ios::binary);
    std::vector<uint64_t> part(size_t(1) << 17);
    for (uint64_t done = 0; done < bytes;) {
        for (size_t i = 0; i < part.size(); ++i) part[i] = word_at(done / 8 + i);
        const uint64_t n = std::min<uint64_t>(bytes - done, part.size() * 8);
        f.write(reinterpret_cast<const char*>(part.data()), std::streamsize(n));
        done += n;
    }
    if (!f.good()) throw std::runtime_error("cannot write " + at.string());
}
static void forget(const fs::path& at) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(at.c_str(), GENERIC_READ | GENERIC_WRITE, 7, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        FlushFileBuffers(h);
        CloseHandle(h);
    }
    const HANDLE n = CreateFileW(at.c_str(), GENERIC_READ, 7, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    if (n != INVALID_HANDLE_VALUE) CloseHandle(n);
#elif defined(POSIX_FADV_DONTNEED)
    const int f = ::open(at.c_str(), O_RDONLY);
    ::fsync(f);
    ::posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED);
    ::close(f);
#else
    (void) at;
#endif
}

static void settings() {
    PaceConfig c = PaceConfig::from_env();
    CHECK(c.on && c.chunk_bytes == 1 << 20 && c.max_inflight == 3);
    put_env("FORGE_PACE_CHUNK_KB", "512");
    put_env("FORGE_PACE_DEPTH", "2");
    put_env("FORGE_PACED_READS", "0");
    c = PaceConfig::from_env();
    CHECK(!c.on && c.chunk_bytes == 512 << 10 && c.max_inflight == 2);
    put_env("FORGE_PACE_CHUNK_KB", "0");
    put_env("FORGE_PACE_DEPTH", "-4");
    put_env("FORGE_PACED_READS", "yes");
    c = PaceConfig::from_env();
    CHECK(c.on && c.chunk_bytes == 64 << 10 && c.max_inflight == 1);
    put_env("FORGE_PACE_CHUNK_KB", "99999999");
    put_env("FORGE_PACE_DEPTH", "3x");
    c = PaceConfig::from_env();
    CHECK(c.chunk_bytes == PacedPool::UNPACED_BYTES && c.max_inflight == 3);
    for (const char* n : {"FORGE_PACE_CHUNK_KB", "FORGE_PACE_DEPTH", "FORGE_PACED_READS"}) put_env(n, "");
    put_env("FORGE_EARLY_READS", "0");
    put_env("FORGE_EARLY_MB", "7");
    const EarlyConfig e = EarlyConfig::from_env();
    CHECK(!e.on && e.most_bytes == 7 << 20);
    put_env("FORGE_EARLY_READS", "");
    put_env("FORGE_EARLY_MB", "");
    for (const PaceConfig bad : {PaceConfig{true, 0, 3}, PaceConfig{true, 1 << 20, 0}, PaceConfig{true, size_t(1) << 30, 3}}) {
        bool refused = false;
        try {
            PacedPool pool(bad);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        CHECK(refused);
    }
}

static void order() {
    const PacedPool pool(PaceConfig{});
    std::vector<PacedPool::Turn> held;
    for (int i = 0; i < 3; ++i) held.push_back(pool.try_enter(Priority::Bulk));
    CHECK(held[0] && held[1] && held[2] && !pool.try_enter(Priority::Small));
    std::vector<int> came;
    std::mutex door;
    std::vector<std::thread> t;
    const auto ask = [&](Priority lane, int who) {
        const int before = pool.waiting(lane);
        t.emplace_back([&, lane, who] {
            const PacedPool::Turn turn = pool.enter(lane);
            const std::lock_guard<std::mutex> hold(door);
            came.push_back(who);
        });
        CHECK(soon([&] { return pool.waiting(lane) == before + 1; }));
    };
    for (int i = 0; i < 4; ++i) ask(Priority::Ahead, 200 + i);
    for (int i = 0; i < 6; ++i) ask(Priority::Bulk, 100 + i);
    for (int i = 0; i < 5; ++i) ask(Priority::Small, i);
    CHECK(pool.inflight() == 3 && came.empty());
    held.erase(held.begin());
    for (std::thread& x : t) x.join();
    const std::vector<int> wanted{0, 1, 2, 3, 4, 100, 101, 102, 103, 104, 105, 200, 201, 202, 203};
    CHECK(came == wanted);
    CHECK(pool.inflight() == 2 && pool.peak_inflight() == 3);
    held.clear();
    CHECK(pool.inflight() == 0);
    PacedPool::Turn a = pool.enter(Priority::Small), b = std::move(a);
    CHECK(!a && b && pool.inflight() == 1);
    b = pool.enter(Priority::Bulk);
    CHECK(b && pool.inflight() == 1);
    b.done();
    b.done();
    CHECK(!b && pool.inflight() == 0);
}

static void preempts() {
    const PacedPool pool(PaceConfig{});
    std::atomic<bool> on{true};
    std::vector<std::thread> t;
    for (int i = 0; i < 12; ++i)
        t.emplace_back([&] {
            while (on) {
                const PacedPool::Turn turn = pool.enter(Priority::Bulk);
                nap(1);
            }
        });
    CHECK(soon([&] { return pool.waiting(Priority::Bulk) >= 6; }));
    uint64_t worst = 0;
    for (int i = 0; i < 200; ++i) {
        std::atomic<bool> in{false};
        std::thread small([&] {
            const PacedPool::Turn turn = pool.enter(Priority::Small);
            in = true;
        });
        CHECK(soon([&] { return in || pool.waiting(Priority::Small) == 1; }));
        const uint64_t before = pool.granted(Priority::Bulk);
        const bool waiting = pool.waiting(Priority::Small) == 1;
        small.join();
        if (waiting) worst = std::max(worst, pool.granted(Priority::Bulk) - before);
    }
    on = false;
    for (std::thread& x : t) x.join();
    std::printf("  while a small read waited or ran, at most %llu of 12 queued bulk reads were let in\n", (unsigned long long) worst);
    CHECK(worst <= 6);
    CHECK(pool.peak_inflight() == 3 && pool.inflight() == 0);
}

static void stress() {
    for (const int depth : {1, 3, 5}) {
        const PacedPool pool(PaceConfig{true, 1 << 20, depth});
        std::atomic<int> inside{0}, most{0}, refused{0};
        std::atomic<long> took{0};
        std::vector<std::thread> t;
        int owners[4] = {};
        for (int i = 0; i < 32; ++i)
            t.emplace_back([&, i] {
                std::minstd_rand dice(unsigned(i + 1));
                for (int n = 0; n < 4000; ++n) {
                    const PacedPool::Turn turn = pool.enter(Priority(dice() % 3), &owners[i % 4]);
                    if (!turn) {
                        ++refused;
                        continue;
                    }
                    ++took;
                    const int now = ++inside;
                    for (int m = most; now > m && !most.compare_exchange_weak(m, now);) {}
                    if (dice() % 64 == 0) std::this_thread::yield();
                    --inside;
                }
            });
        std::thread killer([&] {
            for (int n = 0; n < 500; ++n) {
                pool.cancel(&owners[n % 4]);
                std::this_thread::yield();
            }
        });
        for (std::thread& x : t) x.join();
        killer.join();
        CHECK(took + refused == 32 * 4000);
        CHECK(most <= depth && pool.peak_inflight() <= depth && pool.inflight() == 0);
        CHECK(pool.granted(Priority::Small) + pool.granted(Priority::Bulk) + pool.granted(Priority::Ahead) == uint64_t(took));
        CHECK(!pool.waiting(Priority::Small) && !pool.waiting(Priority::Bulk) && !pool.waiting(Priority::Ahead));
    }
}

static void cancels() {
    const PacedPool pool(PaceConfig{});
    std::vector<PacedPool::Turn> held;
    for (int i = 0; i < 3; ++i) held.push_back(pool.enter(Priority::Bulk));
    int me = 0, other = 0;
    std::atomic<int> refused{0}, let{0};
    std::vector<std::thread> t;
    for (int i = 0; i < 9; ++i)
        t.emplace_back([&, i] { ++(pool.enter(Priority(i % 3), i < 6 ? &me : &other) ? let : refused); });
    CHECK(soon([&] { return pool.waiting(Priority::Small) + pool.waiting(Priority::Bulk) + pool.waiting(Priority::Ahead) == 9; }));
    pool.cancel(&me);
    CHECK(soon([&] { return refused == 6; }));
    CHECK(let == 0 && pool.inflight() == 3);
    held.clear();
    for (std::thread& x : t) x.join();
    CHECK(let == 3 && refused == 6 && pool.inflight() == 0);
    const std::atomic<bool> stop{true};
    CHECK(!pool.enter(Priority::Small, &me, &stop) && pool.inflight() == 0);
}

static void bypass(const fs::path& big) {
    put_env("FORGE_PACED_READS", "0");
    const PacedPool pool;
    put_env("FORGE_PACED_READS", "");
    CHECK(!pool.paced() && pool.chunk_bytes() == PacedPool::UNPACED_BYTES);
    std::vector<PacedPool::Turn> many;
    for (int i = 0; i < 20; ++i) many.push_back(pool.enter(Priority::Bulk));
    CHECK(std::all_of(many.begin(), many.end(), [](const PacedPool::Turn& x) { return bool(x); }) && pool.inflight() == 0);
    const std::vector<char> all = paced_file(big, Priority::Bulk, 4, pool);
    CHECK(all.size() == fs::file_size(big) && right(0, all.data(), all.size()));
    CHECK(pool.granted(Priority::Bulk) == 0);
}

static void exact(const fs::path& big, const fs::path& odd) {
    const uint64_t size = fs::file_size(big);
    for (int pass = 0; pass < 2; ++pass) {
        if (!pass) forget(big);
        const PacedPool pool(PaceConfig{});
        const std::vector<char> all = paced_file(big, Priority::Bulk, 6, pool);
        CHECK(all.size() == size && right(0, all.data(), all.size()));
        CHECK(pool.peak_inflight() <= 3 && pool.inflight() == 0);
    }
    {
        forget(big);
        const PacedPool pool(PaceConfig{});
        const PacedFile file(big);
        std::atomic<int> wrong{0};
        std::vector<std::thread> t;
        for (int i = 0; i < 12; ++i)
            t.emplace_back([&, i] {
                std::mt19937_64 dice{unsigned(i)};
                std::vector<char> to(size_t(5) << 20);
                for (int n = 0; n < 40; ++n) {
                    const uint64_t at = dice() % size;
                    const size_t bytes = size_t(dice() % to.size()), have = size_t(std::min<uint64_t>(bytes, size - at));
                    if (file.read_some(at, to.data(), bytes, Priority(n % 3), pool) != have || !right(at, to.data(), have)) ++wrong;
                }
            });
        for (std::thread& x : t) x.join();
        CHECK(!wrong && pool.peak_inflight() <= 3 && pool.inflight() == 0);
    }
    const uint64_t last = fs::file_size(odd);
    const PacedFile file(odd);
    std::vector<char> to(size_t(last) + 100);
    CHECK(file.size() == last && file.read_some(0, to.data(), to.size()) == last && right(0, to.data(), size_t(last)));
    CHECK(file.read_some(last - 1, to.data(), 50) == 1 && right(last - 1, to.data(), 1));
    CHECK(!file.read_some(last, to.data(), 50) && !file.read_some(UINT64_MAX - 5, to.data(), 50) && !file.read_some(0, to.data(), 0));
    int thrown = 0;
    for (const std::function<void()>& bad : {std::function<void()>([&] { file.read(last - 1, to.data(), 2); }), std::function<void()>([&] { PacedFile none(big.string() + ".none"); }), std::function<void()>([&] { (void) paced_file(big.string() + ".none"); })}) {
        try {
            bad();
        } catch (const std::runtime_error&) {
            ++thrown;
        }
    }
    CHECK(thrown == 3 && PacedPool::shared().inflight() == 0);
    std::vector<char> middle(size_t(3) << 20);
    paced_range(file, 12345, middle.data(), middle.size());
    CHECK(right(12345, middle.data(), middle.size()));
    bool past = false;
    try {
        paced_range(file, last - 5, middle.data(), middle.size());
    } catch (const std::runtime_error&) {
        past = true;
    }
    CHECK(past && PacedPool::shared().inflight() == 0);
}

static void seams(const fs::path& odd) {
    const size_t size = size_t(fs::file_size(odd));
    const PacedPool pool(PaceConfig{true, 256 << 10, 2});
    std::vector<char> a(size), b(size), c(size);
#ifdef _WIN32
    int fd = -1;
    _sopen_s(&fd, odd.string().c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0);
#else
    const int fd = ::open(odd.c_str(), O_RDONLY);
#endif
    size_t have = 0;
    int most = 0;
    for (int got; (got = paced_fd_read(fd, a.data() + have, size - have, Priority::Bulk, pool)) > 0; have += size_t(got)) most = std::max(most, got);
#ifdef _WIN32
    _close(fd);
#else
    ::close(fd);
#endif
    CHECK(have == size && right(0, a.data(), size) && most == 256 << 10);
    std::FILE* f = std::fopen(odd.string().c_str(), "rb");
    CHECK(paced_fread(b.data(), size, f, Priority::Small, pool) == size && right(0, b.data(), size));
    CHECK(paced_fread(b.data(), 1, f, Priority::Small, pool) == 0);
    std::fclose(f);
    std::ifstream s(odd, std::ios::binary);
    CHECK(in_turns(size, [&](size_t at, size_t n) { return size_t(s.read(c.data() + at, std::streamsize(n)).gcount()); }, Priority::Bulk, pool) == size && right(0, c.data(), size));
    CHECK(pool.inflight() == 0 && pool.granted(Priority::Small) >= size / (256 << 10));
#ifdef _WIN32
    ScatterRead reads(odd.string(), 3);
    std::vector<uint64_t> none, few{3, 1, 2}, many;
    for (uint64_t i = 0; i < 1000; ++i) many.push_back(i * 7 % (size / 4096));
    const uint64_t before = pool.granted(Priority::Small);
    for (auto* pages : {&none, &few, &many}) paced_bring(reads, *pages, Priority::Small, pool);
    CHECK(pool.granted(Priority::Small) - before == 1 + (1000 + 63) / 64 && pool.inflight() == 0);
#endif
}

static void from_memory(const fs::path& big) {
    const uint64_t size = fs::file_size(big), chunks = size >> 20;
    const PacedPool pool(PaceConfig{});
    const auto keep = [&] {
        for (int tries = 0; tries < 8; ++tries) {
            (void) paced_file(big, Priority::Bulk, 3, pool);
            const auto from = Clock::now();
            (void) paced_file(big, Priority::Bulk, 3, pool);
            if (double(size) / 1e6 / since(from) > 2.2) return true;
        }
        return false;
    };
    int warm = 0;
    bool kept = true;
    for (int tries = 0; tries < 8 && kept && warm * 10 < int(chunks) * 8; ++tries) {
        kept = keep();
        warm = 0;
        for (uint64_t i = 0; i < chunks; ++i) warm += PacedFile(big).cached(i << 20, 1 << 20);
    }
    forget(big);
    int cold = 0;
    for (uint64_t i = 0; i < chunks; i += 3) cold += PacedFile(big).cached(i << 20, 1 << 20);
    std::printf("  of %llu chunks in memory %d were seen to be, of %llu that were not %d were taken for it\n", (unsigned long long) chunks, warm, (unsigned long long) (chunks + 2) / 3, cold);
    CHECK(!kept || warm * 10 >= int(chunks) * 8);
#ifdef _WIN32
    CHECK(cold * 20 <= int(chunks) / 3);
#endif
    bool passed = false;
    for (int tries = 0; tries < 20 && kept && !passed; ++tries) {
        kept = keep();
        std::vector<PacedPool::Turn> held;
        for (int i = 0; i < 3; ++i) held.push_back(pool.enter(Priority::Bulk));
        std::vector<char> to(size_t(4) << 20);
        std::atomic<bool> done{false};
        std::thread reader([&] {
            PacedFile(big).read(uint64_t(tries) << 22, to.data(), to.size(), Priority::Bulk, pool);
            done = true;
        });
        passed = soon([&] { return done.load(); }, 300);
        held.clear();
        reader.join();
        CHECK(right(uint64_t(tries) << 22, to.data(), to.size()));
    }
    if (!kept) std::printf("  NOT TESTED: the PC has no memory left to keep %llu MB of a file\n", (unsigned long long) (size >> 20));
    CHECK(!kept || passed);
}

#ifdef _WIN32
static uint64_t resident() {
    PROCESS_MEMORY_COUNTERS now{};
    K32GetProcessMemoryInfo(GetCurrentProcess(), &now, sizeof now);
    return now.WorkingSetSize;
}
#endif

static void early(const fs::path& big, const std::vector<fs::path>& small) {
    const uint64_t size = fs::file_size(big);
    std::vector<EarlyRange> all{{big, Priority::Bulk}};
    uint64_t light = 0;
    for (const fs::path& p : small) {
        forget(p);
        all.push_back({p, Priority::Small});
        light += fs::file_size(p);
    }
    all.push_back({big.string() + ".none", Priority::Small});
    forget(big);
    {
        const PacedPool pool(PaceConfig{});
        std::vector<PacedPool::Turn> held;
        for (int i = 0; i < 2; ++i) held.push_back(pool.enter(Priority::Bulk));
#ifdef _WIN32
        const uint64_t before = resident();
#endif
        const EarlyPrefetcher ahead(all, EarlyConfig{}, pool);
        CHECK(ahead.wait_small());
        const uint64_t bulk = ahead.warmed(Priority::Bulk);
        CHECK(ahead.warmed(Priority::Small) == light);
        CHECK(bulk < size / 2);
        held.clear();
        CHECK(ahead.wait_all() && ahead.warmed(Priority::Bulk) == size);
        CHECK(pool.peak_inflight() <= 3 && pool.inflight() == 0 && pool.granted(Priority::Bulk) == 2);
        int warm = 0;
        for (int tries = 0; tries < 8 && warm * 10 < int(small.size()) * 8; ++tries) {
            const EarlyPrefetcher again(std::vector<EarlyRange>(all.begin() + 1, all.end()), EarlyConfig{}, pool);
            CHECK(again.wait_all());
            warm = 0;
            for (const fs::path& p : small) warm += PacedFile(p).cached(0, size_t(fs::file_size(p)));
        }
        CHECK(warm * 10 >= int(small.size()) * 8);
#ifdef _WIN32
        CHECK(resident() > before + size / 2);
        int stayed = 0;
        for (uint64_t i = 0; i < size >> 20; ++i) stayed += PacedFile(big).cached(i << 20, 1 << 20);
        std::printf("  of %llu chunks read early %d were still in memory\n", (unsigned long long) (size >> 20), stayed);
        CHECK(stayed * 10 >= int(size >> 20) * 8);
#endif
        const std::vector<char> back = paced_file(big, Priority::Bulk, 3, pool);
        CHECK(right(0, back.data(), back.size()));
    }
    {
        forget(big);
        const PacedPool pool(PaceConfig{});
        const EarlyPrefetcher ahead({{big, Priority::Bulk, 5 << 20, 9 << 20}, {big, Priority::Bulk, size - 100}, {big, Priority::Bulk, size + 9, 5}}, EarlyConfig{}, pool);
        CHECK(ahead.wait_all() && ahead.warmed(Priority::Bulk) == (9 << 20) + 100);
        const EarlyPrefetcher bounded({{big}}, EarlyConfig{true, 3, (5 << 20) + 77}, pool);
        CHECK(bounded.wait_all() && bounded.warmed(Priority::Bulk) == (5 << 20) + 77);
        const EarlyPrefetcher shared_room({{big, Priority::Bulk}, {small.back(), Priority::Small}}, EarlyConfig{true, 3, 1 << 20}, pool);
        CHECK(shared_room.wait_all() && shared_room.warmed(Priority::Small) == fs::file_size(small.back()) && shared_room.warmed(Priority::Bulk) == (1 << 20) - fs::file_size(small.back()));
        const EarlyPrefetcher off({{big}}, EarlyConfig{false}, pool), none({}, EarlyConfig{}, pool), lost({{big.string() + ".none"}}, EarlyConfig{}, pool);
        CHECK(off.wait_all() && off.wait_small() && none.wait_all() && lost.wait_all() && !off.warmed(Priority::Bulk) && !lost.warmed(Priority::Bulk));
    }
    double worst = 0;
    int cut = 0;
    for (int n = 0; n < 60; ++n) {
        if (n % 10 == 0) forget(big);
        const PacedPool pool(PaceConfig{});
        std::vector<PacedPool::Turn> held;
        for (int i = 0; i < (n % 3 == 0 ? 3 : 0); ++i) held.push_back(pool.enter(Priority::Bulk));
        std::optional<EarlyPrefetcher> ahead;
        ahead.emplace(all, EarlyConfig{}, pool);
        nap(n % 7);
        cut += ahead->warmed(Priority::Bulk) < size;
        const auto from = Clock::now();
        ahead.reset();
        worst = std::max(worst, since(from));
        const auto then = Clock::now();
        held.clear();
        CHECK(soon([&] { return pool.inflight() == 0 && !pool.waiting(Priority::Small) && !pool.waiting(Priority::Ahead); }));
        CHECK(since(then) < 2000);
    }
    std::printf("  thrown away %d times, %d of them mid-read: at most %.2f ms\n", 60, cut, worst);
    CHECK(worst < 50 && cut >= 5);
}

static void modules([[maybe_unused]] const fs::path& big, [[maybe_unused]] const fs::path& beside) {
#ifdef _WIN32
    const fs::path at = beside / "test_paced_module.dll";
    HMODULE m = LoadLibraryW(at.c_str());
    CHECK(m);
    if (!m) return;
    const auto count = reinterpret_cast<int (*)()>(reinterpret_cast<void*>(GetProcAddress(m, "module_inflight")));
    const auto hold = reinterpret_cast<void* (*)()>(reinterpret_cast<void*>(GetProcAddress(m, "module_hold")));
    const auto drop = reinterpret_cast<void (*)(void*)>(reinterpret_cast<void*>(GetProcAddress(m, "module_drop")));
    const PacedPool& pool = PacedPool::shared();
    CHECK(pool.inflight() == 0 && count() == 0);
    {
        const PacedPool::Turn mine = pool.enter(Priority::Small);
        void* theirs[2] = {hold(), hold()};
        CHECK(pool.inflight() == 3 && count() == 3 && !pool.try_enter(Priority::Small));
        std::atomic<bool> in{false};
        std::thread waits([&] {
            const PacedPool::Turn turn = pool.enter(Priority::Small);
            in = true;
        });
        CHECK(soon([&] { return pool.waiting(Priority::Small) == 1; }) && !in);
        drop(theirs[0]);
        waits.join();
        drop(theirs[1]);
        CHECK(in && pool.inflight() == 1);
    }
    FreeLibrary(m);
    for (int i = 0; i < 20; ++i) {
        if (i % 5 == 0) forget(big);
        m = LoadLibraryW(at.c_str());
        reinterpret_cast<void (*)(const char*)>(reinterpret_cast<void*>(GetProcAddress(m, "module_early")))(big.string().c_str());
        FreeLibrary(m);
    }
    CHECK(soon([&] { return pool.inflight() == 0; }));
    CHECK(soon([&] { return !GetModuleHandleW(L"test_paced_module.dll"); }));
    { const PacedPool::Turn still = pool.enter(Priority::Bulk); CHECK(still && pool.peak_inflight() <= 3); }
#endif
}

struct Bystander {
    std::vector<double> waits;
    std::atomic<bool> on{true};
    std::thread t;

    explicit Bystander(const fs::path& at) {
        t = std::thread([this, at] {
#ifdef _WIN32
            const HANDLE f = CreateFileW(at.c_str(), GENERIC_READ, 7, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            void* const to = VirtualAlloc(nullptr, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            const uint64_t blocks = std::max<uint64_t>(fs::file_size(at) >> 16, 1);
            for (uint64_t n = 7919; on; n += 7919) {
                const uint64_t from = n % blocks << 16;
                OVERLAPPED o{};
                o.Offset = DWORD(from);
                o.OffsetHigh = DWORD(from >> 32);
                DWORD got = 0;
                const auto s = Clock::now();
                const bool ok = ReadFile(f, to, 65536, &got, &o);
                const double ms = since(s);
                if (ok) waits.push_back(ms);
                if (ms < 10) nap(10 - ms);
            }
            VirtualFree(to, 0, MEM_RELEASE);
            CloseHandle(f);
#else
            std::vector<char> to(65536);
            const int f = ::open(at.c_str(), O_RDONLY);
            const uint64_t blocks = std::max<uint64_t>(fs::file_size(at) >> 16, 1);
            for (uint64_t n = 7919; on; n += 7919) {
                const auto s = Clock::now();
                const bool ok = ::pread(f, to.data(), to.size(), off_t(n % blocks << 16)) > 0;
                const double ms = since(s);
                if (ok) waits.push_back(ms);
                if (ms < 10) nap(10 - ms);
            }
            ::close(f);
#endif
        });
    }
    std::vector<double>& end() {
        on = false;
        if (t.joinable()) t.join();
        std::sort(waits.begin(), waits.end());
        if (waits.empty()) waits.push_back(0);
        return waits;
    }
    double part(double p) { return waits[std::min(waits.size() - 1, size_t(double(waits.size()) * p))]; }
    ~Bystander() { end(); }
};

static double load(const fs::path& big, uint64_t bytes, const PacedPool& pool) {
    forget(big);
    const PacedFile file(big);
    const uint64_t size = std::min(file.size(), bytes), step = pool.chunk_bytes();
    std::atomic<uint64_t> next{0};
    std::vector<std::thread> t;
    const auto from = Clock::now();
    for (int i = 0; i < 8; ++i)
        t.emplace_back([&] {
            std::vector<char> to(static_cast<size_t>(step));
            for (uint64_t at; (at = next.fetch_add(step)) < size;) file.read_some(at, to.data(), size_t(std::min(step, size - at)), Priority::Bulk, pool);
        });
    for (std::thread& x : t) x.join();
    return since(from) / 1000;
}

static void bystander(const fs::path& big, const fs::path& other) {
    bool calm = false;
    for (int tries = 0; tries < 4 && !calm; ++tries) {
        double p99[2];
        for (const bool paced : {false, true}) {
            const PacedPool pool(PaceConfig{paced});
            forget(other);
            Bystander him(other);
            const double s = load(big, UINT64_MAX, pool);
            him.end();
            p99[paced] = him.part(.99);
            std::printf("  %s: %.2f GB/s, a 64 KB read beside it: median %.1f, 99 of 100 under %.1f, worst %.1f ms of %zu\n", paced ? "paced  " : "unpaced", double(fs::file_size(big)) / 1e9 / s, him.part(.5), p99[1 - !paced], him.waits.back(), him.waits.size());
        }
        calm = p99[1] <= std::max(p99[0], 20.);
    }
    CHECK(calm);
}

static int bench(const fs::path& big, const fs::path& other, int rounds, uint64_t bytes) {
    std::vector<double> all[3];
    double gb[3] = {}, s[3] = {};
    for (int r = 0; r < rounds; ++r)
        for (const int way : {0, 1, 2}) {
            Bystander him(other);
            if (!way) nap(3000);
            else {
                const double took = load(big, bytes, PacedPool(PaceConfig{way == 2}));
                gb[way] += double(std::min<uint64_t>(bytes, fs::file_size(big))) / 1e9;
                s[way] += took;
            }
            him.end();
            all[way].insert(all[way].end(), him.waits.begin(), him.waits.end());
            const char* const names[] = {"nothing loading", "unpaced", "paced"};
            std::printf("round %d, %s: %.2f GB/s, median %.2f, p99 %.1f, worst %.1f ms of %zu\n", r + 1, names[way], way ? gb[way] / s[way] : 0., him.part(.5), him.part(.99), him.waits.back(), him.waits.size());
            std::fflush(stdout);
        }
    for (const int way : {0, 1, 2}) {
        std::sort(all[way].begin(), all[way].end());
        const auto at = [&](double p) { return all[way][std::min(all[way].size() - 1, size_t(double(all[way].size()) * p))]; };
        const char* const names[] = {"nothing loading", "unpaced", "paced"};
        std::printf("ALL %s: %.2f GB/s, 64 KB bystander median %.2f, p90 %.1f, p99 %.1f, worst %.1f ms of %zu\n", names[way], way ? gb[way] / s[way] : 0., at(.5), at(.9), at(.99), all[way].back(), all[way].size());
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::string(argv[1]) == "--bench") return bench(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 3, argc > 5 ? std::strtoull(argv[5], nullptr, 10) << 20 : UINT64_MAX);
    const fs::path room = fs::temp_directory_path() / ("forge_test_paced_" + std::to_string(Clock::now().time_since_epoch().count()));
    fs::create_directories(room);
    try {
        const fs::path big = room / "big.bin", odd = room / "odd.bin", other = room / "other.bin";
        make(big, uint64_t(384) << 20);
        make(odd, (7 << 20) + 4099);
        make(other, uint64_t(64) << 20);
        std::vector<fs::path> small;
        for (int i = 0; i < 40; ++i) {
            small.push_back(room / ("small" + std::to_string(i) + ".bin"));
            make(small.back(), uint64_t(1 + i * 9001));
        }
        const auto run = [](const char* name, const std::function<void()>& test) {
            const int had = checks, bad = failures;
            const auto from = Clock::now();
            test();
            std::printf("%s %s: %d checks, %.1f s\n", failures == bad ? "OK    " : "FAILED", name, checks - had, since(from) / 1000);
            std::fflush(stdout);
        };
        run("settings", settings);
        run("small before bulk before ahead, first come first served", order);
        run("small reads go ahead of a bulk flood", preempts);
        run("never more than the depth, 32 threads and cancels", stress);
        run("cancelled waiters leave, the others stay", cancels);
        run("FORGE_PACED_READS=0", [&] { bypass(big); });
        run("every byte right", [&] { exact(big, odd); });
        run("descriptor, FILE, stream and scattered reads", [&] { seams(odd); });
        run("reads from memory do not queue", [&] { from_memory(big); });
        run("early reads", [&] { early(big, small); });
        run("one gate for the program and its DLLs", [&] { modules(big, fs::absolute(argv[0]).parent_path()); });
        run("a 64 KB read beside the load", [&] { bystander(big, other); });
    } catch (const std::exception& e) {
        ++failures;
        std::printf("FAILED: %s\n", e.what());
    }
    std::error_code left;
    fs::remove_all(room, left);
    std::printf("TEST paced loader: %d checks, %d failed%s\n", checks, failures, failures ? "" : " OK");
    return failures ? 1 : 0;
}
#endif
