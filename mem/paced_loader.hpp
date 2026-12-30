#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WINDOWS_
#include <windows.h>
#undef FAR
#undef NEAR
#undef far
#undef near
#undef IN
#undef OUT
#undef OPTIONAL
#endif
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace forge {

enum class Priority : uint8_t { Small, Bulk, Ahead };

struct PaceConfig {
    bool on = true;
    size_t chunk_bytes = size_t(1) << 20;
    int max_inflight = 3;

    static long long number(const char* name, long long fallback, long long low, long long high) {
        const char* v = std::getenv(name);
        if (!v || !*v) return fallback;
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        return end == v || *end ? fallback : std::clamp(n, low, high);
    }
    static PaceConfig from_env() {
        PaceConfig c;
        c.on = number("FORGE_PACED_READS", 1, 0, 1) != 0;
        c.chunk_bytes = size_t(number("FORGE_PACE_CHUNK_KB", 1024, 64, 32768)) << 10;
        c.max_inflight = int(number("FORGE_PACE_DEPTH", 3, 1, 64));
        return c;
    }
};

class PacedPool {
    struct Waiter {
        std::condition_variable told;
        Waiter* next = nullptr;
        const void* owner = nullptr;
        bool granted = false, refused = false;
    };
    struct Line {
        Waiter *first = nullptr, *last = nullptr;
    };
    struct Gate {
        explicit Gate(PaceConfig c) : config(c) {}
        const PaceConfig config;
        std::mutex door;
        Line lines[3];
        int inflight = 0, peak = 0;
        uint64_t granted[3] = {};
    };

  public:
    static constexpr size_t UNPACED_BYTES = size_t(32) << 20;

    class Turn {
      public:
        Turn() = default;
        Turn(Turn&& o) noexcept : gate_(std::exchange(o.gate_, nullptr)), held_(std::exchange(o.held_, false)) {}
        Turn& operator=(Turn&& o) noexcept {
            if (this != &o) {
                done();
                gate_ = std::exchange(o.gate_, nullptr);
                held_ = std::exchange(o.held_, false);
            }
            return *this;
        }
        ~Turn() { done(); }
        explicit operator bool() const { return held_; }
        void done() {
            held_ = false;
            if (Gate* g = std::exchange(gate_, nullptr)) release(*g);
        }

      private:
        friend class PacedPool;
        explicit Turn(Gate* g) : gate_(g), held_(true) {}
        Gate* gate_ = nullptr;
        bool held_ = false;
    };

    explicit PacedPool(PaceConfig c = PaceConfig::from_env()) : gate_(std::make_shared<Gate>(checked(c))) {}

    static const PacedPool& shared() {
        static const PacedPool pool{process_gate()};
        return pool;
    }

    Turn enter(Priority lane, const void* owner = nullptr, const std::atomic<bool>* stop = nullptr) const {
        Gate& g = *gate_;
        if (!g.config.on) return Turn(nullptr);
        std::unique_lock<std::mutex> hold(g.door);
        if (stop && stop->load()) return {};
        if (take(g, lane)) return Turn(&g);
        Waiter me;
        me.owner = owner;
        Line& line = g.lines[size_t(lane)];
        (line.last ? line.last->next : line.first) = &me;
        line.last = &me;
        me.told.wait(hold, [&] { return me.granted || me.refused; });
        return me.granted ? Turn(&g) : Turn();
    }

    Turn try_enter(Priority lane) const {
        Gate& g = *gate_;
        if (!g.config.on) return Turn(nullptr);
        const std::lock_guard<std::mutex> hold(g.door);
        return take(g, lane) ? Turn(&g) : Turn();
    }

    void cancel(const void* owner) const {
        Gate& g = *gate_;
        const std::lock_guard<std::mutex> hold(g.door);
        for (Line& line : g.lines) {
            Waiter* before = nullptr;
            for (Waiter* w = line.first; w;) {
                Waiter* const next = w->next;
                if (w->owner == owner) {
                    (before ? before->next : line.first) = next;
                    if (line.last == w) line.last = before;
                    w->refused = true;
                    w->told.notify_one();
                } else {
                    before = w;
                }
                w = next;
            }
        }
    }

    bool paced() const { return gate_->config.on; }
    size_t chunk_bytes() const { return gate_->config.on ? gate_->config.chunk_bytes : UNPACED_BYTES; }
    int max_inflight() const { return gate_->config.max_inflight; }
    int inflight() const { return look([](const Gate& g) { return g.inflight; }); }
    int peak_inflight() const { return look([](const Gate& g) { return g.peak; }); }
    uint64_t granted(Priority lane) const { return look([lane](const Gate& g) { return g.granted[size_t(lane)]; }); }
    int waiting(Priority lane) const {
        return look([lane](const Gate& g) {
            int n = 0;
            for (const Waiter* w = g.lines[size_t(lane)].first; w; w = w->next) ++n;
            return n;
        });
    }

  private:
    explicit PacedPool(std::shared_ptr<Gate> g) : gate_(std::move(g)) {}

    static PaceConfig checked(PaceConfig c) {
        if (c.max_inflight < 1 || !c.chunk_bytes || c.chunk_bytes > UNPACED_BYTES) throw std::invalid_argument("paced reads need at least one turn and a chunk of up to 32 MiB");
        return c;
    }
    template <class See> std::invoke_result_t<See, const Gate&> look(See see) const {
        const std::lock_guard<std::mutex> hold(gate_->door);
        return see(*gate_);
    }
    static bool take(Gate& g, Priority lane) {
        if (g.inflight >= g.config.max_inflight) return false;
        g.peak = std::max(g.peak, ++g.inflight);
        ++g.granted[size_t(lane)];
        return true;
    }
    static void release(Gate& g) {
        const std::lock_guard<std::mutex> hold(g.door);
        for (size_t lane = 0; lane < 3; ++lane) {
            Line& line = g.lines[lane];
            Waiter* const w = line.first;
            if (!w) continue;
            line.first = w->next;
            if (!line.first) line.last = nullptr;
            ++g.granted[lane];
            w->granted = true;
            w->told.notify_one();
            return;
        }
        --g.inflight;
    }
    static std::shared_ptr<Gate> process_gate() {
        Gate* const mine = new Gate(PaceConfig::from_env());
        Gate* agreed = mine;
#ifdef _WIN32
        const std::wstring name = L"Local\\forge-paced-1-" + std::to_wstring(sizeof(Gate)) + L"-" + std::to_wstring(GetCurrentProcessId());
        if (const HANDLE page = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, 4096, name.c_str())) {
            if (void* const at = MapViewOfFile(page, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, sizeof(void*))) {
                if (void* const first = InterlockedCompareExchangePointer(static_cast<void**>(at), mine, nullptr)) agreed = static_cast<Gate*>(first);
                UnmapViewOfFile(at);
            }
        }
        if (agreed != mine) delete mine;
#endif
        return {agreed, [](Gate*) {}};
    }

    std::shared_ptr<Gate> gate_;
};

class PacedFile {
  public:
    static constexpr size_t PAGE = 4096;

    explicit PacedFile(const std::filesystem::path& path) : path_(path) {
#ifdef _WIN32
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path.string() + " (error " + std::to_string(GetLastError()) + ")");
        LARGE_INTEGER n{};
        if (!GetFileSizeEx(file_, &n)) {
            const DWORD why = GetLastError();
            CloseHandle(file_);
            throw std::runtime_error("cannot size " + path.string() + " (error " + std::to_string(why) + ")");
        }
        size_ = uint64_t(n.QuadPart);
#else
        file_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat s {};
        if (file_ < 0) throw std::runtime_error("cannot open " + path.string());
        if (::fstat(file_, &s)) {
            ::close(file_);
            throw std::runtime_error("cannot size " + path.string());
        }
        size_ = uint64_t(s.st_size);
#endif
    }
    PacedFile(const PacedFile&) = delete;
    PacedFile& operator=(const PacedFile&) = delete;
    ~PacedFile() {
#ifdef _WIN32
        CloseHandle(file_);
#else
        ::close(file_);
#endif
    }

    uint64_t size() const { return size_; }

    class Hold {
      public:
        explicit Hold([[maybe_unused]] const PacedFile& file) {
#ifdef _WIN32
            if (const HANDLE section = file.size_ ? CreateFileMappingW(file.file_, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr) {
                view_ = static_cast<const char*>(MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0));
                CloseHandle(section);
            }
#endif
        }
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
        ~Hold() {
#ifdef _WIN32
            if (view_) UnmapViewOfFile(view_);
#endif
        }
        void keep(uint64_t at, size_t bytes) const {
            if (!view_ || !bytes) return;
            for (const volatile char *p = view_ + at / PAGE * PAGE, *end = view_ + at + bytes; p < end; p += PAGE) (void) *p;
        }

      private:
        const char* view_ = nullptr;
    };

    size_t read_some(uint64_t at, void* to, size_t bytes, Priority lane = Priority::Bulk, const PacedPool& pool = PacedPool::shared(), const void* owner = nullptr, const std::atomic<bool>* stop = nullptr) const {
        bytes = at < size_ ? size_t(std::min<uint64_t>(bytes, size_ - at)) : 0;
        size_t have = 0;
        while (have < bytes && !(stop && stop->load())) {
            const size_t part = std::min(pool.chunk_bytes(), bytes - have);
            PacedPool::Turn turn = pool.try_enter(lane);
            if (!turn && !cached(at + have, part)) {
                turn = pool.enter(lane, owner, stop);
                if (!turn) break;
            }
            const size_t got = pull(at + have, static_cast<char*>(to) + have, part);
            if (!got) break;
            have += got;
        }
        return have;
    }

    void read(uint64_t at, void* to, size_t bytes, Priority lane = Priority::Bulk, const PacedPool& pool = PacedPool::shared()) const {
        if (read_some(at, to, bytes, lane, pool) != bytes) throw std::runtime_error(path_.string() + " is short");
    }

    bool cached(uint64_t at, size_t bytes) const {
        if (!bytes || at >= size_) return false;
        if (cold_.load(std::memory_order_relaxed) > 0 && cold_.fetch_sub(1, std::memory_order_relaxed) > 0) return false;
        const uint64_t last = (std::min<uint64_t>(at + bytes, size_) - 1) / PAGE * PAGE;
        char page[PAGE];
        const auto from = std::chrono::steady_clock::now();
        const bool there = pull(last, page, size_t(std::min<uint64_t>(PAGE, size_ - last))) && std::chrono::steady_clock::now() - from < std::chrono::microseconds(FROM_MEMORY_US);
        if (!there) cold_.store(ASK_AGAIN_AFTER, std::memory_order_relaxed);
        return there;
    }

  private:
    static constexpr int FROM_MEMORY_US = 30, ASK_AGAIN_AFTER = 15;

    size_t pull(uint64_t at, void* to, size_t bytes) const {
#ifdef _WIN32
        struct Event {
            HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ~Event() {
                if (h) CloseHandle(h);
            }
        };
        thread_local const Event event;
        if (!event.h) throw std::runtime_error("no event to read with");
        OVERLAPPED o{};
        o.Offset = DWORD(at);
        o.OffsetHigh = DWORD(at >> 32);
        o.hEvent = event.h;
        DWORD got = 0;
        if ((ReadFile(file_, to, DWORD(bytes), nullptr, &o) || GetLastError() == ERROR_IO_PENDING) && GetOverlappedResult(file_, &o, &got, TRUE)) return got;
        const DWORD why = GetLastError();
        if (why == ERROR_HANDLE_EOF) return 0;
        throw std::runtime_error("cannot read " + path_.string() + " (error " + std::to_string(why) + ")");
#else
        for (;;) {
            const ssize_t got = ::pread(file_, to, bytes, off_t(at));
            if (got >= 0) return size_t(got);
            if (errno != EINTR) throw std::runtime_error("cannot read " + path_.string());
        }
#endif
    }

    std::filesystem::path path_;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int file_ = -1;
#endif
    uint64_t size_ = 0;
    mutable std::atomic<int> cold_{0};
};

inline void paced_range(const PacedFile& file, uint64_t at, void* to, size_t bytes, Priority lane = Priority::Bulk, int hands = 3, const PacedPool& pool = PacedPool::shared()) {
    const size_t step = pool.chunk_bytes(), parts = (bytes + step - 1) / step;
    std::atomic<size_t> next{0};
    std::mutex door;
    std::exception_ptr why;
    const auto walk = [&] {
        try {
            for (size_t i; (i = next.fetch_add(1)) < parts;) file.read(at + i * step, static_cast<char*>(to) + i * step, std::min(step, bytes - i * step), lane, pool);
        } catch (...) {
            const std::lock_guard<std::mutex> hold(door);
            why = std::current_exception();
            next = parts;
        }
    };
    std::vector<std::thread> others;
    for (size_t i = 1; i < std::min(size_t(std::max(hands, 1)), parts); ++i) {
        try {
            others.emplace_back(walk);
        } catch (const std::system_error&) {
            break;
        }
    }
    walk();
    for (std::thread& t : others) t.join();
    if (why) std::rethrow_exception(why);
}

inline std::vector<char> paced_file(const std::filesystem::path& path, Priority lane = Priority::Small, int hands = 3, const PacedPool& pool = PacedPool::shared()) {
    const PacedFile file(path);
    std::vector<char> all(size_t(file.size()));
    paced_range(file, 0, all.data(), all.size(), lane, hands, pool);
    return all;
}

template <class Take> size_t in_turns(size_t bytes, Take take, Priority lane = Priority::Bulk, const PacedPool& pool = PacedPool::shared()) {
    size_t have = 0;
    while (have < bytes) {
        const PacedPool::Turn turn = pool.enter(lane);
        const size_t got = take(have, std::min(pool.chunk_bytes(), bytes - have));
        if (!got) break;
        have += got;
    }
    return have;
}

inline int paced_fd_read(int file, void* to, size_t bytes, Priority lane = Priority::Bulk, const PacedPool& pool = PacedPool::shared()) {
    const PacedPool::Turn turn = pool.enter(lane);
    bytes = std::min(bytes, pool.chunk_bytes());
#ifdef _WIN32
    return _read(file, to, unsigned(bytes));
#else
    return int(::read(file, to, bytes));
#endif
}

inline size_t paced_fread(void* to, size_t bytes, std::FILE* file, Priority lane = Priority::Bulk, const PacedPool& pool = PacedPool::shared()) {
    return in_turns(bytes, [&](size_t at, size_t n) { return std::fread(static_cast<char*>(to) + at, 1, n, file); }, lane, pool);
}

template <class Reader> void paced_bring(Reader& reads, std::vector<uint64_t>& pages, Priority lane = Priority::Small, const PacedPool& pool = PacedPool::shared()) {
    const size_t most = std::max<size_t>(1, pool.chunk_bytes() / Reader::PAGE);
    if (!pool.paced() || pages.size() <= most) {
        const PacedPool::Turn turn = pages.empty() ? PacedPool::Turn() : pool.enter(lane);
        reads.bring(pages);
        return;
    }
    for (size_t at = 0; at < pages.size(); at += most) {
        std::vector<uint64_t> part(pages.begin() + std::ptrdiff_t(at), pages.begin() + std::ptrdiff_t(std::min(at + most, pages.size())));
        const PacedPool::Turn turn = pool.enter(lane);
        reads.bring(part);
    }
}

struct EarlyRange {
    std::filesystem::path path;
    Priority lane = Priority::Bulk;
    uint64_t from = 0, bytes = UINT64_MAX;
};

struct EarlyConfig {
    bool on = true;
    int hands = 3;
    uint64_t most_bytes = uint64_t(8) << 30;

    static EarlyConfig from_env() {
        EarlyConfig c;
        c.on = PaceConfig::number("FORGE_EARLY_READS", 1, 0, 1) != 0;
        c.most_bytes = uint64_t(PaceConfig::number("FORGE_EARLY_MB", 8192, 0, 1 << 20)) << 20;
        return c;
    }
};

class EarlyPrefetcher {
  public:
    explicit EarlyPrefetcher(std::vector<EarlyRange> ranges, EarlyConfig config = EarlyConfig::from_env(), const PacedPool& pool = PacedPool::shared()) : work_(std::make_shared<Work>(pool)) {
        Work& w = *work_;
        std::stable_partition(ranges.begin(), ranges.end(), [](const EarlyRange& r) { return r.lane == Priority::Small; });
        w.ranges = std::move(ranges);
        w.room = std::min(config.most_bytes, free_memory() / 2);
        w.light = size_t(std::count_if(w.ranges.begin(), w.ranges.end(), [](const EarlyRange& r) { return r.lane == Priority::Small; }));
        if (!config.on || w.ranges.empty()) {
            w.at = w.ranges.size();
            return;
        }
        for (int i = 0; i < std::max(config.hands, 1); ++i) {
            {
                const std::lock_guard<std::mutex> hold(w.door);
                ++w.hands;
            }
            try {
                std::thread([work = work_] { walk(*work); }).detach();
            } catch (const std::system_error&) {
                const std::lock_guard<std::mutex> hold(w.door);
                --w.hands;
                break;
            }
        }
    }
    EarlyPrefetcher(const EarlyPrefetcher&) = delete;
    EarlyPrefetcher& operator=(const EarlyPrefetcher&) = delete;
    ~EarlyPrefetcher() {
        cancel();
        try {
            std::thread([work = std::move(work_)] {}).detach();
        } catch (const std::system_error&) {
        }
    }

    void cancel() const {
        work_->stop = true;
        work_->pool.cancel(work_.get());
        const std::lock_guard<std::mutex> hold(work_->door);
        work_->moved.notify_all();
    }
    bool wait_small() const {
        return wait([](const Work& w) { return w.at >= w.light && !w.light_out; });
    }
    bool wait_all() const {
        return wait([](const Work&) { return false; });
    }
    uint64_t warmed(Priority lane) const { return work_->warmed[lane != Priority::Small]; }

  private:
    struct Work {
        explicit Work(const PacedPool& p) : pool(p) {}
        const PacedPool pool;
        std::vector<EarlyRange> ranges;
        size_t light = 0;
        std::mutex cursor;
        std::shared_ptr<const PacedFile> file;
        std::vector<std::shared_ptr<const PacedFile::Hold>> held;
        uint64_t offset = 0, end = 0, room = 0;
        std::mutex door;
        std::condition_variable moved;
        size_t at = 0;
        int light_out = 0, hands = 0;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> warmed[2] = {};
    };
    struct Part {
        std::shared_ptr<const PacedFile> file;
        std::shared_ptr<const PacedFile::Hold> hold;
        uint64_t at = 0;
        size_t bytes = 0;
        bool light = false;
    };

    template <class Enough> bool wait(Enough enough) const {
        Work& w = *work_;
        std::unique_lock<std::mutex> hold(w.door);
        w.moved.wait(hold, [&] { return enough(w) || !w.hands || w.stop; });
        return !w.stop;
    }

    static uint64_t free_memory() {
#ifdef _WIN32
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof m;
        return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
#elif defined(_SC_AVPHYS_PAGES)
        return uint64_t(sysconf(_SC_AVPHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
#else
        return UINT64_MAX;
#endif
    }

    static bool next(Work& w, Part& p) {
        const std::lock_guard<std::mutex> alone(w.cursor);
        while (!w.stop && w.at < w.ranges.size()) {
            const EarlyRange& r = w.ranges[w.at];
            const bool light = w.at < w.light;
            if (!w.file) {
                try {
                    w.file = std::make_shared<const PacedFile>(r.path);
                    w.offset = std::min(r.from, w.file->size());
                    w.end = w.offset + std::min(r.bytes, w.file->size() - w.offset);
                    w.held.push_back(std::make_shared<const PacedFile::Hold>(*w.file));
                } catch (const std::exception&) {
                    w.offset = w.end = 0;
                }
            }
            const uint64_t bytes = std::min({uint64_t(std::min(w.pool.chunk_bytes(), STEP)), w.end - w.offset, w.room});
            if (w.file && bytes) {
                p = {w.file, w.held.back(), w.offset, size_t(bytes), light};
                w.offset += bytes;
                w.room -= bytes;
                const std::lock_guard<std::mutex> hold(w.door);
                w.light_out += light;
                return true;
            }
            w.file.reset();
            const std::lock_guard<std::mutex> hold(w.door);
            ++w.at;
            w.moved.notify_all();
        }
        return false;
    }

    static void walk(Work& w) {
        std::vector<char> into;
        Part p;
        while (next(w, p)) {
            try {
                if (p.file->cached(p.at, p.bytes)) {
                    w.warmed[!p.light] += p.bytes;
                } else {
                    into.resize(std::max(into.size(), p.bytes));
                    w.warmed[!p.light] += p.file->read_some(p.at, into.data(), p.bytes, p.light ? Priority::Small : Priority::Ahead, w.pool, &w, &w.stop);
                }
                if (!w.stop) p.hold->keep(p.at, p.bytes);
            } catch (const std::exception&) {
            }
            p.file.reset();
            p.hold.reset();
            if (!p.light) continue;
            const std::lock_guard<std::mutex> hold(w.door);
            if (!--w.light_out) w.moved.notify_all();
        }
        const std::lock_guard<std::mutex> hold(w.door);
        --w.hands;
        w.moved.notify_all();
    }

    static constexpr size_t STEP = size_t(1) << 20;
    std::shared_ptr<Work> work_;
};

}
