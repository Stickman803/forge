#pragma once
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace forge::shelf {

using Bytes = std::unique_ptr<uint8_t[]>;

inline Bytes room(size_t bytes) {
    constexpr uint64_t SPARE = 4ull << 30;
    MEMORYSTATUSEX now{};
    now.dwLength = sizeof now;
    if (GlobalMemoryStatusEx(&now) && now.ullAvailPhys < bytes + SPARE) throw std::runtime_error("no spare memory for another chat");
    return std::make_unique_for_overwrite<uint8_t[]>(bytes);
}

template <class Work> void spread(int count, Work&& work, int hands = 6) {
    std::atomic<int> next{0};
    const auto run = [&] {
        for (int i; (i = next.fetch_add(1)) < count;) work(i);
    };
    std::vector<std::future<void>> others;
    for (int i = 1; i < std::min(hands, count); ++i) others.push_back(std::async(std::launch::async, run));
    std::exception_ptr wrong;
    try {
        run();
    } catch (...) {
        wrong = std::current_exception();
        next = count;
    }
    for (auto& t : others) {
        try {
            t.get();
        } catch (...) {
            wrong = std::current_exception();
            next = count;
        }
    }
    if (wrong) std::rethrow_exception(wrong);
}

struct Piece {
    void* card;
    uint8_t* host;
    size_t bytes;
    int side = 0, home = 0;
};

struct Column {
    uint8_t* at;
    size_t stride;
    bool card = false;
};

template <int BLOCKS> struct CellsOf {
    static constexpr int SLAB = BLOCKS;
    std::vector<Bytes> slabs;

    static size_t slab_bytes(const std::vector<Column>& columns) {
        size_t all = 0;
        for (const Column& c : columns) all += c.stride * SLAB;
        return all;
    }
    static uint64_t layout(const std::vector<Column>& columns, const std::string& weights) {
        uint64_t all = SLAB;
        for (const Column& c : columns) all = (all ^ (c.stride * 2 + c.card)) * 0x100000001B3ull;
        for (const char c : weights) all = (all ^ (uint8_t) c) * 0x100000001B3ull;
        return all;
    }
    static int slabs_for(int blocks) { return (blocks + SLAB - 1) / SLAB; }
    void grow(const std::vector<Column>& columns, int blocks) {
        while ((int) slabs.size() < slabs_for(blocks)) slabs.push_back(room(slab_bytes(columns)));
    }
    std::vector<Piece> pieces(const std::vector<Column>& columns, int first, int end, bool card) const {
        std::vector<Piece> all;
        size_t start = 0;
        int home = 0;
        for (const Column& c : columns) {
            for (int b = first, to; c.card == card && b < end; b = to) {
                to = std::min(end, (b / SLAB + 1) * SLAB);
                all.push_back({c.at + (size_t) b * c.stride, slabs.at((size_t) (b / SLAB)).get() + start + (size_t) (b % SLAB) * c.stride, (size_t) (to - b) * c.stride, 0, home});
            }
            start += c.stride * SLAB;
            ++home;
        }
        return all;
    }
    void trade(const std::vector<Column>& columns, int first, int end, bool in) const {
        const std::vector<Piece> all = pieces(columns, first, end, false);
        spread((int) all.size(), [&](int i) {
            const Piece& p = all[(size_t) i];
            if (in) std::memcpy(p.card, p.host, p.bytes);
            else std::memcpy(p.host, p.card, p.bytes);
        });
    }
};

using Cells = CellsOf<256>;

struct Sheet {
    int f = -1;
    std::string name;
    Sheet(const std::string& path, bool out, bool fresh = false) : name(path) {
        const int how = out ? _O_WRONLY | _O_CREAT | (fresh ? _O_TRUNC : 0) : _O_RDONLY;
        if (_sopen_s(&f, path.c_str(), how | _O_BINARY, _SH_DENYNO, _S_IREAD | _S_IWRITE)) throw std::runtime_error("cannot open " + path);
    }
    Sheet(const Sheet&) = delete;
    ~Sheet() {
        if (f >= 0) _close(f);
    }
    void at(uint64_t place) const {
        if (_lseeki64(f, (int64_t) place, SEEK_SET) < 0) throw std::runtime_error("cannot move in " + name);
    }
    void put(const void* from, size_t bytes) const {
        for (size_t done = 0; done < bytes;) {
            const int n = _write(f, (const char*) from + done, (unsigned) std::min<size_t>(bytes - done, 16u << 20));
            if (n <= 0) throw std::runtime_error("cannot write " + name);
            done += (size_t) n;
        }
    }
    void get(void* to, size_t bytes) const {
        for (size_t done = 0; done < bytes;) {
            const int n = _read(f, (char*) to + done, (unsigned) std::min<size_t>(bytes - done, 16u << 20));
            if (n <= 0) throw std::runtime_error(name + " is short");
            done += (size_t) n;
        }
    }
};

inline void settle(const std::string& path) {
    const HANDLE f = CreateFileA(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
    const bool flushed = FlushFileBuffers(f) != 0;
    CloseHandle(f);
    if (!flushed) throw std::runtime_error("cannot flush " + path);
}

inline bool holds(const std::string& path, uint64_t bytes) {
    std::error_code bad;
    const uint64_t size = std::filesystem::file_size(path, bad);
    return !bad && size >= bytes;
}

inline void read_wide(const std::string& path, uint64_t from, uint8_t* to, size_t bytes) {
    constexpr size_t PART = 8u << 20;
    spread((int) ((bytes + PART - 1) / PART), [&](int i) {
        const size_t at = (size_t) i * PART;
        const Sheet s(path, false);
        s.at(from + at);
        s.get(to + at, std::min(PART, bytes - at));
    });
}

struct Head {
    uint64_t magic = 0, words = 0, bytes = 0, extra = 0, turn = 0;
    static constexpr uint64_t POINT = 0x32544E494F504651ull, RINGS = 0x3253474E49524651ull;
};

inline void rename_over(const std::string& from, const std::string& to) {
    if (!MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) throw std::runtime_error("cannot name " + to);
}

inline void write_whole(const std::string& name, const Head& head, const int32_t* words, const uint8_t* bytes) {
    {
        const Sheet to(name + ".new", true, true);
        to.put(&head, sizeof head);
        if (head.words) to.put(words, head.words * 4);
        to.put(bytes, head.bytes);
    }
    rename_over(name + ".new", name);
}

inline Head read_head(const std::string& name, std::vector<int32_t>& words) {
    Head head;
    const Sheet from(name, false);
    from.get(&head, sizeof head);
    if (head.words > 1u << 22) throw std::runtime_error(name + " is not a saved chat");
    words.resize((size_t) head.words);
    from.get(words.data(), words.size() * 4);
    return head;
}

inline Bytes read_body(const std::string& name, const Head& head) {
    Bytes to = room(head.bytes);
    read_wide(name, sizeof head + head.words * 4, to.get(), head.bytes);
    return to;
}

class Sealer {
  public:
    using Clock = std::chrono::steady_clock;
    struct Job {
        std::string path;
        std::vector<std::string> files;
        std::vector<uint8_t> words;
    };

    explicit Sealer(void (*flush)(const std::string&) = settle) : flush_(flush), hand_([this] { run(); }) {}
    Sealer(const Sealer&) = delete;
    ~Sealer() {
        {
            const std::lock_guard<std::mutex> hold(door_);
            leaving_ = true;
        }
        bell_.notify_all();
        hand_.join();
    }

    void add(Job job) {
        {
            const std::lock_guard<std::mutex> hold(door_);
            std::erase_if(jobs_, [&](const Job& j) { return j.path == job.path; });
            jobs_.push_back(std::move(job));
        }
        bell_.notify_all();
    }
    void forget(const std::string& path) {
        const std::lock_guard<std::mutex> hold(door_);
        std::erase_if(jobs_, [&](const Job& j) { return j.path == path; });
        if (now_ == path) now_.clear();
    }
    void pour(const std::string& file) {
        {
            const std::lock_guard<std::mutex> hold(door_);
            jobs_.push_back({{}, {file}, {}});
        }
        bell_.notify_all();
    }
    bool still(Clock::time_point until) {
        std::unique_lock<std::mutex> hold(door_);
        return bell_.wait_until(hold, until, [this] { return jobs_.empty() && !busy_; });
    }
    std::vector<std::string> stop(Clock::time_point until) {
        still(until);
        const std::lock_guard<std::mutex> hold(door_);
        std::vector<std::string> left;
        if (!now_.empty()) left.push_back(now_);
        for (const Job& j : jobs_)
            if (!j.path.empty()) left.push_back(j.path);
        jobs_.clear();
        now_.clear();
        return left;
    }

  private:
    void (*flush_)(const std::string&);
    std::mutex door_;
    std::condition_variable bell_;
    std::deque<Job> jobs_;
    std::string now_;
    bool busy_ = false, leaving_ = false;
    std::thread hand_;

    bool wanted() {
        const std::lock_guard<std::mutex> hold(door_);
        return !now_.empty();
    }

    void run() {
        std::unique_lock<std::mutex> hold(door_);
        for (;;) {
            bell_.wait(hold, [this] { return leaving_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            const Job job = std::move(jobs_.front());
            jobs_.pop_front();
            now_ = job.path;
            busy_ = true;
            hold.unlock();
            const std::string fresh = job.path + ".new";
            std::string wrong;
            try {
                for (const std::string& f : job.files)
                    if (job.path.empty() || wanted()) flush_(f);
                if (wanted()) {
                    const Sheet out(fresh, true, true);
                    out.put(job.words.data(), job.words.size());
                }
                if (wanted()) flush_(fresh);
            } catch (const std::exception& e) {
                wrong = e.what();
            }
            hold.lock();
            const bool stands = !now_.empty();
            if (stands && wrong.empty()) {
                try {
                    rename_over(fresh, job.path + ".ids");
                } catch (const std::exception& e) {
                    wrong = e.what();
                }
            }
            if (!job.path.empty() && (!stands || !wrong.empty())) DeleteFileA(fresh.c_str());
            if (stands && !wrong.empty()) std::fprintf(stderr, "forge chat not sealed: %s\n", wrong.c_str());
            now_.clear();
            busy_ = false;
            bell_.notify_all();
        }
    }
};

template <class Copy, class Wait> void ferry(uint8_t* desk, size_t size, const std::vector<Piece>& all, bool in, Copy&& copy, Wait&& wait) {
    for (size_t first = 0; first < all.size();) {
        std::vector<size_t> at;
        size_t used = 0, last = first;
        for (; last < all.size() && used + all[last].bytes <= size; ++last) {
            at.push_back(used);
            used += (all[last].bytes + 63) / 64 * 64;
        }
        if (last == first) throw std::logic_error("a piece is larger than the desk");
        const auto pack = [&] {
            spread((int) at.size(), [&](int i) {
                const Piece& p = all[first + (size_t) i];
                if (in) std::memcpy(desk + at[(size_t) i], p.host, p.bytes);
                else std::memcpy(p.host, desk + at[(size_t) i], p.bytes);
            });
        };
        if (in) pack();
        for (size_t i = first, to; i < last; i = to) {
            const Piece& p = all[i];
            size_t bytes = p.bytes;
            for (to = i + 1; to < last && all[to].side == p.side && all[to].home == p.home && (uint8_t*) all[to].card == (uint8_t*) p.card + bytes && at[to - first] == at[i - first] + bytes; ++to) bytes += all[to].bytes;
            copy(p, desk + at[i - first], bytes);
        }
        wait();
        if (!in) pack();
        first = last;
    }
}

}
