#pragma once
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>
#include "paced_read.hpp"

namespace forge {

template <class Memory> struct PackFile {
    static constexpr size_t PART = 32 << 20;
    static constexpr int AHEAD = 4;
    void (*fail)(const char*, int);
    std::unique_ptr<const PacedFile> file;
    std::vector<char> host[AHEAD];
    std::future<size_t> next[AHEAD];
    size_t left = 0, at = 0, turn = 0;
    int now = 0;
    double reading = 0, writing = 0;

    PackFile(const std::string& path, void (*fail_)(const char*, int)) : fail(fail_) {
        try {
            file = std::make_unique<const PacedFile>(path);
        } catch (const std::runtime_error&) {
            fail(("no file " + path).c_str(), 2);
        }
        for (int i = 0; i < AHEAD; ++i) fetch(i, i);
    }
    PackFile(const PackFile&) = delete;
    ~PackFile() {
        for (int i = 0; i < AHEAD; ++i)
            if (next[i].valid()) next[i].wait();
    }
    static double clock() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void fetch(int i, size_t which) {
        next[i] = std::async(std::launch::async, [this, i, which] {
            host[i].resize(PART);
            try {
                return file->read_some(which * PART, host[i].data(), PART);
            } catch (const std::runtime_error&) {
                fail("the weight file cannot be read", 2);
            }
            return size_t(0);
        });
    }
    bool more() {
        if (left) return true;
        if (turn) fetch(now, turn - 1 + AHEAD);
        now = (int) (turn++ % AHEAD);
        const double from = clock();
        left = next[now].get();
        reading += clock() - from;
        at = 0;
        return left;
    }
    template <class T> T* load(Memory& m, size_t n) {
        T* p = m.template get<T>(n);
        for (size_t done = 0, bytes = n * sizeof(T); done < bytes;) {
            if (!more()) fail("the weight file is short", 2);
            const size_t part = std::min(left, bytes - done);
            const double from = clock();
            m.put((char*) p + done, host[now].data() + at, part);
            writing += clock() - from;
            done += part;
            at += part;
            left -= part;
        }
        return p;
    }
};

inline std::vector<char> whole_file(const std::string& path, bool in_turn = false) {
    int file = -1;
    if (_sopen_s(&file, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) throw std::runtime_error("cannot open " + path);
    const int64_t size = _filelengthi64(file);
    std::vector<char> all((size_t) std::max<int64_t>(size, 0));
    size_t have = 0;
    for (int got; have < all.size() && (got = in_turn ? paced_read(file, all.data() + have, all.size() - have, 8 << 20) : _read(file, all.data() + have, (unsigned) std::min<size_t>(all.size() - have, 8 << 20))) > 0;) have += (size_t) got;
    _close(file);
    if (size < 0 || have < all.size()) throw std::runtime_error("cannot read " + path);
    return all;
}

}
