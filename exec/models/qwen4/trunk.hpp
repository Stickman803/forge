#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include "experts.hpp"

namespace forge::qwen4 {

struct TrunkFiles {
    struct Place {
        uint64_t at, bytes;
        int kind;
    };
    std::string dir;
    std::map<std::string, Place> places;
    int pool = -1;

    explicit TrunkFiles(const std::string& folder) : dir(folder) {
        std::ifstream list(dir + "pack-gptq/index.txt");
        if (!list || _sopen_s(&pool, (dir + "pack-gptq/dense.bin").c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) throw std::runtime_error("no trunk files in " + dir);
        std::string line;
        while (std::getline(list, line)) {
            char name[128] = {};
            int card, kind;
            unsigned long long at, bytes;
            if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%127s %d %d %llu %llu", name, &card, &kind, &at, &bytes) != 5 || !bytes) continue;
            places[name] = {at, bytes, kind};
        }
    }
    TrunkFiles(const TrunkFiles&) = delete;
    ~TrunkFiles() { _close(pool); }

    std::vector<char> plain(const std::string& name, size_t bytes) {
        const auto it = places.find(name);
        if (it == places.end() || it->second.bytes != bytes) throw std::runtime_error("the trunk files have no such tensor: " + name);
        std::vector<char> b(bytes);
        size_t have = 0;
        if (_lseeki64(pool, (int64_t) it->second.at, SEEK_SET) >= 0)
            for (int got; have < bytes && (got = _read(pool, b.data() + have, (unsigned) std::min<size_t>(bytes - have, 8 << 20))) > 0;) have += (size_t) got;
        if (have < bytes) throw std::runtime_error("the trunk file is short");
        return b;
    }

    std::vector<char> blocks(const std::string& name, size_t bytes, const char* ending = ".k5") const {
        auto b = whole_file(dir + "k5f/" + name + ending);
        if (b.size() != bytes) throw std::runtime_error("wrong size: " + name);
        return b;
    }

    std::vector<char> bytes_of_16(const std::string& name, size_t values) {
        constexpr int RUN = 32, ROOM = 34;
        const auto from = plain(name, values * 2);
        std::vector<char> to(values / RUN * ROOM);
        for (size_t r = 0; r < values / RUN; ++r) {
            float x[RUN], most = 0;
            for (int i = 0; i < RUN; ++i) {
                uint16_t h;
                std::memcpy(&h, from.data() + (r * RUN + i) * 2, 2);
                const uint32_t bits = (uint32_t) h << 16;
                std::memcpy(&x[i], &bits, 4);
                most = std::max(most, std::fabs(x[i]));
            }
            const _Float16 scale = (_Float16) (most / 127.f);
            const float s = (float) scale;
            std::memcpy(to.data() + r * ROOM, &scale, 2);
            for (int i = 0; i < RUN; ++i) to[r * ROOM + 2 + i] = (char) (int8_t) std::clamp(s > 0 ? std::lrint(x[i] / s) : 0l, -127l, 127l);
        }
        return to;
    }
};

inline std::vector<char> cut_out(const std::vector<char>& from, size_t row_bytes, int first, int run, int step, int runs) {
    std::vector<char> to((size_t) run * runs * row_bytes);
    for (int i = 0; i < runs; ++i) std::memcpy(to.data() + (size_t) i * run * row_bytes, from.data() + (size_t) (first + i * step) * row_bytes, run * row_bytes);
    return to;
}

}
