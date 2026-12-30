#pragma once
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "../../pack_file.hpp"

namespace forge::qwen4 {

struct ExpertShare {
    int per[2] = {};
    std::vector<int32_t> slot[2];
};

inline ExpertShare share_experts(const std::string& dir, int all_layers, int layers, int experts, int first_card, double first_share) {
    const auto file = whole_file(dir + "expert-profile.bin");
    const uint16_t* rank = (const uint16_t*) (file.data() + 24);
    std::vector<std::vector<std::pair<int, double>>> by(layers);
    if (file.size() < 24 + (size_t) all_layers * experts * 4) throw std::runtime_error("the expert profile is short");
    for (int i = 0; i < all_layers * experts; ++i) {
        const int l = rank[2 * i];
        if (l < layers) by[l].push_back({rank[2 * i + 1], std::exp(-(double) by[l].size() / 60) + .02});
    }
    ExpertShare s;
    s.per[0] = first_card;
    s.per[1] = experts - first_card;
    int next[2] = {};
    for (auto& v : s.slot) v.assign((size_t) layers * experts, -1);
    for (int l = 0; l < layers; ++l) {
        if ((int) by[l].size() != experts) throw std::runtime_error("the expert profile does not name every expert once");
        double mine = 0, all = 0;
        int have[2] = {};
        for (const auto& [e, weight] : by[l]) {
            int card = mine <= first_share * all ? 0 : 1;
            if (have[card] == s.per[card]) card ^= 1;
            all += weight;
            if (!card) mine += weight;
            s.slot[card][(size_t) l * experts + e] = next[card]++;
            ++have[card];
        }
    }
    return s;
}

template <class Put> void read_experts_file(const std::string& dir, const ExpertShare& s, int layers, int experts, size_t up_bytes, size_t bytes, Put&& put) {
    std::ifstream list(dir + "native_experts.txt");
    if (!list) throw std::runtime_error("no file " + dir + "native_experts.txt");
    std::vector<uint64_t> at((size_t) layers * 3);
    std::string line, shard;
    int seen = 0;
    while (std::getline(list, line)) {
        int l, up, down;
        unsigned long long from, blob, a, b, c;
        char name[128] = {};
        if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%d %d %d %llu %llu %llu %llu %llu %127s", &l, &up, &down, &from, &blob, &a, &b, &c, name) != 9) continue;
        if (up != 23 || down != 12 || blob != bytes) throw std::runtime_error("these experts are not IQ4_XS and Q4_K");
        if (l >= layers) continue;
        at[l * 3] = a;
        at[l * 3 + 1] = b;
        at[l * 3 + 2] = c;
        shard = name;
        ++seen;
    }
    if (seen != layers) throw std::runtime_error("the expert list does not name every layer once");
    const size_t half = up_bytes / 2, part[3] = {half, half, bytes - up_bytes}, into[3] = {0, half, up_bytes};
    std::vector<char> raw[3], blobs[2];
    for (int k = 0; k < 3; ++k) raw[k].resize(part[k] * experts);
    for (int c = 0; c < 2; ++c) blobs[c].resize(bytes * s.per[c]);
    int file[3];
    bool fine[3];
    for (int& f : file)
        if (_sopen_s(&f, (dir + "../" + shard).c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) throw std::runtime_error("no file " + dir + "../" + shard);
    for (int l = 0; l < layers; ++l) {
        std::vector<std::thread> hands;
        for (int k = 0; k < 3; ++k)
            hands.emplace_back([&, k] {
                size_t have = 0;
                if (_lseeki64(file[k], (int64_t) at[l * 3 + k], SEEK_SET) >= 0)
                    for (int got; have < raw[k].size() && (got = _read(file[k], raw[k].data() + have, (unsigned) std::min<size_t>(raw[k].size() - have, 8 << 20))) > 0;) have += (size_t) got;
                fine[k] = have == raw[k].size();
            });
        for (auto& t : hands) t.join();
        if (!fine[0] || !fine[1] || !fine[2]) throw std::runtime_error("the expert file is short");
        for (int e = 0; e < experts; ++e)
            for (int c = 0; c < 2; ++c) {
                const int slot = s.slot[c][(size_t) l * experts + e];
                if (slot < 0) continue;
                char* to = blobs[c].data() + (size_t) (slot - l * s.per[c]) * bytes;
                for (int k = 0; k < 3; ++k) std::memcpy(to + into[k], raw[k].data() + e * part[k], part[k]);
            }
        for (int c = 0; c < 2; ++c) put(c, l, blobs[c].data(), blobs[c].size());
    }
    for (int f : file) _close(f);
}

}
