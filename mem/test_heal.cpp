#ifndef FORGE_HOST_ONLY
#define FORGE_HOST_ONLY 1
#endif
#include "placement.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>

using namespace forge;

constexpr int LAYERS = 8, EXPERTS = 128, N = LAYERS * EXPERTS, READERS = 4;
constexpr std::array<size_t, 2> BYTES{61696, 40960};
constexpr int64_t PAIR = 65536 + 40960;

static uint8_t mark(int key, int plane, size_t at) { return uint8_t(key * 31 + plane * 17 + int(at / 512) * 7 + key / 256); }

static bool holds(const uint8_t* at, int k, int p, uint8_t mask) {
    if (!at) return false;
    for (size_t b = 0; b < BYTES[size_t(p)]; b += 509)
        if (uint8_t(at[b] ^ mask) != mark(k, p, b)) return false;
    return true;
}

static int run(int round, const std::array<std::filesystem::path, 2>& files) {
    std::atomic<int64_t> free{(300 + round * 40) * PAIR};
    struct Free { void operator()(void* p) const { VirtualFree(p, 0, MEM_RELEASE); } };
    const size_t each = ExpertPlacement::scratch_bytes(BYTES[0]);
    std::shared_ptr<void> room(VirtualAlloc(nullptr, each * READERS, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE), Free{});
    const std::vector<int> own{100, 80};
    std::vector<std::array<std::vector<uint8_t>, 2>> pools(2);
    for (size_t c = 0; c < 2; ++c)
        for (size_t p = 0; p < 2; ++p) pools[c][p].resize(size_t(own[c]) * BYTES[p]);
    PlacementConfig c;
    c.layers = LAYERS;
    c.experts = EXPERTS;
    c.plane_bytes = BYTES;
    c.files = files;
    for (int k = 0; k < N; ++k) c.hottest_first.push_back(k);
    std::shuffle(c.hottest_first.begin(), c.hottest_first.end(), std::mt19937(unsigned(round)));
    c.card_slots = own;
    c.spare_slots = {4, 4};
    c.ram_reserve = 0;
    c.heal_slack = 10 * PAIR;
    c.ram_later = round & 1;
    c.free = [&] { return free.load(); };
    c.scratch_owner = room;
    for (int r = 0; r < READERS; ++r) c.scratch.push_back(static_cast<uint8_t*>(room.get()) + each * size_t(r));
    c.seed = [&](int card, int slot, int plane, const uint8_t* from) { std::memcpy(pools[size_t(card - 1)][size_t(plane)].data() + size_t(slot) * BYTES[size_t(plane)], from, BYTES[size_t(plane)]); };
    c.dress = [&](uint8_t* const planes[2]) {
        for (size_t p = 0; p < 2; ++p)
            for (size_t i = 0; i < BYTES[p]; ++i) planes[p][i] ^= 0x5a;
    };
    int bad = 0;
    const auto want = [&](bool good, const char* what) {
        if (!good) std::printf("round %d: %s\n", round, what), ++bad;
    };
    free -= 5 * PAIR;
    ExpertPlacement placed(std::move(c));
    placed.settle();
    const int from_disk = placed.on_disk();
    want(from_disk > 300 && placed.on_cards() == 180, "some experts must start on disk");
    want(placed.ram_short() == from_disk * PAIR, "the shortage must be told");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::vector<int> keys;
    for (int k = 0; k < N; ++k)
        if (!placed.card(k) && !placed.home(k).ram[0]) keys.push_back(k);
    want(int(keys.size()) == from_disk, "every expert is on a card, in RAM or counted as on disk");
    for (size_t at = 0; at < keys.size(); at += 37) {
        const std::span<const int> some = std::span<const int>(keys).subspan(at, std::min<size_t>(37, keys.size() - at));
        placed.call(some);
        for (int k : some)
            for (int p = 0; p < 2; ++p) want(holds(placed.guest(k)[size_t(p)], k, p, 0), "an expert read from disk is not what the file holds");
    }
    want(!placed.guest(-1)[0], "a stranger has no place");
    free = 5 * PAIR;
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    placed.adopt();
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    want(placed.adopt() == 0 && placed.on_disk() > 0, "nothing may come in while RAM is short");
    free = 1ll << 40;
    int seen = placed.on_disk();
    std::mt19937 rng(5);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (placed.on_disk() && std::chrono::steady_clock::now() < until) {
        placed.adopt();
        want(placed.on_disk() <= seen, "the count on disk may not grow");
        seen = placed.on_disk();
        std::vector<std::thread> askers;
        std::atomic<int> wrong{0};
        for (int t = 0; t < 4; ++t)
            askers.emplace_back([&, start = int(rng() % N)] {
                for (int i = 0; i < 200; ++i) {
                    const int k = (start + i * 7) % N;
                    const ExpertHome h = placed.home(k);
                    if (h.card <= RAM && h.ram[0])
                        for (int p = 0; p < 2; ++p) wrong += !holds(h.ram[p], k, p, 0x5a);
                }
            });
        for (auto& t : askers) t.join();
        want(!wrong, "an expert that came in is not what the file holds");
    }
    want(!placed.on_disk(), "all experts must come in once RAM is free");
    for (int k = 0; k < N; ++k)
        if (!placed.card(k))
            for (int p = 0; p < 2; ++p) want(holds(placed.home(k).ram[p], k, p, 0x5a), "wrong bytes in RAM at the end");
    const int in = placed.hottest_first()[size_t(N - 1)], out = placed.hottest_first()[0], spare = placed.ram_spares()[0], left = placed.ram_slot(in);
    const int card = placed.card(out);
    placed.exchange(in, out, placed.spare_first(card), spare);
    want(placed.card(in) == card && placed.ram_slot(out) == spare && placed.ram_slot(in) < 0 && left >= 0 && !placed.on_disk(), "one that came in must be able to change places with one on a card");
    return bad;
}

int main() {
    const auto dir = std::filesystem::temp_directory_path();
    const std::string own = std::to_string(GetCurrentProcessId());
    const std::array<std::filesystem::path, 2> files{dir / ("forge_heal_a_" + own), dir / ("forge_heal_b_" + own)};
    for (int p = 0; p < 2; ++p) {
        std::ofstream f(files[size_t(p)], std::ios::binary);
        std::vector<char> one(BYTES[size_t(p)]);
        for (int k = 0; k < N; ++k) {
            for (size_t i = 0; i < one.size(); ++i) one[i] = char(mark(k, p, i));
            f.write(one.data(), std::streamsize(one.size()));
        }
    }
    int bad = 0;
    for (int round = 0; round < 6; ++round) bad += run(round, files);
    for (const auto& f : files) std::filesystem::remove(f);
    std::printf(bad ? "FAILED %d\n" : "OK\n", bad);
    return bad ? 1 : 0;
}
