#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "../core/ops/check/stub_hip.hpp"
#include "expert_ring.hpp"

#include <fstream>

using namespace forge;
using stub::expect;

static hipError_t signal(hipStream_t, uint32_t* flag, uint32_t value) {
    std::atomic_thread_fence(std::memory_order_release);
    *static_cast<volatile uint32_t*>(flag) = value;
    return hipSuccess;
}
static uint8_t mark(int key, int plane) { return uint8_t(key * 7 + plane * 101 + 1); }

int main() {
    constexpr int LAYERS = 3, EXPERTS = 32, N = LAYERS * EXPERTS, OWN = 24, RING = 8, SPARE = 2;
    constexpr size_t BYTES = 4096;
    std::array<std::filesystem::path, 2> files;
    for (int p = 0; p < 2; ++p) {
        files[size_t(p)] = std::filesystem::temp_directory_path() / ("forge_ring_" + std::to_string(p) + "_" + std::to_string(GetCurrentProcessId()));
        std::ofstream f(files[size_t(p)], std::ios::binary);
        for (int k = 0; k < N; ++k) f << std::string(BYTES, char(mark(k, p)));
    }
    std::vector<uint8_t> pool[2];
    for (auto& p : pool) p.assign(size_t(OWN + RING + SPARE) * 2 * BYTES, 0);
    const auto seat = [](int slot, int plane) { return size_t(plane ? slot + 5 : slot * 2); };
    alignas(4096) static uint8_t scratch[1 << 14];
    PlacementConfig c;
    c.layers = LAYERS;
    c.experts = EXPERTS;
    c.plane_bytes = {BYTES, BYTES};
    c.files = files;
    for (int k = 0; k < N; ++k) c.hottest_first.push_back(k % LAYERS * EXPERTS + k / LAYERS);
    c.card_slots = {OWN};
    c.ring_slots = {RING};
    c.spare_slots = {SPARE};
    c.seats.resize(1);
    for (int p = 0; p < 2; ++p)
        for (int s = 0; s < OWN + RING + SPARE; ++s) c.seats[0][size_t(p)].push_back(uint32_t(seat(s, p)));
    c.ram_reserve = 0;
    c.scratch = {scratch};
    c.seed = [&](int, int slot, int plane, const uint8_t* from) { std::memcpy(pool[plane].data() + size_t(slot) * BYTES, from, BYTES); };
    {
        ExpertPlacement placed(c);
        const RingCard card{1, 0, {pool[0].data(), pool[1].data()}};
        ExpertRing ring(placed, {&card, 1}, {BYTES, BYTES}, signal);
        expect("the ring is open", ring.open() && ring.each(1) == RING / 2);
        int wrong = 0, streamed = 0, late = 0;
        const auto read = [&] {
            ring.begin();
            for (int l = 0; l < LAYERS; ++l) {
                const uint32_t s = ring.serial(l);
                const auto from = std::chrono::steady_clock::now();
                while (int32_t(*static_cast<volatile uint32_t*>(ring.ready(1)) - s) < 0 && std::chrono::steady_clock::now() - from < std::chrono::seconds(20)) std::this_thread::yield();
                late += int32_t(*static_cast<volatile uint32_t*>(ring.ready(1)) - s) < 0;
                const uint32_t* const t = ring.table(1, l);
                for (int e = 0; e < EXPERTS; ++e) {
                    const int k = placed.key(l, e);
                    const uint32_t own = placed.table(1, l)[size_t(e) * 2], got = t[e * 2];
                    if (own != ExpertPlacement::NONE) wrong += got != own;
                    if (got == ExpertPlacement::NONE) continue;
                    streamed += own == ExpertPlacement::NONE;
                    for (int p = 0; p < 2; ++p) wrong += pool[p][size_t(t[e * 2 + p]) * BYTES] != mark(k, p);
                }
                (void) signal(nullptr, ring.released(1), s);
            }
            return ring.finish(true);
        };
        const std::string first = read();
        expect("a first read finds every expert", first.empty() && !wrong && !late && streamed == LAYERS * RING / 2, std::to_string(wrong) + " wrong, " + std::to_string(streamed) + " streamed");

        const auto move = [&](int in, int out, int slot, int ram) {
            const ExpertHome h = placed.home(out);
            const int from = placed.ram_slot(in);
            for (int p = 0; p < 2; ++p) {
                std::memcpy(placed.ram_at(ram, p), pool[p].data() + seat(h.slot, p) * BYTES, BYTES);
                std::memcpy(pool[p].data() + seat(slot, p) * BYTES, placed.ram_at(from, p), BYTES);
            }
            placed.exchange(in, out, slot, ram);
            std::memset(pool[0].data() + seat(h.slot, 0) * BYTES, 0, BYTES);
            return std::pair(h.slot, from);
        };
        const int a = placed.key(0, 0), b = placed.key(0, EXPERTS - 1), spare = placed.spare_first(1);
        const std::vector<uint8_t> before(placed.where(0).begin(), placed.where(0).end());
        const int old = placed.home(a).slot;
        const auto [freed, ram] = move(b, a, spare, placed.ram_spares()[0]);
        (void) move(a, b, spare + 1, ram);
        expect("the expert came back to its card, into another slot", freed == old && placed.home(a).slot == spare + 1 && std::equal(before.begin(), before.end(), placed.where(0).begin()));
        wrong = streamed = 0;
        const std::string why = read();
        expect("the next read finds it where it is now", why.empty() && !wrong && !late, std::to_string(wrong) + " wrong " + why);
        wrong = streamed = 0;
        const std::string last = read();
        expect("and so does one with nothing moved", last.empty() && !wrong && !late, std::to_string(wrong) + " wrong");
    }
    for (const auto& f : files) std::filesystem::remove(f);
    std::printf(stub::bad ? "RING FAILED\n" : "RING OK\n");
    return stub::bad ? 1 : 0;
}
