#ifndef FORGE_HOST_ONLY
#define FORGE_HOST_ONLY 1
#endif
#include "expert_moves.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>

using namespace forge;

static uint8_t mark(int key, int plane, size_t at) { return uint8_t(key * 31 + plane * 17 + int(at / 512) * 7 + key / 256); }

static uint32_t seat_of(int slot, size_t plane) { return uint32_t(plane ? slot / 5 * 7 + slot % 5 + 1 : slot * 2); }

static std::vector<std::array<std::vector<uint32_t>, 2>> seats_apart(const std::vector<int>& own, const std::vector<int>& ring, const std::vector<int>& spare) {
    std::vector<std::array<std::vector<uint32_t>, 2>> seats(own.size());
    for (size_t p = 0; p < 2; ++p)
        for (int s = 0; s < own.back() + ring.back() + spare.back(); ++s) seats.back()[p].push_back(seat_of(s, p));
    return seats;
}

static int run(size_t pinned) {
    constexpr int LAYERS = 4, EXPERTS = 64, N = LAYERS * EXPERTS;
    const std::array<size_t, 2> bytes{12288, 8192};
    const auto dir = std::filesystem::temp_directory_path();
    const std::array<std::filesystem::path, 2> files{dir / "forge_moves_a.bin", dir / "forge_moves_b.bin"};
    for (int p = 0; p < 2; ++p) {
        std::ofstream f(files[size_t(p)], std::ios::binary);
        std::vector<char> one(bytes[size_t(p)]);
        for (int k = 0; k < N; ++k) {
            for (size_t i = 0; i < one.size(); ++i) one[i] = char(mark(k, p, i));
            f.write(one.data(), std::streamsize(one.size()));
        }
    }
    const std::vector<int> own{40, 30}, ring{3, 0}, spare{4, 4};
    std::vector<std::array<std::vector<uint8_t>, 2>> pools(2);
    for (size_t c = 0; c < 2; ++c)
        for (size_t p = 0; p < 2; ++p) pools[c][p].resize(size_t(own[c] + ring[c] + spare[c]) * 2 * bytes[p]);
    alignas(4096) static uint8_t scratch[1 << 16];
    PlacementConfig c;
    c.layers = LAYERS;
    c.experts = EXPERTS;
    c.plane_bytes = bytes;
    c.files = files;
    for (int k = 0; k < N; ++k) c.hottest_first.push_back(k);
    c.card_slots = own;
    c.ring_slots = ring;
    c.spare_slots = spare;
    c.seats = seats_apart(own, ring, spare);
    c.ram_reserve = 0;
    c.scratch = {scratch};
    c.seed = [&](int card, int slot, int plane, const uint8_t* from) {
        std::memcpy(pools[size_t(card - 1)][size_t(plane)].data() + size_t(slot) * bytes[size_t(plane)], from, bytes[size_t(plane)]);
    };
    ExpertPlacement placed(c);
    const auto flip = [&](const uint8_t* const from[2], uint8_t* const to[2]) {
        for (size_t p = 0; p < 2; ++p)
            for (size_t i = 0; i < bytes[p]; ++i) to[p][i] = uint8_t(from[p][i] ^ 0x5a);
    };
    for (int k = 0; k < N; ++k) {
        const ExpertHome h = placed.home(k);
        for (size_t p = 0; p < 2; ++p)
            if (h.ram[p])
                for (size_t i = 0; i < bytes[p]; ++i) const_cast<uint8_t*>(h.ram[p])[i] ^= 0x5a;
    }
    MoveConfig m;
    m.devices = {0, 1};
    for (auto& q : pools) m.pools.push_back({q[0].data(), q[1].data()});
    m.dress = flip;
    m.undress = flip;
    m.half_life = 40;
    m.shares = {0.67f, 0.33f};
    m.trades = 2;
    m.settling = 300;
    m.pinned = pinned;
    std::vector<std::vector<uint32_t>> table(2, std::vector<uint32_t>(N * 2, ExpertPlacement::NONE));
    for (int card = 1; card <= 2; ++card)
        for (int l = 0; l < LAYERS; ++l)
            std::copy_n(placed.table(card, l).begin(), EXPERTS * 2, table[size_t(card - 1)].begin() + l * EXPERTS * 2);
    int bad = 0;
    int64_t served = 0, held = 0, late = 0, late_held = 0, first = 0;
    {
        ExpertMoves moves(placed, m);
        std::mt19937 rng(7);
        for (int turn = 0; turn < 4000; ++turn) {
            for (const auto& x : moves.turn(1)) std::copy_n(x.seat.begin(), 2, table[size_t(x.card - 1)].begin() + x.key * 2);
            if (turn % 1000 == 0) moves.stir();
            if (turn % 4 == 0) moves.rest();
            const int shift = turn / 1000 * 50;
            for (int l = 0; l < LAYERS; ++l) {
                int picks[8];
                for (int& e : picks) e = (int(std::min(rng() % 24, rng() % 24)) + shift + 20) % EXPERTS;
                moves.note(l, picks, 8);
                for (int e : picks) {
                    const int k = l * EXPERTS + e;
                    const ExpertHome h = placed.home(k);
                    int seats = h.ram[0] != nullptr;
                    for (size_t card = 0; card < 2; ++card) {
                        if (table[card][size_t(k) * 2] == ExpertPlacement::NONE) continue;
                        ++seats;
                        if (h.card != int(card) + 1) ++bad;
                        for (int p = 0; p < 2; ++p) {
                            const uint32_t s = table[card][size_t(k) * 2 + size_t(p)];
                            if (s != (card ? seat_of(h.slot, size_t(p)) : uint32_t(h.slot))) ++bad;
                            const uint8_t* at = pools[card][size_t(p)].data() + size_t(s) * bytes[size_t(p)];
                            for (size_t i = 0; i < bytes[size_t(p)]; i += 509) bad += at[i] != mark(k, p, i);
                        }
                    }
                    if (seats != 1) ++bad;
                    for (int p = 0; p < 2 && h.ram[0]; ++p)
                        for (size_t i = 0; i < bytes[size_t(p)]; i += 509) bad += uint8_t(h.ram[p][i] ^ 0x5a) != mark(k, p, i);
                    ++served;
                    held += !h.ram[0];
                    if (turn % 1000 > 700) ++late, late_held += !h.ram[0], first += h.card == 1;
                }
            }
        }
        int stray = EXPERTS;
        try {
            moves.note(0, &stray, 1);
            ++bad;
        } catch (const std::out_of_range&) {
        }
        std::printf("moved %lld, on cards %.3f, once settled %.3f, traded %lld, share of card one %.3f, bad %d\n", static_cast<long long>(moves.moved()), double(held) / double(served), double(late_held) / double(late), static_cast<long long>(moves.traded()), double(first) / double(late_held), bad);
        if (moves.traded() < 20 || std::abs(double(first) / double(late_held) - 0.67) > 0.04) ++bad;
        if (moves.moved() < 50 || double(late_held) < 0.6 * double(late)) ++bad;
    }
    for (const auto& f : files) std::filesystem::remove(f);
    std::printf(bad ? "FAILED\n" : "OK\n");
    return bad ? 1 : 0;
}

static int test_prefill_tail_and_pump() {
    constexpr int LAYERS = 4, EXPERTS = 64, N = LAYERS * EXPERTS;
    const std::array<size_t, 2> bytes{12288, 8192};
    const auto dir = std::filesystem::temp_directory_path();
    const std::array<std::filesystem::path, 2> files{dir / "forge_moves_prefill_a.bin", dir / "forge_moves_prefill_b.bin"};
    for (int p = 0; p < 2; ++p) {
        std::ofstream f(files[size_t(p)], std::ios::binary);
        std::vector<char> one(bytes[size_t(p)]);
        for (int k = 0; k < N; ++k) {
            for (size_t i = 0; i < one.size(); ++i) one[i] = char(mark(k, p, i));
            f.write(one.data(), std::streamsize(one.size()));
        }
    }
    const std::vector<int> own{22, 21, 21}, ring{0, 0, 0}, spare{4, 4, 4};
    std::vector<std::array<std::vector<uint8_t>, 2>> pools(3);
    for (size_t c = 0; c < 3; ++c)
        for (size_t p = 0; p < 2; ++p) pools[c][p].resize(size_t(own[c] + spare[c]) * 2 * bytes[p]);
    alignas(4096) static uint8_t scratch[1 << 16];
    PlacementConfig c;
    c.layers = LAYERS;
    c.experts = EXPERTS;
    c.plane_bytes = bytes;
    c.files = files;
    for (int e = 0; e < EXPERTS; ++e)
        for (int l = 0; l < LAYERS; ++l) c.hottest_first.push_back(l * EXPERTS + e);
    c.card_slots = own;
    c.ring_slots = ring;
    c.spare_slots = spare;
    c.seats = seats_apart(own, ring, spare);
    c.ram_reserve = 0;
    c.scratch = {scratch};
    c.seed = [&](int card, int slot, int plane, const uint8_t* from) {
        std::memcpy(pools[size_t(card - 1)][size_t(plane)].data() + size_t(slot) * bytes[size_t(plane)], from, bytes[size_t(plane)]);
    };
    ExpertPlacement placed(c);
    MoveConfig m;
    m.devices = {0, 1, 2};
    for (auto& q : pools) m.pools.push_back({q[0].data(), q[1].data()});
    m.a_turn = 12;
    m.later = 4;
    m.settling = 100;
    m.half_life = 64;
    m.prefill_half_life = 80;
    m.recency_half_life = 12;
    m.recency_weight = 0.25f;
    m.margin = 0.25;
    m.prefill_floor = 0.04f;
    m.pump_min_spares = 4;
    m.layer_min = 8;
    m.prefill_pump = true;
    std::vector<std::vector<uint32_t>> table(3, std::vector<uint32_t>(N * 2, ExpertPlacement::NONE));
    for (int card = 1; card <= 3; ++card)
        for (int l = 0; l < LAYERS; ++l)
            std::copy_n(placed.table(card, l).begin(), EXPERTS * 2, table[size_t(card - 1)].begin() + l * EXPERTS * 2);
    int bad = 0;
    const auto verify_tables = [&](std::span<const ExpertMoves::Patch> patches) {
        std::vector<uint8_t> dup(3 * N, 0);
        for (const auto& x : patches) {
            const size_t idx = size_t(x.card - 1) * N + size_t(x.key);
            if (dup[idx]) ++bad;
            dup[idx] = 1;
            std::copy_n(x.seat.begin(), 2, table[size_t(x.card - 1)].begin() + x.key * 2);
        }
        for (int card = 1; card <= 3; ++card)
            for (int l = 0; l < LAYERS; ++l)
                for (int e = 0; e < EXPERTS; ++e) {
                    const int k = l * EXPERTS + e;
                    for (int p = 0; p < 2; ++p) {
                        const uint32_t want = placed.table(card, l)[size_t(e) * 2 + size_t(p)];
                        const uint32_t got = table[size_t(card - 1)][size_t(k) * 2 + size_t(p)];
                        if (got != want) ++bad;
                        if (got != ExpertPlacement::NONE) {
                            const uint8_t* at = pools[size_t(card - 1)][size_t(p)].data() + size_t(got) * bytes[size_t(p)];
                            for (size_t i = 0; i < bytes[size_t(p)]; i += 509) bad += at[i] != mark(k, p, i);
                        }
                    }
                }
    };
    {
        ExpertMoves moves(placed, m);
        constexpr int ROWS = 1024, TOPK = 8;
        std::vector<int> picks(size_t(ROWS) * TOPK);
        for (int t = 0; t < ROWS; ++t)
            for (int j = 0; j < TOPK; ++j) picks[size_t(t) * TOPK + size_t(j)] = t < 100 ? (20 + j) : (t < 900 ? j : (48 + j));
        moves.note_rows(0, picks.data(), ROWS, TOPK, true);
        moves.pump_prefill(1);
        moves.rest();
        std::vector<int> before_l2(EXPERTS), before_l3(EXPERTS);
        for (int e = 0; e < EXPERTS; ++e) {
            before_l2[size_t(e)] = placed.card(2 * EXPERTS + e);
            before_l3[size_t(e)] = placed.card(3 * EXPERTS + e);
        }
        moves.note_rows(1, picks.data(), ROWS, TOPK, true);
        moves.pump_prefill(2);
        moves.rest();
        for (int e = 0; e < EXPERTS; ++e) {
            if (placed.card(2 * EXPERTS + e) != before_l2[size_t(e)]) ++bad;
            if (placed.card(3 * EXPERTS + e) != before_l3[size_t(e)]) ++bad;
        }
        moves.note_rows(2, picks.data(), ROWS, TOPK, true);
        moves.pump_prefill(3);
        moves.rest();
        for (int e = 0; e < EXPERTS; ++e) {
            if (placed.card(3 * EXPERTS + e) != before_l3[size_t(e)]) ++bad;
        }
        moves.note_rows(3, picks.data(), ROWS, TOPK, true);
        moves.finish_chunk();
        moves.rest();
        verify_tables(moves.flush());
        int tail_on = 0, early_on = 0;
        for (int l = 0; l < LAYERS; ++l)
            for (int j = 0; j < TOPK; ++j) {
                tail_on += placed.card(l * EXPERTS + 48 + j) > RAM;
                early_on += placed.card(l * EXPERTS + 20 + j) > RAM;
            }
        if (tail_on < 32 || early_on != 0) ++bad;
        int cards_used = 0;
        for (int card = 1; card <= 3; ++card) {
            int got_tail = 0;
            for (int l = 0; l < LAYERS; ++l)
                for (int j = 0; j < TOPK; ++j) got_tail += placed.card(l * EXPERTS + 48 + j) == card;
            if (got_tail > 0) ++cards_used;
        }
        if (cards_used < 3) ++bad;
        for (int step = 0; step < 60; ++step) {
            int hot0[16];
            for (int j = 0; j < 16; ++j) hot0[j] = 32 + j;
            moves.note_rows(0, hot0, 2, 8, false);
            int cool[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            for (int l = 1; l < LAYERS; ++l) moves.note_rows(l, cool, 1, 8, false);
            if (step & 1) {
                moves.think();
                if (!moves.thought()) ++bad;
            }
            verify_tables(moves.turn(2));
            if (moves.thought()) ++bad;
            moves.rest();
        }
        verify_tables(moves.flush());
        for (int l = 0; l < LAYERS; ++l) {
            int held = 0;
            for (int e = 0; e < EXPERTS; ++e) held += placed.card(l * EXPERTS + e) > RAM;
            if (held < m.layer_min) ++bad;
        }
        for (int c_i = 0; c_i < 16; ++c_i) {
            for (int l = 0; l < LAYERS; ++l) moves.note_rows(l, picks.data(), ROWS, TOPK, true);
            moves.finish_chunk();
            moves.rest();
        }
        verify_tables(moves.flush());
        int fresh_dec[8] = {36, 37, 38, 39, 40, 41, 42, 43};
        for (int step = 0; step < 40; ++step) {
            for (int l = 0; l < LAYERS; ++l) moves.note_rows(l, fresh_dec, 1, 8, false);
            verify_tables(moves.turn(1));
            moves.rest();
        }
        verify_tables(moves.flush());
        int fresh_on = 0;
        for (int l = 0; l < LAYERS; ++l)
            for (int e : fresh_dec) fresh_on += placed.card(l * EXPERTS + e) > RAM;
        if (fresh_on < 28) ++bad;
        std::printf("prefill tail_on=%d/32 early_on=%d/32 cards_used=%d/3 fresh_after_16k=%d/32 moved=%lld bad=%d\n",
                    tail_on, early_on, cards_used, fresh_on, static_cast<long long>(moves.moved()), bad);
    }
    for (const auto& f : files) std::filesystem::remove(f);
    std::printf(bad ? "PREFILL_FAILED\n" : "PREFILL_OK\n");
    return bad ? 1 : 0;
}

int main() {
    std::atomic<int> part{0};
    std::thread([&part] {
        for (int was = 0, still = 0; still < 60; was = part.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            still = part.load() == was ? still + 1 : 0;
        }
        std::printf("FAILED part %d stands still\n", part.load());
        std::fflush(stdout);
        ExitProcess(4);
    }).detach();
    try {
        for (const size_t pinned : {size_t(512) << 20, size_t(12 + 5) * 12288}) {
            ++part;
            if (const int bad = run(pinned)) return bad;
        }
        ++part;
        if (const int bad = test_prefill_tail_and_pump()) return bad;
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAILED %s\n", e.what());
        return 2;
    }
}
