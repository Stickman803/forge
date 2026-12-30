#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace forge::room {

struct SlotBlock {
    uintptr_t at = 0;
    size_t slots = 0;
};

struct Seating {
    uintptr_t base = 0;
    std::vector<uint32_t> seat;
};

inline Seating seating(const std::vector<SlotBlock>& blocks, size_t slot_bytes) {
    constexpr size_t kReach = size_t(1) << 40;
    Seating s;
    if (blocks.empty() || slot_bytes == 0) return s;
    s.base = std::min_element(blocks.begin(), blocks.end(), [](const SlotBlock& a, const SlotBlock& b) { return a.at < b.at; })->at;
    for (const SlotBlock& b : blocks) {
        const size_t away = b.at - s.base, first = (away + slot_bytes - 1) / slot_bytes;
        if (away > kReach) return {};
        for (size_t i = 0; i < b.slots; ++i) s.seat.push_back(static_cast<uint32_t>(first + i));
    }
    return s;
}

}
