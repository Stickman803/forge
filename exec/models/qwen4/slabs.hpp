#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace forge::qwen4 {

struct Slabs {
    static constexpr size_t SIZE = (size_t) 64 << 20, STEP = 256;
    struct Slab {
        uint8_t* base;
        size_t used;
    };
    std::vector<Slab> open;

    template <class Get> uint8_t* take(size_t bytes, Get get) {
        const size_t n = (bytes + STEP - 1) / STEP * STEP;
        if (n > SIZE) return get(n);
        for (Slab& s : open)
            if (SIZE - s.used >= n) {
                s.used += n;
                return s.base + s.used - n;
            }
        open.push_back({get(SIZE), n});
        return open.back().base;
    }
};

}
