#pragma once
#include "stall_note.hpp"
#include <algorithm>

namespace forge {

struct StageLine {
    static constexpr int STAGES = 3;
    static constexpr double CAP = 4.0, BLINK = 0.05, DRAIN = 2.0;
    const volatile uint32_t* flags;
    int sent[STAGES] = {};
    uint32_t seen[STAGES] = {};
    double idle[STAGES] = {}, last;

    StageLine(const volatile uint32_t* flags_, double now) : flags(flags_), last(now) {}

    template <class Launch> bool feed(Launch&& launch) {
        for (int i = STAGES - 1; i >= 0; --i)
            if (sent[i] < (int) flags[i]) {
                launch(i, sent[i]);
                ++sent[i];
                return true;
            }
        return false;
    }
    int stuck(double now) {
        const double passed = std::clamp(now - last, 0.0, BLINK);
        last = now;
        for (int i = 0; i < STAGES; ++i) {
            const uint32_t done = flags[i + 1];
            if (done != seen[i] || (int) done >= sent[i]) idle[i] = 0;
            else idle[i] += passed;
            seen[i] = done;
            if (idle[i] > CAP) return i;
        }
        return -1;
    }
    template <class Busy, class Now> static int drain(Busy&& busy, Now&& now, double most = DRAIN) {
        double was = now(), spent = 0;
        for (int i = 0; i < STAGES; ++i)
            while (busy(i)) {
                const double t = now();
                spent += std::clamp(t - was, 0.0, BLINK);
                was = t;
                if (spent > most) return i;
            }
        return -1;
    }
};

}
