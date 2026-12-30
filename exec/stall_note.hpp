#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>

namespace forge {

struct StallNote {
    static constexpr double LONG = 1.0;
    static constexpr const char* CARD[3] = {"hub", "twin", "third card"};
    static constexpr const char* SIX[6] = {"hub 1", "hub 2", "twin 1", "twin 2", "third card 1", "third card 2"};
    std::FILE* out = stderr;

    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static int holder(const volatile uint32_t* flags, int stages) {
        for (int k = 0; k < stages; ++k)
            if (flags[k] > flags[k + 1]) return k;
        return -1;
    }
    void say(const char* what, double s, int token, const volatile uint32_t* flags, int stages = 3, const char* const* names = nullptr) const {
        char at[32] = "";
        const std::time_t t = std::time(nullptr);
        if (const std::tm* const local = std::localtime(&t)) std::strftime(at, sizeof at, "%Y-%m-%d %H:%M:%S", local);
        const char* const* const label = names ? names : stages == 6 ? SIX : CARD;
        const bool named = names != nullptr || stages == 3 || stages == 6;
        const int k = holder(flags, stages);
        std::fprintf(out, "forge stall %s: %s, %.1f s, token %d; chunks given %u, done by", at, what, s, token, flags[0]);
        for (int i = 0; i < stages; ++i) {
            if (named) std::fprintf(out, "%s %s %u", i ? "," : "", label[i], flags[i + 1]);
            else std::fprintf(out, "%s stage %d %u", i ? "," : "", i, flags[i + 1]);
        }
        if (k < 0) std::fprintf(out, "; behind: none, the program itself\n");
        else if (named) std::fprintf(out, "; behind: %s\n", label[k]);
        else std::fprintf(out, "; behind: stage %d\n", k);
        std::fflush(out);
    }
    double step(const char* what, double from, int token, const volatile uint32_t* flags, int stages = 3, const char* const* names = nullptr) const {
        const double t = now();
        if (t - from > LONG) say(what, t - from, token, flags, stages, names);
        return t;
    }
};

}
