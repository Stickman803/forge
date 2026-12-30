#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace forge::qwen4 {

enum class HoldMode { kNever, kAuto, kAlways };

constexpr int HOLD_WORDS[] = {8192, 32768, 65536, 98304, 131072}, HOLD_START = 32768;

inline int hold_words(int need) {
    for (const int w : HOLD_WORDS)
        if (w >= need) return w;
    return HOLD_WORDS[4];
}

inline HoldMode parse_hold_mode(const char* v) {
    if (!v || !*v) return HoldMode::kAuto;
    if ((v[0] == 'a' || v[0] == 'A') && (v[1] == 'u' || v[1] == 'U')) return HoldMode::kAuto;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return HoldMode::kNever;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return HoldMode::kNever;
    return HoldMode::kAlways;
}

struct HostShare {
    uint64_t each[2] = {};
    HostShare(bool made, uint64_t bytes) : each{made ? bytes : 0, made ? bytes : 0} {}
};

struct CardSnap {
    bool ok = false;
    uint64_t holds = 0, used = 0, avail = 0, mine = 0, budget = 0, mine_shared = 0;

    bool others_live_here() const { return used > mine + (128ull << 20); }
    bool within_budget(uint64_t total) const { return !ok || !budget || !others_live_here() || total <= budget; }
};

struct RoomHold {
    static constexpr uint64_t MiB = 1ull << 20;

    HoldMode mode = HoldMode::kAuto;
    uint64_t full_room[2] = {};
    uint64_t full_charged[2] = {};
    uint64_t base_mine[2] = {};
    uint64_t base_shared[2] = {};

    uint64_t short_spill = 48 * MiB;
    int64_t low_mark = 128 * static_cast<int64_t>(MiB);
    int64_t high_mark = 256 * static_cast<int64_t>(MiB);
    int64_t bounce_step = 64 * static_cast<int64_t>(MiB);
    int64_t bounce_margin = 0;

    double min_cooldown_s = 1.5;
    double max_cooldown_s = 32.0;
    double bounce_window_s = 5.0;
    double cooldown_s = 1.5;
    double released_at = -1e9;
    double retaken_at = 0.0;

    int need_short = 2;
    int need_calm = 3;
    int short_checks = 0;
    int calm_checks = 0;
    int releases = 0;
    int retakes = 0;

    struct Decision {
        bool release = false;
        bool retake = false;
        int64_t headroom[2] = {};
        uint64_t spilled[2] = {};
    };

    void configure_from_env() {
        if (const char* v = std::getenv("FORGE_QWEN_HOLD_LOW_MIB"); v && *v)
            low_mark = static_cast<int64_t>(std::strtoll(v, nullptr, 10)) * static_cast<int64_t>(MiB);
        if (const char* v = std::getenv("FORGE_QWEN_HOLD_HIGH_MIB"); v && *v)
            high_mark = static_cast<int64_t>(std::strtoll(v, nullptr, 10)) * static_cast<int64_t>(MiB);
        if (high_mark < low_mark + static_cast<int64_t>(32 * MiB))
            high_mark = low_mark + static_cast<int64_t>(32 * MiB);
        if (const char* v = std::getenv("FORGE_QWEN_HOLD_SPILL_MIB"); v && *v) {
            const long long m = std::max(8ll, std::strtoll(v, nullptr, 10));
            short_spill = static_cast<uint64_t>(m) * MiB;
        }
        if (const char* v = std::getenv("FORGE_QWEN_HOLD_COOLDOWN_S"); v && *v) {
            min_cooldown_s = std::clamp(std::atof(v), 0.1, 60.0);
            cooldown_s = min_cooldown_s;
        }
    }

    void init(HoldMode m, size_t room0, size_t room1, const CardSnap (&base)[2]) {
        mode = m;
        size(room0, room1);
        for (int c = 0; c < 2; ++c) {
            base_mine[c] = base[c].ok ? base[c].mine : 0;
            base_shared[c] = base[c].ok ? base[c].mine_shared : 0;
        }
        bounce_margin = 0;
        cooldown_s = min_cooldown_s;
        released_at = -1e9;
        retaken_at = 0.0;
        short_checks = 0;
        calm_checks = 0;
    }

    uint64_t spilled_bytes(int c, const CardSnap& s, uint64_t extra_shared) const {
        if (!s.ok) return 0;
        const uint64_t exp = base_shared[c] + extra_shared;
        return s.mine_shared > exp ? s.mine_shared - exp : 0;
    }

    int64_t projected_headroom(int c, const CardSnap& s, uint64_t extra_shared) const {
        if (!s.ok) return high_mark;
        const uint64_t sp = spilled_bytes(c, s, extra_shared);
        const uint64_t mine_total = s.mine + sp;
        const uint64_t full_total = base_mine[c] + full_charged[c];
        const uint64_t need_more = full_total > mine_total ? full_total - mine_total : 0;
        return static_cast<int64_t>(s.avail) - static_cast<int64_t>(sp) - static_cast<int64_t>(need_more);
    }

    void size(size_t room0, size_t room1) {
        full_room[0] = room0;
        full_room[1] = room1;
        for (int c = 0; c < 2; ++c) full_charged[c] = full_room[c] + full_room[c] / 256;
    }

    void rebase(const CardSnap (&s)[2], const uint64_t (&extra_shared)[2]) {
        for (int c = 0; c < 2; ++c) {
            if (!s[c].ok) continue;
            base_mine[c] = s[c].mine;
            base_shared[c] = s[c].mine_shared > extra_shared[c] ? s[c].mine_shared - extra_shared[c] : 0;
        }
    }

    bool fits(const CardSnap (&s)[2], const uint64_t (&extra_shared)[2], int64_t margin) const {
        for (int c = 0; c < 2; ++c)
            if (s[c].ok && (projected_headroom(c, s[c], extra_shared[c]) < margin || !s[c].within_budget(base_mine[c] + full_charged[c]))) return false;
        return true;
    }

    bool accept_hold(const CardSnap (&after)[2], const uint64_t (&extra_shared)[2], double now, bool from_retake = false) {
        if (!after[0].ok || !after[1].ok) {
            short_checks = 0;
            calm_checks = 0;
            if (from_retake) {
                retaken_at = now;
                ++retakes;
            }
            return true;
        }
        for (int c = 0; c < 2; ++c) {
            const uint64_t sp = spilled_bytes(c, after[c], extra_shared[c]);
            const uint64_t tot = after[c].mine + sp;
            if (tot > base_mine[c] + full_room[c] / 2) full_charged[c] = tot - base_mine[c];
        }
        for (int c = 0; c < 2; ++c) {
            const uint64_t sp = spilled_bytes(c, after[c], extra_shared[c]);
            const int64_t hr = projected_headroom(c, after[c], extra_shared[c]);
            if (sp >= short_spill || hr < low_mark || !after[c].within_budget(after[c].mine)) {
                short_checks = 0;
                calm_checks = 0;
                return false;
            }
        }
        short_checks = 0;
        calm_checks = 0;
        if (from_retake) {
            retaken_at = now;
            ++retakes;
        }
        return true;
    }

    void tighten_baseline(const CardSnap (&s)[2], const uint64_t (&extra_shared)[2]) {
        for (int c = 0; c < 2; ++c) {
            if (!s[c].ok) continue;
            const uint64_t raw = s[c].mine_shared > extra_shared[c] ? s[c].mine_shared - extra_shared[c] : 0;
            if (raw < base_shared[c]) base_shared[c] = raw;
            if (s[c].mine > 0 && s[c].mine < base_mine[c]) base_mine[c] = s[c].mine;
        }
    }

    bool still_roomy(const CardSnap (&s)[2], const uint64_t (&extra_shared)[2], double now) const {
        if (mode != HoldMode::kAuto || now - released_at < cooldown_s) return false;
        if (!s[0].ok || !s[1].ok) return false;
        const int64_t bar = high_mark + bounce_margin;
        for (int c = 0; c < 2; ++c) {
            if (projected_headroom(c, s[c], extra_shared[c]) < bar || !s[c].within_budget(base_mine[c] + full_charged[c])) return false;
        }
        return true;
    }

    void note_released(double now) {
        if (retaken_at > 0.0 && now - retaken_at < bounce_window_s) {
            bounce_margin += bounce_step;
            cooldown_s = std::min(cooldown_s * 2.0, max_cooldown_s);
        }
        released_at = now;
        short_checks = 0;
        calm_checks = 0;
        ++releases;
    }

    void note_failed_retake(double now) {
        bounce_margin += bounce_step;
        cooldown_s = std::min(cooldown_s * 2.0, max_cooldown_s);
        released_at = now;
        short_checks = 0;
        calm_checks = 0;
    }

    Decision poll(const CardSnap (&s)[2], const uint64_t (&extra_shared)[2], bool holding, double now, bool urgent = false) {
        Decision d{};
        if (mode != HoldMode::kAuto || !s[0].ok || !s[1].ok) return d;
        for (int c = 0; c < 2; ++c) {
            d.spilled[c] = spilled_bytes(c, s[c], extra_shared[c]);
            d.headroom[c] = projected_headroom(c, s[c], extra_shared[c]);
        }
        if (holding) {
            calm_checks = 0;
            const bool severe = d.spilled[0] >= short_spill || d.spilled[1] >= short_spill || d.headroom[0] < 0 || d.headroom[1] < 0;
            const bool low = severe || d.headroom[0] < low_mark || d.headroom[1] < low_mark || !s[0].within_budget(s[0].mine) || !s[1].within_budget(s[1].mine);
            if (!low) {
                short_checks = 0;
                return d;
            }
            ++short_checks;
            if (severe || urgent || short_checks >= need_short) d.release = true;
            return d;
        }
        short_checks = 0;
        tighten_baseline(s, extra_shared);
        for (int c = 0; c < 2; ++c) {
            d.spilled[c] = spilled_bytes(c, s[c], extra_shared[c]);
            d.headroom[c] = projected_headroom(c, s[c], extra_shared[c]);
        }
        if (!still_roomy(s, extra_shared, now)) {
            calm_checks = 0;
            return d;
        }
        if (++calm_checks >= need_calm) d.retake = true;
        return d;
    }
};

}
