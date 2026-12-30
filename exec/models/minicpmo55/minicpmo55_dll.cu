#include "minicpmo55_engine.hpp"

using forge::minicpmo55::Engine;

namespace {

void say(char* why, int cap, const char* what) {
    if (why && cap > 0) std::snprintf(why, (size_t) cap, "%s", what);
}
template <class F> int guard(char* why, int cap, F&& f) {
    const forge::minicpmo55::CallersCard keep;
    try {
        f();
        say(why, cap, "");
        return FORGE_MO55_OK;
    } catch (const forge::minicpmo55::Full& e) {
        say(why, cap, e.what());
        return FORGE_MO55_FULL;
    } catch (const std::invalid_argument& e) {
        say(why, cap, e.what());
        return FORGE_MO55_BAD;
    } catch (const std::exception& e) {
        say(why, cap, e.what());
        return FORGE_MO55_DEVICE;
    }
}
Engine& of(void* e) {
    if (!e) throw std::invalid_argument("no engine");
    return *(Engine*) e;
}

}

extern "C" {

FORGE_MO55_API int forge_mo55_create(const ForgeMo55Config* c, void** to, char* why, int cap) {
    return guard(why, cap, [&] {
        if (!c || !to) throw std::invalid_argument("no config");
        *to = nullptr;
        *to = new Engine(*c);
    });
}
FORGE_MO55_API void forge_mo55_destroy(void* e) {
    const forge::minicpmo55::CallersCard keep;
    delete (Engine*) e;
}
FORGE_MO55_API int forge_mo55_info(void* e, ForgeMo55Info* to) {
    return guard(nullptr, 0, [&] { of(e).info(*to); });
}
FORGE_MO55_API int forge_mo55_stats(void* e, ForgeMo55Stats* to) {
    return guard(nullptr, 0, [&] { *to = of(e).stats(); });
}
FORGE_MO55_API int forge_mo55_decode(void* e, const ForgeMo55Batch* b, char* why, int cap) {
    return guard(why, cap, [&] {
        if (!b) throw std::invalid_argument("no batch");
        of(e).decode(*b);
    });
}
FORGE_MO55_API int forge_mo55_clear(void* e, char* why, int cap) {
    return guard(why, cap, [&] { of(e).clear(); });
}
FORGE_MO55_API int forge_mo55_kv_remove(void* e, int32_t from, int32_t to, char* why, int cap) {
    return guard(why, cap, [&] { of(e).remove(from, to); });
}
FORGE_MO55_API int forge_mo55_kv_shift(void* e, int32_t from, int32_t to, int32_t by, char* why, int cap) {
    return guard(why, cap, [&] { of(e).shift(from, to, by); });
}
FORGE_MO55_API int forge_mo55_kv_range(void* e, int32_t* low, int32_t* high, int32_t* live) {
    return guard(nullptr, 0, [&] {
        const auto& c = of(e).cells();
        if (low) *low = c.low();
        if (high) *high = c.top();
        if (live) *live = c.live();
    });
}
FORGE_MO55_API int forge_mo55_state_save(void* e, int32_t slot, char* why, int cap) {
    return guard(why, cap, [&] { of(e).snapshot(slot, true); });
}
FORGE_MO55_API int forge_mo55_state_load(void* e, int32_t slot, char* why, int cap) {
    return guard(why, cap, [&] { of(e).snapshot(slot, false); });
}

}
