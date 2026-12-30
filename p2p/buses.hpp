#pragma once
#include <cstdlib>

inline int card_bus(const char* name, int usual) {
    const char* const v = std::getenv(name);
    return v && *v ? std::atoi(v) : usual;
}
inline int hub_bus() { return card_bus("FORGE_HUB_BUS", 3); }
inline int twin_bus() { return card_bus("FORGE_TWIN_BUS", 6); }
inline int helper_bus() { return card_bus("FORGE_HELPER_BUS", 12); }
