#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>

namespace forge {

inline void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorName(e));
}
inline double now_seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}

namespace forge::bus {

struct CardSpec {
    int bus;
    const char* name;
    const char* arch;
    int cus;
    int wave_slots;
};
constexpr CardSpec kCards[] = {
    {3, "hub", "gfx1031", 40, 1280},
    {6, "twin", "gfx1031", 40, 1280},
    {12, "rx6600", "gfx1032", 28, 896},
};
constexpr const CardSpec* spec_for(int bus) {
    for (const CardSpec& c : kCards)
        if (c.bus == bus) return &c;
    return nullptr;
}

struct PciId {
    int domain = -1, bus = -1, device = -1, fn = -1;
    bool ok = false;
};
constexpr int hex_digit(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }
constexpr PciId parse_pci(const char* s) {
    PciId r;
    int v[4] = {0, 0, 0, 0}, k = 0, digits = 0;
    const char sep[3] = {':', ':', '.'};
    for (const char* p = s;; ++p) {
        const int h = hex_digit(*p);
        if (h >= 0) {
            v[k] = v[k] * 16 + h;
            if (++digits > 8) return r;
            continue;
        }
        if (digits == 0) return r;
        if (*p == 0) {
            if (k != 3) return r;
            break;
        }
        if (k > 2 || *p != sep[k]) return r;
        ++k;
        digits = 0;
    }
    r.domain = v[0];
    r.bus = v[1];
    r.device = v[2];
    r.fn = v[3];
    r.ok = r.bus < 256 && r.device < 32 && r.fn < 8;
    return r;
}
static_assert(parse_pci("0000:03:00.0").ok && parse_pci("0000:03:00.0").bus == 3);
static_assert(parse_pci("0000:06:00.0").bus == 6 && parse_pci("0000:0c:00.0").bus == 12 && parse_pci("0000:0C:00.0").bus == 12);
static_assert(!parse_pci("").ok && !parse_pci("0000:03:00").ok && !parse_pci("03:00.0").ok && !parse_pci("0000-03:00.0").ok && !parse_pci("0000:03:00.0 ").ok && !parse_pci("0000:03:40.0").ok);

constexpr int kRefused = 6;

[[noreturn]] inline void refuse(const char* why) {
    std::printf("REFUSED: %s\n", why);
    std::fflush(stdout);
    std::_Exit(kRefused);
}

struct Card {
    int dev = -1;
    const CardSpec* spec = nullptr;
    char pci[64] = {};
    char arch[64] = {};
};

inline int bus_of(int dev, char* pci) {
    char b[64] = {};
    if (hipDeviceGetPCIBusId(b, sizeof b, dev) != hipSuccess) return -1;
    b[63] = 0;
    if (pci) std::memcpy(pci, b, sizeof b);
    const PciId id = parse_pci(b);
    if (!id.ok) return -1;
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) return -1;
    return p.pciBusID == id.bus ? id.bus : -1;
}

inline std::string seek(std::span<const int> want, Card* out, bool only) {
    const char* const vis = std::getenv("HIP_VISIBLE_DEVICES");
    int n = 0;
    const hipError_t e = !only && !(vis && *vis) ? hipErrorNoDevice : hipGetDeviceCount(&n);
    if (e != hipSuccess || n <= 0) return "no HIP device is visible (error " + std::to_string((int) e) + ", HIP_VISIBLE_DEVICES=" + (vis ? vis : "unset") + "): set HIP_VISIBLE_DEVICES to the cards to use";
    for (size_t k = 0; k < want.size(); ++k) {
        out[k] = Card{};
        out[k].spec = spec_for(want[k]);
        if (!out[k].spec) return "bus " + std::to_string(want[k]) + " is not a card Forge knows";
    }
    for (int i = 0; i < n; ++i) {
        const std::string who = "HIP device " + std::to_string(i);
        char pci[64] = {};
        const int bus = bus_of(i, pci);
        if (bus < 0) return who + " gives no consistent PCI bus id (" + pci + ")";
        Card* hit = nullptr;
        for (size_t k = 0; k < want.size(); ++k)
            if (out[k].spec->bus == bus) hit = out + k;
        if (!hit && !only) continue;
        if (!hit) return who + " on bus " + std::to_string(bus) + " (" + (spec_for(bus) ? spec_for(bus)->name : "unknown") + ") is visible and was not asked for";
        if (hit->dev >= 0) return "bus " + std::to_string(bus) + " appears twice (HIP devices " + std::to_string(hit->dev) + " and " + std::to_string(i) + ")";
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, i) != hipSuccess) return "device properties failed";
        if (std::strncmp(p.gcnArchName, hit->spec->arch, std::strlen(hit->spec->arch)) != 0) return "bus " + std::to_string(bus) + " should be " + hit->spec->arch + ", HIP says " + p.gcnArchName;
        hit->dev = i;
        std::memcpy(hit->pci, pci, sizeof pci);
        std::strncpy(hit->arch, p.gcnArchName, sizeof(hit->arch) - 1);
    }
    for (size_t k = 0; k < want.size(); ++k)
        if (out[k].dev < 0) return "bus " + std::to_string(want[k]) + " (" + out[k].spec->name + ") is not visible";
    return {};
}
inline void select(std::initializer_list<int> want, Card* out) {
    if (const std::string why = seek({want.begin(), want.size()}, out, true); !why.empty()) refuse(why.c_str());
}
inline void pick(std::span<const int> want, Card* out) {
    if (const std::string why = seek(want, out, false); !why.empty()) throw std::runtime_error(why);
}
inline Card pick(int bus) {
    Card c;
    pick({&bus, 1}, &c);
    return c;
}

inline void bind(const Card& c) {
    if (hipSetDevice(c.dev) != hipSuccess) refuse("hipSetDevice failed");
    int now = -1;
    if (hipGetDevice(&now) != hipSuccess || now != c.dev) refuse("hipGetDevice disagrees with hipSetDevice");
    char pci[64];
    if (bus_of(now, pci) != c.spec->bus) refuse("the bound device moved to another bus");
}

}
