#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma push_macro("IN")
#undef IN
#define IN
#pragma push_macro("OUT")
#undef OUT
#define OUT
#pragma push_macro("OPTIONAL")
#undef OPTIONAL
#define OPTIONAL
#pragma push_macro("FAR")
#undef FAR
#define FAR
#pragma push_macro("NEAR")
#undef NEAR
#define NEAR
#pragma push_macro("far")
#undef far
#define far
#pragma push_macro("near")
#undef near
#define near
#include <winternl.h>
#include <d3dkmthk.h>
#pragma pop_macro("IN")
#pragma pop_macro("OUT")
#pragma pop_macro("OPTIONAL")
#pragma pop_macro("FAR")
#pragma pop_macro("NEAR")
#pragma pop_macro("far")
#pragma pop_macro("near")
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cwchar>
#include <string>
#include <vector>

#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "advapi32.lib")

namespace forge::room {

struct CardRoom {
    int bus = -1;
    bool known = false;
    uint64_t holds = 0, used = 0, idle = 0, free = 0, mine = 0, shared = 0, mine_shared = 0, budget = 0;
    uint64_t others() const { return used > mine ? used - mine : 0; }
};

inline int bus_of_key(const std::wstring& key) {
    const std::wstring head = L"\\REGISTRY\\MACHINE\\", tail = L"\\Device Parameters";
    if (key.size() <= head.size() + tail.size() || _wcsnicmp(key.c_str(), head.c_str(), head.size()) != 0) return -1;
    std::wstring path = key.substr(head.size());
    if (path.size() > tail.size() && _wcsicmp(path.c_str() + path.size() - tail.size(), tail.c_str()) == 0) path.resize(path.size() - tail.size());
    wchar_t where[256] = {};
    DWORD size = sizeof where;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, path.c_str(), L"LocationInformation", RRF_RT_REG_SZ, nullptr, where, &size) != ERROR_SUCCESS) return -1;
    const wchar_t* at = std::wcsrchr(where, L'(');
    int bus = -1, device = -1, function = -1;
    return at && swscanf_s(at, L"(%d,%d,%d)", &bus, &device, &function) == 3 ? bus : -1;
}

template <class T>
inline bool ask(D3DKMT_HANDLE adapter, KMTQUERYADAPTERINFOTYPE type, T& out) {
    D3DKMT_QUERYADAPTERINFO q{};
    q.hAdapter = adapter;
    q.Type = type;
    q.pPrivateDriverData = &out;
    q.PrivateDriverDataSize = sizeof out;
    return D3DKMTQueryAdapterInfo(&q) == 0;
}

inline int bus_of_adapter(D3DKMT_HANDLE adapter, UINT physical, UINT count) {
    if (count == 1) {
        D3DKMT_ADAPTERADDRESS at{};
        return ask(adapter, KMTQAITYPE_ADAPTERADDRESS, at) && at.BusNumber < 256 ? static_cast<int>(at.BusNumber) : -1;
    }
    wchar_t key[512] = {};
    UINT size = 512;
    D3DKMT_QUERY_PHYSICAL_ADAPTER_PNP_KEY k{};
    k.PhysicalAdapterIndex = physical;
    k.PnPKeyType = D3DKMT_PNP_KEY_HARDWARE;
    k.pDest = key;
    k.pCchDest = &size;
    return ask(adapter, KMTQAITYPE_PHYSICALADAPTERPNPKEY, k) ? bus_of_key(key) : -1;
}

inline bool usage(LUID luid, UINT physical, UINT group, D3DKMT_QUERYSTATISTICS_MEMORY_USAGE& out) {
    D3DKMT_QUERYSTATISTICS q{};
    q.Type = D3DKMT_QUERYSTATISTICS_SEGMENT_GROUP_USAGE;
    q.AdapterLuid = luid;
    q.QuerySegmentGroupUsage.PhysicalAdapterIndex = static_cast<UINT16>(physical);
    q.QuerySegmentGroupUsage.SegmentGroup = static_cast<UINT16>(group);
    if (D3DKMTQueryStatistics(&q) != 0) return false;
    out = q.QueryResult.SegmentGroupUsageInformation;
    return true;
}

inline bool own(D3DKMT_HANDLE adapter, UINT physical, D3DKMT_MEMORY_SEGMENT_GROUP group, uint64_t& out, uint64_t* budget = nullptr) {
    D3DKMT_QUERYVIDEOMEMORYINFO q{};
    q.hAdapter = adapter;
    q.MemorySegmentGroup = group;
    q.PhysicalAdapterIndex = physical;
    if (D3DKMTQueryVideoMemoryInfo(&q) != 0) return false;
    out = q.CurrentUsage;
    if (budget) *budget = q.Budget;
    return true;
}

inline CardRoom card_room(int bus) {
    CardRoom r;
    r.bus = bus;
    D3DKMT_ENUMADAPTERS2 e{};
    if (D3DKMTEnumAdapters2(&e) != 0 || e.NumAdapters == 0) return r;
    std::vector<D3DKMT_ADAPTERINFO> list(e.NumAdapters);
    e.pAdapters = list.data();
    if (D3DKMTEnumAdapters2(&e) != 0) return r;
    list.resize(e.NumAdapters);
    for (const D3DKMT_ADAPTERINFO& a : list) {
        UINT count = 0;
        if (!r.known && ask(a.hAdapter, KMTQAITYPE_PHYSICALADAPTERCOUNT, count))
            for (UINT p = 0; p < count && !r.known; ++p) {
                if (bus_of_adapter(a.hAdapter, p, count) != bus) continue;
                D3DKMT_QUERYSTATISTICS_MEMORY_USAGE local{}, shared{};
                r.known = usage(a.AdapterLuid, p, D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL, local) && usage(a.AdapterLuid, p, D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL, shared) &&
                          own(a.hAdapter, p, D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL, r.mine, &r.budget) && own(a.hAdapter, p, D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL, r.mine_shared);
                r.used = local.AllocatedBytes;
                r.idle = local.ModifiedBytes + local.StandbyBytes;
                r.free = local.FreeBytes + local.ZeroBytes;
                r.holds = r.used + r.idle + r.free;
                r.shared = shared.AllocatedBytes;
            }
        D3DKMT_CLOSEADAPTER c{a.hAdapter};
        D3DKMTCloseAdapter(&c);
    }
    return r;
}

inline uint64_t not_on_card(const CardRoom& before, const CardRoom& after, uint64_t bytes) {
    constexpr uint64_t kSway = 160ull << 20;
    if (!before.known || !after.known) return 0;
    const uint64_t grew = after.used > before.used ? after.used - before.used : 0;
    return grew + kSway >= bytes ? 0 : bytes - grew;
}

constexpr uint64_t kKeptBack = 576ull << 20;

struct SlotNeeds {
    uint64_t slot_bytes = 0;
    int extra = 0;
    uint64_t later = 0;
    uint64_t windows = 500ull << 20;
    uint64_t kept_back = kKeptBack;
    int safe = 0;
    int most = 0;
};

struct SlotChoice {
    int slots = 0;
    bool measured = false;
    std::string say;
};

inline SlotChoice slots_that_fit(const CardRoom& r, const SlotNeeds& n) {
    SlotChoice c;
    char line[320];
    if (!r.known || n.slot_bytes == 0) {
        c.slots = std::min(n.safe, n.most);
        std::snprintf(line, sizeof line, "bus %d: Windows did not say what the card holds, so the safe count of %d slots", r.bus, c.slots);
        c.say = line;
        return c;
    }
    const uint64_t taken = n.kept_back + n.later + n.windows;
    const int64_t fit = static_cast<int64_t>((r.free > taken ? r.free - taken : 0) / n.slot_bytes) - n.extra;
    c.slots = static_cast<int>(std::clamp<int64_t>(fit, 0, n.most));
    c.measured = true;
    const auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };
    std::snprintf(line, sizeof line, "bus %d: other programs hold %.0f MiB of %.0f, this engine %.0f, %.0f are free; less %.0f Windows never hands out, %.0f this engine takes later and %.0f for windows opened later, so %d slots",
                  r.bus, mib(r.others() + r.idle), mib(r.holds), mib(r.mine), mib(r.free), mib(n.kept_back), mib(n.later), mib(n.windows), c.slots);
    c.say = line;
    return c;
}

}
