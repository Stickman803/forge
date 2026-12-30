#include "../mem/vram_slab.hpp"

#include <cstdlib>
#include <cstring>

using namespace forge::slab;

constexpr size_t kA = 1769728, kB = 1572864;
constexpr uint32_t kWords = kA / 4;

__device__ uint32_t word_of(uint32_t item, uint32_t word) { return (item * 2654435761u) ^ (word * 40503u) ^ (word >> 7); }

__global__ void put(uint8_t* base, const uint64_t* table, uint32_t shift, uint32_t items) {
    const SlabView v{base, table, kA, shift};
    const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x, step = gridDim.x * blockDim.x;
    for (size_t i = me; i < size_t(items) * kWords; i += step) {
        const uint32_t item = uint32_t(i / kWords), word = uint32_t(i % kWords);
        v.as<uint32_t>(item)[word] = word_of(item, word);
    }
}
__global__ void wrong(uint8_t* base, const uint64_t* table, uint32_t shift, uint32_t items, uint32_t* bad) {
    const SlabView v{base, table, kA, shift};
    const uint32_t item = blockIdx.x;
    if (item >= items) return;
    const uint32_t* const p = v.as<uint32_t>(item);
    uint32_t mine = 0;
    for (uint32_t w = threadIdx.x; w < kWords; w += blockDim.x) mine += p[w] != word_of(item, w);
    if (mine) atomicAdd(bad, mine);
}
__global__ void wrong_flat(const uint32_t* base, uint32_t items, uint32_t* bad) {
    const uint32_t item = blockIdx.x;
    if (item >= items) return;
    const uint32_t* const p = base + size_t(item) * kWords;
    uint32_t mine = 0;
    for (uint32_t w = threadIdx.x; w < kWords; w += blockDim.x) mine += p[w] != word_of(item, w);
    if (mine) atomicAdd(bad, mine);
}

struct Seen {
    CardRoom card;
    uint64_t ram = 0, commit = 0;
};
static double mib(uint64_t b) { return double(b) / double(MiB); }
static double grew(uint64_t now, uint64_t before) { return mib(now) - mib(before); }
static Seen say(const char* what, int bus) {
    Sleep(300);
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    const Seen s{card_room(bus), m.ullAvailPhys, m.ullAvailPageFile};
    std::printf("  %-10s card used %.0f let go %.0f free %.0f shared %.0f | RAM available %.0f, commit left %.0f\n", what, mib(s.card.used), mib(s.card.idle), mib(s.card.free), mib(s.card.shared), mib(s.ram), mib(s.commit));
    std::fflush(stdout);
    return s;
}
static double seconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static int device_on(int bus) {
    int n = 0;
    (void)hipGetDeviceCount(&n);
    for (int i = 0; i < n; ++i)
        if (HipDriver{}.bus(i) == bus) return i;
    return -1;
}
template <class Launch>
static double read_gbs(size_t bytes, Launch&& launch) {
    double best = 0;
    for (int i = 0; i < 4; ++i) {
        (void)hipDeviceSynchronize();
        const double t = seconds();
        launch();
        (void)hipDeviceSynchronize();
        best = std::max(best, double(bytes) / 1e9 / (seconds() - t));
    }
    return best;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "slab";
    const int bus = argc > 2 ? std::atoi(argv[2]) : 12;
    const uint32_t items = uint32_t((size_t(argc > 3 ? std::atoi(argv[3]) : 6144) * MiB + kA - 1) / kA);
    int cards = 0;
    (void)hipGetDeviceCount(&cards);
    const int dev = device_on(bus);
    if (dev < 0) return std::printf("bus %d is not visible\n", bus), 2;
    std::printf("%s: %u items, %.0f MiB on bus %d, %d cards visible, headroom %lld MiB, HIP keeps %d MiB\n", mode.c_str(), items, mib(items * kA), bus, cards, static_cast<long long>(card_headroom_mib(bus)), hip_cache_mib);
    const HipDriver hip;
    const auto beside = [&](int b, size_t trunk, size_t slots) {
        const int d = device_on(b);
        if (d < 0 || !hip.select(d)) return;
        const CardRoom was = card_room(b);
        for (int i = 0; i < 32; ++i) (void)hip.get(trunk * MiB / 32);
        (void)hip.get(slots * kA);
        (void)hip.get(slots * kB);
        const CardRoom now = card_room(b);
        std::printf("  bus %d beside it: %+.0f MiB on the card, %+.0f shared, %.0f free\n", b, grew(now.used, was.used), grew(now.shared, was.shared), mib(now.free));
    };
    if (mode != "slab") beside(3, 6577, 1472), beside(6, 1612, 3162);
    (void)hip.select(dev);
    uint32_t* bad = static_cast<uint32_t*>(hip.get(4));
    if (!bad || hipMemset(bad, 0, 4) != hipSuccess) return 2;
    if (mode == "miss") {
        const CardRoom was = card_room(bus);
        void* two[2] = {hip.get(1882 * kA), hip.get(1882 * kB)};
        const uint64_t away = not_on_card(was, card_room(bus), 1882 * (kA + kB));
        std::printf("  two large blocks first: %.0f of %.0f MiB missed the card, filled at %.0f and %.0f GB/s\n", mib(away), mib(1882 * (kA + kB)), hip.fill_gbs(two[0], 1882 * kA), hip.fill_gbs(two[1], 1882 * kB));
        for (void* p : two) (void)hip.drop(p);
        Sleep(150);
    }
    const Seen start = say("start", bus);
    VramSlab s;
    double t = seconds();
    if (!s.open(dev, items, kA)) return std::printf("  not opened: %s\n", s.report().why.c_str()), 3;
    const Report& r = s.report();
    std::printf("  opened in %.0f ms: %zu slabs of %.0f MiB, landed %d, replaced %zu, %.0f MiB in RAM\n", (seconds() - t) * 1e3, r.slabs, mib(s.plan().bytes(0)), r.landed, r.replaced, mib(r.in_ram));
    double low = 1e9, sum = 0;
    int under = 0;
    for (int round = 0; round < 4; ++round)
        for (size_t i = 0; i < r.slabs; ++i) {
            const double g = hip.fill_gbs(s.at(s.plan().first(i)), s.plan().bytes(i));
            if (round) low = std::min(low, g), sum += g, under += g < 50;
        }
    const double mean = sum / double(3 * r.slabs);
    put<<<16384, 256>>>(s.view().base, s.view().table, s.view().shift, items);
    const double fill = read_gbs(s.size(), [&] { for (size_t i = 0; i < r.slabs; ++i) (void)hipMemsetAsync(s.at(s.plan().first(i)), 0, s.plan().bytes(i), nullptr); });
    put<<<16384, 256>>>(s.view().base, s.view().table, s.view().shift, items);
    const double read = read_gbs(s.size(), [&] { wrong<<<items, 256>>>(s.view().base, s.view().table, s.view().shift, items, bad); });
    uint32_t misses = ~0u;
    const hipError_t e = hipMemcpy(&misses, bad, 4, hipMemcpyDeviceToHost);
    std::printf("  fill %.1f GB/s over the whole; slab by slab mean %.1f, slowest %.1f, %d of %zu under 50\n  read through the table at %.1f GB/s, %u of %zu words wrong\n", fill, mean, low, under, 3 * r.slabs, read, misses, size_t(items) * kWords);
    if (mode == "flat")
        if (uint32_t* one = static_cast<uint32_t*>(hip.get(size_t(512) * kA))) {
            (void)hipMemset(one, 0, 512 * kA);
            uint32_t* sink = static_cast<uint32_t*>(hip.get(4));
            const double flat = read_gbs(512 * kA, [&] { wrong_flat<<<512, 256>>>(one, 512, sink); }), table = read_gbs(512 * kA, [&] { wrong<<<512, 256>>>(s.view().base, s.view().table, s.view().shift, 512, sink); });
            std::printf("  the first 512 items: %.1f GB/s from one block, %.1f through the table\n", flat, table);
            (void)hip.drop(sink);
            (void)hip.drop(one);
        }
    std::vector<uint32_t> back(kWords);
    int torn = 0, looked = 0;
    for (size_t i = 0; i < items; i += 37, ++looked) {
        torn += hipMemcpy(back.data(), s.at(i), kA, hipMemcpyDeviceToHost) != hipSuccess;
        for (uint32_t w = 0; w < kWords; w += 997) torn += back[w] != ((uint32_t(i) * 2654435761u) ^ (w * 40503u) ^ (w >> 7));
    }
    std::printf("  %d items copied back by the host's own address: %d wrong\n", looked, torn);
    const Seen full = say("filled", bus);
    const double shared = grew(full.card.shared, start.card.shared);
    std::printf("  cost: %.0f MiB of RAM, %.0f shared, %.0f commit\n", grew(start.ram, full.ram), shared, grew(start.commit, full.commit));
    const bool landed = r.landed;
    t = seconds();
    const bool clean = s.close();
    std::printf("  closed in %.0f ms, clean %d\n", (seconds() - t) * 1e3, clean);
    const Seen after = say("closed", bus);
    const bool again = s.open(dev, items, kA) && s.report().landed && s.close();
    const Seen last = say("and again", bus);
    const double kept = hip_cache_mib + 160;
    const bool ok = e == hipSuccess && misses == 0 && torn == 0 && landed && fill > 150 && shared < 256 && clean && again && grew(after.card.used, start.card.used) < kept && grew(last.card.used, start.card.used) < kept;
    std::printf("  %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok ? 0 : 10;
}
