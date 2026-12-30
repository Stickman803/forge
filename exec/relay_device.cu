#include "relay.hpp"
#include "../core/bus_select.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>

namespace forge::relay {

constexpr u32 kRounds = 300, kWarm = 19, kReps = 5, kGroups = 40;
constexpr u32 kWords = 1 << 18, kStream = 1 << 25;
constexpr u32 kStride = kWords + flag_words;

FORGE_RELAY constexpr u32 value(u32 tag, u32 i) {
    return i * 2654435761u ^ (tag * 40503u + 77u);
}

struct CheckPort : CardPort {
    u32 tag, side;
    u32* wrong;
    FORGE_FI u32 word(u32 i) const { return value(tag, i) ^ side; }
    FORGE_FI void land(u32 i, u32 x) const { *wrong += x != ~word(i); }
};

__global__ void __launch_bounds__(kTeam) duplex(const uint4* stream, tp::V* rx, tp::V* tx, tp::V* rx_stop,
                                                tp::V* tx_stop, tp::V* tap, u32* res, u32 read, u32 words, u32 side) {
    const u32 g = blockIdx.x, t = threadIdx.x, groups = groups_for(words);
    __shared__ u32 stuck;
    if (!t) stuck = 0;
    __syncthreads();
    u32 target = 0, wrong = 0, at = g * kTeam + t;
    u64 start = 0;
    tp::v4 sum{};
    const auto meet = [&] {
        __syncthreads();
        if (!t) {
            target += kGroups;
            atomicAdd(res + 4, 1u);
            u32 polls = 0;
            while (tp::ldl2(res + 4) < target) {
                if (++polls >= tp::kWait.polls) {
                    stuck = 1;
                    break;
                }
            }
        }
        __syncthreads();
    };
    for (u32 i = 0; i < kRounds; ++i) {
        if (i == kWarm && !g && !t) start = tp::rtc();
        const u32 tag = read + i, offset = (i & 1) * kStride;
        const u64 end = tp::rtc() + 30 * tp::kTicksPerUs;
        if (g == kGroups - 1) {
            if (!t) tp::tap_before(tp::Tx(tap), end, tag);
            while (tp::rtc() < end) __builtin_amdgcn_s_sleep(1);
        } else do {
            sum ^= __builtin_bit_cast(tp::v4, stream[at & (kStream - 1)]);
            at += kGroups * kTeam;
        } while (tp::rtc() < end);
        meet();
        if (stuck) break;
        const CheckPort p{{rx + offset, rx_stop, tp::Tx(tx + offset), tp::Tx(tx_stop), res, nullptr, nullptr}, tag, side, &wrong};
        const Handoff h{read, tag, 0, words, tp::kWait.ticks, tp::kWait.polls};
        if (tp::mode_for(words * 4, true) == tp::kModeTagged) {
            if (g < groups) give(p, h, g * kTeam + t, cells_of(words), groups * kTeam);
            else if (g < 2 * groups) take(p, h, (g - groups) * kTeam + t, cells_of(words), groups * kTeam);
        } else if (g < groups) {
            push_bulk(p.tx, p.tx + kWords, tag, words, g, groups, [&](u32 j) {
                const u32 x = p.word(j);
                return tp::v4{x, x + 1, x + 2, x + 3};
            });
        } else if (g < 2 * groups) {
            pull_bulk(p, h, p.rx + kWords, g - groups, groups, (tp::LV*) &stuck, [&](u32 j, tp::v4 v) {
                const u32 x = ~p.word(j);
                wrong += (v.x != x) + (v.y != x + 1) + (v.z != x + 2) + (v.w != x + 3);
            });
        }
        meet();
        if (stuck || tp::ldl2(res) == read) break;
        if (!g && !t && i + 1 == kRounds) res[5] = (u32) (tp::rtc() - start);
    }
    if (wrong) atomicAdd(res + 6, wrong);
    if (!t && stuck) atomicAdd(res + 7, 1u);
    if (sum.x + sum.y + sum.z + sum.w == 1234567u) atomicAdd(res + 8, 1u);
}

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAILED %s\n", what);
        std::fflush(stdout);
        std::_Exit(1);
    }
}
void hip(hipError_t e) { check(e == hipSuccess, hipGetErrorName(e)); }

void smoke(Card (&card)[2], u32* (&data)[2]) {
    Relay wire;
    check(wire.open(card[0], card[1], 2, kWords * 4), "relay open");
    check(wire.channel().direct() && !wire.channel().pinned_bytes(), "direct VRAM transport required");
    std::vector<u32> host(kWords), got(kWords);
    check(wire.begin(2, 100) && wire.take(1, 0, 1, data[1], 8193), "missing send");
    check(wire.settle() && wire.give(0, 0, 1, data[0], 8193), "stop propagation");
    const auto lost = wire.verdict();
    check(lost.known && !lost.ok && lost.why == kLate && lost.site == 1, "late verdict");
    u32 stop[2]{};
    for (int i : {0, 1}) {
        hip(hipSetDevice(card[i].device));
        hip(hipMemcpy(stop + i, (const void*) wire.channel()[i].rx_stop, 4, hipMemcpyDeviceToHost));
    }
    check(stop[0] && stop[0] == stop[1], "split stop words");
    for (u32 words : {1u, 1024u, 3072u, 8192u, 8193u, 24579u, kWords}) {
        for (u32 j = 0; j < words; ++j) host[j] = value(words, j);
        hip(hipSetDevice(card[0].device));
        hip(hipMemcpy(data[0], host.data(), 4 * words, hipMemcpyHostToDevice));
        hip(hipSetDevice(card[1].device));
        hip(hipMemset(data[1], 0, words * 4));
        hip(hipDeviceSynchronize());
        check(wire.begin(4, 200000), "begin");
        for (u32 chunk = 0; chunk < 4; ++chunk) {
            const int from = chunk & 1;
            check(wire.give(from, chunk, 1, data[from], words) && wire.take(1-from, chunk, 1, data[1-from], words), "enqueue");
        }
        check(wire.verdict().ok, "stream round trip");
        for (int i : {0, 1}) {
            hip(hipSetDevice(card[i].device));
            hip(hipMemcpy(got.data(), data[i], words * 4, hipMemcpyDeviceToHost));
            const auto bad = std::mismatch(got.begin(), got.begin() + words, host.begin());
            if (bad.first != got.begin() + words) {
                u32 wrong = 0, zero = 0;
                for (u32 j = 0; j < words; ++j) wrong += got[j] != host[j], zero += got[j] != host[j] && !got[j];
                std::printf("card=%d words=%u wrong=%u zero=%u first=%u got=%08x want=%08x\n", i, words, wrong, zero,
                            (u32) (bad.first - got.begin()), *bad.first, *bad.second);
                check(false, "stream payload");
            }
        }
    }
    check(wire.close(), "relay close");
    std::puts("stream relay OK, split stop/timeout/recovery OK, 1..262144 words including 8192/8193");
}

int bench() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bus::Card gpu[2];
    bus::select({3, 6}, gpu);
    Card card[2];
    u32 *res[2], *data[2];
    uint4* stream[2];
    for (int i : {0, 1}) {
        bus::bind(gpu[i]);
        card[i].device = gpu[i].dev;
        hip(hipStreamCreateWithFlags(&card[i].stream, hipStreamNonBlocking));
        hip(hipMalloc((void**) &data[i], kWords * 4));
        hip(hipMalloc((void**) &res[i], 64));
        hip(hipMalloc((void**) &stream[i], kStream * 16));
        hip(hipMemset(stream[i], 17, kStream * 16));
    }
    tp::PeerChannel wire;
    check(wire.open(card[0].device, card[1].device, 2 * kStride * 4), "open");
    for (int i : {0, 1})
        check(wire.keep(card[i].device, res[i]), "keep ledger");
    std::printf("bus 3 <-> 6 direct=%d pinned_bytes=%zu work=30 us tap=6 us rounds=%u warm=%u reps=%u\n",
                wire.direct(), wire.pinned_bytes(), kRounds, kWarm, kReps);
    check(wire.direct() && !wire.pinned_bytes(), "direct VRAM required");
    std::array<double, kReps> base{};
    for (u32 kb : {0u, 4u, 12u, 24u, 32u, 48u, 96u, 192u, 384u, 1024u}) {
        std::array<double, kReps> times{};
        const u32 words = kb * 256;
        for (u32 rep = 0; rep < kReps; ++rep) {
            const u32 read = wire.reserve(kRounds);
            for (int i : {1, 0}) {
                hip(hipSetDevice(card[i].device));
                hip(hipMemsetAsync(res[i], 0, 64, card[i].stream));
                const auto& e = wire[i];
                layer::Launch run{card[i].stream};
                run(kGroups, kTeam, duplex, stream[i], e.rx, e.tx.argument(), e.rx_stop, e.tx_stop.argument(),
                    e.tap_word.argument(), res[i], read, words, i ? ~0u : 0u);
                hip(run.status);
                const auto status = hipStreamQuery(card[i].stream);
                if (status != hipErrorNotReady) hip(status);
            }
            for (int i : {0, 1}) {
                hip(hipSetDevice(card[i].device));
                hip(hipStreamSynchronize(card[i].stream));
                u32 note[9]{};
                hip(hipMemcpy(note, res[i], sizeof(note), hipMemcpyDeviceToHost));
                if (note[0] || !note[5] || note[6] || note[7] || note[4] != kGroups * kRounds * 2) {
                    std::printf("card=%d KiB=%u rep=%u why=%u round=%u joined=%u wrong=%u stuck=%u\n",
                                i, kb, rep, note[1], note[2]-read, note[4], note[6], note[7]);
                    check(false, "duplex");
                }
                if (!i) times[rep] = note[5] / (double) tp::kTicksPerUs / (kRounds - kWarm);
            }
        }
        std::sort(times.begin(), times.end());
        if (!kb) base = times;
        std::printf("%4u KiB/way %-6s layer_median=%.3f us swap_median=%.3f us best_minus_best=%.3f us range=[%.3f,%.3f] wrong=0 stuck=0\n",
                    kb, !kb ? "none" : tp::mode_for(kb * 1024, true) == tp::kModeTagged ? "tagged" : "bulk",
                    times[2], times[2]-base[2], times[0]-base[0], times[0]-base[2], times[4]-base[2]);
    }
    wire.close();
    smoke(card, data);
    for (int i : {0, 1}) {
        hip(hipSetDevice(card[i].device));
        hip(hipFree(res[i]));
        hip(hipFree(data[i]));
        hip(hipFree(stream[i]));
        hip(hipStreamDestroy(card[i].stream));
    }
    std::puts("PEER_CHECK OK");
    return 0;
}
}

int main() { return forge::relay::bench(); }
