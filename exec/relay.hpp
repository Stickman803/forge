#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __HIP__
#include "../core/full_layer.cuh"
#include "../core/transport.cuh"
#include <chrono>
#include <thread>
#define FORGE_RELAY __host__ __device__ __forceinline__
#else
#define FORGE_RELAY inline
#endif

namespace forge::relay {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 kLook = 64, kPayload = 3;
constexpr u32 kMaxTicks = 100000000u;

enum Why : u32 { kFine, kLate, kPeerStopped, kAlreadyDead };

struct Cell {
    u32 x, y, z, w;
};
struct Handoff {
    u32 read, tag, site, words, ticks, polls;
};

FORGE_RELAY constexpr u32 stir(u32 h, u32 v) {
    h = (h ^ v) * 0x9e3779b1u;
    return h ^ h >> 15;
}
FORGE_RELAY constexpr u32 cells_of(u32 words) { return (words + kPayload - 1) / kPayload; }

struct Seal {
    u32 base;
    FORGE_RELAY constexpr explicit Seal(const Handoff& h) : base(stir(stir(0x5bd1e995u, h.tag), h.site)) {}
    FORGE_RELAY constexpr u32 operator()(u32 at, u32 x, u32 y, u32 z) const { return stir(stir(stir(stir(base, at), x), y), z); }
};

template <class Mark = Seal, class Port>
FORGE_RELAY Why give(Port&& port, const Handoff& h, u32 first, u32 end, u32 step) {
    if (port.dead(h.read)) return kAlreadyDead;
    if (port.halted(h.read)) {
        port.fail(h.read, kPeerStopped, h.tag, h.site);
        return kPeerStopped;
    }
    const Mark mark(h);
    const auto word = [&](u32 i) { return i < h.words ? port.word(i) : 0u; };
#pragma nounroll
    for (u32 c = first; c < end; c += step) {
        const u32 x = word(c * kPayload), y = word(c * kPayload + 1), z = word(c * kPayload + 2);
        port.store(c, Cell{x, y, z, mark(c, x, y, z)});
    }
    return kFine;
}

template <class Mark = Seal, class Port>
FORGE_RELAY Why take(Port&& port, const Handoff& h, u32 first, u32 end, u32 step) {
    if (port.dead(h.read)) return kAlreadyDead;
    const Mark mark(h);
    const u64 from = port.now();
    u32 polls = 0;
#pragma nounroll
    for (u32 c = first; c < end; c += step) {
        Cell v = port.load(c);
#pragma nounroll
        while (v.w != mark(c, v.x, v.y, v.z)) {
            if (++polls % kLook == 0) {
                if (port.dead(h.read)) return kAlreadyDead;
                const Why why = port.halted(h.read) ? kPeerStopped : polls >= h.polls || port.now() - from > h.ticks ? kLate : kFine;
                if (why != kFine) {
                    port.fail(h.read, why, h.tag, h.site);
                    port.halt(h.read);
                    return why;
                }
            }
            port.nap();
            v = port.load(c);
        }
        const u32 got[kPayload] = {v.x, v.y, v.z};
#pragma unroll
        for (u32 i = 0; i < kPayload; ++i)
            if (c * kPayload + i < h.words) port.land(c * kPayload + i, got[i]);
    }
    return kFine;
}

struct Leg {
    enum Kind : u32 { Take, Work, Give } kind;
    u32 chunk, layer;
};
template <class F> bool run_legs(u32 card, u32 chunks, u32 layers, F&& run) {
    for (u32 c = card; c < chunks; c += 2)
        for (u32 l = 0; l < layers; ++l) {
            if (c && !run(Leg{Leg::Take, c - 1, l})) return false;
            if (!run(Leg{Leg::Work, c, l}) || !run(Leg{Leg::Give, c, l})) return false;
        }
    if (chunks && chunks % 2 == card)
        for (u32 l = 0; l < layers; ++l)
            if (!run(Leg{Leg::Take, chunks - 1, l})) return false;
    return true;
}

#ifdef __HIP__

struct CardPort {
    tp::V *rx, *rx_stop;
    tp::Tx tx, tx_stop;
    u32* ledger;
    const u32* from;
    u32* to;

    FORGE_FI bool dead(u32 read) const { return tp::ldl2(ledger) == read; }
    FORGE_FI bool halted(u32 read) const { return tp::ldv(rx_stop) == read; }
    FORGE_FI void halt(u32 read) const {
        tp::stv(rx_stop, read);
        tx_stop.store(read);
    }
    FORGE_FI void fail(u32 read, u32 why, u32 tag, u32 site) const {
        if (atomicExch(ledger, read) == read) return;
        ledger[1] = why;
        ledger[2] = tag;
        ledger[3] = site;
    }
    FORGE_FI u64 now() const { return tp::rtc(); }
    FORGE_FI void nap() const { __builtin_amdgcn_s_sleep(1); }
    FORGE_FI Cell load(u32 c) const {
        const tp::v4 v = tp::ld4(rx + (size_t) c * 4);
        return {v.x, v.y, v.z, v.w};
    }
    FORGE_FI void store(u32 c, Cell v) const { (tx + (size_t) c * 4).store(tp::v4{v.x, v.y, v.z, v.w}); }
    FORGE_FI u32 word(u32 i) const { return from[i]; }
    FORGE_FI void land(u32 i, u32 v) const { to[i] = v; }
};
static_assert(kPayload * 4 == tp::kCellPayloadBytes && sizeof(Cell) == tp::kCellBytes);
static_assert(kMaxTicks == 1000000u * tp::kTicksPerUs && tp::kWait.ticks <= kMaxTicks);

constexpr u32 kTeam = 256;
FORGE_RELAY constexpr u32 groups_for(u32 words) {
    if (words <= tp::kTaggedLimit / 4) return (words + 1023) / 1024;
    const u32 groups = (words + 3071) / 3072;
    return groups > tp::kMaxGroups ? tp::kMaxGroups : groups;
}
constexpr u32 flag_words = tp::kMaxGroups * tp::kFlagStride;

template <class Source>
FORGE_FI void push_bulk(tp::Tx tx, tp::Tx flags, u32 tag, u32 words, u32 g, u32 groups, Source src) {
    for (u32 i = (g * kTeam + threadIdx.x) * 4; i < words; i += groups * kTeam * 4)
        (tx + i).store(src(i));
    FENCE;
    __syncthreads();
    if (!threadIdx.x) (flags + g * tp::kFlagStride).store(tag);
}

FORGE_FI bool ready(const CardPort& p, const Handoff& h, tp::V* flag) {
    const u64 start = tp::rtc();
    for (u32 i = 1; tp::ldv(flag) != h.tag; ++i) {
        if (i % kLook == 0) {
            if (p.dead(h.read)) return false;
            const Why why = p.halted(h.read) ? kPeerStopped : i >= h.polls || tp::rtc() - start > h.ticks ? kLate : kFine;
            if (why != kFine) {
                p.fail(h.read, why, h.tag, h.site);
                p.halt(h.read);
                return false;
            }
        }
        p.nap();
    }
    return true;
}

template <class Sink>
FORGE_FI bool pull_bulk(const CardPort& p, const Handoff& h, tp::V* flags, u32 g, u32 groups, tp::LV* stop, Sink sink) {
    if (!threadIdx.x) *stop = !ready(p, h, flags + g * tp::kFlagStride);
    __syncthreads();
    if (*stop) return false;
    const u32 step = groups * kTeam * 4;
    u32 i = (g * kTeam + threadIdx.x) * 4;
    for (; i + 2 * step < h.words; i += 3 * step) {
        tp::v4 a, b, c;
        asm volatile("global_load_dwordx4 %0, %3, off glc slc dlc\n\t"
                     "global_load_dwordx4 %1, %4, off glc slc dlc\n\t"
                     "global_load_dwordx4 %2, %5, off glc slc dlc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(a), "=&v"(b), "=&v"(c)
                     : "v"(p.rx + i), "v"(p.rx + i + step), "v"(p.rx + i + 2 * step) : "memory");
        sink(i, a);
        sink(i + step, b);
        sink(i + 2 * step, c);
    }
    for (; i < h.words; i += step) sink(i, tp::ld4(p.rx + i));
    return true;
}

FORGE_FI bool give_job(u32 job, u32 jobs, tp::LV* skip, const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger,
                       u32 read, u32 tag, u32 site, u32 words, u32 flags) {
    const CardPort p{nullptr, rx_stop, tp::Tx(tx), {}, ledger, payload, nullptr};
    bool sent = true;
    if (!flags) {
        sent = give(p, Handoff{read, tag, site, words, 0, 0}, job * kTeam + threadIdx.x, cells_of(words), jobs * kTeam) == kFine;
    } else {
        if (!threadIdx.x) {
            const bool no = p.dead(read) || p.halted(read);
            *skip = no;
            if (no) p.fail(read, kPeerStopped, tag, site);
        }
        __syncthreads();
        if (*skip) return false;
        push_bulk(p.tx, p.tx + flags, tag, words, job, jobs, [&](u32 i) {
            return tp::v4{payload[i], i + 1 < words ? payload[i+1] : 0, i + 2 < words ? payload[i+2] : 0,
                          i + 3 < words ? payload[i+3] : 0};
        });
    }
    FENCE;
    return sent;
}

__global__ void __launch_bounds__(kTeam) give_cells(const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger,
                                                    u32 read, u32 tag, u32 site, u32 words, u32 flags) {
    __shared__ u32 skip;
    (void) give_job(blockIdx.x, gridDim.x, (tp::LV*) &skip, payload, tx, rx_stop, ledger, read, tag, site, words, flags);
}

FORGE_FI bool take_job(u32 job, u32 jobs, tp::LV* stop, tp::V* rx, tp::V* rx_stop, tp::V* tx_stop, u32* ledger, u32* landing,
                       u32 read, u32 tag, u32 site, u32 words, u32 ticks, u32 polls, u32 flags) {
    const CardPort p{rx, rx_stop, {}, tp::Tx(tx_stop), ledger, nullptr, landing};
    const Handoff h{read, tag, site, words, ticks, polls};
    bool whole = true;
    if (!flags) {
        whole = take(p, h, job * kTeam + threadIdx.x, cells_of(words), jobs * kTeam) == kFine;
    } else {
        whole = pull_bulk(p, h, rx + flags, job, jobs, stop, [&](u32 i, tp::v4 x) {
#pragma unroll
            for (u32 j = 0; j < 4; ++j)
                if (i + j < words) landing[i + j] = x[j];
        });
    }
    FENCE;
    return whole;
}

__global__ void __launch_bounds__(kTeam) take_cells(tp::V* rx, tp::V* rx_stop, tp::V* tx_stop, u32* ledger, u32* landing,
                                                    u32 read, u32 tag, u32 site, u32 words, u32 ticks, u32 polls, u32 flags) {
    __shared__ u32 stop;
    (void) take_job(blockIdx.x, gridDim.x, (tp::LV*) &stop, rx, rx_stop, tx_stop, ledger, landing, read, tag, site, words, ticks, polls, flags);
}

__global__ void __launch_bounds__(32) note_end(const u32* four, tp::V* out, u32 key) {
    if (threadIdx.x) return;
    for (u32 i = 0; i < 4; ++i) tp::stv(out + i, four[i]);
    FENCE;
    tp::stv(out + 4, key);
}

struct Card {
    int device = 0;
    hipStream_t stream = nullptr;
    u32* ledger = nullptr;
};
struct Verdict {
    bool known = false, ok = false;
    u32 why = kFine, chunk = 0, site = 0;
};

class Relay {
public:
    bool open(Card one, Card two, u32 sites, size_t most_bytes, u32 ring = 0) {
        if (!close() || !sites || !most_bytes || most_bytes % 4 || most_bytes > UINT32_MAX) return false;
        if (ring && ring < sites - 1) {
            ring_ = ring;
            laps_ = (sites + ring - 2) / ring;
        } else {
            ring_ = sites;
            laps_ = 1;
        }
        const u32 slots = laps_ > 1 ? ring_ + 1 : sites;
        sites_ = sites;
        most_ = (u32) (most_bytes / 4);
        const size_t small = most_bytes < tp::kTaggedLimit ? most_bytes : tp::kTaggedLimit;
        const size_t raw = (most_bytes + 4095) & ~size_t(4095);
        const size_t tagged = tp::slot_bytes_for(small);
        const size_t direct = (raw > tagged ? raw : tagged) / 4 + flag_words, mapped = tp::slot_bytes_for(most_bytes) / 4;
        if (direct > SIZE_MAX / 4 / slots || mapped > SIZE_MAX / 4 / slots ||
            !channel_.open(one.device, two.device, 4 * slots * direct, 4 * slots * mapped)) return false;
        stride_ = channel_.direct() ? direct : mapped;
        cards_[0] = one;
        cards_[1] = two;
        cards_[0].ledger = cards_[1].ledger = nullptr;
        for (Card& c : cards_) {
            if (hipSetDevice(c.device) != hipSuccess || hipMalloc((void**) &c.ledger, 16) != hipSuccess || hipMemset(c.ledger, 0, 16) != hipSuccess) {
                close();
                return false;
            }
        }
        for (const Card& c : cards_)
            if (!channel_.keep(c.device, c.ledger)) {
                close();
                return false;
            }
        return true;
    }
    const tp::PeerChannel& channel() const { return channel_; }
    bool settle(u32 most_ms = 10000) {
        const auto from = std::chrono::steady_clock::now(), until = from + std::chrono::milliseconds(most_ms), doze = from + std::chrono::milliseconds(3);
        for (;;) {
            bool done = true;
            for (const Card& c : cards_) {
                if (hipSetDevice(c.device) != hipSuccess) return false;
                const auto e = hipStreamQuery(c.stream);
                if (e != hipSuccess && e != hipErrorNotReady) return false;
                done &= e == hipSuccess;
            }
            if (done) return true;
            const auto now = std::chrono::steady_clock::now();
            if (now > until) return false;
            if (now > doze) std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    bool close() {
        if (cards_[0].ledger && cards_[1].ledger && !settle()) return false;
        for (Card& c : cards_) {
            if (c.ledger) {
                (void) hipSetDevice(c.device);
                (void) hipFree(c.ledger);
                c.ledger = nullptr;
            }
        }
        channel_.close();
        read_ = 0;
        return true;
    }
    bool begin(u32 chunks, u32 wait_us, u32 polls = tp::kWait.polls) {
        polls_ = polls;
        if (!cards_[0].ledger || !settle()) return false;
        ticks_ = wait_us < kMaxTicks / tp::kTicksPerUs ? wait_us * tp::kTicksPerUs : kMaxTicks;
        read_ = channel_.reserve(chunks * laps_);
        if (!read_) return false;
        chunks_ = chunks;
        return true;
    }
    bool begin_behind(u32 chunks, u32 wait_us, u32 polls = tp::kWait.polls) {
        if (!cards_[0].ledger) return false;
        if (channel_.rolls(chunks * laps_)) return begin(chunks, wait_us, polls);
        polls_ = polls;
        const u32 was = read_;
        ticks_ = wait_us < kMaxTicks / tp::kTicksPerUs ? wait_us * tp::kTicksPerUs : kMaxTicks;
        read_ = channel_.reserve(chunks * laps_);
        chunks_ = chunks;
        return read_ > was;
    }
    bool note(int card, tp::V* out, u32 key) {
        const Card& c = cards_[card];
        if (hipSetDevice(c.device) != hipSuccess) return false;
        layer::Launch run{c.stream};
        run(1, 32, note_end, c.ledger, out, key);
        return run.status == hipSuccess;
    }
    u32 read() const { return read_; }
    const u32* ledger(int card) const { return cards_[card].ledger; }
    void notes(u32 (&to)[2][4]) const {
        for (int c = 0; c < 2; ++c)
            if (hipSetDevice(cards_[c].device) == hipSuccess) (void) hipMemcpy(to[c], cards_[c].ledger, 16, hipMemcpyDeviceToHost);
    }
    static Verdict judge(const u32* one, const u32* two, u32 read) {
        Verdict v;
        v.known = true;
        for (const u32* note : {one, two})
            if (note[0] == read && (v.why == kFine || v.why == kPeerStopped)) {
                v.why = note[1];
                v.chunk = note[2] - read;
                v.site = note[3];
            }
        v.ok = v.why == kFine;
        return v;
    }
    template <class Run> bool give(Run&& run, int card, u32 chunk, u32 site, const u32* payload, u32 words) const {
        if (!fits(card, chunk, site, words) || !payload) return false;
        const Card& c = cards_[card];
        const auto& e = channel_[card];
        run(groups_for(words), kTeam, give_cells, payload, (e.tx + slot(site) * stride_).argument(), e.rx_stop,
            c.ledger, read_, tag(chunk, site), site, words, flags(words));
        return true;
    }
    bool give(int card, u32 chunk, u32 site, const u32* payload, u32 words) {
        if ((unsigned) card > 1 || hipSetDevice(cards_[card].device) != hipSuccess) return false;
        layer::Launch run{cards_[card].stream};
        return give(run, card, chunk, site, payload, words) && run.status == hipSuccess;
    }
    template <class Run> bool take(Run&& run, int card, u32 chunk, u32 site, u32* landing, u32 words) const {
        if ((unsigned) card > 1 || !fits(1 - card, chunk, site, words) || !landing) return false;
        const Card& c = cards_[card];
        const auto& e = channel_[card];
        run(groups_for(words), kTeam, take_cells, e.rx + slot(site) * stride_, e.rx_stop, e.tx_stop.argument(), c.ledger,
            landing, read_, tag(chunk, site), site, words, ticks_, polls_, flags(words));
        return true;
    }
    bool take(int card, u32 chunk, u32 site, u32* landing, u32 words) {
        if ((unsigned) card > 1 || hipSetDevice(cards_[card].device) != hipSuccess) return false;
        layer::Launch run{cards_[card].stream};
        return take(run, card, chunk, site, landing, words) && run.status == hipSuccess;
    }
    Verdict verdict() {
        Verdict v;
        if (!settle()) return v;
        for (const Card& c : cards_) {
            u32 note[4] = {};
            if (hipSetDevice(c.device) != hipSuccess || hipMemcpy(note, c.ledger, 16, hipMemcpyDeviceToHost) != hipSuccess) return {};
            if (note[0] == read_ && (v.why == kFine || v.why == kPeerStopped)) {
                v.why = note[1];
                v.chunk = note[2] - read_;
                v.site = note[3];
            }
        }
        v.known = true;
        v.ok = v.why == kFine;
        return v;
    }

private:
    u32 slot(u32 site) const { return laps_ > 1 && site + 1 == sites_ ? ring_ : site % ring_; }
    u32 tag(u32 chunk, u32 site) const { return read_ + chunk + chunks_ * (laps_ > 1 && site + 1 == sites_ ? 0 : site / ring_); }
    bool fits(int from, u32 chunk, u32 site, u32 words) const {
        return read_ && (int) (chunk & 1u) == from && chunk < chunks_ && site < sites_ && words > 0 && words <= most_;
    }
    u32 flags(u32 words) const {
        return tp::mode_for(words * 4, channel_.direct()) == tp::kModeBulkPeer ? (u32) (stride_ - flag_words) : 0;
    }
    tp::PeerChannel channel_;
    Card cards_[2];
    size_t stride_ = 0;
    u32 sites_ = 0, ring_ = 1, laps_ = 1, most_ = 0, read_ = 0, chunks_ = 0, ticks_ = 0, polls_ = tp::kWait.polls;
};

#endif

}
