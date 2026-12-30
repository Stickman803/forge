#include <random>

#include "store.hpp"

#include <psapi.h>

#define API extern "C" __declspec(dllexport)

namespace bp = forge::bitplane;

template <class Fn>
void with(int format, Fn&& fn) {
    if (format == 0) fn.template operator()<bp::Mxfp4>();
    if (format == 1) fn.template operator()<bp::Q4_0>();
    if (format == 2) fn.template operator()<bp::Q4_K>();
    if (format == 3) fn.template operator()<bp::Iq4Xs>();
}

template <class F>
bp::Source source(const uint8_t* codes, const uint8_t* aux) {
    return aux ? bp::separate<F>(codes, aux) : bp::interleaved<F>(codes);
}

static bp::Planes planes(const uint8_t* a, const uint8_t* b, const uint8_t* aux, const int8_t* level) { return {a, b, aux, {level[0], level[1], level[2], level[3]}}; }

API void bp_split(int format, const uint8_t* codes, const uint8_t* src_aux, size_t weights, uint8_t* a, uint8_t* b, uint8_t* aux, int8_t* level) {
    with(format, [&]<class F>() {
        bp::split<F>(source<F>(codes, src_aux), weights, a, b, aux);
        bp::find_levels<F>(a, b, aux, weights, level);
    });
}

API void bp_join(int format, const uint8_t* a, const uint8_t* b, const uint8_t* aux, size_t weights, uint8_t* codes, uint8_t* dst_aux) {
    with(format, [&]<class F>() { bp::join<F>(a, b, aux, weights, source<F>(codes, dst_aux)); });
}

API void bp_source_dots(int format, const uint8_t* codes, const uint8_t* src_aux, size_t weights, const int8_t* x, int32_t* out) {
    with(format, [&]<class F>() { bp::source_dots<F>(source<F>(codes, src_aux), weights, x, out); });
}

API void bp_plane_dots(int format, int mode, const uint8_t* a, const uint8_t* b, const int8_t* level, size_t weights, const int8_t* x, int32_t* out) {
    const bp::Planes p = planes(a, b, nullptr, level);
    with(format, [&]<class F>() {
        if (mode == 0) bp::plane_dots<F, bp::Mode::A>(p, weights, x, out);
        if (mode == 1) bp::plane_dots<F, bp::Mode::B>(p, weights, x, out);
        if (mode == 2) bp::plane_dots<F, bp::Mode::AB>(p, weights, x, out);
    });
}

API void bp_gemv(int format, int mode, const uint8_t* a, const uint8_t* b, const uint8_t* aux, const int8_t* level, size_t cols, const uint32_t* rows, size_t first, size_t last, int tokens, const int8_t* x, const float* gain, float* y, size_t y_stride) {
    const bp::Planes p = planes(a, b, aux, level);
    with(format, [&]<class F>() {
        const bp::Input<F> in(x, tokens, cols, cols, gain);
        if (mode == 0) bp::gemv<F, bp::Mode::A>(p, in, rows, first, last, y, y_stride);
        if (mode == 2) bp::gemv<F, bp::Mode::AB>(p, in, rows, first, last, y, y_stride);
    });
}

API void bp_want_both(const float* weight, size_t n, float cut, uint8_t* both) { bp::want_both(weight, n, cut, both); }

API void* pool_new(int n, const int* order, int cards, const int* slots, const int* swaps, int planes, const int* ram, int spare, int admit, int halve) {
    std::vector<forge::Card> c;
    for (int i = 0; i < cards; ++i) c.push_back({slots[i], swaps[i]});
    return new forge::ExpertPool({order, size_t(n)}, c, {ram, size_t(planes)}, spare, admit, halve);
}
API void pool_free(void* p) { delete static_cast<forge::ExpertPool*>(p); }
API void pool_landed(void* p, int id, int down, int up) { static_cast<forge::ExpertPool*>(p)->landed(id, down, up); }
API void pool_done(void* p, int stage) { static_cast<forge::ExpertPool*>(p)->done(stage); }

API int pool_begin(void* p, int* swaps, int* changed, int* n_changed) {
    forge::ExpertPool& pool = *static_cast<forge::ExpertPool*>(p);
    int n = 0;
    for (const forge::Swap& s : pool.begin_step()) std::memcpy(swaps + 9 * n++, &s, sizeof s);
    *n_changed = int(pool.changed().size());
    std::copy(pool.changed().begin(), pool.changed().end(), changed);
    return n;
}

API int pool_serve(void* p, const int* experts, int n, const uint8_t* both, int stage, int* reads, int* waits, int* n_waits) {
    forge::ExpertPool& pool = *static_cast<forge::ExpertPool*>(p);
    const auto r = pool.serve({experts, size_t(n)}, both, stage);
    std::memcpy(reads, r.data(), r.size() * sizeof(forge::Read));
    *n_waits = int(pool.waits().size());
    std::copy(pool.waits().begin(), pool.waits().end(), waits);
    return int(r.size());
}

API int pool_resize(void* p, int slots, int plane, int* out) {
    const std::vector<int> v = static_cast<forge::ExpertPool*>(p)->resize_ram(slots, plane);
    std::copy(v.begin(), v.end(), out);
    return int(v.size());
}

API int pool_fill(void* p, int limit, int plane, int* out) {
    const std::vector<forge::Read> v = static_cast<forge::ExpertPool*>(p)->fill(limit, plane);
    std::memcpy(out, v.data(), v.size() * sizeof(forge::Read));
    return int(v.size());
}

API void pool_state(void* p, int* place, int* card_slot, int* ram, int64_t* stamp) {
    const forge::ExpertPool& pool = *static_cast<forge::ExpertPool*>(p);
    const int n = pool.experts();
    for (int e = 0; e < n; ++e) {
        place[e] = pool.place(e);
        card_slot[e] = pool.card_slot(e);
        for (int k = 0; k < pool.planes(); ++k) {
            ram[k * n + e] = pool.ram_slot(e, k);
            stamp[k * n + e] = pool.stamp(e, k);
        }
    }
}

API void lock_follow(int planes, const int64_t* bytes, const int* most, const int* least, const double* mix, int64_t reserve, int64_t slack, int64_t avail, const int* have, int starting, int* out) {
    forge::RamLock lock{planes, {bytes[0], bytes[1]}, {most[0], most[1]}, {least[0], least[1]}, {mix[0], mix[1]}, reserve, slack};
    const forge::Slots n = starting ? lock.start(avail) : lock.follow(avail, {have[0], have[1]});
    out[0] = n[0];
    out[1] = n[1];
}

API int64_t free_ram() { return forge::free_ram(); }

API int arena_probe(size_t slot_bytes, int slots, int64_t* seen) {
    const int64_t before = forge::free_ram();
    forge::Arena arena(slot_bytes, slots);
    std::vector<int> all(static_cast<size_t>(slots));
    for (int i = 0; i < slots; ++i) all[i] = i;
    const int held = int(arena.open(all));
    for (int i = 0; i < held; ++i) std::memset(arena.at(i), i, slot_bytes);
    seen[0] = before - forge::free_ram();
    MEMORY_BASIC_INFORMATION info{};
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> page(size_t(held) * slot_bytes / 4096);
    for (size_t i = 0; i < page.size(); ++i) page[i].VirtualAddress = arena.at(0) + 4096 * i;
    QueryWorkingSetEx(GetCurrentProcess(), page.data(), DWORD(page.size() * sizeof page[0]));
    seen[1] = std::count_if(page.begin(), page.end(), [](const auto& p) { return p.VirtualAttributes.Valid && p.VirtualAttributes.Locked; });
    all.resize(size_t(held));
    arena.close(all);
    VirtualQuery(arena.at(0), &info, sizeof info);
    seen[2] = info.State == MEM_RESERVE;
    seen[3] = arena.held();
    return held;
}

class FakeCards : public forge::Mover {
  public:
    FakeCards(std::span<const forge::Card> cards, size_t a, size_t b, uint32_t seed, int slow_upload = 0) : size_{a, b}, random_(seed), slow_upload_(slow_upload) {
        for (const forge::Card& c : cards) memory_.emplace_back(size_t(c.slots) * (a + b));
    }

    const uint8_t* at(int card, int slot, int p) { return memory_[size_t(card) - 1].data() + size_t(slot) * (size_[0] + size_[1]) + (p ? size_[0] : 0); }

    void seed(int card, int slot, const uint8_t* const plane[2]) override {
        for (int p = 0; p < 2; ++p)
            if (plane[p]) std::memcpy(const_cast<uint8_t*>(at(card, slot, p)), plane[p], size_[p]);
    }

    void start(const forge::Swap& s, uint8_t* const to[2], const uint8_t* const from[2]) override {
        for (int p = 0; p < 2; ++p)
            if (to[p]) std::memset(to[p], 0xEE, size_[p]);
        const int down = int(random_() % 40), up = int(random_() % 60);
        flights_.push_back({s, {to[0], to[1]}, {from[0], from[1]}, down, slow_upload_ && s.id % 3 == 0 ? slow_upload_ : up, 0});
    }

    int landed(int id) override {
        for (Flight& f : flights_) {
            if (f.swap.id != id) continue;
            if (!(f.state & OLD_IN_RAM) && f.down-- <= 0) {
                for (int p = 0; p < 2; ++p)
                    if (f.to[p]) std::memcpy(f.to[p], at(f.swap.card, f.swap.slot, p), size_[p]);
                f.state |= OLD_IN_RAM;
            } else if (f.state & OLD_IN_RAM && !(f.state & NEW_ON_CARD) && f.up-- <= 0) {
                for (int p = 0; p < 2; ++p)
                    if (f.from[p]) std::memcpy(const_cast<uint8_t*>(at(f.swap.card, f.swap.slot, p)), f.from[p], size_[p]);
                f.state |= NEW_ON_CARD;
            }
            return f.state;
        }
        return OLD_IN_RAM | NEW_ON_CARD;
    }

  private:
    struct Flight {
        forge::Swap swap;
        uint8_t* to[2];
        const uint8_t* from[2];
        int down, up, state;
    };
    size_t size_[2];
    std::mt19937 random_;
    int slow_upload_;
    std::vector<std::vector<uint8_t>> memory_;
    std::vector<Flight> flights_;
};

static bool holds(const uint8_t* at, size_t bytes, int expert, int plane) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(at);
    for (size_t i = 0; i < bytes / 4; i += 97)
        if (w[i] != uint32_t(expert) * 1000003u + uint32_t(plane) * 500009u + uint32_t(i)) return false;
    return true;
}

API int store_soak(const wchar_t* file, const int* order, int n, int cards, const int* slots, const int* swaps, int steps, int layers, int picks, int stages, uint32_t seed, int64_t reserve, int64_t slack, int64_t total, const int64_t* others, int slow_upload, int64_t* seen, char* why) {
    try {
        std::vector<forge::Card> card;
        for (int i = 0; i < cards; ++i) card.push_back({slots[i], swaps[i]});
        forge::bitplane::Head head{};
        FILE* f = _wfopen(file, L"rb");
        const bool ok = f && fread(&head, sizeof head, 1, f) == 1;
        if (f) fclose(f);
        if (!ok) throw std::runtime_error("no test file");
        FakeCards fake(card, size_t(head.a_stride), size_t(head.b_stride), seed, slow_upload);
        std::atomic<int64_t> used{others[0]};
        std::atomic<const forge::Store*> live{nullptr};
        forge::Setup set;
        set.file = file;
        set.hottest_first.assign(order, order + n);
        set.cards = card;
        set.picks = picks;
        set.stages = stages;
        set.spare = 4;
        set.halve = 16;
        set.watch_ms = 1;
        set.reserve = reserve;
        set.slack = slack;
        set.free = [&] {
            const forge::Store* s = live.load();
            return total - used.load() - (s ? s->locked() : 0);
        };
        forge::Store store(set, fake);
        live = &store;
        std::mt19937 random(seed);
        std::vector<int> place(size_t(n), 0);
        const auto note = [&](const forge::Home& h) { place[h.expert] = h.card > 0 ? h.card << 20 | h.slot : 0; };
        for (const forge::Home& h : store.homes()) note(h);
        const int64_t least = store.lock().least[0] * store.lock().plane_bytes[0] + store.lock().least[1] * store.lock().plane_bytes[1];
        std::vector<std::vector<forge::Spot>> spots(static_cast<size_t>(stages), std::vector<forge::Spot>(static_cast<size_t>(picks)));
        std::vector<std::vector<int>> want(static_cast<size_t>(stages), std::vector<int>(static_cast<size_t>(picks)));
        std::vector<std::vector<uint8_t>> both(static_cast<size_t>(stages), std::vector<uint8_t>(static_cast<size_t>(picks)));
        const int per = n / layers;
        for (int step = 0; step < steps; ++step) {
            used = others[step];
            const auto began = std::chrono::steady_clock::now();
            while (total - used - store.locked() < reserve && store.locked() > least) std::this_thread::yield();
            seen[1] = std::max(seen[1], int64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began).count()));
            for (const forge::Home& h : store.begin_step()) note(h);
            for (int l = 0; l < layers; ++l)
                for (int g = 0; g < stages; ++g) {
                    for (int i = 0; i < picks; ++i) {
                        const double u = double(random()) / 4294967296.0;
                        const int shift = step / 40 * 7;
                        want[g][i] = (l + g) % layers * per + (int(double(per) * u * u * u) + shift) % per;
                        both[g][i] = random() % 3 != 0;
                    }
                    store.serve(want[g], both[g].data(), spots[g].data(), g);
                    const int check = (g + 1) % stages;
                    for (int i = 0; i < picks && (l || check == 0 || step % 2); ++i) {
                        const forge::Spot& s = spots[check][i];
                        if (s.card == forge::SSD) throw std::runtime_error("a served expert has no home");
                        if (s.card > 0 && place[want[check][i]] != (s.card << 20 | s.slot)) throw std::runtime_error("the change list missed a move");
                        if (s.card == 0) store.wait(s);
                        for (int p = 0; p < 2; ++p) {
                            if (p && !both[check][i]) continue;
                            const uint8_t* at = s.card > 0 ? fake.at(s.card, s.slot, p) : s.plane[p];
                            if (!holds(at, size_t(p ? head.b_stride : head.a_stride), want[check][i], p)) throw std::runtime_error("an expert's bytes are wrong: step " + std::to_string(step) + " card " + std::to_string(s.card) + " plane " + std::to_string(p));
                            ++seen[0];
                        }
                    }
                }
            for (int g = 0; g < stages && step % 2; ++g) store.done(g);
            seen[2] = std::max(seen[2], store.locked());
            seen[3] = step ? std::min(seen[3], store.locked()) : store.locked();
        }
        live = nullptr;
        return 0;
    } catch (const std::exception& e) {
        strncpy_s(why, 400, e.what(), _TRUNCATE);
        return 1;
    }
}

class SteeredCards : public forge::Mover {
  public:
    SteeredCards(int slots, size_t a, size_t b) : size_{a, b}, memory_(size_t(slots) * (a + b)) {}

    void seed(int, int slot, const uint8_t* const plane[2]) override { load(slot, plane); }

    void start(const forge::Swap& swap, uint8_t* const to[2], const uint8_t* const from[2]) override {
        for (int p = 0; p < 2; ++p)
            if (to[p]) std::memset(to[p], 0xEE, size_[p]);
        const std::lock_guard hold(gate_);
        copies_.push_back({swap, {to[0], to[1]}, {from[0], from[1]}, 0});
    }

    int landed(int id) override {
        const std::lock_guard hold(gate_);
        return copies_[size_t(id)].state;
    }

    void finish(int id, int part) {
        const std::lock_guard hold(gate_);
        Copy& c = copies_[size_t(id)];
        for (int p = 0; p < 2 && part == OLD_IN_RAM; ++p)
            if (c.to[p]) std::memcpy(c.to[p], at(c.swap.slot, p), size_[p]);
        if (part == NEW_ON_CARD) load(c.swap.slot, c.from);
        c.state |= part;
    }

    forge::Swap swap(int id) const { return copies_[size_t(id)].swap; }
    int started() const { return int(copies_.size()); }

  private:
    struct Copy {
        forge::Swap swap;
        uint8_t* to[2];
        const uint8_t* from[2];
        int state;
    };

    uint8_t* at(int slot, int p) { return memory_.data() + size_t(slot) * (size_[0] + size_[1]) + (p ? size_[0] : 0); }

    void load(int slot, const uint8_t* const plane[2]) {
        for (int p = 0; p < 2; ++p)
            if (plane[p]) std::memcpy(at(slot, p), plane[p], size_[p]);
    }

    size_t size_[2];
    std::vector<uint8_t> memory_;
    std::vector<Copy> copies_;
    std::mutex gate_;
};

API int store_late_upload(const wchar_t* file, int n, size_t a, size_t b, char* why) {
    const auto play = [&]() -> std::string {
        SteeredCards cards(8, a, b);
        forge::Setup set;
        set.file = file;
        for (int e = 0; e < n; ++e) set.hottest_first.push_back(e);
        set.cards = {{8, 2}};
        set.picks = 4;
        set.spare = 4;
        set.watch_ms = 1;
        set.reserve = 0;
        set.free = [] { return int64_t(64) << 20; };
        forge::Store store(set, cards);
        const auto swap_in = [&](int e) {
            forge::Spot spot;
            for (int i = 0; i < 2; ++i) {
                store.serve({&e, 1}, nullptr, &spot);
                store.wait(spot);
            }
            store.done();
            store.begin_step();
        };
        const auto story = [&]() -> std::string {
            swap_in(20);
            if (cards.started() != 1) return "the first swap did not start";
            const forge::Swap first = cards.swap(0);
            cards.finish(0, forge::Mover::OLD_IN_RAM);
            store.begin_step();
            swap_in(first.out);
            if (cards.started() != 2 || cards.swap(1).from[0] != first.to[0]) return "the expert that came down did not go back up";
            cards.finish(1, forge::Mover::OLD_IN_RAM);
            cards.finish(1, forge::Mover::NEW_ON_CARD);
            swap_in(21);
            if (cards.started() != 3 || cards.swap(2).to[0] != first.to[0] || cards.swap(2).to[1] != first.to[1]) return "the RAM slot was not used again";
            const int e = cards.swap(2).out;
            forge::Spot spot;
            store.serve({&e, 1}, nullptr, &spot);
            store.begin_step();
            for (int p = 0; p < 2; ++p)
                if (spot.state[p]->load(std::memory_order_acquire) != forge::FROM_CARD) return "a slot was called full before its copy from the card landed: plane " + std::to_string(p) + (holds(spot.plane[p], p ? b : a, e, p) ? " right" : " wrong") + " bytes";
            cards.finish(2, forge::Mover::OLD_IN_RAM);
            store.wait(spot);
            for (int p = 0; p < 2; ++p)
                if (!holds(spot.plane[p], p ? b : a, e, p)) return "an expert's bytes are wrong after its copy landed";
            return "";
        };
        const std::string wrong = story();
        for (int id = 0; id < cards.started(); ++id)
            for (int part : {forge::Mover::OLD_IN_RAM, forge::Mover::NEW_ON_CARD})
                if (!(cards.landed(id) & part)) cards.finish(id, part);
        return wrong;
    };
    std::string wrong;
    try {
        wrong = play();
    } catch (const std::exception& e) {
        wrong = e.what();
    }
    strncpy_s(why, 400, wrong.c_str(), _TRUNCATE);
    return !wrong.empty();
}
