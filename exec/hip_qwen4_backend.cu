#ifndef FORGE_HIP_BUILD_DLL
#define FORGE_HIP_BUILD_DLL 1
#endif
#include "models/qwen4/real_qwen.cpp"
#include "models/qwen4/qwen4_draft.cuh"
#include "models/qwen4/room_hold.hpp"
#include "../core/card_room.hpp"
#undef near
#undef far
#undef small
#undef FAR
#undef NEAR
#include "hip_qwen4_embed.hpp"
#include "door.hpp"
#include "picture_rows.hpp"
#include "saved_chats.hpp"

#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>

namespace forge::qwen4 {
namespace {

struct Kept {
    Side* side;
    void* live;
    uint8_t* copy;
    size_t bytes;
};

using shelf::Held, shelf::Point;

struct More {
    Held point;
    shelf::Bytes rings;
    int kept_at = 0, epoch = 0;
};

struct CardProbe {
    D3DKMT_HANDLE adapter = 0;
    LUID luid{};
    UINT physical = 0;
    int bus = -1;
    bool valid = false;

    CardProbe() = default;
    CardProbe(const CardProbe&) = delete;
    CardProbe& operator=(const CardProbe&) = delete;
    ~CardProbe() { close(); }

    void open(int pci_bus) {
        close();
        bus = pci_bus;
        D3DKMT_ENUMADAPTERS2 e{};
        if (D3DKMTEnumAdapters2(&e) != 0 || e.NumAdapters == 0) return;
        std::vector<D3DKMT_ADAPTERINFO> list(e.NumAdapters);
        e.pAdapters = list.data();
        if (D3DKMTEnumAdapters2(&e) != 0) return;
        list.resize(e.NumAdapters);
        for (const D3DKMT_ADAPTERINFO& a : list) {
            UINT count = 0;
            if (!valid && room::ask(a.hAdapter, KMTQAITYPE_PHYSICALADAPTERCOUNT, count)) {
                for (UINT p = 0; p < count; ++p) {
                    if (room::bus_of_adapter(a.hAdapter, p, count) == bus) {
                        adapter = a.hAdapter;
                        luid = a.AdapterLuid;
                        physical = p;
                        valid = true;
                        break;
                    }
                }
            }
            if (!valid || a.hAdapter != adapter) {
                D3DKMT_CLOSEADAPTER c{a.hAdapter};
                D3DKMTCloseAdapter(&c);
            }
        }
    }

    void close() {
        if (adapter) {
            D3DKMT_CLOSEADAPTER c{adapter};
            D3DKMTCloseAdapter(&c);
            adapter = 0;
        }
        valid = false;
    }

    CardSnap read() const {
        CardSnap s;
        if (!valid) return s;
        D3DKMT_QUERYSTATISTICS_MEMORY_USAGE local{};
        s.ok = room::usage(luid, physical, D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL, local) &&
               room::own(adapter, physical, D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL, s.mine, &s.budget) &&
               room::own(adapter, physical, D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL, s.mine_shared);
        s.used = local.AllocatedBytes;
        s.avail = local.FreeBytes + local.ZeroBytes;
        s.holds = s.used + s.avail + local.ModifiedBytes + local.StandbyBytes;
        return s;
    }
};

struct Serving {
    static constexpr int FULL = 0, LOST = -1, DRAFT_WINDOW = 2048, FIRST_ROWS = 1024, ROOM_WORDS = 256, PASS_CHUNK = 512;
    static constexpr int32_t PATCH = exec::sight_of(V_ALL).patch;

    qwen4_bridge::Qwen4EmbedTable table;
    std::unique_ptr<Engine> engine, reader;
    Whole written;
    int read_upto = 0;
    std::unique_ptr<draft::Drafter<Memory>> drafter;
    std::vector<Kept> kept;
    std::vector<int32_t> said, open;
    using Chats = shelf::Chats<whole::Shape::cells, More>;
    using Chat = Chats::One;
    Chats chats;
    Held on_card, point, end;
    int kept_at = 0;
    bool stale = false;
    size_t ring_bytes = 0;
    int fed = 0, taps_from = 0, legs = 0;
    struct Round {
        u32 key = 0, ask = 0;
        Engine::Flight flight;
        int keep = 0;
    };
    static constexpr int ROUNDS = 2;
    std::deque<Round> rounds;
    std::unordered_map<int32_t, exec::Spot> pictures;
    std::vector<u32> places = std::vector<u32>((size_t) TILES * B * AXES);
    int32_t turn = 0;
    bool draft_open = false, draft_real = false, lost = false, broken = false;
    std::mutex door;
    double last_call = 0, land_after = 0;
    std::atomic<bool> leaving{false};
    std::thread idler;
    bool queues = false;
    std::vector<float> emb, ple, anchor;
    float *tap_base = nullptr, *read_taps = nullptr;
    CardProbe probes[2];
    RoomHold hold_gov;
    std::mutex room_mu;
    std::atomic<bool> holding_room{false}, want_release{false}, want_retake{false}, has_desk{false};
    int sized_words = 0;
    double hand_ms = 0;
    ForgeHipStats stats{};
    double load_seconds = 0;
    bool rows_first = false;
    std::future<void> rows_coming;

    explicit Serving(const ForgeHipConfig& cfg) : emb((size_t) TILES * B * H), ple((size_t) TILES * B * H), anchor(H) {
        if (!cfg.hub_pack || !cfg.twin_pack || !cfg.model_dir) throw std::invalid_argument("hub_pack, twin_pack, and model_dir are required");
        if ((cfg.bus_hub > 0 && cfg.bus_hub != 3) || (cfg.bus_twin > 0 && cfg.bus_twin != 6)) throw std::invalid_argument("Qwen4 runs on buses 3 and 6");
        const double from = seconds();
        const auto reading = whole::start(cfg.hub_pack);
        const room::CardRoom was[2] = {room::card_room(3), room::card_room(6)};
        const std::filesystem::path beside = std::filesystem::path(cfg.hub_pack).parent_path();
        std::string draft_file;
        for (const auto& at : {beside / "qwen4-draft.pack", beside.parent_path() / "qwen4-draft.pack"})
            if (draft_file.empty() && std::filesystem::exists(at)) draft_file = at.string();
        std::vector<char> draft_bytes;
        rows_first = env_on("FORGE_QWEN_ROWS");
        auto tables = std::async(std::launch::async, [&] {
            table.load(cfg.model_dir, rows_first);
            if (!draft_file.empty()) draft_bytes = whole_file(draft_file, true);
            return seconds() - from;
        });
        engine = std::make_unique<Engine>(cfg.hub_pack, cfg.twin_pack, LAYERS, true);
        const double weights = seconds() - from;
        engine->defer(true);
        engine->keep_best(FULL);
        Engine& e = *engine;
        if (cfg.ctx > e.positions()) throw std::invalid_argument("Qwen4 holds at most " + std::to_string(e.positions()) + " positions");
        if (e.one_program)
            for (const whole::Part& p : whole::parts()) keep(&e.hub, p.live, p.bytes);
        if (e.one_program && env_on("FORGE_QWEN_READER")) {
            reader = std::make_unique<Engine>(e, cfg.hub_pack);
            written = Engine::writer_state();
            if (!draft_file.empty())
                reader->hub.tenants.push_back({[this](uint8_t* at) { read_taps = (float*) at; }, [](int from, int upto) {
                    constexpr size_t LEG = (size_t) TILES * B;
                    return std::clamp((upto - from + LEG - 1) / LEG, (size_t) 1, (size_t) SLOTS) * LEG * 5 * H * sizeof(float);
                }});
        }
        for (Side* s : {&e.hub, &e.twin}) {
            const bool half = s->tp_trunk;
            if (s->has_trunk) keep(s, s->ple_hist, (size_t) PLE_HIST * HC_DIM * 4);
            for (const LayerWeights& w : s->layer) {
                if (w.idx_rows) keep(s, w.idx_rows, (size_t) IDX_RING * IDX_D * sizeof(Half));
                if (!w.gdn_state) continue;
                keep(s, w.gdn_state, (half ? DeltaHalf::state_words() : DeltaD::state_words()) * 4);
                keep(s, w.gdn_half, (half ? DeltaHalf::half_words() : DeltaD::half_words()) * 4);
                keep(s, w.gdn_past, (size_t) kHistory * (half ? DeltaHalf::ROW : DeltaD::ROW) * 4);
            }
        }
        const double table_ready = tables.get();
        if (!draft_file.empty()) {
            tap_base = e.hub.mem.get<float>((e.one_program ? (size_t) 6 * whole::Shape::rows : (size_t) SLOTS * TILES * B) * 5 * H);
            e.tap(tap_base);
            drafter = std::make_unique<draft::Drafter<Memory>>(e.hub.mem, e.hub.run.stream, draft_bytes, e.one_program ? draft::DRAFTS : B - 1);
            if (e.one_program) {
                whole::draft_words(drafter->words, drafter->head);
                drafter->find = whole::draft_find;
            }
        }
        for (const Kept& k : kept) chats.part_bytes += k.bytes;
        if (drafter)
            for (const auto& [at, bytes] : drafter->rings()) ring_bytes += bytes;
        if (e.one_program)
            for (int l = 3; l < LAYERS; l += 4) {
                const whole::Layer x = whole::layer(l);
                for (void* const at : {x.k, x.v}) chats.columns.push_back({(uint8_t*) at, 2048});
                for (void* const at : {x.k_scale, x.v_scale}) chats.columns.push_back({(uint8_t*) at, 64});
                chats.columns.push_back({(uint8_t*) x.pooled_bytes, 128, true});
                chats.columns.push_back({(uint8_t*) x.pooled_scale, 4, true});
            }
        if (e.one_program) chats.columns.push_back({(uint8_t*) whole::places(), whole::Shape::cells * AXES * sizeof(int32_t), true});
        chats.stamp = shelf::Cells::layout(chats.columns, cfg.hub_pack);
        e.reset();
        queues = drafter && env_on("FORGE_QWEN_AHEAD");
        const double others = seconds() - from;
        whole::finish();
        if (reader) {
            probes[0].open(3);
            probes[1].open(6);
            const HoldMode mode = parse_hold_mode(std::getenv("FORGE_QWEN_READER_HOLD"));
            const CardSnap base[2] = {probes[0].read(), probes[1].read()};
            hold_gov.configure_from_env();
            hold_gov.init(mode, 0, 0, base);
            if (mode == HoldMode::kAlways) {
                if (!reader->enter(0, CONTEXT)) throw std::runtime_error("no room on the cards for the reader");
                reader->stays = true;
                holding_room.store(true, std::memory_order_relaxed);
            } else if (mode == HoldMode::kAuto) {
                if (take_room(HOLD_START, hold_gov.low_mark, false)) {
                    std::fprintf(stderr, "hip_qwen4: the reader keeps room for %d words, %zu and %zu MB\n", reader->held, reader->room_bytes(false) >> 20, reader->room_bytes(true) >> 20);
                } else {
                    hold_gov.released_at = seconds();
                    std::fprintf(stderr, "hip_qwen4: card memory short at start, the reader takes its room for each read\n");
                }
            }
        }
        table.warm(false);
        load_seconds = seconds() - from;
        size_t left[2] = {}, all = 0;
        for (const Side* s : {&e.hub, &e.twin}) {
            s->mem.here();
            ok(hipMemGetInfo(&left[s == &e.twin], &all));
        }
        for (int c = 0; c < 2; ++c) {
            const room::CardRoom now = room::card_room(c ? 6 : 3);
            const uint64_t took = all > left[c] ? all - left[c] : 0, away = now.known && now.mine + (32u << 20) >= took ? 0 : room::not_on_card(was[c], now, took);
            std::fprintf(stderr, "hip_qwen4 %s: Windows says this engine has %llu MiB on the card and %llu in ordinary memory, other programs %llu, %llu free and %llu lying idle\n", c ? "twin" : "main card",
                         (unsigned long long) (now.mine >> 20), (unsigned long long) (now.mine_shared >> 20), (unsigned long long) (now.others() >> 20), (unsigned long long) (now.free >> 20), (unsigned long long) (now.idle >> 20));
            if (away) std::fprintf(stderr, "hip_qwen4 %s: Windows put %llu of %llu MiB in ordinary memory, this engine will be slow\n", c ? "twin" : "main card", (unsigned long long) (away >> 20), (unsigned long long) (took >> 20));
        }
        if (queues || whole::borrows() || (reader && hold_gov.mode == HoldMode::kAuto)) idler = std::thread([this] { idle(); });
        std::fprintf(stderr, "hip_qwen4 loaded in %.2f s, drafter %s (program %.2f, word tables %.2f, reader and drafter %.2f), free %zu and %zu MB\n", load_seconds, drafter ? "on" : "off", weights, table_ready, others, left[0] >> 20, left[1] >> 20);
        std::fflush(stderr);
    }

    ~Serving() {
        leaving = true;
        if (idler.joinable()) idler.join();
        try {
            drain();
        } catch (...) {
        }
    }

    static bool env_on(const char* name) {
        const char* v = std::getenv(name);
        return !v || *v != '0';
    }

    void poll_cards(double now, bool urgent = false) {
        if (!reader || hold_gov.mode != HoldMode::kAuto) return;
        std::lock_guard<std::mutex> lk(room_mu);
        const CardSnap s[2] = {probes[0].read(), probes[1].read()};
        const HostShare desk_share(has_desk.load(std::memory_order_relaxed), Chats::DESK);
        const uint64_t (&extra)[2] = desk_share.each;
        const bool held = holding_room.load(std::memory_order_relaxed);
        const RoomHold::Decision d = hold_gov.poll(s, extra, held, now, urgent);
        if (held) {
            if (d.release) want_release.store(true, std::memory_order_relaxed);
            want_retake.store(false, std::memory_order_relaxed);
        } else {
            want_release.store(false, std::memory_order_relaxed);
            want_retake.store(d.retake, std::memory_order_relaxed);
        }
    }

    bool take_room(int most, int64_t margin, bool again) {
        const HostShare desk_share(has_desk.load(std::memory_order_relaxed), Chats::DESK);
        const uint64_t (&extra)[2] = desk_share.each;
        const CardSnap before[2] = {probes[0].read(), probes[1].read()};
        const int least = (int) said.size();
        std::lock_guard<std::mutex> lk(room_mu);
        hold_gov.rebase(before, extra);
        for (int i = (int) std::size(HOLD_WORDS); i-- > 0;) {
            const int words = HOLD_WORDS[i];
            if (words > std::max(most, hold_words(least)) || words < least) continue;
            hold_gov.size(reader->hub.plan_room_bytes(0, words), reader->twin.plan_room_bytes(0, words));
            sized_words = words;
            if (!hold_gov.fits(before, extra, margin)) continue;
            read_upto = 0;
            if (!reader->hold(words)) continue;
            const CardSnap after[2] = {probes[0].read(), probes[1].read()};
            if (hold_gov.accept_hold(after, extra, seconds(), again)) {
                holding_room.store(true, std::memory_order_relaxed);
                return true;
            }
            reader->leave();
            return false;
        }
        return false;
    }

    void size_room() {
        if (!reader || hold_gov.mode != HoldMode::kAuto || holding_room.load(std::memory_order_relaxed)) return;
        const int words = std::max(HOLD_START, hold_words((int) said.size()));
        if (words == sized_words) return;
        std::lock_guard<std::mutex> lk(room_mu);
        hold_gov.size(reader->hub.plan_room_bytes(0, words), reader->twin.plan_room_bytes(0, words));
        sized_words = words;
    }

    void widen_room(int need) {
        if (reader->stays || !holding_room.load(std::memory_order_relaxed) || reader->held >= need) return;
        read_upto = 0;
        reader->leave();
        holding_room.store(false, std::memory_order_relaxed);
        if (take_room(hold_words(need), hold_gov.low_mark, false))
            std::fprintf(stderr, "hip_qwen4: the reader keeps room for %d words now, %zu and %zu MB\n", reader->held, reader->room_bytes(false) >> 20, reader->room_bytes(true) >> 20);
        else {
            std::lock_guard<std::mutex> lk(room_mu);
            hold_gov.released_at = seconds();
        }
    }

    void shed_room(double now) {
        if (!reader || reader->stays || !holding_room.load(std::memory_order_relaxed)) {
            want_release.store(false, std::memory_order_relaxed);
            return;
        }
        read_upto = 0;
        try {
            reader->leave();
            holding_room.store(false, std::memory_order_relaxed);
            want_release.store(false, std::memory_order_relaxed);
            want_retake.store(false, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(room_mu);
                const int words = hold_words((int) said.size());
                hold_gov.size(reader->hub.plan_room_bytes(0, words), reader->twin.plan_room_bytes(0, words));
                sized_words = words;
                hold_gov.note_released(now);
            }
            std::fprintf(stderr, "hip_qwen4: card memory short, gave the reader's room back\n");
            std::fflush(stderr);
        } catch (const std::exception& e) {
            (void) hipGetLastError();
            want_release.store(false, std::memory_order_relaxed);
            std::fprintf(stderr, "hip_qwen4: the reader keeps its room, %s\n", e.what());
            std::fflush(stderr);
        }
    }

    void retake_room(double now) {
        if (!reader || hold_gov.mode != HoldMode::kAuto || holding_room.load(std::memory_order_relaxed)) {
            want_retake.store(false, std::memory_order_relaxed);
            return;
        }
        want_retake.store(false, std::memory_order_relaxed);
        if (take_room(HOLD_START, hold_gov.high_mark + hold_gov.bounce_margin, true)) {
            std::fprintf(stderr, "hip_qwen4: card memory free again, the reader keeps room for %d words\n", reader->held);
            std::fflush(stderr);
        } else {
            std::lock_guard<std::mutex> lk(room_mu);
            hold_gov.note_failed_retake(now);
        }
    }

    void idle() {
        double next_probe = seconds() + .20;
        while (!leaving) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (const double now = seconds(); now >= next_probe) {
                next_probe = now + .20;
                poll_cards(now);
            }
            std::unique_lock<std::mutex> hold(door, std::try_to_lock);
            if (!hold) continue;
            size_room();
            if (rounds.empty() && !whole::due() && seconds() - last_call > .1) tidy();
            if (want_retake.load(std::memory_order_relaxed) && !holding_room.load(std::memory_order_relaxed) &&
                rounds.empty() && open.empty() && !whole::due() && seconds() - last_call > .25) {
                try {
                    retake_room(seconds());
                } catch (...) {
                    (void) hipGetLastError();
                }
            }
            const bool need_shed = want_release.load(std::memory_order_relaxed) && holding_room.load(std::memory_order_relaxed);
            if (!(!rounds.empty() || whole::due() || need_shed) || seconds() - last_call < (open.empty() ? .03 : .3)) continue;
            try {
                sweep();
                if (whole::due()) whole::turn();
                if (need_shed && rounds.empty() && !broken) shed_room(seconds());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "hip_qwen4: %s\n", e.what());
                rounds.clear();
                draft_open = false;
                point.reset();
                broken = true;
            }
        }
    }

    void queue_next(int head_keep) {
        Engine& e = *engine;
        if (!queues || !rounds.empty() || (int) said.size() + (1 + 2 * ROUNDS) * e.most_rows() > e.positions()) return;
        for (Side* s : {&e.hub, &e.twin}) {
            s->run.batches = 1;
            s->run.status = hipSuccess;
        }
        const int most = e.one_program ? ROUNDS : 1;
        for (int i = 1; i <= most; ++i) {
            whole::hold_back(i < most);
            Round r;
            r.key = ++e.tries;
            r.keep = head_keep;
            drafter->clear();
            e.hub.go(1, 32, k_gate, e.flag, r.key);
            r.ask = drafter->launch(0, e.taps, true, true);
            r.flight = e.submit(true, false, false, 1, true, (int) said.size() + i * B);
            r.flight.first = r.key;
            rounds.push_back(r);
            ++stats.queue_aheads;
        }
        draft_open = false;
    }

    void open_draft(int32_t word) {
        const int at = (int) said.size(), count = at - fed;
        draft_real = fed == taps_from && count > 0 && count <= engine->most_rows();
        table.embed_row_raw(word, anchor.data());
        drafter->write(0, taps_from, draft_real ? count : 1, anchor.data(), true);
        if (engine->one_program) whole::keep_early(engine->owed);
        *engine->flag = rounds.front().key;
        draft_open = true;
        fed = at;
    }

    Round take_round() {
        const Round r = rounds.front();
        rounds.pop_front();
        draft_open = false;
        return r;
    }

    void drain() {
        while (!rounds.empty()) {
            Engine& e = *engine;
            if (!draft_open) open_draft(0);
            Round r = take_round();
            e.load((int) said.size(), nullptr, nullptr, e.width(1));
            e.open(r.flight);
            const double spent = e.finish(r.flight);
            drafter->settle(r.ask, drafter->back);
            if (spent < 0) lost_pass();
            e.owed = 0;
            lost = !open.empty();
            fed = taps_from = (int) said.size();
        }
    }

    struct Flag {
        bool& at;
        explicit Flag(bool& to) : at(to) { at = true; }
        ~Flag() { at = false; }
        Flag(const Flag&) = delete;
    };
    bool rebuilding = false;

    struct Lost : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    [[noreturn]] static void lost_pass() {
        whole::drop();
        throw Lost("the hand-off between the cards was lost");
    }

    template <class F> void twice(F&& work, bool stands = false) {
        try {
            work();
        } catch (const Lost&) {
            broken = true;
            if (rebuilding) throw;
            if (!stands) stand_at((int) said.size());
            work();
        }
    }

    bool drained() {
        bool whole = true;
        while (!rounds.empty()) {
            try {
                drain();
            } catch (const Lost&) {
                whole = false;
            }
        }
        return whole;
    }

    void sweep() {
        if (drained()) return;
        point.reset();
        broken = true;
    }

    void rebuild() {
        const Flag on(rebuilding);
        const std::vector<int32_t> all = said;
        const int mark = kept_at <= (int) all.size() ? kept_at : 0;
        std::fprintf(stderr, "hip_qwen4: a pass was lost, reading %zu words again\n", all.size());
        std::fflush(stderr);
        drained();
        start_over();
        broken = false;
        const auto go = [&](int from, int upto) {
            if (from == upto) return;
            ForgeHipPrefillReq r{};
            r.start_pos = from;
            r.tokens = all.data() + from;
            r.count = upto - from;
            ForgeHipPrefillStats st{};
            read(r, nullptr, st);
        };
        go(0, mark);
        if (mark) keep_point();
        go(mark, (int) all.size());
    }

    const exec::Spot* spot(int32_t word) const {
        const auto at = word < 0 ? pictures.find(word) : pictures.end();
        return at == pictures.end() ? nullptr : &at->second;
    }

    void embed(int32_t word, float* out) const {
        if (const exec::Spot* s = spot(word)) std::memcpy(out, s->row, (size_t) H * 4);
        else table.embed_row_raw(word, out);
    }

    void show(int count, const int32_t* ids, const float* const* rows, const int32_t* places) {
        pictures.clear();
        if (count > 0) {
            quiet();
            engine->see();
        }
        for (int i = 0; i < count; ++i) pictures[ids[i]] = {rows[i], places[i * 3], places[i * 3 + 1], places[i * 3 + 2]};
    }

    void quiet() {
        sweep();
        engine->wait(seconds());
    }

    void lend(bool on) {
        if (on) quiet();
        whole::lend(on);
    }

    void went(const int32_t* words, int count) {
        u32 thw[AXES];
        for (int i = 0; i < count; ++i) exec::rope_place(spot(words[i]), turn, thw);
        said.insert(said.end(), words, words + count);
    }

    void keep(Side* s, void* live, size_t bytes) { kept.push_back({s, live, s->mem.get<uint8_t>(bytes), bytes}); }

    void copy(bool back) {
        for (const Kept& k : kept) {
            k.side->mem.here();
            ok(hipMemcpyAsync(back ? k.live : k.copy, back ? k.copy : k.live, k.bytes, hipMemcpyDeviceToDevice, k.side->run.stream));
        }
    }

    void keep_point() {
        const double from = seconds();
        if (!open.empty()) throw std::logic_error("Qwen4 cannot keep a point inside an open batch");
        twice([&] { drain(); });
        feed(B);
        engine->settle_owed();
        point.reset();
        if (end && end->pos != (int) said.size()) end.reset();
        if (on_card && on_card.use_count() > 1) land();
        copy(false);
        on_card = point = std::make_shared<Point>();
        point->pos = kept_at = (int) said.size();
        point->tag = (uint64_t) turn;
        stats.commit_ms += 1e3 * (seconds() - from);
    }

    void start_over() {
        engine->wait(seconds());
        if (reader) reader->wait(seconds());
        read_upto = 0;
        engine->reset();
        if (drafter) drafter->forget();
        said.clear();
        open.clear();
        chats.here() = {};
        point.reset();
        end.reset();
        kept_at = 0;
        stale = false;
        fed = 0;
        turn = 0;
    }

    void calm() {
        try {
            drain();
        } catch (const Lost&) {
            broken = true;
            throw;
        }
    }

    void set_desk() {
        if (chats.desk) return;
        has_desk.store(true, std::memory_order_relaxed);
        chats.desk = engine->hub.mem.shared<uint8_t>(Chats::DESK);
    }

    void ferry(const std::vector<shelf::Piece>& all, bool in) {
        calm();
        set_desk();
        chats.carry(all, in, [&](const shelf::Piece& p, uint8_t* here, size_t bytes) {
            Side& s = p.side ? engine->twin : engine->hub;
            s.mem.here();
            ok(hipMemcpyAsync(in ? p.card : here, in ? here : p.card, bytes, in ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, s.run.stream));
        }, [&] { engine->wait(seconds()); });
    }

    void lift(bool live, uint8_t* host, bool in) {
        std::vector<shelf::Piece> all;
        for (const Kept& k : kept) {
            all.push_back({live ? k.live : k.copy, host, k.bytes, k.side == &engine->twin, (int) all.size()});
            host += k.bytes;
        }
        ferry(all, in);
    }

    void lift_rings(uint8_t* host, bool in) {
        std::vector<shelf::Piece> all;
        int home = 0;
        for (const auto& [at, bytes] : drafter->rings()) {
            for (size_t done = 0, n; done < bytes; done += n) {
                n = std::min<size_t>(bytes - done, 4u << 20);
                all.push_back({at + done, host, n, 0, home});
                host += n;
            }
            ++home;
        }
        ferry(all, in);
    }

    void land() {
        if (!on_card || on_card->parts) return;
        try {
            shelf::Bytes to = shelf::room(chats.part_bytes);
            lift(false, to.get(), false);
            on_card->parts = std::move(to);
        } catch (const std::exception& e) {
            (void) hipGetLastError();
            std::fprintf(stderr, "hip_qwen4: a bookmark was let go, %s\n", e.what());
        }
    }

    Held snapshot() {
        const int size = (int) said.size();
        if (end && end->pos == size) return end;
        if (point && point->pos == size) return end = point;
        const Held made = std::make_shared<Point>();
        made->pos = size;
        made->tag = (uint64_t) turn;
        made->parts = shelf::room(chats.part_bytes);
        lift(true, made->parts.get(), false);
        return end = made;
    }

    void stow(int most = 1 << 30) {
        Chat& c = chats.here();
        const int upto = std::min(Chats::cells_of((int) said.size()), c.stowed + std::min(most, whole::Shape::context));
        if (chats.columns.empty() || upto <= c.stowed) return;
        chats.lift(c, upto, [&](const auto& all, bool in) { ferry(all, in); });
        c.stowed = std::min(upto, (int) said.size() / whole::Shape::cells);
    }

    void unstow(int words) {
        chats.lower(chats.here(), Chats::cells_of(words), [&](const auto& all, bool in) { ferry(all, in); }, whole::seat);
    }

    void tidy() {
        const Chat& c = chats.here();
        if (broken || stale || !open.empty()) return;
        try {
            if (on_card && !on_card->parts && seconds() > land_after && (chats.many() || std::find(chats.marks.begin(), chats.marks.end(), on_card) != chats.marks.end())) {
                land();
                if (!on_card->parts) land_after = seconds() + 5;
                return;
            }
            if (!chats.many() || seconds() - last_call < .5 || (int) said.size() / whole::Shape::cells < c.stowed + shelf::Cells::SLAB) return;
            engine->wait(seconds());
            stow(8 * shelf::Cells::SLAB);
        } catch (const std::exception& e) {
            (void) hipGetLastError();
            std::fprintf(stderr, "hip_qwen4: %s\n", e.what());
            last_call = seconds() + 5;
        }
    }

    void cut(int position) {
        chats.cut(position);
        if (point && point->pos > position) point.reset();
        if (end && end->pos > position) end.reset();
        if (kept_at > position) kept_at = 0;
    }

    void stand_on(const Held p) {
        if (p == on_card) copy(true);
        else if (p->parts) lift(true, p->parts.get(), true);
        else throw std::runtime_error("the bookmark at " + std::to_string(p->pos) + " was let go");
        engine->stood(p->pos);
        read_upto = std::min(read_upto, p->pos);
        said.resize((size_t) p->pos);
        fed = p->pos;
        turn = (int32_t) p->tag;
        if (turn != fed) engine->see();
        cut(p->pos);
    }

    void hush() {
        open.clear();
        lost = false;
        try {
            sweep();
        } catch (const std::exception&) {
            (void) hipGetLastError();
            rounds.clear();
            draft_open = false;
            *engine->flag = engine->tries;
            broken = true;
        }
        engine->wait(seconds());
        if (reader) reader->wait(seconds());
    }

    void park() {
        Chat& c = chats.here();
        const double from = seconds();
        const int had = (int) said.size(), stowed = c.stowed;
        open.clear();
        if (!broken && had) {
            try {
                calm();
                feed();
                engine->settle_owed();
                (void) snapshot();
                stow();
                if (drafter) {
                    if (!c.rings) c.rings = shelf::room(ring_bytes);
                    lift_rings(c.rings.get(), false);
                    c.epoch = drafter->epoch;
                }
            } catch (const std::exception& e) {
                (void) hipGetLastError();
                std::fprintf(stderr, "hip_qwen4: this chat will be read again, %s\n", e.what());
                broken = true;
            }
        }
        if (broken) {
            c.lose();
            point.reset();
            end.reset();
        }
        hush();
        c.said = std::move(said);
        c.point = std::move(point);
        c.end = std::move(end);
        c.kept_at = kept_at;
        c.broken = broken;
        said.clear();
        kept_at = fed = taps_from = 0;
        broken = false;
        stale = true;
        if (had) std::fprintf(stderr, "hip_qwen4: chat %d put away, %d words, %d of them new, %.1f ms\n", chats.seat, had, had - stowed * whole::Shape::cells, 1e3 * (seconds() - from));
    }

    void bring(int position) {
        Chat& c = chats.here();
        const double from = seconds();
        read_upto = 0;
        if (!position || c.said.empty()) return start_over();
        said = std::move(c.said);
        point = std::move(c.point);
        end = std::move(c.end);
        kept_at = c.kept_at;
        broken = c.broken;
        stale = false;
        if (broken) return;
        const int had = (int) said.size();
        engine->reset();
        unstow(std::min(position, had));
        if (drafter && c.rings) {
            lift_rings(c.rings.get(), true);
            drafter->epoch = c.epoch;
        } else if (drafter) drafter->forget();
        fed = taps_from = had;
        if (position == had) {
            if (end == on_card || end->parts) stand_on(end);
            else broken = true;
        }
        std::fprintf(stderr, "hip_qwen4: chat %d back, %d words, %.1f ms\n", chats.seat, std::min(position, had), 1e3 * (seconds() - from));
        std::fflush(stderr);
    }

    template <class F> void seat_in(F&& then) {
        chats.move([&] {
            try {
                park();
            } catch (...) {
                broken = true;
                throw;
            }
        }, then);
    }
    void seat_in(int position) {
        seat_in([&] { bring(position); });
    }

    void make_chats(int count) {
        if (count > 1 && !engine->one_program) throw std::invalid_argument("this engine holds one chat");
        chats.open(count);
        if (chats.many()) set_desk();
    }

    void sit(int to) { chats.sit(to); }

    void drop(int which) {
        Chat& c = chats.at(which);
        if (which == chats.seat) {
            hush();
            said.clear();
            point.reset();
            end.reset();
            kept_at = fed = taps_from = 0;
            stale = true;
        }
        c = {};
    }

    void mark(int place) {
        Held& to = chats.place(place);
        Held made;
        if (!chats.live()) {
            const Chat& c = chats.asked();
            for (const Held& p : {c.end, c.point})
                if (!made && p && p->pos == (int) c.said.size()) made = p;
            if (!made || c.broken) throw std::runtime_error("nothing stands there to mark");
        } else {
            if (!open.empty()) throw std::logic_error("Qwen4 cannot mark inside an open batch");
            if (broken) throw std::runtime_error("nothing stands there to mark");
            if (point && point->pos == (int) said.size()) made = point;
            else {
                calm();
                feed(B);
                engine->settle_owed();
                made = snapshot();
            }
        }
        to = made;
    }

    void back(int place) {
        const Held p = chats.marked(place);
        guarded([&] {
            seat_in(p->pos);
            if (broken) return stand_at(p->pos);
            if (p->pos == (int) said.size()) return;
            if (p->pos > (int) said.size()) throw std::runtime_error("that mark lies past the text");
            open.clear();
            lost = false;
            if (p != on_card && !p->parts) {
                broken = true;
                return stand_at(p->pos);
            }
            twice([&] { drain(); });
            stand_on(p);
        });
    }

    void put_away(int place, const std::string& path, int count) {
        Chat& c = chats.asked();
        const bool live = chats.live();
        const std::vector<int32_t>& all = live ? said : c.said;
        if (chats.columns.empty() || count < 1 || count > (int) all.size() || (live ? broken || stale : c.broken)) throw std::runtime_error("that chat cannot be filed");
        const bool whole_chat = count == (int) all.size();
        if (live) {
            calm();
            engine->wait(seconds());
            stow();
        }
        chats.file(c, path, count, count / whole::Shape::cells, whole_chat);
        if (place < 0) return;
        const Held p = chats.to_file(place, count);
        if (p == on_card) land();
        if (!p->parts) throw std::runtime_error("that mark was let go");
        chats.file_point(path, *p, all.data(), p->tag);
        if (!drafter || !whole_chat) return;
        if (live) {
            feed();
            if (!c.rings) c.rings = shelf::room(ring_bytes);
            lift_rings(c.rings.get(), false);
            c.epoch = drafter->epoch;
        }
        if (c.rings) shelf::write_whole(path + ".draft", {shelf::Head::RINGS, 0, ring_bytes, (uint64_t) c.epoch}, nullptr, c.rings.get());
    }

    void take_out(int place, const std::string& path, int count) {
        if (chats.columns.empty() || place < 0 || count < 1 || count > engine->positions()) throw std::runtime_error("that chat does not fit");
        Held& to = chats.place(place);
        if (chats.live()) hush();
        else seat_in([] {});
        start_over();
        broken = false;
        try {
            Chat& c = chats.here();
            std::vector<int32_t> words, none;
            const Held p = chats.fetch(c, path, count, words, [&](const auto& all, bool in) { ferry(all, in); }, whole::seat);
            if (drafter && std::filesystem::exists(path + ".draft")) {
                const shelf::Head drawn = shelf::read_head(path + ".draft", none);
                if (drawn.magic == shelf::Head::RINGS && drawn.bytes == ring_bytes) {
                    c.rings = shelf::read_body(path + ".draft", drawn);
                    lift_rings(c.rings.get(), true);
                    drafter->epoch = c.epoch = (int) drawn.extra;
                }
            }
            said = std::move(words);
            c.file = path;
            c.stowed = c.filed = count / whole::Shape::cells;
            stand_on(p);
            taps_from = count;
            point = end = to = p;
            kept_at = count;
        } catch (...) {
            start_over();
            throw;
        }
    }

    void stand_at(int position) {
        if (position < 0) throw std::invalid_argument("negative committed_len");
        open.clear();
        lost = false;
        seat_in(position);
        if (!stale && position != (int) said.size() && point && point->pos == position && point != on_card && !point->parts) broken = true;
        if (broken) {
            said.resize(std::min(said.size(), (size_t) position));
            rebuild();
        }
        if (position == (int) said.size() && !stale) return;
        drain();
        if (position == 0) return start_over();
        if (!point || position != point->pos)
            throw std::runtime_error("Qwen4 cannot step back to " + std::to_string(position) + " (at " + std::to_string(said.size()) + ")");
        stand_on(point);
    }

    void feed(int leave = 0) {
        const int count = (int) said.size() - fed - leave;
        if (!drafter || count <= 0) return;
        const double from = seconds();
        drafter->context(engine->taps + (size_t) (fed - taps_from) * 5 * H, fed, count);
        fed += count;
        stats.tap_ms += 1e3 * (seconds() - from);
    }

    void bring_rows(int from, int count) {
        if (!rows_first || table.is_warm()) return;
        std::vector<int32_t> trio((size_t) count * 3);
        for (int i = 0; i < count; ++i)
            for (int back = 0; back < 3; ++back) trio[(size_t) i * 3 + back] = from + i < back ? -1 : said[(size_t) (from + i - back)] < 0 ? PATCH : said[(size_t) (from + i - back)];
        const int now = std::min(count, FIRST_ROWS);
        table.fetch(trio.data(), now);
        if (now < count) rows_coming = std::async(std::launch::async, [this, count, now, trio = std::move(trio)] { table.fetch(trio.data() + (size_t) now * 3, count - now); });
    }

    void look_up(const int32_t* words, int count, int at, int rows, int32_t next_turn) {
        const auto word = [&](int i) { return i < 0 ? (at + i < 0 ? -1 : said[(size_t) (at + i)]) : i < count ? words[i] : 0; };
        const auto heard = [&](int i) { return at + i >= 0 && word(i) < 0 ? PATCH : word(i); };
        if (rows_first && rows <= engine->most_rows() && !table.is_warm()) {
            std::vector<int32_t> trio((size_t) rows * 3);
            for (int i = 0; i < rows; ++i)
                for (int back = 0; back < 3; ++back) trio[(size_t) i * 3 + back] = heard(i - back);
            table.fetch(trio.data(), rows);
        }
        for (int i = 0; i < rows; ++i) exec::rope_place(spot(word(i)), next_turn, places.data() + i * AXES);
        for (int first = 0; first < rows; first += B) {
            int32_t trio[B * 3];
            const int here = std::min(B, rows - first);
            for (int r = 0; r < here; ++r) {
                const int i = first + r;
                embed(word(i), emb.data() + (size_t) i * H);
                for (int back = 0; back < 3; ++back) trio[r * 3 + back] = heard(i - back);
            }
            table.ple_rows(trio, here, ple.data() + (size_t) first * H);
        }
    }

    void pass(const int32_t* words, int count, int tiles, bool accept, bool want_head, int head_keep) {
        Engine& e = *engine;
        const int at = (int) said.size(), rows = e.one_program ? e.width(count) : tiles * B;
        if (at + rows > e.positions()) throw std::out_of_range("Qwen4 is out of positions");
        const bool queued = !rounds.empty() && tiles == 1 && want_head && rounds.front().keep == head_keep;
        if (!queued) {
            drain();
            feed();
        } else if (!draft_open) open_draft(words[0]);
        const double from = seconds();
        look_up(words, count, at, rows, turn);
        e.load(at, emb.data(), ple.data(), rows, places.data());
        const double ready = seconds();
        stats.embed_ms += 1e3 * (ready - from);
        Engine::Flight f;
        if (queued) f = take_round().flight;
        else {
            for (Side* s : {&e.hub, &e.twin}) {
                s->head_keep = head_keep;
                s->run.status = hipSuccess;
            }
            e.taps = tap_base;
            f = e.submit(want_head, false, false, tiles, true, at);
            stats.launch_ms += 1e3 * (seconds() - ready);
        }
        e.open(f);
        const bool turning = whole::due() && rounds.empty();
        const bool shedding = holding_room.load(std::memory_order_relaxed) && want_release.load(std::memory_order_relaxed) && rounds.empty();
        if (drafter && want_head && (!accept || head_keep != FULL) && !turning && !shedding) queue_next(head_keep);
        const double spent = e.finish(f);
        if (spent < 0) lost_pass();
        whole::timed(rows, spent);
        if (turning) whole::turn();
        if (holding_room.load(std::memory_order_relaxed) && !shedding && spent > .020) poll_cards(seconds(), true);
        if (shedding || (holding_room.load(std::memory_order_relaxed) && want_release.load(std::memory_order_relaxed) && rounds.empty())) shed_room(seconds());
        stats.gpu_wait_ms += 1e3 * spent;
        ++stats.forwards;
        taps_from = at;
        e.owed = accept && !e.reads(tiles) ? count - (tiles - 1) * B : 0;
        if (accept) went(words, count);
        else open.assign(words, words + count);
    }

    template <class F> void guarded(F&& work) {
        try {
            work();
        } catch (const std::logic_error&) {
            throw;
        } catch (...) {
            point.reset();
            broken = true;
            throw;
        }
    }

    void step(const ForgeHipBatch& b, float* logits, ForgeHipTopKRow* top, int most) {
        if (b.active_rows < 1 || b.active_rows > engine->most_rows() || !b.row_tokens) throw std::invalid_argument("too many Qwen4 rows");
        for (int r = 0; r < b.active_rows; ++r)
            if ((b.row_pos && b.row_pos[r] != b.committed_len + r) || (b.anc && b.anc[r] != (2u << r) - 1u))
                throw std::invalid_argument("Qwen4 rows must follow one another");
        guarded([&] {
            const int head_keep = top && most <= 256 ? std::max(most, 1) : FULL;
            twice([&] {
                stand_at(b.committed_len);
                pass(b.row_tokens, b.active_rows, 1, b.commit_direct != 0, b.need_logits != 0, head_keep);
            }, true);
            if (!b.need_logits) return;
            const double from = seconds();
            for (int r = 0; r < b.active_rows; ++r) {
                if (logits) std::memcpy(logits + (size_t) r * V_ALL, engine->logits_host + (size_t) r * V_ALL, (size_t) V_ALL * 4);
                if (top) pick(r, head_keep, top[r]);
            }
            stats.logits_ms += 1e3 * (seconds() - from);
        });
    }

    void pick(int r, int most, ForgeHipTopKRow& out) {
        out.count = 0;
        out.overflow = 1;
        if (most == 1 && !engine->one_program) {
            out.ids[0] = engine->best(r, &out.logits[0]);
            out.count = 1;
            out.overflow = 0;
            return;
        }
        std::vector<std::pair<float, int>> all;
        if (engine->one_program && most != FULL && !engine->searches(most)) {
            const float* x = engine->logits_host + (size_t) r * V_ALL;
            all.resize(V_ALL);
            for (int i = 0; i < V_ALL; ++i) all[(size_t) i] = {-x[i], i};
        } else for (const Side* s : {&engine->hub, &engine->twin}) {
            const int found = s->best_id[r];
            if (most == FULL || found > (int) HEAD_SOME) {
                ++stats.topk_fallbacks;
                return;
            }
            for (int i = 0; i < found; ++i) all.push_back({-s->best_value[(size_t) r * HEAD_SOME + i], s->best_id[engine->most_rows() + (size_t) r * HEAD_SOME + i]});
        }
        const int count = std::min((int) all.size(), most);
        std::partial_sort(all.begin(), all.begin() + count, all.end());
        for (int i = 0; i < count; ++i) {
            out.ids[i] = all[(size_t) i].second;
            out.logits[i] = -all[(size_t) i].first;
        }
        out.count = count;
        out.overflow = count == 0;
    }

    void accept(const ForgeHipCommit& c) {
        if (c.count <= 0) return;
        if (c.count > (int) open.size() || !c.src_rows) throw std::invalid_argument("Qwen4 commit without that many open rows");
        for (int i = 0; i < c.count; ++i)
            if (c.src_rows[i] != i) throw std::invalid_argument("Qwen4 commits rows from the first on");
        if (lost) {
            const std::vector<int32_t> again(open.begin(), open.begin() + c.count);
            open.clear();
            lost = false;
            twice([&] { pass(again.data(), c.count, 1, true, false, FULL); });
        } else {
            went(open.data(), c.count);
            open.clear();
            engine->owed = c.count;
        }
        ++stats.commits;
    }

    struct Leg {
        Engine::Flight flight;
        int at = 0, count = 0, tiles = 0, tap = 0;
        bool tapped = true;
    };

    float* taps_of(int slot) const {
        float* const base = reader ? read_taps : tap_base;
        return base ? base + (size_t) slot * TILES * B * 5 * H : nullptr;
    }

    template <class F> int read_wide(int from, bool want_head, F&& halt) {
        Engine& e = reader ? *reader : *engine;
        const int upto = (int) said.size();
        legs = 0;
        std::deque<Leg> out, past;
        int sent = from, use = 0, tap = 0;
        bool whole = true;
        char said_so[8] = {};
        const bool turns = !(GetEnvironmentVariableA("FORGE_QWEN_TURNS", said_so, sizeof said_so) && said_so[0] == '0') && !want_head && e.pairs();
        const auto land = [&] {
            const double since = seconds();
            const Leg leg = out.front();
            out.pop_front();
            const double spent = e.finish(leg.flight);
#ifdef FORGE_LOSE_PASS
            whole = whole && stats.forwards + 1 != FORGE_LOSE_PASS;
#endif
            whole = spent >= 0 && whole;
            stats.gpu_wait_ms += 1e3 * (seconds() - since);
            ++stats.forwards;
            past.push_back(leg);
            if (past.size() > SLOTS) past.pop_front();
        };
        while (whole && e.reads((upto - sent) / B) && !(sent > from && halt())) {
            const bool pair = turns && (upto - sent) / B >= 2 * e.most_tiles();
            Leg leg[2];
            for (Side* s : {&e.hub, &e.twin}) {
                s->head_keep = FULL;
                s->run.status = hipSuccess;
            }
            const double since = seconds();
            int slots[2] = {};
            float* rows[2] = {};
            for (int i = 0; i < (pair ? 2 : 1); ++i) {
                Leg& one = leg[i];
                one.at = sent;
                one.tiles = std::min((upto - sent) / B, e.most_tiles());
                one.count = one.tiles * B;
                one.tap = tap;
                slots[i] = use;
                one.tapped = one.at + one.count > upto - DRAFT_WINDOW - B;
                rows[i] = one.tapped ? taps_of(tap) : nullptr;
                look_up(said.data() + one.at, one.count, one.at, one.count, one.at);
                e.load(one.at, emb.data(), ple.data(), one.count, places.data(), use);
                sent += one.count;
                ++legs;
                use = (use + 1) % HOST_SLOTS;
                tap = (tap + 1) % SLOTS;
            }
            const double ready = seconds();
            stats.embed_ms += 1e3 * (ready - since);
            if (pair) {
                leg[0].flight = e.submit_pair(leg[0].tiles, {leg[0].at, leg[1].at}, slots, rows);
            } else {
                e.taps = rows[0];
                leg[0].flight = e.submit(want_head && sent == upto, false, false, leg[0].tiles, true, leg[0].at, slots[0]);
            }
            stats.launch_ms += 1e3 * (seconds() - ready);
            e.open(leg[0].flight);
            out.push_back(leg[0]);
            if (pair) {
                leg[1].flight = leg[0].flight;
                out.push_back(leg[1]);
            }
            while (out.size() > (turns ? 2 : 1)) land();
        }
        while (!out.empty()) land();
        if (!whole) return LOST;
        if (past.empty()) return from;
        for (; past.size() > 1; past.pop_front()) {
            const Leg& leg = past.front();
            const int first = std::max(leg.at, sent - DRAFT_WINDOW), count = leg.at + leg.count - first;
            if (drafter && leg.tapped && count > 0) drafter->context(taps_of(leg.tap) + (size_t) (first - leg.at) * 5 * H, first, count);
        }
        fed = taps_from = past.front().tapped ? past.front().at : sent;
        e.taps = taps_of(past.front().tap);
        return sent;
    }

    void read_to(int from, int reached) {
        said.resize((size_t) reached);
        turn = reached;
        engine->plain(from, reached);
    }

    bool hand_out(int from, int reached) {
        const bool over = reader->hand_over(written, from, reached, true) >= 0;
#ifdef FORGE_LOSE_HAND
        static int handed = 0;
        if (++handed == FORGE_LOSE_HAND) {
            std::fprintf(stderr, "hip_qwen4: hand-out %d from %d to %d counts as lost\n", handed, from, reached);
            return false;
        }
#endif
        return over;
    }

    void clear_room() {
        if (reader->stays) return;
        if (holding_room.load(std::memory_order_relaxed)) {
            if (want_release.load(std::memory_order_relaxed)) shed_room(seconds());
            return;
        }
        read_upto = 0;
        try {
            reader->leave();
        } catch (const std::exception& e) {
            (void) hipGetLastError();
            std::fprintf(stderr, "hip_qwen4: the reader keeps its room, %s\n", e.what());
            std::fflush(stderr);
        }
    }

    template <class F> int read_beside(int from, F&& halt) {
        Engine &w = *engine, &r = *reader;
        const auto let_go = [](Serving* s) { s->clear_room(); };
        const std::unique_ptr<Serving, decltype(let_go)> after(this, let_go);
        const auto clear = [&] {
            for (Engine* e : {&w, &r})
                for (Side* s : {&e->hub, &e->twin}) s->run.status = hipSuccess;
        };
        clear();
        w.settle_owed();
        if (!r.enter(from, (int) said.size())) {
            legs = 0;
            std::fprintf(stderr, "hip_qwen4: no room on the cards for the reader at %d, the writing program reads this prompt\n", from);
            std::fflush(stderr);
            return from;
        }
        bool given = false;
        for (int tries = 0; tries < 2; ++tries) {
            const double since = seconds();
            clear();
            static const bool all = std::getenv("FORGE_QWEN_HAND_ALL") && env_on("FORGE_QWEN_HAND_ALL");
            if (from ? r.hand_over(written, all ? 0 : std::min(read_upto, from - 1), from, false) < 0 : (r.reset(), false)) {
                read_upto = 0;
                continue;
            }
            hand_ms += 1e3 * (seconds() - since);
            const int reached = read_wide(from, false, halt);
            if (reached == LOST) {
                read_upto = 0;
                continue;
            }
            const double then = seconds();
            clear();
            given = true;
            bool over = hand_out(from, reached);
            if (!over) {
                clear();
                over = hand_out(from, reached);
            }
            if (!over) {
                read_upto = 0;
                if (from) break;
                continue;
            }
            hand_ms += 1e3 * (seconds() - then);
            w.stood(reached);
            read_upto = reached;
            if (drafter) drafter->context(r.taps, fed, reached - fed);
            fed = taps_from = reached;
            return reached;
        }
        legs = 0;
        clear();
        if (given && from) {
            broken = true;
            throw std::runtime_error("the read at " + std::to_string(from) + " was lost while the writing program took it over");
        }
        std::fprintf(stderr, "hip_qwen4: the reader lost two reads at %d, the writing program reads this prompt\n", from);
        std::fflush(stderr);
        if (given) w.reset();
        return from;
    }

    int read_again(int from, bool want_head) {
        const std::vector<int32_t> all = said;
        const int mark = point ? point->pos : 0;
        std::fprintf(stderr, "hip_qwen4: a hand-off between the cards was lost, reading %zu words again\n", all.size());
        std::fflush(stderr);
        start_over();
        const auto go = [&](int at, int upto, bool head) {
            drain();
            feed();
            said.assign(all.begin(), all.begin() + upto);
            const int reached = read_wide(at, head, [] { return false; });
            if (reached == LOST) throw std::runtime_error("the hand-off between the cards was lost twice");
            read_to(at, reached);
        };
        if (mark) {
            go(0, mark, false);
            while ((int) said.size() < mark) {
                const int at = (int) said.size();
                pass(all.data() + at, std::min(B, mark - at), 1, true, false, FULL);
            }
            keep_point();
        }
        go(mark, (int) all.size(), want_head);
        if ((int) said.size() < from) throw std::logic_error("Qwen4 read less than it had");
        return (int) said.size();
    }

    int read(const ForgeHipPrefillReq& req, float* logits, ForgeHipPrefillStats& st) {
        int rc = 0;
        guarded([&] {
            const double from = seconds();
            const ForgeHipStats was = stats;
            twice([&] {
                stand_at(req.start_pos);
                drain();
            }, true);
            if (engine->one_program) {
                feed();
                engine->settle_owed();
            }
            if (reader && hold_gov.mode == HoldMode::kAuto) {
                const double now = seconds();
                poll_cards(now);
                if (holding_room.load(std::memory_order_relaxed) && want_release.load(std::memory_order_relaxed)) shed_room(now);
                else if (!holding_room.load(std::memory_order_relaxed) && want_retake.load(std::memory_order_relaxed)) retake_room(now);
            }
            const auto halt = [&] { return (req.cancel_flag && *req.cancel_flag) || (req.max_chunks > 0 && st.chunks_done >= req.max_chunks); };
            const auto tell_head = [&](int count) { std::memcpy(logits, engine->logits_host + (size_t) (engine->one_program ? count - 1 : (count - 1) % B) * V_ALL, (size_t) V_ALL * 4); };
            const bool want = req.want_logits && logits;
            const int base = (int) said.size();
            if (req.count > CONTEXT - base) throw std::out_of_range("Qwen4 is out of positions");
            const bool plain = turn == base && std::none_of(req.tokens, req.tokens + req.count, [](int32_t word) { return word < 0; });
            if (const int wide = (req.count - 1) / B * B; plain && reader && reader->reads(wide / B) && (reader->stays || holding_room.load(std::memory_order_relaxed) || wide > ROOM_WORDS)) {
                drain();
                feed();
                said.insert(said.end(), req.tokens, req.tokens + wide);
                hand_ms = 0;
                bring_rows(base, wide);
                widen_room((int) said.size());
                const int reached = read_beside(base, [&] {
                    st.chunks_done = legs;
                    return halt();
                });
                read_to(base, reached);
                st.tokens_done = reached - base;
                st.chunks_done = legs;
                std::fprintf(stderr, "hip_qwen4: read %d words at %d in %.1f ms, %.1f ms of it handing over, %.1f ms making room for %zu and %zu MB\n", st.tokens_done, base, 1e3 * (seconds() - from), hand_ms, reader->room_ms, reader->room_bytes(false) >> 20, reader->room_bytes(true) >> 20);
                std::fflush(stderr);
            } else if (plain && engine->reads(req.count / B)) {
                drain();
                feed();
                said.insert(said.end(), req.tokens, req.tokens + req.count);
                int reached = read_wide(base, want, [&] {
                    st.chunks_done = legs;
                    return halt();
                });
                if (reached == LOST) reached = read_again(base, want);
                read_to(base, reached);
                st.tokens_done = reached - base;
                st.chunks_done = legs;
                if (want && st.tokens_done == req.count) tell_head(req.count);
            } else if (plain && engine->one_program && req.count > engine->most_rows()) {
                said.insert(said.end(), req.tokens, req.tokens + req.count);
                bring_rows(base, req.count);
                said.resize((size_t) base);
            }
            const int before = st.chunks_done, already = st.tokens_done;
            while (st.tokens_done < req.count) {
                if (st.tokens_done && halt()) {
                    st.yielded = 1;
                    rc = 3;
                    break;
                }
                const int left = req.count - st.tokens_done, tiles = std::clamp(left / B, 1, engine->most_tiles()), count = std::min(left, engine->one_program ? engine->most_rows() : tiles * B);
                const bool head = count == left && want;
                twice([&] { pass(req.tokens + st.tokens_done, count, tiles, true, head, FULL); });
                if (head) tell_head(count);
                st.tokens_done += count;
                st.chunks_done = engine->one_program ? before + (st.tokens_done - already) / PASS_CHUNK : st.chunks_done + 1;
            }
            st.chunks_done = std::max(st.chunks_done, 1);
            st.total_ms = 1e3 * (seconds() - from);
            st.tok_per_s = st.total_ms > 0 ? 1e3 * st.tokens_done / st.total_ms : 0;
            st.embed_ms = stats.embed_ms - was.embed_ms;
            st.gpu_wait_ms = stats.gpu_wait_ms - was.gpu_wait_ms;
        });
        return rc;
    }

    int propose(int at, int32_t word, int most, int32_t* words, float* sure) {
        if (!drafter || !chats.live() || at != (int) said.size() || !open.empty() || at <= fed) return 0;
        int found = 0;
        try {
            guarded([&] {
                if (!rounds.empty()) {
                    open_draft(word);
                    if (drafter->settle(rounds.front().ask, drafter->back) && draft_real) found = tell(drafter->read(word, at), most, words, sure);
                    return;
                }
                feed(std::min(B, at - fed));
                table.embed_row_raw(word, anchor.data());
                const draft::Proposal p = drafter->propose(engine->taps + (size_t) (fed - taps_from) * 5 * H, fed, at - fed, word, anchor.data());
                fed = at;
                found = tell(p, most, words, sure);
            });
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "hip_qwen4: no draft, %s\n", e.what());
            std::fflush(stderr);
            return 0;
        }
        return found;
    }

    int worth(const draft::Proposal& p, int most) const {
        const int all = std::min(p.count, most);
        if (!engine->one_program) return all;
        static constexpr double PASS_MS[whole::Shape::rows] = {4.80, 5.18, 5.58, 6.02, 6.53, 7.08, 7.73, 8.43};
        static const double pace = [] { const char* v = std::getenv("FORGE_QWEN_PACE"); return v ? std::atof(v) : .35; }();
        double reach = 1, words = 1, best = 1 - pace * PASS_MS[0];
        int count = 0;
        for (int i = 0; i < all; ++i) {
            words += reach *= p.prob[i];
            const double gain = words - pace * PASS_MS[i + 1];
            if (gain > best) {
                best = gain;
                count = i + 1;
            }
        }
        return count;
    }

    int tell(const draft::Proposal& p, int most, int32_t* words, float* sure) const {
        const int count = worth(p, most);
        for (int i = 0; i < count; ++i) {
            words[i] = p.token[i];
            if (sure) sure[i] = p.prob[i];
        }
        return count;
    }
};

struct Door : Serving {
    using Serving::Serving;
    auto enter(forge::door::Call) { return std::unique_lock<std::mutex>(door); }
    void left() { last_call = seconds(); }
    void forward(const ForgeHipBatch& b, float* logits, float*) { step(b, logits, nullptr, 0); }
    void forward_topk(const ForgeHipBatch& b, ForgeHipTopKRow* top, int most, float* taps) {
        if (taps) throw std::invalid_argument("Qwen4 drafts inside its own DLL");
        step(b, nullptr, top, most);
    }
    void commit(const ForgeHipCommit& c) { accept(c); }
    int prefill(const ForgeHipPrefillReq& r, float* logits, ForgeHipPrefillStats& st) { return read(r, logits, st); }
    void embed_raw(int32_t word, float* to) { table.embed_row_raw(word, to); }
    void noise(uint64_t seed, float heat, float) {
        if (!drafter) return;
        drafter->noise_seed = seed;
        drafter->noise_heat = heat;
    }
    void shelve(bool out, int place, const char* path, int, const uint32_t* const*, int count) { out ? put_away(place, path, count) : take_out(place, path, count); }
    void tell(ForgeHipInfo& to) const {
        to.layers = LAYERS;
        to.vocab = V_ALL;
        to.kv_heads = QSA_KVH;
        to.head_dim = QSA_HD;
        to.rows = engine->most_rows();
        to.direct_p2p = 1;
        to.load_seconds = load_seconds;
    }
};

}
}

using QwenDoor = forge::qwen4::Door;
FORGE_DOOR_ENGINE(QwenDoor)
FORGE_DOOR_PREFILL(QwenDoor)
FORGE_DOOR_PROPOSE(QwenDoor)
FORGE_DOOR_LEND(QwenDoor)
FORGE_DOOR_CHATS(QwenDoor)
FORGE_DOOR_DROP(QwenDoor)
FORGE_DOOR_SHOW_AT(QwenDoor)
FORGE_DOOR_CALL(QwenDoor, forge_hip_keep_point, Change, true, e.keep_point())
