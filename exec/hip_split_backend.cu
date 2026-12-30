#include "split_drafter.hpp"
#include "door.hpp"
#include "hip_glimmer_embed.hpp"
#include <chrono>
#include <cstdio>
#include <immintrin.h>
#include <stdexcept>

namespace forge::split {

void quit(const char* what, int) { throw std::runtime_error(what); }

__global__ void __launch_bounds__(256) tap_push(const float* taps, const u32* rows, int count, V* to, int own) {
    constexpr int WIDE = TAPS * HH / 4;
    const int i = blockIdx.x * 256 + threadIdx.x, at = i % WIDE;
    if (i >= count * WIDE) return;
    const f32x4 v = ((Gptr<const f32x4>) taps)[(size_t) rows[i / WIDE] * WIDE + at];
    tp::st4(to + (size_t) (i / WIDE) * TAPS * H + at / (HH / 4) * H + own * HH + at % (HH / 4) * 4, __builtin_bit_cast(v4, v));
}
__global__ void __launch_bounds__(32) both_halves(V* half, V* bell, u32 seq) {
    if (threadIdx.x) return;
    FENCE;
    const u64 start = tp::rtc();
    while (tp::ldv(half) != seq)
        if (tp::rtc() - start > relay::kMaxTicks) return;
    tp::stv(bell, seq);
}
__global__ void __launch_bounds__(32) ring_bell(V* bell, u32 seq) {
    if (threadIdx.x) return;
    FENCE;
    tp::stv(bell, seq);
}

inline double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Server : door::Quiet {
    static inline Server* running = nullptr;
    static inline float shared_taps[4]{};
    Side hub, twin, small;
#ifdef FORGE_SPLIT_READS
    reading::MarkPaper marks;
#endif
    Side* sides[2] = {&hub, &twin};
    std::vector<Side*> every{&hub, &twin};
    tp::PeerChannel link;
    hip_bridge::EmbedTable embed;
    int layers, window, ring, pool, globals = 0;
    float* embeddings = nullptr;
    u32 *ask = nullptr, *plan = nullptr, *pushed = nullptr, *order = nullptr;
    u64* pools[2] = {};
    std::vector<std::vector<u32>> shadow[2];
    V* flag = nullptr;
    u32 tries = 0;
    static constexpr double EARLY = 1.5e-3;
    double load_seconds = 0, spell = 0;
    ForgeHipStats stats{};
    const void* bell_host = nullptr;
    V *bell = nullptr, *half = nullptr;
    int since_sit = 1, chats = 1, chat = 0, other = -1;
    Ahead ahead;
    std::function<void()> foreseer;
    std::function<void(int, int)> tap_put;
    std::function<void()> tap_wait;
    struct Flight {
        bool up = false;
        u32 epoch = 0, key = 0;
        int filled = 0, rows = 0, logits = 0, direct = 0, most = 0, want = 0, filled_two = 0;
        double since = 0;
    } next;

    static inline std::function<std::shared_ptr<Copies>(Server&)> on_loading;
    std::shared_ptr<Copies> copies;

    explicit Server(const ForgeHipConfig& c) : layers(c.layers > 0 ? c.layers : LAYERS), window(c.window > 0 ? c.window : REACH), ring(c.ring > 0 ? c.ring : 2176), pool((c.pool_pages > 0 ? c.pool_pages : (c.ctx + PAGE - 1) / PAGE + 16) * PAGE) {
        if (!c.hub_pack || !c.twin_pack || !c.model_dir) throw std::invalid_argument("hub_pack, twin_pack and model_dir are needed");
        if (layers < 1 || layers > LAYERS || ring % PAGE || ring < window + PAGE) throw std::invalid_argument("the split engine wants 1 to 52 layers and a ring of whole 64-slot pages, one longer than the window");
        const double from = seconds();
        bus::Card cards[3];
        const int one = c.bus_hub > 0 ? c.bus_hub : 3, two = c.bus_twin > 0 ? c.bus_twin : 6;
        if (F3) bus::select({one, two, 12}, cards);
        else bus::select({one, two}, cards);
        twin.own = 1;
        hub.mem.card = cards[0];
        twin.mem.card = cards[1];
#ifdef FORGE_SPLIT_READS
        marks.prepare(cards[0], cards[0], (size_t) (layers - layers / 4) * ring * reading::SLOT_WORDS * 4);
#endif
        std::future<void> words = std::async(std::launch::async, [&] { embed.load(c.model_dir); });
        if (F3) {
            small.own = 2;
            small.mem.card = cards[2];
        }
        load_split(hub, c.hub_pack, twin, c.twin_pack, F3 ? &small : nullptr, layers, ring, pool, false, on_loading && layers == LAYERS ? [&] { return copies = on_loading(*this); } : MakeCopies());
        if (F3) {
            join_third(small, sides, (V*) hub.mem.shared<u32>(FAR_WORDS));
            small.run.stream = stream_on(small.mem);
            ok(hipDeviceSynchronize());
            every.push_back(&small);
        }
        globals = layers / 4;
        embeddings = hub.mem.shared<float>(B * H);
        std::fill_n(embeddings, B * H, 1.f);
        ask = hub.mem.shared<u32>(ASK_WORDS);
        plan = hub.mem.shared<u32>((2 + LAYERS / 4) * B);
        pushed = hub.mem.shared<u32>(B);
        order = hub.mem.shared<u32>(ORDER_WORDS);
        flag = (V*) hub.mem.shared<u32>(16);
        half = (V*) twin.mem.get<u32>(16);
        for (Side* s : sides) {
            std::vector<u64> at;
            for (const Weights& w : s->layer) {
                at.push_back((u64) (uintptr_t) w.keys);
                at.push_back((u64) (uintptr_t) w.values);
                at.push_back((u64) (uintptr_t) w.meta);
            }
            pools[s->own] = s->mem.get<u64>(at.size());
            s->mem.put(pools[s->own], at.data(), at.size() * 8);
            shadow[s->own].resize(globals);
            ok(hipDeviceSynchronize());
        }
        if (!link.open(cards[0].dev, cards[1].dev, WIRE_WORDS * 4)) quit("the link between the cards did not open");
        if (F3 && link.direct()) {
            hub.relay_far = true;
            twin.relay_far = true;
        }
        for (int i = 0; i < 2; ++i) {
            Side& s = *sides[i];
            s.mem.here();
            s.run.stream = stream_on(s.mem);
            s.rx = link[i].rx;
            s.tx = link[i].tx.argument();
            s.rx_stop = link[i].rx_stop;
            s.tx_stop = link[i].tx_stop.argument();
        }
        join_norms(sides, (V*) hub.mem.shared<u32>(2 * NORM_WORDS));
        for (Side* s : every)
            if (!link.keep(s->mem.card.dev, s->ledger)) quit("the link between the cards cannot keep another ledger");
        ahead.furnish(every);
        words.get();
#ifdef FORGE_SPLIT_READS
        marks.ready();
#endif
        load_seconds = seconds() - from;
        std::fprintf(stderr, "forge split loaded %d layers in %.2f s (%s, %.0f MiB of keys and values a card)\n", layers, load_seconds, link.direct() ? "card to card" : "through host memory", (double) kv_bytes() / (1 << 20));
        std::fflush(stderr);
        running = this;
    }
    ~Server() {
        ahead.stand_down();
        if (running == this) running = nullptr;
        for (Side* s : every)
            if (s->run.stream) {
                (void) hipSetDevice(s->mem.card.dev);
                (void) hipStreamSynchronize(s->run.stream);
            }
        link.close();
    }
    uint64_t kv_bytes() const { return ((uint64_t) (layers - globals) * (ring + PAGE) + (uint64_t) globals * (pool + PAGE)) * (HD * 2 + 16); }

    void set_pages(int count, int pages, const uint32_t* const* books, int whose) {
        if (pages <= 0) return;
        if (count != globals || pages * PAGE > pool) throw std::invalid_argument("the page tables do not fit this engine");
        for (Side* s : sides)
            for (int g = 0; g < globals; ++g) {
                auto& last = shadow[s->own][whose * globals + g];
                if ((int) last.size() == pages && !std::memcmp(last.data(), books[g], pages * 4u)) continue;
                last.assign(books[g], books[g] + pages);
                s->mem.here();
                ok(hipMemcpyAsync(s->layer[4 * g + 3].pages + (size_t) whose * (pool / PAGE), last.data(), pages * 4u, hipMemcpyHostToDevice, s->run.stream));
            }
    }
    Ask asking(int filled, int want, int filled_two, int rows) const {
        const int ring_at = ring / PAGE, book_at = pool / PAGE;
        Ask a{filled, window, want, chat * ring_at, chat * book_at};
        a.active_rows = rows;
        if (other >= 0) {
            a.filled_two = filled_two;
            a.ring_at_two = other * ring_at;
            a.book_at_two = other * book_at;
            a.cut = FORGE_HIP_CUT;
        }
        return a;
    }
    void launch(int filled, int rows, int logits, int direct, int most, bool all, int filled_two = 0) {
        if (rows < 1 || rows > B) throw std::invalid_argument("a pass holds 1 to 16 rows");
        if (logits && !hub.head.codes) throw std::logic_error("no head is loaded below 52 layers");
        if (std::max(filled, filled_two) > pool) throw std::out_of_range("the context is longer than the pool");
        const double from = seconds();
        const int want = !logits ? NO_HEAD : all || most < 1 || most > 256 ? ALL_LOGITS : most;
        const u32 epoch = link.reserve(layers + 1);
        if (!epoch) quit("no tags left between the cards");
        next = {true, epoch, ++tries, filled, rows, logits, direct, most, want, filled_two, from};
        for (Side* s : every) {
            s->run.status = hipSuccess;
            s->go(1, 32, gate, flag, next.key);
        }
        Pass{{&hub, &twin}, layers, epoch, false, F3 ? &small : nullptr}.queue(asking(filled, want, filled_two, rows), ask, embeddings, false);
        for (Side* s : every) {
            ok(s->run.status);
            s->mem.here();
            (void) hipStreamQuery(s->run.stream);
        }
        stats.launch_ms += 1e3 * (seconds() - from);
    }
    void write(const ForgeHipBatch& a) {
        const double from = seconds();
        for (int b = 0; b < B; ++b) {
            const bool on = b < a.active_rows;
            if (on) embed.embed_row(a.row_tokens[b], embeddings + (size_t) b * H);
            ask[AT_POS + b] = on ? a.row_pos[b] : 0;
            ask[AT_KIN + b] = on ? a.anc[b] : 1u << b;
            ask[AT_LOCAL + b] = on && a.commit_direct ? chat * ring + a.write_slots_local[b] : -1;
            ask[AT_GLOBAL + b] = on && a.commit_direct ? a.write_slots_global[b] : -1;
        }
        _mm_sfence();
        stats.embed_ms += 1e3 * (seconds() - from);
    }
    void foresee() {
        for (const double due = seconds() + spell - EARLY; seconds() < due && *(const volatile u32*) (hub.told + 16) != next.epoch;) _mm_pause();
        const double from = seconds();
        std::fill_n(ahead.say, ORDER_WORDS, 0u);
        ++ahead.key;
        ahead.swap();
        for (Side* s : sides) {
            s->run.status = hipSuccess;
            ahead.shut(*s, 0);
            s->go(1, 64, bring, ahead.say, s->order, ORDER_WORDS);
            put_away(*s);
        }
        foreseer();
        ahead.swap();
        ahead.stage = Ahead::WAITING;
        ahead.since = std::chrono::steady_clock::now();
        stats.launch_ms += 1e3 * (seconds() - from);
    }
    void put_away(Side& s) { s.go(layers * B, 128, keep, pools[s.own], plan, s.order, chats * ring / PAGE, pool / PAGE); }
    void land(bool looking = false) {
        next.up = false;
        *flag = next.key;
        _mm_sfence();
        const double from = seconds();
        if (looking) foresee();
        until_done(every, next.epoch, next.epoch);
        spell = seconds() - from;
        stats.gpu_wait_ms += 1e3 * (seconds() - from);
    }
    void fly(bool looking = false) {
        land(looking);
        all_went_on(every, next.epoch, next.epoch, "hand-off lost");
        ++stats.forwards;
    }
    void collect(ForgeHipTopKRow* out) {
        const double from = seconds();
        for (int b = 0; b < next.rows; ++b) {
            ForgeHipTopKRow& r = out[b];
            r.count = r.overflow = 0;
            if (next.want == ALL_LOGITS) {
                r.overflow = 1;
                continue;
            }
            if (next.want == BEST) {
                const Side* top = &hub;
                for (const Side* s : every)
                    if (s->best && s->best[2 * b] > top->best[2 * b]) top = s;
                r.count = 1;
                r.logits[0] = top->best[2 * b];
                r.ids[0] = token_of(top->own, (int) top->best[2 * b + 1]);
                continue;
            }
            u32 lim[3] = {}, cur[3] = {};
            const Side* src[3] = {};
            int cards_n = 0, total_n = 0;
            for (const Side* s : every) {
                if (!s->best) continue;
                const u32 cnt = s->ranked[b];
                r.overflow |= cnt > (u32) RANKED;
                src[cards_n] = s;
                lim[cards_n] = std::min(cnt, (u32) RANKED);
                total_n += (int) lim[cards_n];
                ++cards_n;
            }
            if (r.overflow || !total_n) {
                r.overflow = 1;
                ++stats.topk_fallbacks;
                continue;
            }
            r.count = std::min(total_n, next.want);
            for (int i = 0; i < r.count; ++i) {
                int best_c = -1, best_id = 0;
                float best_v = -1e38f;
                for (int c = 0; c < cards_n; ++c) {
                    if (cur[c] >= lim[c]) continue;
                    const Side* s = src[c];
                    const float v = s->ranked_values[b * RANKED + cur[c]];
                    const int id = token_of(s->own, (int) s->ranked_ids[b * RANKED + cur[c]]);
                    if (best_c < 0 || v > best_v || (v == best_v && id < best_id)) {
                        best_c = c;
                        best_v = v;
                        best_id = id;
                    }
                }
                r.ids[i] = best_id;
                r.logits[i] = best_v;
                ++cur[best_c];
            }
        }
        stats.logits_ms += 1e3 * (seconds() - from);
    }
    void take_logits(int rows, float* to) {
        const double from = seconds();
        for (Side* s : every)
            if (s->logits) take_rows(*s, rows, to);
        stats.logits_ms += 1e3 * (seconds() - from);
    }

    void queue_ahead(int filled, int rows, int logits, int direct, int count, int pages, const uint32_t* const* books, int most) {
        if (next.up) return;
        if (other >= 0) throw std::logic_error("two chats are seated");
        set_pages(count, pages, books, chat);
        launch(filled, rows, logits, direct, most, false);
        ++stats.queue_aheads;
    }
    void queue_two(const ForgeHipPair& p, int most) {
        if (next.up) throw std::logic_error("another pass is already queued");
        if (other < 0) throw std::logic_error("one chat is seated");
        set_pages(p.num_global_layers, p.num_global_pages[0], p.global_page_tables[0], chat);
        set_pages(p.num_global_layers, p.num_global_pages[1], p.global_page_tables[1], other);
        launch(p.committed_len[0], B, 1, 0, most, false, p.committed_len[1]);
        ++stats.queue_aheads;
    }
    void fire_topk(const ForgeHipBatch& a, ForgeHipTopKRow* out, int most) {
        if (!next.up || next.filled != a.committed_len || next.rows != a.active_rows || next.logits != a.need_logits || next.direct != a.commit_direct || next.most != most) throw std::logic_error("the pass queued ahead is not the one asked for");
        ahead.stand_down();
        const bool late = seconds() - next.since > 0.5;
        write(a);
        if (late) {
            land();
            launch(a.committed_len, a.active_rows, a.need_logits, a.commit_direct, most, false, next.filled_two);
        }
        const bool looking = foreseer && a.need_logits && since_sit > 0;
        if (since_sit < 2) ++since_sit;
        fly(looking);
        if (a.need_logits && out) collect(out);
    }
    void run(const ForgeHipBatch& a, float* logits, ForgeHipTopKRow* out, int most, float* taps) {
        if (next.up) throw std::logic_error("another pass is already queued");
        if (other >= 0) throw std::logic_error("two chats are seated");
        ahead.stand_down();
        write(a);
        set_pages(a.num_global_layers, a.num_global_pages, a.global_page_tables, chat);
        launch(a.committed_len, a.active_rows, a.need_logits, a.commit_direct, most, !out);
        fly();
        if (a.need_logits && out) collect(out);
        else if (a.need_logits && logits) take_logits(a.active_rows, logits);
        if (taps) {
            const double from = seconds();
            for (int b = 0; b < a.active_rows; ++b) take_taps(b, taps + (size_t) b * TAPS * H);
            stats.tap_ms += 1e3 * (seconds() - from);
        }
    }
    void forward(const ForgeHipBatch& a, float* logits, float* taps = nullptr) { run(a, logits, nullptr, 0, taps); }
    void forward_topk(const ForgeHipBatch& a, ForgeHipTopKRow* out, int most, float* taps = nullptr) { run(a, nullptr, out, most, taps); }

    void take_taps(int row, float* to) {
        float part[TAPS * HH];
        for (Side* s : sides) {
            s->mem.take(part, s->taps + (size_t) row * TAPS * HH, sizeof part);
            for (int i = 0; i < TAPS; ++i) std::memcpy(to + i * H + s->own * HH, part + i * HH, HH * 4u);
        }
    }
    void push_taps(const int32_t* rows, int32_t count, float* to, uint32_t* bell_, uint32_t seq) {
        if (count <= 0) return;
        if (count > B) throw std::invalid_argument("more taps than rows");
        const double from = seconds();
        for (int i = 0; i < count; ++i) {
            if (rows[i] < 0 || rows[i] >= B) throw std::out_of_range("no such tap row");
            pushed[i] = rows[i];
        }
        _mm_sfence();
        if (to == shared_taps) return;
        hub.mem.here();
        if (bell_host != bell_) {
            void* there = nullptr;
            bell = (V*) (hipHostGetDevicePointer(&there, bell_, 0) == hipSuccess && there ? there : bell_);
            bell_host = bell_;
        }
        for (Side* s : sides) {
            s->run.status = hipSuccess;
            s->go((count * (TAPS * HH / 4) + 255) / 256, 256, tap_push, s->taps, pushed, count, (V*) to, s->own);
            if (s->own) s->go(1, 32, both_halves, half, bell, seq);
            else s->go(1, 32, ring_bell, half, seq);
            ok(s->run.status);
            (void) hipStreamQuery(s->run.stream);
        }
        ++stats.tap_pushes;
        stats.tap_ms += 1e3 * (seconds() - from);
    }
    void read_taps(const int32_t* rows, int32_t count, float* to) {
        ahead.stand_down();
        const double from = seconds();
        for (int i = 0; i < count; ++i) {
            if (rows[i] < 0 || rows[i] >= B) throw std::out_of_range("no such tap row");
            take_taps(rows[i], to + (size_t) i * TAPS * H);
        }
        stats.tap_ms += 1e3 * (seconds() - from);
    }
    bool direct() const { return link.direct(); }
    void tell(ForgeHipInfo& to) const {
        to.layers = layers;
        to.vocab = V_ALL;
        to.kv_heads = 2;
        to.head_dim = HD;
        to.rows = B;
        to.direct_p2p = direct() ? 1 : 0;
        to.fp16_wire = 1;
        to.hub_kv_bytes = to.twin_kv_bytes = kv_bytes();
        to.load_seconds = load_seconds;
    }
    void embed_raw(int32_t token, float* to) const { embed.embed_row_raw(token, to); }
    void commit(const ForgeHipCommit& c, int first_of_two = B) {
        if (c.count <= 0) return;
        if (c.count > B || c.num_global_layers != globals) throw std::invalid_argument("that commit does not fit this engine");
        const double from = seconds();
        const bool queued = ahead.ready(Ahead::WAITING) && !ahead.say[KEPT_ROWS];
        if (!queued) ahead.stand_down();
        std::memcpy(plan, c.src_rows, c.count * 4u);
        for (int i = 0; i < c.count; ++i) plan[B + i] = (i < first_of_two ? chat : other) * ring + c.dst_slots_local[i];
        for (int g = 0; g < globals; ++g) std::memcpy(plan + (2 + g) * B, c.dst_slots_global[g], c.count * 4u);
        (queued ? ahead.say : order)[KEPT_ROWS] = c.count;
        _mm_sfence();
        if (!queued)
            for (Side* s : sides) {
                s->run.status = hipSuccess;
                s->go(1, 64, bring, order, s->order, ORDER_WORDS);
                put_away(*s);
                ok(s->run.status);
                (void) hipStreamQuery(s->run.stream);
            }
        ++stats.commits;
        stats.commit_ms += 1e3 * (seconds() - from);
    }
};

struct Drafting : door::Quiet {
    const double from = seconds();
    Server& server;
#ifdef FORGE_SPLIT_READS
    struct DraftPaper : reading::MarkPaper {
        explicit DraftPaper(Server& s) { prepare(s.hub.mem.card, s.twin.mem.card, 2 * reading::FOLD); }
    } marks{server};
    std::vector<reading::Folded> folded;
#endif
    draft::Drafter drafter;
    ForgeDrafterStats& stats = drafter.stats;
    double load_seconds;
    uint32_t bell = 0;
    static Server& host() {
        if (!Server::running) throw std::logic_error("this drafter shares the split engine's cards: make the engine first");
        return *Server::running;
    }
    explicit Drafting(const ForgeHipDrafterConfig& c)
        : server(host()),
          drafter(server.hub, server.twin, F3 ? &server.small : nullptr, {c.drafter_dir, c.model_dir, c.vocab_order_file, c.mask_id > 0 ? c.mask_id : exec::kDrafterMaskId}, [this](int t, float* to) { server.embed_raw(t, to); }, [this](u32 n) { return server.link.reserve(n); }) {
#ifdef FORGE_SPLIT_READS
        marks.ready();
#endif
        drafter.ahead = &server.ahead;
        server.foreseer = [this] { drafter.foresee(server.pushed); };
        server.tap_put = [this](int at, int n) { drafter.put_rows(at, n, drafter.straight, false); };
        server.tap_wait = [this] { drafter.settle_pair(); };
        load_seconds = seconds() - from;
        std::fprintf(stderr, "forge split drafter loaded in %.2f s\n", load_seconds);
        std::fflush(stderr);
    }
    ~Drafting() {
        server.ahead.stand_down();
        server.foreseer = nullptr;
        server.tap_put = nullptr;
        server.tap_wait = nullptr;
    }
    void reset() { drafter.window.reset(); }
    void rewind(int len) { drafter.window.rewind(len); }
    void bind_runtime(void*, void*, int, float** taps, uint32_t** bell_, uint32_t* helper) {
        if (taps) *taps = Server::shared_taps;
        if (bell_) *bell_ = &bell;
        if (helper) *helper = 0;
    }
    void ctx_put(int at, int count, const float* taps) { drafter.put(at, count, taps); }
    void ctx_put_peer(int at, int count, uint32_t, int nosync) { drafter.put_rows(at, count, server.pushed, !nosync); }
    void submit(int at, int token) { drafter.submit(at, token); }
    void collect(ForgeHipDraftOut* out) { drafter.collect(*out); }
    void draft(int at, int token, ForgeHipDraftOut* out) {
        submit(at, token);
        collect(out);
    }
    void pair(int token, const int32_t* cand, const float* hp, float* out) { drafter.compare(token, cand, hp, out); }
    void head_add(const int32_t* tokens, int count) { drafter.add(tokens, count); }
    void tell(ForgeDrafterInfo& to) const {
        to.vocab = V_ALL;
        to.hidden = H;
        to.layers = draft::LAYERS_D;
        to.window = draft::WIN;
        to.block_size = B;
        to.top_k = draft::BEST_OF;
        to.head_n = draft::KEPT;
        to.head_extra = drafter.added;
        to.dend = drafter.window.dend();
        to.jmin = drafter.window.jmin();
        to.kv_fp16 = 1;
        to.load_seconds = load_seconds;
    }
};

}

using forge::split::Drafting;
FORGE_DOOR_DRAFTER(Drafting)
#ifndef FORGE_SPLIT_READS
FORGE_DOOR_ENGINE(forge::split::Server)
FORGE_DOOR_AHEAD(forge::split::Server)
#endif
extern "C" FORGE_HIP_API void forge_drafter_begin(const char* drafter_dir, const char* model_dir, const char* order) {
    try {
        if (drafter_dir && model_dir && order) forge::split::draft::Kits::begin({drafter_dir, model_dir, order});
    } catch (const std::exception&) {
    }
}
