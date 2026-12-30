#define FORGE_SPLIT_READS
#include "split_drafter.hpp"
#include "split_reader.cuh"

namespace forge::split::reading {
constexpr int kMarksAChat = 4;
constexpr size_t FOLD = (size_t) draft::LAYERS_D * draft::KV * draft::HOLD * 4;
struct Folded {
    uint8_t* at[2] = {};
    exec::WindowTracker window{draft::WIN};
};
struct MarkPaper {
    Memory paper[2];
    uint8_t* spare[2][kMarksAChat] = {};
    int left[2] = {};
    std::future<void> filling;
    void prepare(bus::Card one, bus::Card two, size_t bytes) {
        paper[0].card = one;
        paper[1].card = two;
        filling = std::async(std::launch::async, [this, bytes] {
            for (int i = 0; i < 2; ++i)
                for (auto& slot : spare[i]) {
                    slot = paper[i].shared<uint8_t>(bytes);
                    ++left[i];
                }
        });
    }
    void ready() {
        if (filling.valid()) filling.get();
    }
    uint8_t* take(int i, size_t bytes) {
        return left[i] ? spare[i][--left[i]] : paper[i].shared<uint8_t>(bytes);
    }
};
}

#include "hip_split_backend.cu"
#include "split_scan.cuh"
#include "stage_line.hpp"
#include <array>
#include <map>
#include <windows.h>

namespace forge::split::reading {

static_assert(F3 > 0, "the reader takes its spare rows from the third card");
constexpr int LAST = LAYERS - 1;
static_assert(TAPPED[TAPS - 1] < LAST, "the last layer is read for its keys and values alone");
constexpr int KEPT = 2 * F1, SPARE = F3, SLOTS = 6, STAGES = StageLine::STAGES, SPLITS_FAR = 28;
constexpr int SHORT_READ = 480, TAP_ROWS = 2048 + 2 * CHUNK, LANES = 2 * SLOTS, DEEP = 4, LOAD = 2 * LAYERS, STAGED = LANES * LOAD * CHUNK, SLOT_BYTES = SLOT_WORDS * 4;

struct Lifted {
    const uint4* codes;
    const SO* scales;
    const float* lift;
};
struct Layer {
    Lifted a[2], o[2], f[2], d[2], f3, d3;
    const float *pre, *post_attn, *ffn, *post_ffn;
    u32 *keys[2], *values[2], *pages = nullptr;
    float* meta[2];
    u32 *fours[2], *tiles[2];
    float* notes[2];
    const u32 *plan_a, *plan_o, *plan_f, *plan_d;
    int na, no, nf, nd;
    const float *mid_a, *mid_f, *mid_d;
    float least_a, least_f, least_d;
};
struct Centres {
    float a[H], f[H], d[KEPT + SPARE], least[3];
};
#ifdef FORGE_READ_SEEN
struct Seen {
    float a[8][H], f[8][H], d[2][KEPT + SPARE];
};
constexpr int SEEN_CHUNKS = 16;
#endif
struct Place {
    std::vector<u32*> keys[2], values[2];
    std::vector<float*> meta[2];
};
struct Part {
    int stage, l, h, from, count;
    u32* at;
};
struct Ring {
    u32 *keys[2], *values[2];
    float* meta[2];
};
struct Stage {
    Side* card;
    Memory mem;
    hipStream_t st = nullptr;
    int from, to, fed_from, fed_to, near_parts, far_parts;
    std::vector<Layer> layer;
    Layer before;
    std::vector<std::vector<Ring>> rings;
    u32 *xa, *xf, *xo, *xd, *xd3, *q[2], *pos;
    u64* inc;
    float *ones, *none, *res, *raw[2], *oo, *of, *of3, *od, *od3, *part[2], *qf[2];
    float2* zr[2];
};

struct Span {
    int from, to, fed_from, fed_to;
};
inline int halves(int i) {
    float v[STAGES] = {19.f, 19.5f, 13.5f};
    if (const char* text = std::getenv("FORGE_READ_PIPE")) (void) std::sscanf(text, "%f,%f,%f", v, v + 1, v + 2);
    return (int) (2 * v[i]);
}
inline std::array<Span, STAGES> spans() {
    std::array<Span, STAGES> all{};
    for (int i = 0, at = 0; i < STAGES; ++i) {
        const int to = at + halves(i);
        all[i] = {(at + 1) / 2, (to + 1) / 2, at / 2, to / 2};
        at = to;
    }
    if (all[STAGES - 1].to != LAYERS || all[STAGES - 1].fed_to != LAYERS) throw std::invalid_argument("FORGE_READ_PIPE must add up to 52 layers");
    return all;
}

struct Copier {
    Memory& to;
    std::vector<uint8_t> tmp;
    template <class T> T* operator()(const Side& from, const T* p, size_t n) {
        if (tmp.size() < n * sizeof(T)) tmp.resize(n * sizeof(T));
        const_cast<Side&>(from).mem.take(tmp.data(), p, n * sizeof(T));
        T* const q = to.get<T>(n);
        to.put(q, tmp.data(), n * sizeof(T));
        return q;
    }
};

struct Post {
    static constexpr size_t BAG = (size_t) 4 << 20;
    std::vector<uint8_t*> bags;
    size_t used = BAG;
    Post() = default;
    Post(const Post&) = delete;
    ~Post() {
        for (uint8_t* b : bags) (void) hipHostFree(b);
    }
    template <class T> void operator()(T* to, const T* from, size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes > BAG) throw std::invalid_argument("too large a piece for the small copies");
        if (used + bytes > BAG) {
            ok(hipHostMalloc((void**) &bags.emplace_back(nullptr), BAG));
            used = 0;
        }
        uint8_t* const at = bags.back() + used;
        std::memcpy(at, from, bytes);
        ok(hipMemcpyAsync(to, at, bytes, hipMemcpyHostToDevice, nullptr));
        used += (bytes + 255) / 256 * 256;
    }
};

struct Early : Copies {
    Memory mem[STAGES];
    std::map<const void*, void*> copy[STAGES];

    explicit Early(Server& s) {
        const auto all = spans();
        Side* const cards[STAGES] = {&s.hub, &s.twin, &s.small};
        std::vector<std::future<void>> hands;
        for (int i = 0; i < STAGES; ++i) {
            mem[i].card = cards[i]->mem.card;
            hands.push_back(std::async(std::launch::async, [this, i, cards, at = all[i]] {
                const auto room = [&](int from, const Int4& m, size_t rows, size_t cols) {
                    if (from == i) return;
                    copy[i][m.codes] = mem[i].get<uint4>(rows * cols / 32);
                    copy[i][m.scales] = mem[i].get<SO>(rows * cols / 256);
                };
                for (int l = std::min(at.from, at.fed_from); l < std::max(at.to, at.fed_to); ++l) {
                    if (l >= at.from && l < at.to)
                        for (int h = 0; h < 2; ++h) {
                            room(h, cards[h]->layer[l].a, ROWS_A, H);
                            if (l != LAST) room(h, cards[h]->layer[l].o, HH, 2 * HALF_A);
                        }
                    if (l < at.fed_from || l >= at.fed_to || l == LAST) continue;
                    for (int h = 0; h < 2; ++h) {
                        room(h, cards[h]->layer[l].f, KEPT, H);
                        room(h, cards[h]->layer[l].d, HH, KEPT);
                    }
                    room(2, cards[2]->layer[l].f, 2 * SPARE, H);
                    room(2, cards[2]->layer[l].d, H, SPARE);
                }
                mem[i].settle();
            }));
        }
        for (std::future<void>& h : hands) h.wait();
        for (std::future<void>& h : hands) h.get();
    }
    void* on(int card, const void* original) const override {
        const auto at = copy[card].find(original);
        return at == copy[card].end() ? nullptr : at->second;
    }
};

enum Norm { PRE, POST_ATTN, FFN, POST_FFN };
struct Reader {
    Server& s;
    std::shared_ptr<Copies> early;
    Stage stage[STAGES];
    Memory host;
    const std::vector<Place>& places;
    int slots_near, slots_far, seats, seat = 0;
    u32 *flags, *pos;
    unsigned short *wire, *taps;
    u32 *staged, *books;
    struct LaneBatch {
        int from = 0, count = 0, nt = 0;
    };
    LaneBatch lane_batch[LANES];
    std::vector<std::array<const u32*, 2>> ship_tab[STAGES];
    std::vector<std::array<int, 2>> ship_n[STAGES];
    std::vector<std::array<const u32*, 2>> haul_tab[2];
    std::vector<std::array<int, 2>> haul_n[2];
    std::vector<std::vector<uint8_t>> stale_near;
    std::vector<std::vector<uint8_t>> stale_far;
    int tap_base = 0, tap_end = 0;
    int parts[4] = {7, 7, 28, 28};
    bool custom_splits = false;
    bool drain_taps = true;
    std::vector<Centres> centres = std::vector<Centres>(LAYERS);
    static constexpr const char* QUEUEING[STAGES] = {"queueing on the hub", "queueing on the twin", "queueing on the third card"};
    StallNote stall;
    double load_seconds = 0, import_ms = 0, export_ms = 0;

    static double span(const Stage& g) { return .5 * (g.to - g.from + g.fed_to - g.fed_from); }
    Side& side(int i) const { return i < 2 ? *s.sides[i] : s.small; }
    bool own(const Stage& g, int h) const { return g.card == &side(h); }
    template <class T> const T* clone(Stage& to, const Side& from, const T* p, size_t n, Copier& put) const {
        if (early)
            if (void* const have = early->on(int(&to - stage), p)) return (const T*) have;
        return put(from, p, n);
    }
    Int4 clone(Stage& to, const Side& from, const Int4& m, size_t rows, size_t cols, Copier& put) const {
        if (to.card == &from) return m;
        return {clone(to, from, m.codes, rows * cols / 32, put), clone(to, from, m.scales, rows * cols / 256, put)};
    }
    const float* joined(Memory& to, Post& post, int l, Norm which) const {
        float* const p = to.get<float>(H);
        for (int h = 0; h < 2; ++h) post(p + h * HH, &side(h).norms[(size_t) (4 * l + which) * HH], HH);
        return p;
    }
    static void lay(std::vector<u32>& plan, int which, int rows, int cols, int first, int count, int to, int step) {
        const u32 groups = cols / 256;
        for (int n = first; n < first + count; n += 128) plan.insert(plan.end(), {(u32) which, (u32) n, (u32) (to + n - first), (u32) rows * 32, (u32) step * 4, groups << 16, groups, 0u});
    }
    static void lay_slice(std::vector<u32>& plan, int which, int rows, int cols, int first, int count, int to, int step, int g0, int groups, u32 out_sel) {
        const u32 total_groups = (u32) (cols / 256);
        const u32 packed = (total_groups << 16) | (u32) g0;
        for (int n = first; n < first + count; n += 128) plan.insert(plan.end(), {(u32) which, (u32) n, (u32) (to + n - first), (u32) rows * 32, (u32) step * 4, packed, (u32) groups, out_sel});
    }
    static void lay_gated(std::vector<u32>& plan, int which, int kept, int cols, int first, int count, int to, int step) {
        const u32 groups = cols / 256;
        for (int n = first; n < first + count; n += 64) plan.insert(plan.end(), {(u32) which, (u32) n, (u32) (to + n - first), (u32) kept * 64, (u32) step * 4, groups * 128, groups, (u32) kept});
    }
    const u32* settle(Memory& c, Post& post, const std::vector<u32>& plan, int& n) const {
        u32* const p = c.get<u32>(plan.size());
        post(p, plan.data(), plan.size());
        n = (int) plan.size() / kGemmI4PlanWords;
        return p;
    }
    template <bool GATED = false>
    static void multiply(hipStream_t st, int sides, const u32* plan, int n, const Lifted& m0, const Lifted& m1, const Lifted& m2, const u32* x, const u32* x2, float* o0, float* o1, float* o2, float* o3 = nullptr) {
        k_gemm_i4_plan<GATED><<<sides * n, 256, 0, st>>>(plan, sides, m0.codes, m1.codes, m2.codes, m0.scales, m1.scales, m2.scales, m0.lift, m1.lift, m2.lift, x, x2, o0, o1, o2, o3);
    }
#ifdef FORGE_READ_SEEN
    Seen* seen = nullptr;
    void keep_seen(hipStream_t st, float* to, const float* from, size_t n) { ok(hipMemcpyAsync(to, from, n * 4, hipMemcpyDeviceToHost, st)); }
    void write_seen(int chunks) {
        FILE* f = nullptr;
        if (chunks != SEEN_CHUNKS || fopen_s(&f, std::getenv("FORGE_READ_SEEN"), "ab")) throw std::runtime_error("this build reads 2,048 tokens at a time into the file FORGE_READ_SEEN");
        std::fwrite(seen, sizeof(Seen), (size_t) SEEN_CHUNKS * LAYERS, f);
        std::fclose(f);
    }
#endif
    void find_centres() {
        char path[MAX_PATH] = {};
        if (!GetEnvironmentVariableA("FORGE_READ_CENTRES", path, sizeof path)) {
            HMODULE self = nullptr;
            GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) &halves, &self);
            const DWORD n = GetModuleFileNameA(self, path, sizeof path);
            char* const dot = std::strrchr(path, '.');
            if (!n || n == sizeof path || !dot || dot + 9 > path + sizeof path) return;
            std::strcpy(dot, ".centres");
        }
        FILE* f = nullptr;
        if (fopen_s(&f, path, "rb")) {
            std::fprintf(stderr, "forge read: no centres at %s, reading with the finer steps\n", path);
            return;
        }
        const size_t got = std::fread(centres.data(), sizeof(Centres), LAYERS, f);
        const bool ends = std::fgetc(f) == EOF;
        std::fclose(f);
        if (got != LAYERS || !ends) throw std::runtime_error(std::string("not a file of centres: ") + path);
    }

    Reader(Server& server, const std::vector<Place>& places_, int seat_) : s(server), places(places_), seats((int) places_.size()) {
        const double began = seconds();
        if (char set[32]; GetEnvironmentVariableA("FORGE_SCAN_SPLITS", set, sizeof set)) {
            custom_splits = std::sscanf(set, "%d,%d,%d,%d", parts, parts + 1, parts + 2, parts + 3) >= 1;
        }
        if (char set[16]; GetEnvironmentVariableA("FORGE_DRAIN_TAPS", set, sizeof set)) drain_taps = set[0] != '0';
        if (s.layers != LAYERS) throw std::invalid_argument("the reader needs all 52 layers");
        if (s.ring % PAGE || s.ring < s.window + CHUNK) throw std::invalid_argument("the reader needs a ring of whole pages, 128 longer than the window");
        early = std::move(s.copies);
        find_centres();
        slots_near = s.ring;
        slots_far = s.pool;
        host.card = s.hub.mem.card;
        flags = host.shared<u32>(64);
#ifdef FORGE_READ_SEEN
        seen = host.shared<Seen>((size_t) SEEN_CHUNKS * LAYERS);
#endif
        pos = host.shared<u32>(SLOTS * CHUNK);
        wire = host.shared<unsigned short>((size_t) STAGES * SLOTS * CHUNK * H);
        taps = host.shared<unsigned short>((size_t) TAP_ROWS * TAPS * H);
        staged = host.shared<u32>((size_t) STAGED * SLOT_WORDS);
        books = host.shared<u32>((size_t) s.globals * (slots_far / PAGE));
        stale_near.assign(seats, std::vector<uint8_t>(slots_near / PAGE, 1));
        stale_far.assign(s.globals, std::vector<uint8_t>(slots_far / PAGE, 1));
        const auto ranges = spans();
        for (int i = 0; i < STAGES; ++i) {
            stage[i].card = &side(i);
            stage[i].from = ranges[i].from;
            stage[i].fed_from = ranges[i].fed_from;
            stage[i].to = ranges[i].to;
            stage[i].fed_to = ranges[i].fed_to;
            stage[i].near_parts = std::clamp(parts[stage[i].card->own == 2], 1, SPLITS_FAR);
            stage[i].far_parts = std::clamp(parts[2 + (stage[i].card->own == 2)], 1, SPLITS_FAR);
        }
        std::vector<std::future<void>> rooms;
        for (Stage& g : stage) rooms.push_back(std::async(std::launch::async, [this, &g] { furnish(g); }));
        for (std::future<void>& r : rooms) r.get();
        init_xfer_tables();
        sit(seat_);
        load_seconds = seconds() - began;
        std::string room;
        for (Stage& g : stage) {
            size_t free = 0, all = 0;
            g.card->mem.here();
            (void) hipMemGetInfo(&free, &all);
            room += " " + std::to_string(free >> 20);
        }
        std::fprintf(stderr, "forge reader ready in %.2f s, layers %g,%g,%g, MiB left a card:%s\n", load_seconds, span(stage[0]), span(stage[1]), span(stage[2]), room.c_str());
        std::fflush(stderr);
    }
    ~Reader() {
        for (Stage& g : stage)
            if (g.st) {
                (void) hipSetDevice(g.card->mem.card.dev);
                (void) hipStreamSynchronize(g.st);
                (void) hipStreamDestroy(g.st);
            }
    }

    void furnish(Stage& g) {
        Side& c = *g.card;
        Memory& m = g.mem;
        m.card = c.mem.card;
        g.rings.resize(seats);
        m.here();
        int low = 0, high = 0;
        if (hipDeviceGetStreamPriorityRange(&low, &high) == hipSuccess) ok(hipStreamCreateWithPriority(&g.st, hipStreamNonBlocking, high));
        else ok(hipStreamCreateWithFlags(&g.st, hipStreamNonBlocking));
        Post post;
        g.xa = m.get<u32>(quant_i4_words<H, CHUNK>);
        g.xf = m.get<u32>(quant_i4_words<H, CHUNK>);
        g.xo = m.get<u32>(quant_i4_words<2 * HALF_A, CHUNK>);
        g.xd = m.get<u32>(quant_i4_words<KEPT, CHUNK>);
        g.xd3 = m.get<u32>(quant_i4_words<SPARE, CHUNK>);
        g.pos = m.get<u32>(CHUNK);
        g.ones = m.get<float>(CHUNK);
        post(g.ones, std::vector<float>(CHUNK, 1.f).data(), CHUNK);
        g.none = m.get<float>(HH);
        g.res = m.get<float>((size_t) CHUNK * H);
        g.oo = m.get<float>((size_t) CHUNK * H);
        g.od = m.get<float>((size_t) CHUNK * H);
        g.od3 = m.get<float>((size_t) CHUNK * H);
        g.of = m.get<float>((size_t) CHUNK * KEPT);
        g.of3 = m.get<float>((size_t) CHUNK * SPARE);
        for (int h = 0; h < 2; ++h) {
            g.raw[h] = m.get<float>((size_t) CHUNK * ROWS_A);
            g.q[h] = m.get<u32>((size_t) CHUNK * QH * 32);
            g.qf[h] = m.get<float>((size_t) CHUNK * QH);
            g.part[h] = m.get<float>((size_t) SPLITS_FAR * CHUNK * QH * HD);
            g.zr[h] = m.get<float2>((size_t) SPLITS_FAR * CHUNK * QH);
        }
        u64 inc[HD / 2];
        rope_table(inc, HD, 500000);
        g.inc = m.get<u64>(HD / 2);
        post(g.inc, inc, HD / 2);
        Copier put{m, {}};
        const auto lifted = [&](const Side& from, const Int4& of, const float* mid, int rows, int cols) {
            const Int4 w = clone(g, from, of, rows, cols, put);
            float* const lift = m.get<float>(rows);
            k_gemm_i4_mean<256><<<(rows + 255) / 256, 256, 0, nullptr>>>(w.codes, w.scales, mid, lift, rows, cols);
            ok(hipPeekAtLastError());
            return Lifted{w.codes, w.scales, lift};
        };
        const auto keep = [&](const float* from, size_t n) {
            float* const to = m.get<float>(n);
            post(to, from, n);
            return to;
        };
        const bool big_card = c.own < 2;
        const auto feed = [&](Layer& w, int l) {
            const Centres& ct = centres[l];
            w.mid_f = keep(ct.f, H);
            w.mid_d = keep(ct.d, KEPT + SPARE);
            w.least_f = ct.least[1];
            w.least_d = ct.least[2];
            std::vector<u32> f, d;
            for (int h = 0; h < 2; ++h) {
                const Weights& v = side(h).layer[l];
                w.f[h] = lifted(side(h), v.f, w.mid_f, KEPT, H);
                w.d[h] = lifted(side(h), v.d, w.mid_d, HH, KEPT);
                lay_gated(f, h, F1, H, 0, F1, h * F1, KEPT);
            }
            if (big_card) {
                lay(d, 0, HH, KEPT, 0, HH, 0, H);
                lay(d, 1, HH, KEPT, 0, 14 * 128, HH, H);
                lay_slice(d, 1, HH, KEPT, 14 * 128, 12 * 128, HH + 14 * 128, H, 0, 40, 0u);
                lay_slice(d, 1, HH, KEPT, 14 * 128, 12 * 128, 0, 12 * 128, 40, 24, 3u);
            } else {
                lay(d, 0, HH, KEPT, 0, HH, 0, H);
                lay(d, 1, HH, KEPT, 0, 2 * 128, HH, H);
                lay_slice(d, 1, HH, KEPT, 2 * 128, 24 * 128, HH + 2 * 128, H, 0, 42, 0u);
                lay_slice(d, 1, HH, KEPT, 2 * 128, 24 * 128, 0, 24 * 128, 42, 22, 3u);
            }
            const Weights& v = s.small.layer[l];
            w.f3 = lifted(s.small, v.f, w.mid_f, 2 * SPARE, H);
            w.d3 = lifted(s.small, v.d, w.mid_d + KEPT, H, SPARE);
            lay_gated(f, 2, SPARE, H, 0, SPARE, 0, SPARE);
            lay(d, 2, H, SPARE, 0, H, 0, H);
            w.plan_f = settle(m, post, f, w.nf);
            w.plan_d = settle(m, post, d, w.nd);
            w.post_ffn = joined(m, post, l, POST_FFN);
        };
        g.before = {};
        if (g.fed_from < g.from) {
            feed(g.before, g.fed_from);
            g.before.pre = joined(m, post, g.fed_from, PRE);
            g.before.ffn = joined(m, post, g.fed_from, FFN);
        }
        for (int l = g.from; l < g.to; ++l) {
            Layer w{};
            w.mid_a = keep(centres[l].a, H);
            w.least_a = centres[l].least[0];
            std::vector<u32> a, o;
            for (int h = 0; h < 2; ++h) {
                const Weights& v = side(h).layer[l];
                w.a[h] = lifted(side(h), v.a, w.mid_a, ROWS_A, H);
                if (l != LAST) {
                    const Int4 o_ = clone(g, side(h), v.o, HH, 2 * HALF_A, put);
                    w.o[h] = {o_.codes, o_.scales, g.none};
                }
                const int pages = (l % 4 == 3 ? slots_far : slots_near) / PAGE;
                for (int i = 0; i < (l % 4 == 3 ? 1 : seats); ++i) {
                    if (!h) g.rings[i].resize(g.to - g.from);
                    Ring& r = g.rings[i][l - g.from];
                    const bool shared = own(g, h);
                    r.keys[h] = shared ? places[i].keys[h][l] : m.get<u32>(Whole::key_words(pages));
                    r.values[h] = shared ? places[i].values[h][l] : m.get<u32>(Whole::value_words(pages));
                    r.meta[h] = shared ? places[i].meta[h][l] : m.get<float>(Whole::meta_words(pages));
                }
                w.keys[h] = g.rings[0][l - g.from].keys[h];
                w.values[h] = g.rings[0][l - g.from].values[h];
                w.meta[h] = g.rings[0][l - g.from].meta[h];
                if (narrowed(l)) {
                    w.tiles[h] = m.get<u32>((size_t) slots_far * HD / 4);
                    w.fours[h] = m.get<u32>((size_t) slots_far * HD / 8);
                    w.notes[h] = m.get<float>((size_t) slots_far * 4);
                }
            }
            if (l == LAST) {
                for (int h = 0; h < 2; ++h) lay(a, h, ROWS_A, H, HALF_A, 2 * HD, HALF_A, ROWS_A);
            } else if (big_card) {
                for (int h = 0; h < 2; ++h) lay(a, h, ROWS_A, H, 0, 20 * 128, 0, ROWS_A);
                for (int h = 0; h < 2; ++h) lay_slice(a, h, ROWS_A, H, 20 * 128, 14 * 128, 20 * 128, ROWS_A, 0, 20, 0u);
                for (int h = 0; h < 2; ++h) lay_slice(a, h, ROWS_A, H, 20 * 128, 14 * 128, 0, 14 * 128, 20, 6, (u32) (2 + h));
                lay(o, 0, HH, 2 * HALF_A, 0, HH, 0, H);
                lay(o, 1, HH, 2 * HALF_A, 0, 14 * 128, HH, H);
                lay_slice(o, 1, HH, 2 * HALF_A, 14 * 128, 12 * 128, HH + 14 * 128, H, 0, 6, 0u);
                lay_slice(o, 1, HH, 2 * HALF_A, 14 * 128, 12 * 128, 0, 12 * 128, 6, 5, 2u);
                lay_slice(o, 1, HH, 2 * HALF_A, 14 * 128, 12 * 128, 0, 12 * 128, 11, 5, 3u);
            } else {
                for (int h = 0; h < 2; ++h) lay(a, h, ROWS_A, H, 0, 28 * 128, 0, ROWS_A);
                for (int h = 0; h < 2; ++h) lay_slice(a, h, ROWS_A, H, 28 * 128, 6 * 128, 28 * 128, ROWS_A, 0, 13, 0u);
                for (int h = 0; h < 2; ++h) lay_slice(a, h, ROWS_A, H, 28 * 128, 6 * 128, 0, 6 * 128, 13, 13, (u32) (2 + h));
                for (int h = 0; h < 2; ++h) lay(o, h, HH, 2 * HALF_A, 0, HH, h * HH, H);
            }
            if (l < g.fed_to && l != LAST) feed(w, l);
            w.plan_a = settle(m, post, a, w.na);
            if (l != LAST) w.plan_o = settle(m, post, o, w.no);
            w.pre = joined(m, post, l, PRE);
            w.post_attn = joined(m, post, l, POST_ATTN);
            w.ffn = joined(m, post, l, FFN);
            if (l % 4 == 3) w.pages = m.get<u32>(slots_far / PAGE);
            g.layer.push_back(w);
        }
        ok(hipDeviceSynchronize());
    }

    void sit(int to) {
        seat = to;
        for (Stage& g : stage)
            for (int l = g.from; l < g.to; ++l)
                if (l % 4 != 3) {
                    const Ring& r = g.rings[to][l - g.from];
                    Layer& w = g.layer[l - g.from];
                    std::copy_n(r.keys, 2, w.keys);
                    std::copy_n(r.values, 2, w.values);
                    std::copy_n(r.meta, 2, w.meta);
                }
    }
    void wrote_near(int slot, int whose) {
        if (slot >= 0) stale_near[whose][slot / PAGE] = 1;
    }
    void wrote_far(int g, int slot) {
        if (slot >= 0) stale_far[g][slot / PAGE] = 1;
    }

    void give(int i, hipStream_t st, const u32* k, const u32* v, const float* meta, const Part& p) {
        side(i).mem.here();
        (p.l % 4 != 3 ? ship<true> : ship<false>)<<<(p.count + 7) / 8, 256, 0, st>>>(k, v, meta, books + (size_t) (p.l / 4) * (slots_far / PAGE), p.at, p.from, p.count, slots_near);
    }
    void take(int i, hipStream_t st, u32* k, u32* v, float* meta, const Part& p) {
        side(i).mem.here();
        (p.l % 4 != 3 ? take_in<true> : take_in<false>)<<<(p.count + 7) / 8, 256, 0, st>>>(k, v, meta, books + (size_t) (p.l / 4) * (slots_far / PAGE), p.at, p.from, p.count, slots_near);
    }
    static bool narrowed(int l) { return l % 4 == 3 && l != LAST; }
    void narrow_far(const Stage& g, int l, int from, int count) {
        const Layer& w = g.layer[l - g.from];
        const float *const m0 = w.a[0].lift + (QH + 1) * HD, *const m1 = w.a[1].lift + (QH + 1) * HD;
        narrow_values<<<dim3(((from + count + 7) / 8 - from / 8 + 7) / 8, 2), 256, 0, g.st>>>(w.values[0], w.meta[0], m0, w.fours[0], w.notes[0], w.values[1], w.meta[1], m1, w.fours[1], w.notes[1], w.pages, from, count, w.keys[0], w.tiles[0], w.keys[1], w.tiles[1]);
    }
    void half(const Part& p, bool ours, bool out) {
        const int card = ours ? p.stage : p.h;
        const hipStream_t st = stage[card].st;
        const Place& t = places[seat];
        const Layer& w = stage[p.stage].layer[p.l - stage[p.stage].from];
        u32 *const k = ours ? w.keys[p.h] : t.keys[p.h][p.l], *const v = ours ? w.values[p.h] : t.values[p.h][p.l];
        float* const meta = ours ? w.meta[p.h] : t.meta[p.h][p.l];
        if (ours == out) give(card, st, k, v, meta, p);
        else take(card, st, k, v, meta, p);
    }
    void wait_all() {
        const int left = StageLine::drain([&](int i) { return ask(stage[i]) == hipErrorNotReady; }, seconds, StageLine::CAP);
        if (left >= 0) give_up(left, "did not end its copies in 4 s");
        for (Stage& g : stage) {
            g.card->mem.here();
            ok(hipStreamSynchronize(g.st));
        }
    }
    void move(const std::vector<Part>& parts, bool out) {
        std::vector<Part> now;
        int used = 0;
        const auto flush = [&] {
            for (const Part& p : now) half(p, out, out);
            ok(hipPeekAtLastError());
            wait_all();
            for (const Part& p : now) half(p, !out, out);
            ok(hipPeekAtLastError());
            wait_all();
            now.clear();
            used = 0;
        };
        for (Part p : parts)
            for (const int to = p.from + p.count; p.from < to; p.from += p.count) {
                if (used == STAGED) flush();
                p.count = std::min(to - p.from, STAGED - used);
                p.at = staged + (size_t) used * SLOT_WORDS;
                used += p.count;
                now.push_back(p);
            }
        if (!now.empty()) flush();
    }
    void spread(std::vector<Part>& all, bool ringed, int g, int from, int to) const {
        for (int i = 0; i < STAGES; ++i)
            for (int l = stage[i].from; l < stage[i].to; ++l)
                if (ringed ? l % 4 != 3 : l == 4 * g + 3)
                    for (int h = 0; h < 2; ++h)
                        if (!own(stage[i], h)) all.push_back({i, l, h, from, to - from, nullptr});
    }
    void bring_in(int from, const uint32_t* const* tables) {
        std::vector<Part> all;
        std::vector<std::array<int, 3>> fresh;
        const auto gather_stale = [&](int first, bool ringed, int g, const auto& stale) {
            for (int lp = first; lp * PAGE < from;) {
                if (!stale(lp)) {
                    ++lp;
                    continue;
                }
                const int began = lp;
                for (; lp * PAGE < from && stale(lp); ++lp) stale(lp) = 0;
                spread(all, ringed, g, began * PAGE, std::min(from, lp * PAGE));
                if (!ringed && narrowed(4 * g + 3)) fresh.push_back({4 * g + 3, began * PAGE, std::min(from, lp * PAGE)});
            }
        };
        gather_stale(std::max(0, from - s.window) / PAGE, true, 0, [&](int lp) -> uint8_t& { return stale_near[seat][lp % (slots_near / PAGE)]; });
        for (int g = 0; g < s.globals; ++g) gather_stale(0, false, g, [&](int lp) -> uint8_t& { return stale_far[g][tables[g][lp]]; });
        if (!all.empty()) move(all, false);
        for (Stage& g : stage) {
            g.card->mem.here();
            for (const auto& [l, first, to] : fresh)
                if (l >= g.from && l < g.to) narrow_far(g, l, first, to - first);
        }
        ok(hipPeekAtLastError());
    }
    void hand_over_near(int from, int to) {
        std::vector<Part> all;
        spread(all, true, 0, std::max(from, to - slots_near), to);
        move(all, true);
    }
    static void push_desc(std::vector<u32>& out, const void* k, const void* v, const void* m, u32 rel_off, u32 bk) {
        const u64 kp = (u64) (uintptr_t) k, vp = (u64) (uintptr_t) v, mp = (u64) (uintptr_t) m;
        out.insert(out.end(), {(u32) kp, (u32) (kp >> 32), (u32) vp, (u32) (vp >> 32), (u32) mp, (u32) (mp >> 32), rel_off, bk});
    }
    static const u32* upload_words(Memory& mem, const std::vector<u32>& words) {
        if (words.empty()) return nullptr;
        mem.here();
        u32* const p = mem.get<u32>(words.size());
        mem.put(p, words.data(), words.size() * 4);
        return p;
    }
    void init_xfer_tables() {
        for (int i = 0; i < STAGES; ++i) {
            ship_tab[i].assign(seats, {nullptr, nullptr});
            ship_n[i].assign(seats, {0, 0});
        }
        for (int h = 0; h < 2; ++h) {
            haul_tab[h].assign(seats, {nullptr, nullptr});
            haul_n[h].assign(seats, {0, 0});
        }
        for (int sc = 0; sc < seats; ++sc) {
            for (int nt = 0; nt < 2; ++nt) {
                u32 rel_idx = 0;
                std::vector<u32> h_words[2];
                for (int i = 0; i < STAGES; ++i) {
                    std::vector<u32> s_words;
                    for (int l = stage[i].from; l < stage[i].to; ++l) {
                        const bool ringed = l % 4 != 3;
                        if (ringed && !nt) continue;
                        const Ring& rg = stage[i].rings[ringed ? sc : 0][l - stage[i].from];
                        const u32 bk = (u32) ((size_t) (l / 4) * (slots_far / PAGE)) | (ringed ? 0x80000000u : 0u);
                        for (int h = 0; h < 2; ++h) {
                            if (own(stage[i], h)) continue;
                            const u32 rel_off = (rel_idx++) * (u32) (CHUNK * SLOT_WORDS);
                            push_desc(s_words, rg.keys[h], rg.values[h], rg.meta[h], rel_off, bk);
                            push_desc(h_words[h], places[sc].keys[h][l], places[sc].values[h][l], places[sc].meta[h][l], rel_off, bk);
                        }
                    }
                    ship_n[i][sc][nt] = (int) (s_words.size() / PART_DESC_WORDS);
                    ship_tab[i][sc][nt] = upload_words(stage[i].mem, s_words);
                }
                for (int h = 0; h < 2; ++h) {
                    haul_n[h][sc][nt] = (int) (h_words[h].size() / PART_DESC_WORDS);
                    haul_tab[h][sc][nt] = upload_words(stage[h].mem, h_words[h]);
                }
            }
        }
        for (Stage& g : stage) {
            g.card->mem.here();
            ok(hipDeviceSynchronize());
        }
    }
    void send(int i, int chunk, int from, int to, bool near_too, const uint32_t* const* tables) {
        const int lane = chunk % LANES, count = to - from, nt = near_too ? 1 : 0;
        if (!i) lane_batch[lane] = {from, count, nt};
        for (int l = stage[i].from; l < stage[i].to; ++l) {
            const bool ringed = l % 4 != 3;
            if (ringed && !near_too) continue;
            for (int lp = from / PAGE; lp * PAGE < to; ++lp) (ringed ? stale_near[seat][lp % (slots_near / PAGE)] : stale_far[l / 4][tables[l / 4][lp]]) = 0;
        }
        const int n = ship_n[i][seat][nt];
        if (n > 0) {
            side(i).mem.here();
            const u32 lane_off = (u32) ((size_t) lane * LOAD * CHUNK * SLOT_WORDS);
            ship_batch<<<dim3((count + 7) / 8, n), 256, 0, stage[i].st>>>(ship_tab[i][seat][nt], books, staged, lane_off, (u32) from, count, slots_near);
        }
    }
    void haul(int chunk) {
        const int lane = chunk % LANES;
        const LaneBatch b = lane_batch[lane];
        const u32 lane_off = (u32) ((size_t) lane * LOAD * CHUNK * SLOT_WORDS);
        for (int h = 0; h < 2; ++h) {
            const int n = haul_n[h][seat][b.nt];
            if (!n) continue;
            side(h).mem.here();
            take_in_batch<<<dim3((b.count + 7) / 8, n), 256, 0, stage[h].st>>>(haul_tab[h][seat][b.nt], books, staged, lane_off, (u32) b.from, b.count, slots_near);
        }
        ok(hipPeekAtLastError());
    }

    void queue(int i, int chunk, int rows, int tapped, int first, bool near_too, const uint32_t* const* books) {
        Stage& g = stage[i];
        hipStream_t st = g.st;
        g.card->mem.here();
        const int slot = chunk % SLOTS;
        const int cells = rows * H, blocks = (cells / 8 + 255) / 256, sides = (rows + kGemmI4TileToks - 1) / kGemmI4TileToks, tall = sides * kGemmI4TileToks;
        const bool big_card = g.card->own < 2;
        const int d_tail_from = big_card ? 40 * 128 : 28 * 128, d_tail_stride = big_card ? 12 * 128 : 24 * 128;
        const int o_tail_from = big_card ? 40 * 128 : (1 << 30), o_tail_stride = big_card ? 12 * 128 : 0;
        const int gate_from = big_card ? 20 * 128 : 28 * 128, gate_stride = big_card ? 14 * 128 : 6 * 128;
        read128::k_read128_unpack_f16_pos<<<blocks, 256, 0, st>>>(wire + ((size_t) i * SLOTS + slot) * CHUNK * H, g.res, pos + slot * CHUNK, g.pos, cells, CHUNK);
        const auto start = [&](const float* norm, const float* mid, float least, u32* to) { read128::k_read128_norm_quant<H, CHUNK, 8, 0, true, true, true, true><<<tall, 256, 0, st>>>(g.res, g.oo, g.ones, g.od3, g.ones, norm, norm, to, rows, 1e-8f, 1e-5f, mid, least); };
        const auto feed = [&](int l, const Layer& w) {
            multiply<true>(st, sides, w.plan_f, w.nf, w.f[0], w.f[1], w.f3, g.xf, g.xf, g.of, g.of, g.of3);
#ifdef FORGE_READ_SEEN
            Seen& saw = seen[(size_t) (chunk % SEEN_CHUNKS) * LAYERS + l];
            keep_seen(st, saw.f[0], g.res + 64 * H, 8 * H);
            for (int r = 0; r < 2; ++r) {
                keep_seen(st, saw.d[r], g.of + (size_t) (64 + r) * KEPT, KEPT);
                keep_seen(st, saw.d[r] + KEPT, g.of3 + (size_t) (64 + r) * SPARE, SPARE);
            }
#endif
            read128::k_read128_ready_quant_pair<KEPT, SPARE, CHUNK, 16, true, true, true><<<dim3(tall, 2), 512, 0, st>>>(g.of, g.xd, g.of3, g.xd3, w.mid_d, w.least_d, rows);
            multiply(st, sides, w.plan_d, w.nd, w.d[0], w.d[1], w.d3, g.xd, g.xd3, g.od, g.od, g.od3, g.oo);
            const Layer& next = l + 1 < g.to ? g.layer[l + 1 - g.from] : w;
            read128::k_read128_norm_quant<H, CHUNK, 8, 2, true, true, true, true><<<tall, 256, 0, st>>>(g.res, g.od, g.ones, g.od3, g.ones, w.post_ffn, next.pre, g.xa, rows, 1e-8f, 1e-5f, next.mid_a, next.least_a, g.oo, nullptr, d_tail_from, d_tail_stride);
            const int tap = (int) (std::find(TAPPED, TAPPED + TAPS, l) - TAPPED);
            if (tapped >= 0 && tap < TAPS) save_tap<<<blocks, 256, 0, st>>>(g.res, taps + (size_t) tapped * TAPS * H, tap, rows);
        };
        if (g.fed_from < g.from) {
            start(g.before.ffn, g.before.mid_f, g.before.least_f, g.xf);
            feed(g.fed_from, g.before);
        } else start(g.layer[0].pre, g.layer[0].mid_a, g.layer[0].least_a, g.xa);
        for (int l = g.from; l < g.to; ++l) {
            const Layer& w = g.layer[l - g.from];
            const bool ringed = l % 4 != 3;
            const int span_pages = ((ringed ? std::min(first + rows, s.window) : first + rows) + PAGE - 1) / PAGE + 1;
            const int base_splits = ringed ? g.near_parts : g.far_parts;
            const int far_cap = custom_splits || span_pages > 1280 ? base_splits : std::min(base_splits, g.card->own == 2 ? 14 : 10);
            const int far_want = span_pages <= 1280 ? span_pages : std::max(14, (span_pages + 83) / 84);
            const int splits = std::min(ringed ? base_splits : far_cap, ringed ? span_pages : far_want);
#ifdef FORGE_READ_SEEN
            keep_seen(st, seen[(size_t) (chunk % SEEN_CHUNKS) * LAYERS + l].a[0], g.res + 64 * H, 8 * H);
#endif
            multiply(st, sides, w.plan_a, w.na, w.a[0], w.a[1], w.a[1], g.xa, g.xa, g.raw[0], g.raw[1], g.od, g.od3);
            const dim3 heads_grid((rows * (QH + 2) + 7) / 8, 2);
            (ringed ? take_heads<true> : take_heads<false>)<<<heads_grid, 256, 0, st>>>(g.raw[0], g.q[0], w.keys[0], w.values[0], g.qf[0], w.meta[0], g.raw[1], g.q[1], w.keys[1], w.values[1], g.qf[1], w.meta[1], g.inc, g.pos, w.pages, rows, slots_near);
            if (l == LAST) break;
            const dim3 scan_grid((rows + SCAN_ROWS - 1) / SCAN_ROWS * 2, splits, 2);
            if (ringed) scan<true><<<scan_grid, 128, 0, st>>>(w.keys[0], w.values[0], g.q[0], w.meta[0], g.qf[0], g.part[0], g.zr[0], w.keys[1], w.values[1], g.q[1], w.meta[1], g.qf[1], g.part[1], g.zr[1], w.pages, g.pos, rows, slots_near, s.window, splits, nullptr, nullptr);
            else {
                narrow_far(g, l, first, rows);
                scan<false, true><<<scan_grid, 128, 0, st>>>(w.tiles[0], w.fours[0], g.q[0], w.notes[0], g.qf[0], g.part[0], g.zr[0], w.tiles[1], w.fours[1], g.q[1], w.notes[1], g.qf[1], g.part[1], g.zr[1], w.pages, g.pos, rows, slots_near, s.window, splits, w.a[0].lift + (QH + 1) * HD, w.a[1].lift + (QH + 1) * HD);
            }
            read128::k_read128_attn_fin_pair<CHUNK, 8, true, true, true, true><<<tall, 256, 0, st>>>(g.part[0], g.zr[0], g.raw[0], g.part[1], g.zr[1], g.raw[1], g.ones, g.xo, splits, rows, g.od, g.od3, gate_from, gate_stride);
            multiply(st, sides, w.plan_o, w.no, w.o[0], w.o[1], w.o[1], g.xo, g.xo, g.oo, g.oo, g.od, g.od3);
            read128::k_read128_norm_quant<H, CHUNK, 8, 1, true, true, true, true><<<tall, 256, 0, st>>>(g.res, g.oo, g.ones, g.od3, g.ones, w.post_attn, w.ffn, g.xf, rows, 1e-8f, 1e-5f, w.mid_f, w.least_f, big_card ? g.od : nullptr, big_card ? g.od3 : nullptr, o_tail_from, o_tail_stride);
            if (l < g.fed_to) feed(l, w);
        }
        if (i + 1 < STAGES) read128::k_read128_pack_f16<<<blocks, 256, 0, st>>>(g.res, wire + ((size_t) (i + 1) * SLOTS + slot) * CHUNK * H, cells);
        send(i, chunk, first, first + rows, near_too, books);
        read128::k_read128_stage_signal<<<1, 32, 0, st>>>(flags + i + 1, (u32) chunk + 1);
        ok(hipPeekAtLastError());
    }
    hipError_t ask(const Stage& g) {
        g.card->mem.here();
        return hipStreamQuery(g.st);
    }
    void nudge(const Stage& g) {
        const hipError_t e = ask(g);
        if (e != hipErrorNotReady) ok(e);
    }
    void tell_cards(const StageLine& line) {
        for (int i = 0; i < STAGES; ++i) {
            const hipError_t e = ask(stage[i]);
            size_t free = 0, all = 0;
            (void) hipMemGetInfo(&free, &all);
            std::fprintf(stderr, "forge stall card: %s, chunks sent %d, done %u, still for %.1f s, queue %s, %zu MiB free\n", StallNote::CARD[i], line.sent[i], ((const volatile u32*) flags)[i + 1], line.idle[i], hipGetErrorName(e), free >> 20);
        }
        std::fflush(stderr);
    }
    [[noreturn]] void give_up(int i, const char* what) { quit((std::string(FORGE_HIP_STUCK) + ": the " + StallNote::CARD[i] + " " + what).c_str()); }
    void settle_down() {
        std::fill(stale_near[seat].begin(), stale_near[seat].end(), 1);
        for (auto& g : stale_far) std::fill(g.begin(), g.end(), 1);
        const int left = StageLine::drain([&](int i) { return ask(stage[i]) == hipErrorNotReady; }, seconds);
        if (left >= 0) give_up(left, "did not empty its queue");
    }
    template <class Feed, class Idle> void reach(StageLine& line, Feed&& feed, int chunks, int token, Idle&& idle) {
        const volatile u32* const done = flags + STAGES;
        const double from = seconds();
        bool told = false;
        for (u32 i = 1; (int) *done < chunks; ++i) {
            if (feed()) continue;
            idle();
            if (i % 1024 == 0) {
                for (const Stage& g : stage) nudge(g);
                const double now = seconds();
                if (!told && now - from > StallNote::LONG) {
                    told = true;
                    stall.say("waiting for the cards", now - from, token, flags);
                    tell_cards(line);
                }
                if (const int k = line.stuck(now); k >= 0) {
                    tell_cards(line);
                    give_up(k, "did not end a chunk in 4 s");
                }
            }
            _mm_pause();
        }
        if (told) stall.say("the cards went on", seconds() - from, token, flags);
    }
    template <class Feed> void reach(StageLine& line, Feed&& feed, int chunks, int token) {
        reach(line, feed, chunks, token, [] {});
    }
    int read(const ForgeHipPrefillReq& a, int tap_from, ForgeHipPrefillStats& stats) {
        try {
            return read_on(a, tap_from, stats);
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::out_of_range&) {
            throw;
        } catch (...) {
            settle_down();
            throw;
        }
    }
    int read_on(const ForgeHipPrefillReq& a, int tap_from, ForgeHipPrefillStats& stats) {
        const int from = a.start_pos, count = a.count;
        if (count < 1 || from < 0 || from + count > slots_far) throw std::out_of_range("that prompt does not fit the reader");
        if (a.num_global_layers != s.globals || a.num_global_pages * PAGE < from + count) throw std::invalid_argument("the page tables do not cover the prompt");
        for (int g = 0; g < s.globals; ++g)
            for (int lp = 0; lp * PAGE < from + count; ++lp)
                if (a.global_page_tables[g][lp] >= (u32) (slots_far / PAGE)) throw std::invalid_argument("a page number outside the pool");
        if (a.want_logits) throw std::invalid_argument("the reader leaves the last rows to the split engine");
        if (tap_from >= 0 && from + count - std::max(from, tap_from) > TAP_ROWS - CHUNK) throw std::invalid_argument("too many rows to tap");
        const double began = seconds();
        for (Stage& g : stage)
            for (int l = g.from; l < g.to; ++l)
                if (l % 4 == 3) g.card->mem.put(g.layer[l - g.from].pages, a.global_page_tables[l / 4], (size_t) a.num_global_pages * 4);
        for (int g = 0; g < s.globals; ++g) std::copy_n(a.global_page_tables[g], a.num_global_pages, books + (size_t) g * (slots_far / PAGE));
        _mm_sfence();
        bring_in(from, a.global_page_tables);
        const double open = seconds();
        std::memset(flags, 0, 64 * 4);
        const int step = count <= SHORT_READ + from / 256 ? kGemmI4TileToks : CHUNK;
        const int first_tapped = tap_from < 0 ? from + count : std::max(from, tap_from);
        tap_base = from + (first_tapped - from) / step * step;
        tap_end = tap_base;
        const int chunks = (count + step - 1) / step;
        int c = 0, done = 0, hauled = 0, near_from = from + count;
        struct Given {
            int rows, tapped, first;
            bool near_too;
        } given[SLOTS];
        StageLine line(flags, seconds());
        const auto feed = [&] {
            return line.feed([&](int i, int chunk) {
                const Given& g = given[chunk % SLOTS];
                const double was = seconds();
                queue(i, chunk, g.rows, g.tapped, g.first, g.near_too, a.global_page_tables);
                nudge(stage[i]);
                (void) stall.step(QUEUEING[i], was, g.first, flags);
            });
        };
        const auto catch_up = [&] {
            for (const int through = (int) *(const volatile u32*) (flags + STAGES); hauled < through; ++hauled) haul(hauled);
        };
        for (; c < chunks; ++c) {
            if (c >= DEEP) reach(line, feed, c - DEEP + 1, from + (c - DEEP) * step);
            if ((a.cancel_flag && *a.cancel_flag) || (a.max_chunks > 0 && c * step >= a.max_chunks * CHUNK)) break;
            const double fill = seconds();
            const int slot = c % SLOTS, off = c * step, rows = std::min(step, count - off);
            for (int r = 0; r < CHUNK; ++r) pos[slot * CHUNK + r] = (u32) (from + off + std::min(r, rows - 1));
            for (int r = 0; r < rows; ++r) s.embed.embed_row_f16(a.tokens[off + r], wire + ((size_t) slot * CHUNK + r) * H);
            _mm_sfence();
            double was = stall.step("looking up the words", fill, from + off, flags);
            const int at = from + off - tap_base;
            const bool near_too = from + off + rows > from + count - slots_near;
            if (near_too) near_from = std::min(near_from, from + off);
            catch_up();
            (void) stall.step("queueing finished keys", was, from + off, flags);
            given[slot] = {rows, tap_from >= 0 && at >= 0 ? at : -1, from + off, near_too};
            _mm_sfence();
            *(volatile u32*) flags = (u32) c + 1;
            while (feed()) {}
            stats.embed_ms += 1e3 * (seconds() - fill);
            done += rows;
        }
        const int tap_want = tap_from >= 0 ? std::max(from, tap_from) : from + done;
        int tap_fed = tap_want;
        bool drain_synced = false;
        const bool can_drain = drain_taps && tap_from >= 0 && tap_want < from + done && c >= 2 && s.tap_put && s.tap_wait;
        const auto drain_step = [&] {
            if (!can_drain || line.sent[STAGES - 1] < c) return;
            const volatile u32* const f = flags;
            if ((int) f[1] < c || (int) f[2] < c) return;
            if (!drain_synced) {
                catch_up();
                for (int h = 0; h < 2; ++h) {
                    stage[h].card->mem.here();
                    ok(hipStreamSynchronize(stage[h].st));
                }
                drain_synced = true;
            }
            const int ready_c = (int) f[STAGES];
            _mm_lfence();
            const int ready_to = std::min(from + done, from + ready_c * step);
            if (tap_fed >= ready_to) return;
            tap_end = ready_to;
            while (tap_fed < ready_to) {
                const int n = std::min(B, ready_to - tap_fed);
                place_taps(tap_fed, n);
                s.tap_put(tap_fed, n);
                tap_fed += n;
            }
        };
        try {
            reach(line, feed, c, from + std::max(0, c - 1) * step, drain_step);
        } catch (...) {
            if (tap_fed > tap_want && s.tap_wait) {
                try {
                    s.tap_wait();
                } catch (...) {
                }
            }
            throw;
        }
        if (tap_fed > tap_want && s.tap_wait) s.tap_wait();
        const double read_ = seconds();
        catch_up();
        wait_all();
        (void) stall.step("waiting for the last keys", read_, from + done, flags);
#ifdef FORGE_READ_SEEN
        write_seen(c);
#endif
        if (tap_from >= 0) tap_end = std::max(tap_base, from + done);
        if (done && near_from > std::max(from, from + done - slots_near)) hand_over_near(from, from + done);
        const double end = seconds();
        import_ms = 1e3 * (open - began);
        export_ms = 1e3 * (end - read_);
        stats.tokens_done = done;
        stats.chunks_done = c;
        stats.yielded = done < count;
        stats.taps_fed = tap_fed - tap_want;
        stats.total_ms = 1e3 * (end - began);
        stats.tok_per_s = done / (end - began);
        stats.gpu_wait_ms = 1e3 * (read_ - open);
        if (std::getenv("FORGE_READ_TALK")) {
            std::fprintf(stderr, "forge read %d tokens from %d: keys in %.1f ms, reading %.1f ms, keys out %.1f ms, %.1f tok/s\n", done, from, import_ms, stats.gpu_wait_ms, export_ms, stats.tok_per_s);
            std::fflush(stderr);
        }
        return stats.yielded ? 3 : 0;
    }
    void fetch_near(const uint8_t* const* kept) {
        const size_t slots = slots_near;
        for (Stage& g : stage) {
            g.card->mem.here();
            for (int l = g.from; l < g.to; ++l) {
                if (l % 4 == 3) continue;
                const Layer& w = g.layer[l - g.from];
                for (int h = 0; h < 2; ++h) {
                    if (own(g, h)) continue;
                    const uint8_t* const at = kept[h] + (size_t) (l - (l + 1) / 4) * slots * SLOT_BYTES;
                    ok(hipMemcpyAsync(w.keys[h], at, slots * HD, hipMemcpyHostToDevice, g.st));
                    ok(hipMemcpyAsync(w.values[h], at + slots * HD, slots * HD, hipMemcpyHostToDevice, g.st));
                    ok(hipMemcpyAsync(w.meta[h], at + 2 * slots * HD, slots * 16, hipMemcpyHostToDevice, g.st));
                }
            }
        }
        std::fill(stale_near[seat].begin(), stale_near[seat].end(), 0);
    }
    void place_taps(int first, int count) {
        if (count < 1 || count > B || first < tap_base || first + count > tap_end) throw std::out_of_range("the reader kept no taps for those rows");
        for (Side* c : s.sides) {
            c->run.status = hipSuccess;
            c->go((count * (TAPS * HH / 4) + 255) / 256, 256, place_tap, taps + (size_t) (first - tap_base) * TAPS * H, c->taps, count, c->own);
            ok(c->run.status);
            (void) hipStreamQuery(c->run.stream);
        }
    }
};

struct Sheet {
    FILE* f = nullptr;
    bool out;
    Sheet(const std::string& path, bool out_) : out(out_) {
        if (fopen_s(&f, path.c_str(), out ? "wb" : "rb")) throw std::runtime_error("cannot open " + path);
        std::setvbuf(f, nullptr, _IONBF, 0);
    }
    Sheet(const Sheet&) = delete;
    ~Sheet() {
        if (f) std::fclose(f);
    }
    void move(void* at, size_t bytes) {
        if ((out ? std::fwrite(at, 1, bytes, f) : std::fread(at, 1, bytes, f)) != bytes) throw std::runtime_error("a kept opening is short");
    }
    void close() {
        const int rc = std::fclose(f);
        f = nullptr;
        if (rc) throw std::runtime_error("a kept opening could not be written");
    }
};

struct Reading : Server {
    std::vector<Place> places;
    std::unique_ptr<Reader> reader;
    std::vector<std::array<uint8_t*, 2>> kept;
    explicit Reading(const ForgeHipConfig& c) : Server(c), places(1) {
        for (Side* c_ : sides) {
            for (const Weights& w : c_->layer) {
                places[0].keys[c_->own].push_back(w.keys);
                places[0].values[c_->own].push_back(w.values);
                places[0].meta[c_->own].push_back(w.meta);
            }
        }
    }
    ~Reading() { reader.reset(); }
    Reader& open() {
        ahead.stand_down();
        if (!reader) reader = std::make_unique<Reader>(*this, places, chat);
        return *reader;
    }
    template <class T> static void renew(Memory& m, T*& at, size_t n) {
        m.drop(at);
        at = m.get<T>(n);
    }
    void make_chats(int count) {
        if (reader) throw std::logic_error("say how many chats there are before the reader opens");
        if (count <= chats) return;
        const int ring_at = ring / PAGE;
        chats = count;
        const Place first = places[0];
        places.assign(count, first);
        for (Side* c : sides) {
            std::vector<u64> at;
            for (int l = 0; l < layers; ++l) {
                Weights& w = c->layer[l];
                if (l % 4 == 3) renew(c->mem, w.pages, (size_t) count * w.fresh_page);
                else {
                    w.fresh_page = count * ring_at;
                    renew(c->mem, w.keys, Whole::key_words(w.fresh_page + 1));
                    renew(c->mem, w.values, Whole::value_words(w.fresh_page + 1));
                    renew(c->mem, w.meta, Whole::meta_words(w.fresh_page + 1));
                    for (int i = 0; i < count; ++i) {
                        places[i].keys[c->own][l] = w.keys + Whole::key_words(i * ring_at);
                        places[i].values[c->own][l] = w.values + Whole::value_words(i * ring_at);
                        places[i].meta[c->own][l] = w.meta + Whole::meta_words(i * ring_at);
                    }
                }
                for (const void* p : {(const void*) w.keys, (const void*) w.values, (const void*) w.meta}) at.push_back((u64) (uintptr_t) p);
            }
            c->mem.put(pools[c->own], at.data(), at.size() * 8);
            shadow[c->own].assign((size_t) count * globals, {});
            ok(hipDeviceSynchronize());
        }
    }
    size_t shelf_bytes() const { return (size_t) (layers - globals) * ring * SLOT_BYTES; }
    void fold(Side& c, uint8_t* paper_, bool out) {
        c.mem.here();
        const hipStream_t st = c.run.stream;
        for (int l = 0; l < layers; ++l) {
            if (l % 4 == 3) continue;
            uint8_t* at = paper_ + (size_t) (l - (l + 1) / 4) * ring * SLOT_BYTES;
            const Place& w = places[chat];
            for (const auto& [mem, bytes] : {std::pair<void*, size_t>{w.keys[c.own][l], (size_t) ring * HD}, {w.values[c.own][l], (size_t) ring * HD}, {w.meta[c.own][l], (size_t) ring * 16}}) {
                ok(out ? hipMemcpyAsync(at, mem, bytes, hipMemcpyDeviceToHost, st) : hipMemcpyAsync(mem, at, bytes, hipMemcpyHostToDevice, st));
                at += bytes;
            }
        }
    }
    void mark(int place) {
        if (next.up) throw std::logic_error("a pass is still queued");
        if (place < 0) throw std::invalid_argument("no such place for a mark");
        ahead.stand_down();
        if ((int) kept.size() <= place) kept.resize(place + 1);
        for (Side* c : sides) {
            uint8_t*& to = kept[place][c->own];
            if (!to) to = marks.take(c->own, shelf_bytes());
            c->mem.here();
            ok(hipStreamSynchronize(c->run.stream));
            fold(*c, to, true);
        }
    }
    void back(int place) {
        if (next.up) throw std::logic_error("a pass is still queued");
        if (place < 0 || place >= (int) kept.size() || !kept[place][0]) throw std::out_of_range("nothing is marked there");
        ahead.stand_down();
        for (Side* c : sides) {
            c->mem.here();
            ok(hipStreamSynchronize(c->run.stream));
        }
        for (Side* c : sides) fold(*c, kept[place][c->own], false);
        if (reader) reader->fetch_near(kept[place].data());
    }
    void shelve(bool out, int place, const std::string& path, int tables_n, const uint32_t* const* tables, int count) {
        clear_the_air();
        if (next.up) throw std::logic_error("a pass is still queued");
        ahead.stand_down();
        const int pages = (count + PAGE - 1) / PAGE;
        if (place < 0 || count < 1 || count > pool || tables_n != globals) throw std::invalid_argument("that opening does not fit");
        if ((int) kept.size() <= place) kept.resize(place + 1);
        for (Side* c : sides) {
            uint8_t*& at = kept[place][c->own];
            if (!at && out) throw std::out_of_range("nothing is marked there");
            if (!at) at = marks.take(c->own, shelf_bytes());
            c->mem.here();
            ok(hipStreamSynchronize(c->run.stream));
        }
        std::vector<std::future<void>> cards;
        for (Side* c : sides)
            cards.push_back(std::async(std::launch::async, [&, c] {
                c->mem.here();
                std::vector<uint8_t> rest((size_t) globals * pages * PAGE * SLOT_BYTES);
                Sheet sheet(path + (c->own ? ".twin" : ".hub"), out);
                if (!out) {
                    sheet.move(kept[place][c->own], shelf_bytes());
                    sheet.move(rest.data(), rest.size());
                }
                for (int g = 0; g < globals; ++g) {
                    const Weights& w = c->layer[g * 4 + 3];
                    uint8_t* const at = rest.data() + (size_t) g * pages * PAGE * SLOT_BYTES;
                    for (int from = 0, to; from < pages; from = to) {
                        for (to = from + 1; to < pages && tables[g][to] == tables[g][to - 1] + 1;) ++to;
                        size_t start = 0;
                        for (const auto& [mem, bytes] : {std::pair<void*, size_t>{w.keys, (size_t) HD}, {w.values, (size_t) HD}, {w.meta, (size_t) 16}}) {
                            char* const card = (char*) mem + (size_t) tables[g][from] * PAGE * bytes;
                            uint8_t* const host = at + (start * pages + from * bytes) * PAGE;
                            const size_t n = (size_t) (to - from) * PAGE * bytes;
                            if (out) c->mem.take(host, card, n);
                            else c->mem.put(card, host, n);
                            start += bytes;
                        }
                    }
                }
                if (out) {
                    sheet.move(kept[place][c->own], shelf_bytes());
                    sheet.move(rest.data(), rest.size());
                }
                sheet.close();
            }));
        for (std::future<void>& f : cards) f.wait();
        for (std::future<void>& f : cards) f.get();
        if (!out && reader)
            for (int g = 0; g < globals; ++g)
                for (int lp = 0; lp < pages; ++lp) reader->wrote_far(g, (int) tables[g][lp] * PAGE);
        if (!out) back(place);
    }
    void sit(int one, int two = -1) {
        if (one < 0 || std::max(one, two) >= (int) places.size() || one == two) throw std::out_of_range("no such chat");
        if (one == chat && two == other) return;
        if (next.up) throw std::logic_error("a pass is still queued for the other chat");
        ahead.stand_down();
        since_sit = 0;
        other = two;
        if (one == chat) return;
        chat = one;
        if (reader) reader->sit(one);
    }
    void wrote(const ForgeHipBatch& a) {
        if (!reader || !a.commit_direct) return;
        for (int b = 0; b < a.active_rows; ++b) {
            reader->wrote_near(a.write_slots_local[b], chat);
            for (int g = 0; g < globals; ++g) reader->wrote_far(g, a.write_slots_global[b]);
        }
    }
    void wrote(const ForgeHipCommit& c, int first_of_two = B) {
        if (!reader) return;
        for (int i = 0; i < c.count; ++i) {
            reader->wrote_near(c.dst_slots_local[i], i < first_of_two ? chat : other);
            for (int g = 0; g < globals; ++g) reader->wrote_far(g, c.dst_slots_global[g][i]);
        }
    }
    void forward(const ForgeHipBatch& a, float* logits, float* taps) {
        Server::forward(a, logits, taps);
        wrote(a);
    }
    void forward_topk(const ForgeHipBatch& a, ForgeHipTopKRow* out, int most, float* taps) {
        Server::forward_topk(a, out, most, taps);
        wrote(a);
    }
    void fire_topk(const ForgeHipBatch& a, ForgeHipTopKRow* out, int most) {
        Server::fire_topk(a, out, most);
        wrote(a);
    }
    void commit(const ForgeHipCommit& c, int first_of_two = B) {
        Server::commit(c, first_of_two);
        wrote(c, first_of_two);
    }
    void commit_two(const ForgeHipCommit& c, int first_of_two) {
        if (other < 0) throw std::invalid_argument("no two chats to commit for");
        commit(c, first_of_two);
    }
    int read(const ForgeHipPrefillReq& a, int tap_from, ForgeHipPrefillStats* out) {
        ForgeHipPrefillStats stats_{};
        clear_the_air();
        const int rc = open().read(a, tap_from, stats_);
        if (out) *out = stats_;
        return rc;
    }
    void quiet() { clear_the_air(); }
    void lend(bool on) {
        if (!on) return (void) open();
        clear_the_air();
        reader.reset();
    }
    void show(int count, const int32_t* ids, const float* const* rows) {
        embed.pictures.clear();
        for (int i = 0; i < count; ++i) embed.pictures[ids[i]] = rows[i];
    }
    void clear_the_air() {
        ahead.stand_down();
        if (next.up) {
            for (int b = 0; b < B; ++b) ask[AT_LOCAL + b] = ask[AT_GLOBAL + b] = (u32) -1;
            land();
        }
        for (Side* c : every) {
            c->mem.here();
            ok(hipStreamSynchronize(c->run.stream));
        }
    }
};

}

using forge::split::reading::Reading;
FORGE_DOOR_ENGINE(Reading)
FORGE_DOOR_AHEAD(Reading)
FORGE_DOOR_LEND(Reading)
FORGE_DOOR_CHATS(Reading)
FORGE_DOOR_SHOW(Reading)
FORGE_DOOR_CALL(Reading, forge_hip_sit_two, Change, two >= 0, e.sit(one, two), int32_t one, int32_t two)
FORGE_DOOR_CALL(Reading, forge_hip_queue_two, Change, pair, e.queue_two(*pair, max_k), const ForgeHipPair* pair, int32_t max_k)
FORGE_DOOR_CALL(Reading, forge_hip_commit_two, Step, commit, e.commit_two(*commit, first_of_two), const ForgeHipCommit* commit, int32_t first_of_two)
FORGE_DOOR_CALL(Reading, forge_hip_read, Change, req && req->tokens && req->global_page_tables, e.read(*req, tap_from, out_stats), const ForgeHipPrefillReq* req, int32_t tap_from, ForgeHipPrefillStats* out_stats)
FORGE_DOOR_CALL(Reading, forge_hip_place_taps, Change, true, e.open().place_taps(first_pos, count), int32_t first_pos, int32_t count)
extern "C" FORGE_HIP_API void forge_hip_expect_reader() {
    forge::split::Server::on_loading = [](forge::split::Server& s) -> std::shared_ptr<forge::split::Copies> { return std::make_shared<forge::split::reading::Early>(s); };
}

namespace {
struct Stool {
    forge::u32 *keys[2], *values[2];
    forge::exec::WindowTracker window{forge::split::draft::WIN};
};
std::vector<Stool> stools;
int stool = 0, stool_two = -1;
void take_stools(Drafting& d, int one, int two) {
    if (one < 0 || std::max(one, two) >= (int) stools.size() || one == two) throw std::out_of_range("no such chat");
    if (one == stool && two == stool_two) return;
    d.server.ahead.stand_down();
    auto& to = d.drafter;
    stools[stool].window = to.window;
    if (stool_two >= 0) stools[stool_two].window = to.window_two;
    stool = one;
    stool_two = two;
    const Stool &a = stools[one], &b = stools[two < 0 ? one : two];
    to.window = a.window;
    to.window_two = b.window;
    to.cut = two < 0 ? 0 : to.CUT_AT;
    for (auto* k : to.pair) {
        const int own = k->side->own;
        k->keys = a.keys[own];
        k->values = a.values[own];
        k->keys_two = b.keys[own];
        k->values_two = b.values[own];
    }
}
using forge::split::reading::FOLD;
void fold(Drafting& d, int place, bool out) {
    auto& folded = d.folded;
    using namespace forge::split;
    if (place < 0 || (!out && (place >= (int) folded.size() || !folded[place].at[0]))) throw std::out_of_range("nothing is marked there");
    if ((int) folded.size() <= place) folded.resize(place + 1);
    auto& f = folded[place];
    d.server.ahead.stand_down();
    for (auto* k : d.drafter.pair) {
        uint8_t*& at = f.at[k->side->own];
        if (!at) at = d.marks.take(k->side->own, 2 * FOLD);
        const hipStream_t st = k->side->run.stream;
        k->mem.here();
        if (!out) ok(hipStreamSynchronize(st));
        ok(out ? hipMemcpyAsync(at, k->keys, FOLD, hipMemcpyDeviceToHost, st) : hipMemcpyAsync(k->keys, at, FOLD, hipMemcpyHostToDevice, st));
        ok(out ? hipMemcpyAsync(at + FOLD, k->values, FOLD, hipMemcpyDeviceToHost, st) : hipMemcpyAsync(k->values, at + FOLD, FOLD, hipMemcpyHostToDevice, st));
    }
    (out ? f.window : d.drafter.window) = out ? d.drafter.window : f.window;
}
}
namespace {
void draft_chats(Drafting& d, int count) {
    stools.clear();
    stool = 0;
    stool_two = -1;
    for (int i = 0; i < count; ++i) {
        Stool s;
        for (auto* k : d.drafter.pair) {
            const int own = k->side->own;
            const size_t words = (size_t) forge::split::draft::LAYERS_D * forge::split::draft::KV * forge::split::draft::HOLD;
            s.keys[own] = i ? k->mem.get<forge::u32>(words) : k->keys;
            s.values[own] = i ? k->mem.get<forge::u32>(words) : k->values;
        }
        stools.push_back(s);
    }
}
void put_two(Drafting& d, int pos0, int count, int other_pos0, int other_count) {
    if (!d.drafter.cut) throw std::invalid_argument("two chats each put a row or more");
    d.drafter.put_rows(pos0, count + other_count, d.server.pushed, false, count, other_pos0);
}
void draft_shelve(Drafting& d, bool out, int place, const char* path) {
    auto& folded = d.folded;
    if (place < 0 || (out && (place >= (int) folded.size() || !folded[place].at[0]))) throw std::out_of_range("nothing is marked there");
    if ((int) folded.size() <= place) folded.resize(place + 1);
    auto& f = folded[place];
    d.server.ahead.stand_down();
    forge::split::reading::Sheet sheet(std::string(path) + ".draft", out);
    for (auto* k : d.drafter.pair) {
        uint8_t*& at = f.at[k->side->own];
        if (!at) at = d.marks.take(k->side->own, 2 * FOLD);
        k->mem.here();
        forge::split::ok(hipStreamSynchronize(k->side->run.stream));
        sheet.move(at, 2 * FOLD);
    }
    sheet.move(&f.window, sizeof f.window);
    sheet.close();
    if (!out) fold(d, place, false);
}
}
FORGE_DOOR_CALL(Drafting, forge_drafter_chats, Change, true, draft_chats(e, count), int32_t count)
FORGE_DOOR_CALL(Drafting, forge_drafter_mark, Change, true, fold(e, place, true), int32_t place)
FORGE_DOOR_CALL(Drafting, forge_drafter_back, Change, true, fold(e, place, false), int32_t place)
FORGE_DOOR_CALL(Drafting, forge_drafter_shelve, Change, path && *path, draft_shelve(e, out != 0, place, path), int32_t out, int32_t place, const char* path)
FORGE_DOOR_CALL(Drafting, forge_drafter_sit, Change, true, take_stools(e, chat, -1), int32_t chat)
FORGE_DOOR_CALL(Drafting, forge_drafter_sit_two, Change, two >= 0, take_stools(e, one, two), int32_t one, int32_t two)
FORGE_DOOR_CALL(Drafting, forge_drafter_submit_two, Change, true, e.drafter.submit_two(anchor_pos, anchor_tok, other_pos, other_tok), int32_t anchor_pos, int32_t anchor_tok, int32_t other_pos, int32_t other_tok)
FORGE_DOOR_CALL(Drafting, forge_drafter_ctx_put_two, Change, count > 0 && other_count > 0, put_two(e, pos0, count, other_pos0, other_count), int32_t pos0, int32_t count, int32_t other_pos0, int32_t other_count)
