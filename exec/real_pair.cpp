#include "../core/pair_glimmer.cuh"
#include "pack_file.hpp"
#ifndef FORGE_LANES
#include "../core/bus_select.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace forge::pair {

constexpr int V_ALL = 202048, LAYERS = 52, CONTEXT = 2048;
constexpr int F_HUB = 10752, F_TWIN = 9216, HEAD_HUB = 134144, HEAD_TWIN = V_ALL - HEAD_HUB;
constexpr u32 AT_XA = 0, AT_XF = AT_XA + B * X_ROW + B * kFlag, AT_ATT = AT_XF + B * X_ROW + B * kFlag, AT_DOWN = AT_ATT + B * HALF_A + B * kFlag,
              AT_TOP = AT_DOWN + B * H + B * kFlag, WIRE_WORDS = AT_TOP + B * kFlag;

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
[[noreturn]] void quit(const char* what, int code = 2) {
    std::printf("STOPPED: %s\n", what);
    std::fflush(stdout);
    std::_Exit(code);
}

struct Watch {
    std::atomic<const char*> stage{"start"};
    std::atomic<int> step{0};
    std::atomic<double> until{1e300};
    void at(const char* name, int i, double limit) {
        stage = name;
        step = i;
        until = seconds() + limit;
    }
    void start() {
        std::thread([this] {
            for (;; std::this_thread::sleep_for(std::chrono::milliseconds(50)))
                if (seconds() > until) {
                    std::printf("stuck in: %s %d\n", stage.load(), step.load());
                    quit("a step took too long", 5);
                }
        }).detach();
    }
} watch;

#ifdef FORGE_LANES
struct Memory {
    std::vector<std::vector<uint8_t>> kept;
    template <class T> T* get(size_t n) {
        kept.emplace_back(n * sizeof(T) + 256);
        return (T*) (((uintptr_t) kept.back().data() + 255) & ~(uintptr_t) 255);
    }
    template <class T> T* shared(size_t n) { return get<T>(n); }
    void put(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void take(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
};
#else
void ok(hipError_t e) {
    if (e != hipSuccess) quit(hipGetErrorName(e));
}
struct Memory {
    bus::Card card;
    std::vector<void*> kept, pinned;
    void here() const { ok(hipSetDevice(card.dev)); }
    template <class T> T* get(size_t n) {
        here();
        void* p = nullptr;
        ok(hipMalloc(&p, n * sizeof(T)));
        kept.push_back(p);
        if (n * sizeof(T) < (1 << 22)) ok(hipMemset(p, 0, n * sizeof(T)));
        return (T*) p;
    }
    template <class T> T* shared(size_t n) {
        here();
        void* p = nullptr;
        ok(hipHostMalloc(&p, n * sizeof(T), hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        std::memset(p, 0, n * sizeof(T));
        pinned.push_back(p);
        return (T*) p;
    }
    void put(void* to, const void* from, size_t bytes) {
        here();
        ok(hipMemcpy(to, from, bytes, hipMemcpyHostToDevice));
    }
    void take(void* to, const void* from, size_t bytes) {
        here();
        ok(hipMemcpy(to, from, bytes, hipMemcpyDeviceToHost));
    }
    ~Memory() {
        for (void* p : kept) (void) hipFree(p);
        for (void* p : pinned) (void) hipHostFree(p);
    }
};
#endif

struct Weights {
    Int4 a, o, f, d;
    const float *pre, *post_attn, *ffn, *post_ffn;
    float* kv;
};
struct Side {
    Memory mem;
    Launch run;
    std::vector<Weights> layer;
    Int4 head;
    const float* last_norm = nullptr;
    Input xa, xf, xo, xd;
    float *raw, *q, *own, *oo, *of, *od, *res, *oh;
    u64* inc;
    V *rx, *tx, *rx_stop, *tx_stop;
    u32* ledger;
    u32 *stamps = nullptr, *clock = nullptr;
    std::vector<const char*> marks;
    int f_rows = 0, head_rows = 0;
    bool hub = false;

    template <class... A> void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
#ifndef FORGE_LANES
        mem.here();
#endif
        run(blocks, threads, kernel, args...);
    }
    void mark(const char* name) {
#ifndef FORGE_LANES
        if (!stamps) return;
        go(1, 32, stamp, stamps + marks.size());
        marks.push_back(name);
#else
        (void) name;
#endif
    }
};

struct Pack : PackFile<Memory> {
    explicit Pack(const std::string& path) : PackFile(path, quit) {}
    Int4 matrix(Memory& m, size_t rows, size_t cols) {
        const uint4* w = load<uint4>(m, rows * cols / 32);
        return {w, load<SO>(m, rows * cols / 256)};
    }
};

template <int M, int C, int P, int PER> void multiply(Side& s, const Int4& w, const Input& x, float* out, V* tx = nullptr, u32 tag = 0) {
    s.go((M / 32 * (P / PER) + 7) / 8 + (tx ? B : 0), 256, product<M, C, P, PER>, w.codes, w.scales, x.x, x.sums, out, tx, tag);
}

void load(Side& s, const std::string& path, int layers) {
    Memory& m = s.mem;
    Pack in(path);
    const int F = s.f_rows;
    for (int l = 0; l < layers; ++l) {
        watch.at(s.hub ? "loading the hub, layer" : "loading the twin, layer", l, 15);
        Weights w{};
        w.a = in.matrix(m, ROWS_A, H);
        if (s.hub) w.o = in.matrix(m, H, 2 * HALF_A);
        w.f = in.matrix(m, 2 * F, H);
        w.d = in.matrix(m, H, F);
        if (s.hub) {
            w.pre = in.load<float>(m, H);
            w.post_attn = in.load<float>(m, H);
            w.ffn = in.load<float>(m, H);
            w.post_ffn = in.load<float>(m, H);
        }
        w.kv = m.get<float>((size_t) CONTEXT * 2 * HD);
        s.layer.push_back(w);
    }
    watch.at(s.hub ? "the hub's head and work space" : "the twin's head and work space", 0, 20);
    if (layers == LAYERS) {
        if (s.hub) s.last_norm = in.load<float>(m, H);
        s.head = in.matrix(m, s.head_rows, H);
        if (in.more()) quit("the weight file is longer than the model");
        s.oh = m.get<float>((size_t) B * s.head_rows);
    }
    s.xa = Input(m.get<u32>(quant_words<H>), H);
    s.xf = Input(m.get<u32>(quant_words<H>), H);
    s.xo = Input(m.get<u32>(quant_words<2 * HALF_A>), 2 * HALF_A);
    s.xd = Input(m.get<u32>((F / 4 + F / 256 + 1) * B), F);
    s.raw = m.get<float>((size_t) SUMS_A * B * ROWS_A);
    s.q = m.get<float>(B * HALF_A);
    s.own = m.get<float>(B * HALF_A);
    s.oo = m.get<float>((size_t) 4 * B * H);
    s.of = m.get<float>((size_t) B * 2 * F);
    s.od = m.get<float>((size_t) 6 * B * H);
    s.res = m.get<float>(B * H);
    s.ledger = m.get<u32>(4);
    u64 inc[HD / 2];
    rope_table(inc, HD, 500000);
    s.inc = m.get<u64>(HD / 2);
    m.put(s.inc, inc, sizeof inc);
}

template <class W> struct Pass {
    Side &hub, &twin;
    int layers;
    u32 epoch;
    const float* given = nullptr;

    void attention(Side& s, int l, int p0, u32 tag) {
        const Weights& w = s.layer[l];
        s.go((B * (QH + 2) + 7) / 8, 256, l % 4 == 3 ? heads<false> : heads<true>, s.raw, s.xa.scale, s.inc, s.q, w.kv, p0);
        s.mark("heads");
        if (s.hub) s.go(B, 512, attend<W, false>, s.q, w.kv, s.raw, s.xa.scale, s.own, nullptr, tag, p0);
        else s.go(B, 512, attend<W, true>, s.q, w.kv, s.raw, s.xa.scale, nullptr, s.tx + AT_ATT, tag, p0);
        s.mark("attend");
    }
    template <int F> void act(Side& s, u32 tag) {
        s.go(B, 512, swiglu<F, 1>, s.of, s.xf.scale, s.xd.x, s.xd.sums, s.xd.scale, s.tx + AT_TOP, s.rx + AT_TOP, s.rx_stop, s.tx_stop, s.ledger, epoch, tag);
    }
    void get(Side& s, u32 at, u32 tag, u32* x) {
        s.go(B, 256, fetch, s.rx + at, s.rx_stop, s.tx_stop, s.ledger, epoch, tag, x);
    }
    void queue(int p0, const float* embeddings, float* logits, float* trace) {
        Side &h = hub, &t = twin;
        h.go(16, 256, copy4, embeddings, h.res, B * H);
        h.go(B, 256, layer::normalize<H, B, 0, false, true>, h.res, nullptr, nullptr, nullptr, h.layer[0].pre, nullptr, h.xa.x, h.xa.sums, h.xa.scale, 1e-5f);
        h.mark("open");
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + l;
            const Weights &w = h.layer[l], &v = t.layer[l];
            multiply<ROWS_A, H, SUMS_A, 1>(h, w.a, h.xa, h.raw, h.tx + AT_XA, tag);
            h.mark("A");
            get(t, AT_XA, tag, t.xa.x);
            t.mark("get XA");
            multiply<ROWS_A, H, SUMS_A, 1>(t, v.a, t.xa, t.raw);
            t.mark("A");
            attention(t, l, p0, tag);
            attention(h, l, p0, tag);
            h.go(B, 256, join<W>, h.own, h.rx + AT_ATT, h.rx_stop, h.tx_stop, h.ledger, epoch, tag, h.xo.x, h.xo.sums, h.xo.scale);
            h.mark("join");
            multiply<H, 2 * HALF_A, 4, 1>(h, w.o, h.xo, h.oo);
            h.mark("O");
            h.go(B, 256, layer::normalize<H, B, 4, true, true>, h.res, h.oo, h.xo.scale, w.post_attn, w.ffn, nullptr, h.xf.x, h.xf.sums, h.xf.scale, 1e-5f);
            h.mark("resid");
            multiply<2 * F_HUB, H, 2, 2>(h, w.f, h.xf, h.of, h.tx + AT_XF, tag);
            h.mark("F");
            get(t, AT_XF, tag, t.xf.x);
            t.mark("get XF");
            multiply<2 * F_TWIN, H, 2, 2>(t, v.f, t.xf, t.of);
            t.mark("F");
#ifdef FORGE_LANES
            const u32 none[4] = {0u, tag, ~tag, 0u};
            for (int b = 0; b < B; ++b)
                for (int i = 0; i < 4; ++i) t.rx[AT_TOP + b * kFlag + i] = none[i];
            act<F_TWIN>(t, tag);
#endif
            act<F_HUB>(h, tag);
            h.mark("swiglu");
            act<F_TWIN>(t, tag);
            t.mark("swiglu");
            multiply<H, F_TWIN, 4, 1>(t, v.d, t.xd, t.od);
            t.mark("D");
            t.go(B, 256, give_down<4, W>, t.od, t.xd.scale, t.tx + AT_DOWN, tag);
            t.mark("give D");
            multiply<H, F_HUB, 6, 2>(h, w.d, h.xd, h.od);
            h.mark("D");
            const float* next = l + 1 < layers ? h.layer[l + 1].pre : h.last_norm ? h.last_norm : w.pre;
            h.go(B, 256, take_down<6, W>, h.res, h.od, h.xd.scale, w.post_ffn, next, h.rx + AT_DOWN, h.rx_stop, h.tx_stop, h.ledger, epoch, tag, h.xa.x, h.xa.sums, h.xa.scale);
            h.mark("take D");
            if (trace) h.go(16, 256, copy4, h.res, trace + (size_t) l * B * H, B * H);
            if (given) {
                h.go(16, 256, copy4, given + (size_t) l * B * H, h.res, B * H);
                h.go(B, 256, layer::normalize<H, B, 0, false, true>, h.res, nullptr, nullptr, nullptr, next, nullptr, h.xa.x, h.xa.sums, h.xa.scale, 1e-5f);
            }
        }
        if (!logits) return;
        multiply<HEAD_HUB, H, 1, 1>(h, h.head, h.xa, h.oh, h.tx + AT_XA, epoch + layers);
        h.mark("head");
        h.go(B * HEAD_HUB / 1024, 256, logits_out<HEAD_HUB, V_ALL>, h.oh, h.xa.scale, logits);
        h.mark("logits");
        get(t, AT_XA, epoch + layers, t.xa.x);
        t.mark("get XA");
        multiply<HEAD_TWIN, H, 1, 1>(t, t.head, t.xa, t.oh);
        t.mark("head");
        t.go((B * HEAD_TWIN + 1023) / 1024, 256, logits_out<HEAD_TWIN, V_ALL>, t.oh, t.xa.scale, logits + HEAD_HUB);
        t.mark("logits");
    }
};

struct Engine {
    Side hub, twin;
    int layers;
    float *embeddings = nullptr, *logits = nullptr, *trace = nullptr, *given = nullptr;
#ifdef FORGE_LANES
    std::vector<u32> wire[2];
    u32 epoch = 1;
#else
    tp::PeerChannel link;
    V* flag = nullptr;
    u32 tries = 0;
#endif

    Engine(const std::string& one, const std::string& two, int layers_) : layers(layers_) {
        hub.hub = true;
        hub.f_rows = F_HUB;
        hub.head_rows = HEAD_HUB;
        twin.f_rows = F_TWIN;
        twin.head_rows = HEAD_TWIN;
#ifdef FORGE_LANES
        for (auto& w : wire) w.assign(WIRE_WORDS + 8, 0u);
        const auto base = [&](int i) { return (V*) (((uintptr_t) wire[i].data() + 15) & ~(uintptr_t) 15); };
        hub.rx = twin.tx = base(0);
        twin.rx = hub.tx = base(1);
        hub.rx_stop = hub.tx_stop = twin.rx_stop = twin.tx_stop = nullptr;
        load(hub, one, layers);
        load(twin, two, layers);
        room();
#else
        bus::Card cards[2];
        bus::select({3, 6}, cards);
        hub.mem.card = cards[0];
        twin.mem.card = cards[1];
        load(hub, one, layers);
        load(twin, two, layers);
        room();
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            ok(hipDeviceSynchronize());
        }
        watch.at("opening the link", 0, 15);
        if (!link.open(cards[0].dev, cards[1].dev, WIRE_WORDS * 4)) quit("the link did not open");
        std::printf("link: %s\n", link.direct() ? "card to card" : "through host memory");
        Side* sides[2] = {&hub, &twin};
        for (int i = 0; i < 2; ++i) {
            Side& s = *sides[i];
            bus::bind(cards[i]);
            ok(hipStreamCreate(&s.run.stream));
            s.rx = link[i].rx;
            s.tx = link[i].tx.argument();
            s.rx_stop = link[i].rx_stop;
            s.tx_stop = link[i].tx_stop.argument();
        }
        for (Side* s : sides)
            if (!link.keep(s->mem.card.dev, s->ledger)) quit("the link cannot keep another ledger");
#endif
    }
    void room() {
        embeddings = hub.mem.shared<float>(B * H);
        logits = hub.mem.shared<float>((size_t) B * V_ALL);
        trace = hub.mem.get<float>((size_t) layers * B * H);
        given = hub.mem.get<float>((size_t) layers * B * H);
#ifndef FORGE_LANES
        flag = (V*) hub.mem.shared<u32>(16);
        for (Side* s : {&hub, &twin}) s->clock = s->mem.get<u32>(4096);
#endif
    }
    template <class W> double pass(int p0, const float* rows, bool head, bool traced, bool replay = false) {
        std::memcpy(embeddings, rows, sizeof(float) * B * H);
#ifdef FORGE_LANES
        const double from = seconds();
        Pass<W>{hub, twin, layers, epoch, replay ? given : nullptr}.queue(p0, embeddings, head ? logits : nullptr, traced ? trace : nullptr);
        epoch += layers + 1;
        return seconds() - from;
#else
        watch.at("pass, first position", p0, 25);
        const u32 epoch = link.reserve(layers + 1);
        if (!epoch) quit("no tags left");
        const u32 key = ++tries;
        hub.go(1, 32, gate, flag, key);
        hub.mark("go");
        twin.mark("go");
        Pass<W>{hub, twin, layers, epoch, replay ? given : nullptr}.queue(p0, embeddings, head ? logits : nullptr, traced ? trace : nullptr);
        for (Side* s : {&hub, &twin}) {
            ok(s->run.status);
            s->mem.here();
            (void) hipStreamQuery(s->run.stream);
        }
        const double from = seconds();
        *flag = key;
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            for (;;) {
                const hipError_t e = hipStreamQuery(s->run.stream);
                if (e == hipSuccess) break;
                if (e != hipErrorNotReady) quit(hipGetErrorName(e));
                if (seconds() - from > 20) quit("a pass did not end in 20 s", 3);
            }
        }
        const double spent = seconds() - from;
        bool lost = false;
        for (Side* s : {&hub, &twin}) {
            u32 note[4];
            s->mem.take(note, s->ledger, sizeof note);
            if (note[0] == epoch) {
                std::printf("hand-off lost on the %s: reason %u, layer %u, site %u\n", s->hub ? "hub" : "twin", note[1], note[2] - epoch, note[3]);
                lost = true;
            }
        }
        return lost ? -1. : spent;
#endif
    }
};

void row(const char* name, std::vector<double> ms) {
    if (ms.empty()) return;
    double sum = 0;
    for (double x : ms) sum += x;
    std::sort(ms.begin(), ms.end());
    std::printf("T {\"arm\": \"%s\", \"passes\": %zu, \"mean_ms\": %.3f, \"p50_ms\": %.3f, \"min_ms\": %.3f, \"max_ms\": %.3f}\n", name, ms.size(), sum / ms.size(), ms[ms.size() / 2], ms.front(), ms.back());
    std::fflush(stdout);
}

bool over() {
    const char* stop = std::getenv("FORGE_STOP_FILE");
    return stop && std::ifstream(stop).good();
}

template <class W> void read(Engine& e, const std::vector<std::vector<float>>& prompts, std::ofstream& out, bool traced, const char* name, std::ifstream* given = nullptr) {
    const bool head = e.layers == LAYERS;
    for (const auto& x : prompts) {
        std::vector<double> ms;
        const int rows = (int) (x.size() / H);
        for (int p0 = 0; p0 < rows; p0 += B) {
            if (given) {
                std::vector<float> t((size_t) e.layers * B * H);
                if (!given->read((char*) t.data(), t.size() * sizeof(float))) quit("the residuals to replay are short");
                e.hub.mem.put(e.given, t.data(), t.size() * sizeof(float));
            }
            const double spent = e.pass<W>(p0, x.data() + (size_t) p0 * H, head, traced, given);
            if (spent < 0) quit("a hand-off was lost", 4);
            ms.push_back(1e3 * spent);
            if (head) out.write((const char*) e.logits, sizeof(float) * B * V_ALL);
            if (traced) {
                std::vector<float> t((size_t) e.layers * B * H);
                e.hub.mem.take(t.data(), e.trace, t.size() * sizeof(float));
                out.write((const char*) t.data(), t.size() * sizeof(float));
            }
        }
        row(name, ms);
    }
}

#ifndef FORGE_LANES
template <class W> void warm(Engine& e, const std::vector<float>& x) {
    for (int i = 0; i < 6; ++i) {
        const double s = e.pass<W>(0, x.data(), e.layers == LAYERS, false);
        std::printf("warm-up pass %d: %.2f ms\n", i, 1e3 * s);
        if (s > 0 && i) return;
    }
    quit("no warm-up pass kept its hand-offs", 4);
}
template <class W> void race(Engine& e, const std::vector<float>& x, const char* name, double limit) {
    const int p0 = (int) (x.size() / H) - B;
    const float* rows = x.data() + (size_t) p0 * H;
    std::vector<double> ms;
    for (const double until = seconds() + limit; seconds() < until && !over();) {
        const double spent = e.pass<W>(p0, rows, true, false);
        if (spent < 0) quit("a hand-off was lost", 4);
        ms.push_back(1e3 * spent);
    }
    row(name, ms);
}
template <class W> void phases(Engine& e, const std::vector<float>& x) {
    const int p0 = (int) (x.size() / H) - B;
    for (Side* s : {&e.hub, &e.twin}) s->stamps = s->clock;
    const double ms = 1e3 * e.pass<W>(p0, x.data() + (size_t) p0 * H, true, false);
    for (Side* s : {&e.hub, &e.twin}) {
        std::vector<u32> at(s->marks.size());
        s->mem.take(at.data(), s->stamps, at.size() * 4);
        std::vector<std::pair<std::string, double>> sum;
        for (size_t i = 1; i < at.size(); ++i) {
            auto hit = std::find_if(sum.begin(), sum.end(), [&](const auto& p) { return p.first == s->marks[i]; });
            if (hit == sum.end()) hit = sum.insert(sum.end(), {s->marks[i], 0.});
            hit->second += (at[i] - at[i - 1]) / (double) (1000 * tp::kTicksPerUs);
        }
        std::printf("P {\"card\": \"%s\", \"stamped_pass_ms\": %.3f, \"ms\": {", s->hub ? "hub" : "twin", ms);
        for (size_t i = 0; i < sum.size(); ++i) std::printf("%s\"%s\": %.3f", i ? ", " : "", sum[i].first.c_str(), sum[i].second);
        std::printf("}}\n");
        s->stamps = nullptr;
        s->marks.clear();
    }
    std::fflush(stdout);
}
#endif

int execute(int n, char** v) {
    if (n < 6) return 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int layers = std::atoi(v[5]);
    if (layers < 1 || layers > LAYERS) return 1;
    std::ifstream in(v[3], std::ios::binary);
    int count = 0;
    in.read((char*) &count, 4);
    std::vector<std::vector<float>> prompts(count);
    for (auto& x : prompts) {
        int rows = 0;
        in.read((char*) &rows, 4);
        if (rows < B || rows % B || rows > CONTEXT) quit("a prompt is whole passes of 16 rows, 2048 at most");
        x.resize((size_t) rows * H);
        in.read((char*) x.data(), x.size() * sizeof(float));
    }
    if (!in) quit("the prompt file is short");
#ifndef FORGE_LANES
    watch.start();
#endif
    const double from = seconds();
    Engine e(v[1], v[2], layers);
    std::printf("loaded %d layers in %.1f s, %d and %d feed-forward rows, %d and %d head rows\n", layers, seconds() - from, F_HUB, F_TWIN, HEAD_HUB, HEAD_TWIN);
    std::ofstream out(v[4], std::ios::binary);
    const bool replay = n > 7;
    std::ifstream given;
    if (replay) given.open(v[7], std::ios::binary);
#ifdef FORGE_LANES
    read<float>(e, prompts, out, true, "processor");
    if (replay) read<float>(e, {prompts[0]}, out, true, "processor, replay", &given);
#else
    const double secs = n > 6 ? std::atof(v[6]) : 0;
    if (layers == LAYERS) {
        warm<float>(e, prompts[0]);
        warm<_Float16>(e, prompts[0]);
    } else warm<float>(e, prompts[0]);
    read<float>(e, {prompts[0]}, out, true, "float wire, traced");
    if (layers == LAYERS) {
        read<float>(e, prompts, out, false, "float wire");
        read<_Float16>(e, prompts, out, false, "half wire");
        if (replay) read<float>(e, {prompts[0]}, out, true, "replay", &given);
        if (secs > 0) {
            race<float>(e, prompts.back(), "float wire, last pass", secs);
            race<_Float16>(e, prompts.back(), "half wire, last pass", secs);
            phases<_Float16>(e, prompts.back());
        }
    }
#endif
    watch.at("closing", 0, 60);
    out.close();
    if (!out) quit("the result was not written");
    std::printf("REAL_PAIR DONE\n");
    return 0;
}

}

int main(int n, char** v) {
    const int code = forge::pair::execute(n, v);
    std::fflush(stdout);
    std::_Exit(code);
}
