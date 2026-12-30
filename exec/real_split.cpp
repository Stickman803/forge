#include "split_drafter.hpp"
#include <atomic>
#include <chrono>
#include <fstream>
#include <memory>
#include <numeric>
#include <thread>

namespace forge::split {

constexpr int CONTEXT = 131072, RING = 2176;

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
const double born = seconds();
void quit(const char* what, int code) {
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

const char* name(const Side& s) { return s.own == 2 ? "rx6600" : s.own ? "twin" : "hub"; }

struct Engine {
    Side hub, twin, small;
    Side* sides[2] = {&hub, &twin};
    std::vector<Side*> all{&hub, &twin};
    int layers;
    float* embeddings = nullptr;
    u32* ask = nullptr;
#ifdef FORGE_LANES
    std::vector<u32> wire[4];
    u32 epoch = 1;
#else
    tp::PeerChannel link;
    V* flag = nullptr;
    u32 tries = 0;
#endif
    Engine(const std::string& one, const std::string& two, int layers_) : layers(layers_) {
        twin.own = 1;
#ifdef FORGE_LANES
        for (auto& w : wire) w.assign(std::max({WIRE_WORDS, FAR_WORDS, 2 * NORM_WORDS}) + 8, 0u);
        const auto base = [&](int i) { return (V*) (((uintptr_t) wire[i].data() + 15) & ~(uintptr_t) 15); };
        hub.rx = twin.tx = base(0);
        twin.rx = hub.tx = base(1);
        join_norms(sides, base(3));
        hub.rx_stop = hub.tx_stop = twin.rx_stop = twin.tx_stop = nullptr;
        load_split(hub, one, twin, two, F3 ? &small : nullptr, layers, RING, CONTEXT, true);
        if (F3) join(base(2));
        room();
#else
        bus::Card cards[3];
        std::printf("%.1f s: opening the cards\n", seconds() - born);
        if (F3) bus::select({3, 6, 12}, cards);
        else bus::select({3, 6}, cards);
        std::printf("%.1f s: cards open\n", seconds() - born);
        hub.mem.card = cards[0];
        twin.mem.card = cards[1];
        watch.at("loading", 0, 280);
        if (F3) small.mem.card = cards[2];
        load_split(hub, one, twin, two, F3 ? &small : nullptr, layers, RING, CONTEXT, true);
        if (F3) {
            join((V*) hub.mem.shared<u32>(FAR_WORDS));
        }
        std::printf("%.1f s: all loaded\n", seconds() - born);
        room();
        for (Side* s : all) {
            s->mem.here();
            ok(hipDeviceSynchronize());
        }
        if (F3) {
            bus::bind(cards[2]);
            small.run.stream = stream_on(small.mem);
        }
        watch.at("opening the link", 0, 15);
        if (!link.open(cards[0].dev, cards[1].dev, WIRE_WORDS * 4)) quit("the link did not open");
        if (F3 && link.direct()) {
            hub.relay_far = true;
            twin.relay_far = true;
        }
        join_norms(sides, (V*) hub.mem.shared<u32>(2 * NORM_WORDS));
        std::printf("link: %s\n", link.direct() ? "card to card" : "through host memory");
        for (int i = 0; i < 2; ++i) {
            Side& s = *sides[i];
            bus::bind(cards[i]);
            s.run.stream = stream_on(s.mem);
            s.rx = link[i].rx;
            s.tx = link[i].tx.argument();
            s.rx_stop = link[i].rx_stop;
            s.tx_stop = link[i].tx_stop.argument();
        }
        for (Side* s : all)
            if (!link.keep(s->mem.card.dev, s->ledger)) quit("the link cannot keep another ledger");
#endif
    }
    void join(V* wire_) {
        small.own = 2;
        join_third(small, sides, wire_);
        all.push_back(&small);
    }
    void room() {
        embeddings = hub.mem.shared<float>(B * H);
        ask = hub.mem.shared<u32>(ASK_WORDS);
        std::vector<u32> pages(CONTEXT / PAGE);
        std::iota(pages.begin(), pages.end(), 0u);
        for (Side* s : sides)
            for (const Weights& w : s->layer)
                if (w.pages) s->mem.put(w.pages, pages.data(), pages.size() * 4);
#ifndef FORGE_LANES
        flag = (V*) hub.mem.shared<u32>(16);
        for (Side* s : all) s->clock = s->mem.get<u32>(4096);
#endif
    }
    void put_given(const float* t) {
        std::vector<float> part((size_t) layers * B * HH);
        for (Side* s : sides) {
            for (size_t r = 0; r < (size_t) layers * B; ++r) std::memcpy(part.data() + r * HH, t + r * H + s->own * HH, HH * sizeof(float));
            s->mem.put(s->given, part.data(), part.size() * sizeof(float));
        }
    }
    int token(int b) const {
        const Side* top = &hub;
        for (const Side* s : all)
            if (s->best && s->best[2 * b] > top->best[2 * b]) top = s;
        return token_of(top->own, (int) top->best[2 * b + 1]);
    }
    void take_logits(float* y) {
        for (Side* s : all)
            if (s->logits) take_rows(*s, B, y);
        for (int b = 0; b < B; ++b) {
            const float* const r = y + (size_t) b * V_ALL;
            if (token(b) != (int) (std::max_element(r, r + V_ALL) - r)) quit("the cards picked another token than the logits do", 6);
        }
    }
    void take_trace(float* t) {
        std::vector<float> part((size_t) layers * B * HH);
        for (Side* s : sides) {
            s->mem.take(part.data(), s->trace, part.size() * sizeof(float));
            for (size_t r = 0; r < (size_t) layers * B; ++r) std::memcpy(t + r * H + s->own * HH, part.data() + r * HH, HH * sizeof(float));
        }
    }
    double pass(int p0, const float* rows, bool head, bool traced, bool replay = false) {
        std::memcpy(embeddings, rows, sizeof(float) * B * H);
        for (int b = 0; b < B; ++b) {
            ask[AT_POS + b] = ask[AT_GLOBAL + b] = p0 + b;
            ask[AT_KIN + b] = (2u << b) - 1;
            ask[AT_LOCAL + b] = (p0 + b) % RING;
        }
        const Ask what{p0, REACH, head ? BEST : NO_HEAD};
#ifdef FORGE_LANES
        const double from = seconds();
        Pass{{&hub, &twin}, layers, epoch, replay, F3 ? &small : nullptr}.queue(what, ask, embeddings, traced);
        epoch += layers + 1;
        return seconds() - from;
#else
        watch.at("pass, first position", p0, 25);
        const u32 epoch = link.reserve(layers + 1);
        if (!epoch) quit("no tags left");
        const u32 key = ++tries;
        for (Side* s : all) {
            s->go(1, 32, gate, flag, key);
            s->mark("go");
        }
        Pass{{&hub, &twin}, layers, epoch, replay, F3 ? &small : nullptr}.queue(what, ask, embeddings, traced);
        for (Side* s : all) {
            ok(s->run.status);
            s->mem.here();
            (void) hipStreamQuery(s->run.stream);
        }
        const double from = seconds();
        *flag = key;
        until_done(all, epoch, epoch);
        const double spent = seconds() - from;
        bool lost = false;
        for (Side* s : all) {
            const volatile u32* const note = s->told;
            if (note[0] == epoch) {
                std::printf("hand-off lost on the %s: reason %u, layer %u, site %u\n", name(*s), (u32) note[1], (u32) note[2] - epoch, (u32) note[3]);
                lost = true;
            }
            const u32 late = note[4 + LATE];
            if (late) {
                std::printf("a product on the %s waited in vain for its other half\n", name(*s));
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

void read(Engine& e, const std::vector<std::vector<float>>& prompts, std::ofstream& out, bool traced, const char* name, std::ifstream* given = nullptr) {
    const bool head = e.layers == LAYERS;
    for (const auto& x : prompts) {
        std::vector<double> ms;
        const int rows = (int) (x.size() / H);
        for (int p0 = 0; p0 < rows; p0 += B) {
            if (given) {
                std::vector<float> t((size_t) e.layers * B * H);
                if (!given->read((char*) t.data(), t.size() * sizeof(float))) quit("the residuals to replay are short");
                e.put_given(t.data());
            }
            const double spent = e.pass(p0, x.data() + (size_t) p0 * H, head, traced, given);
            if (spent < 0) quit("a hand-off was lost", 4);
            ms.push_back(1e3 * spent);
            if (head) {
                std::vector<float> y((size_t) B * V_ALL);
                e.take_logits(y.data());
                out.write((const char*) y.data(), y.size() * sizeof(float));
            }
            if (traced) {
                std::vector<float> t((size_t) e.layers * B * H);
                e.take_trace(t.data());
                out.write((const char*) t.data(), t.size() * sizeof(float));
            }
        }
        row(name, ms);
    }
}

#ifndef FORGE_LANES
void warm(Engine& e, const std::vector<float>& x) {
    for (int i = 0; i < 6; ++i) {
        const double s = e.pass(0, x.data(), e.layers == LAYERS, false);
        std::printf("warm-up pass %d: %.2f ms\n", i, 1e3 * s);
        if (s > 0 && i) return;
    }
    quit("no warm-up pass kept its hand-offs", 4);
}
void race(Engine& e, const std::vector<float>& x, const char* name, double limit, bool head) {
    const int p0 = (int) (x.size() / H) - B;
    const float* rows = x.data() + (size_t) p0 * H;
    std::vector<double> ms;
    for (const double until = seconds() + limit; seconds() < until && !over();) {
        const double spent = e.pass(p0, rows, head, false);
        if (spent < 0) quit("a hand-off was lost", 4);
        ms.push_back(1e3 * spent);
    }
    row(name, ms);
}
double mhz(const std::vector<u32>& at) { return (double) (at[at.size() - 1] - at[1]) / (double) (at[at.size() - 2] - at[0]) * tp::kTicksPerUs; }
void phases(Engine& e, const std::vector<float>& x, int start = 0) {
    const int from = (int) (x.size() / H) - B, p0 = start ? start : from;
    for (int i = 0; i < 8; ++i) (void) e.pass(p0, x.data() + (size_t) from * H, e.layers == LAYERS, false);
    for (Side* s : e.all) s->stamps = s->clock;
    const double ms = 1e3 * e.pass(p0, x.data() + (size_t) from * H, e.layers == LAYERS, false);
    for (Side* s : e.all) {
        std::vector<u32> at(2 * s->marks.size());
        s->mem.take(at.data(), s->stamps, at.size() * 4);
        std::vector<std::pair<std::string, double>> sum;
        for (size_t i = 1; i < s->marks.size(); ++i) {
            auto hit = std::find_if(sum.begin(), sum.end(), [&](const auto& p) { return p.first == s->marks[i]; });
            if (hit == sum.end()) hit = sum.insert(sum.end(), {s->marks[i], 0.});
            hit->second += (at[2 * i] - at[2 * i - 2]) / (double) (1000 * tp::kTicksPerUs);
        }
        std::printf("P {\"at\": %d, \"card\": \"%s\", \"stamped_pass_ms\": %.3f, \"mhz\": %.0f, \"ms\": {", p0, name(*s), ms, mhz(at));
        for (size_t i = 0; i < sum.size(); ++i) std::printf("%s\"%s\": %.3f", i ? ", " : "", sum[i].first.c_str(), sum[i].second);
        std::printf("}}\n");
        s->stamps = nullptr;
        s->marks.clear();
    }
    std::fflush(stdout);
}
#endif

struct Bare {
    Side hub, twin, small;
    Side* sides[2] = {&hub, &twin};
#ifdef FORGE_LANES
    std::vector<u32> wire[4];
    u32 epoch = 1;
    u32 reserve(u32 n) { return (epoch += n) - n; }
#else
    tp::PeerChannel link;
    u32 reserve(u32 n) { return link.reserve(n); }
#endif
    void room() {
        for (Side* s : sides) {
            room_for_passes(*s, 0, RING, RING, false);
            room_for_answers(*s);
        }
    }
    Bare() {
        twin.own = 1;
        small.own = 2;
#ifdef FORGE_LANES
        for (auto& w : wire) w.assign(std::max({WIRE_WORDS, FAR_WORDS, 2 * NORM_WORDS}) + 8, 0u);
        const auto base = [&](int i) { return (V*) (((uintptr_t) wire[i].data() + 15) & ~(uintptr_t) 15); };
        hub.rx = twin.tx = base(0);
        twin.rx = hub.tx = base(1);
        join_norms(sides, base(3));
        hub.rx_stop = hub.tx_stop = twin.rx_stop = twin.tx_stop = nullptr;
        room();
        V* const outward = base(2);
#else
        bus::Card cards[3];
        if (F3) bus::select({3, 6, 12}, cards);
        else bus::select({3, 6}, cards);
        hub.mem.card = cards[0];
        twin.mem.card = cards[1];
        small.mem.card = cards[2];
        room();
        V* const outward = F3 ? (V*) hub.mem.shared<u32>(FAR_WORDS) : nullptr;
#endif
        if (F3) {
            third_rooms(small, 0);
            room_for_answers(small);
            join_third(small, sides, outward);
        }
#ifndef FORGE_LANES
        if (F3) small.run.stream = stream_on(small.mem);
        if (!link.open(cards[0].dev, cards[1].dev, WIRE_WORDS * 4)) quit("the link did not open");
        if (F3 && link.direct()) {
            hub.relay_far = true;
            twin.relay_far = true;
        }
        join_norms(sides, (V*) hub.mem.shared<u32>(2 * NORM_WORDS));
        std::printf("link: %s\n", link.direct() ? "card to card" : "through host memory");
        for (int i = 0; i < 2; ++i) {
            Side& s = *sides[i];
            s.run.stream = stream_on(s.mem);
            s.rx = link[i].rx;
            s.tx = link[i].tx.argument();
            s.rx_stop = link[i].rx_stop;
            s.tx_stop = link[i].tx_stop.argument();
        }
        for (Side* s : sides)
            if (!link.keep(s->mem.card.dev, s->ledger)) quit("the link cannot keep another ledger");
        if (F3 && !link.keep(small.mem.card.dev, small.ledger)) quit("the link cannot keep another ledger");
#endif
    }
};

int try_drafter(int n, char** v) {
    if (n < 7) return 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ++v;
    std::ifstream in(v[4], std::ios::binary);
    int rows = 0, count = 0;
    in.read((char*) &rows, 4);
    in.read((char*) &count, 4);
    std::vector<int> at(2 * count);
    std::vector<float> mask(H), anchors((size_t) count * H), taps((size_t) rows * TAPS * H);
    in.read((char*) at.data(), at.size() * 4);
    in.read((char*) mask.data(), mask.size() * 4);
    in.read((char*) anchors.data(), anchors.size() * 4);
    in.read((char*) taps.data(), taps.size() * 4);
    if (!in) quit("the drafter's prompt is short");
    int now = -1;
    Bare e;
    const double from = seconds();
    draft::Drafter d(e.hub, e.twin, F3 ? &e.small : nullptr, {v[1], v[2], v[3]}, [&](int, float* to) { std::memcpy(to, now < 0 ? mask.data() : anchors.data() + (size_t) now * H, H * 4u); }, [&](u32 k) { return e.reserve(k); });
    std::printf("drafter loaded in %.1f s\n", seconds() - from);
    std::ofstream out(v[5], std::ios::binary);
    int filled = 0;
    for (now = 0; now < count; ++now) {
        for (; filled < at[2 * now]; filled += std::min(B, at[2 * now] - filled)) d.put(filled, std::min(B, at[2 * now] - filled), taps.data() + (size_t) filled * TAPS * H);
        ForgeHipDraftOut r;
        d.submit(at[2 * now], at[2 * now + 1]);
        d.collect(r);
        out.write((const char*) &r, sizeof r);
    }
#ifndef FORGE_LANES
    now = count - 1;
    constexpr int LONG = 2304;
    for (int p = at[2 * now]; p < LONG; p += B - p % B) d.put(p, B - p % B, taps.data() + (size_t) (p % (rows - B)) * TAPS * H);
    std::vector<double> put, drafted;
    ForgeHipDraftOut r;
    for (Side* s : d.all) s->clock = s->mem.get<u32>(4096);
    for (int i = 0; i < 400; ++i) {
        const double a = seconds();
        d.context(LONG - 8, 8, d.straight, true);
        d.settle();
        const double b = seconds();
        d.submit(LONG, at[2 * now + 1]);
        d.collect(r);
        put.push_back(1e3 * (b - a));
        drafted.push_back(1e3 * (seconds() - b));
    }
    for (auto* ms : {&put, &drafted}) std::sort(ms->begin(), ms->end());
    std::printf("T {\"context_p50_ms\": %.3f, \"draft_p50_ms\": %.3f, \"draft_min_ms\": %.3f, \"draft_max_ms\": %.3f, \"launch_ms\": %.3f, \"host_ms\": %.3f}\n", put[200], drafted[200], drafted[0], drafted[399], d.stats.draft_launch_ms / d.stats.draft_calls, d.stats.draft_host_ms / d.stats.draft_calls);
    for (Side* s : d.all) s->stamps = s->clock;
    d.submit(LONG, at[2 * now + 1]);
    d.collect(r);
    d.settle();
    for (Side* s : d.all) {
        std::vector<u32> t(2 * s->marks.size());
        s->mem.take(t.data(), s->stamps, t.size() * 4);
        std::vector<std::pair<std::string, double>> sum;
        for (size_t i = 1; i < s->marks.size(); ++i) {
            auto hit = std::find_if(sum.begin(), sum.end(), [&](const auto& p) { return p.first == s->marks[i]; });
            if (hit == sum.end()) hit = sum.insert(sum.end(), {s->marks[i], 0.});
            hit->second += (t[2 * i] - t[2 * i - 2]) / (double) tp::kTicksPerUs;
        }
        std::printf("P {\"card\": %d, \"us\": {", s->own);
        for (size_t i = 0; i < sum.size(); ++i) std::printf("%s\"%s\": %.1f", i ? ", " : "", sum[i].first.c_str(), sum[i].second);
        std::printf("}}\n");
    }
#endif
    out.close();
    if (!out) quit("the result was not written");
    std::printf("REAL_DRAFT DONE\n");
    return 0;
}

int execute(int n, char** v) {
    if (n > 1 && !std::strcmp(v[1], "draft")) return try_drafter(n, v);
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
        if (rows < B || rows % B || rows > CONTEXT) quit("a prompt is whole passes of 16 rows");
        x.resize((size_t) rows * H);
        in.read((char*) x.data(), x.size() * sizeof(float));
    }
    if (!in) quit("the prompt file is short");
#ifndef FORGE_LANES
    watch.start();
#endif
    const double from = seconds();
    Engine e(v[1], v[2], layers);
    std::printf("loaded %d layers in %.1f s\n", layers, seconds() - from);
    std::ofstream out(v[4], std::ios::binary);
    const bool replay = n > 7;
    std::ifstream given;
    if (replay) given.open(v[7], std::ios::binary);
#ifdef FORGE_LANES
    read(e, prompts, out, true, "processor");
    if (replay) read(e, {prompts[0]}, out, true, "processor, replay", &given);
#else
    const double secs = n > 6 ? std::atof(v[6]) : 0;
    warm(e, prompts[0]);
    if (secs < 0) read(e, prompts, out, false, "prompt");
    else read(e, {prompts[0]}, out, true, "traced");
    if (secs >= 0) {
        if (layers == LAYERS) read(e, prompts, out, false, "prompt");
        if (replay) read(e, {prompts[0]}, out, true, "replay", &given);
        if (secs > 0) {
            if (layers == LAYERS)
                race(e, prompts.back(), "last pass", secs, true);
            for (int at : {0, 32752}) phases(e, prompts.back(), at);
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
    const int code = forge::split::execute(n, v);
    std::fflush(stdout);
    std::_Exit(code);
}
