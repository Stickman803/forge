#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace forge::exec {

using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

constexpr int kMaxCards = 4;
constexpr int kMaxEdges = 4;
constexpr int kHandoffSlots = 2;
constexpr int kMaxRows = 24;
constexpr int kFreeFastCores = 2;
constexpr int kTries = 3;

struct PlanError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
inline void need(bool ok, const std::string& why) {
    if (!ok) throw PlanError(why);
}

class Json {
public:
    enum class Kind { null, boolean, number, string, array, object };

    static Json parse(std::string_view text) {
        Parser p{text};
        Json v = p.value(0);
        p.space();
        need(p.at == text.size(), "JSON: text after the end");
        return v;
    }
    Kind kind() const { return kind_; }
    const Json* find(std::string_view key) const {
        for (const auto& [k, v] : members_)
            if (k == key) return &v;
        return nullptr;
    }
    const Json& at(std::string_view key) const {
        const Json* v = find(key);
        need(v != nullptr, "missing key: " + std::string(key));
        return *v;
    }
    double number() const {
        need(kind_ == Kind::number, "JSON: a number was expected");
        return number_;
    }
    i64 integer() const {
        const double v = number();
        need(v >= -9.0e15 && v <= 9.0e15 && v == static_cast<double>(static_cast<i64>(v)), "JSON: a whole number was expected");
        return static_cast<i64>(v);
    }
    int small() const {
        const i64 v = integer();
        need(v >= -2147483647 && v <= 2147483647, "JSON: a number is out of range");
        return static_cast<int>(v);
    }
    bool boolean() const {
        need(kind_ == Kind::boolean, "JSON: true or false was expected");
        return number_ != 0;
    }
    const std::string& text() const {
        need(kind_ == Kind::string, "JSON: a string was expected");
        return text_;
    }
    const std::vector<Json>& list() const {
        need(kind_ == Kind::array, "JSON: a list was expected");
        return items_;
    }
    const std::vector<std::pair<std::string, Json>>& members() const {
        need(kind_ == Kind::object, "JSON: an object was expected");
        return members_;
    }
    std::vector<int> ints() const {
        std::vector<int> out;
        for (const Json& v : list()) out.push_back(v.small());
        return out;
    }

private:
    struct Parser {
        std::string_view s;
        size_t at = 0;

        void space() {
            while (at < s.size() && (s[at] == ' ' || s[at] == '\t' || s[at] == '\n' || s[at] == '\r')) ++at;
        }
        bool take(std::string_view word) {
            if (s.substr(at, word.size()) != word) return false;
            at += word.size();
            return true;
        }
        [[noreturn]] void fail(const char* what) const { throw PlanError("JSON: " + std::string(what) + " at byte " + std::to_string(at)); }
        char look() {
            space();
            if (at >= s.size()) fail("the text ends early");
            return s[at];
        }
        u32 hex4() {
            u32 v = 0;
            const char* b = s.data() + at;
            if (at + 4 > s.size() || std::from_chars(b, b + 4, v, 16).ptr != b + 4) fail("a bad \\u escape");
            at += 4;
            return v;
        }
        static void utf8(std::string& out, u32 c) {
            if (c < 0x80) {
                out += static_cast<char>(c);
            } else if (c < 0x800) {
                out += static_cast<char>(0xC0 | c >> 6);
                out += static_cast<char>(0x80 | (c & 63));
            } else if (c < 0x10000) {
                out += static_cast<char>(0xE0 | c >> 12);
                out += static_cast<char>(0x80 | (c >> 6 & 63));
                out += static_cast<char>(0x80 | (c & 63));
            } else {
                out += static_cast<char>(0xF0 | c >> 18);
                out += static_cast<char>(0x80 | (c >> 12 & 63));
                out += static_cast<char>(0x80 | (c >> 6 & 63));
                out += static_cast<char>(0x80 | (c & 63));
            }
        }
        std::string string() {
            std::string out;
            for (++at;; ++at) {
                if (at >= s.size()) fail("a string without an end");
                const char c = s[at];
                if (c == '"') {
                    ++at;
                    return out;
                }
                if (c != '\\') {
                    out += c;
                    continue;
                }
                if (++at >= s.size()) fail("a string without an end");
                switch (s[at]) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        ++at;
                        u32 v = hex4();
                        if (v >= 0xD800 && v < 0xDC00 && take("\\u")) v = 0x10000 + ((v - 0xD800) << 10) + (hex4() - 0xDC00);
                        utf8(out, v);
                        --at;
                        break;
                    }
                    case '"':
                    case '\\':
                    case '/': out += s[at]; break;
                    default: fail("an unknown escape");
                }
            }
        }
        Json value(int depth) {
            if (depth > 64) fail("nested too deep");
            Json v;
            const char c = look();
            if (c == '{') {
                v.kind_ = Kind::object;
                ++at;
                if (look() == '}') return ++at, v;
                for (;;) {
                    if (look() != '"') fail("a key was expected");
                    std::string key = string();
                    if (look() != ':') fail("a colon was expected");
                    ++at;
                    v.members_.emplace_back(std::move(key), value(depth + 1));
                    const char n = look();
                    ++at;
                    if (n == '}') return v;
                    if (n != ',') fail("a comma was expected");
                }
            }
            if (c == '[') {
                v.kind_ = Kind::array;
                ++at;
                if (look() == ']') return ++at, v;
                for (;;) {
                    v.items_.push_back(value(depth + 1));
                    const char n = look();
                    ++at;
                    if (n == ']') return v;
                    if (n != ',') fail("a comma was expected");
                }
            }
            if (c == '"') {
                v.kind_ = Kind::string;
                v.text_ = string();
                return v;
            }
            if (take("true") || take("false")) {
                v.kind_ = Kind::boolean;
                v.number_ = s[at - 2] == 'u' ? 1 : 0;
                return v;
            }
            if (take("null")) return v;
            v.kind_ = Kind::number;
            const auto r = std::from_chars(s.data() + at, s.data() + s.size(), v.number_);
            if (r.ec != std::errc{}) fail("a value was expected");
            at = static_cast<size_t>(r.ptr - s.data());
            return v;
        }
    };

    Kind kind_ = Kind::null;
    double number_ = 0;
    std::string text_;
    std::vector<Json> items_;
    std::vector<std::pair<std::string, Json>> members_;
};

struct Plan {
    enum class Read { split, stages, relay };
    struct Card {
        int bus = 0;
        std::string name;
        i64 budget = 0, used = 0;
    };
    struct Stage {
        int card = 0, first = 0, last = 0;
        double ms = 0;
    };
    struct Edge {
        int from = 0, to = 0;
        size_t bytes = 0;
        bool p2p = false;
    };

    std::string model;
    int layers = 0, hidden = 0, vocab = 0, context = 0;
    std::vector<int> layer_visit;
    std::vector<Card> cards;
    std::vector<int> writers;
    std::vector<int> classes;
    std::vector<std::pair<int, double>> write_ms;
    Read read = Read::split;
    int chunk = 0;
    std::vector<Stage> stages;
    std::vector<Edge> edges;
    std::vector<int> pool, quiet;

    int visits() const { return layer_visit.empty() ? layers : static_cast<int>(layer_visit.size()); }
    int width() const { return read == Read::split ? 2 : std::max<int>(2, static_cast<int>(stages.size())); }
    int class_for(int rows) const {
        need(rows > 0, "a pass needs a row");
        for (int c : classes)
            if (rows <= c) return c;
        throw PlanError(std::to_string(rows) + " rows are more than the largest row class, " + std::to_string(classes.back()));
    }
    double ms_for(int rows) const {
        for (const auto& [r, ms] : write_ms)
            if (rows <= r) return ms;
        return write_ms.empty() ? 0 : write_ms.back().second;
    }
    double slowest_stage_ms() const {
        double ms = 0;
        for (const Stage& s : stages) ms = std::max(ms, s.ms);
        return ms;
    }

    static Plan load(const std::filesystem::path& path) {
        std::ifstream f(path, std::ios::binary);
        need(f.good(), "cannot open the plan " + path.string());
        std::stringstream text;
        text << f.rdbuf();
        return parse(text.str());
    }
    static Plan parse(std::string_view text) {
        const Json j = Json::parse(text);
        need(j.at("format").text() == "forge-plan/1", "this is not a forge-plan/1 file");
        Plan p;
        const Json& m = j.at("model");
        p.model = m.at("name").text();
        p.layers = m.at("layers").small();
        if (const Json* visits = m.find("layer_visit")) {
            p.layer_visit = visits->ints();
            need(!p.layer_visit.empty(), "layer_visit must not be empty");
            for (int i : p.layer_visit) need(i >= 0 && i < p.layers, "invalid layer_visit index");
        }
        p.hidden = m.at("hidden").small();
        p.vocab = m.at("vocab").small();
        p.context = m.at("context").small();
        for (const Json& c : j.at("cards").list()) {
            Card k;
            k.bus = c.at("bus").small();
            if (const Json* n = c.find("name")) k.name = n->text();
            if (const Json* b = c.find("vram_budget")) k.budget = static_cast<i64>(b->number());
            if (const Json* u = c.find("vram_used")) k.used = static_cast<i64>(u->number());
            p.cards.push_back(std::move(k));
        }
        const Json& d = j.at("decode");
        p.writers = p.cards_on(d.at("cards"));
        p.classes = d.at("row_classes").ints();
        if (const Json* e = d.find("expected_ms"))
            for (const auto& [rows, ms] : e->members()) p.write_ms.emplace_back(std::stoi(rows), ms.number());
        std::sort(p.write_ms.begin(), p.write_ms.end());
        const Json& r = j.at("prefill");
        const std::string& mode = r.at("mode").text();
        need(mode == "split" || mode == "stages" || mode == "relay", "unknown prefill mode " + mode);
        p.read = mode == "split" ? Read::split : mode == "stages" ? Read::stages : Read::relay;
        p.chunk = r.at("chunk").small();
        if (const Json* s = r.find("stages"))
            for (const Json& v : s->list()) {
                Stage g;
                g.card = p.card_on(v.at("bus").small());
                const std::vector<int> span = v.at("layers").ints();
                need(span.size() == 2, "a stage's layers are [first, past the last]");
                g.first = span[0];
                g.last = span[1];
                if (const Json* ms = v.find("expected_ms")) g.ms = ms->number();
                p.stages.push_back(g);
            }
        if (p.read == Read::relay && p.stages.empty())
            for (int c : p.writers) p.stages.push_back({c, 0, p.visits(), 0});
        if (p.read == Read::split) p.stages.clear();
        p.lay_edges(r.find("edges"));
        if (const Json* c = j.find("cpu")) {
            if (const Json* t = c->find("threads")) p.pool = t->ints();
            if (const Json* q = c->find("free")) p.quiet = q->ints();
        }
        p.check();
        return p;
    }
    void check() const {
        need(layers > 0 && hidden > 0 && vocab > 0 && context > 0, "the model's sizes must be above zero");
        need(!cards.empty() && static_cast<int>(cards.size()) <= kMaxCards, "a plan names 1 to " + std::to_string(kMaxCards) + " cards");
        for (size_t i = 0; i < cards.size(); ++i) {
            for (size_t k = 0; k < i; ++k) need(cards[k].bus != cards[i].bus, "bus " + std::to_string(cards[i].bus) + " is named twice");
            need(cards[i].budget == 0 || cards[i].used <= cards[i].budget, "bus " + std::to_string(cards[i].bus) + " is planned over its memory");
        }
        need(!writers.empty() && !repeats(writers), "decode needs its cards, each once");
        need(!classes.empty() && classes.front() > 0 && classes.back() <= kMaxRows, "row classes run from 1 to " + std::to_string(kMaxRows));
        for (size_t i = 1; i < classes.size(); ++i) need(classes[i - 1] < classes[i], "row classes must rise");
        need(chunk > 0, "the prefill chunk must be above zero");
        if (read == Read::split) return;
        need(!stages.empty(), "this prefill mode needs stages");
        std::vector<int> on;
        for (const Stage& s : stages) on.push_back(s.card);
        need(!repeats(on), "a card may hold one stage only");
        int at = 0;
        for (const Stage& s : stages) {
            if (read == Read::relay) {
                need(s.first == 0 && s.last == visits(), "in a relay every card runs every visit");
                continue;
            }
            need(s.first == at && s.last > s.first, "stages must cover the layers in order, without a gap and none empty");
            at = s.last;
        }
        need(read == Read::relay || at == visits(), "the stages end at visit " + std::to_string(at) + " of " + std::to_string(visits()));
    }

private:
    int card_on(int bus) const {
        for (size_t i = 0; i < cards.size(); ++i)
            if (cards[i].bus == bus) return static_cast<int>(i);
        throw PlanError("bus " + std::to_string(bus) + " is not among the plan's cards");
    }
    std::vector<int> cards_on(const Json& buses) const {
        std::vector<int> out;
        for (int b : buses.ints()) out.push_back(card_on(b));
        return out;
    }
    static bool repeats(std::vector<int> v) {
        std::sort(v.begin(), v.end());
        return std::adjacent_find(v.begin(), v.end()) != v.end();
    }
    void lay_edges(const Json* given) {
        const int n = static_cast<int>(stages.size());
        const int count = n < 2 ? 0 : read == Read::relay ? n : n - 1;
        for (int e = 0; e < count; ++e) {
            Edge edge{stages[e].card, stages[(e + 1) % n].card, static_cast<size_t>(chunk) * static_cast<size_t>(hidden) * 4, false};
            if (given)
                for (const Json& g : given->list())
                    if (card_on(g.at("from").small()) == edge.from && card_on(g.at("to").small()) == edge.to) {
                        if (const Json* b = g.find("bytes")) edge.bytes = static_cast<size_t>(b->integer());
                        if (const Json* path = g.find("path")) edge.p2p = path->text() == "p2p";
                    }
            need(edge.bytes > 0, "an edge without bytes");
            edges.push_back(edge);
        }
    }
};

struct Core {
    std::vector<int> logical;
    int speed = 0;
};
inline std::vector<Core> this_cpu() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<char> raw(bytes);
    std::vector<Core> out;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(raw.data()), &bytes)) return out;
    for (DWORD at = 0; at < bytes;) {
        const auto* i = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(raw.data() + at);
        Core c;
        c.speed = i->Processor.EfficiencyClass;
        for (int b = 0; b < 64; ++b)
            if (i->Processor.GroupMask[0].Mask >> b & 1) c.logical.push_back(b);
        if (i->Processor.GroupMask[0].Group == 0) out.push_back(std::move(c));
        at += i->Size;
    }
    std::sort(out.begin(), out.end(), [](const Core& a, const Core& b) { return a.logical < b.logical; });
    return out;
}

struct CpuShare {
    std::vector<int> pool, quiet;
    u64 quiet_mask() const {
        u64 m = 0;
        for (int l : quiet) m |= 1ull << l;
        return m;
    }
};
inline CpuShare share_cpu(const std::vector<Core>& cores, std::vector<int> pool, std::vector<int> quiet) {
    int top = 0;
    for (const Core& c : cores) top = std::max(top, c.speed);
    std::vector<const Core*> fast;
    for (const Core& c : cores)
        if (c.speed == top) fast.push_back(&c);
    need(static_cast<int>(fast.size()) > kFreeFastCores, "this processor has too few fast cores to leave " + std::to_string(kFreeFastCores) + " alone");
    const auto has = [](const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); };
    if (quiet.empty())
        for (int i = 0; i < kFreeFastCores; ++i) quiet.insert(quiet.end(), fast[i]->logical.begin(), fast[i]->logical.end());
    int whole = 0;
    for (const Core* c : fast) whole += std::all_of(c->logical.begin(), c->logical.end(), [&](int l) { return has(quiet, l); });
    need(whole >= kFreeFastCores, "the plan must leave " + std::to_string(kFreeFastCores) + " whole fast cores to Windows");
    if (pool.empty()) {
        for (const Core* c : fast)
            if (std::none_of(c->logical.begin(), c->logical.end(), [&](int l) { return has(quiet, l); })) pool.push_back(c->logical.front());
    }
    need(!pool.empty(), "no processor is left for the pool");
    for (const Core* c : fast) {
        int on = 0;
        for (int l : c->logical) on += has(pool, l);
        need(on <= 1, "two pool threads on one core");
    }
    for (int l : pool) {
        need(!has(quiet, l), "pool thread on processor " + std::to_string(l) + ", which is left to Windows");
        need(std::any_of(fast.begin(), fast.end(), [&](const Core* c) { return has(c->logical, l); }), "processor " + std::to_string(l) + " is not on a fast core");
    }
    return {std::move(pool), std::move(quiet)};
}
inline bool keep_off(u64 quiet_mask) {
    DWORD_PTR mine = 0, all = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &mine, &all)) return false;
    const DWORD_PTR rest = mine & ~static_cast<DWORD_PTR>(quiet_mask);
    PROCESS_POWER_THROTTLING_STATE full{PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &full, sizeof full);
    return rest != 0 && SetProcessAffinityMask(GetCurrentProcess(), rest);
}
inline bool pin_here(int logical) { return SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << logical) != 0; }

inline i64 now_us() {
    static const i64 rate = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f.QuadPart;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart / rate * 1'000'000 + t.QuadPart % rate * 1'000'000 / rate;
}

inline int tdr_ms() {
    DWORD seconds = 2, bytes = sizeof seconds;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", L"TdrDelay", RRF_RT_REG_DWORD, nullptr, &seconds, &bytes) != ERROR_SUCCESS) seconds = 2;
    return static_cast<int>(std::clamp<DWORD>(seconds, 1, 60)) * 1000;
}

class Patience {
public:
    Patience(i64 limit_us, i64 now) : limit_(limit_us), last_(now) {}
    bool spent(i64 now) {
        used_ += std::min<i64>(now - last_, kLongestLook);
        last_ = now;
        return used_ > limit_;
    }
    void renew(i64 now) {
        used_ = 0;
        last_ = now;
    }

private:
    static constexpr i64 kLongestLook = 20'000;
    i64 limit_, last_, used_ = 0;
};

class StopWatch {
public:
    enum Why : int { working = 0, stop_file, turn_over, input_closed, asked };

    explicit StopWatch(std::function<void()> on_stop = {}, int every_ms = 100) : on_stop_(std::move(on_stop)), every_ms_(every_ms) {
        for (const wchar_t* name : {L"FORGE_STOP_FILE"})
            if (const wchar_t* path = _wgetenv(name); path && *path) files_.emplace_back(path);
        if (const wchar_t* until = _wgetenv(L"FORGE_UNTIL_TS"); until && *until) until_ = std::wcstoll(until, nullptr, 10);
        look();
        thread_ = std::thread([this] { watch(); });
    }
    ~StopWatch() {
        {
            std::lock_guard hold(lock_);
            quit_ = true;
        }
        bell_.notify_all();
        thread_.join();
    }
    StopWatch(const StopWatch&) = delete;
    StopWatch& operator=(const StopWatch&) = delete;

    bool stopping() const noexcept { return why_.load(std::memory_order_acquire) != working; }
    Why why() const noexcept { return static_cast<Why>(why_.load(std::memory_order_acquire)); }
    void ask(Why why) {
        int none = working;
        if (why_.compare_exchange_strong(none, why) && on_stop_) on_stop_();
    }

private:
    static constexpr i64 kLeaveBeforeTurnEnd_s = 5;
    void look() {
        std::error_code e;
        for (const auto& f : files_)
            if (std::filesystem::exists(f, e)) ask(stop_file);
        if (until_ && static_cast<i64>(std::time(nullptr)) >= until_ - kLeaveBeforeTurnEnd_s) ask(turn_over);
    }
    void watch() {
        std::unique_lock hold(lock_);
        while (!quit_ && !stopping()) {
            bell_.wait_for(hold, std::chrono::milliseconds(every_ms_));
            hold.unlock();
            look();
            hold.lock();
        }
    }
    std::vector<std::filesystem::path> files_;
    i64 until_ = 0;
    std::atomic<int> why_{working};
    std::function<void()> on_stop_;
    int every_ms_;
    std::mutex lock_;
    std::condition_variable bell_;
    bool quit_ = false;
    std::thread thread_;
};

inline bool reached(u32 have, u32 want) { return static_cast<int32_t>(have - want) >= 0; }

struct alignas(64) Word {
    std::atomic<u32> v{0};
    u32 pad[15]{};
};
struct alignas(64) Gate {
    std::atomic<u32> go{0}, skip{0}, dead{0}, why{0};
    u32 pad[12]{};
};
struct alignas(64) Span {
    std::atomic<u64> began{0}, ended{0}, waited{0};
    u64 pad[5]{};
};
constexpr u32 kSpans = 8;
struct Board {
    Gate gate;
    Word done[kMaxCards];
    Word taken[kMaxEdges];
    Word bell, lane;
    Span span[kMaxCards][kSpans];
};
static_assert(sizeof(Word) == 64 && sizeof(Gate) == 64 && sizeof(Span) == 64 && offsetof(Gate, dead) == 8);

enum Why : u32 { kNoWhy = 0, kInputNeverCame = 1, kGateNeverOpened = 2, kPeerNeverCame = 3, kProcessorLate = 4, kOutOfOrder = 5, kHostGaveUp = 6 };
inline const char* why_text(u32 why) {
    switch (why) {
        case kInputNeverCame: return "a stage's input never came";
        case kGateNeverOpened: return "a queued pass was never let go";
        case kPeerNeverCame: return "the other card never answered";
        case kProcessorLate: return "the processor's experts never came";
        case kOutOfOrder: return "work ran out of order";
        case kHostGaveUp: return "nothing moved for too long";
        default: return "a card gave up";
    }
}

struct Hop {
    int edge = -1, slot = 0;
    u32 tag = 0;
    explicit operator bool() const { return edge >= 0; }
};
template <class Work> struct ReadJob {
    const Work* work = nullptr;
    u32 round = 0, seq = 0;
    int first = 0, last = 0, handoffs = 1;
    Hop in, out;
    bool lands = false;
    int wait_ms = 0;
};
struct StepJob {
    u32 round = 0, bell = 0;
    int rows = 0;
    int wait_ms = 0;
};

template <class B>
concept CardSet = requires(B& b, int card, int slots, const Plan::Edge& edge, const ReadJob<typename B::Work>& read, const StepJob& step) {
    { b.count() } -> std::convertible_to<int>;
    { b.board() } -> std::same_as<Board&>;
    { b.wire(card, edge, slots) } -> std::same_as<bool>;
    { b.queue(card, read) } -> std::same_as<bool>;
    { b.queue(card, step) } -> std::same_as<bool>;
    { b.flush(card) } -> std::same_as<bool>;
    { b.drained(card) } -> std::same_as<bool>;
    { b.now_us() } -> std::same_as<i64>;
    { b.ticks_per_us() } -> std::convertible_to<double>;
    { b.bells() } -> std::convertible_to<int>;
    b.pause();
    requires requires(const typename B::Work& w) {
        { w.slot } -> std::convertible_to<int>;
        { w.open } -> std::convertible_to<bool>;
    };
};

template <CardSet B> class Crew {
public:
    Crew(B& cards, const Plan& plan) : cards_(cards), plan_(plan), board_(cards.board()), tdr_ms_(tdr_ms()), busy_us_(static_cast<size_t>(cards.count())) {
        need(cards.count() == static_cast<int>(plan.cards.size()), "the plan and the cards at hand differ in number");
        const int handoffs = plan.read == Plan::Read::relay ? plan.visits() : 1;
        for (size_t e = 0; e < plan.edges.size(); ++e) direct_.push_back(cards.wire(static_cast<int>(e), plan.edges[e], kHandoffSlots * handoffs));
    }
    B& cards() { return cards_; }
    const Plan& plan() const { return plan_; }
    Board& board() { return board_; }
    bool direct(int edge) const { return direct_[static_cast<size_t>(edge)]; }
    u32 round() const { return round_; }
    u32 next_round() { return ++round_; }
    u32 bells(int count) {
        const u32 first = bell_;
        bell_ += static_cast<u32>(count);
        return first;
    }
    int wait_ms(double expected_ms) const { return static_cast<int>(std::min(0.6 * tdr_ms_, std::max(1500.0, 3 * expected_ms + 500))); }
    bool dead() const { return broken_ || board_.gate.dead.load(std::memory_order_acquire) != 0; }
    bool wedged() const { return wedged_; }
    std::string why() const { return broken_ ? "a card refused work" : why_text(board_.gate.why.load(std::memory_order_acquire)); }

    template <class Job> void queue(int card, const Job& job) {
        if (!cards_.queue(card, job) || !cards_.flush(card)) broken_ = true;
    }
    bool done(int card, u32 round) const { return reached(board_.done[card].v.load(std::memory_order_acquire), round); }
    u32 done_since(int card, u32 base) const { return static_cast<u32>(std::max<int32_t>(0, static_cast<int32_t>(board_.done[card].v.load(std::memory_order_acquire) - base))); }
    u32 taken_since(int edge, u32 base) const { return static_cast<u32>(std::max<int32_t>(0, static_cast<int32_t>(board_.taken[edge].v.load(std::memory_order_acquire) - base))); }
    void account(int card, u32 round) {
        const Span& s = board_.span[card][round % kSpans];
        const double ticks = static_cast<double>(s.ended.load(std::memory_order_relaxed) - s.began.load(std::memory_order_relaxed)) - static_cast<double>(s.waited.load(std::memory_order_relaxed));
        busy_us_[static_cast<size_t>(card)] += std::max(0.0, ticks) / cards_.ticks_per_us();
    }
    const std::vector<double>& busy_us() const { return busy_us_; }

    void give_up(u32 why) {
        u32 none = kNoWhy;
        board_.gate.why.compare_exchange_strong(none, why);
        board_.gate.dead.store(1, std::memory_order_seq_cst);
    }
    bool settle(i64 limit_us = 5'000'000) {
        give_up(kHostGaveUp);
        Patience p(limit_us, cards_.now_us());
        for (int c = 0; c < cards_.count(); ++c)
            while (!cards_.drained(c)) {
                cards_.pause();
                wedged_ = p.spent(cards_.now_us());
                if (wedged_) return false;
            }
        while (board_.lane.v.load(std::memory_order_acquire) != board_.bell.v.load(std::memory_order_acquire)) {
            cards_.pause();
            wedged_ = p.spent(cards_.now_us());
            if (wedged_) return false;
        }
        board_.lane.v.store(bell_, std::memory_order_seq_cst);
        board_.bell.v.store(bell_, std::memory_order_seq_cst);
        for (Word& w : board_.done) w.v.store(round_, std::memory_order_relaxed);
        for (Word& w : board_.taken) w.v.store(round_, std::memory_order_relaxed);
        board_.gate.go.store(round_, std::memory_order_relaxed);
        board_.gate.skip.store(round_, std::memory_order_relaxed);
        board_.gate.why.store(kNoWhy, std::memory_order_relaxed);
        board_.gate.dead.store(0, std::memory_order_seq_cst);
        return !broken_;
    }

private:
    B& cards_;
    const Plan& plan_;
    Board& board_;
    int tdr_ms_;
    std::vector<double> busy_us_;
    std::vector<bool> direct_;
    u32 round_ = 0, bell_ = 0;
    bool broken_ = false, wedged_ = false;
};

template <CardSet B> class Reader {
public:
    using Work = typename B::Work;
    enum class Event { none, landed, failed };

    explicit Reader(Crew<B>& crew) : crew_(crew), plan_(crew.plan()), width_(static_cast<u32>(plan_.width())), wait_ms_(crew.wait_ms(plan_.slowest_stage_ms())), patience_(2000LL * wait_ms_, 0) {
        if (plan_.read == Plan::Read::split) parts_.assign(plan_.writers.rbegin(), plan_.writers.rend());
        else
            for (const Plan::Stage& s : plan_.stages) parts_.push_back(s.card);
    }
    int width() const { return static_cast<int>(width_); }
    int open() const { return static_cast<int>(tail_ - head_); }
    bool takes(const Work& w) const { return tail_ - head_ < width_ && (plan_.read != Plan::Read::relay || head_ == tail_ || at(tail_ - 1).work->slot == w.slot); }
    const Work& landed() const { return *landed_; }

    void feed(const Work& w) {
        if (head_ == tail_) {
            head_ = tail_ = 0;
            base_ = crew_.round();
            const auto home = std::find_if(home_.begin(), home_.end(), [&](const auto& h) { return h.first == w.slot; });
            owner_ = w.open || home == home_.end() ? 0 : home->second;
        }
        at(tail_) = {&w, crew_.next_round(), 0};
        ++tail_;
        patience_.renew(crew_.cards().now_us());
        push();
    }
    Event poll() {
        if (head_ == tail_) return Event::none;
        const i64 now = crew_.cards().now_us();
        const Chunk& c = at(head_);
        if (complete(c, head_)) {
            landed_ = c.work;
            if (plan_.read == Plan::Read::relay) remember(c.work->slot, owner(head_));
            for (size_t p = 0; p < jobs(); ++p) crew_.account(card_of(head_, p), c.round);
            ++head_;
            patience_.renew(now);
            return Event::landed;
        }
        if (crew_.dead()) return Event::failed;
        if (push() || moved()) patience_.renew(now);
        if (!patience_.spent(now)) return Event::none;
        crew_.give_up(kHostGaveUp);
        return Event::failed;
    }
    void forget() { head_ = tail_ = 0; }

private:
    struct Chunk {
        const Work* work = nullptr;
        u32 round = 0;
        size_t sent = 0;
    };
    Chunk& at(u32 c) { return ring_[c % ring_.size()]; }
    const Chunk& at(u32 c) const { return ring_[c % ring_.size()]; }
    size_t jobs() const { return plan_.read == Plan::Read::relay ? 1 : parts_.size(); }
    size_t owner(u32 c) const { return (owner_ + c) % parts_.size(); }
    int card_of(u32 c, size_t p) const { return parts_[plan_.read == Plan::Read::relay ? owner(c) : p]; }
    void remember(int slot, size_t owner) {
        for (auto& h : home_)
            if (h.first == slot) {
                h.second = owner;
                return;
            }
        home_.emplace_back(slot, owner);
    }
    bool complete(const Chunk& c, u32 index) const {
        if (c.sent < jobs()) return false;
        for (size_t p = 0; p < jobs(); ++p)
            if (!crew_.done(card_of(index, p), c.round)) return false;
        return true;
    }
    bool started(size_t stage, u32 c) const {
        if (crew_.done_since(parts_[stage], base_) < c) return false;
        return stage == 0 || crew_.taken_since(static_cast<int>(stage) - 1, base_) > c;
    }
    bool ready(size_t p, u32 c) const {
        if (plan_.read != Plan::Read::stages) return true;
        if (p > 0 && !started(p - 1, c)) return false;
        return p + 1 == parts_.size() || c < kHandoffSlots || crew_.taken_since(static_cast<int>(p), base_) > c - kHandoffSlots;
    }
    ReadJob<Work> job(u32 c, size_t p) const {
        ReadJob<Work> j;
        const Chunk& k = at(c);
        j.work = k.work;
        j.round = k.round;
        j.seq = c;
        j.last = plan_.visits();
        j.wait_ms = wait_ms_;
        j.lands = p + 1 == jobs();
        if (plan_.read == Plan::Read::stages) {
            j.first = plan_.stages[p].first;
            j.last = plan_.stages[p].last;
            const int slot = static_cast<int>(c % kHandoffSlots);
            if (p > 0) j.in = {static_cast<int>(p) - 1, slot, k.round};
            if (p + 1 < parts_.size()) j.out = {static_cast<int>(p), slot, k.round};
        } else if (plan_.read == Plan::Read::relay && parts_.size() > 1) {
            const auto hop = [&](u32 from) { return Hop{static_cast<int>(owner(from)), static_cast<int>(from / parts_.size() % kHandoffSlots) * plan_.visits(), at(from).round}; };
            j.handoffs = plan_.visits();
            if (c > 0) j.in = hop(c - 1);
            j.out = hop(c);
        }
        return j;
    }
    bool push() {
        bool any = false;
        for (u32 c = head_; c != tail_; ++c) {
            Chunk& k = at(c);
            while (k.sent < jobs() && (c == head_ || plan_.read == Plan::Read::relay || at(c - 1).sent > k.sent) && ready(k.sent, c)) {
                crew_.queue(card_of(c, k.sent), job(c, k.sent));
                ++k.sent;
                any = true;
            }
        }
        return any;
    }
    bool moved() {
        u32 sum = 0;
        for (const int c : parts_) sum += crew_.board().done[c].v.load(std::memory_order_relaxed);
        for (size_t e = 0; e < plan_.edges.size(); ++e) sum += crew_.board().taken[e].v.load(std::memory_order_relaxed);
        return std::exchange(seen_, sum) != sum;
    }

    Crew<B>& crew_;
    const Plan& plan_;
    u32 width_;
    int wait_ms_;
    std::vector<int> parts_;
    std::array<Chunk, kMaxCards + 1> ring_{};
    const Work* landed_ = nullptr;
    u32 head_ = 0, tail_ = 0, base_ = 0, seen_ = 0;
    size_t owner_ = 0;
    std::vector<std::pair<int, size_t>> home_;
    Patience patience_;
};

template <CardSet B> class Stepper {
public:
    explicit Stepper(Crew<B>& crew) : crew_(crew), plan_(crew.plan()) {}

    template <class Fill> bool run(int rows, bool more, Fill&& fill) {
        const int size = plan_.class_for(rows);
        if (queued_ && queued_size_ != size) drop();
        if (!queued_) queue(size);
        const u32 round = std::exchange(queued_, 0);
        fill(round);
        crew_.board().gate.go.store(round, std::memory_order_seq_cst);
        if (more) queue(size);
        return wait(round, plan_.ms_for(size));
    }
    void drop() {
        if (!queued_) return;
        crew_.board().gate.skip.store(std::exchange(queued_, 0), std::memory_order_seq_cst);
    }
    void forget() { queued_ = 0; }
    bool waiting() const { return queued_ != 0; }

private:
    void queue(int size) {
        StepJob j;
        j.round = crew_.next_round();
        j.bell = crew_.bells(crew_.cards().bells());
        j.rows = size;
        j.wait_ms = kGate_ms;
        for (size_t i = plan_.writers.size(); i-- > 0;) crew_.queue(plan_.writers[i], j);
        queued_ = j.round;
        queued_size_ = size;
    }
    bool wait(u32 round, double expected_ms) {
        B& cards = crew_.cards();
        Patience p(static_cast<i64>(1000 * (2.0 * kGate_ms + 20 * expected_ms)), cards.now_us());
        for (;;) {
            if (crew_.dead()) return false;
            bool all = true;
            for (const int c : plan_.writers) all = all && crew_.done(c, round);
            if (all) break;
            cards.pause();
            if (p.spent(cards.now_us())) {
                crew_.give_up(kHostGaveUp);
                return false;
            }
        }
        for (const int c : plan_.writers) crew_.account(c, round);
        return true;
    }
    static constexpr int kGate_ms = 1000;

    Crew<B>& crew_;
    const Plan& plan_;
    u32 queued_ = 0;
    int queued_size_ = 0;
};

class ColdPool {
public:
    using Job = void (*)(void* what, int item, int worker);

    explicit ColdPool(std::vector<int> processors, i64 spin_us = 30'000) : processors_(std::move(processors)), spin_us_(spin_us) {
        for (size_t i = 1; i < processors_.size(); ++i) threads_.emplace_back([this, i] { serve(static_cast<int>(i)); });
    }
    ~ColdPool() {
        quit_.store(true, std::memory_order_seq_cst);
        claim_.fetch_add(1ull << 32, std::memory_order_seq_cst);
        claim_.notify_all();
        for (std::thread& t : threads_) t.join();
    }
    ColdPool(const ColdPool&) = delete;
    ColdPool& operator=(const ColdPool&) = delete;

    int workers() const { return static_cast<int>(processors_.size()); }
    int home() const { return processors_.front(); }
    bool run(int items, Job job, void* what, i64 limit_us) {
        if (items <= 0) return true;
        need(items <= 0xFFFF, "too many cold experts for one layer");
        job_ = job;
        what_ = what;
        left_.v.store(static_cast<u32>(items), std::memory_order_relaxed);
        const u64 turn = (claim_.load(std::memory_order_relaxed) >> 32) + 1;
        claim_.store(turn << 32 | static_cast<u64>(items) << 16, std::memory_order_seq_cst);
        if (asleep_.v.load(std::memory_order_seq_cst)) claim_.notify_all();
        help(0);
        Patience p(limit_us, now_us());
        while (left_.v.load(std::memory_order_acquire)) {
            _mm_pause();
            if (p.spent(now_us())) return false;
        }
        return true;
    }

private:
    static bool empty(u64 claim) { return (claim & 0xFFFF) >= (claim >> 16 & 0xFFFF); }
    void help(int worker) {
        u64 seen = claim_.load(std::memory_order_acquire);
        while (!empty(seen)) {
            if (!claim_.compare_exchange_weak(seen, seen + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
            job_(what_, static_cast<int>(seen & 0xFFFF), worker);
            left_.v.fetch_sub(1, std::memory_order_acq_rel);
            seen = claim_.load(std::memory_order_acquire);
        }
    }
    void serve(int worker) {
        pin_here(processors_[static_cast<size_t>(worker)]);
        i64 since = now_us();
        while (!quit_.load(std::memory_order_acquire)) {
            const u64 seen = claim_.load(std::memory_order_acquire);
            if (!empty(seen)) {
                help(worker);
                since = now_us();
            } else if (now_us() - since < spin_us_) {
                _mm_pause();
            } else {
                asleep_.v.fetch_add(1, std::memory_order_seq_cst);
                if (!quit_.load(std::memory_order_seq_cst)) claim_.wait(seen, std::memory_order_seq_cst);
                asleep_.v.fetch_sub(1, std::memory_order_seq_cst);
                since = now_us();
            }
        }
    }

    std::vector<int> processors_;
    i64 spin_us_;
    alignas(64) std::atomic<u64> claim_{0};
    Word left_, asleep_;
    alignas(64) Job job_ = nullptr;
    void* what_ = nullptr;
    std::atomic<bool> quit_{false};
    std::vector<std::thread> threads_;
};

template <class M>
concept ColdWork = requires(M& m, u32 bell, int item, int worker) {
    { m.cold_items(bell) } -> std::convertible_to<int>;
    m.cold_item(bell, item, worker);
    m.cold_done(bell);
};

template <ColdWork M> class ColdLane {
public:
    ColdLane(M& model, Board& board, const std::vector<int>& processors, i64 limit_us = 500'000, i64 spin_us = 30'000)
        : model_(model), board_(board), pool_(processors, spin_us), limit_us_(limit_us), spin_us_(spin_us), thread_([this] { serve(); }) {}
    ~ColdLane() {
        quit_.store(true, std::memory_order_seq_cst);
        wake();
        thread_.join();
    }
    ColdLane(const ColdLane&) = delete;
    ColdLane& operator=(const ColdLane&) = delete;

    void wake() {
        steps_.v.fetch_add(1, std::memory_order_seq_cst);
        steps_.v.notify_all();
    }
    bool broken() const { return broken_.load(std::memory_order_acquire); }

private:
    void answer(u32 bell) {
        struct Call {
            M& model;
            u32 bell;
        } call{model_, bell};
        const int items = model_.cold_items(bell);
        if (!pool_.run(items, [](void* c, int item, int worker) { static_cast<Call*>(c)->model.cold_item(static_cast<Call*>(c)->bell, item, worker); }, &call, limit_us_)) {
            broken_.store(true, std::memory_order_release);
            u32 none = kNoWhy;
            board_.gate.why.compare_exchange_strong(none, kProcessorLate);
            board_.gate.dead.store(1, std::memory_order_seq_cst);
            Sleep(INFINITE);
        }
        model_.cold_done(bell);
        _mm_sfence();
        board_.lane.v.store(bell, std::memory_order_seq_cst);
    }
    void serve() {
        pin_here(pool_.home());
        i64 since = now_us();
        while (!quit_.load(std::memory_order_acquire)) {
            const u32 steps = steps_.v.load(std::memory_order_seq_cst);
            const u32 bell = board_.bell.v.load(std::memory_order_seq_cst);
            const u32 lane = board_.lane.v.load(std::memory_order_seq_cst);
            if (bell != lane && reached(bell, lane)) {
                answer(bell);
                since = now_us();
            } else if (now_us() - since < spin_us_) {
                _mm_pause();
            } else {
                if (!quit_.load(std::memory_order_seq_cst)) steps_.v.wait(steps, std::memory_order_seq_cst);
                since = now_us();
            }
        }
    }

    M& model_;
    Board& board_;
    ColdPool pool_;
    i64 limit_us_, spin_us_;
    Word steps_;
    std::atomic<bool> quit_{false}, broken_{false};
    std::thread thread_;
};

}
