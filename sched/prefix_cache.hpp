#pragma once
#include <algorithm>
#include <compare>
#include <cstdint>
#include <list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace forge::sched {

using Token = int32_t;
using Tokens = std::vector<Token>;

inline constexpr int64_t REACH = 5200;
inline constexpr int64_t ANYWHERE = int64_t(1) << 62;

struct Open {
    int keep = 0, place = -1, shared = 0;
};

struct Mark {
    int pos = 0, place = 0;
    auto operator<=>(const Mark&) const = default;
};

struct Copied {
    int matched = 0;
    Tokens tokens{};
};

inline int common(const Tokens& a, const Tokens& b) {
    const auto n = std::ptrdiff_t(std::min(a.size(), b.size()));
    return int(std::mismatch(a.begin(), a.begin() + n, b.begin()).first - a.begin());
}

struct StateSpec {
    int ring = 0, window = 0, slack = 64, block = 32, fold = 0, every = 4096, grid = 56, learned = 3, early = 32, near = 64, worth = 512, tail = 0;

    void check() const {
        if (ring && ring < window + slack + block) throw std::invalid_argument("the ring must hold the window, the slack and one block");
        if (std::min({block, every, learned}) < 1 || std::min({window, slack, fold, tail}) < 0) throw std::invalid_argument("state sizes");
    }
    bool free() const { return !ring && !fold; }
    int64_t reach() const { return fold ? 0 : !ring ? ANYWHERE : ring - window - slack; }
    int places() const { return learned + 1 + grid; }
    int folded(int pos) const { return fold ? pos / fold * fold : 0; }
};

class Bookmarks {
  public:
    StateSpec spec;
    Tokens seq;
    std::vector<Mark> marks;
    std::vector<int> want;
    int top = 0, low = 0, turn = 0;

    explicit Bookmarks(const StateSpec& s = {}) : spec(s) { spec.check(); }

    int size() const { return int(seq.size()); }

    void forget() {
        seq.clear();
        marks.clear();
        want.clear();
        top = low = turn = 0;
    }

    bool reaches(int pos) const {
        if (pos == 0) return true;
        if (pos > size() || pos < spec.folded(size())) return false;
        return !spec.ring || std::max(0, pos - spec.window) >= std::max(low, top + spec.slack - spec.ring);
    }

    Open plan(const Tokens& ids) const {
        const int shared = std::min(common(seq, ids), int(ids.size()) - 1);
        if (reaches(shared)) return {shared, -1, shared};
        const Mark* best = nullptr;
        for (const Mark& m : marks)
            if (m.pos <= shared && (!best || m > *best)) best = &m;
        return best ? Open{best->pos, best->place, shared} : Open{0, -1, shared};
    }

    Open open(const Tokens& ids) {
        const Open p = plan(ids);
        std::erase_if(marks, [&](const Mark& m) { return m.pos > p.shared; });
        if (p.keep < p.shared && p.shared >= spec.worth) learn(p.shared - spec.early);
        if (p.keep == 0) {
            top = low = 0;
        } else if (p.place >= 0) {
            top = p.keep;
            low = std::max(0, p.keep - spec.window);
        }
        seq.resize(size_t(p.keep));
        return p;
    }

    void learn(int pos) {
        for (int w : want)
            if (std::abs(w - pos) <= spec.near) return;
        while (int(want.size()) >= spec.learned) want.erase(want.begin());
        want.push_back(pos);
    }

    void wrote(int pos, int rows) { top = std::max(top, pos + rows); }

    template <class It> void extend(It first, It last) { seq.insert(seq.end(), first, last); }

    std::optional<Mark> due(int end) const {
        if (spec.free()) return std::nullopt;
        const int at = size();
        std::optional<Mark> best;
        const auto offer = [&](Mark m) {
            for (const Mark& o : marks)
                if (std::abs(m.pos - o.pos) <= spec.near) return;
            if (!best || m.pos < best->pos || (m.pos == best->pos && m.place > best->place)) best = m;
        };
        for (int q : want)
            if (at < q && q <= end) offer({q, turn});
        int last = 0;
        for (const Mark& m : marks) last = std::max(last, m.pos);
        if (const int q = end - spec.tail; spec.tail && q > at && q - last >= spec.worth) offer({q, spec.learned});
        if (const int q = (at / spec.every + 1) * spec.every; q <= end && q / spec.every <= spec.grid) offer({q, spec.learned + q / spec.every});
        return best;
    }

    void mark(const Mark& m) {
        if (m.pos != size() || (spec.ring && std::max(0, m.pos - spec.window) < std::max(low, top - spec.ring)))
            throw std::logic_error("a bookmark must describe the state as it stands");
        std::erase_if(marks, [&](const Mark& o) { return o.place == m.place; });
        marks.push_back(m);
        if (m.place < spec.learned) turn = (turn + 1) % spec.learned;
    }

    int promise(const Tokens& text, const Tokens& ids) const {
        const int shared = std::min(common(text, ids), int(ids.size()) - 1);
        if (int64_t(text.size()) - shared <= spec.reach()) return shared;
        int best = std::min(shared / spec.every, spec.grid) * spec.every;
        for (const Mark& m : marks)
            if (m.pos <= shared) best = std::max(best, m.pos);
        return best;
    }
};

struct Item {
    int64_t size = 0;
    std::string key;
    int64_t stub = 0;
};

inline std::vector<std::pair<int, int>> taken_out(const std::vector<std::vector<Item>>& steps, int64_t reach = REACH) {
    struct Live {
        std::pair<int, int> spot;
        int64_t size, stub;
        std::string key;
    };
    std::vector<std::pair<int, int>> out;
    std::vector<Live> live;
    for (int t = 0; t < int(steps.size()); ++t) {
        const auto& step = steps[size_t(t)];
        int64_t back = 0;
        for (auto l = live.rbegin(); l != live.rend(); ++l) {
            if ((back += l->size) > reach) break;
            if (l->key.empty() || std::none_of(step.begin(), step.end(), [&](const Item& i) { return i.key == l->key; })) continue;
            out.push_back(l->spot);
            l->size = l->stub;
            l->key.clear();
        }
        for (int i = 0; i < int(step.size()); ++i) live.push_back({{t, i}, step[size_t(i)].size, step[size_t(i)].stub, step[size_t(i)].key});
    }
    std::sort(out.begin(), out.end());
    return out;
}

namespace text {

inline bool blank(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

inline std::optional<std::string_view> after_number(std::string_view line) {
    size_t i = 0;
    while (i < line.size() && blank(line[i])) ++i;
    const size_t digits = i;
    while (i < line.size() && line[i] >= '0' && line[i] <= '9') ++i;
    if (i == digits || i == line.size()) return std::nullopt;
    if (line[i] == '|' || line[i] == ':') return line.substr(i + (i + 1 < line.size() && line[i + 1] == ' ' ? 2 : 1));
    if (line[i] == '\t') return line.substr(i + 1);
    if (line.substr(i, 3) == "\xE2\x86\x92") return line.substr(i + 3);
    return std::nullopt;
}

inline std::string_view unwrapped(std::string_view body) {
    while (!body.empty() && body.front() == '\n') body.remove_prefix(1);
    while (!body.empty() && body.back() == '\n') body.remove_suffix(1);
    size_t head = 0;
    while (head < body.size() && blank(body[head])) ++head;
    if (body.substr(head, 7) == "<file>\n") body.remove_prefix(head + 7);
    std::string_view end = body;
    while (!end.empty() && blank(end.back())) end.remove_suffix(1);
    if (end.ends_with("</file>")) {
        end.remove_suffix(7);
        if (end.ends_with('\n')) end.remove_suffix(1);
        return end;
    }
    return body;
}

}

inline std::optional<std::string> unnumbered(std::string_view block) {
    const std::string_view body = text::unwrapped(block);
    std::string out;
    size_t lines = 0, hits = 0;
    for (size_t at = 0;; ++lines) {
        const size_t end = std::min(body.find('\n', at), body.size());
        const std::string_view line = body.substr(at, end - at);
        const auto rest = text::after_number(line);
        hits += rest.has_value();
        if (lines) out += '\n';
        out += rest.value_or(line);
        if (end == body.size()) break;
        at = end + 1;
    }
    if (2 * hits < lines + 1) return std::nullopt;
    return out;
}

inline std::vector<std::string> copy_source_texts(std::string_view prompt) {
    struct Wrap {
        std::string_view head, tail;
        bool open;
    };
    static constexpr Wrap WRAPS[] = {{"<tool_output", "</tool_output>", true}, {"<tool_response>", "</tool_response>", false},
                                     {"<tool_result>", "</tool_result>", false}, {"[TOOL_RESULTS]", "[/TOOL_RESULTS]", false}};
    std::vector<std::string> out;
    for (size_t at = prompt.find_first_of("<["); at != prompt.npos; at = prompt.find_first_of("<[", at)) {
        size_t next = at + 1;
        for (const Wrap& w : WRAPS) {
            if (prompt.substr(at, w.head.size()) != w.head) continue;
            size_t body = at + w.head.size();
            if (w.open && (body = prompt.find('>', body)) == prompt.npos) continue;
            body += w.open;
            const size_t end = prompt.find(w.tail, body);
            if (end == prompt.npos) continue;
            if (auto text = unnumbered(prompt.substr(body, end - body))) out.push_back(std::move(*text));
            next = end + w.tail.size();
            break;
        }
        at = next;
    }
    return out;
}

inline std::string json_body(std::string_view text) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() + text.size() / 8);
    for (const char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\f': out += "\\f"; break;
            case '\b': out += "\\b"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    out += "\\u00";
                    out += HEX[c >> 4];
                    out += HEX[c & 15];
                } else {
                    out += c;
                }
        }
    }
    return out;
}

class SourceIds {
  public:
    explicit SourceIds(bool with_json = false, size_t keep = 64) : json_(with_json), keep_(keep) {}

    template <class Encode> const Tokens& operator()(Encode&& encode, const std::string& text) {
        if (const auto hit = by_text_.find(text); hit != by_text_.end()) {
            order_.splice(order_.begin(), order_, hit->second);
            return order_.front().second;
        }
        Tokens ids = encode(text);
        if (json_) {
            const Tokens escaped = encode(json_body(text));
            if (!ids.empty()) ids.push_back(-1);
            ids.insert(ids.end(), escaped.begin(), escaped.end());
        }
        order_.emplace_front(text, std::move(ids));
        by_text_.emplace(order_.front().first, order_.begin());
        if (order_.size() > keep_) {
            by_text_.erase(order_.back().first);
            order_.pop_back();
        }
        return order_.front().second;
    }

  private:
    using Entry = std::pair<std::string, Tokens>;
    bool json_;
    size_t keep_;
    std::list<Entry> order_;
    std::unordered_map<std::string_view, std::list<Entry>::iterator> by_text_;
};

inline Tokens join_source(const std::vector<Tokens>& parts, int cap = 100'000) {
    std::vector<Tokens> kept;
    int room = cap;
    for (auto p = parts.rbegin(); p != parts.rend(); ++p) {
        Tokens part(p->begin(), p->begin() + std::min(std::ptrdiff_t(p->size()), std::ptrdiff_t(std::max(room, 0))));
        if (part.empty() || std::find(kept.begin(), kept.end(), part) != kept.end()) continue;
        room -= int(part.size()) + 1;
        kept.push_back(std::move(part));
    }
    Tokens ids;
    for (auto p = kept.rbegin(); p != kept.rend(); ++p) {
        if (!ids.empty()) ids.push_back(-1);
        ids.insert(ids.end(), p->begin(), p->end());
    }
    return ids;
}

class CopyIndex {
  public:
    static constexpr int GRAM = 4;
    Tokens text;

    explicit CopyIndex(const Tokens& ids = {}, const CopyIndex* base = nullptr) : base_(base) {
        if (base) text = base->text;
        start_ = size();
        before_.assign(1, -1);
        heads_.assign(256, -1);
        extend(ids.begin(), ids.end());
    }

    int size() const { return int(text.size()); }

    template <class It> void extend(It first, It last) {
        const int at = size();
        text.insert(text.end(), first, last);
        before_.resize(size_t(size() - start_ + 1), -1);
        if (before_.size() > heads_.size()) {
            size_t want = heads_.size();
            while (want < before_.size()) want *= 2;
            heads_.assign(want, -1);
            for (int end = std::max(start_ + 1, GRAM); end <= at; ++end) link(end);
        }
        for (int end = std::max(at + 1, GRAM); end <= size(); ++end) link(end);
    }

    void cut(int n) {
        if (n < start_) throw std::invalid_argument("a branch cannot cut the text it shares");
        for (int end = size(); end > std::max(n, GRAM - 1); --end)
            if (whole(end)) heads_[bucket(&text[size_t(end - GRAM)])] = before_[size_t(end - start_)];
        text.resize(size_t(std::min(n, size())));
        before_.resize(size_t(size() - start_ + 1));
    }

    Copied follow(const Tokens& tail, int cap, int tries = 32, int longest = 64) const {
        const int n = int(tail.size());
        const bool own = &tail == &text;
        if (n < GRAM || cap < 1) return {};
        const Token* key = &tail[size_t(n - GRAM)];
        int matched = 0, place = 0;
        for (const CopyIndex* index = this; index && tries > 0; index = index->base_) {
            for (int end = index->heads_[index->bucket(key)]; end >= 0 && tries > 0; end = index->before_[size_t(end - index->start_)]) {
                if (!std::equal(key, key + GRAM, &text[size_t(end - GRAM)]) || end >= size() || text[size_t(end)] < 0) continue;
                --tries;
                int k = GRAM;
                while (k < std::min({longest, end, n}) && text[size_t(end - 1 - k)] == tail[size_t(n - 1 - k)]) ++k;
                if (k > matched) {
                    matched = k;
                    place = end;
                }
            }
        }
        Copied found{matched, {}};
        while (matched && int(found.tokens.size()) < cap) {
            const int at = place + int(found.tokens.size());
            const Token token = at < size() ? text[size_t(at)] : own ? found.tokens[size_t(at - size())] : -1;
            if (token < 0) break;
            found.tokens.push_back(token);
        }
        return found;
    }

  private:
    const CopyIndex* base_;
    int start_ = 0;
    std::vector<int> heads_, before_;

    bool whole(int end) const {
        for (int i = end - GRAM; i < end; ++i)
            if (text[size_t(i)] < 0) return false;
        return true;
    }
    size_t bucket(const Token* gram) const {
        uint64_t h = 0;
        for (int i = 0; i < GRAM; ++i) h = (h ^ uint32_t(gram[i])) * 0x9E3779B97F4A7C15ull;
        return size_t(h >> 32) & (heads_.size() - 1);
    }
    void link(int end) {
        if (!whole(end)) return;
        int& head = heads_[bucket(&text[size_t(end - GRAM)])];
        before_[size_t(end - start_)] = head;
        head = end;
    }
};

}
