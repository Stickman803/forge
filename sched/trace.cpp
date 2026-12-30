#include <bit>
#include <iostream>
#include <sstream>

#include "scheduler.hpp"

using namespace forge::sched;

namespace {

std::istringstream in;
std::ostringstream out;

template <class T> T take() {
    T value{};
    if (!(in >> value)) throw std::runtime_error("a short line");
    return value;
}

template <class T> std::vector<T> list() {
    std::vector<T> values(take<size_t>());
    for (T& value : values) value = take<T>();
    return values;
}

std::string bytes() {
    const std::string hex = take<std::string>();
    std::string text;
    for (size_t i = 1; i + 1 < hex.size(); i += 2) text += char(std::stoi(hex.substr(i, 2), nullptr, 16));
    return text;
}

DraftProposal draft() {
    DraftProposal d;
    d.source = Source(take<int>());
    d.tokens = list<Token>();
    d.parents = list<int>();
    for (uint64_t bits : list<uint64_t>()) d.reach.push_back(std::bit_cast<double>(bits));
    return d;
}

template <class T> void say(const std::vector<T>& values) {
    out << ' ' << values.size();
    for (const T& value : values) out << ' ' << value;
}

void say(const std::string& text) {
    static constexpr char HEX[] = "0123456789abcdef";
    out << " x";
    for (const char c : text) out << HEX[(c >> 4) & 15] << HEX[c & 15];
}

void say(const DraftProposal& d) {
    out << ' ' << int(d.source);
    say(d.tokens);
    say(d.parents);
    std::vector<uint64_t> bits;
    for (double r : d.reach) bits.push_back(std::bit_cast<uint64_t>(r));
    say(bits);
}

void say(const std::vector<Ended>& ended) {
    out << "ended";
    for (const Ended& e : ended) out << ' ' << e.id << ' ' << e.branch << ' ' << int(e.reason) << ' ' << e.last;
}

void say(const Status& s) {
    out << " status " << s.id << ' ' << int(s.phase) << ' ' << s.slot << ' ' << s.prompt << ' ' << s.cached << ' ' << s.is_long << ' ' << s.read << ' ' << s.live << ' '
        << s.out << ' ' << s.turns << ' ' << s.parked_us << ' ' << s.ran_us << ' ' << s.queued_us << ' ' << s.first_us;
}

void say(const Work& w) {
    out << "work " << int(w.kind) << ' ' << w.ticket << ' ' << w.id << ' ' << w.slot << ' ' << w.start << ' ' << w.count << ' ' << w.open << ' ' << w.restore << ' '
        << w.save << ' ' << w.last << ' ' << w.copy << ' ' << w.rows;
    say(w.tokens);
    say(w.seeds);
    for (const Lane& l : w.lanes) {
        out << " lane " << l.id << ' ' << l.branch << ' ' << l.slot << ' ' << l.seat << ' ' << l.pos << ' ' << l.cell << ' ' << l.anchor << ' ' << l.rows << ' ' << l.room
            << ' ' << l.seed << ' ' << l.fold << ' ' << l.own << ' ' << l.stops->size();
        say(l.draft);
    }
}

Profile profile() {
    Profile p;
    StateSpec& s = p.state;
    for (int* field : {&s.ring, &s.window, &s.slack, &s.block, &s.fold, &s.every, &s.grid, &s.learned, &s.early, &s.near, &s.worth, &s.tail, &p.ctx, &p.slots, &p.chunk,
                       &p.reads_open, &p.lanes, &p.draft_lanes, &p.short_read, &p.burst, &p.cycles, &p.hold, &p.copy_match, &p.copy_least})
        *field = take<int>();
    p.mix = take<bool>();
    for (int64_t* field : {&p.read_us, &p.lane_us, &p.draft_us, &p.age_us}) *field = take<int64_t>();
    p.pass_us = list<int64_t>();
    return p;
}

std::vector<std::pair<Token, double>> offers(const Tokens& path) {
    int64_t h = 11;
    for (Token token : path) h = (h * 31 + token + 7) % 1000003;
    std::vector<std::pair<Token, double>> found;
    for (int k = 0; k < h % 4; ++k) found.emplace_back(Token((h / 4 + k) % 50), double(h % 97 + 1) / 98.0 / (k + 1));
    return found;
}

struct Machine {
    std::unique_ptr<Scheduler> scheduler;
    std::deque<Work> flying;
    std::vector<std::unique_ptr<CopyIndex>> indexes;
    std::unique_ptr<Bookmarks> marks;

    void run(const std::string& name) {
        if (name == "profile") {
            scheduler = std::make_unique<Scheduler>(profile());
            flying.clear();
            out << "ok";
        } else if (name == "preset") {
            const int which = take<int>();
            const Profile p = which == 0 ? glimmer() : which == 1 ? qwen4() : mistral();
            const StateSpec& s = p.state;
            out << p.name;
            for (int64_t v : {int64_t(s.ring), int64_t(s.window), int64_t(s.slack), int64_t(s.block), int64_t(s.fold), int64_t(s.tail), int64_t(p.ctx), int64_t(p.slots), int64_t(p.chunk),
                              int64_t(p.reads_open), int64_t(p.lanes), int64_t(p.draft_lanes), int64_t(p.short_read), int64_t(p.burst), int64_t(p.cycles), int64_t(p.hold), int64_t(p.copy_match),
                              int64_t(p.copy_least), int64_t(p.mix), p.read_us, p.lane_us, p.draft_us, p.age_us, int64_t(p.json_source)})
                out << ' ' << v;
            say(p.pass_us);
        } else if (name == "add") {
            Request r;
            const int64_t now = take<int64_t>();
            r.id = take<int64_t>();
            r.max_new = take<int>();
            r.branches = take<int>();
            r.seed = take<uint64_t>();
            r.background = take<bool>();
            r.chat = bytes();
            r.prompt = list<Token>();
            r.source = list<Token>();
            r.stops = list<Token>();
            try {
                scheduler->add(std::move(r), now);
                out << "ok";
            } catch (const std::invalid_argument&) {
                out << "refused";
            }
        } else if (name == "cancel") {
            const int64_t id = take<int64_t>();
            say(scheduler->cancel(id, take<int>()));
        } else if (name == "next") {
            Work work = scheduler->next(take<int64_t>());
            say(work);
            if (work.kind != Kind::IDLE) flying.push_back(std::move(work));
        } else if (name == "fill") {
            std::vector<DraftProposal> drafts(take<size_t>());
            for (DraftProposal& d : drafts) d = draft();
            out << "fill";
            for (const DraftProposal& d : scheduler->fill(flying.back(), drafts)) say(d);
        } else if (name == "done") {
            Done result;
            const int64_t now = take<int64_t>();
            result.ok = take<bool>();
            result.first = list<Token>();
            result.lanes.resize(take<size_t>());
            for (VerifyResult& r : result.lanes) {
                r.path = list<int>();
                r.out = list<Token>();
                r.rows = take<int>();
                r.ended = take<bool>();
            }
            const Work work = std::move(flying.front());
            flying.pop_front();
            say(scheduler->done(work, result, now));
        } else if (name == "status") {
            if (const auto s = scheduler->status(take<int64_t>())) say(*s);
        } else if (name == "statuses") {
            for (const Status& s : scheduler->statuses()) say(s);
        } else if (name == "verify") {
            const int pos = take<int>(), room = take<int>();
            const Tokens stops = list<Token>(), table = list<Token>();
            const DraftProposal d = draft();
            d.check();
            const VerifyResult r = verify(d, [&](int row, int) { return table[size_t(row)]; }, pos, room, stops);
            say(r.path);
            say(r.out);
            out << ' ' << r.rows << ' ' << r.ended;
            say(d.depths());
        } else if (name == "grow") {
            const int nodes = take<int>();
            say(DraftProposal::grow(offers, nodes, take<int>()));
        } else if (name == "uniform") {
            const uint64_t seed = take<uint64_t>(), position = take<uint64_t>();
            out << std::bit_cast<uint64_t>(uniform(seed, position, take<uint64_t>())) << ' ' << lane_seed(seed, int(position % 24));
        } else if (name == "texts") {
            for (const std::string& text : copy_source_texts(bytes())) say(text);
        } else if (name == "unnumbered") {
            if (const auto text = unnumbered(bytes())) say(*text);
        } else if (name == "json") {
            say(json_body(bytes()));
        } else if (name == "join") {
            const int cap = take<int>();
            std::vector<Tokens> parts(take<size_t>());
            for (Tokens& part : parts) part = list<Token>();
            say(join_source(parts, cap));
        } else if (name == "taken") {
            const int64_t reach = take<int64_t>();
            std::vector<std::vector<Item>> steps(take<size_t>());
            for (auto& step : steps) {
                step.resize(take<size_t>());
                for (Item& item : step) {
                    item.size = take<int64_t>();
                    item.key = bytes();
                    item.stub = take<int64_t>();
                }
            }
            for (const auto& [t, i] : taken_out(steps, reach)) out << ' ' << t << ' ' << i;
        } else if (name == "index") {
            const int base = take<int>();
            indexes.push_back(std::make_unique<CopyIndex>(Tokens{}, base < 0 ? nullptr : indexes[size_t(base)].get()));
            out << "ok";
        } else if (name == "extend") {
            CopyIndex& index = *indexes[take<size_t>()];
            const Tokens ids = list<Token>();
            index.extend(ids.begin(), ids.end());
            out << index.size();
        } else if (name == "cut") {
            CopyIndex& index = *indexes[take<size_t>()];
            index.cut(take<int>());
            out << index.size();
        } else if (name == "follow") {
            const CopyIndex& index = *indexes[take<size_t>()];
            const CopyIndex& tail = *indexes[take<size_t>()];
            const int cap = take<int>(), tries = take<int>();
            const Copied found = index.follow(tail.text, cap, tries, take<int>());
            out << found.matched;
            say(found.tokens);
        } else if (name == "source") {
            SourceIds ids(take<bool>(), 2);
            int calls = 0;
            const auto encode = [&](const std::string& text) {
                ++calls;
                return Tokens(text.begin(), text.end());
            };
            for (size_t k = take<size_t>(); k; --k) say(ids(encode, bytes()));
            out << ' ' << calls;
        } else {
            throw std::runtime_error("unknown command " + name);
        }
    }
};

}

int main() {
    std::ios::sync_with_stdio(false);
    Machine machine;
    std::string line;
    while (std::getline(std::cin, line)) {
        in = std::istringstream(line);
        out = std::ostringstream();
        try {
            machine.run(take<std::string>());
            if (machine.scheduler) machine.scheduler->audit();
        } catch (const std::exception& e) {
            out << " error: " << e.what();
        }
        std::cout << out.str() << '\n';
    }
}
