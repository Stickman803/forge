#pragma once
#include <deque>
#include <memory>
#include <queue>
#include <span>
#include <tuple>

#include "noise.hpp"
#include "prefix_cache.hpp"

namespace forge::sched {

enum class Kind { IDLE, READ, FORK, WRITE };
enum class Phase { queued, reading, writing, ended };
enum class Reason { stop, length, cancelled, failed };
enum class Source { plain, copy, model };

inline constexpr int BRANCHES = 24;
inline constexpr std::pair<int, double> COPY_CHANCE[] = {{32, 0.996}, {16, 0.963}, {8, 0.911}, {6, 0.78}, {5, 0.62}, {0, 0.51}};

struct Ended {
    int64_t id = 0;
    int branch = 0;
    Reason reason = Reason::stop;
    bool last = false;
};

struct Status {
    int64_t id = 0;
    Phase phase = Phase::queued;
    int slot = -1, prompt = 0, cached = 0;
    bool is_long = false;
    int read = 0, live = 0;
    int64_t out = 0;
    int turns = 0;
    int64_t parked_us = 0, ran_us = 0, queued_us = -1, first_us = -1;
};

struct VerifyResult {
    std::vector<int> path{};
    Tokens out{};
    int rows = 1;
    bool ended = false;
};

inline double uniform(uint64_t seed, uint64_t position, uint64_t stream = 0) {
    uint64_t z = seed * 0x9E3779B97F4A7C15ull + position * 0xBF58476D1CE4E5B9ull + stream * 0x94D049BB133111EBull + 0x2545F4914F6CDD1Dull;
    z ^= z >> 30;
    z *= 0xBF58476D1CE4E5B9ull;
    z ^= z >> 27;
    z *= 0x94D049BB133111EBull;
    z ^= z >> 31;
    z ^= z >> 29;
    z *= 0x9E3779B97F4A7C15ull;
    z ^= z >> 32;
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

inline uint64_t lane_seed(uint64_t seed, int branch) {
    if (!branch) return seed;
    uint64_t z = seed + uint64_t(branch) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct DraftProposal {
    Tokens tokens{};
    std::vector<int> parents{};
    std::vector<double> reach{};
    Source source = Source::plain;

    int rows() const { return 1 + int(tokens.size()); }

    static DraftProposal chain(Tokens ids, std::span<const double> chances, Source source = Source::model) {
        DraftProposal d{std::move(ids), {}, {}, source};
        double up = 1.0;
        for (int i = 0; i < int(d.tokens.size()); ++i) {
            d.parents.push_back(i);
            d.reach.push_back(up *= chances[size_t(i)]);
        }
        return d;
    }

    static DraftProposal copied(const Copied& found) {
        std::vector<double> chances;
        for (int i = 0; i < int(found.tokens.size()); ++i)
            for (const auto& [least, chance] : COPY_CHANCE)
                if (found.matched + i >= least) {
                    chances.push_back(chance);
                    break;
                }
        return chain(found.tokens, chances, Source::copy);
    }

    template <class Expand> static DraftProposal grow(Expand&& expand, int nodes, int depth, Source source = Source::model) {
        using Offers = std::vector<std::pair<Token, double>>;
        struct Spot {
            double reach;
            int row, rank;
            Token token;
            bool operator<(const Spot& o) const { return reach != o.reach ? reach < o.reach : std::tie(row, rank, token) > std::tie(o.row, o.rank, o.token); }
        };
        DraftProposal d{{}, {}, {}, source};
        std::vector<Tokens> paths{{}};
        std::vector<Offers> offers{expand(paths[0])};
        std::priority_queue<Spot> heap;
        const auto offer = [&](int row, int rank) {
            if (int(paths[size_t(row)].size()) >= depth || rank >= int(offers[size_t(row)].size())) return;
            const auto& [token, chance] = offers[size_t(row)][size_t(rank)];
            heap.push({(row ? d.reach[size_t(row - 1)] : 1.0) * chance, row, rank, token});
        };
        offer(0, 0);
        while (!heap.empty() && int(d.tokens.size()) < nodes) {
            const Spot s = heap.top();
            heap.pop();
            d.tokens.push_back(s.token);
            d.parents.push_back(s.row);
            d.reach.push_back(s.reach);
            paths.push_back(paths[size_t(s.row)]);
            paths.back().push_back(s.token);
            offers.push_back(int(paths.back().size()) < depth && int(d.tokens.size()) < nodes ? expand(paths.back()) : Offers{});
            offer(s.row, s.rank + 1);
            offer(int(d.tokens.size()), 0);
        }
        return d;
    }

    std::vector<int> depths() const {
        std::vector<int> deep{0};
        for (int parent : parents) deep.push_back(deep[size_t(parent)] + 1);
        return deep;
    }

    const DraftProposal& check() const {
        if (tokens.size() != parents.size() || tokens.size() != reach.size()) throw std::invalid_argument("a draft needs a parent and a chance for every token");
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (parents[i] < 0 || parents[i] > int(i)) throw std::invalid_argument("a draft row must come after its parent");
            if (!(reach[i] >= 0.0 && reach[i] <= (parents[i] ? reach[size_t(parents[i] - 1)] : 1.0)))
                throw std::invalid_argument("a draft row cannot be likelier than its parent");
            for (size_t j = 0; j < i; ++j)
                if (parents[j] == parents[i] && tokens[j] == tokens[i]) throw std::invalid_argument("a draft holds the same continuation twice");
        }
        return *this;
    }

    DraftProposal pick(std::vector<int> nodes) const {
        if (nodes.size() == tokens.size()) return *this;
        std::sort(nodes.begin(), nodes.end());
        std::vector<int> row(tokens.size() + 1, 0);
        DraftProposal d{{}, {}, {}, source};
        for (int node : nodes) {
            d.tokens.push_back(tokens[size_t(node)]);
            d.parents.push_back(row[size_t(parents[size_t(node)])]);
            d.reach.push_back(reach[size_t(node)]);
            row[size_t(node + 1)] = int(d.tokens.size());
        }
        return d;
    }

    DraftProposal joined(const DraftProposal& other, int cap) const {
        if (other.tokens.empty()) return *this;
        if (tokens.empty()) return other;
        DraftProposal d = *this;
        std::vector<int> row{0};
        for (size_t i = 0; i < other.tokens.size(); ++i) {
            const int parent = row[size_t(other.parents[i])];
            size_t at = 0;
            while (at < d.tokens.size() && (d.parents[at] != parent || d.tokens[at] != other.tokens[i])) ++at;
            if (at == d.tokens.size()) {
                d.tokens.push_back(other.tokens[i]);
                d.parents.push_back(parent);
                d.reach.push_back(other.reach[i]);
            } else {
                d.reach[at] = std::max(d.reach[at], other.reach[i]);
            }
            row.push_back(int(at) + 1);
        }
        std::vector<int> nodes(d.tokens.size());
        for (size_t i = 0; i < nodes.size(); ++i) nodes[i] = int(i);
        std::stable_sort(nodes.begin(), nodes.end(), [&](int a, int b) { return d.reach[size_t(a)] > d.reach[size_t(b)]; });
        nodes.resize(std::min(nodes.size(), size_t(std::max(cap, 0))));
        return d.pick(std::move(nodes));
    }

    DraftProposal shallow(int depth) const {
        const std::vector<int> deep = depths();
        std::vector<int> nodes;
        for (int i = 0; i < int(tokens.size()); ++i)
            if (deep[size_t(i + 1)] <= depth) nodes.push_back(i);
        return pick(std::move(nodes));
    }
};

inline bool has(const Tokens& ids, Token token) { return std::find(ids.begin(), ids.end(), token) != ids.end(); }

template <class Draw> VerifyResult verify(const DraftProposal& draft, Draw&& draw, int pos, int room, const Tokens& stops = {}) {
    VerifyResult r{{0}, {}, draft.rows(), false};
    for (;;) {
        const Token token = draw(r.path.back(), pos + int(r.out.size()) + 1);
        r.out.push_back(token);
        if (has(stops, token) || int(r.out.size()) >= room) {
            r.ended = true;
            return r;
        }
        int row = 0;
        for (int i = 0; i < int(draft.tokens.size()) && !row; ++i)
            if (draft.parents[size_t(i)] == r.path.back() && draft.tokens[size_t(i)] == token) row = i + 1;
        if (!row) return r;
        r.path.push_back(row);
    }
}

template <class Cost> std::vector<DraftProposal> fill(const std::vector<DraftProposal>& drafts, int cap, Cost&& cost) {
    const int lanes = int(drafts.size());
    if (lanes < 1 || lanes > cap) throw std::invalid_argument("every answer in a pass needs a row");
    struct Spot {
        double reach;
        int lane, node;
    };
    std::vector<Spot> order;
    for (int lane = 0; lane < lanes; ++lane)
        for (int node = 0; node < int(drafts[size_t(lane)].tokens.size()); ++node) order.push_back({drafts[size_t(lane)].reach[size_t(node)], lane, node});
    std::stable_sort(order.begin(), order.end(), [](const Spot& a, const Spot& b) { return a.reach > b.reach; });
    double expected = lanes, best = lanes;
    int64_t best_us = cost(lanes);
    int take = 0;
    for (int n = 1; n <= std::min(cap - lanes, int(order.size())); ++n) {
        expected += order[size_t(n - 1)].reach;
        const int64_t us = cost(lanes + n);
        if (expected * double(best_us) > best * double(us)) {
            best = expected;
            best_us = us;
            take = n;
        }
    }
    std::vector<std::vector<int>> nodes(drafts.size());
    for (int n = 0; n < take; ++n) nodes[size_t(order[size_t(n)].lane)].push_back(order[size_t(n)].node);
    std::vector<DraftProposal> out;
    for (size_t lane = 0; lane < drafts.size(); ++lane) out.push_back(drafts[lane].pick(std::move(nodes[lane])));
    return out;
}

struct Profile {
    std::string name{};
    std::vector<int64_t> pass_us{};
    StateSpec state{};
    int ctx = 65536, slots = 2, chunk = 128, reads_open = 2, lanes = BRANCHES;
    bool mix = false;
    int64_t read_us = 1000, lane_us = 0, draft_us = 0;
    int draft_lanes = BRANCHES, short_read = 1024, burst = 128, cycles = 4;
    int64_t age_us = 30'000'000;
    int hold = 2048, copy_match = 24, copy_least = 8;
    bool json_source = false;

    int rows() const { return int(pass_us.size()); }

    void check() const {
        if (pass_us.empty() || *std::min_element(pass_us.begin(), pass_us.end()) < 1) throw std::invalid_argument("pass_us holds the time of a pass with 1, 2, ... rows");
        if (std::min({slots, chunk, reads_open, lanes, burst, cycles}) < 1) throw std::invalid_argument("a profile cannot have zero of these");
        if (state.ring && state.ring < state.window + state.slack + std::max(chunk, rows())) throw std::invalid_argument("a chunk or a pass would overwrite the window it reads");
    }
};

inline Profile glimmer() {
    Profile p{.name = "glimmer", .pass_us = {}, .state = {.ring = 8192, .window = 2048, .slack = 64, .block = 32}, .read_us = 1070, .draft_us = 5250};
    for (int r = 0; r < 32; ++r) p.pass_us.push_back(r < 16 ? 24'500 + 150 * r : 45'000);
    return p;
}

inline Profile qwen4() {
    Profile p{.name = "qwen4", .pass_us = {}, .state = {.block = 4, .fold = 16, .tail = 32}, .chunk = 256, .mix = true, .read_us = 390, .lane_us = 222, .draft_us = 630, .draft_lanes = 4};
    for (int r = 1; r <= 24; ++r) p.pass_us.push_back(4620 + 640 * r);
    return p;
}

inline Profile mistral() {
    return {.name = "mistral", .pass_us = {12'800, 16'100, 18'600, 21'300}, .state = {.fold = 1, .tail = 32}, .read_us = 970, .draft_us = 2800, .copy_match = 6, .json_source = true};
}

struct Request {
    int64_t id = 0;
    Tokens prompt{};
    int max_new = 0;
    int branches = 1;
    uint64_t seed = 0;
    Tokens source{};
    Tokens stops{};
    bool background = false;
    std::string chat{};
};

struct Lane {
    int64_t id = 0;
    int branch = 0, slot = 0, seat = -1, pos = 0, cell = 0;
    Token anchor = 0;
    int rows = 0, room = 0;
    uint64_t seed = 0;
    const Tokens* stops = nullptr;
    DraftProposal draft{};
    int fold = -1;
    bool own = true;
};

struct Work {
    Kind kind = Kind::IDLE;
    int64_t ticket = 0, id = -1;
    int slot = -1, start = 0, count = 0;
    Tokens tokens{};
    bool open = false;
    int restore = -1, save = -1;
    bool last = false;
    std::vector<uint64_t> seeds{};
    int copy = 0, rows = 0;
    std::vector<Lane> lanes{};
};

struct Done {
    bool ok = true;
    Tokens first{};
    std::vector<VerifyResult> lanes{};
};

class Scheduler {
  public:
    explicit Scheduler(Profile profile) : p(std::move(profile)), cycled_(p.cycles) {
        p.check();
        for (int k = 0; k < p.slots; ++k) slots_.push_back(std::make_unique<Slot>(k, p.state));
    }

    const Profile& profile() const { return p; }
    bool idle() const { return jobs_.empty() && flight_.empty(); }

    void add(Request request, int64_t now) {
        const int n = int(request.prompt.size()), room = int(std::min<int64_t>(request.max_new, int64_t(p.ctx) - n - p.rows()));
        if (find(request.id)) throw std::invalid_argument("a request with this id is still running");
        if (request.branches < 1 || request.branches > BRANCHES) throw std::invalid_argument("a request has 1 to 24 branches");
        if (n < 1 || room < 1) throw std::invalid_argument("the prompt leaves no room for an answer");
        auto job = std::make_shared<Job>();
        job->request = std::move(request);
        job->room = room;
        job->arrived = now;
        for (int k = 0; k < job->request.branches; ++k) job->waiting.push_back(k);
        if (job->request.branches > 1) {
            const StateSpec& s = p.state;
            job->base = up(n, s.block);
            job->size = up(n % s.block + room + p.rows(), s.block);
            const int cells = s.ring ? std::min(p.ctx, std::max(0, n - s.window) + s.ring - s.slack) : p.ctx;
            const int seats = std::min({job->request.branches, p.lanes, cells > job->base ? (cells - job->base) / job->size : 0});
            if (seats < 1) throw std::invalid_argument("no cells left for a branch of its own");
            for (int k = 0; k < seats; ++k) job->seats.push_back(k);
        }
        jobs_.push_back(job);
        queue_.push_back(std::move(job));
    }

    std::vector<Ended> cancel(int64_t id, int branch = -1) {
        const JobP job = find(id);
        if (!job) return {};
        std::vector<int> gone;
        std::erase_if(job->waiting, [&](int k) { return (branch == -1 || branch == k) && (gone.push_back(k), true); });
        for (const auto& b : job->live)
            if (!b->cut && (branch == -1 || branch == b->number)) {
                b->cut = true;
                gone.push_back(b->number);
            }
        std::sort(gone.begin(), gone.end());
        std::vector<Ended> ended = end(*job, gone, Reason::cancelled);
        tidy(job);
        return ended;
    }

    Work next(int64_t now) {
        if (!flight_.empty() && (flight_.back().work.kind != Kind::READ || int(flight_.size()) >= p.reads_open)) return {};
        admit(now);
        const JobP job = pick();
        if (!job || (!flight_.empty() && job->phase != Phase::reading)) return {};
        if (job->phase == Phase::reading) return read(job, now);
        if (!job->waiting.empty() && !job->seats.empty()) return fork(job, now);
        return write(job, now);
    }

    std::vector<DraftProposal> fill(const Work& work, std::vector<DraftProposal> drafts) const {
        if (drafts.size() != work.lanes.size()) throw std::invalid_argument("one draft per lane");
        int64_t fixed = p.lane_us * (int64_t(drafts.size()) - 1);
        for (size_t i = 0; i < drafts.size(); ++i) {
            drafts[i] = drafts[i].shallow(work.lanes[i].room - 1);
            fixed += drafts[i].source == Source::model ? p.draft_us : 0;
        }
        return forge::sched::fill(drafts, work.rows, [&](int rows) { return fixed + p.pass_us[size_t(rows - 1)]; });
    }

    std::vector<Ended> done(const Work& work, const Done& result, int64_t now) {
        if (flight_.empty() || flight_.front().work.ticket != work.ticket) throw std::logic_error("done() must come in the order of next()");
        const Flight flight = std::move(flight_.front());
        flight_.pop_front();
        clock(flight, now);
        std::vector<Ended> ended;
        for (const auto& [job, epoch] : flight.jobs) {
            --job->open;
            if (epoch != job->epoch) continue;
            if (!result.ok) {
                append(ended, failed(*job, flight.work));
            } else if (flight.work.kind == Kind::READ && flight.work.last && !job->closing) {
                append(ended, start(job, result.first, now));
            }
        }
        if (flight.work.kind == Kind::WRITE && result.ok) append(ended, wrote(flight, result.lanes));
        for (const auto& [job, _] : flight.jobs) tidy(job);
        return ended;
    }

    std::optional<Status> status(int64_t id) const {
        if (const JobP job = find(id)) return status(*job);
        for (auto s = past_.rbegin(); s != past_.rend(); ++s)
            if (s->id == id) return *s;
        return std::nullopt;
    }

    std::vector<Status> statuses() const {
        std::vector<Status> out;
        for (const JobP& job : jobs_) out.push_back(status(*job));
        return out;
    }

    void audit() const {
        const auto holds = [](bool fact, const char* name) {
            if (!fact) throw std::logic_error(name);
        };
        const bool other = std::any_of(flight_.begin(), flight_.end(), [](const Flight& f) { return f.work.kind != Kind::READ; });
        holds(int(flight_.size()) <= p.reads_open && (!other || flight_.size() == 1), "only reads overlap");
        for (const auto& slot : slots_) {
            const Bookmarks& state = slot->state;
            const StateSpec& spec = state.spec;
            const JobP& job = slot->job;
            const int n = state.size();
            holds(state.top >= n, "the high-water mark covers the text");
            holds(!state.low || state.low <= std::max(0, n - spec.window), "the window below the text is held");
            holds(n || !state.top, "reading from 0 forgets the old high-water mark");
            for (const Mark& m : state.marks) {
                holds(0 < m.pos && m.pos <= n, "a bookmark lies on the text");
                holds(std::count_if(state.marks.begin(), state.marks.end(), [&](const Mark& o) { return o.place == m.place; }) == 1, "one bookmark per place");
            }
            if (!job) continue;
            const Tokens& prompt = job->request.prompt;
            holds(job->slot == slot.get() && std::find(queue_.begin(), queue_.end(), job) == queue_.end(), "one request per slot");
            int open = 0;
            for (const Flight& f : flight_) open += f.has(job.get());
            holds(job->open == open, "open work is counted");
            if (job->phase == Phase::reading) {
                holds(!job->opened || common(state.seq, prompt) == n, "the slot holds the start of its prompt");
                continue;
            }
            if (job->request.branches == 1) {
                for (const auto& b : job->live) {
                    const Tokens& text = slot->index.text;
                    holds(common(text, prompt) == int(prompt.size()), "the text starts with the prompt");
                    holds(int(text.size()) == n + 1 && common(text, state.seq) == n && b->pos == n, "the state holds all but the last token");
                }
                continue;
            }
            holds(state.seq == prompt, "the shared prompt is frozen");
            std::vector<int> seats = job->seats;
            for (const auto& b : job->live) seats.push_back(b->seat);
            std::sort(seats.begin(), seats.end());
            holds(std::adjacent_find(seats.begin(), seats.end()) == seats.end(), "one branch per seat");
            for (const auto& b : job->live) {
                const int first = b->base + b->pos - int(prompt.size()) / spec.block * spec.block;
                holds(b->base == job->base + b->seat * job->size && b->base >= int(prompt.size()), "private cells lie above the prompt");
                holds(b->base <= first && first + (b->cut ? 0 : 1) <= b->base + job->size, "a branch stays in its cells");
                holds(b->own == (b->folded > spec.folded(int(prompt.size()))), "a private state is made at the first fold");
                holds(!spec.fold || b->pos - b->folded < spec.fold + p.rows(), "the log never overflows");
            }
        }
    }

  private:
    struct Job;
    using JobP = std::shared_ptr<Job>;

    struct Slot {
        int number;
        Bookmarks state;
        CopyIndex index;
        JobP job;
        int64_t used = 0;

        Slot(int k, const StateSpec& spec) : number(k), state(spec) {}
        void forget() {
            state.forget();
            index.cut(0);
        }
    };

    struct Branch {
        Job* job;
        int number, seat, base, pos, folded;
        bool own;
        std::unique_ptr<CopyIndex> mine;
        CopyIndex* index;
        uint64_t seed;
        int64_t served = 0;
        int wrote = 1;
        bool cut = false;
    };
    using BranchP = std::shared_ptr<Branch>;

    struct Job {
        Request request;
        int room = 0;
        Phase phase = Phase::queued;
        Slot* slot = nullptr;
        int64_t order = 0;
        int need = 0;
        bool is_long = false;
        std::vector<int> waiting, seats;
        std::vector<BranchP> live;
        Tokens first;
        std::unique_ptr<CopyIndex> source;
        int base = 0, size = 0;
        bool opened = false, closing = false, running = false;
        int open = 0, epoch = 0, cached = 0, turns = 0;
        int64_t served = 0, arrived = 0, admitted = -1, first_at = -1, out = 0, parked = 0, ran = 0;

        int prompt() const { return int(request.prompt.size()); }
        int left() const { return opened ? prompt() - slot->state.size() : need; }
        int rank() const { return 2 * request.background + (phase == Phase::reading && is_long && left() > 0); }
        const Tokens& text() const { return phase == Phase::writing ? slot->index.text : request.prompt; }
        bool over() const {
            return waiting.empty() && std::all_of(live.begin(), live.end(), [](const BranchP& b) { return b->cut; });
        }
    };

    struct Flight {
        Work work;
        std::vector<std::pair<JobP, int>> jobs;
        int64_t at = 0;
        std::vector<BranchP> branches;

        bool has(const Job* job) const {
            return std::any_of(jobs.begin(), jobs.end(), [&](const auto& j) { return j.first.get() == job; });
        }
    };

    Profile p;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<JobP> jobs_, queue_;
    std::deque<Flight> flight_;
    std::deque<Status> past_;
    bool reading_ = false;
    int run_ = 0, cycled_ = 0;
    int64_t tick_ = 0, tickets_ = 0, admissions_ = 0, landed_ = 0;

    static int up(int n, int block) { return (n + block - 1) / block * block; }
    static void append(std::vector<Ended>& to, const std::vector<Ended>& more) { to.insert(to.end(), more.begin(), more.end()); }

    JobP find(int64_t id) const {
        for (const JobP& job : jobs_)
            if (job->request.id == id) return job;
        return nullptr;
    }

    Status status(const Job& job) const {
        Status s;
        s.id = job.request.id;
        s.live = int(job.waiting.size()) + int(std::count_if(job.live.begin(), job.live.end(), [](const BranchP& b) { return !b->cut; }));
        s.phase = s.live ? job.phase : Phase::ended;
        s.slot = job.slot ? job.slot->number : -1;
        s.prompt = job.prompt();
        s.cached = job.cached;
        s.is_long = job.is_long;
        s.read = !job.slot || !job.opened ? 0 : job.phase == Phase::reading ? s.prompt - job.left() : s.prompt;
        s.out = job.out;
        s.turns = job.turns;
        s.parked_us = job.parked;
        s.ran_us = job.ran;
        s.queued_us = job.admitted >= 0 ? job.admitted - job.arrived : -1;
        s.first_us = job.first_at >= 0 ? job.first_at - job.arrived : -1;
        return s;
    }

    std::vector<Ended> end(const Job& job, const std::vector<int>& branches, Reason reason) {
        std::vector<Ended> out;
        for (int k : branches) out.push_back({job.request.id, k, reason, false});
        finish(job, out);
        return out;
    }

    void finish(const Job& job, std::vector<Ended>& out) {
        if (out.empty() || !job.over()) return;
        out.back().last = true;
        std::erase_if(jobs_, [&](const JobP& j) { return j.get() == &job; });
        past_.push_back(status(job));
        if (past_.size() > 64) past_.pop_front();
    }

    void tidy(const JobP& job) {
        if (job->open == 0)
            std::erase_if(job->live, [&](const BranchP& b) {
                if (b->cut && b->seat >= 0) job->seats.push_back(b->seat);
                return b->cut;
            });
        if (!job->over()) return;
        job->closing = true;
        if (std::erase(queue_, job)) return;
        if (job->open == 0 && job->slot && job->slot->job == job) {
            job->slot->used = ++tick_;
            job->slot->job = nullptr;
        }
    }

    void clock(const Flight& flight, int64_t now) {
        const int64_t since = std::max(flight.at, landed_);
        landed_ = std::max(now, landed_);
        for (const auto& slot : slots_) {
            Job* job = slot->job.get();
            if (!job) continue;
            const int64_t took = std::max<int64_t>(0, now - std::max(since, job->admitted));
            if (flight.has(job)) {
                job->ran += took;
                job->running = true;
            } else {
                job->parked += took;
                job->turns += job->running;
                job->running = false;
            }
        }
    }

    void admit(int64_t now) {
        while (!queue_.empty()) {
            std::vector<Slot*> free;
            std::vector<Job*> here;
            int held = 2;
            for (const auto& slot : slots_) {
                Job* job = slot->job.get();
                if (!job) {
                    free.push_back(slot.get());
                    continue;
                }
                here.push_back(job);
                if (job->phase == Phase::reading && !job->closing && job->parked > p.age_us + job->ran) held = std::min(held, int(job->request.background));
            }
            if (free.empty()) return;
            std::vector<JobP> order = queue_;
            std::stable_sort(order.begin(), order.end(), [](const JobP& a, const JobP& b) { return a->request.background < b->request.background; });
            bool entered = false;
            for (const JobP& job : order) {
                if (int(job->request.background) >= held) return;
                const auto [slot, need] = slot_for(*job, free);
                if (waits_for_text(*job, need, here, now)) continue;
                if (has_room(*job, need, int(free.size()), here)) {
                    std::erase(queue_, job);
                    slot->job = job;
                    job->slot = slot;
                    job->order = ++admissions_;
                    job->phase = Phase::reading;
                    job->admitted = now;
                    job->need = need;
                    job->is_long = need > p.short_read;
                    entered = true;
                    break;
                }
                if (now - job->arrived > p.age_us) return;
            }
            if (!entered) return;
        }
    }

    std::pair<Slot*, int> slot_for(const Job& job, const std::vector<Slot*>& free) const {
        std::pair<Slot*, int> best{nullptr, 0};
        std::tuple<int, int64_t, int> least;
        for (Slot* slot : free) {
            const Open plan = slot->state.plan(job.request.prompt);
            const int need = job.prompt() - plan.keep;
            const std::tuple<int, int64_t, int> key{need + 256 * (slot->state.size() - plan.shared > p.hold), slot->used, slot->number};
            if (best.first && key >= least) continue;
            least = key;
            best = {slot, need};
        }
        return best;
    }

    bool waits_for_text(const Job& job, int need, const std::vector<Job*>& here, int64_t now) const {
        for (const Job* j : here) {
            if (!job.request.chat.empty() && j->request.chat == job.request.chat) return true;
            const int saves = need - job.prompt() + j->slot->state.promise(j->text(), job.request.prompt);
            if (j->closing && saves > p.chunk) return true;
            if (j->request.background <= job.request.background && saves > p.hold && now - job.arrived < saves * p.read_us) return true;
        }
        return false;
    }

    bool has_room(const Job& job, int need, int free, const std::vector<Job*>& here) const {
        std::vector<const Job*> rivals;
        for (const Job* j : here)
            if (!j->closing && j->request.background <= job.request.background) rivals.push_back(j);
        if (rivals.empty() || free > 1) return true;
        if (job.request.background) return false;
        return need <= p.short_read ||
               std::all_of(rivals.begin(), rivals.end(), [&](const Job* j) { return j->phase == Phase::reading && 2 * int64_t(need) < j->left(); });
    }

    JobP pick() const {
        int rank = 4;
        for (const auto& slot : slots_)
            if (slot->job && !slot->job->closing) rank = std::min(rank, slot->job->rank());
        JobP reader, writer;
        for (const auto& slot : slots_) {
            const JobP& job = slot->job;
            if (!job || job->closing || job->rank() != rank) continue;
            if (job->phase == Phase::writing) {
                if (!writer || std::pair(job->served, job->order) < std::pair(writer->served, writer->order)) writer = job;
            } else if (job->left() > 0) {
                if (!reader || std::pair(int64_t(job->left()), job->order) < std::pair(int64_t(reader->left()), reader->order)) reader = job;
            }
        }
        if (!reader || !writer) return reader ? reader : writer;
        return (reading_ ? run_ < p.burst : cycled_ >= p.cycles) ? reader : writer;
    }

    Work issue(Work work, const std::vector<JobP>& jobs, int64_t now, std::vector<BranchP> branches = {}) {
        work.ticket = ++tickets_;
        Flight flight{work, {}, now, std::move(branches)};
        for (const JobP& job : jobs) {
            flight.jobs.emplace_back(job, job->epoch);
            ++job->open;
        }
        flight_.push_back(std::move(flight));
        return work;
    }

    Work read(const JobP& job, int64_t now) {
        Bookmarks& state = job->slot->state;
        CopyIndex& index = job->slot->index;
        const Tokens& prompt = job->request.prompt;
        const int n = job->prompt();
        Work w;
        w.kind = Kind::READ;
        w.id = job->request.id;
        w.slot = job->slot->number;
        w.open = !job->opened;
        if (w.open) {
            const Open plan = state.open(prompt);
            index.cut(plan.keep);
            job->cached = plan.keep;
            w.restore = plan.place;
            job->opened = true;
        }
        w.start = state.size();
        w.count = std::min(p.chunk, n - w.start);
        const std::optional<Mark> due = state.due(n);
        if (due) w.count = std::min(w.count, due->pos - w.start);
        const bool contended = std::any_of(slots_.begin(), slots_.end(), [&](const auto& s) {
            return s->job && !s->job->closing && s->job->phase == Phase::writing && s->job->rank() == job->rank();
        });
        if (contended) {
            if (!reading_) {
                reading_ = true;
                run_ = 0;
            }
            w.count = std::min(w.count, p.burst - run_);
            run_ += w.count;
        } else {
            reading_ = false;
            cycled_ = p.cycles;
        }
        w.tokens.assign(prompt.begin() + w.start, prompt.begin() + w.start + w.count);
        state.wrote(w.start, w.count);
        state.extend(w.tokens.begin(), w.tokens.end());
        index.extend(w.tokens.begin(), w.tokens.end());
        if (due && due->pos == w.start + w.count) {
            state.mark(*due);
            w.save = due->place;
        }
        w.last = w.start + w.count == n;
        if (w.last)
            for (int k = 0; k < job->request.branches; ++k) w.seeds.push_back(lane_seed(job->request.seed, k));
        return issue(std::move(w), {job}, now);
    }

    std::vector<Ended> start(const JobP& job, const Tokens& first, int64_t now) {
        if (int(first.size()) != job->request.branches) throw std::invalid_argument("the last read draws one token per branch");
        job->phase = Phase::writing;
        job->first_at = now;
        job->first = first;
        job->out += int64_t(job->waiting.size());
        std::vector<Ended> over;
        for (int k : job->waiting)
            if (job->room == 1 || has(job->request.stops, first[size_t(k)])) over.push_back({job->request.id, k, reason(*job, first[size_t(k)], true), false});
        if (job->request.branches == 1) {
            branch(job, -1, 0);
            job->live[0]->cut = !over.empty();
        } else {
            for (const Ended& e : over) std::erase(job->waiting, e.branch);
        }
        finish(*job, over);
        return over;
    }

    static Reason reason(const Job& job, Token token, bool full) { return full && !has(job.request.stops, token) ? Reason::length : Reason::stop; }

    const BranchP& branch(const JobP& job, int seat, int base) {
        auto b = std::make_shared<Branch>();
        b->job = job.get();
        b->number = job->waiting.front();
        job->waiting.erase(job->waiting.begin());
        b->seat = seat;
        b->base = base;
        b->pos = job->prompt();
        b->folded = p.state.folded(b->pos);
        b->own = seat < 0;
        b->seed = lane_seed(job->request.seed, b->number);
        if (seat >= 0) b->mine = std::make_unique<CopyIndex>(Tokens{}, &job->slot->index);
        b->index = seat < 0 ? &job->slot->index : b->mine.get();
        const Token token = job->first[size_t(b->number)];
        b->index->extend(&token, &token + 1);
        job->live.push_back(std::move(b));
        return job->live.back();
    }

    Lane lane(const Branch& b) const {
        const Job& job = *b.job;
        Lane l;
        l.id = job.request.id;
        l.branch = b.number;
        l.slot = job.slot->number;
        l.seat = b.seat;
        l.pos = b.pos;
        l.cell = b.seat < 0 ? b.pos : b.base + b.pos - job.prompt() / p.state.block * p.state.block;
        l.anchor = b.index->text.back();
        l.room = job.room - b.wrote;
        l.seed = b.seed;
        l.stops = &job.request.stops;
        return l;
    }

    void writes(int passes) {
        if (reading_) {
            reading_ = false;
            cycled_ = 0;
        }
        cycled_ += passes;
    }

    Work fork(const JobP& job, int64_t now) {
        Work w;
        w.kind = Kind::FORK;
        w.id = job->request.id;
        w.slot = job->slot->number;
        w.start = job->prompt();
        w.copy = w.start % p.state.block;
        writes(0);
        while (!job->waiting.empty() && !job->seats.empty()) {
            const auto seat = std::min_element(job->seats.begin(), job->seats.end());
            const int k = *seat;
            job->seats.erase(seat);
            const BranchP& b = branch(job, k, job->base + k * job->size);
            job->slot->state.wrote(b->base, job->size);
            w.lanes.push_back(lane(*b));
            w.lanes.back().own = false;
        }
        return issue(std::move(w), {job}, now);
    }

    Work write(const JobP& job, int64_t now) {
        writes(1);
        std::vector<JobP> jobs;
        std::vector<BranchP> ready;
        for (const auto& slot : slots_) {
            const JobP& j = slot->job;
            if (j != job && !(p.mix && j && !j->closing && j->phase == Phase::writing && j->rank() == job->rank())) continue;
            jobs.push_back(j);
            for (const BranchP& b : j->live)
                if (!b->cut) ready.push_back(b);
        }
        const auto place = [](const BranchP& b) { return std::pair(b->job->slot->number, b->number); };
        std::sort(ready.begin(), ready.end(), [&](const BranchP& a, const BranchP& b) { return std::pair(a->served, place(a)) < std::pair(b->served, place(b)); });
        if (int(ready.size()) > std::min(p.rows(), p.lanes)) ready.resize(size_t(std::min(p.rows(), p.lanes)));
        for (const BranchP& b : ready) b->served = b->job->served = ++tick_;
        std::sort(ready.begin(), ready.end(), [&](const BranchP& a, const BranchP& b) { return place(a) < place(b); });
        Work w;
        w.kind = Kind::WRITE;
        w.id = job->request.id;
        w.slot = job->slot->number;
        w.rows = p.rows();
        const int lanes = int(ready.size());
        for (int i = 0; i < lanes; ++i) {
            Branch& b = *ready[size_t(i)];
            Lane l = lane(b);
            const int share = lanes <= p.draft_lanes ? w.rows / lanes + (i < w.rows % lanes) : 1;
            l.rows = std::min(share, l.room);
            l.own = b.own;
            if (const int fold = p.state.folded(b.pos); fold > b.folded) {
                l.fold = b.folded = fold;
                b.own = true;
            }
            l.draft = copy(b, std::min(w.rows - lanes, l.room - 1));
            w.lanes.push_back(std::move(l));
        }
        std::erase_if(jobs, [&](const JobP& j) { return std::none_of(ready.begin(), ready.end(), [&](const BranchP& b) { return b->job == j.get(); }); });
        return issue(std::move(w), jobs, now, std::move(ready));
    }

    DraftProposal copy(const Branch& b, int cap) const {
        if (cap < 1) return {};
        Job& job = *b.job;
        if (!job.source) job.source = std::make_unique<CopyIndex>(job.request.source);
        const Tokens& text = b.index->text;
        Copied found = b.index->follow(text, cap);
        Copied read = job.source->follow(text, cap);
        if (std::pair(read.matched, read.tokens.size()) > std::pair(found.matched, found.tokens.size())) found = std::move(read);
        if (found.matched < p.copy_match || int(found.tokens.size()) < std::min(p.copy_least, cap)) return {};
        return DraftProposal::copied(found);
    }

    std::vector<Ended> wrote(const Flight& flight, const std::vector<VerifyResult>& results) {
        const std::vector<Lane>& lanes = flight.work.lanes;
        if (results.size() != lanes.size()) throw std::invalid_argument("one result per lane");
        int rows = 0;
        for (const VerifyResult& r : results) rows += r.rows;
        if (rows > flight.work.rows) throw std::invalid_argument("a pass had more rows than it may");
        std::vector<Ended> ended;
        for (size_t i = 0; i < lanes.size(); ++i) {
            const VerifyResult& r = results[i];
            Branch& b = *flight.branches[i];
            Job& job = *b.job;
            const int kept = int(r.out.size());
            if (kept < 1 || r.path.size() != r.out.size() || kept > std::min(lanes[i].room, r.rows) || r.path[0] != 0)
                throw std::invalid_argument("a pass keeps the anchor and gives one token for every row it keeps");
            if (b.seat < 0) {
                Bookmarks& state = job.slot->state;
                state.wrote(b.pos, r.rows);
                state.extend(&lanes[i].anchor, &lanes[i].anchor + 1);
                state.extend(r.out.begin(), r.out.end() - 1);
            }
            b.pos += kept;
            b.wrote += kept;
            job.out += kept;
            b.index->extend(r.out.begin(), r.out.end());
            if (b.cut || !(r.ended || b.wrote >= job.room || has(job.request.stops, r.out.back()))) continue;
            b.cut = true;
            append(ended, end(job, {b.number}, reason(job, r.out.back(), b.wrote >= job.room)));
        }
        return ended;
    }

    std::vector<Ended> failed(Job& job, const Work& work) {
        ++job.epoch;
        job.slot->forget();
        if (job.closing) return {};
        if (work.kind == Kind::READ && work.open && work.restore >= 0) {
            job.opened = false;
            job.need = job.prompt();
            job.is_long = job.need > p.short_read;
            return {};
        }
        std::vector<int> branches = std::move(job.waiting);
        job.waiting.clear();
        for (const BranchP& b : job.live) {
            if (!b->cut) branches.push_back(b->number);
            b->cut = true;
        }
        std::sort(branches.begin(), branches.end());
        return end(job, branches, Reason::failed);
    }
};

template <class Engine, class Clock> std::pair<Work, std::vector<Ended>> step(Scheduler& scheduler, Engine& engine, Clock&& clock) {
    Work work = scheduler.next(clock());
    Done result;
    if (work.kind == Kind::IDLE) return {std::move(work), {}};
    if (work.kind == Kind::READ) {
        result.first = engine.read(work);
    } else if (work.kind == Kind::FORK) {
        engine.fork(work);
    } else {
        const int cap = work.rows - int(work.lanes.size());
        std::vector<DraftProposal> drafts;
        for (const Lane& lane : work.lanes) drafts.push_back(lane.rows > 1 && lane.draft.tokens.empty() ? engine.draft(lane, cap) : lane.draft);
        drafts = scheduler.fill(work, std::move(drafts));
        auto draws = engine.write(work, drafts);
        for (size_t i = 0; i < drafts.size(); ++i) result.lanes.push_back(verify(drafts[i], draws[i], work.lanes[i].pos, work.lanes[i].room, *work.lanes[i].stops));
        engine.keep(work, result.lanes);
    }
    std::vector<Ended> ended = scheduler.done(work, result, clock());
    return {std::move(work), std::move(ended)};
}

}
