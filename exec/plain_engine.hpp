#pragma once
#include "../mem/card_memory.hpp"
#include "door.hpp"
#include "saved_chats.hpp"

#include <numeric>
#include <utility>

namespace forge::plain {

using shelf::Held, shelf::Piece;

struct More {
    Held kept;
};

#ifndef FORGE_LANES
struct Hands {
    CardMemory<>& mem;
    hipStream_t stream = nullptr;
    uint8_t* desk(size_t bytes) { return mem.shared<uint8_t>(bytes); }
    void copy(const Piece& p, uint8_t* here, size_t bytes, bool in) {
        mem.here();
        check_hip(hipMemcpyAsync(in ? p.card : here, in ? here : p.card, bytes, in ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, stream), "a chat's copy");
    }
    void wait() {
        mem.here();
        check_hip(hipStreamSynchronize(stream), "waiting for a chat's copy");
    }
};
#endif

template <class Model> struct Engine : door::Quiet {
    using Chats = shelf::Chats<Model::CELL, More>;
    using Chat = typename Chats::One;
    using Clock = std::chrono::steady_clock;

    Clock::time_point born = Clock::now();
    Model model;
    Chats chats;
    std::vector<int32_t> said, open;
    std::vector<float> rows;
    Held before;
    bool adrift = false;
    double load_seconds = 0;
    ForgeHipStats stats{};

    explicit Engine(const ForgeHipConfig& c) : model(c) {
        for (const Piece& p : model.state(nullptr)) chats.part_bytes += p.bytes;
        chats.columns = model.columns();
        chats.stamp = shelf::Cells::layout(chats.columns, c.hub_pack ? c.hub_pack : "");
        model.clear();
        load_seconds = since(born);
    }

    static double since(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }
    static uint64_t text_of(const std::vector<int32_t>& words, int count) {
        return std::accumulate(words.begin(), words.begin() + count, uint64_t(0xCBF29CE484222325), [](uint64_t h, int32_t w) { return (h ^ (uint32_t) w) * 0x100000001B3ull; });
    }
    int size() const { return (int) said.size(); }
    bool stateless() const { return !chats.part_bytes; }

    void carry(const std::vector<Piece>& all, bool in) {
        if (!chats.desk) chats.desk = model.hands().desk(Chats::DESK);
        chats.carry(all, in, [&](const Piece& p, uint8_t* here, size_t bytes) { model.hands().copy(p, here, bytes, in); }, [&] { model.hands().wait(); });
    }
    auto carrier() {
        return [this](const std::vector<Piece>& all, bool in) { carry(all, in); };
    }

    Held snapshot() {
        for (const Held& p : {chats.here().end, chats.here().kept})
            if (p && p->pos == size() && p->tag == text_of(said, size())) return p;
        const Held made = std::make_shared<shelf::Point>();
        made->pos = size();
        made->tag = text_of(said, size());
        made->parts = shelf::room(chats.part_bytes);
        carry(model.state(made->parts.get()), false);
        return made;
    }
    void stand_on(const Held& p) { carry(model.state(p->parts.get()), true); }

    template <class Work> void sure(Work&& work) {
        try {
            work();
        } catch (const std::logic_error&) {
            throw;
        } catch (...) {
            adrift = true;
            open.clear();
            throw;
        }
    }

    void run(const int32_t* words, int count, float* logits, int from) {
        const auto began = Clock::now();
        model.run(words, count, size(), logits, from);
        stats.gpu_wait_ms += 1e3 * since(began);
        ++stats.forwards;
    }
    template <class Halt> int read(const int32_t* words, int count, float* last, Halt&& halt) {
        int done = 0;
        while (done < count && !(done && halt(done))) {
            const int n = std::min(count - done, model.most_rows());
            run(words + done, n, done + n == count ? last : nullptr, n - 1);
            said.insert(said.end(), words + done, words + done + n);
            done += n;
        }
        return done;
    }
    void read(const std::vector<int32_t>& all, int from) {
        (void) read(all.data() + from, (int) all.size() - from, nullptr, [](int) { return false; });
    }

    void close_rows() {
        if (open.empty()) return;
        open.clear();
        if (!stateless()) stand_on(before);
        before.reset();
    }
    Held best_point(int upto) {
        Held best;
        if (adrift && chats.here().broken) return best;
        const auto weigh = [&](const Held& p) {
            if (p && p->pos <= upto && (!best || p->pos > best->pos) && p->tag == text_of(said, p->pos)) best = p;
        };
        weigh(chats.here().end);
        weigh(chats.here().kept);
        for (const Held& p : chats.marks) weigh(p);
        return best;
    }
    void step_back(int position) {
        const std::vector<int32_t> all(said.begin(), said.begin() + position);
        const Held p = best_point(position);
        const bool cells_stand = !chats.here().broken;
        int from = 0;
        if (stateless() && cells_stand) from = position;
        else if (p) stand_on(p), from = p->pos;
        else model.clear();
        said.resize((size_t) from);
        chats.cut(from);
        if (Held& k = chats.here().kept; k && k->pos > from) k.reset();
        adrift = chats.here().broken = false;
        read(all, from);
    }
    void stand_at(int position) {
        if (position < 0) throw std::invalid_argument("negative committed_len");
        chats.move([&] { park(); }, [&] { bring(); });
        if (position > size()) throw std::runtime_error("cannot stand at " + std::to_string(position) + ", the text ends at " + std::to_string(size()));
        if (!adrift) close_rows();
        if (adrift || position != size()) step_back(position);
    }

    void stow() {
        Chat& c = chats.here();
        const int upto = Chats::cells_of(size());
        if (upto > c.stowed) chats.lift(c, upto, carrier());
        c.stowed = size() / Model::CELL;
    }
    void park() {
        Chat& c = chats.here();
        try {
            if (adrift) throw std::runtime_error("its state was lost");
            close_rows();
            c.end = snapshot();
            stow();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "forge: this chat will be read again, %s\n", e.what());
            c.lose();
            c.kept.reset();
            c.broken = true;
        }
        c.said = std::exchange(said, {});
        open.clear();
        adrift = true;
    }
    void bring() {
        Chat& c = chats.here();
        said = std::exchange(c.said, {});
        adrift = true;
        if (c.broken) return;
        chats.lower(c, Chats::cells_of(size()), carrier(), [](int) {});
        if (c.end && c.end->pos == size()) stand_on(c.end), adrift = false;
    }
    void start_over() {
        chats.here() = {};
        said.clear();
        open.clear();
        model.clear();
        adrift = false;
    }

    void step(const ForgeHipBatch& b, float* logits, ForgeHipTopKRow* top, int most) {
        if (b.active_rows < 1 || b.active_rows > model.most_rows() || !b.row_tokens) throw std::invalid_argument("too many rows");
        for (int r = 0; r < b.active_rows; ++r)
            if ((b.row_pos && b.row_pos[r] != b.committed_len + r) || (b.anc && b.anc[r] != (2u << r) - 1u)) throw std::invalid_argument("rows must follow one another");
        sure([&] {
            stand_at(b.committed_len);
            if (!b.commit_direct && !stateless()) before = snapshot();
            float* to = nullptr;
            if (b.need_logits && !(to = logits)) rows.resize((size_t) b.active_rows * (size_t) model.vocab()), to = rows.data();
            run(b.row_tokens, b.active_rows, to, 0);
            (b.commit_direct ? said : open).insert(b.commit_direct ? said.end() : open.end(), b.row_tokens, b.row_tokens + b.active_rows);
            for (int r = 0; top && b.need_logits && r < b.active_rows; ++r) pick(to + (size_t) r * (size_t) model.vocab(), std::clamp(most, 1, 256), top[r]);
        });
    }
    void pick(const float* x, int most, ForgeHipTopKRow& out) const {
        std::vector<int> all((size_t) model.vocab());
        std::iota(all.begin(), all.end(), 0);
        std::partial_sort(all.begin(), all.begin() + most, all.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
        for (int i = 0; i < most; ++i) out.ids[i] = all[(size_t) i], out.logits[i] = x[all[(size_t) i]];
        out.count = most;
        out.overflow = 0;
    }

    void forward(const ForgeHipBatch& b, float* logits, float*) { step(b, logits, nullptr, 0); }
    void forward_topk(const ForgeHipBatch& b, ForgeHipTopKRow* top, int most, float* taps) {
        if (taps) throw std::invalid_argument("this engine gives no drafter rows");
        step(b, nullptr, top, most);
    }
    void commit(const ForgeHipCommit& c) {
        if (c.count <= 0) return;
        if (c.count > (int) open.size() || !c.src_rows) throw std::invalid_argument("commit without that many open rows");
        for (int i = 0; i < c.count; ++i)
            if (c.src_rows[i] != i) throw std::invalid_argument("rows are committed from the first on");
        sure([&] {
            const std::vector<int32_t> took(open.begin(), open.begin() + c.count);
            const bool all = took.size() == open.size() || stateless();
            if (!all) close_rows();
            open.clear();
            before.reset();
            if (all) said.insert(said.end(), took.begin(), took.end());
            else read(took, 0);
        });
        ++stats.commits;
    }
    int prefill(const ForgeHipPrefillReq& q, float* logits, ForgeHipPrefillStats& st) {
        const auto began = Clock::now();
        sure([&] {
            stand_at(q.start_pos);
            st.tokens_done = read(q.tokens, q.count, q.want_logits ? logits : nullptr, [&](int) { return ++st.chunks_done, (q.cancel_flag && *q.cancel_flag) || (q.max_chunks > 0 && st.chunks_done >= q.max_chunks); });
        });
        st.chunks_done = std::max(st.chunks_done, 1);
        st.yielded = st.tokens_done < q.count;
        st.total_ms = 1e3 * since(began);
        st.tok_per_s = st.total_ms > 0 ? 1e3 * st.tokens_done / st.total_ms : 0;
        return st.yielded ? 3 : 0;
    }
    void embed_raw(int32_t, float*) { throw std::logic_error("this engine gives no word rows"); }
    void tell(ForgeHipInfo& to) const {
        model.tell(to);
        to.vocab = model.vocab();
        to.rows = model.most_rows();
        to.load_seconds = load_seconds;
    }

    void quiet() { model.hands().wait(); }
    void keep_point() {
        if (!open.empty()) throw std::logic_error("no point is kept inside an open batch");
        sure([&] {
            if (adrift) step_back(size());
            chats.here().kept = snapshot();
        });
    }
    void make_chats(int count) { chats.open(count); }
    void sit(int to) { chats.sit(to); }
    void drop(int which) {
        Chat& c = chats.at(which);
        if (which == chats.seat) start_over();
        c = {};
    }
    void mark(int place) {
        Held& to = chats.place(place);
        if (!chats.live()) {
            const Chat& c = chats.asked();
            if (c.broken || !c.end || c.end->pos != (int) c.said.size()) throw std::runtime_error("nothing stands there to mark");
            to = c.end;
            return;
        }
        if (!open.empty()) throw std::logic_error("no mark is set inside an open batch");
        if (adrift) throw std::runtime_error("nothing stands there to mark");
        sure([&] { to = snapshot(); });
    }
    void back(int place) {
        const Held p = chats.marked(place);
        sure([&] {
            chats.move([&] { park(); }, [&] { bring(); });
            if (p->pos > size() || p->tag != text_of(said, p->pos)) throw std::runtime_error("that mark is of another chat");
            stand_at(p->pos);
        });
    }
    void shelve(bool out, int place, const char* path, int, const uint32_t* const*, int count) { out ? put_away(place, path, count) : take_out(place, path, count); }
    void put_away(int place, const std::string& path, int count) {
        Chat& c = chats.asked();
        const bool live = chats.live();
        const std::vector<int32_t>& all = live ? said : c.said;
        if (count < 1 || count > (int) all.size() || (live ? adrift : c.broken)) throw std::runtime_error("that chat cannot be filed");
        if (live) {
            if (!open.empty()) throw std::logic_error("no chat is filed inside an open batch");
            stow();
        }
        chats.file(c, path, count, count / Model::CELL, count == (int) all.size());
        if (place < 0) return;
        const Held p = chats.to_file(place, count);
        chats.file_point(path, *p, all.data(), p->tag);
    }
    void take_out(int place, const std::string& path, int count) {
        if (place < 0 || count < 1) throw std::runtime_error("that chat does not fit");
        Held& to = chats.place(place);
        chats.move([&] { park(); }, [] {});
        start_over();
        try {
            Chat c;
            std::vector<int32_t> words;
            const Held p = chats.fetch(c, path, count, words, carrier(), [](int) {});
            if (p->tag != text_of(words, count)) throw std::runtime_error("the disk holds another text");
            stand_on(p);
            c.file = path;
            c.stowed = c.filed = count / Model::CELL;
            c.end = to = p;
            chats.here() = std::move(c);
            said = std::move(words);
        } catch (...) {
            start_over();
            throw;
        }
    }
};

}

#define FORGE_PLAIN_ENGINE(E) \
    FORGE_DOOR_ENGINE(E)      \
    FORGE_DOOR_PREFILL(E)     \
    FORGE_DOOR_CHATS(E)       \
    FORGE_DOOR_DROP(E)        \
    FORGE_DOOR_CALL(E, forge_hip_quiet, Change, true, e.quiet()) \
    FORGE_DOOR_CALL(E, forge_hip_keep_point, Change, true, e.keep_point())
