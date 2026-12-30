#pragma once
#include "hip_mover.hpp"
#include "placement.hpp"

#include <cmath>
#include <deque>

namespace forge {

struct MoveConfig {
    std::vector<int> devices;
    std::vector<std::array<void*, 2>> pools;
    std::vector<std::array<HipStreamHandle, 2>> streams;
    int hands = 3;
    int a_turn = 12, later = 4, settling = 100;
    double half_life = 100;
    double prefill_half_life = 80;
    double recency_half_life = 12;
    float recency_weight = 0.25f;
    double margin = 3;
    float gain = 0;
    float prefill_floor = 0.04f;
    int pump_min_spares = 4;
    int layer_min = 0;
    bool prefill_pump = true;
    uint64_t affinity = 0;
    std::vector<float> shares;
    int trades = 0;
    float slack = 0.04f;
    size_t pinned = 512ull << 20;
    std::function<void(const uint8_t* const from[2], uint8_t* const to[2])> dress, undress;
};

inline uint64_t quiet_cores() {
    ULONG bytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    std::vector<uint8_t> raw(bytes);
    if (!bytes || !GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(raw.data()), bytes, &bytes, GetCurrentProcess(), 0)) return 0;
    uint64_t mask[256] = {};
    int low = 255, high = 0;
    for (ULONG at = 0; at < bytes;) {
        const auto* i = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(raw.data() + at);
        if (i->Type == CpuSetInformation && i->CpuSet.Group == 0) {
            const int c = i->CpuSet.EfficiencyClass;
            mask[c] |= 1ull << i->CpuSet.LogicalProcessorIndex;
            low = std::min(low, c);
            high = std::max(high, c);
        }
        at += i->Size;
    }
    return low < high ? mask[low] : 0;
}

class ExpertMoves {
  public:
    struct Patch {
        int card, key;
        std::array<uint32_t, 2> seat;
    };

    ExpertMoves(ExpertPlacement& placed, MoveConfig cfg) : placed_(placed), cfg_(std::move(cfg)) {
        const int cards = placed.cards(), layers = placed.layers(), experts = placed.experts(), n = layers * experts;
        n_ = n;
        if (!(cfg_.half_life > 0) || !(cfg_.prefill_half_life > 0) || !(cfg_.recency_half_life > 0))
            throw std::invalid_argument("a use must halve after some tokens");
        if (int(cfg_.devices.size()) != cards || int(cfg_.pools.size()) != cards) throw std::invalid_argument("moves need a device and pools for every card");
        HipMoverConfig m;
        m.planes = placed.planes();
        m.max_pinned_bytes = cfg_.pinned;
        size_t most = 0;
        for (int p = 0; p < m.planes; ++p) most = std::max(most, m.plane_bytes[size_t(p)] = placed.plane_bytes(p));
        const size_t turns = 2 * size_t(m.planes), page = (most + 4095) & ~size_t(4095), fits = cfg_.pinned / (page * turns * size_t(std::max(1, cards)));
        for (size_t c = 0; c < cfg_.devices.size(); ++c)
            m.cards.push_back({cfg_.devices[c], 0, turns * std::clamp<size_t>(size_t(cfg_.hands) + size_t(placed.spare_slots(int(c) + 1)), 1, std::max<size_t>(1, fits)), most, 26.5});
        for (size_t c = 0; c < cfg_.streams.size() && c < m.cards.size(); ++c) std::copy_n(cfg_.streams[c].begin(), 2, m.cards[c].streams);
        engine_ = std::make_unique<HipCopyEngine>(m);
        for (int c = 0; c < cards; ++c) {
            const int pairs = int(engine_->staging_slot_count(c) / turns);
            if (pairs < 2) throw std::runtime_error("the pinned memory for expert moves holds less than two moves for card " + std::to_string(c + 1));
            cfg_.hands = std::min(cfg_.hands, pairs - 1);
            room_.push_back({pairs, pairs});
        }
        for (Room& r : room_) r = {r.down - cfg_.hands, r.up - cfg_.hands};
        spare_events_.resize(size_t(cards));
        ram_.assign(placed.ram_spares().begin(), placed.ram_spares().end());
        for (int c = 1; c <= cards; ++c) {
            free_.emplace_back();
            for (int s = 0; s < placed.spare_slots(c); ++s) free_.back().push_back(placed.spare_first(c) + s);
        }
        fast_.assign(size_t(n), 0.f);
        rec_.assign(size_t(n), 0.f);
        busy_.assign(size_t(n), 0);
        seen_.assign(size_t(n), 0);
        layer_decayed_.assign(size_t(layers), 0);
        layer_resident_.assign(size_t(layers), 0);
        layer_leaving_.assign(size_t(layers), 0);
        patch_idx_.assign(size_t(cards) * size_t(n), -1);
        for (int k = 0; k < n; ++k)
            if (placed.card(k) > RAM) ++layer_resident_[size_t(k / experts)];
        layer_min_ = std::min(std::max(0, cfg_.layer_min), std::max(0, placed.on_cards() / (2 * std::max(1, layers))));
        const auto order = placed.hottest_first();
        for (int i = 0; i < n; ++i) fast_[size_t(order[size_t(i)])] = 0.01f * float(n - i) / float(n);
        for (int i = 0; i < cfg_.hands; ++i) hands_.emplace_back([this] { hand(); });
    }
    ExpertMoves(const ExpertMoves&) = delete;
    ExpertMoves& operator=(const ExpertMoves&) = delete;
    ~ExpertMoves() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : hands_) t.join();
        try {
            for (int c = 0; c < engine_->card_count(); ++c) engine_->sync_card(c);
            for (Flight* f : air_)
                for (HipEventHandle* e : {&f->fell[0], &f->fell[1], &f->rose[0], &f->rose[1]})
                    if (*e) engine_->destroy_event(f->card - 1, *e);
            for (size_t c = 0; c < spare_events_.size(); ++c)
                for (HipEventHandle& e : spare_events_[c]) engine_->destroy_event(int(c), e);
        } catch (const std::exception&) {
        }
    }

    void note(int layer, const int* picks, int n) {
        const int experts = placed_.experts();
        if (layer < 0 || layer >= placed_.layers()) throw std::out_of_range("layer " + std::to_string(layer));
        const float w = float(1.0 - std::exp2(-1.0 / cfg_.half_life));
        const float rw = float(1.0 - std::exp2(-1.0 / cfg_.recency_half_life));
        for (int i = 0; i < n; ++i) {
            if (picks[i] < 0 || picks[i] >= experts) throw std::out_of_range("expert " + std::to_string(picks[i]) + " of layer " + std::to_string(layer));
            const int k = placed_.key(layer, picks[i]);
            fast_[size_t(k)] += w;
            rec_[size_t(k)] += rw;
            if (seen_[size_t(k)]) continue;
            seen_[size_t(k)] = 1;
            touched_.push_back(k);
        }
        touched_by_note_ = true;
    }

    void note_rows(int layer, const int* picks, int rows, int topk, bool is_prefill) {
        const int experts = placed_.experts();
        if (layer < 0 || layer >= placed_.layers()) throw std::out_of_range("layer " + std::to_string(layer));
        if (rows <= 0 || topk <= 0) return;
        const int base = placed_.key(layer, 0);
        const double hl = is_prefill ? cfg_.prefill_half_life : cfg_.half_life;
        const double rhl = cfg_.recency_half_life;
        const float decay = float(std::exp2(-double(rows) / hl));
        const float rdecay = float(std::exp2(-double(rows) / rhl));
        for (int e = 0; e < experts; ++e) {
            fast_[size_t(base + e)] *= decay;
            rec_[size_t(base + e)] *= rdecay;
        }
        const double step = std::exp2(-1.0 / hl);
        const double rstep = std::exp2(-1.0 / rhl);
        const double alpha = 1.0 - step;
        const double ralpha = 1.0 - rstep;
        const int cut = std::min(rows, std::max(1, int(std::ceil(hl * 20.0))));
        const int rcut = std::min(rows, std::max(1, int(std::ceil(rhl * 20.0))));
        const int span = std::max(cut, rcut);
        const int start = rows - span;
        double w = alpha;
        double rw = ralpha;
        for (int t = rows - 1; t >= start; --t) {
            const int age = rows - 1 - t;
            const float fw = age < cut ? float(w) : 0.f;
            const float rwf = age < rcut ? float(rw) : 0.f;
            const int* row = picks + size_t(t) * size_t(topk);
            for (int j = 0; j < topk; ++j) {
                const int e = row[j];
                if (e < 0 || e >= experts) throw std::out_of_range("expert " + std::to_string(e) + " of layer " + std::to_string(layer));
                const int k = base + e;
                if (fw > 0.f) fast_[size_t(k)] += fw;
                if (rwf > 0.f) rec_[size_t(k)] += rwf;
                if (!is_prefill && !seen_[size_t(k)]) {
                    seen_[size_t(k)] = 1;
                    touched_.push_back(k);
                }
            }
            if (age < cut) w *= step;
            if (age < rcut) rw *= rstep;
        }
        layer_decayed_[size_t(layer)] = 1;
    }

    void pump_prefill(int completed_layer) {
        if (!cfg_.prefill_pump || completed_layer <= 0) return;
        settle(completed_layer);
        size_t room = 0;
        for (const auto& f : free_) room += f.size();
        if (int(room) < std::max(1, cfg_.pump_min_spares) || ram_.empty()) return;
        plan_range(int(std::min(room, ram_.size())), completed_layer, false, cfg_.prefill_floor);
    }

    void finish_chunk(bool more_moves = true) {
        settle(placed_.layers());
        if (cfg_.prefill_pump && more_moves) {
            size_t room = 0;
            for (const auto& f : free_) room += f.size();
            if (room > 0 && !ram_.empty()) plan_range(int(std::min(room, ram_.size())), placed_.layers(), false, 0.f);
        }
        for (int k : touched_) seen_[size_t(k)] = 0;
        touched_.clear();
        std::fill(layer_decayed_.begin(), layer_decayed_.end(), 0);
        touched_by_note_ = false;
        thought_ = false;
        turns_ = 0;
    }

    std::span<const Patch> flush() {
        settle(placed_.layers());
        return take_patches();
    }

    std::span<const Patch> turn(int tokens) {
        settle(placed_.layers());
        if (!thought_) think();
        thought_ = false;
        if (touched_by_note_ && tokens > 0) {
            const float decay = float(std::exp2(-double(tokens) / cfg_.half_life));
            const float rdecay = float(std::exp2(-double(tokens) / cfg_.recency_half_life));
            const int experts = placed_.experts();
            for (int l = 0; l < placed_.layers(); ++l) {
                if (layer_decayed_[size_t(l)]) continue;
                const int base = placed_.key(l, 0);
                for (int e = 0; e < experts; ++e) {
                    fast_[size_t(base + e)] *= decay;
                    rec_[size_t(base + e)] *= rdecay;
                }
            }
        }
        touched_by_note_ = false;
        std::fill(layer_decayed_.begin(), layer_decayed_.end(), 0);
        return take_patches();
    }

    void think() {
        trade(cfg_.trades);
        plan_range(turns_ < cfg_.settling ? cfg_.a_turn : cfg_.later, placed_.layers(), true, 0.f);
        ++turns_;
        for (int k : touched_) seen_[size_t(k)] = 0;
        touched_.clear();
        thought_ = true;
    }
    bool thought() const { return thought_; }
    void stir() { turns_ = 0; }
    void pace(int later) { cfg_.later = std::max(0, later); }
    void burst(int a_turn) { cfg_.a_turn = std::max(0, a_turn); }
    void margin(double m) { cfg_.margin = std::max(0.0, m); }
    void gain(float uses) { cfg_.gain = std::max(0.f, uses); }
    void prefill_half(double hl) {
        if (hl > 0.0) cfg_.prefill_half_life = hl;
    }
    void recency_weight(float w) { cfg_.recency_weight = std::max(0.f, w); }
    void prefill_pump(bool on) { cfg_.prefill_pump = on; }
    void trades(int a_turn) { cfg_.trades = std::max(0, a_turn); }
    void share(int card, float part) {
        cfg_.shares.resize(size_t(placed_.cards()), 1.f);
        cfg_.shares.at(size_t(card - 1)) = part;
    }
    int64_t traded() const { return traded_; }
    bool idle() const { return flights_.empty(); }
    int64_t moved() const { return moved_; }
    struct Spent {
        int64_t moves = 0;
        double fall = 0, undress = 0, dress = 0, rise = 0, whole = 0;
    };
    Spent spent() const {
        std::lock_guard<std::mutex> lk(mu_);
        return spent_;
    }
    int flying() const { return int(flights_.size()); }
    void rest() {
        std::unique_lock<std::mutex> lk(mu_);
        landed_.wait(lk, [this] { return !why_.empty() || std::all_of(flights_.begin(), flights_.end(), [](const auto& f) { return f->done; }); });
    }

  private:
    struct Flight {
        int in, out, card, to, from, ram, ram_from;
        int other = 0, back = -1, home = -1;
        bool done = false;
        enum Half : uint8_t { ASKED, SENT, HERE, AT_WORK, OVER };
        Half down = ASKED, up = ASKED;
        std::array<HipCopyEngine::StageTicket, 2> fall{}, rise{};
        std::array<HipEventHandle, 2> fell{}, rose{};
        double at_send = 0, at_fall = 0, at_rise = 0;
    };
    struct Room {
        int down = 0, up = 0;
    };
    enum class Step { NONE, SWAP, FALL, UNDRESS, DRESS };

    static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    float score_of(int k) const { return fast_[size_t(k)] + cfg_.recency_weight * rec_[size_t(k)]; }

    void record_patch(int card, int key, uint32_t slot) {
        const size_t idx = size_t(card - 1) * size_t(n_) + size_t(key);
        const int pos = patch_idx_[idx];
        if (pos >= 0) {
            pending_patches_[size_t(pos)].seat = placed_.seat(card, slot);
        } else {
            patch_idx_[idx] = int(pending_patches_.size());
            pending_patches_.push_back({card, key, placed_.seat(card, slot)});
        }
    }

    std::span<const Patch> take_patches() {
        patches_.clear();
        patches_.swap(pending_patches_);
        for (const Patch& p : patches_) patch_idx_[size_t(p.card - 1) * size_t(n_) + size_t(p.key)] = -1;
        return patches_;
    }

    void settle(int max_layer) {
        max_layer = std::clamp(max_layer, 0, placed_.layers());
        if (max_layer == placed_.layers()) placed_.adopt();
        const int experts = placed_.experts();
        std::lock_guard<std::mutex> lk(mu_);
        if (!why_.empty()) throw std::runtime_error("expert move: " + why_);
        size_t kept = 0;
        for (auto& f : flights_) {
            const int in_l = f->in / experts, out_l = f->out / experts;
            if (!f->done || in_l >= max_layer || out_l >= max_layer) {
                if (&flights_[kept] != &f) flights_[kept] = std::move(f);
                ++kept;
                continue;
            }
            if (f->other) {
                free_[size_t(f->card - 1)].push_back(f->from);
                free_[size_t(f->other - 1)].push_back(f->home);
                placed_.trade(f->in, f->out, f->to, f->back);
                busy_[size_t(f->in)] = busy_[size_t(f->out)] = 0;
                record_patch(f->card, f->in, uint32_t(f->to));
                record_patch(f->card, f->out, ExpertPlacement::NONE);
                record_patch(f->other, f->out, uint32_t(f->back));
                record_patch(f->other, f->in, ExpertPlacement::NONE);
                ++traded_;
                continue;
            }
            --layer_leaving_[size_t(out_l)];
            --layer_resident_[size_t(out_l)];
            ++layer_resident_[size_t(in_l)];
            ram_.push_back(f->ram_from);
            free_[size_t(f->card - 1)].push_back(f->from);
            placed_.exchange(f->in, f->out, f->to, f->ram);
            busy_[size_t(f->in)] = busy_[size_t(f->out)] = 0;
            record_patch(f->card, f->in, uint32_t(f->to));
            record_patch(f->card, f->out, ExpertPlacement::NONE);
            ++moved_;
        }
        flights_.resize(kept);
    }

    void send(std::vector<Flight*>& fresh) {
        if (fresh.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const double now = ms();
            for (Flight* f : fresh) {
                f->at_send = now;
                if (f->other) jobs_.push_back(f);
                else air_.push_back(f);
            }
        }
        cv_.notify_all();
    }

    void trade(int a_turn) {
        const int cards = placed_.cards(), experts = placed_.experts();
        if (a_turn < 1 || int(cfg_.shares.size()) != cards || cards < 2 || !placed_.settled()) return;
        struct Ends {
            float load = 0;
            int hot = -1, cold = -1;
        };
        struct Offer {
            float gain;
            int in, out;
        };
        float whole = 0;
        for (float s : cfg_.shares) whole += s;
        std::vector<Ends> ends(static_cast<size_t>(cards));
        std::vector<Offer> offers;
        for (int l = 0; l < placed_.layers(); ++l) {
            std::fill(ends.begin(), ends.end(), Ends{});
            float all = 0;
            for (int k = placed_.key(l, 0), end = k + experts; k < end; ++k) {
                const int c = placed_.card(k);
                if (c <= RAM) continue;
                Ends& e = ends[size_t(c - 1)];
                const float s = score_of(k);
                e.load += s;
                all += s;
                if (busy_[size_t(k)]) continue;
                if (e.hot < 0 || s > score_of(e.hot)) e.hot = k;
                if (e.cold < 0 || s < score_of(e.cold)) e.cold = k;
            }
            const auto over = [&](int c) { return ends[size_t(c)].load - all * cfg_.shares[size_t(c)] / whole; };
            int from = 0, to = 0;
            for (int c = 1; c < cards; ++c) {
                if (over(c) > over(from)) from = c;
                if (over(c) < over(to)) to = c;
            }
            const float gap = over(from) - over(to);
            const int in = ends[size_t(from)].hot, out = ends[size_t(to)].cold;
            if (from == to || in < 0 || out < 0 || gap < cfg_.slack * all) continue;
            const float step = score_of(in) - score_of(out);
            if (step > 0.f && step < gap) offers.push_back({std::min(step, gap - step), in, out});
        }
        std::sort(offers.begin(), offers.end(), [](const Offer& a, const Offer& b) { return a.gain > b.gain; });
        std::vector<Flight*> fresh;
        for (const Offer& o : offers) {
            if (int(fresh.size()) >= a_turn) break;
            const int card = placed_.card(o.out), other = placed_.card(o.in);
            auto &here = free_[size_t(card - 1)], &there = free_[size_t(other - 1)];
            if (here.empty() || there.empty()) continue;
            flights_.push_back(std::make_unique<Flight>(Flight{o.in, o.out, card, here.back(), placed_.home(o.out).slot, -1, -1, other, there.back(), placed_.home(o.in).slot}));
            here.pop_back();
            there.pop_back();
            busy_[size_t(o.in)] = busy_[size_t(o.out)] = 1;
            fresh.push_back(flights_.back().get());
        }
        send(fresh);
    }

    void plan_range(int budget, int max_layer, bool prefer_touched, float min_in_score) {
        max_layer = std::clamp(max_layer, 0, placed_.layers());
        if (budget < 1 || max_layer < 1 || !placed_.settled()) return;
        const int experts = placed_.experts(), lim = max_layer * experts, cards = placed_.cards();
        size_t room = 0;
        for (const auto& f : free_) room += f.size();
        const size_t cap = std::min({size_t(budget), room, ram_.size()});
        if (!cap) return;
        const auto ram_ready = [this](int k) {
            if (busy_[size_t(k)] || placed_.card(k) > RAM) return false;
            const ExpertHome h = placed_.home(k);
            return h.ram[0] && (placed_.planes() < 2 || h.ram[1]);
        };
        const auto hotter = [this](int a, int b) { return score_of(a) > score_of(b); };
        wanted_.clear();
        if (prefer_touched) {
            for (int k : touched_)
                if (k < lim && ram_ready(k) && score_of(k) >= min_in_score) wanted_.push_back(k);
            const size_t t_keep = std::min(wanted_.size(), cap);
            if (t_keep < wanted_.size()) {
                std::partial_sort(wanted_.begin(), wanted_.begin() + ptrdiff_t(t_keep), wanted_.end(), hotter);
                wanted_.resize(t_keep);
            } else {
                std::sort(wanted_.begin(), wanted_.end(), hotter);
            }
            if (wanted_.size() < cap && turns_ < cfg_.settling) {
                const size_t need = cap - wanted_.size();
                extra_.clear();
                for (int k = 0; k < lim; ++k)
                    if (!seen_[size_t(k)] && ram_ready(k) && score_of(k) >= min_in_score) extra_.push_back(k);
                const size_t e_keep = std::min(extra_.size(), need);
                if (e_keep > 0) {
                    if (e_keep < extra_.size()) std::partial_sort(extra_.begin(), extra_.begin() + ptrdiff_t(e_keep), extra_.end(), hotter);
                    else std::sort(extra_.begin(), extra_.end(), hotter);
                    wanted_.insert(wanted_.end(), extra_.begin(), extra_.begin() + ptrdiff_t(e_keep));
                }
            }
        } else {
            for (int k = 0; k < lim; ++k)
                if (ram_ready(k) && score_of(k) >= min_in_score) wanted_.push_back(k);
            const size_t keep = std::min(wanted_.size(), cap);
            if (keep < wanted_.size()) {
                std::partial_sort(wanted_.begin(), wanted_.begin() + ptrdiff_t(keep), wanted_.end(), hotter);
                wanted_.resize(keep);
            } else {
                std::sort(wanted_.begin(), wanted_.end(), hotter);
            }
        }
        if (wanted_.empty()) return;
        float top_in = 0.f;
        for (int k : wanted_) top_in = std::max(top_in, score_of(k));
        const float mult = float(1.0 + cfg_.margin);
        const float gain = prefer_touched ? cfg_.gain : 0.f, bar = std::min(top_in / mult, top_in - gain);
        coldest_.clear();
        const auto colder = [this](int a, int b) { return score_of(a) < score_of(b); };
        for (int c = 1; c <= cards; ++c) {
            const size_t need_c = std::min(free_[size_t(c - 1)].size(), wanted_.size());
            if (!need_c) continue;
            card_cold_.clear();
            for (int k = 0; k < lim; ++k) {
                if (placed_.card(k) != c || busy_[size_t(k)] || score_of(k) >= bar) continue;
                const int vl = k / experts;
                if (layer_resident_[size_t(vl)] - layer_leaving_[size_t(vl)] <= layer_min_) continue;
                card_cold_.push_back(k);
            }
            const size_t take_c = std::min(card_cold_.size(), need_c * 4);
            if (!take_c) continue;
            if (take_c < card_cold_.size()) std::partial_sort(card_cold_.begin(), card_cold_.begin() + ptrdiff_t(take_c), card_cold_.end(), colder);
            else std::sort(card_cold_.begin(), card_cold_.end(), colder);
            coldest_.insert(coldest_.end(), card_cold_.begin(), card_cold_.begin() + ptrdiff_t(take_c));
        }
        if (coldest_.empty()) return;
        std::sort(coldest_.begin(), coldest_.end(), colder);
        std::vector<Flight*> fresh;
        size_t ci = 0;
        for (int in : wanted_) {
            if (ram_.empty()) break;
            while (ci < coldest_.size()) {
                const int out = coldest_[ci];
                const int c = placed_.card(out);
                const int vl = out / experts;
                if (free_[size_t(c - 1)].empty() || layer_resident_[size_t(vl)] - layer_leaving_[size_t(vl)] <= layer_min_) {
                    ++ci;
                    continue;
                }
                break;
            }
            if (ci >= coldest_.size()) break;
            const int out = coldest_[ci];
            if (score_of(in) <= std::max(score_of(out) * mult, score_of(out) + gain)) continue;
            ++ci;
            const int card = placed_.card(out);
            auto& slots = free_[size_t(card - 1)];
            flights_.push_back(std::make_unique<Flight>(Flight{in, out, card, slots.back(), placed_.home(out).slot, ram_.back(), placed_.ram_slot(in)}));
            slots.pop_back();
            ram_.pop_back();
            busy_[size_t(in)] = busy_[size_t(out)] = 1;
            ++layer_leaving_[size_t(out / experts)];
            fresh.push_back(flights_.back().get());
        }
        send(fresh);
    }

    void swap(const Flight& f, HipEventHandle (&here)[4], HipEventHandle (&there)[4]) {
        const int planes = placed_.planes(), a = f.card - 1, b = f.other - 1;
        HipCopyEngine::StageTicket of[2][4];
        for (int c : {std::min(a, b), std::max(a, b)}) engine_->acquire_stages(c, std::span(of[c == b]).first(size_t(2 * planes)));
        HipCopyEngine::StageTicket *const out = of[0], *const to = out + planes, *const in = of[1], *const back = in + planes;
        for (int p = 0; p < planes; ++p) {
            engine_->submit_d2h(a, out[p].ptr, at(f.card, f.from, p), placed_.plane_bytes(p), here[p]);
            engine_->submit_d2h(b, in[p].ptr, at(f.other, f.home, p), placed_.plane_bytes(p), there[p]);
        }
        for (int p = 0; p < planes; ++p) {
            const size_t bytes = placed_.plane_bytes(p);
            engine_->wait_event(b, there[p]);
            std::memcpy(to[p].ptr, in[p].ptr, bytes);
            engine_->submit_h2d(a, at(f.card, f.to, p), to[p].ptr, bytes, here[2 + p]);
            engine_->wait_event(a, here[p]);
            std::memcpy(back[p].ptr, out[p].ptr, bytes);
            engine_->submit_h2d(b, at(f.other, f.back, p), back[p].ptr, bytes, there[2 + p]);
        }
        for (int p = 0; p < planes; ++p) {
            engine_->wait_event(a, here[2 + p]);
            engine_->wait_event(b, there[2 + p]);
            for (auto* t : {&out[p], &in[p], &to[p], &back[p]}) engine_->release_stage(*t);
        }
    }

    uint8_t* at(int card, int slot, int p) const {
        return static_cast<uint8_t*>(cfg_.pools[size_t(card - 1)][size_t(p)]) + size_t(placed_.seat(card, uint32_t(slot))[size_t(p)]) * placed_.plane_bytes(p);
    }

    HipEventHandle event_for(int c) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto& spare = spare_events_[size_t(c)];
            if (!spare.empty()) {
                HipEventHandle e = spare.back();
                spare.pop_back();
                return e;
            }
        }
        return engine_->create_event(c);
    }

    void fall(Flight& f) {
        const int c = f.card - 1, planes = placed_.planes();
        engine_->acquire_stages(c, std::span(f.fall).first(size_t(planes)));
        for (int p = 0; p < planes; ++p) {
            f.fell[size_t(p)] = event_for(c);
            engine_->submit_d2h(c, f.fall[size_t(p)].ptr, at(f.card, f.from, p), placed_.plane_bytes(p), f.fell[size_t(p)]);
        }
    }

    void undress(Flight& f) {
        uint8_t* home[2] = {};
        const uint8_t* left[2] = {};
        for (int p = 0; p < placed_.planes(); ++p) {
            left[p] = f.fall[size_t(p)].ptr;
            home[p] = placed_.ram_at(f.ram, p);
        }
        copy(cfg_.undress, left, home);
        for (int p = 0; p < placed_.planes(); ++p) engine_->release_stage(f.fall[size_t(p)]);
    }

    void dress(Flight& f) {
        const int c = f.card - 1, planes = placed_.planes();
        engine_->acquire_stages(c, std::span(f.rise).first(size_t(planes)));
        uint8_t* to[2] = {};
        const uint8_t* from[2] = {};
        for (int p = 0; p < planes; ++p) {
            to[p] = f.rise[size_t(p)].ptr;
            from[p] = placed_.ram_at(f.ram_from, p);
        }
        copy(cfg_.dress, from, to);
        for (int p = 0; p < planes; ++p) {
            f.rose[size_t(p)] = event_for(c);
            engine_->submit_h2d(c, at(f.card, f.to, p), to[p], placed_.plane_bytes(p), f.rose[size_t(p)]);
        }
    }

    std::pair<Step, Flight*> next() {
        if (!jobs_.empty()) {
            Flight* f = jobs_.front();
            jobs_.pop_front();
            return {Step::SWAP, f};
        }
        for (Flight* f : air_)
            if (f->down == Flight::ASKED && room_[size_t(f->card - 1)].down > 0) {
                --room_[size_t(f->card - 1)].down;
                f->down = Flight::AT_WORK;
                return {Step::FALL, f};
            }
        for (Flight* f : air_)
            if (f->down == Flight::HERE) {
                f->down = Flight::AT_WORK;
                return {Step::UNDRESS, f};
            }
        for (Flight* f : air_)
            if (f->up == Flight::ASKED && room_[size_t(f->card - 1)].up > 0) {
                --room_[size_t(f->card - 1)].up;
                f->up = Flight::AT_WORK;
                return {Step::DRESS, f};
            }
        return {Step::NONE, nullptr};
    }

    bool look() {
        std::vector<Flight*> falling, rising;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (Flight* f : air_) {
                if (f->down == Flight::SENT) falling.push_back(f);
                if (f->up == Flight::SENT) rising.push_back(f);
            }
        }
        const auto here = [&](const Flight& f, const std::array<HipEventHandle, 2>& e) {
            for (int p = placed_.planes(); p-- > 0;)
                if (!engine_->event_ready(f.card - 1, e[size_t(p)])) return false;
            return true;
        };
        std::erase_if(falling, [&](Flight* f) { return !here(*f, f->fell); });
        std::erase_if(rising, [&](Flight* f) { return !here(*f, f->rose); });
        if (falling.empty() && rising.empty()) {
            for (int i = 0; i < 400; ++i) _mm_pause();
            return false;
        }
        for (Flight* f : rising)
            for (int p = 0; p < placed_.planes(); ++p) engine_->release_stage(f->rise[size_t(p)]);
        std::lock_guard<std::mutex> lk(mu_);
        const double now = ms();
        for (Flight* f : falling) {
            f->down = Flight::HERE;
            spent_.fall += now - f->at_fall;
        }
        for (Flight* f : rising) {
            f->up = Flight::OVER;
            ++room_[size_t(f->card - 1)].up;
            spent_.rise += now - f->at_rise;
            close(f);
        }
        return true;
    }

    void close(Flight* f) {
        if (f->down != Flight::OVER || f->up != Flight::OVER) return;
        auto& spare = spare_events_[size_t(f->card - 1)];
        for (int p = 0; p < placed_.planes(); ++p) {
            spare.push_back(f->fell[size_t(p)]);
            spare.push_back(f->rose[size_t(p)]);
        }
        std::erase(air_, f);
        ++spent_.moves;
        spent_.whole += ms() - f->at_send;
        f->done = true;
        landed_.notify_all();
    }

    void copy(const std::function<void(const uint8_t* const*, uint8_t* const*)>& way, const uint8_t* const (&from)[2], uint8_t* const (&to)[2]) const {
        if (way) return way(from, to);
        for (int p = 0; p < placed_.planes(); ++p) std::memcpy(to[p], from[p], placed_.plane_bytes(p));
    }

    void hand() {
        if (cfg_.affinity) SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(cfg_.affinity));
        std::vector<std::array<HipEventHandle, 4>> events(cfg_.devices.size());
        try {
            for (size_t c = 0; c < events.size(); ++c)
                for (HipEventHandle& e : events[c]) e = engine_->create_event(int(c));
            std::unique_lock<std::mutex> lk(mu_);
            while (!stop_ && why_.empty()) {
                const auto [step, f] = next();
                if (step == Step::NONE) {
                    if (looking_ || std::none_of(air_.begin(), air_.end(), [](const Flight* a) { return a->down == Flight::SENT || a->up == Flight::SENT; })) {
                        cv_.wait(lk);
                        continue;
                    }
                    looking_ = true;
                    lk.unlock();
                    const bool found = look();
                    lk.lock();
                    looking_ = false;
                    if (found) cv_.notify_all();
                    continue;
                }
                lk.unlock();
                const double from = ms();
                if (step == Step::SWAP) {
                    HipEventHandle here[4], there[4];
                    std::copy_n(events[size_t(f->card - 1)].begin(), 4, here);
                    std::copy_n(events[size_t(f->other - 1)].begin(), 4, there);
                    swap(*f, here, there);
                } else if (step == Step::FALL) {
                    fall(*f);
                } else if (step == Step::UNDRESS) {
                    undress(*f);
                } else {
                    dress(*f);
                }
                lk.lock();
                const double to = ms();
                if (step == Step::SWAP) {
                    f->done = true;
                    landed_.notify_all();
                } else if (step == Step::FALL) {
                    f->at_fall = to;
                    f->down = Flight::SENT;
                } else if (step == Step::UNDRESS) {
                    spent_.undress += to - from;
                    f->down = Flight::OVER;
                    ++room_[size_t(f->card - 1)].down;
                    close(f);
                } else {
                    spent_.dress += to - from;
                    f->at_rise = to;
                    f->up = Flight::SENT;
                }
                cv_.notify_all();
            }
        } catch (const std::exception& x) {
            std::lock_guard<std::mutex> lk(mu_);
            why_ = x.what();
            cv_.notify_all();
            landed_.notify_all();
        }
        for (size_t c = 0; c < events.size(); ++c)
            for (HipEventHandle& e : events[c])
                if (e) engine_->destroy_event(int(c), e);
    }

    ExpertPlacement& placed_;
    MoveConfig cfg_;
    std::unique_ptr<HipCopyEngine> engine_;
    std::vector<int> ram_;
    std::vector<std::vector<int>> free_;
    std::vector<float> fast_, rec_;
    std::vector<uint8_t> busy_, seen_, layer_decayed_;
    std::vector<int> layer_resident_, layer_leaving_;
    std::vector<int> touched_, wanted_, extra_, coldest_, card_cold_;
    std::vector<Patch> patches_, pending_patches_;
    std::vector<int> patch_idx_;
    std::vector<std::unique_ptr<Flight>> flights_;
    std::deque<Flight*> jobs_;
    std::vector<Flight*> air_;
    std::vector<Room> room_;
    std::vector<std::vector<HipEventHandle>> spare_events_;
    Spent spent_;
    bool looking_ = false;
    std::vector<std::thread> hands_;
    mutable std::mutex mu_;
    std::condition_variable cv_, landed_;
    std::string why_;
    int64_t moved_ = 0, traded_ = 0;
    int n_ = 0, turns_ = 0, layer_min_ = 0;
    bool stop_ = false, thought_ = false, touched_by_note_ = false;
};

}
