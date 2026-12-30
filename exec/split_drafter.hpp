#pragma once
#include "forge_drafter.hpp"
#include "split_engine.hpp"
#include "../core/split_drafter.cuh"
#include <atomic>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <type_traits>

namespace forge::split::draft {

constexpr int KEPT = 49152, SPARE = 2048, D3 = F3 ? 9216 : 0, D1 = (KEPT + SPARE - D3) / 2, OWN = D1 - SPARE / 2, BEST_OF = 16, TAGS = 5;
static_assert(D1 % 512 == 0 && D3 % 512 == 0 && D1 <= V1 && (!F3 || D3 <= V3));
constexpr int VOCABULARY = 202048;

struct Shelf {
    exec::BufferedSafetensors file;
    struct Held {
        std::vector<uint8_t> codes, scale, offset;
    };
    std::map<std::string, Held> held;
    explicit Shelf(const std::string& path) { file.open(path); }
    static void lay(Plain& to, int row, int col, int cols, const uint8_t* codes, const uint8_t* scale, const uint8_t* offset) {
        for (int s = 0; s < cols / 32; ++s) std::memcpy(to.codes.data() + ((size_t) (col / 32 + s) * to.rows + row) * 16, codes + s * 16, 16);
        for (int g = 0; g < cols / 256; ++g) {
            uint8_t* const at = to.scales.data() + (((size_t) (row / 32) * to.groups() + col / 256 + g) * 32 + row % 32) * 4;
            std::memcpy(at, scale + 2 * g, 2);
            std::memcpy(at + 2, offset + 2 * g, 2);
        }
    }
    void place(Plain& to, int row, int col, const std::string& name, int from_row, int from_col, int rows, int cols) {
        Held& all = held[name];
        if (all.codes.empty()) all = {file.read_bytes(name + ".weight_packed"), file.read_bytes(name + ".weight_scale"), file.read_bytes(name + ".weight_offset")};
        const auto& [codes, scale, offset] = all;
        const size_t wide = file.get(name + ".weight_packed").cols(), groups = file.get(name + ".weight_scale").cols();
        if ((size_t) (from_col + cols) > 2 * wide || (from_row + rows) * wide > codes.size() || groups * 128 != wide) quit(("a drafter matrix has another shape: " + name).c_str());
        for (int r = 0; r < rows; ++r) {
            const size_t f = from_row + r;
            lay(to, row + r, col, cols, codes.data() + f * wide + from_col / 2, scale.data() + (f * groups + from_col / 256) * 2, offset.data() + (f * groups + from_col / 256) * 2);
        }
    }
    void pick(Plain* const (&to)[3], const std::vector<std::pair<int, int>>& where, const std::string& name) const {
        constexpr int RUN = 4096;
        constexpr size_t wide = H / 2, groups = H / 256;
        std::vector<uint8_t> c(RUN * wide), s(RUN * groups * 2), o(RUN * groups * 2);
        for (int from = 0; from < (int) where.size(); from += RUN) {
            const int n = std::min(RUN, (int) where.size() - from);
            file.read_range(name + ".weight_packed", from * wide, c.data(), n * wide);
            file.read_range(name + ".weight_scale", from * groups * 2, s.data(), n * groups * 2);
            file.read_range(name + ".weight_offset", from * groups * 2, o.data(), n * groups * 2);
            for (int i = 0; i < n; ++i) {
                const auto [card, row] = where[from + i];
                if (card >= 0) lay(*to[card], row, 0, H, c.data() + i * wide, s.data() + i * groups * 2, o.data() + i * groups * 2);
            }
        }
    }
};

struct Bend {
    const uint4* w;
    const float *scale, *base;
};
struct Desk {
    Memory mem;
    Side* side = nullptr;
    std::vector<Weights> layer;
    Bend bends[LAYERS_D][2]{};
    Int4 fc{}, ctx{}, head{};
    const float *last = nullptr, *hidden = nullptr, *norms = nullptr, *looking = nullptr;
    float *mask = nullptr, *dyn = nullptr, *wide = nullptr, *scales = nullptr, *kept = nullptr, *looks = nullptr, *seen = nullptr, *loose = nullptr;
    u32 *keys = nullptr, *values = nullptr, *keys_two = nullptr, *values_two = nullptr, *codes = nullptr;
};

__attribute__((target("avx2,fma"))) inline void weigh_books(const uint16_t* book, const float* x, float* to) {
    for (int i = 0; i < SEL; i += 8) {
        const __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (book + i))), 16);
        _mm256_storeu_ps(to + i, _mm256_mul_ps(_mm256_castsi256_ps(w), _mm256_loadu_ps(x + i)));
    }
}
__attribute__((target("avx2,fma"))) inline float dot_book(const uint16_t* book, const float* x) {
    __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < SEL; i += 32)
        for (int k = 0; k < 4; ++k) {
            const __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (book + i + 8 * k))), 16);
            sum[k] = _mm256_fmadd_ps(_mm256_castsi256_ps(w), _mm256_loadu_ps(x + i + 8 * k), sum[k]);
        }
    const __m256 all = _mm256_add_ps(_mm256_add_ps(sum[0], sum[1]), _mm256_add_ps(sum[2], sum[3]));
    const __m128 half = _mm_add_ps(_mm256_castps256_ps128(all), _mm256_extractf128_ps(all, 1)), pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_movehdup_ps(pair)));
}

struct Files {
    std::string drafter, model, order;
    int mask = 201818;
};

struct Box {
    size_t room;
    std::vector<uint8_t> bytes;
    std::function<void(Desk&, void*)> at;
};

struct Kit {
    using Boxes = std::vector<Box>;
    using Rest = std::vector<float>;
    Boxes boxes[3];
    std::vector<int> token[3];
    std::vector<std::pair<int, int>> where;
    std::vector<uint16_t> before, after;

    explicit Kit(const Files& f, int hands = 6) {
        const std::string path = f.drafter + "/model.safetensors";
        Boxes part[LAYERS_D + 1][3], heads[3];
        std::vector<std::function<void()>> jobs{[&] { load_heads(f, heads); }};
        for (int l = 0; l < LAYERS_D; ++l)
            jobs.push_back([&, l] {
                Shelf in(path);
                for (int own = 0; own < (F3 ? 3 : 2); ++own) load_layer(in, part[l][own], own, l);
            });
        jobs.push_back([&] {
            Shelf in(path);
            for (int own = 0; own < 2; ++own) load_context(in, part[LAYERS_D][own], own);
        });
        jobs.push_back([&] {
            Shelf in(path);
            load_books(in);
        });
        std::atomic<size_t> next{0};
        std::vector<std::future<void>> crew;
        for (int h = 0; h < hands; ++h)
            crew.push_back(std::async(std::launch::async, [&] {
                for (size_t i; (i = next.fetch_add(1)) < jobs.size();) jobs[i]();
            }));
        for (std::future<void>& c : crew) c.wait();
        for (std::future<void>& c : crew) c.get();
        for (int own = 0; own < 3; ++own) {
            for (auto& all : part) std::move(all[own].begin(), all[own].end(), std::back_inserter(boxes[own]));
            std::move(heads[own].begin(), heads[own].end(), std::back_inserter(boxes[own]));
        }
    }
    template <class Set> static void pack(Boxes& to, Plain&& p, Set set) {
        to.push_back({p.codes.size(), std::move(p.codes), [set](Desk& d, void* at) { set(d).codes = (const uint4*) at; }});
        to.push_back({p.scales.size(), std::move(p.scales), [set](Desk& d, void* at) { set(d).scales = (const SO*) at; }});
    }
    template <class T, class Set> static void pack(Boxes& to, const std::vector<T>& v, Set set, size_t more = 0) {
        const uint8_t* const from = (const uint8_t*) v.data();
        to.push_back({v.size() * sizeof(T) + more, {from, from + v.size() * sizeof(T)}, [set](Desk& d, void* at) { set(d) = (std::remove_reference_t<decltype(set(d))>) at; }});
    }
    static std::vector<float> half(int own, const std::vector<float>& v, int rows = 1) {
        if ((int) v.size() != rows * H) quit("a drafter vector has another length");
        std::vector<float> part((size_t) rows * HH);
        for (int r = 0; r < rows; ++r) std::memcpy(part.data() + (size_t) r * HH, v.data() + (size_t) r * H + own * HH, HH * 4u);
        return part;
    }
    static void load_bend(Shelf& in, Boxes& to, int own, int l, int which, const std::string& name) {
        const std::vector<float> k = in.file.read_floats(name + ".kernel_projection.weight");
        if (k.size() != (size_t) 2 * ROWS_B * H) quit("a drafter kernel has another shape");
        std::vector<int8_t> q((size_t) ROWS_B * H);
        std::vector<float> scale(ROWS_B);
        for (int r = 0; r < ROWS_B; ++r) {
            const float* const from = k.data() + (size_t) (r / SPANS * 2 * SPANS + own * SPANS + r % SPANS) * H;
            float most = 0;
            for (int c = 0; c < H; ++c) most = std::max(most, std::fabs(from[c]));
            scale[r] = std::max(most / 127.f, 1e-30f);
#if FORGE_FAST_BEND
            for (int s = 0; s < H / 16; ++s) {
                int8_t* const row = q.data() + ((size_t) s * (ROWS_B / 32) + r / 32) * 512 + r % 32 * 16;
                for (int i = 0; i < 16; ++i) row[i] = (int8_t) std::clamp((int) std::lrintf(from[s * 16 + i / 8 * 8 + (i / 4 & 1) + i % 4 * 2] / scale[r]), -127, 127);
            }
#else
            int8_t* const row = q.data() + (size_t) (r / 32) * H * 32 + r % 32 * 16;
            for (int s = 0; s < H / 16; ++s)
                for (int i = 0; i < 16; ++i) row[(size_t) s * 512 + i] = (int8_t) std::clamp((int) std::lrintf(from[s * 16 + i / 8 * 8 + (i / 4 & 1) + i % 4 * 2] / scale[r]), -127, 127);
#endif
        }
        constexpr size_t PAD = FORGE_FAST_BEND ? AHEAD_K * (ROWS_B / 32) * 32 : AHEAD_K * 32;
        pack(to, q, [l, which](Desk& d) -> auto& { return d.bends[l][which].w; }, PAD * sizeof(uint4));
        pack(to, scale, [l, which](Desk& d) -> auto& { return d.bends[l][which].scale; });
        pack(to, half(own, in.file.read_floats(name + ".base_kernel"), 4), [l, which](Desk& d) -> auto& { return d.bends[l][which].base; });
    }
    static void load_layer(Shelf& in, Boxes& to, int own, int l) {
        const std::string at = "layers." + std::to_string(l) + ".", self = at + "self_attn.", mlp = at + "mlp.";
        const int first = own < 2 ? own * F1 : 2 * F1, count = own < 2 ? F1 : F3;
        Plain f(2 * count, H);
        in.place(f, 0, 0, mlp + "gate_proj", first, 0, count, H);
        in.place(f, count, 0, mlp + "up_proj", first, 0, count, H);
        pack(to, std::move(f), [l](Desk& d) -> auto& { return d.layer[l].f; });
        if (own == 2) {
            Plain down(H, F3);
            in.place(down, 0, 0, mlp + "down_proj", 0, 2 * F1, H, F3);
            pack(to, std::move(down), [l](Desk& d) -> auto& { return d.layer[l].d; });
            return;
        }
        Plain down(HH, 2 * F1), a(ROWS_Q, H), o(HH, 2 * HALF_A);
        in.place(down, 0, 0, mlp + "down_proj", own * HH, 0, HH, 2 * F1);
        in.place(a, 0, 0, self + "q_proj", own * HALF_A, 0, HALF_A, H);
        in.place(a, HALF_A, 0, self + "k_proj", own * KV * HD, 0, KV * HD, H);
        in.place(a, HALF_A + KV * HD, 0, self + "v_proj", own * KV * HD, 0, KV * HD, H);
        in.place(o, 0, 0, self + "o_proj", own * HH, 0, HH, 2 * HALF_A);
        pack(to, std::move(down), [l](Desk& d) -> auto& { return d.layer[l].d; });
        pack(to, std::move(a), [l](Desk& d) -> auto& { return d.layer[l].a; });
        pack(to, std::move(o), [l](Desk& d) -> auto& { return d.layer[l].o; });
        pack(to, half(own, in.file.read_floats(at + "input_layernorm.weight")), [l](Desk& d) -> auto& { return d.layer[l].pre; });
        pack(to, half(own, in.file.read_floats(at + "post_attention_layernorm.weight")), [l](Desk& d) -> auto& { return d.layer[l].ffn; });
        load_bend(in, to, own, l, 0, at + "attention_conv");
        load_bend(in, to, own, l, 1, at + "mlp_conv");
    }
    static void load_context(Shelf& in, Boxes& to, int own) {
        std::vector<float> norms;
        for (int l = 0; l < LAYERS_D; ++l)
            for (const char* which : {"q_norm", "k_norm"}) {
                const std::vector<float> v = in.file.read_floats("layers." + std::to_string(l) + ".self_attn." + which + ".weight");
                if ((int) v.size() != HD) quit("a drafter head norm has another length");
                norms.insert(norms.end(), v.begin(), v.end());
            }
        const std::vector<float> look = in.file.read_floats("candidate_selector.hidden_projection.weight");
        if (look.size() != (size_t) SEL * H) quit("the selector has another shape");
        Plain fc(H, ROOTS * HH), ctx(ROWS_C, H);
        for (int t = 0; t < ROOTS; ++t) in.place(fc, 0, t * HH, "fc", 0, t * H + own * HH, H, HH);
        for (int l = 0; l < LAYERS_D; ++l) {
            const std::string self = "layers." + std::to_string(l) + ".self_attn.";
            in.place(ctx, 2 * l * KV * HD, 0, self + "k_proj", own * KV * HD, 0, KV * HD, H);
            in.place(ctx, (2 * l + 1) * KV * HD, 0, self + "v_proj", own * KV * HD, 0, KV * HD, H);
        }
        pack(to, std::move(fc), [](Desk& d) -> auto& { return d.fc; });
        pack(to, std::move(ctx), [](Desk& d) -> auto& { return d.ctx; });
        pack(to, norms, [](Desk& d) -> auto& { return d.norms; });
        pack(to, half(own, in.file.read_floats("norm.weight")), [](Desk& d) -> auto& { return d.last; });
        pack(to, half(own, in.file.read_floats("hidden_norm.weight")), [](Desk& d) -> auto& { return d.hidden; });
        std::vector<float> w((size_t) SEL * HH);
        for (int r = 0; r < SEL; ++r)
            for (int c = 0; c < HH; ++c) w[((size_t) (r / 32) * HH + c) * 32 + r % 32] = look[(size_t) r * H + own * HH + c];
        w.resize(w.size() + 8 * 32);
        pack(to, w, [](Desk& d) -> auto& { return d.looking; });
    }
    void load_heads(const Files& f, Boxes (&to)[3]) {
        std::vector<int> order(VOCABULARY);
        std::ifstream in(f.order, std::ios::binary);
        if (!in.read((char*) order.data(), order.size() * 4)) quit("the drafter's vocabulary order is missing");
        where.assign(VOCABULARY, {-1, 0});
        for (int c = 0; c < 2; ++c) {
            token[c].assign(order.begin() + c * OWN, order.begin() + (c + 1) * OWN);
            token[c].insert(token[c].end(), order.begin() + KEPT + c * SPARE / 2, order.begin() + KEPT + (c + 1) * SPARE / 2);
        }
        token[2].assign(order.begin() + 2 * OWN, order.begin() + KEPT);
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < (int) token[c].size(); ++r) where[token[c][r]] = {c, r};
        std::vector<Plain> heads{{D1, H}, {D1, H}, {D3, H}};
        Shelf(f.model + "/model-00001-of-00004.safetensors").pick({&heads[0], &heads[1], &heads[2]}, where, "lm_head");
        for (int own = 0; own < (F3 ? 3 : 2); ++own) pack(to[own], std::move(heads[own]), [](Desk& d) -> auto& { return d.head; });
    }
    void load_books(Shelf& in) {
        for (auto [to, name] : {std::pair{&before, "predecessor"}, std::pair{&after, "successor"}}) {
            const std::vector<uint8_t> raw = in.file.read_bytes(std::string("candidate_selector.") + name + "_codebook");
            if (raw.size() != (size_t) VOCABULARY * SEL * 2) quit("a selector codebook has another length");
            to->resize(raw.size() / 2);
            std::memcpy(to->data(), raw.data(), raw.size());
        }
    }
};

struct Kits {
    static inline std::mutex door;
    static inline std::string whose;
    static inline std::future<Kit>& coming = *new std::future<Kit>;
    static std::string name(const Files& f) { return f.drafter + "|" + f.model + "|" + f.order; }
    static void begin(const Files& f) {
        const std::lock_guard<std::mutex> hold(door);
        if (coming.valid()) return;
        whose = name(f);
        coming = std::async(std::launch::async, [f] { return Kit(f); });
    }
    static Kit take(const Files& f) {
        std::future<Kit> mine;
        {
            const std::lock_guard<std::mutex> hold(door);
            if (coming.valid() && whose == name(f)) mine = std::move(coming);
        }
        return mine.valid() ? mine.get() : Kit(f);
    }
};

struct Drafter {
    Desk desk[3];
    std::vector<Desk*> pair, every;
    Side* sides[2];
    Side* third;
    std::vector<Side*> all;
    std::function<void(int, float*)> embed;
    std::function<u32(u32)> reserve;
    Shelf target;
    std::vector<uint16_t> before, after;
    std::vector<int> token[3];
    std::vector<std::pair<int, int>> where;
    int added = 0, anchor_token = 0;
    exec::WindowTracker window{WIN}, window_two{WIN};
    int cut = 0, anchor_two = 0;
    float *din = nullptr;
    u32 *ask = nullptr, *straight = nullptr;
    uint8_t *slips = nullptr;
    u32 epoch = 0, oldest = 0;
    static constexpr int SAY_RING = 256;
    u32* say = nullptr;
    int say_slot = 0, say_pending = 0;
    bool foreseen = false;
#ifndef FORGE_LANES
    Ahead* ahead = nullptr;
#endif
    ForgeDrafterStats stats{};

    static double clock() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    Drafter(Side& hub, Side& twin, Side* third_, const Files& f, std::function<void(int, float*)> embed_, std::function<u32(u32)> reserve_)
        : sides{&hub, &twin}, third(third_), all{&hub, &twin}, embed(std::move(embed_)), reserve(std::move(reserve_)), target(f.model + "/model-00001-of-00004.safetensors") {
        if (third) all.push_back(third);
        if (F3 && !third) quit("this build wants the third card");
        for (Side* s : all) {
            Desk& d = desk[s->own];
            d.side = s;
#ifndef FORGE_LANES
            d.mem.card = s->mem.card;
#endif
            every.push_back(&d);
            if (s->own < 2) pair.push_back(&d);
        }
        Kit kit = Kits::take(f);
        std::vector<std::future<void>> loads;
        for (Desk* d : every)
            loads.push_back(std::async(std::launch::async, [d, &kit] {
                d->layer.resize(LAYERS_D);
                for (Box& b : kit.boxes[d->side->own]) {
                    uint8_t* const to = d->mem.get<uint8_t>(b.room);
                    d->mem.put(to, b.bytes.data(), b.bytes.size());
                    b.at(*d, to);
                    b.bytes = {};
                }
            }));
        for (std::future<void>& load : loads) load.get();
        std::move(kit.token, kit.token + 3, token);
        where = std::move(kit.where);
        before = std::move(kit.before);
        after = std::move(kit.after);
        room(f.mask);
    }

    const float* half_of(Desk& d, const std::vector<float>& v, int rows = 1) {
        if ((int) v.size() != rows * H) quit("a drafter vector has another length");
        std::vector<float> part((size_t) rows * HH);
        for (int r = 0; r < rows; ++r) std::memcpy(part.data() + (size_t) r * HH, v.data() + (size_t) r * H + d.side->own * HH, HH * 4u);
        float* const to = d.mem.get<float>(part.size());
        d.mem.put(to, part.data(), part.size() * 4);
        return to;
    }
    void room(int mask) {
        Memory& m = desk[0].mem;
        din = m.shared<float>(2 * H);
        ask = m.shared<u32>(ASK_WORDS);
        straight = m.shared<u32>(B);
        say = m.shared<u32>(SAY_RING * ORDER_WORDS);
        for (int i = 0; i < B; ++i) straight[i] = i;
        slips = m.shared<uint8_t>((size_t) SLIP_ROWS * (SLIP_CODES * 16 + SLIP_SCALES * 4 + 4));
        std::vector<float> e(H);
        embed(mask, e.data());
        for (Desk* d : pair) {
            d->mask = const_cast<float*>(half_of(*d, e));
            d->dyn = d->mem.get<float>((size_t) PARTS_B * B * ROWS_B);
            d->wide = d->mem.get<float>((size_t) ROOTS * B * H);
            d->scales = d->mem.get<float>(ROOTS * WIDE);
            d->kept = d->mem.get<float>((size_t) B * HH);
            d->looks = d->mem.get<float>((size_t) PARTS_L * B * SEL);
            d->seen = d->mem.shared<float>(B * SEL);
            d->codes = d->mem.get<u32>(Part<ROOTS * HH>::WORDS);
            d->keys = d->keys_two = d->mem.get<u32>((size_t) LAYERS_D * KV * HOLD);
            d->values = d->values_two = d->mem.get<u32>((size_t) LAYERS_D * KV * HOLD);
            d->loose = d->mem.get<float>((size_t) B * ROOTS * HH);
        }
        flush();
    }
    void flush() {
        for (Side* s : all) {
#ifndef FORGE_LANES
            ok(s->run.status);
            s->mem.here();
            (void) hipStreamQuery(s->run.stream);
#else
            (void) s;
#endif
        }
    }
    void settle_pair() {
#ifndef FORGE_LANES
        for (Desk* d : pair) {
            d->side->mem.here();
            ok(hipStreamSynchronize(d->side->run.stream));
        }
#endif
        say_pending = 0;
    }
    void settle() {
#ifndef FORGE_LANES
        for (Side* s : all) {
            s->mem.here();
            ok(hipStreamSynchronize(s->run.stream));
        }
#endif
        say_pending = 0;
    }

    void context(int first, int count, const u32* rows, bool given, int other_from = 0, int other_first = 0) {
        if (foreseen) oldest = 0;
        foreseen = false;
        if (say_pending >= SAY_RING) settle_pair();
        u32* const s_at = say + (size_t) say_slot * ORDER_WORDS;
        say_slot = (say_slot + 1) % SAY_RING;
        ++say_pending;
        s_at[FIRST_ROW] = first;
        s_at[TAPPED_ROWS] = count;
        s_at[OTHER_FROM] = other_from;
        s_at[OTHER_FIRST] = other_first;
        _mm_sfence();
        for (Desk* d : pair) {
#ifndef FORGE_LANES
            d->side->run.status = hipSuccess;
#endif
            d->side->go(1, 64, bring, s_at, d->side->order, ORDER_WORDS);
        }
        take_in(rows, given);
        flush();
        took(first, count, other_from, other_first);
    }
    void took(int first, int count, int other_from, int other_first) {
        window.record_put(first, other_from ? other_from : count);
        if (other_from) window_two.record_put(other_first, count - other_from);
    }
    void take_in(const u32* rows, bool given) {
        const u32 tag = reserve(2);
        if (!tag) quit("no tags left between the cards");
        if (!oldest) oldest = tag;
        for (Desk* d : pair) {
            Side& s = *d->side;
            for (int from = 0; from < B; from += WIDE) {
                s.go(WIDE * ROOTS, 256, etch, given ? d->loose : s.taps, rows, d->codes, d->scales, from, s.order);
                s.go((H / 32 * ROOTS + 7) / 8, 256, weigh, d->fc.codes, d->fc.scales, d->codes, d->scales, d->wide, from, s.order);
            }
        }
        const auto met = [&]<int STAGE>(int groups) {
            for (Desk* d : pair) {
                Side& s = *d->side;
                s.go(groups, 256, meet<STAGE>, d->wide, d->hidden, s.xf, s.tx + AT_XD, s.rx + AT_XD, s.rx_stop, s.tx_stop, s.ledger, tag, tag, s.own, s.order);
            }
        };
#ifdef FORGE_LANES
        met.template operator()<FIRST>(B);
        met.template operator()<SECOND>(B);
#else
        met.template operator()<WHOLE>(2 * B);
#endif
        Pass{{sides[0], sides[1]}, 0, tag, false}.multiply<ROWS_C, H, PARTS_C, true>("context", [this](Side& s) -> const Int4& { return desk[s.own].ctx; }, &Side::xf, [](Side& s) { return s.raw; }, AT_XF, tag + 1);
        for (Desk* d : pair) d->side->go((B * ROWS_C / HD + 7) / 8, 256, file<PARTS_C>, d->side->raw, d->side->inc, d->norms, d->keys, d->values, d->keys_two, d->values_two, d->side->order);
    }
#ifndef FORGE_LANES
    void foresee(const u32* rows) {
        oldest = 0;
        foreseen = true;
        take_in(rows, false);
        for (Side* s : all) {
            if (s->own == 2) s->run.status = hipSuccess;
            ahead->shut(*s, 1);
        }
        draft(false);
    }
#endif
    void put(int first, int count, const float* taps) {
        const double from = clock();
        if (count < 1 || count > B) throw std::invalid_argument("the drafter takes 1 to 16 rows at a time");
#ifndef FORGE_LANES
        if (ahead) ahead->stand_down();
#endif
        std::vector<float> part((size_t) count * ROOTS * HH);
        for (Desk* d : pair) {
            for (int i = 0; i < count * ROOTS; ++i) std::memcpy(part.data() + (size_t) i * HH, taps + (size_t) i * H + d->side->own * HH, HH * 4u);
            d->mem.put(d->loose, part.data(), part.size() * 4);
        }
        context(first, count, straight, true);
        settle_pair();
        ++stats.ctx_put_calls;
        stats.ctx_put_ms += 1e3 * (clock() - from);
    }
    void put_rows(int first, int count, const u32* rows, bool wait, int other_from = 0, int other_first = 0) {
        const double from = clock();
        if (count < 1 || count > B) throw std::invalid_argument("the drafter takes 1 to 16 rows at a time");
#ifndef FORGE_LANES
        if (ahead && ahead->ready(wait ? Ahead::IDLE : Ahead::WAITING)) {
            ahead->say[FIRST_ROW] = first;
            ahead->say[TAPPED_ROWS] = count;
            ahead->say[OTHER_FROM] = other_from;
            ahead->say[OTHER_FIRST] = other_first;
            ahead->open(0);
            ahead->stage = Ahead::READING;
            took(first, count, other_from, other_first);
        } else
#endif
            context(first, count, rows, false, other_from, other_first);
        if (wait) settle_pair();
        ++stats.ctx_put_calls;
        stats.ctx_put_ms += 1e3 * (clock() - from);
    }

    void twist(int l, int which, const float* Weights::*pre, u32 tag) {
#ifdef FORGE_LANES
        for (Side* s : sides) s->go(TAKERS, 256, give<H>, s->xa, s->tx + AT_XA, tag, s->own);
#endif
        for (Desk* d : pair) {
            Side& s = *d->side;
#ifdef FORGE_LANES
            V* const tx = nullptr;
#else
            V* const tx = s.tx + AT_XA;
#endif
            const Bend& k = d->bends[l][which];
            s.taken += TAKERS;
            s.go(2 * TAKERS + (ROWS_B / 32 * PARTS_B + 7) / 8, 256, bend<PARTS_B>, k.w, k.scale, s.xa, d->dyn, tx, s.rx + AT_XA, s.rx_stop, s.tx_stop, s.ledger, s.ready, s.taken, epoch, tag, s.own);
            s.mark("bend");
            s.go(B, 256, lean<PARTS_B>, s.res, d->layer[l].*pre, k.base, d->dyn, s.xa, s.xf, s.own, cut);
            s.mark("lean");
        }
    }
    static constexpr int FRESH = WIN / BLOCK, CUT_AT = FORGE_HIP_CUT;
    void attend(Desk& d, int l) {
        Side& s = *d.side;
        const size_t first = (size_t) l * KV * HOLD;
        u32 *const keys = d.keys + first, *const values = d.values + first;
        s.go((B * UNITS + 7) / 8, 256, aim<PARTS_Q>, s.raw, s.inc, d.norms + 2 * l * HD, s.q, keys, values, s.ask);
        s.go((QH * (FRESH + 1) + 7) / 8, 256, cut ? score<KV, CUT_AT> : score<KV, 0>, s.q, keys, d.keys_two + first, s.weights, s.tops, s.sums, s.ask, WIN, WIN, FRESH);
        s.go((QH * MOST_CHUNKS * (B / MIX_ROWS) + 7) / 8, 256, cut ? mix<KV, CUT_AT> : mix<KV, 0>, values, d.values_two + first, s.weights, s.tops, s.sums, s.part, s.total, s.ask, FRESH);
        s.go(B, 512, finish<PARTS_Q, false>, s.part, s.total, s.raw, s.xo + s.own * Half<2 * HALF_A>::WORDS, s.ask);
        s.mark("attention");
    }
    void place(int from, int to, int anchor, const exec::WindowTracker& seen) {
        for (int b = from; b < to; ++b) {
            ask[AT_POS + b] = anchor + b - from;
            ask[AT_KIN + b] = (1u << to) - (1u << from);
            ask[AT_FROM + b] = seen.jmin();
        }
    }
    void submit_two(int anchor, int tok, int other, int other_tok) {
        if (!cut) throw std::logic_error("the drafter holds one chat now");
        const double from = clock();
        anchor_two = other_tok;
        embed(other_tok, din + H);
        place(cut, B, other, window_two);
        ask[AT_FILLED_TWO] = other;
        start(anchor, tok, std::max(anchor, other), cut, from);
    }
    void submit(int anchor, int tok) {
        if (cut) throw std::logic_error("the drafter holds two chats now");
        start(anchor, tok, anchor, B, clock());
    }
    void start(int anchor, int tok, int longest, int rows, double from) {
#ifndef FORGE_LANES
        const bool queued = ahead && ahead->ready(Ahead::READING);
#endif
        anchor_token = tok;
        embed(tok, din);
        place(0, rows, anchor, window);
        const int past = std::min((longest + BLOCK - 1) / BLOCK, FRESH);
        ask[AT_FILLED] = anchor;
        ask[AT_PAST] = past;
        ask[AT_CHUNKS] = std::clamp((past + 1) / 4, 1, MOST_CHUNKS);
        _mm_sfence();
        const double said = clock();
        stats.draft_embed_ms += 1e3 * (said - from);
#ifndef FORGE_LANES
        if (queued) {
            ahead->open(0);
            ahead->open(1);
            ahead->stage = Ahead::FLYING;
            return;
        }
        for (Side* s : all) s->run.status = hipSuccess;
#endif
        if (foreseen) oldest = 0;
        foreseen = false;
        draft(true);
        stats.draft_launch_ms += 1e3 * (clock() - said);
    }
    void draft(bool early) {
        epoch = reserve(LAYERS_D * TAGS + 1);
        if (!epoch) quit("no tags left between the cards");
        if (!oldest) oldest = epoch;
        Pass p{{sides[0], sides[1]}, 0, epoch, false, third};
        for (Desk* d : every) d->side->mark("draft");
        for (Desk* d : pair) {
            Side& s = *d->side;
            s.go(1, 64, bring, ask, s.ask, ASK_WORDS);
            s.go((B * HH / 4 + 255) / 256, 256, begin, din + s.own * HH, d->mask, s.res, din + H + s.own * HH, cut);
            s.go(B, 256, lift<0, 1, false>, s.res, nullptr, d->layer[0].pre, nullptr, nullptr, s.xa, nullptr, s.own, cut);
            s.mark("open");
        }
        for (int l = 0; l < LAYERS_D; ++l) {
            const u32 tag = epoch + l * TAGS;
            const auto of = [this, l](Int4 Weights::*w) { return [this, l, w](Side& s) -> const Int4& { return desk[s.own].layer[l].*w; }; };
            const auto part = [](float* Side::*to) { return [to](Side& s) { return s.*to; }; };
            twist(l, 0, &Weights::pre, tag);
            p.multiply<ROWS_Q, H, PARTS_Q, false>("Q", of(&Weights::a), &Side::xf, part(&Side::raw), AT_XF, tag + 1);
            for (Desk* d : pair) attend(*d, l);
            p.multiply<HH, 2 * HALF_A, PARTS_O, false>("O", of(&Weights::o), &Side::xo, part(&Side::oo), AT_XO, tag + 2);
            for (Desk* d : pair) {
                Side& s = *d->side;
                s.go(B, 256, lift<PARTS_O, PARTS_B, false>, s.res, s.oo, d->layer[l].ffn, d->bends[l][0].base, d->dyn, s.xa, nullptr, s.own, cut);
                s.mark("lift");
            }
            twist(l, 1, &Weights::ffn, tag + 3);
            p.multiply<2 * F1, H, 1, false, false, F3 ? OUTWARD : NOBODY>("F", of(&Weights::f), &Side::xf, part(&Side::of), AT_XF, tag + 4);
            p.feed<false>([this, l](Side& s) -> const Weights& { return desk[s.own].layer[l]; }, tag + 4);
            for (Side* s : sides) {
                s->go(B, 512, swiglu<F1>, s->of, s->xd + s->own * Part<F1>::WORDS);
                s->mark("swiglu");
            }
            p.multiply<HH, 2 * F1, PARTS_D, false, false, F3 ? SUMMED : NOBODY>("D", of(&Weights::d), &Side::xd, part(&Side::od), AT_XD, tag + 4);
            for (Desk* d : pair) {
                Side& s = *d->side;
                const bool last = l + 1 == LAYERS_D;
                s.go(B, 256, last ? lift<PARTS_D + (F3 > 0), PARTS_B, true> : lift<PARTS_D + (F3 > 0), PARTS_B, false>, s.res, s.od, last ? d->last : d->layer[l + 1].pre, d->bends[l][1].base, d->dyn, s.xa, d->kept, s.own, cut);
                s.mark("lift");
            }
            if (early && !l) flush();
        }
        tell(p);
        flush();
    }
    void tell(Pass& p) {
        const u32 tag = epoch + LAYERS_D * TAGS;
        p.multiply<D1, H, 1, true, false, F3 ? OUTWARD : NOBODY>("head", [this](Side& s) -> const Int4& { return desk[s.own].head; }, &Side::xa, [](Side& s) { return s.logits; }, AT_XA, tag);
        if constexpr (F3 > 0) {
            Side& s = *third;
            s.taken += TAKERS;
            s.go(2 * TAKERS + (D3 / 32 + 7) / 8, 256, far_product<D3, H>, desk[2].head.codes, desk[2].head.scales, s.xf, s.logits, s.away + FAR_X[0], s.away + FAR_X[1], s.far_rx_stop, s.far_tx_stop, s.ledger, s.ready, s.taken, epoch, tag);
            s.mark("head");
        }
        for (Desk* d : pair) {
            Side& s = *d->side;
            s.go(PARTS_L, 256, look, d->looking, d->kept, d->looks);
            s.go(B, 256, gather, d->looks, s.xa, d->seen, s.own);
            s.mark("look");
        }
        for (Side* s : all) {
            p.rank(*s, s->own < 2 ? D1 : D3, BEST_OF, 64);
            s->mark("pick");
            p.sign_off(*s);
        }
    }
    void collect(ForgeHipDraftOut& r) {
        const double from = clock();
#ifndef FORGE_LANES
        const bool flown = ahead && ahead->stage == Ahead::FLYING;
        if (flown) ahead->swap();
        until_done(all, epoch);
        if (flown) {
            ahead->swap();
            ahead->stage = Ahead::IDLE;
        }
#endif
        for (const Side* s : all) {
            const volatile u32* const note = s->told;
            if (note[0] && note[0] >= oldest && note[0] <= epoch) throw std::runtime_error("the drafter lost a hand-off on card " + std::to_string(s->own) + ": reason " + std::to_string(note[1]) + ", step " + std::to_string(note[2] - epoch) + ", site " + std::to_string(note[3]));
            if (note[4 + LATE]) throw std::runtime_error("a product of the drafter waited in vain for its other half");
        }
        oldest = 0;
        const double done = clock();
        stats.draft_wait_ms += 1e3 * (done - from);
        std::memset(&r, 0, sizeof r);
        r.top_k = BEST_OF;
        r.rows = B;
        int last = r.path[0] = anchor_token;
        for (int b = 1; b < B; ++b) {
            if (cut && b == cut) {
                last = r.path[b] = anchor_two;
                continue;
            }
            std::pair<float, int> found[3 * RANKED];
            int n = 0;
            for (const Side* s : all)
                for (u32 i = 0; i < std::min(s->ranked[b], (u32) RANKED); ++i) {
                    const int t = token[s->own][s->ranked_ids[b * RANKED + i]];
                    if (t >= 0) found[n++] = {-s->ranked_values[b * RANKED + i], t};
                }
            const int take = std::min(n, BEST_OF);
            std::partial_sort(found, found + take, found + n);
            for (int k = 0; k < SEL; ++k) r.hp[b][k] = desk[0].seen[b * SEL + k] + desk[1].seen[b * SEL + k];
            float x[SEL];
            weigh_books(before.data() + (size_t) last * SEL, r.hp[b], x);
            int best = 0;
            for (int i = 0; i < BEST_OF; ++i) {
                r.cand[b][i] = i < take ? found[i].second : 0;
                r.unary[b][i] = i < take ? -found[i].first : kBlind;
                r.score[b][i] = i < take ? r.unary[b][i] + dot_book(after.data() + (size_t) r.cand[b][i] * SEL, x) : kBlind;
                if (r.score[b][i] > r.score[b][best]) best = i;
            }
            r.pick[b] = best;
            r.path[b] = last = r.cand[b][best];
        }
        ++stats.draft_calls;
        stats.draft_host_ms += 1e3 * (clock() - done);
    }
    void compare(int last, const int* cand, const float* hp, float* to) {
        const double from = clock();
        float x[SEL];
        weigh_books(before.data() + (size_t) last * SEL, hp, x);
        for (int i = 0; i < BEST_OF; ++i) to[i] = dot_book(after.data() + (size_t) std::clamp(cand[i], 0, VOCABULARY - 1) * SEL, x);
        stats.pair_ms += 1e3 * (clock() - from);
    }
    void add(const int* toks, int count) {
        const double from = clock();
        std::vector<int> fresh[2];
        for (int i = 0; i < count && added < SPARE; ++i) {
            const int t = toks[i];
            if (t < 0 || t >= VOCABULARY || (where[t].first >= 0 && !(where[t].first < 2 && where[t].second >= OWN))) continue;
            const int c = added % 2, r = OWN + added / 2;
            if (where[t].first >= 0) {
                if (where[t].second - OWN < (added + 1 - where[t].first) / 2) continue;
                token[where[t].first][where[t].second] = -1;
                where[t] = {-1, 0};
            }
            const int out = token[c][r];
            if (out >= 0 && where[out] == std::pair{c, r}) where[out] = {-1, 0};
            token[c][r] = t;
            where[t] = {c, r};
            fresh[c].push_back(r);
            ++added;
        }
        for (int c = 0; c < 2; ++c) {
            Side& s = *sides[c];
            uint4* const codes = (uint4*) slips;
            u32 *const scales = (u32*) (slips + (size_t) SLIP_ROWS * SLIP_CODES * 16), *const at = scales + SLIP_ROWS * SLIP_SCALES;
            for (size_t i = 0; i < fresh[c].size(); i += SLIP_ROWS) {
                const int n = (int) std::min(fresh[c].size() - i, (size_t) SLIP_ROWS);
                for (int k = 0; k < n; ++k) {
                    const int r = fresh[c][i + k];
                    const uint64_t t = token[c][r];
                    uint16_t scale[SLIP_SCALES], offset[SLIP_SCALES];
                    target.file.read_range("lm_head.weight_packed", t * (H / 2), codes + (size_t) k * SLIP_CODES, H / 2);
                    target.file.read_range("lm_head.weight_scale", t * sizeof scale, scale, sizeof scale);
                    target.file.read_range("lm_head.weight_offset", t * sizeof offset, offset, sizeof offset);
                    for (int g = 0; g < SLIP_SCALES; ++g) scales[k * SLIP_SCALES + g] = scale[g] | (u32) offset[g] << 16;
                    at[k] = r;
                }
                _mm_sfence();
                s.go((n * SLIP_CODES + 255) / 256, 256, slip, codes, scales, at, const_cast<uint4*>(desk[c].head.codes), (u32*) const_cast<SO*>(desk[c].head.scales), D1, n);
#ifndef FORGE_LANES
                ok(s.run.status);
                s.mem.here();
                ok(hipStreamSynchronize(s.run.stream));
#endif
            }
        }
        if (!fresh[0].empty() || !fresh[1].empty()) ++stats.head_adds;
        stats.head_add_ms += 1e3 * (clock() - from);
    }
};

}
