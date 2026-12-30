#pragma once

namespace forge::mistral_dll {

using forge::ops::Act;
using forge::ops::Bf16Rows;
using forge::ops::ChunkHead;
using forge::ops::ChunkRun;
using forge::ops::E4m3Rows;
using forge::ops::LaneReader;
using forge::ops::chunk_runs;
using forge::ops::chunk_sets;
using forge::ops::chunk_tiles;
using forge::ops::half_words;
using forge::ops::k_chunk_down;
using forge::ops::k_chunk_gemm;
using forge::ops::k_chunk_gather;
using forge::ops::k_chunk_group;
using forge::ops::k_chunk_sum;
using forge::ops::k_chunk_up;
using forge::ops::k_half_rows;

constexpr int kPairWindow = 8192;
constexpr int kSelRows = 1024;

struct HalfImage {
    u32* w = nullptr;
    float* inv = nullptr;
};

struct ChunkSpace {
    float *arena = nullptr, *image = nullptr;
    float *R = nullptr, *xa = nullptr, *rx = nullptr, *u = nullptr, *sh = nullptr;
    float *gdv = nullptr, *lat = nullptr, *moe_out = nullptr, *moe_rx = nullptr, *moe_sum = nullptr, *ones = nullptr;
    float *kv = nullptr, *iqv = nullptr, *ikwv = nullptr, *iknv = nullptr, *o = nullptr;
    int *sel = nullptr, *nsel = nullptr;
    u32 *xa_wire = nullptr, *moe_wire = nullptr, *o_wire = nullptr, *ent = nullptr, *at = nullptr, *held = nullptr;
    ChunkHead* head = nullptr;
    ChunkRun* runs = nullptr;
    size_t arena_words = 0, image_words = 0;
};

struct ChunkHostWire {
    float *emb = nullptr, *weight = nullptr, *lat = nullptr, *cold = nullptr, *part = nullptr;
    u32 *pick = nullptr, *part_flag = nullptr;
};

struct ChunkDraft {
    const LaneMat* lane_in = nullptr;
    const u32 *lin = nullptr, *lin_s = nullptr, *pages = nullptr;
    const float *norm_e = nullptr, *norm_h = nullptr, *attn_norm = nullptr;
    const BlockWeights* w = nullptr;
};

struct ChunkReader {
    int most = 0;
    std::vector<Side*> sides;
    ChunkSpace space[3];
    ChunkHostWire host, seen[3];
    struct Words {
        float *at = nullptr, *dev = nullptr;
        std::vector<int32_t> ids;
    } words[2];
    struct State {
        float *at = nullptr, *dev = nullptr;
    } state[2];
    int state_pos = 0;
    forge::relay::Relay relay;
    forge::ExpertRing* ring = nullptr;
    u32* pool[3][2] = {};

    static size_t image_words_of(int cols, int T) { return half_words(cols, T) + static_cast<size_t>(T); }
    static HalfImage image_at(void* at, int cols, int T) {
        u32* w = static_cast<u32*>(at);
        return {w, reinterpret_cast<float*>(w + half_words(cols, T))};
    }
    static size_t moe_wire_words(int T) { return image_words_of(kLatent, T) + static_cast<size_t>(T) * 2u * static_cast<size_t>(kTopK); }
    static size_t expert_words() { return half_words(kExpHidden, kPairWindow) + static_cast<size_t>(kPairWindow) * static_cast<size_t>(kLatent); }

    bool read_v19 = false, page_scores = true, wide_lanes = true, gate_input = false;
    int carry = 0;
    bool turns = false;
    struct Parcel {
        Post post{};
        u32 groups = 0;
    } parcel[3];
    double gate_ms = 0.0;
    static constexpr int kParSelRows = 128;
    static constexpr size_t kParSelWords = static_cast<size_t>(kParSelRows) * (256u + 8u + 2u * static_cast<size_t>(forge::mistral::ops::kIdxBandCap));

    static size_t hub_bytes(int T) {
        const size_t t = static_cast<size_t>(T);
        const size_t arena = std::max({expert_words(), t * static_cast<size_t>(kFfnHidden), t * 8192u + kParSelWords});
        const size_t rows = t * static_cast<size_t>(kRes + 4 * kDim + 5 * kLatent + kExperts + 512 + 512 + 260 + kDim / 2 + kGdpHubHeads * kGdpVDim);
        return 4u * (arena + image_words_of(kFfnHidden, T) + rows + static_cast<size_t>(kSelRows) * static_cast<size_t>(kIdxTopK)) + 4u * 4u * image_words_of(kDim, T);
    }

    void open(std::span<Side* const> cards, int T, const size_t (&state_words)[2]) {
        most = T;
        sides.assign(cards.begin(), cards.end());
        const size_t t = static_cast<size_t>(T);
        for (size_t i = 0; i < sides.size(); ++i) {
            Memory& m = sides[i]->mem;
            ChunkSpace& c = space[i];
            c.arena_words = std::max({expert_words(), t * static_cast<size_t>(i == 0 ? kFfnHidden : sides[i]->gdp_nh * kGdpRows), i == 0 ? t * 8192u + kParSelWords : size_t{0}});
            c.image_words = std::max(i == 0 ? image_words_of(kFfnHidden, T) : size_t{0}, half_words(kLatent, kPairWindow + forge::ops::kChunkTile));
            c.arena = m.get<float>(c.arena_words);
            c.image = m.get<float>(c.image_words);
            c.moe_wire = m.get<u32>(moe_wire_words(T));
            c.moe_out = m.get<float>(t * static_cast<size_t>(kLatent));
            c.lat = m.get<float>(t * static_cast<size_t>(kLatent));
            c.ent = m.get<u32>(t * static_cast<size_t>(kTopK));
            c.at = m.get<u32>(t * static_cast<size_t>(kTopK));
            c.held = m.get<u32>(static_cast<size_t>(kExperts) * 2u);
            c.head = m.get<ChunkHead>(1);
            c.runs = m.get<ChunkRun>(static_cast<size_t>(chunk_runs(kExperts, T * kTopK) + forge::ops::kChunkWindows));
            if (i == 2) continue;
            c.xa_wire = m.get<u32>(image_words_of(kDim, T));
            c.o = m.get<float>(t * static_cast<size_t>(sides[i]->gdp_nh * kGdpVDim));
            c.o_wire = m.get<u32>(image_words_of(kGdpTwinHeads * kGdpVDim, T));
        }
        Memory& m = sides[0]->mem;
        ChunkSpace& c = space[0];
        c.R = m.get<float>(t * static_cast<size_t>(kRes));
        c.xa = m.get<float>(t * static_cast<size_t>(kDim));
        c.rx = m.get<float>(2 * t * static_cast<size_t>(kDim));
        c.u = m.get<float>(t * static_cast<size_t>(kDim));
        c.sh = c.rx + t * static_cast<size_t>(kDim);
        c.gdv = m.get<float>(t * static_cast<size_t>(kExperts));
        c.moe_rx = m.get<float>(t * static_cast<size_t>(kLatent));
        c.moe_sum = m.get<float>(t * static_cast<size_t>(kLatent));
        c.kv = m.get<float>(t * 512u);
        c.iqv = m.get<float>(t * 512u);
        c.ikwv = m.get<float>(t * 132u);
        c.iknv = m.get<float>(t * 128u);
        c.sel = m.get<int>(static_cast<size_t>(kSelRows) * static_cast<size_t>(kIdxTopK));
        c.nsel = m.get<int>(static_cast<size_t>(kSelRows));
        c.ones = m.get<float>(t);
        const std::vector<float> ones(t, 1.0f);
        m.put(c.ones, ones.data(), t * sizeof(float));

        for (Words& w : words) {
            w.at = m.shared<float>((t + 1) * static_cast<size_t>(kDim));
            w.dev = m.shared_dev(w.at);
        }
        for (int i = 0; i < 2; ++i) {
            if (!state_words[i]) continue;
            state[i].at = sides[static_cast<size_t>(i)]->mem.shared<float>(state_words[i]);
            state[i].dev = sides[static_cast<size_t>(i)]->mem.shared_dev(state[i].at);
        }
        host.emb = words[0].at;
        host.pick = m.shared<u32>(t * static_cast<size_t>(kTopK));
        host.weight = m.shared<float>(t * static_cast<size_t>(kTopK));
        host.lat = m.shared<float>(t * static_cast<size_t>(kLatent));
        host.cold = m.shared<float>(t * static_cast<size_t>(kLatent));
        host.part = m.shared<float>(t * static_cast<size_t>(kLatent));
        host.part_flag = m.shared<u32>(16);
        for (size_t i = 0; i < sides.size(); i += 2) {
            Memory& s = sides[i]->mem;
            seen[i] = {s.shared_dev(host.emb), s.shared_dev(host.weight), s.shared_dev(host.lat), s.shared_dev(host.cold),
                       s.shared_dev(host.part), s.shared_dev(host.pick), s.shared_dev(host.part_flag)};
        }
        if (!relay.open({sides[0]->mem.card.dev, sides[0]->run.stream, nullptr}, {sides[1]->mem.card.dev, sides[1]->run.stream, nullptr},
                        4u, image_words_of(kDim, T) * 4u)) {
            throw std::runtime_error("the prompt relay between hub and twin did not open");
        }
    }

    int card_of(const Side& s) const { return static_cast<int>(std::find(sides.begin(), sides.end(), &s) - sides.begin()); }
    void drop(Side& s) {
        const Parcel p = std::exchange(parcel[card_of(s)], {});
        if (!p.groups) return;
        if (p.post.first) throw std::logic_error("half a prompt parcel was left behind");
        s.go(static_cast<int>(p.groups), forge::relay::kTeam, forge::relay::give_cells, p.post.payload, p.post.tx, p.post.rx_stop, p.post.ledger,
             p.post.read, p.post.tag, p.post.site, p.post.words, p.post.flags);
    }
    void post(int from, int step, u32 site, const void* src, size_t words) {
        drop(*sides[static_cast<size_t>(from)]);
        const auto keep = [&](u32 groups, u32, auto*, const u32* payload, forge::tp::V* tx, forge::tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 at, u32 count, u32 flags) {
            parcel[from] = {{payload, tx, rx_stop, ledger, read, tag, at, count, flags, 0u, 0u}, groups};
        };
        if (!relay.give(keep, from, static_cast<u32>(2 * step + from), site, static_cast<const u32*>(src), static_cast<u32>(words))) {
            throw std::runtime_error("prompt relay post failed at step " + std::to_string(step) + " site " + std::to_string(site));
        }
        if (!parcel[from].post.flags) drop(*sides[static_cast<size_t>(from)]);
    }
    void give(int from, int step, u32 site, const void* src, size_t words) {
        drop(*sides[static_cast<size_t>(from)]);
        if (!relay.give(from, static_cast<u32>(2 * step + from), site, static_cast<const u32*>(src), static_cast<u32>(words))) {
            throw std::runtime_error("prompt relay give failed at step " + std::to_string(step) + " site " + std::to_string(site));
        }
    }
    void await_input(int layer) {
        const double start = now_seconds();
        for (size_t i = sides.size(); i-- > 1;) {
            sides[i]->mem.here();
            const auto r = hipStreamQuery(sides[i]->run.stream);
            if (r != hipErrorNotReady) check_hip(r, "prompt peer progress");
        }
        Side& hub = *sides[0];
        hub.mem.here();
        while (true) {
            const auto r = hipStreamQuery(hub.run.stream);
            if (r != hipErrorNotReady) {
                check_hip(r, "prompt mixer hand-off");
                break;
            }
            if (now_seconds() - start >= 3.5) break;
            _mm_pause();
        }
        const double ms = (now_seconds() - start) * 1e3;
        gate_ms += ms;
        if (ms > 500.0) {
            std::fprintf(stderr, "hip_mistral5 prompt: hub through mixer input %d in %.1f ms, cold=%u third=%u route=%u\n",
                         layer, ms, *static_cast<volatile u32*>(hub.h_cold_flag), *static_cast<volatile u32*>(host.part_flag),
                         *static_cast<volatile u32*>(hub.h_route_flag));
        }
    }
    void take(int to, int step, u32 site, void* dst, size_t words) {
        drop(*sides[static_cast<size_t>(to)]);
        if (!relay.take(to, static_cast<u32>(2 * step + 1 - to), site, static_cast<u32*>(dst), static_cast<u32>(words))) {
            throw std::runtime_error("prompt relay take failed at step " + std::to_string(step) + " site " + std::to_string(site));
        }
    }

    HalfImage halves(Side& s, const float* x, void* to, int cols, int T) {
        const HalfImage h = image_at(to, cols, T);
        s.go(T, 256, k_half_rows, x, h.w, h.inv, cols, cols, T);
        return h;
    }
    void bf16(Side& s, const u32* W, HalfImage x, float* y, int rows, int cols, int T, int ys, int yoff = 0, int stride = 0, int col0 = 0, int add = 0) {
        s.go(chunk_sets(rows) * chunk_tiles(T), 128, k_chunk_gemm<Bf16Rows, Act::None>, W, nullptr, x.w, x.inv, y, rows, cols, stride ? stride : cols, col0, T, ys, yoff, add, 0.f);
    }
    template <Act A = Act::None>
    void fp8(Side& s, const u32* W, const u32* S, HalfImage x, float* y, int rows, int cols, int T, int ys, int yoff = 0) {
        s.go(chunk_sets(rows) * chunk_tiles(T), 128, k_chunk_gemm<E4m3Rows, A>, W, S, x.w, x.inv, y, rows, cols, cols, 0, T, ys, yoff, 0, kRelu2Clamp);
    }

    void experts(size_t i, const BlockWeights& w, int layer, HalfImage lat, const u32* pick, const float* weight, int T) {
        Side& s = *sides[i];
        const int card = static_cast<int>(i) + 1;
        if (!ring || !ring->on_card(card)) {
            experts(s, space[i], w.pool_a, w.pool_b, w.where_tbl, lat, pick, weight, T);
            return;
        }
        s.go(1, 32, k_wait_part_m5, ring->ready(card), ring->serial(layer), kWaitHostTicks, ring->late(card));
        s.go((kExperts * 2 + 255) / 256, 256, k_ring_table_m5, ring->table(card, layer), ring->late(card), space[i].held, kExperts * 2);
        experts(s, space[i], pool[i][0], pool[i][1], space[i].held, lat, pick, weight, T);
        s.go(1, 32, k_set_flag_m5, ring->released(card), ring->serial(layer));
    }

    template <Act A = Act::None>
    void lanes(Side& s, const LaneMat& m, HalfImage x, float* y, int T, int ys, int yoff = 0, int row = 0, int rows = 0, int col = 0, int cols = 0, int add = 0, u32 load = 0) {
        if (!rows) rows = m.rows - row;
        if (!cols) cols = m.cols;
        const int jobs = chunk_sets(rows) * chunk_tiles(T), from = forge::ops::lane_origin(row, col);
        if (wide_lanes && T % kWideTile == 0 && rows % 64 == 0 && cols % 128 == 0) {
            if constexpr (A == Act::None) {
                if (Parcel& p = parcel[card_of(s)]; p.groups) {
                    const Post& o = p.post;
                    const u32 left = p.groups - o.first, n = load ? std::min(load, left) : left;
                    const auto run = [&](auto* kernel) {
                        s.go(jobs / 4 + static_cast<int>(n), 128, kernel, o.payload, o.tx, o.rx_stop, o.ledger, o.read, o.tag, o.site, o.words, o.flags, o.first, n,
                             m.w, m.steps(), x.w, x.inv, y, cols, m.span(), from, T, ys, yoff, add, kRelu2Clamp);
                    };
                    if (m.grid == Grid::Fp6) run(&k_chunk_wide_post<Grid::Fp6>);
                    else run(&k_chunk_wide_post<Grid::Fp8>);
                    p.post.first += n;
                    if (p.post.first == p.groups) p = {};
                    return;
                }
            }
            if (m.grid == Grid::Fp6) s.go(jobs / 4, 128, k_chunk_wide<Grid::Fp6, A>, m.w, m.steps(), x.w, x.inv, y, cols, m.span(), from, T, ys, yoff, add, kRelu2Clamp);
            else s.go(jobs / 4, 128, k_chunk_wide<Grid::Fp8, A>, m.w, m.steps(), x.w, x.inv, y, cols, m.span(), from, T, ys, yoff, add, kRelu2Clamp);
            return;
        }
        drop(s);
        if (m.grid == Grid::Fp6) s.go(jobs, 128, k_chunk_gemm<LaneReader<Grid::Fp6>, A>, m.w, m.steps(), x.w, x.inv, y, rows, cols, m.span(), from, T, ys, yoff, add, kRelu2Clamp);
        else s.go(jobs, 128, k_chunk_gemm<LaneReader<Grid::Fp8>, A>, m.w, m.steps(), x.w, x.inv, y, rows, cols, m.span(), from, T, ys, yoff, add, kRelu2Clamp);
    }

    void experts(Side& s, ChunkSpace& c, const u32* pool_a, const u32* pool_b, const u32* where, HalfImage lat, const u32* pick, const float* weight, int T) {
        using S = M5ExpertShape;
        if (!pool_a) {
            s.go(1, 32, k_zero_f32_m5, c.moe_out, T * kLatent);
            return;
        }
        u32* hid = reinterpret_cast<u32*>(c.arena);
        float* each = c.arena + half_words(kExpHidden, kPairWindow);
        u32* own = reinterpret_cast<u32*>(c.image);
        const int pairs = T * kTopK, room = std::min(pairs, kPairWindow), runs = chunk_runs(kExperts, room);
        s.go(1, kExperts, k_chunk_group<kExperts, kTopK>, pick, where, c.head, c.runs, c.ent, c.at, pairs, kPairWindow);
        for (int win = 0; win * kPairWindow < pairs; ++win) {
            s.go((room + 7) / 8, 256, k_chunk_gather<kLatent>, lat.w, c.head, c.ent, own, T, kPairWindow, win);
            s.go(forge::ops::chunk_up_jobs<S>(runs), forge::ops::kUpWaves * 32, k_chunk_up<S, Act::Relu2>, c.head, c.runs, c.ent, pool_a, pool_b, own, lat.inv, hid, kPairWindow, win, kRelu2Clamp);
            s.go(forge::ops::chunk_down_jobs<S>(runs), forge::ops::kDownWaves * 32, k_chunk_down<S>, c.head, c.runs, c.ent, pool_a, pool_b, hid, each, kPairWindow, win);
            s.go(T, 256, k_chunk_sum<kLatent, kTopK>, c.at, weight, each, c.moe_out, T, kPairWindow, win);
        }
    }

    HalfImage heads(Side& s, ChunkSpace& c, const BlockWeights& w, HalfImage xa, void* to, int T) {
        const int nh = s.gdp_nh, wide = nh * kGdpVDim;
        if (s.light) {
            lanes(s, w.gdp, xa, c.arena, T, nh * kGdpRows);
            bf16(s, w.gdp.tails(), xa, c.arena, w.gdp.tail, kDim, T, nh * kGdpRows, w.gdp.rows);
        } else {
            bf16(s, w.gdp_qkvgb, xa, c.arena, nh * kGdpRows, kDim, T, nh * kGdpRows);
        }
        s.go(nh * kGdpWaves, 32, k_gdp_chunk, c.arena, w.gdp_cw, w.gdp_H, w.gdp_S, w.stage_H, w.stage_S, w.gdp_alog, w.gdp_dtb, c.o, nh, T, wide);
        s.go(nh * T, 64, k_gdp_norm, c.o, w.gdp_onorm, nh, T, wide, kNormEps);
        const int h_elems = nh * kGdpElems * 4, s_elems = nh * kGdpVDim * kGdpQkDim;
        s.go((s_elems + 255) / 256, 256, k_gdp_commit_last_m5, w.stage_H, w.stage_S, w.gdp_H, w.gdp_S, 0, h_elems, s_elems);
        return halves(s, c.o, to, wide, T);
    }

    void attention(Side& s, ChunkSpace& c, const BlockWeights& w, HalfImage xa, const u32* pt, int pos0, int T) {
        float *q = c.arena, *ao = c.arena + static_cast<size_t>(T) * 4096u;
        if (s.light) {
            lanes(s, w.qkv, xa, q, T, 4096, 0, 0, 4096);
            lanes(s, w.qkv, xa, c.kv, T, 512, 0, 4096, 512);
        } else {
            fp8(s, w.aq, w.aq_s, xa, q, 4096, kDim, T, 4096);
            fp8(s, w.ak, w.ak_s, xa, c.kv, 256, kDim, T, 512);
            fp8(s, w.av, w.av_s, xa, c.kv, 256, kDim, T, 512, 256);
        }
        keep_keys(s, c, w, xa, pt, pos0, T);
        const int cap = (pos0 + T + 255) & ~255;
        const bool pickers = pos0 + T > kIdxTopK;
        int rows = std::min(T, kSelRows);
        if (pickers) {
            s.go(T, 256, k_ln_m5, c.xa, c.u, w.iqn_w, w.iqn_b, kDim, T, kDim, kDim, kIdxEps);
            const HalfImage in = halves(s, c.u, c.image, kDim, T);
            if (s.light) lanes(s, w.idx_q, in, c.iqv, T, 512);
            else fp8(s, w.iq, w.iq_s, in, c.iqv, 512, kDim, T, 512);
            rows = std::clamp(static_cast<int>(c.image_words / static_cast<size_t>(cap)), 1, rows);
            if (!read_v19) {
                if (pos0 + T > 4096) rows = std::min(rows, kParSelRows);
                if (rows >= forge::mistral::ops::kScoreChunkRows) rows &= ~(forge::mistral::ops::kScoreChunkRows - 1);
            }
        }
#if FORGE_M5_KV8
        const bool pages = page_scores && !read_v19 && pos0 + T > 4096 && T >= 128;
        u32* const queries = reinterpret_cast<u32*>(c.u);
        if (pages) s.go(T, 256, k_idx_pack_q, c.iqv, queries);
#else
        const bool pages = page_scores && !read_v19 && pos0 + T > 4096 && T >= 128 &&
                           static_cast<size_t>(cap) * 64u <= 2u * static_cast<size_t>(most) * kDim;
        u32* const keys = reinterpret_cast<u32*>(c.rx);
        u32* const queries = reinterpret_cast<u32*>(c.u);
        if (pages) {
            s.go((pos0 + T + 63) / 64, 256, k_idx_page_pack, w.pool_IK, pt, keys, pos0 + T);
            s.go(T, 256, k_idx_pack_q, c.iqv, queries);
        }
#endif
        u32* const par_buf = reinterpret_cast<u32*>(c.arena + static_cast<size_t>(T) * 8192u);
        u32* const p_hist = par_buf;
        u32* const p_state = p_hist + static_cast<size_t>(kParSelRows) * 256u;
        int* const p_bidx = reinterpret_cast<int*>(p_state + static_cast<size_t>(kParSelRows) * 8u);
        u32* const p_bkey = reinterpret_cast<u32*>(p_bidx + static_cast<size_t>(kParSelRows) * static_cast<size_t>(forge::mistral::ops::kIdxBandCap));
        if (read_v19) {
            for (int at = 0; at < T; at += rows) {
                const int n = std::min(rows, T - at), gx = (pos0 + at + n + 255) / 256;
#if FORGE_M5_KV8
                if (pos0 + at + n > kIdxTopK) s.go((n + kScoreRows - 1) / kScoreRows * gx, 256, k_score_chunk, c.iqv, c.ikwv + 128, w.pool_IK, pt, c.image, n, at, pos0, 132, cap, gx);
#else
                if (pos0 + at + n > kIdxTopK) s.go(n * gx, 256, k_score_chunk, c.iqv, c.ikwv + 128, w.pool_IK, pt, c.image, n, at, pos0, 132, cap, gx);
#endif
                s.go(n, 256, k_idx_select_m5, c.image, c.sel, c.nsel, n, at, pos0, cap, kIdxTopK);
                s.go(n, 256, forge::mistral::ops::k_attn_chunk_v19, q, w.pool_K, w.pool_V, pt, c.sel, c.nsel, ao, n, at);
            }
        }
        for (int at = 0; at < (read_v19 ? 0 : T); at += rows) {
            const int n = std::min(rows, T - at), n_max = pos0 + at + n, gx = (n_max + 255) / 256;
            const int ty = (n + forge::mistral::ops::kScoreChunkRows - 1) / forge::mistral::ops::kScoreChunkRows;
            if (pos0 + at + 1 > 4096 && n <= kParSelRows) {
                const int teams = std::clamp(160 / std::max(1, n), 4, std::min(gx, 32));
                for (int g = 0; g < n; g += 32) s.go(1, 256, forge::mistral::ops::k_idx_zero_m5, p_hist + static_cast<size_t>(g) * 256u, p_state + static_cast<size_t>(g) * 8u, std::min(32, n - g), kIdxTopK);
                if (pages) {
                    const int tiles = (n + kIndexTile - 1) / kIndexTile;
#if FORGE_M5_KV8
                    s.go(tiles * ((n_max + 63) / 64), 32, k_idx_page_score, queries, c.ikwv + 128, w.pool_IK, pt, c.image, n, at, pos0, cap, tiles);
#else
                    s.go(tiles * ((n_max + 63) / 64), 32, k_idx_page_score, queries, c.ikwv + 128, keys, c.image, n, at, pos0, cap, tiles);
#endif
                    s.go(n * 16, 256, k_idx_hist_byte_m5, c.image, p_state, p_hist, n, n_max, cap, 16, 3);
                } else {
                    s.go(ty * gx, 256, forge::mistral::ops::k_score_chunk_multi, c.iqv, c.ikwv + 128, w.pool_IK, pt, c.image, p_hist, n, at, pos0, 132, cap, gx);
                }
                s.go(n, 256, forge::mistral::ops::k_idx_pick_byte_m5, p_hist, p_state, n, 3);
                s.go(n * teams, 256, forge::mistral::ops::k_idx_hist_byte_m5, c.image, p_state, p_hist, n, n_max, cap, teams, 2);
                s.go(n, 256, forge::mistral::ops::k_idx_pick_byte_m5, p_hist, p_state, n, 2);
                s.go(n * teams, 256, forge::mistral::ops::k_idx_band_filter_m5, c.image, p_state, c.sel, p_bidx, p_bkey, n, n_max, cap, kIdxTopK, teams);
                s.go(n, 256, forge::mistral::ops::k_idx_finish_m5, c.image, p_state, p_bidx, p_bkey, c.sel, c.nsel, n, n_max, cap, kIdxTopK);
            } else {
                if (n_max > kIdxTopK) s.go(ty * gx, 256, forge::mistral::ops::k_score_chunk_multi, c.iqv, c.ikwv + 128, w.pool_IK, pt, c.image, static_cast<u32*>(nullptr), n, at, pos0, 132, cap, gx);
                s.go(n, 256, k_idx_select_m5, c.image, c.sel, c.nsel, n, at, pos0, cap, kIdxTopK);
            }
            s.go(n, 256, k_attn_chunk, q, w.pool_K, w.pool_V, pt, c.sel, c.nsel, ao, n, at);
        }
        const HalfImage out = halves(s, ao, c.image, 4096, T);
        if (s.light) lanes(s, w.att_out, out, c.u, T, kDim);
        else fp8(s, w.ao, w.ao_s, out, c.u, kDim, 4096, T, kDim);
    }

    void write_back(Side& s, ChunkSpace& c, const float* u, const float* u2, const float* w, const float* keep, int T) {
        s.go(T, 256, k_write_m5, c.R, u, u2, w[0], w[1], w[2], keep[0], keep[1], keep[2], kDim, T, u != u2 ? 1 : 0);
    }

    void turn(Side& s, ChunkSpace& c, const float* u, const float* u2, const float* w, const float* keep, const BlockWeights& next, bool mixer, bool two, HalfImage x0, HalfImage x1, int T) {
        const auto run = [&](auto* kernel, const float* g0, const float* a, const float* g1, const float* b) {
            s.go(T, 256, kernel, c.R, u, u2, g0, x0.w, x0.inv, g1, x1.w, x1.inv, w[0], w[1], w[2], keep[0], keep[1], keep[2], a[0], a[1], a[2], b[0], b[1], b[2], T, u != u2 ? 1 : 0, kNormEps);
        };
        if (!mixer) run(&k_turn_chunk<false>, next.ff_norm, next.ff_read, next.ff_norm, next.ff_read);
        else if (two) run(&k_turn_chunk<true>, next.mx_norm, next.mx_read, next.sc_norm, next.sc_read);
        else run(&k_turn_chunk<false>, next.mx_norm, next.mx_read, next.mx_norm, next.mx_read);
    }
    void keep_keys(Side& s, ChunkSpace& c, const BlockWeights& w, HalfImage xa, const u32* pt, int pos0, int T) {
        bf16(s, w.ik, xa, c.ikwv, 128, kDim, T, 132);
        bf16(s, w.iwproj, xa, c.ikwv, 4, kDim, T, 132, 128);
        s.go(T, 256, k_ln_m5, c.ikwv, c.iknv, w.ikn_w, w.ikn_b, 128, T, 132, 128, kIdxEps);
        s.go(T, 256, k_kv_chunk, c.kv, c.iknv, w.pool_K, w.pool_V, w.pool_IK, pt, T, pos0);
    }

    void read_for_draft(const ChunkDraft& d, int pos0, int n) {
        if (n < 1) return;
        Side& s = *sides[0];
        ChunkSpace& c = space[0];
        float* cat = c.arena;
        s.go(n, 256, k_read_m5, c.R, c.xa, s.out_norm, c.xa, s.out_norm, s.out_read[0], s.out_read[1], s.out_read[2], 0.f, 0.f, 0.f, kDim, n, 0, kNormEps);
        s.go(n, 256, k_rms_m5, seen[0].emb + kDim, cat, d.norm_e, kDim, n, kDim, 2 * kDim, kNormEps);
        s.go(n, 256, k_rms_m5, c.xa, cat + kDim, d.norm_h, kDim, n, kDim, 2 * kDim, kNormEps);
        const HalfImage both = halves(s, cat, c.image, 2 * kDim, n);
        if (d.lane_in) lanes(s, *d.lane_in, both, c.u, n, kDim);
        else fp8(s, d.lin, d.lin_s, both, c.u, kDim, 2 * kDim, n, kDim);
        s.go(n, 256, k_rms_m5, c.u, c.xa, d.attn_norm, kDim, n, kDim, kDim, kNormEps);
        const HalfImage xa = halves(s, c.xa, c.xa_wire, kDim, n);
        if (d.lane_in) {
            lanes(s, d.w->qkv, xa, c.kv, n, 512, 0, 4096, 512);
        } else {
            fp8(s, d.w->ak, d.w->ak_s, xa, c.kv, 256, kDim, n, 512);
            fp8(s, d.w->av, d.w->av_s, xa, c.kv, 256, kDim, n, 512, 256);
        }
        keep_keys(s, c, *d.w, xa, d.pages, pos0, n);
    }

    void enqueue(int layers, int pos0, int T, u32 moe_base, bool want_logits, const ChunkDraft* draft = nullptr, int draft_rows = 0) {
        Side &hub = *sides[0], &twin = *sides[1];
        ChunkSpace &h = space[0], &t = space[1];
        const size_t lat_words = image_words_of(kLatent, T), n_pick = static_cast<size_t>(T) * static_cast<size_t>(kTopK), n_lat = static_cast<size_t>(T) * static_cast<size_t>(kLatent);
        const int lat_blocks = static_cast<int>((n_lat + 255) / 256);
        u32 tag = moe_base;
        for (Parcel& p : parcel) p = {};
        const bool carries = carry && wide_lanes && hub.light && twin.light && T % kWideTile == 0;
        const HalfImage at_xa = image_at(h.xa_wire, kDim, T), at_rx = image_at(h.image, kDim, T);
        bool asked = false;
        hub.go(T, 256, k_rinit_m5, h.R, seen[0].emb, kDim, T);
        for (int bi = 0; bi < layers; ++bi) {
            const BlockSpec& spec = kBlockSpecs[static_cast<size_t>(bi)];
            const BlockWeights &hw = hub.layers[static_cast<size_t>(bi)], &tw = twin.layers[static_cast<size_t>(bi)];
            const bool moe = spec.ffn == Ffn::Moe, gdp = spec.mixer == Mixer::Gdp, later = moe && carries && (carry & 2);
            const u32* const pick = h.moe_wire + lat_words;
            const float* const weight = reinterpret_cast<const float*>(pick + n_pick);
            const auto own = [&] { experts(0u, hw, spec.moe, image_at(h.moe_wire, kLatent, T), pick, weight, T); };
            const bool had = std::exchange(asked, false);
            const auto finish = [&](const float* u, const float* u2, const float* w, const float* keep) {
                asked = turns && bi + 1 < layers && kBlockSpecs[static_cast<size_t>(bi + 1)].mixer == Mixer::Gdp;
                if (asked) turn(hub, h, u, u2, w, keep, hub.layers[static_cast<size_t>(bi + 1)], true, kBlockSpecs[static_cast<size_t>(bi + 1)].ffn == Ffn::Moe, at_xa, at_rx, T);
                else write_back(hub, h, u, u2, w, keep, T);
            };
            if (!had) hub.go(T, 256, k_read_m5, h.R, h.xa, hw.mx_norm, moe ? h.rx : h.xa, moe ? hw.sc_norm : hw.mx_norm,
                   hw.mx_read[0], hw.mx_read[1], hw.mx_read[2], hw.sc_read[0], hw.sc_read[1], hw.sc_read[2], kDim, T, moe ? 1 : 0, kNormEps);
            const HalfImage xa = had ? at_xa : halves(hub, h.xa, h.xa_wire, kDim, T);
            if (gdp) {
                if (carries && (carry & 1)) post(0, bi, 0u, h.xa_wire, image_words_of(kDim, T));
                else give(0, bi, 0u, h.xa_wire, image_words_of(kDim, T));
                if (gate_input) await_input(bi);
                take(1, bi, 0u, t.xa_wire, image_words_of(kDim, T));
                (void)heads(twin, t, tw, image_at(t.xa_wire, kDim, T), t.o_wire, T);
                give(1, bi, 1u, t.o_wire, image_words_of(twin.gdp_nh * kGdpVDim, T));
            }
            if (moe) {
                ++tag;
                const HalfImage rx = had ? at_rx : halves(hub, h.rx, h.image, kDim, T);
                if (hub.light) {
                    lanes(hub, hw.route, rx, h.gdv, T, kExperts, 0, 0, kExperts, 0, 0, 0, 6u);
                    lanes(hub, hw.route, rx, h.lat, T, kLatent, 0, kExperts, kLatent);
                } else {
                    bf16(hub, hw.router_gate, rx, h.gdv, kExperts, kDim, T, kExperts);
                    bf16(hub, hw.exp_down, rx, h.lat, kLatent, kDim, T, kLatent);
                }
                hub.go(T, 32, k_route<kExperts, kTopK, 1, kBatchMax, Score::Sigmoid>, h.gdv, h.ones, hw.router_bias, h.moe_wire + lat_words, reinterpret_cast<float*>(h.moe_wire + lat_words + n_pick));
                (void)halves(hub, h.lat, h.moe_wire, kLatent, T);
                hub.go(lat_blocks, 256, k_take_route_m5, pick, reinterpret_cast<const u32*>(weight), reinterpret_cast<const u32*>(h.lat),
                       seen[0].pick, reinterpret_cast<u32*>(seen[0].weight), reinterpret_cast<u32*>(seen[0].lat), static_cast<int>(n_pick), static_cast<int>(n_lat));
                hub.go(1, 32, k_set_flag_m5, hub.d_route_flag, tag);
                if (later) post(0, bi, 2u, h.moe_wire, moe_wire_words(T));
                else give(0, bi, 2u, h.moe_wire, moe_wire_words(T));
                take(1, bi, 2u, t.moe_wire, moe_wire_words(T));
                if (!later) own();
                experts(1u, tw, spec.moe, image_at(t.moe_wire, kLatent, T), t.moe_wire + lat_words, reinterpret_cast<const float*>(t.moe_wire + lat_words + n_pick), T);
                give(1, bi, 3u, t.moe_out, n_lat);
                if (sides.size() == 3) {
                    Side& third = *sides[2];
                    ChunkSpace& x = space[2];
                    u32* xp = x.moe_wire + lat_words;
                    third.go(1, 32, k_wait_part_m5, third.route_flag, tag, kWaitHostTicks, third.d_wait_status);
                    third.go(lat_blocks, 256, k_take_route_m5, seen[2].pick, reinterpret_cast<const u32*>(seen[2].weight), reinterpret_cast<const u32*>(seen[2].lat),
                             xp, xp + n_pick, reinterpret_cast<u32*>(x.lat), static_cast<int>(n_pick), static_cast<int>(n_lat));
                    experts(2u, third.layers[static_cast<size_t>(bi)], spec.moe, halves(third, x.lat, x.moe_wire, kLatent, T), xp, reinterpret_cast<const float*>(xp + n_pick), T);
                    third.go(lat_blocks, 256, k_copy_u32_m5, reinterpret_cast<const u32*>(x.moe_out), reinterpret_cast<u32*>(seen[2].part), static_cast<int>(n_lat));
                    third.go(1, 32, k_set_flag_m5, seen[2].part_flag, tag);
                }
            }
            if (gdp) {
                const int mine = hub.gdp_nh * kGdpVDim, theirs = twin.gdp_nh * kGdpVDim;
                const HalfImage o = heads(hub, h, hw, xa, h.image, T);
                if (hub.light) lanes(hub, hw.gdp_out, o, h.u, T, kDim, 0, 0, kDim, 0, mine);
                else bf16(hub, hw.gdp_wo, o, h.u, kDim, mine, T, kDim, 0, mine + theirs, 0, 0);
                if (later) own();
                take(0, bi, 1u, h.o_wire, image_words_of(theirs, T));
                if (hub.light) lanes(hub, hw.gdp_out, image_at(h.o_wire, theirs, T), h.u, T, kDim, 0, 0, kDim, mine, theirs, 1);
                else bf16(hub, hw.gdp_wo, image_at(h.o_wire, theirs, T), h.u, kDim, theirs, T, kDim, 0, mine + theirs, mine, 1);
            } else {
                attention(hub, h, hw, xa, hub.d_page_tables[static_cast<size_t>(hw.global_idx)], pos0, T);
                if (later) own();
            }
            if (spec.ffn == Ffn::None) {
                finish(h.u, h.u, hw.mx_write, hw.mx_retain);
                continue;
            }
            const HalfImage xf = at_rx;
            if (turns) {
                turn(hub, h, h.u, h.u, hw.mx_write, hw.mx_retain, hw, false, false, xf, xf, T);
            } else {
                write_back(hub, h, h.u, h.u, hw.mx_write, hw.mx_retain, T);
                hub.go(T, 256, k_read_m5, h.R, h.xa, hw.ff_norm, h.xa, hw.ff_norm, hw.ff_read[0], hw.ff_read[1], hw.ff_read[2], 0.f, 0.f, 0.f, kDim, T, 0, kNormEps);
                (void)halves(hub, h.xa, h.image, kDim, T);
            }
            if (!moe) {
                if (hub.light) lanes<Act::Relu2>(hub, hw.ffn_in, xf, h.arena, T, kFfnHidden);
                else fp8<Act::Relu2>(hub, hw.d1, hw.d1_s, xf, h.arena, kFfnHidden, kDim, T, kFfnHidden);
                const HalfImage hid = halves(hub, h.arena, h.image, kFfnHidden, T);
                if (hub.light) lanes(hub, hw.ffn_out, hid, h.u, T, kDim);
                else fp8(hub, hw.d2, hw.d2_s, hid, h.u, kDim, kFfnHidden, T, kDim);
                finish(h.u, h.u, hw.ff_write, hw.ff_retain);
                continue;
            }
            if (hub.light) lanes<Act::Relu2>(hub, hw.ffn_in, xf, h.arena, T, kExpHidden);
            else fp8<Act::Relu2>(hub, hw.sw1, hw.sw1_s, xf, h.arena, kExpHidden, kDim, T, kExpHidden);
            const HalfImage hid = halves(hub, h.arena, h.image, kExpHidden, T);
            if (hub.light) lanes(hub, hw.ffn_out, hid, h.sh, T, kDim);
            else fp8(hub, hw.sw2, hw.sw2_s, hid, h.sh, kDim, kExpHidden, T, kDim);
            take(0, bi, 3u, h.moe_rx, n_lat);
            hub.go(1, 32, k_wait_part_m5, hub.d_cold_flag, tag, kWaitHostTicks, hub.d_wait_status);
            if (sides.size() == 3) {
                hub.go(1, 32, k_wait_part_m5, seen[0].part_flag, tag, kWaitHostTicks, hub.d_wait_status);
                hub.go(lat_blocks, 256, k_sum_parts_m5, h.moe_out, h.moe_rx, seen[0].part, seen[0].cold, h.moe_sum, static_cast<int>(n_lat), kRoutedScale);
            } else {
                hub.go(lat_blocks, 256, k_combine_moe_m5, h.moe_out, h.moe_rx, seen[0].cold, h.moe_sum, static_cast<int>(n_lat), kRoutedScale);
            }
            hub.go(T, 256, k_rms_m5, h.moe_sum, h.lat, hw.exp_upnorm, kLatent, T, kLatent, kLatent, kNormEps);
            const HalfImage sum = halves(hub, h.lat, h.image, kLatent, T);
            if (hub.light) lanes(hub, hw.up, sum, h.u, T, kDim);
            else bf16(hub, hw.exp_up, sum, h.u, kDim, kLatent, T, kDim);
            finish(h.u, h.sh, hw.ff_write, hw.ff_retain);
        }
        if (want_logits || draft) {
            hub.go(1, 256, k_read_m5, h.R + static_cast<size_t>(T - 1) * static_cast<size_t>(kRes), hub.xa, hub.out_norm, hub.xa, hub.out_norm,
                   hub.out_read[0], hub.out_read[1], hub.out_read[2], 0.f, 0.f, 0.f, kDim, 1, 0, kNormEps);
        }
        if (draft) read_for_draft(*draft, pos0, draft_rows);
        if (want_logits) {
            give(0, layers, 0u, hub.xa, static_cast<size_t>(kDim));
            take(1, layers, 0u, twin.xa, static_cast<size_t>(kDim));
            for (Side* s : {&hub, &twin}) {
                if (s->light) forge::mistral_dll::lanes(*s, s->lane_head, s->xa, s->oh, kDim, s->head_rows, 1);
                else s->go((s->head_rows + 3) / 4, 128, k_gemv_bf16_m5, s->head, s->xa, s->oh, s->head_rows, kDim, 1, kDim, s->head_rows, 0);
            }
        }
    }
};

}
