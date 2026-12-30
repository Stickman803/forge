#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "forge_drafter.hpp"
#include "kv_cache.hpp"
#include "sampler.hpp"
#include "spec_decode.hpp"

using namespace forge::sched;
using namespace forge::exec;

namespace {

int failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

void make_kv(uint64_t seed, int dim, std::vector<float>& k, std::vector<float>& v) {
    k.resize(size_t(dim));
    v.resize(size_t(dim));
    uint64_t s = seed;
    for (int i = 0; i < dim; ++i) {
        s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull;
        s = (s ^ (s >> 27)) * 0x94D049BB133111EBull;
        s ^= (s >> 31);
        k[size_t(i)] = float(int(s & 0xFFFFu) - 32768) / 32768.0f;
        v[size_t(i)] = float(int((s >> 16) & 0xFFFFu) - 32768) / 32768.0f;
    }
}

bool rows_equal(const KVRowData& a, const KVRowData& b) {
    return a.pos == b.pos && a.hash == b.hash && a.k == b.k && a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale;
}

void test_64k_paged_kv_indexing() {
    PagedConfig cfg;
    cfg.max_ctx = 65536;
    cfg.pool_pages = 1024 + 64;
    cfg.kv_heads = 2;
    cfg.head_dim = 128;
    PagedFullKV kv(cfg);
    const int init_free = kv.free_pages();
    const int seq = kv.create_sequence();
    const int dim = cfg.kv_heads * cfg.head_dim;
    std::vector<float> k, v;
    std::vector<float> ko(static_cast<size_t>(dim));
    std::vector<float> vo(static_cast<size_t>(dim));

    for (int pos = 0; pos < 65536; ++pos) {
        const uint64_t h = kv_token_hash(uint64_t(pos), pos % 202048, pos);
        make_kv(h, dim, k, v);
        kv.write_f32(seq, pos, h, k.data(), v.data());
    }
    CHECK(kv.logical_len(seq) == 65536, "64K logical len mismatch");
    CHECK(kv.allocated_pages() == 1024, "64K should use exactly 1024 pages of 64");
    const auto refs = kv.build_page_refs(seq, 1u);
    CHECK(refs.size() == 1024, "64K should emit 1024 PageRefs");
    CHECK(sizeof(PageRef) == 16, "PageRef must be 16 bytes for rdna2_attn.cuh");
    for (int p = 0; p < 1024; ++p) {
        CHECK(refs[size_t(p)].base == p * kPage, "PageRef base mismatch");
        CHECK(refs[size_t(p)].fill == uint32_t(kPage), "PageRef fill mismatch");
    }
    const int probes[] = {0, 63, 64, 2047, 2048, 2049, 32767, 32768, 65535};
    for (int pos : probes) {
        CHECK(kv.has_pos(seq, pos), "64K probe missing");
        const uint64_t h = kv_token_hash(uint64_t(pos), pos % 202048, pos);
        CHECK(kv.hash_at(seq, pos) == h, "64K probe hash mismatch");
        make_kv(h, dim, k, v);
        kv.read_f32(seq, pos, ko.data(), vo.data());
        float max_err = 0.0f;
        for (int i = 0; i < dim; ++i) max_err = std::max(max_err, std::fabs(k[size_t(i)] - ko[size_t(i)]));
        CHECK(max_err < 0.01f, "64K int8 roundtrip error too high");
    }

    kv.begin_draft(seq, 65520);
    for (int r = 0; r < 16; ++r) {
        const uint64_t h = kv_token_hash(999, r, 65520 + r);
        make_kv(h, dim, k, v);
        kv.write_draft_row_f32(seq, r, 65520 + r, h, k.data(), v.data());
    }
    const auto drefs = kv.build_page_refs(seq, 1u, true);
    CHECK((drefs.back().fill & kOwnPage) != 0, "draft page must set kOwnPage");
    kv.rollback_draft(seq);
    CHECK(kv.allocated_pages() == 1024, "draft rollback leaked page");

    const int seq2 = kv.create_sequence();
    kv.share_prefix(seq, seq2, 4096);
    CHECK(kv.page_refcount(kv.physical_page(seq, 0)) == 2, "shared prefix page refcount should be 2");
    CHECK(kv.page_refcount(kv.physical_page(seq, 63)) == 2, "last shared prefix page refcount should be 2");
    const uint64_t h_cow = kv_token_hash(123456, 777, 4090);
    make_kv(h_cow, dim, k, v);
    kv.write_f32(seq2, 4090, h_cow, k.data(), v.data());
    CHECK(kv.cow_copies() == 1, "expected exactly 1 COW copy");
    CHECK(kv.physical_page(seq, 63) != kv.physical_page(seq2, 63), "COW must allocate fresh page");
    CHECK(kv.hash_at(seq, 4090) != kv.hash_at(seq2, 4090), "COW must isolate source sequence");
    CHECK(kv.page_refcount(kv.physical_page(seq, 0)) == 2, "unmodified prefix page stays shared");

    kv.free_sequence(seq2);
    kv.free_sequence(seq);
    kv.audit();
    CHECK(kv.free_pages() == init_free, "all pages must return to pool");
    std::printf("TEST 64k_paged_kv_indexing OK (1024 pages, 65536 tok, COW=1, refs=16B)\n");
}

void test_sliding_ring_wrap_around_draft_undo() {
    RingConfig cfg;
    cfg.window = 2048;
    cfg.ring = 2176;
    cfg.slack = 64;
    cfg.kv_heads = 2;
    cfg.head_dim = 128;
    cfg.max_rows = 16;
    SlidingRingKV ring(cfg);
    const int dim = cfg.kv_heads * cfg.head_dim;
    std::vector<float> k, v;

    for (int pos = 0; pos < 2170; ++pos) {
        const uint64_t h = kv_token_hash(42, pos % 1000, pos);
        make_kv(h, dim, k, v);
        ring.write_f32(pos, h, k.data(), v.data());
    }
    const auto before = ring.snapshot_window();
    CHECK(int(before.size()) == 2048, "window should be full 2048 tokens");

    ring.begin_draft(2170);
    for (int r = 0; r < 16; ++r) {
        const uint64_t h = kv_token_hash(99999, r + 5000, 2170 + r);
        make_kv(h, dim, k, v);
        ring.write_draft_row_f32(r, 2170 + r, h, k.data(), v.data());
    }
    ring.rollback_draft();
    CHECK(ring.logical_len() == 2170, "rollback must restore logical len");
    const auto after_rb = ring.snapshot_window();
    CHECK(after_rb.size() == before.size(), "window size changed after rollback");
    for (size_t i = 0; i < before.size(); ++i) {
        CHECK(rows_equal(before[i], after_rb[i]), "window row corrupted after wrapped rollback");
    }

    ring.begin_draft(2170);
    std::vector<KVRowData> drafted;
    for (int r = 0; r < 16; ++r) {
        const uint64_t h = kv_token_hash(77777, r + 9000, 2170 + r);
        make_kv(h, dim, k, v);
        ring.write_draft_row_f32(r, 2170 + r, h, k.data(), v.data());
        drafted.push_back(ring.capture_slot(ring.ring_slot(2170 + r)));
    }
    const std::vector<int> accepted_path = {0, 3, 7, 11};
    ring.commit_draft(accepted_path);
    CHECK(ring.logical_len() == 2174, "commit_draft logical len mismatch");
    ring.audit();
    for (size_t i = 0; i < accepted_path.size(); ++i) {
        const KVRowData got = ring.capture_slot(ring.ring_slot(2170 + int(i)));
        CHECK(got.hash == drafted[size_t(accepted_path[i])].hash, "compacted draft row hash mismatch across wrap");
        CHECK(got.k == drafted[size_t(accepted_path[i])].k, "compacted draft K bytes mismatch across wrap");
        CHECK(got.v == drafted[size_t(accepted_path[i])].v, "compacted draft V bytes mismatch across wrap");
    }
    CHECK(ring.wrap_events() >= 1, "expected wrap event crossing 2175->0");

    RingConfig tight;
    tight.window = 32;
    tight.ring = 32;
    tight.slack = 0;
    tight.kv_heads = 2;
    tight.head_dim = 64;
    tight.max_rows = 16;
    SlidingRingKV tr(tight);
    const int tdim = tight.kv_heads * tight.head_dim;
    for (int pos = 0; pos < 50; ++pos) {
        const uint64_t h = kv_token_hash(7, pos, pos);
        make_kv(h, tdim, k, v);
        tr.write_f32(pos, h, k.data(), v.data());
    }
    const auto t_before = tr.snapshot_window();
    CHECK(int(t_before.size()) == 32, "tight ring window size mismatch");
    tr.begin_draft(50);
    for (int r = 0; r < 16; ++r) {
        const uint64_t h = kv_token_hash(8888, r, 50 + r);
        make_kv(h, tdim, k, v);
        tr.write_draft_row_f32(r, 50 + r, h, k.data(), v.data());
    }
    tr.rollback_draft();
    CHECK(tr.wrapped_rollback_count() == 1, "tight ring rollback must flag wrapped_rollback");
    const auto t_after = tr.snapshot_window();
    CHECK(t_after.size() == t_before.size(), "tight ring window size changed");
    for (size_t i = 0; i < t_before.size(); ++i) {
        CHECK(rows_equal(t_before[i], t_after[i]), "tight ring live window slot corrupted on rollback");
    }

    tr.begin_draft(50);
    std::vector<KVRowData> t_draft;
    for (int r = 0; r < 16; ++r) {
        const uint64_t h = kv_token_hash(5555, r + 100, 50 + r);
        make_kv(h, tdim, k, v);
        tr.write_draft_row_f32(r, 50 + r, h, k.data(), v.data());
        t_draft.push_back(tr.capture_slot(tr.ring_slot(50 + r)));
    }
    tr.commit_draft({0, 2, 9});
    CHECK(tr.logical_len() == 53, "tight ring commit len mismatch");
    tr.audit();
    CHECK(tr.capture_slot(tr.ring_slot(50)).hash == t_draft[0].hash, "tight commit[0] mismatch");
    CHECK(tr.capture_slot(tr.ring_slot(51)).hash == t_draft[2].hash, "tight commit[1] mismatch");
    CHECK(tr.capture_slot(tr.ring_slot(52)).hash == t_draft[9].hash, "tight commit[2] mismatch");
    for (int p = 21; p < 50; ++p) {
        const uint64_t expected_h = kv_token_hash(7, p, p);
        CHECK(tr.capture_slot(tr.ring_slot(p)).hash == expected_h, "tight ring older surviving slot corrupted after partial commit");
    }

    for (int pos = 2174; pos < 65536; ++pos) {
        const uint64_t h = kv_token_hash(42, pos % 1000, pos);
        make_kv(h, dim, k, v);
        ring.write_f32(pos, h, k.data(), v.data());
    }
    ring.audit();
    const auto wrefs = ring.build_page_refs(65535, 1u);
    CHECK(wrefs.size() >= 32 && wrefs.size() <= 33, "2048-token sliding window should span 32-33 pages at 64K");
    CHECK(ring.wrap_events() >= 30, "64K on 2176 ring must wrap >=30 times");
    std::printf("TEST sliding_ring_wrap_around_draft_undo OK (wraps=%lld, tight_wrapped_rb=%lld)\n",
                static_cast<long long>(ring.wrap_events()), static_cast<long long>(tr.wrapped_rollback_count()));
}

void test_sampler() {
    const std::vector<float> logits = {1.0f, 3.0f, 2.0f, 5.0f, 0.5f, 4.0f};
    CHECK(Sampler::sample(logits, {0.0f, 1.0f, 0, 0.0f, 1.0f, 0.0f, 1, 0}, 10) == 3, "greedy must pick argmax");
    CHECK(Sampler::sample(logits, {1.0f, 1.0f, 1, 0.0f, 1.0f, 0.0f, 1, 0}, 10) == 3, "top_k=1 must pick argmax");

    const auto p_k2 = Sampler::distribution(logits, {1.0f, 1.0f, 2, 0.0f, 1.0f, 0.0f, 1, 0});
    int nz = 0;
    for (float x : p_k2) nz += (x > 0.0f);
    CHECK(nz == 2 && p_k2[3] > p_k2[5], "top_k=2 must retain only tokens 3 and 5");

    const std::vector<float> topp_logits = {0.0f, 10.0f, 9.0f, -10.0f};
    const auto p_topp = Sampler::distribution(topp_logits, {1.0f, 0.8f, 0, 0.0f, 1.0f, 0.0f, 1, 0});
    CHECK(p_topp[1] > 0.0f && p_topp[2] > 0.0f && p_topp[0] == 0.0f && p_topp[3] == 0.0f, "top_p=0.8 must prune tail tokens");

    SamplingParams sp{0.8f, 0.9f, 4, 0.0f, 1.0f, 20.0f, 123456789ull, 0};
    for (uint64_t pos = 0; pos < 100; ++pos) {
        CHECK(Sampler::sample(logits, sp, pos) == Sampler::sample(logits, sp, pos), "seeded sampling must be deterministic");
    }
    const auto capped = apply_softcap(100.0f, 20.0f);
    CHECK(std::fabs(capped - 20.0f * std::tanh(5.0f)) < 1e-5f, "softcap must match cap * tanh(x / cap)");
    CHECK(apply_softcap(1000.0f, 20.0f) <= 20.0f && apply_softcap(1000.0f, 20.0f) > 19.9999f, "softcap must saturate at 20.0");

    const std::vector<float> tie_logits = {2.0f, 2.0f, 2.0f};
    CHECK(Sampler::sample(tie_logits, {0.0f, 1.0f, 0, 0.0f, 1.0f, 0.0f, 0, 0}, 0) == 0, "greedy tie break must choose lowest id");

    std::vector<float> rp_logits = {1.0f, 5.0f, 4.9f};
    const std::vector<Token> hist = {1};
    const Token after_rp = Sampler::sample(rp_logits, {0.0f, 1.0f, 0, 0.0f, 1.2f, 0.0f, 0, 0}, 0, hist);
    CHECK(after_rp == 2, "repetition penalty must demote repeated token 1 below 2");
    std::printf("TEST sampler OK (greedy, top-k, top-p, softcap, rep-penalty, deterministic seed)\n");
}

void test_shared_noise_draws_the_same_distribution() {
    const std::vector<float> logits = {2.0f, 1.0f, 0.5f, -0.5f, 1.8f, -3.0f};
    const int32_t ids[] = {0, 4, 1, 2, 3, 5};
    const float vals[] = {2.0f, 1.8f, 1.0f, 0.5f, -0.5f, -3.0f};
    SamplingParams sp{0.9f, 0.97f, 5, 0.0f, 1.0f, 0.0f, 20261227ull, 0};
    sp.shared_noise = true;
    const std::vector<float> want = Sampler::distribution(logits, sp);
    std::vector<int> seen(logits.size(), 0);
    constexpr int kDraws = 200000;
    int differ = 0;
    for (int i = 0; i < kDraws; ++i) {
        const Token a = Sampler::sample_topk(ids, vals, 6, sp, uint64_t(i));
        differ += a != Sampler::sample(logits, sp, uint64_t(i));
        ++seen[size_t(a)];
    }
    CHECK(differ == 0, "short list and full logits must draw the same token from shared noise");
    for (size_t i = 0; i < want.size(); ++i) {
        CHECK(std::abs(double(seen[i]) / kDraws - double(want[i])) < 0.005, "shared noise must draw the sampler's distribution");
    }
    std::printf("TEST shared_noise OK\n");
}

struct KnowingDrafter final : NeuralDrafter {
    const char* name() const override { return "knowing"; }
    int context_end() const override { return 0; }
    int window_min() const override { return 0; }
    void reset() override {}
    void rewind(int) override {}
    void ctx_put(int, int, const float*) override {}
    bool draft_block(int, int, DrafterOut&) override { return false; }
    void pair_scores(int, const int*, const float*, float* out) const override { std::fill_n(out, kDrafterTopK, 0.0f); }
};

void test_a_tree_that_shares_the_draws_holds_the_words_that_are_drawn() {
    DrafterOut out;
    for (int b = 0; b < kDrafterBlock; ++b)
        for (int i = 0; i < kDrafterTopK; ++i) {
            out.cand[b][i] = 1000 * b + 37 * i + 5;
            out.unary[b][i] = -0.2f * float(i);
        }
    SamplingParams sp{0.8f, 1.0f, 0, 0.0f, 1.0f, 0.0f, 77ull, 0};
    sp.shared_noise = true;
    int kept[2]{}, passes = 0;
    for (int pos = 100; pos < 20100; pos += 100, ++passes)
        for (const bool shares : {false, true}) {
            const SharedDraw draw{shares, sp.seed, pos, 1.0 / double(sp.temperature), 1000.0, 1000.0};
            const DraftProposal d = build_tree_proposal(KnowingDrafter{}, out, 1, 15, 1.5, draw);
            const std::vector<int> deep = d.depths();
            const VerifyResult r = verify(d, [&](int row, int next) {
                const int b = std::min(deep[size_t(row)] + 1, kDrafterBlock - 1);
                return Sampler::sample_topk(out.cand[b], out.unary[b], kDrafterTopK, sp, uint64_t(next));
            }, pos, 15);
            kept[shares] += int(r.path.size()) - 1;
        }
    CHECK(kept[1] > 12 * passes, "a drafter that agrees with the model and shares its draws must be right nearly always");
    CHECK(kept[0] < 3 * passes, "the same drafter without the draws cannot be");
    std::printf("TEST shared draws in the tree OK (%.2f words a pass, %.2f without)\n", double(kept[1]) / passes, double(kept[0]) / passes);
}

void test_a_copy_joins_the_tree_and_the_words_stay_the_same() {
    const DraftProposal tree{{5, 6, 7}, {0, 1, 0}, {0.6, 0.5, 0.2}, forge::sched::Source::model};
    const DraftProposal copy = DraftProposal::chain({5, 9, 8}, std::vector<double>{0.9, 0.9, 0.9}, forge::sched::Source::copy);
    const DraftProposal both = tree.joined(copy, 4);
    both.check();
    CHECK(both.tokens == Tokens({5, 6, 9, 8}) && both.parents == std::vector<int>({0, 1, 1, 3}), "a copy must share the tree's words and take the rows of its least likely ones");
    CHECK(tree.joined({}, 15).tokens == tree.tokens && DraftProposal{}.joined(copy, 15).tokens == copy.tokens, "a draft joined with nothing stays as it is");
    SamplingParams sp{1.0f, 0.95f, 0, 0.0f, 1.0f, 0.0f, 91ull, 0};
    const auto draw = [&](Token before, int next) {
        std::vector<float> l(12);
        for (int i = 0; i < 12; ++i) l[size_t(i)] = float((before * 7 + next * 5 + i * 11) % 13) * 0.4f;
        return Sampler::sample(l, sp, uint64_t(next));
    };
    uint64_t z = 7;
    const auto any = [&](int n) { return int((z = z * 6364136223846793005ull + 1442695040888963407ull) >> 33) % n; };
    int longer = 0;
    for (int pos = 0; pos < 20000; ++pos) {
        DraftProposal d{{}, {}, {}, forge::sched::Source::model};
        for (int i = 0; i < 15; ++i) {
            const int parent = any(i + 1);
            const Token word = any(12);
            bool twice = false;
            for (int j = 0; j < int(d.tokens.size()); ++j) twice |= d.parents[size_t(j)] == parent && d.tokens[size_t(j)] == word;
            if (twice || parent > int(d.tokens.size())) continue;
            d.tokens.push_back(word);
            d.parents.push_back(parent);
            d.reach.push_back((parent ? d.reach[size_t(parent - 1)] : 1.0) * 0.7);
        }
        Tokens ids;
        for (Token at = 3; ids.size() < 8;) ids.push_back(at = any(8) ? draw(at, pos + int(ids.size()) + 1) : any(12));
        const DraftProposal all = d.joined(DraftProposal::chain(ids, std::vector<double>(8, 0.9), forge::sched::Source::copy), 15);
        all.check();
        CHECK(all.tokens.size() <= 15, "a joined draft must fit its rows");
        const VerifyResult r = verify(all, [&](int row, int next) { return draw(row ? all.tokens[size_t(row - 1)] : 3, next); }, pos, 16);
        Token at = 3;
        for (size_t i = 0; i < r.out.size(); ++i) {
            at = draw(at, pos + int(i) + 1);
            CHECK(r.out[i] == at, "a joined draft must not change a word");
        }
        longer += r.out.size() > 4;
    }
    CHECK(longer > 5000, "the copied words must be kept when the model draws them");
    std::printf("TEST a copy joins the tree OK\n");
}

void test_hybrid_52_layer_spec_decode_matches_plain() {
    HybridKVConfig cfg;
    cfg.is_sliding = glimmer_sliding_mask(52);
    cfg.max_ctx = 4096;
    cfg.window = 32;
    cfg.ring = 32;
    cfg.slack = 0;
    cfg.kv_heads = 2;
    cfg.head_dim = 16;
    cfg.max_rows = 16;
    cfg.paged_pool_pages = 128;

    ModelKVCache kv_plain(cfg);
    ModelKVCache kv_spec(cfg);
    CHECK(kv_spec.sliding_layers() == 39 && kv_spec.full_layers() == 13, "Glimmer must have 39 sliding + 13 full layers");

    auto synth_logits = [](int pos, Token tok) {
        std::vector<float> l(32, -3.0f);
        const int best = (pos * 7 + tok * 3 + 5) % 32;
        const int alt = (best + 11) % 32;
        l[size_t(best)] = 4.5f;
        l[size_t(alt)] = 3.2f;
        return l;
    };

    const Tokens prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    std::vector<float> k(32), v(32);
    for (int p = 0; p < int(prompt.size()); ++p) {
        for (int l = 0; l < 52; ++l) {
            const uint64_t h = kv_token_hash(uint64_t(l + 1), prompt[size_t(p)], p);
            make_kv(h, 32, k, v);
            kv_plain.write_f32(l, p, h, k.data(), v.data());
            kv_spec.write_f32(l, p, h, k.data(), v.data());
        }
    }

    const SamplingParams sp{0.9f, 0.95f, 8, 0.0f, 1.0f, 0.0f, 20261226ull, 0};
    const int gen_n = 80;
    Tokens plain_out;
    Token anchor = 13;
    Tokens plain_ctx = prompt;
    for (int step = 0; step < gen_n; ++step) {
        const int pos = int(plain_ctx.size());
        for (int l = 0; l < 52; ++l) {
            const uint64_t h = kv_token_hash(uint64_t(l + 1), anchor, pos);
            make_kv(h, 32, k, v);
            kv_plain.write_f32(l, pos, h, k.data(), v.data());
        }
        const Token nxt = Sampler::sample(synth_logits(pos, anchor), sp, uint64_t(pos + 1));
        plain_out.push_back(nxt);
        plain_ctx.push_back(anchor);
        anchor = nxt;
    }

    SpecDecoder dec(SpecConfig{16, 4, 2, true});
    Tokens spec_out;
    Tokens spec_ctx = prompt;
    anchor = 13;
    while (int(spec_out.size()) < gen_n) {
        const int room = gen_n - int(spec_out.size());
        const int dlen = std::min(15, room - 1);
        Tokens dtoks;
        std::vector<double> dch;
        Token cur = anchor;
        for (int i = 0; i < dlen; ++i) {
            const int p = int(spec_ctx.size()) + i;
            const Token cand = (i % 3 == 2) ? ((p * 7 + cur * 3 + 16) % 32) : ((p * 7 + cur * 3 + 5) % 32);
            dtoks.push_back(cand);
            dch.push_back(0.75);
            cur = cand;
        }
        const DraftProposal draft = DraftProposal::chain(dtoks, dch, forge::sched::Source::model);
        const VerifyResult vr = dec.step(
            kv_spec,
            spec_ctx,
            anchor,
            draft,
            sp,
            room,
            {},
            [&](ModelKVCache& kv, const Tokens& row_tokens, const std::vector<int>& row_pos, const std::vector<int>&) {
                std::vector<std::vector<float>> out_logits(row_tokens.size());
                for (size_t r = 0; r < row_tokens.size(); ++r) {
                    for (int l = 0; l < 52; ++l) {
                        const uint64_t h = kv_token_hash(uint64_t(l + 1), row_tokens[r], row_pos[r]);
                        make_kv(h, 32, k, v);
                        kv.write_draft_row_f32(l, int(r), row_pos[r], h, k.data(), v.data());
                    }
                    out_logits[r] = synth_logits(row_pos[r], row_tokens[r]);
                }
                return out_logits;
            });
        spec_ctx.push_back(anchor);
        for (size_t i = 1; i < vr.path.size(); ++i) spec_ctx.push_back(draft.tokens[size_t(vr.path[i] - 1)]);
        for (Token t : vr.out) spec_out.push_back(t);
        anchor = vr.out.back();
    }

    CHECK(spec_out == plain_out, "speculative decode output must match plain 1-row decoding token-for-token");
    CHECK(dec.stats().rollbacks > 0, "expected speculative rejections/rollbacks");
    CHECK(dec.stats().wrapped_rollbacks > 0, "expected rollbacks across sliding-window wrap seam");
    CHECK(dec.stats().accepted > 0, "expected accepted draft tokens");
    kv_spec.audit();
    for (int l = 0; l < 52; ++l) {
        if (!kv_spec.is_sliding(l)) continue;
        const auto a = kv_plain.sliding(l).snapshot_window();
        const auto b = kv_spec.sliding(l).snapshot_window();
        CHECK(a.size() == b.size(), "sliding window size mismatch between plain and spec");
        for (size_t i = 0; i < a.size(); ++i) {
            CHECK(rows_equal(a[i], b[i]), "52-layer sliding KV mismatch after wrapped speculative rollbacks");
        }
    }
    std::printf("TEST hybrid_52_layer_spec_decode OK (out=%zu, passes=%lld, accepted=%lld/%lld, wrapped_rb=%lld)\n",
                spec_out.size(),
                static_cast<long long>(dec.stats().passes),
                static_cast<long long>(dec.stats().accepted),
                static_cast<long long>(dec.stats().drafted),
                static_cast<long long>(dec.stats().wrapped_rollbacks));
}

void test_prefix_cache_bookmarks() {
    StateSpec s;
    s.ring = 2176;
    s.window = 2048;
    s.slack = 64;
    s.block = 32;
    Bookmarks bm(s);
    Tokens p1(1000, 1);
    for (int i = 0; i < 1000; ++i) p1[size_t(i)] = i % 97;
    const Open o1 = bm.open(p1);
    CHECK(o1.keep == 0, "cold prefix must miss");
    bm.wrote(0, 1000);
    bm.extend(p1.begin(), p1.end());

    Tokens p2 = p1;
    p2.push_back(55);
    p2.push_back(56);
    const Open o2 = bm.open(p2);
    CHECK(o2.keep == 1000 && o2.shared == 1000, "exact prefix hit expected");

    Tokens p3 = p1;
    p3[500] = 999;
    const Open o3 = bm.open(p3);
    CHECK(o3.keep == 500 && o3.shared == 500, "partial prefix hit expected at divergence");
    std::printf("TEST prefix_cache_bookmarks OK (miss=0, hit=1000, partial=500)\n");
}

void test_astra_4_4_kv_and_copy_draft_probes() {
    {
        RingConfig cfg;
        cfg.window = 2048;
        cfg.ring = 2080;
        cfg.slack = 0;
        cfg.kv_heads = 2;
        cfg.head_dim = 16;
        SlidingRingKV unaligned(cfg);
        std::vector<float> k(32, 0.25f), v(32, -0.25f);
        for (int pos = 0; pos < 2080; ++pos) {
            unaligned.write_f32(pos, kv_token_hash(1, pos, pos), k.data(), v.data());
        }
        bool threw = false;
        try {
            (void)unaligned.build_page_refs(2079, 1u);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw, "non-page-aligned ring build_page_refs(2079) must throw invalid_argument");

        cfg.ring = 2176;
        SlidingRingKV aligned(cfg);
        for (int pos = 0; pos < 2080; ++pos) {
            aligned.write_f32(pos, kv_token_hash(1, pos, pos), k.data(), v.data());
        }
        const auto refs = aligned.build_page_refs(2079, 1u);
        const uint32_t max_pages = uint32_t(cfg.ring / kPage);
        CHECK(refs.size() == 33, "aligned ring build_page_refs(2079) should span 33 pages");
        for (const PageRef& r : refs) {
            CHECK(r.page < max_pages, "aligned ring page ref index out of range");
            CHECK((r.fill & kOwnPage) == 0, "ordinary ring KV must not set kOwnPage");
        }
    }

    {
        RingConfig cfg;
        cfg.window = 2048;
        cfg.ring = 2176;
        cfg.slack = 64;
        cfg.kv_heads = 2;
        cfg.head_dim = 16;
        cfg.max_rows = 16;
        SlidingRingKV ring(cfg);
        const size_t dim = size_t(cfg.kv_heads * cfg.head_dim);
        std::vector<float> k(dim, 0.5f), v(dim, -0.5f);
        std::vector<int8_t> ki(dim, 7), vi(dim, -7);
        std::vector<float> ks(size_t(cfg.kv_heads), 0.1f), vs(size_t(cfg.kv_heads), 0.1f);
        ring.write_f32(0, kv_token_hash(1, 7, 0), k.data(), v.data());

        ring.begin_draft(1);
        ring.write_draft_row_f32(0, 1, kv_token_hash(1, 10, 1), k.data(), v.data());
        ring.write_draft_row_f32(3, 2, kv_token_hash(1, 11, 2), k.data(), v.data());
        ring.commit_draft({0});
        CHECK(ring.slot_logical_pos(4) == -1, "rejected f32 draft into empty slot must clear slot_pos_");
        CHECK(ring.slot_hash(4) == 0, "rejected f32 draft into empty slot must clear slot_hash_");

        ring.begin_draft(2);
        ring.write_draft_row_raw(0, 2, kv_token_hash(1, 12, 2), ki.data(), vi.data(), ks.data(), vs.data());
        ring.write_draft_row_raw(2, 3, kv_token_hash(1, 13, 3), ki.data(), vi.data(), ks.data(), vs.data());
        ring.commit_draft({0});
        CHECK(ring.slot_logical_pos(4) == -1, "rejected raw draft into empty slot must clear slot_pos_");
        CHECK(ring.slot_hash(4) == 0, "rejected raw draft into empty slot must clear slot_hash_");

        ring.begin_draft(3);
        ring.write_draft_row_f32(0, 3, kv_token_hash(1, 14, 3), k.data(), v.data());
        ring.write_draft_row_f32(1, 4, kv_token_hash(1, 15, 4), k.data(), v.data());
        ring.rollback_draft();
        CHECK(ring.slot_logical_pos(3) == -1 && ring.slot_logical_pos(4) == -1, "rollback must clear previously empty draft slots");
        CHECK(ring.wrapped_rollback_count() == 0, "empty-slot draft rejections must not count as wrapped_rollbacks");
    }

    {
        const Tokens prompt = {1, 2, 3, 4, 5, 6};
        const Tokens source = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
        CopyIndex ctx_idx(prompt);
        CopyIndex src_idx(source);
        SpecDecoder dec(SpecConfig{16, 6, 3, true});
        const DraftProposal draft = dec.propose_copy(ctx_idx, &src_idx, 6, Token(7));
        const Tokens expected = {8, 9, 10, 11, 12, 13};
        CHECK(draft.tokens == expected, "propose_copy with anchor=7 must draft tokens starting at 8");
        const DraftProposal no_anchor = dec.propose_copy(ctx_idx, &src_idx, 6);
        CHECK(!no_anchor.tokens.empty() && no_anchor.tokens[0] == 7, "3-arg propose_copy remains backward compatible");
    }

    std::printf("TEST astra_4_4_kv_and_copy_draft_probes OK\n");
}

}

int main() {
    test_64k_paged_kv_indexing();
    test_sliding_ring_wrap_around_draft_undo();
    test_sampler();
    test_shared_noise_draws_the_same_distribution();
    test_a_tree_that_shares_the_draws_holds_the_words_that_are_drawn();
    test_a_copy_joins_the_tree_and_the_words_stay_the_same();
    test_hybrid_52_layer_spec_decode_matches_plain();
    test_prefix_cache_bookmarks();
    test_astra_4_4_kv_and_copy_draft_probes();
    if (failures) {
        std::fprintf(stderr, "HOST_SERVE_TESTS FAILED (%d failures)\n", failures);
        return 1;
    }
    std::printf("HOST_SERVE_TESTS PASS (0 failures)\n");
    return 0;
}
