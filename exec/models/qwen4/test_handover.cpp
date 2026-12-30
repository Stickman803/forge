#include "qwen4_kernels.cuh"
#include "group.cuh"
#include "indexer.cuh"
#include "reader.cuh"
#include "handover.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace forge::qwen4;
using forge::u32;
using D = DeltaHalf;

static std::mt19937 rng(9);
static int bad = 0;
static void tell(const char* what, bool fine) {
    std::printf("%s: %s\n", what, fine ? "OK" : "WRONG");
    bad += !fine;
}
static void move(Launch& run, const void* from, void* to, Runs r, bool into) {
    run(r.teams(), 256, k_move_runs, (const u32*) from, (u32*) to, r.words, into ? r.from_step : r.to_step, into ? r.to_step : r.from_step, r.count);
}
static int plain_of(int card, int h) {
    const int pack = card * 16 + h;
    return pack / 2 + 16 * (pack % 2);
}

int main() {
    std::normal_distribution<float> nd;
    Launch run;
    const size_t state_words = D::state_words();
    std::vector<float> state[2], back[2], stage(state_words), whole((size_t) 32 * 128 * 128, NAN);
    std::vector<u32> half(D::half_words());
    for (int c = 0; c < 2; ++c) {
        state[c].resize(state_words);
        back[c].resize(state_words);
        for (float& v : state[c]) v = nd(rng);
        run(D::VH, 128, k_state_out<D>, state[c].data(), stage.data());
        move(run, stage.data(), whole.data() + (size_t) c * STATE_RUNS.words, STATE_RUNS, true);
    }
    bool fine = true;
    for (int c = 0; c < 2; ++c)
        for (int h = 0; h < 16; ++h)
            for (int col = 0; col < 128; ++col)
                for (int k = 0; k < 128; ++k) fine &= whole[(size_t) (k * 32 + plain_of(c, h)) * 128 + col] == state[c][(size_t) (h * 128 + col) * 128 + k];
    tell("recurrence, both halves into the whole", fine);
    fine = true;
    for (int c = 0; c < 2; ++c) {
        std::vector<float> part(state_words);
        move(run, whole.data() + (size_t) c * STATE_RUNS.words, part.data(), STATE_RUNS, false);
        run(D::VH, 128, k_state_in<D>, part.data(), back[c].data(), half.data());
        fine &= back[c] == state[c];
        for (int h = 0; h < 16; ++h)
            for (int col = 0; col < 128; ++col)
                for (int k = 0; k < 128; k += 2) {
                    const u32 w = half[(size_t) (h * 2 * 128 + col) * D::HP + (size_t) (k / 64) * 128 * D::HP + k % 64 / 2];
                    _Float16 two[2];
                    std::memcpy(two, &w, 4);
                    fine &= two[0] == (_Float16) state[c][(size_t) (h * 128 + col) * 128 + k] && two[1] == (_Float16) state[c][(size_t) (h * 128 + col) * 128 + k + 1];
                }
    }
    tell("recurrence, back with its half copy", fine);

    std::vector<float> past((size_t) 3 * D::ROW), again(past.size()), plain(PAST_WORDS), conv((size_t) 8192 * 3, NAN);
    fine = true;
    for (int c = 0; c < 2; ++c) {
        for (float& v : past) v = nd(rng);
        run(D::ROW / 128, 128, k_past_move<D>, past.data(), plain.data(), 1);
        move(run, plain.data(), conv.data() + (size_t) c * PAST_RUNS.words, PAST_RUNS, true);
        for (int t = 0; t < 3; ++t)
            for (int g = 0; g < 32; ++g)
                for (int i = 0; i < 128; ++i) {
                    const int ch = g < 8 ? c * 8 + g : g < 16 ? 16 + c * 8 + g - 8 : 32 + plain_of(c, g - 16);
                    fine &= conv[(size_t) (ch * 128 + i) * 3 + t] == past[(size_t) t * D::ROW + g * 128 + i];
                }
        std::fill(plain.begin(), plain.end(), 0.f);
        move(run, conv.data() + (size_t) c * PAST_RUNS.words, plain.data(), PAST_RUNS, false);
        run(D::ROW / 128, 128, k_past_move<D>, again.data(), plain.data(), 0);
        fine &= again == past;
    }
    tell("convolution, there and back", fine);

    const int blocks = 50, first = 20, cells = blocks * 4, start = first * 4, pages = 6;
    std::vector<u32> K(AttnHalf::key_words(pages)), V(AttnHalf::value_words(pages)), K2(K.size()), V2(V.size()), k((size_t) blocks * BLOCK_WORDS), v(k.size()), wk(k.size() * 2), wv(k.size() * 2);
    std::vector<float> meta(AttnHalf::meta_words(pages)), meta2(meta.size());
    std::vector<Half> ks((size_t) cells * SCALES), vs(ks.size()), wks(ks.size() * 2), wvs(ks.size() * 2);
    fine = true;
    bool same = true;
    double worst = 0;
    for (int c = 0; c < 2; ++c) {
        for (int p = start; p < start + cells; ++p) {
            for (int i = 0; i < 256; ++i) {
                ((int8_t*) K.data())[(size_t) p * 256 + i] = (int8_t) (i == p % 256 ? 127 : (int) (rng() % 255) - 127);
                ((int8_t*) V.data())[(size_t) (p / 4) * 1024 + i * 4 + p % 4] = (int8_t) (i == (p + 9) % 256 ? -127 : (int) (rng() % 255) - 127);
            }
            const float mk = (float) (_Float16) (std::exp(nd(rng)) / 127), mv = (float) (_Float16) (std::exp(nd(rng)) / 127);
            meta[meta_at((u32) p, 0)] = mk;
            meta[meta_at((u32) p, 1)] = std::log2(mv * 127);
            meta[meta_at((u32) p, 2)] = 1 / mv;
        }
        run((cells + 7) / 8, 256, k_cells_out, K.data(), V.data(), meta.data(), k.data(), v.data(), ks.data(), vs.data(), start, cells);
        move(run, k.data(), wk.data() + c * BLOCK_WORDS, cell_runs(blocks), true);
        move(run, v.data(), wv.data() + c * BLOCK_WORDS, cell_runs(blocks), true);
        move(run, ks.data(), (u32*) wks.data() + c * BLOCK_SCALES, scale_runs(blocks), true);
        move(run, vs.data(), (u32*) wvs.data() + c * BLOCK_SCALES, scale_runs(blocks), true);
        for (int i = 0; i < cells; ++i) {
            const int p = start + i, row = i / 4 * 8 + c * 4 + i % 4;
            for (int j = 0; j < 256; ++j) {
                fine &= ((int8_t*) wk.data())[(size_t) row * 256 + j] == ((int8_t*) K.data())[(size_t) p * 256 + j];
                fine &= ((int8_t*) wv.data())[(size_t) row * 256 + j] == ((int8_t*) V.data())[(size_t) (p / 4) * 1024 + j * 4 + p % 4];
            }
            for (int s = 0; s < 4; ++s) {
                fine &= (float) wks[(size_t) row * 4 + s] == meta[meta_at((u32) p, 0)];
                worst = std::max(worst, std::fabs((double) wvs[(size_t) row * 4 + s] * meta[meta_at((u32) p, 2)] - 1));
            }
        }
        move(run, wk.data() + c * BLOCK_WORDS, k.data(), cell_runs(blocks), false);
        move(run, wv.data() + c * BLOCK_WORDS, v.data(), cell_runs(blocks), false);
        move(run, (u32*) wks.data() + c * BLOCK_SCALES, ks.data(), scale_runs(blocks), false);
        move(run, (u32*) wvs.data() + c * BLOCK_SCALES, vs.data(), scale_runs(blocks), false);
        run((cells + 7) / 8, 256, k_cells_in, K2.data(), V2.data(), meta2.data(), k.data(), v.data(), ks.data(), vs.data(), start, cells);
        for (int p = start; p < start + cells; ++p) {
            for (int j = 0; j < 256; ++j) {
                same &= ((int8_t*) K2.data())[(size_t) p * 256 + j] == ((int8_t*) K.data())[(size_t) p * 256 + j];
                same &= ((int8_t*) V2.data())[(size_t) (p / 4) * 1024 + j * 4 + p % 4] == ((int8_t*) V.data())[(size_t) (p / 4) * 1024 + j * 4 + p % 4];
            }
            for (int w = 0; w < 3; ++w) worst = std::max(worst, (double) std::fabs(meta2[meta_at((u32) p, w)] - meta[meta_at((u32) p, w)]) / std::max(1.f, std::fabs(meta[meta_at((u32) p, w)])));
        }
    }
    tell("keys and values, both heads into the whole", fine);
    fine = true;
    for (int c = 0; c < 2; ++c) {
        std::vector<int> seat((size_t) first + blocks);
        for (int b = 0; b < blocks; ++b) seat[(size_t) first + b] = b % 3 == 1 ? -1 : blocks - 1 - b;
        const u32 none = 0xabababab;
        const auto seated = [&](const u32* from, Runs r) {
            std::vector<u32> near_((size_t) blocks * r.to_step, none);
            run(r.teams(), 256, k_seat_runs, from, near_.data() + c * r.words, seat.data(), first, r.words, r.from_step, r.to_step, r.count);
            for (int b = 0; b < blocks; ++b)
                for (int half = 0; half < 2; ++half)
                    for (int i = 0; i < r.words; ++i) {
                        const u32 have = near_[(size_t) (blocks - 1 - b) * r.to_step + half * r.words + i];
                        fine &= have == (half != c || b % 3 == 1 ? none : from[(size_t) b * r.from_step + i]);
                    }
        };
        seated(k.data(), cell_runs(blocks));
        seated((const u32*) ks.data(), scale_runs(blocks));
    }
    tell("keys and values into the blocks the card holds", fine);
    fine = true;
    for (int n = 1; n <= 9; ++n) {
        std::memset(k.data(), 0x7f, k.size() * 4);
        std::memset(v.data(), 0x7f, v.size() * 4);
        std::memset(ks.data(), 0x7f, ks.size() * 2);
        std::memset(vs.data(), 0x7f, vs.size() * 2);
        run((n + 7) / 8, 256, k_cells_out, K.data(), V.data(), meta.data(), k.data(), v.data(), ks.data(), vs.data(), start, n);
        for (int i = 0; i < (n + 3) / 4 * 4; ++i) {
            for (int j = 0; j < 256; ++j) {
                fine &= ((int8_t*) k.data())[(size_t) i * 256 + j] == (i < n ? ((int8_t*) K.data())[(size_t) (start + i) * 256 + j] : 0);
                fine &= ((int8_t*) v.data())[(size_t) i * 256 + j] == (i < n ? ((int8_t*) V.data())[(size_t) ((start + i) / 4) * 1024 + j * 4 + i % 4] : 0);
            }
            for (int s = 0; s < 4 && i >= n; ++s) fine &= ks[(size_t) i * 4 + s] == 0 && vs[(size_t) i * 4 + s] == 0;
        }
    }
    tell("the rest of an unfinished block is empty", fine);
    tell("keys and values, back", same);
    std::printf("worst scale difference %.1e\n", worst);
    bad += worst > 2e-3;

    std::vector<Half> rows((size_t) IDX_RING * IDX_D), rows2(rows.size());
    std::vector<float> tail((size_t) 3 * IDX_D);
    for (Half& x : rows) x = (Half) nd(rng);
    fine = true;
    for (int n : {2051, 4098, 7}) {
        run(1, 128, k_tail_move, rows.data(), tail.data(), n, 1);
        run(1, 128, k_tail_move, rows2.data(), tail.data(), n, 0);
        for (int p = n / 4 * 4; p < n; ++p)
            for (int d = 0; d < IDX_D; ++d) {
                const size_t at = (size_t) (p % IDX_RING) * IDX_D + d;
                fine &= tail[(size_t) (p % 4) * IDX_D + d] == (float) rows[at] && rows2[at] == rows[at];
            }
    }
    tell("indexer rows of an unfinished block", fine);
    fine = true;
    const int picks = 37;
    std::vector<float> keys((size_t) picks * IDX_D), opened((size_t) picks * IDX_D), size(picks);
    std::vector<u32> small((size_t) picks * (IDX_D / 4));
    for (float& x : keys) x = nd(rng);
    std::fill(keys.begin() + 5 * IDX_D, keys.begin() + 6 * IDX_D, 0.f);
    run(picks, 32, k_keys_pack, keys.data(), small.data(), size.data(), picks);
    run(picks, 32, k_keys_open, small.data(), size.data(), opened.data(), picks);
    for (int i = 0; i < picks * IDX_D; ++i) fine &= std::fabs(opened[(size_t) i] - keys[(size_t) i]) <= .5001f * size[(size_t) i / IDX_D];
    tell("indexer keys in bytes", fine);
    std::printf("HANDOVER %s\n", bad ? "FAILED" : "OK");
    return bad;
}
