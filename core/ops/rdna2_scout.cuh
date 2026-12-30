#pragma once
#include "rdna2_lanerow.cuh"

namespace forge::ops {

constexpr int kScoutAux = 64, kScoutBias = 62, kScoutNorm = 63, kScoutMost = 1024, kScoutTeam = 512, kTallyBins = 256, kTallyWords = 320;
__host__ __device__ constexpr size_t scout_words(int rows, int cols) { return (size_t) ((rows + 31) / 32) * 32u * (size_t) (cols / 16); }
__host__ __device__ constexpr int scout_teams(int rows) { return (rows + kScoutTeam - 1) / kScoutTeam; }

struct LanePack {
    Gptr<const char> base, high, step;
    size_t N;
    FORGE_FI LanePack(const u32* W, int rows, int cols) {
        const LaneRows at = lane_rows(Grid::Fp6, rows, cols);
        base = (Gptr<const char>) uni_g(W);
        high = base + at.high;
        step = base + at.step;
        N = (size_t) ((rows + 31) >> 5) * 32u;
    }
    FORGE_FI float read(int s, size_t row, float (&w)[16]) const {
        const size_t i = (size_t) s * N + row, g = (size_t) (s >> 3) * N + row;
        const u32x2 lo = *(Gptr<const u32x2>) (base + i * 8u);
        const u32 v[4] = {lo.x, lo.y, *(Gptr<const u32>) (high + i * 4u), 0u};
        const u32 e = *(Gptr<const u32>) (step + g * 4u);
        lane_weights<Grid::Fp6>(v, w);
        return bits_f((u32) ((int) (signed char) (e >> (((s >> 1) & 3) * 8)) + 141) << 23);
    }
};

__global__ void __launch_bounds__(32)
k_scout_spread(const u32* W_, float* spread_, int rows_, int cols_) {
    const int rows = rfl(rows_), cols = rfl(cols_), s = rfl((int) blockIdx.x), blocks = rows >> 5, hop = imax(1, blocks / 512);
    const LanePack in(W_, rows, cols);
    float sum[16] = {};
    int seen = 0;
#pragma nounroll
    for (int b = 0; b < blocks; b += hop, ++seen) {
        float w[16];
        const float k = in.read(s, (size_t) b * 32u + (size_t) lane_id(), w);
#pragma unroll
        for (int i = 0; i < 16; ++i) sum[i] += w[i] * k * w[i] * k;
    }
    const Gptr<float> spread = uni_g(spread_);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float all = wsum32(sum[i]) * rcpn((float) (seen * 32));
        if (lane_id() == 0) spread[s * 16 + i] = __builtin_sqrtf(all) + 1e-12f;
    }
}

__global__ void __launch_bounds__(256)
k_scout_codes(const u32* W_, const float* spread_, u32* codes_, float* gain_, int rows_, int cols_) {
    __shared__ float part[256];
    LdsReal* const red = (LdsReal*) part;
    const int rows = rfl(rows_), cols = rfl(cols_), blk = rfl((int) blockIdx.x), lane = lane_id(), wave = rfl((int) threadIdx.x >> 5);
    const int packs = cols >> 4, each = packs >> 3, s0 = wave * each;
    const LanePack in(W_, rows, cols);
    const Gptr<const float> spread = uni_g(spread_);
    const size_t row = (size_t) blk * 32u + (size_t) lane;
    const auto whole = [&](float v) {
        lds_barrier();
        red[wave * 32 + lane] = v;
        lds_barrier();
        float all = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) all += red[k * 32 + lane];
        return all;
    };
    float ss = 0.f;
#pragma nounroll
    for (int s = s0; s < s0 + each; ++s) {
        float w[16];
        const float k = in.read(s, row, w);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = w[i] * k * rcpn(spread[s * 16 + i]);
            ss = fmaf(v, v, ss);
        }
    }
    const float len = __builtin_sqrtf(whole(ss) * rcpn((float) cols)) + 1e-12f, inv = rcpn(len);
    float up = 0.f, down = 0.f;
    const Gptr<u32> codes = uni_g(codes_);
#pragma nounroll
    for (int s = s0; s < s0 + each; ++s) {
        float w[16];
        const float k = in.read(s, row, w);
        u32 word = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = w[i] * k * rcpn(spread[s * 16 + i]) * inv;
            const int c = v < 0.f ? (v < -0.98f ? 0 : 1) : (v < 0.98f ? 2 : 3);
            const float level = (float) (2 * c - 3);
            word |= (u32) c << (i * 2);
            up = fmaf(v, level, up);
            down = fmaf(level, level, down);
        }
        codes[(((size_t) blk * (size_t) (packs >> 2) + (size_t) (s >> 2)) * 32u + (size_t) lane) * 4u + (size_t) (s & 3)] = word;
    }
    const float a = whole(up), b = whole(down);
    if (wave == 0) uni_g(gain_)[row] = len * a * rcpn(b);
}

constexpr int scout_x_lds() { return 16; }
FORGE_JOB void scout_x_job(const Spot& spot, const float* x_, const float* spread_, u32* xq_, float* aux_, int cols_, int xs_, int T) {
    const int b = rfl(spot.job), cols = rfl(cols_), quads = cols >> 6, lane = lane_id(), wave = rfl(spot.tid >> 5);
    if (b >= rfl(T)) return;
    LdsReal* const red = (LdsReal*) spot.lds;
    const Gptr<const float> x = uni_g(x_) + (size_t) b * (size_t) rfl(xs_), spread = uni_g(spread_);
    const Gptr<signed char> to = (Gptr<signed char>) (uni_g(xq_) + (size_t) b * (size_t) (cols >> 2));
    const Gptr<float> aux = uni_g(aux_) + (size_t) b * kScoutAux;
    float bias = 0.f, power = 0.f;
#pragma nounroll
    for (int q = wave; q < quads; q += 8) {
        const int at = q * 64 + lane * 2;
        const f32x2 v = *(Gptr<const f32x2>) (x + at), d = *(Gptr<const f32x2>) (spread + at);
        const float p = v.x * d.x, r = v.y * d.y, top = wmax32(fmaxf(fabsf(p), fabsf(r)));
        const float k = top > 0.f ? 127.f * rcpn(top) : 0.f, step = top * (1.f / 127.f);
        const int i = (int) __builtin_rintf(p * k), j = (int) __builtin_rintf(r * k), n = at & 15, m = n + 1, line = at & ~15;
        to[line + (n & 3) * 4 + (n >> 2)] = (signed char) i;
        to[line + (m & 3) * 4 + (m >> 2)] = (signed char) j;
        bias -= 3.f * step * (float) wsum32i(i + j);
        power += wsum32(p * p + r * r);
        if (lane == 0) aux[q] = 2.f * step;
    }
    if (lane == 0) {
        red[wave] = bias;
        red[8 + wave] = power;
    }
    lds_barrier();
    if (spot.tid == 0) {
        float s = 0.f, n = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s += red[k];
            n += red[8 + k];
        }
        aux[kScoutBias] = s;
        aux[kScoutNorm] = __builtin_sqrtf(n);
    }
}
__global__ void __launch_bounds__(256)
k_scout_x(const float* x, const float* spread, u32* xq, float* aux, int cols, int xs, int T) {
    __shared__ u32 lds[scout_x_lds()];
    scout_x_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, x, spread, xq, aux, cols, xs, T);
}

template <int B> constexpr int scout_scan_lds() { return 8 * B; }
template <int B>
FORGE_JOB void scout_scan_job(const Spot& spot, const u32* codes_, const float* gain_, const u32* xq_, const float* aux_, float* out_, float* gm_, int rows_, int cols_, int T_) {
    constexpr int R = 2;
    LdsReal* const red = (LdsReal*) spot.lds;
    const int rows = rfl(rows_), cols = rfl(cols_), T = rfl(T_), quads = cols >> 6, j = rfl(spot.job), wave = rfl(spot.tid >> 5), lane = lane_id();
    const int nblk = (rows + 31) >> 5, words = cols >> 2;
    const Gptr<const u32> codes = uni_g(codes_);
    const Sptr<u32> X = (Sptr<u32>) uni(xq_);
    const Sptr<float> aux = (Sptr<float>) uni(aux_);
    int blk[R];
#pragma unroll
    for (int r = 0; r < R; ++r) blk[r] = imin(j * 16 + wave * R + r, nblk - 1);
    float acc[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
#pragma nounroll
    for (int q = 0; q < quads; q += 2) {
        u32x4 v[2][R];
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int r = 0; r < R; ++r) v[g][r] = ((Gptr<const u32x4>) (codes + ((size_t) blk[r] * (size_t) quads + (size_t) (q + g)) * 128u))[lane];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            int sum[R][B];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int b = 0; b < B; ++b) sum[r][b] = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int from = once((q + g) * 16 + h * 8);
                u32 x[B][8];
#pragma unroll
                for (int b = 0; b < B; ++b)
#pragma unroll
                    for (int e = 0; e < 8; ++e) x[b][e] = X[(size_t) b * words + (size_t) from + e];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const u32 c = (v[g][r][h * 2 + (e >> 2)] >> ((e & 3) * 2)) & 0x03030303u;
#pragma unroll
                        for (int b = 0; b < B; ++b) sum[r][b] = dot4(c, x[b][e], sum[r][b]);
                    }
                if constexpr (B > 1) FORGE_PIN();
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float k = aux[(size_t) b * kScoutAux + (size_t) (q + g)];
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r][b] = fmaf((float) sum[r][b], k, acc[r][b]);
            }
        }
    }
    const Gptr<const float> gain = uni_g(gain_);
    const Gptr<float> out = uni_g(out_), gm = uni_g(gm_);
    float k[R];
#pragma unroll
    for (int r = 0; r < R; ++r) k[r] = gain[(size_t) blk[r] * 32u + (size_t) lane];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float bias = aux[(size_t) b * kScoutAux + kScoutBias];
        float top = -__builtin_inff();
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float a = (acc[r][b] + bias) * k[r];
            top = fmaxf(top, a);
            if (b < T && blk[r] == j * 16 + wave * R + r) out[(size_t) b * (size_t) rows + (size_t) blk[r] * 32u + (size_t) lane] = a;
        }
        top = wmax32(top);
        if (lane == 0) red[wave * B + b] = top;
    }
    lds_barrier();
    if (spot.tid < B) {
        const int b = spot.tid;
        float top = red[b];
#pragma unroll
        for (int w = 1; w < 8; ++w) top = fmaxf(top, red[w * B + b]);
        if (b < T) gm[(size_t) b * 512u + (size_t) j] = top;
    }
}
template <int B>
__global__ void __launch_bounds__(256)
k_scout_scan(const u32* codes, const float* gain, const u32* xq, const float* aux, float* out, float* gm, int rows, int cols, int T) {
    __shared__ u32 lds[scout_scan_lds<B>()];
    scout_scan_job<B>(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, codes, gain, xq, aux, out, gm, rows, cols, T);
}

FORGE_FI u32 f_bits(float f) { return __builtin_bit_cast(u32, f); }
constexpr int scout_bar_lds() { return 512; }
FORGE_JOB void scout_bar_job(const Spot& spot, const float* gm_, const float* aux_, float* bar_, int* cnt_, u32* tally_, int teams_, int want_, float cut, float blur) {
    LdsReal* const v = (LdsReal*) spot.lds;
    const int b = rfl(spot.job), n = rfl(teams_), rank = imin(n, rfl(want_)) - 1, tid = spot.tid;
    const Gptr<const float> gm = uni_g(gm_) + (size_t) b * 512u;
    const Gptr<float> bar = uni_g(bar_);
    const Gptr<int> cnt = uni_g(cnt_);
    const float soft = aux_ ? blur * uni_g(aux_)[(size_t) b * kScoutAux + kScoutNorm] : 0.f;
    const Gptr<u32> tally = uni_g(tally_) + (size_t) b * kTallyWords;
    if (tally_) tally[tid] = 0u;
    for (int i = tid; i < 512; i += 256) v[i] = i < n ? gm[i] : -__builtin_inff();
    lds_barrier();
    float best = -__builtin_inff(), at = -__builtin_inff();
    for (int i = tid; i < n; i += 256) {
        const float me = v[i];
        int above = 0;
#pragma nounroll
        for (int j = 0; j < ((n + 31) & ~31); ++j) {
            const int k = j ^ (lane_id() & 31);
            const float o = k < n ? v[k] : -__builtin_inff();
            above += o > me || (o == me && k < i) ? 1 : 0;
        }
        if (above == 0) best = me;
        if (above == rank) at = me;
    }
    lds_barrier();
    if (tid < 8) v[tid] = 0.f;
    lds_barrier();
    best = wmax32(best);
    at = wmax32(at);
    if (lane_id() == 0) {
        v[16 + (tid >> 5)] = best;
        v[24 + (tid >> 5)] = at;
    }
    lds_barrier();
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            best = fmaxf(best, v[16 + k]);
            at = fmaxf(at, v[24 + k]);
        }
        const float low = fmaxf(tally_ ? at - soft : at, best - cut - soft);
        bar[b] = low;
        cnt[b] = 0;
        if (tally_) tally[kTallyBins] = f_bits((float) (kTallyBins - 1) / fmaxf(best - low, 1e-6f));
    }
}
__global__ void __launch_bounds__(256)
k_scout_bar(const float* gm, const float* aux, float* bar, int* cnt, u32* tally, int teams, int want, float cut, float blur) {
    __shared__ u32 lds[scout_bar_lds()];
    scout_bar_job(Spot{(int) blockIdx.x, (int) threadIdx.x, (LdsWord*) lds}, gm, aux, bar, cnt, tally, teams, want, cut, blur);
}

FORGE_JOB void scout_tally_job(const Spot& spot, const float* score_, const float* bar_, u32* tally_, int rows_, int teams_) {
    const int teams = rfl(teams_), rows = rfl(rows_), b = rfl((int) ((u32) spot.job / (u32) teams)), team = rfl((int) ((u32) spot.job % (u32) teams)), lane = lane_id();
    const Gptr<const float> score = uni_g(score_) + (size_t) b * (size_t) rows;
    const Gptr<u32> tally = uni_g(tally_) + (size_t) b * kTallyWords;
    const float bar = uni_g(bar_)[b], fine = bits_f(tally[kTallyBins]);
#pragma nounroll
    for (int k = 0; k < kScoutTeam / 32; ++k) {
        const int row = team * kScoutTeam + k * 32 + lane;
        if (row >= rows) break;
        const float v = score[row];
        if (v >= bar) atomicAdd(tally_ + (size_t) b * kTallyWords + (size_t) imin((int) ((v - bar) * fine), kTallyBins - 1), 1u);
    }
}
__global__ void __launch_bounds__(32)
k_scout_tally(const float* score, const float* bar, u32* tally, int rows, int teams) {
    scout_tally_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, score, bar, tally, rows, teams);
}

FORGE_JOB void scout_trim_job(const Spot& spot, const u32* tally_, float* bar_) {
    constexpr int kEach = kTallyBins / 32;
    const int b = rfl(spot.job), lane = lane_id();
    const Gptr<const u32> tally = uni_g(tally_) + (size_t) b * kTallyWords;
    float many[kEach];
#pragma unroll
    for (int i = 0; i < kEach; ++i) many[i] = (float) tally[lane * kEach + i];
    const auto from = [&](int bin) {
        float mine = 0.f;
#pragma unroll
        for (int i = 0; i < kEach; ++i) mine += lane * kEach + i >= bin ? many[i] : 0.f;
        return wsum32(mine);
    };
    const float most = (float) (kScoutMost - 24);
    if (from(0) <= most) return;
    int at = 0;
#pragma nounroll
    for (int step = kTallyBins / 2; step > 0; step >>= 1) at += from(at + step) > most ? step : 0;
    ++at;
    if (at < kTallyBins && from(at) > 0.f && lane == 0) bar_[b] += (float) at / bits_f(tally[kTallyBins]);
}
__global__ void __launch_bounds__(32)
k_scout_trim(const u32* tally, float* bar) {
    scout_trim_job(Spot{(int) blockIdx.x, (int) threadIdx.x, nullptr}, tally, bar);
}

template <int COLS>
FORGE_JOB void scout_exact_job(int wave_, int waves_, const u32* W_, const float* x_, const int* cnt_, const int* ids_, int* told_, float* vals_, float* back_, int rows_, int xs_, int offset_, int T_) {
    constexpr int P = COLS / 512;
    static_assert(COLS % 512 == 0);
    const int rows = rfl(rows_), xs = rfl(xs_), offset = rfl(offset_), T = rfl(T_), lane = lane_id(), waves = rfl(waves_);
    const LanePack in(W_, rows, COLS);
    const Gptr<const int> cnt = uni_g(cnt_), ids = uni_g(ids_);
    const Gptr<float> vals = uni_g(vals_), back = uni_g(back_);
    const Gptr<int> told = uni_g(told_);
#pragma nounroll
    for (int b = 0; b < T; ++b) {
        const int many = imin(rfl(cnt[b]), kScoutMost);
        const Gptr<const float> x = uni_g(x_) + (size_t) b * (size_t) xs;
#pragma nounroll
        for (int n = rfl(wave_); n < many; n += waves) {
            const int row = rfl(ids[(size_t) b * kScoutMost + (size_t) n]);
            float acc = 0.f;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const int s = p * 32 + lane;
                float w[16];
                const float k = in.read(s, (size_t) row, w);
                float part = 0.f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const f32x4 v = *(Gptr<const f32x4>) (x + (size_t) s * 16u + h * 4);
                    part = fmaf(w[h * 4], v.x, fmaf(w[h * 4 + 1], v.y, fmaf(w[h * 4 + 2], v.z, fmaf(w[h * 4 + 3], v.w, part))));
                }
                acc = fmaf(part, k, acc);
            }
            const float all = wsum32(acc);
            if (lane == 0) {
                if (told_) {
                    told[(size_t) b * kScoutMost + (size_t) n] = row + offset;
                    vals[(size_t) b * kScoutMost + (size_t) n] = all;
                }
                if (back_) back[(size_t) b * (size_t) rows + (size_t) row] = all;
            }
        }
    }
}
template <int COLS>
__global__ void __launch_bounds__(256)
k_scout_exact(const u32* W, const float* x, const int* cnt, const int* ids, int* told, float* vals, float* back, int rows, int xs, int offset, int T, int jobs) {
    scout_exact_job<COLS>((int) (blockIdx.x * 8u + (threadIdx.x >> 5)), jobs * 8, W, x, cnt, ids, told, vals, back, rows, xs, offset, T);
}

constexpr float kScoutBlur = 6.f;
struct ScoutMat {
    u32* codes = nullptr;
    float *gain = nullptr, *spread = nullptr;
    float blur = 0.f;
};

}
