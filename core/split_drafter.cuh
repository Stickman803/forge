#pragma once
#include "split_glimmer.cuh"

namespace forge::split::draft {

constexpr int KV = 4, UNITS = QH + 2 * KV, ROWS_Q = UNITS * HD, WIN = 2048, SEL = 256, ROOTS = 5, LAYERS_D = 5;
constexpr int SPAN = 16, SPANS = HH / SPAN, BENDS = 4, ROWS_B = BENDS * SPANS;
constexpr int HOLD = (WIN / BLOCK + 1) * BLOCK * HD / 2, ROWS_C = LAYERS_D * 2 * KV * HD;
constexpr int PARTS_B = 13, PARTS_Q = 4, PARTS_C = 2, PARTS_L = 13, WIDE = 8;
constexpr float kQuery = 0.08838834764831845f, kFloor = 5.9604645e-8f;
static_assert(QH % KV == 0 && ROWS_B % 32 == 0 && HH / 16 % (PARTS_B * AHEAD_K) == 0 && HH / 256 == PARTS_L);

FORGE_FI float real(u32 x) { return __builtin_bit_cast(float, x); }
FORGE_FI float norm_of(const u32* x, int own, int b) {
    typedef Half<H> S;
    const Gptr<const u32> mine = (Gptr<const u32>) x + own * S::WORDS, theirs = (Gptr<const u32>) x + (1 - own) * S::WORDS;
    return real(theirs[S::SCALE + b]) * real(theirs[S::SHARE + b]) * rcpn(real(mine[S::SCALE + b]));
}
template <int P> FORGE_FI float bend_of(Gptr<const float> dyn, int b, int row) {
    float d = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) d += dyn[((size_t) p * B + b) * ROWS_B + row];
    return d;
}

#if FORGE_FAST_BEND
template <int C>
FORGE_FI void send_tiles_plain(const u32* x, int own, Tx tx, u32 tag, int g) {
    typedef Half<C> S;
    const Gptr<const u32> mine = (Gptr<const u32>) x + own * S::WORDS;
#pragma unroll
    for (int j = 0; j < (S::SUMS + TAKERS * 1024 - 1) / (TAKERS * 1024); ++j) {
        const int i = ((g + j * TAKERS) * 256 + threadIdx.x) * 4;
        if (i < S::SUMS) (tx + i).store(*(Gptr<const v4>) (mine + i));
    }
    drain();
    lds_barrier();
    const int b = g + threadIdx.x * TAKERS;
    if (b < B) seal(tx + (size_t) S::SUMS + b * kFlag, tag, __builtin_bit_cast(float, (u32) mine[S::SCALE + b]), __builtin_bit_cast(float, (u32) mine[S::SHARE + b]));
}
template <int C, bool NORM>
FORGE_FI void receive_tiles_plain(u32* x, int own, const Wire& wire, u32* ready, u32 tag, int g) {
    typedef Half<C> S;
    const Gptr<const u32> mine = (Gptr<const u32>) x + own * S::WORDS;
    const Gptr<u32> to = (Gptr<u32>) x + (1 - own) * S::WORDS;
    const int b = g + threadIdx.x * TAKERS;
    if (b < B) {
        const v4 s = wire.sealed(wire.rx + S::SUMS + b * kFlag, tag, C);
        const float sc = __builtin_bit_cast(float, (u32) s.y), ss = __builtin_bit_cast(float, (u32) s.z);
        const float own_sc = __builtin_bit_cast(float, (u32) mine[S::SCALE + b]), own_ss = __builtin_bit_cast(float, (u32) mine[S::SHARE + b]);
        const float n = NORM ? rsqn(fmaf(own ? ss + own_ss : own_ss + ss, 1.f / C, 1e-5f)) : 1.f;
        to[S::SCALE + b] = __builtin_bit_cast(u32, sc * n);
        to[S::SHARE + b] = __builtin_bit_cast(u32, own_sc / sc);
    }
    lds_barrier();
#pragma unroll
    for (int j = 0; j < (S::SUMS + TAKERS * 1024 - 1) / (TAKERS * 1024); ++j) {
        const int i = ((g + j * TAKERS) * 256 + threadIdx.x) * 4;
        if (i < S::SUMS) *(Gptr<v4>) (to + i) = fresh(wire.rx + i);
    }
    drain();
    lds_barrier();
    if (threadIdx.x == 0) (void) atomicAdd(ready, 1u);
}
#endif

template <int P>
__global__ void __launch_bounds__(256) bend(const uint4* w, const float* rs, u32* x, float* out_, V* tx, V* rx, V* rx_stop, V* tx_stop, u32* ledger, u32* ready, u32 want, u32 read, u32 tag, int own) {
    typedef Half<H> S;
    constexpr int STEPS = HH / 16, RB = ROWS_B / 32;
    const int g = blockIdx.x;
    if (g < TAKERS) {
        if (tx) {
#if FORGE_FAST_BEND
            if constexpr (TILED) send_tiles_plain<H>(x, own, Tx(tx), tag, g);
            else give_half<H>(x, own, Tx(tx), tag, g);
#else
            give_half<H>(x, own, Tx(tx), tag, g);
#endif
        }
        return;
    }
    if (g < 2 * TAKERS) {
#if FORGE_FAST_BEND
        if constexpr (TILED) receive_tiles_plain<H, true>(x, own, {rx, rx_stop, tx_stop, ledger, read}, ready, tag, g - TAKERS);
        else take_half<H, true>(x, own, {rx, rx_stop, tx_stop, ledger, read}, ready, tag, g - TAKERS);
#else
        take_half<H, true>(x, own, {rx, rx_stop, tx_stop, ledger, read}, ready, tag, g - TAKERS);
#endif
        return;
    }
    const unsigned j = rfl((int) ((g - 2 * TAKERS) * 8 + (threadIdx.x >> 5))), rb = j % RB, p = j / RB, lane = lane_id();
    if (j >= RB * P) return;
    constexpr int LONG = STEPS / P;
    float y[B];
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = 0.f;
#pragma nounroll
    for (int h = 0; h < 2; ++h) {
        const int half = own ^ h;
        const u32 FORGE_AS4* const X = (const u32 FORGE_AS4*) x + half * S::WORDS;
        if (h) {
            wait_ready(ready, want);
            const float FORGE_AS4* const share = (const float FORGE_AS4*) (X + S::SHARE);
#pragma unroll
            for (int b = 0; b < B; ++b) y[b] *= share[b];
        }
#if FORGE_FAST_BEND
        constexpr size_t W_STEP = (size_t) RB * 32;
        Gptr<const u32x4> W = (Gptr<const u32x4>) w + ((size_t) (half * STEPS + p * LONG) * RB + rb) * 32 + lane;
#else
        constexpr size_t W_STEP = 32;
        Gptr<const u32x4> W = (Gptr<const u32x4>) w + ((size_t) (rb * 2 + half) * STEPS + p * LONG) * 32 + lane;
#endif
        const u32x16 FORGE_AS4* const at = (const u32x16 FORGE_AS4*) (X + (size_t) p * LONG * 4 * B);
        int acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0;
        u32x4 v[AHEAD_K];
#pragma unroll
        for (int i = 0; i < AHEAD_K; ++i) v[i] = W[(size_t) i * W_STEP];
        u32x16 line[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) line[c] = at[c];
#pragma nounroll
        for (int s = 0; s < LONG; s += AHEAD_K)
#pragma unroll
            for (int i = 0; i < AHEAD_K; ++i) {
                const u32x4 t = v[i];
                v[i] = W[(size_t) (s + i + AHEAD_K) * W_STEP];
                FORGE_PIN();
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int b = 0; b < B; ++b) acc[b] = dot4(t[c], line[c & 1][b], acc[b]);
                    FORGE_PIN();
                    line[c & 1] = at[(s + i) * 4 + 2 + c];
                    FORGE_PIN();
                }
            }
#pragma unroll
        for (int b = 0; b < B; ++b) y[b] += (float) acc[b];
    }
    const float FORGE_AS4* const scale = (const float FORGE_AS4*) ((const u32 FORGE_AS4*) x + (1 - own) * S::WORDS + S::SCALE);
    const float r = ((Gptr<const float>) rs)[rb * 32 + lane];
    const Gptr<float> out = (Gptr<float>) out_ + (size_t) p * B * ROWS_B + rb * 32 + lane;
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t) b * ROWS_B] = y[b] * scale[b] * r;
}

template <int P>
__global__ void __launch_bounds__(256) lean(const float* res, const float* pre, const float* base, const float* dyn_, const u32* from, u32* to, int own, int cut) {
    typedef Cols<HH, 8> C;
    __shared__ float red[8];
    const int b = blockIdx.x, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const Gptr<const float> dyn = uni_g(dyn_);
    const float now = norm_of(from, own, b), before = b && b != cut ? norm_of(from, own, b - 1) : 0.f;
    float z[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8, s = col / SPAN;
            float r[8], last[8], g[8], k[8], l[8];
            load8(uni_g(res) + (size_t) b * HH + col, r);
            load8(uni_g(res) + (size_t) (b ? b - 1 : 0) * HH + col, last);
            load8(uni_g(pre) + col, g);
            load8(uni_g(base) + col, k);
            load8(uni_g(base) + HH + col, l);
            const float d = bend_of<P>(dyn, b, s), e = bend_of<P>(dyn, b, SPANS + s);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                z[i][j] = g[j] * fmaf((k[j] + d) * now, r[j], (l[j] + e) * before * last[j]);
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    }
    keep_half<H, HH, 8>(z, to + own * Half<H>::WORDS, b, w, act_scale(team_max<8>(am, w, (LdsReal*) red)), 0.f);
}

template <int P, int DP, bool LAST>
__global__ void __launch_bounds__(256) lift(float* res, const float* part, const float* pre, const float* base, const float* dyn_, u32* x, float* kept, int own, int cut) {
    typedef Cols<HH, 8> C;
    __shared__ float red[16];
    const int b = blockIdx.x, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const Gptr<const float> dyn = uni_g(dyn_);
    float z[C::NG][8], ss = 0.f, am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            const Gptr<float> at = uni_g(res) + (size_t) b * HH + col;
            float r[8], g[8];
            load8(at, r);
            load8(uni_g(pre) + col, g);
            if constexpr (P > 0) {
                const int s = col / SPAN;
                float y[8], last[8], k[8], l[8];
                load_parts<P>(uni_g(part) + (size_t) b * HH + col, (size_t) B * HH, 1.f, y);
                load_parts<P>(uni_g(part) + (size_t) (b ? b - 1 : 0) * HH + col, (size_t) B * HH, b && b != cut ? 1.f : 0.f, last);
                load8(uni_g(base) + 2 * HH + col, k);
                load8(uni_g(base) + 3 * HH + col, l);
                const float d = bend_of<DP>(dyn, b, 2 * SPANS + s), e = bend_of<DP>(dyn, b, 3 * SPANS + s);
#pragma unroll
                for (int j = 0; j < 8; ++j) r[j] += fmaf(k[j] + d, y[j], (l[j] + e) * last[j]);
                store8(at, r);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss = fmaf(r[j], r[j], ss);
                z[i][j] = r[j] * g[j];
                am = fmaxf(am, fabsf(z[i][j]));
                if constexpr (LAST) uni_g(kept)[(size_t) (col + j) * B + b] = z[i][j];
            }
        }
    }
    team_sum_max<8>(ss, am, w, (LdsReal*) red);
    keep_half<H, HH, 8>(z, x + own * Half<H>::WORDS, b, w, act_scale(am), ss);
}

__global__ void __launch_bounds__(256) begin(const float* anchor, const float* mask, float* res, const float* anchor_two, int cut) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= B * HH) return;
    *((Gptr<f32x4>) (res + i)) = *((Gptr<const f32x4>) ((i < HH ? anchor : cut && i / HH == cut ? anchor_two : mask) + i % HH));
}

FORGE_FI void file_key(u32* keys, int slot, int d, u32 pair) { ((Gptr<u32>) keys)[(((size_t) (slot / BLOCK) * 16 + d / 8) * 32 + slot % BLOCK) * 4 + d / 2 % 4] = pair; }
FORGE_FI void file_value(u32* values, int slot, int d, float x) {
    const int in = slot % BLOCK;
    put_half(values + (((size_t) (slot / BLOCK) * 16 + in / 2) * 32 + d / 4) * 4 + d % 4, in & 1, x);
}
template <int PARTS, int ROWS> FORGE_FI void raw_head(const float* raw, int b, int first, float (&x)[4], float& ss) {
    const int lane = lane_id();
    ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const Gptr<const float> at = (Gptr<const float>) raw + (size_t) b * ROWS + first + i * 32 + lane;
        x[i] = at[0];
#pragma unroll
        for (int p = 1; p < PARTS; ++p) x[i] += at[(size_t) p * B * ROWS];
        ss = fmaf(x[i], x[i], ss);
    }
    ss = wsum32(ss);
}
FORGE_FI void turn_head(float (&x)[4], float ss, const float* norms, const u64* inc, int pos) {
    const int lane = lane_id();
    const float n = rsqn(fmaf(ss, 1.f / HD, 1e-5f));
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= n * norms[i * 32 + lane];
#pragma unroll
    for (int i = 0; i < 2; ++i) rope_pair(x[i], x[i + 2], rope_turn(pos, inc[i * 32 + lane]));
}

template <int PARTS>
__global__ void __launch_bounds__(256) aim(const float* raw, const u64* inc, const float* norms, u32* q, u32* keys, u32* values, const u32* ask) {
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), h = j % UNITS, b = j / UNITS, lane = lane_id();
    if (b >= B) return;
    float x[4], ss;
    raw_head<PARTS, ROWS_Q>(raw, b, h * HD, x, ss);
    if (h < QH + KV) turn_head(x, ss, norms + (h < QH ? 0 : HD), inc, (int) ask[AT_POS + b]);
    const int slot = WIN + b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const float y = h < QH ? x[i] * kQuery : x[i];
        const u32 pair = pack_half(y, xlanef<1>(y));
        if (h >= QH + KV) file_value(values + (size_t) (h - QH - KV) * HOLD, slot, d, y);
        else if (!(lane & 1)) {
            if (h < QH) q[(h * (HD / 2) + d / 2) * B + b] = pair;
            else file_key(keys + (size_t) (h - QH) * HOLD, slot, d, pair);
        }
    }
}

template <int PARTS>
__global__ void __launch_bounds__(256) file(const float* raw, const u64* inc, const float* norms, u32* keys, u32* values, u32* keys_two, u32* values_two, const u32* order) {
    const int first = asked(order, FIRST_ROW), count = asked(order, TAPPED_ROWS), j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), unit = j % (LAYERS_D * 2 * KV), b = j / (LAYERS_D * 2 * KV), l = unit / (2 * KV), h = unit % (2 * KV), lane = lane_id();
    if (b >= count) return;
    float x[4], ss;
    raw_head<PARTS, ROWS_C>(raw, b, unit * HD, x, ss);
    const int other = asked(order, OTHER_FROM);
    const bool two = other > 0 && b >= other;
    const int pos = two ? asked(order, OTHER_FIRST) + b - other : first + b, slot = pos % WIN;
    if (h < KV) turn_head(x, ss, norms + (2 * l + 1) * HD, inc, pos);
    const size_t at = (size_t) (l * KV + h % KV) * HOLD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const u32 pair = pack_half(x[i], xlanef<1>(x[i]));
        if (h >= KV) file_value((two ? values_two : values) + at, slot, d, x[i]);
        else if (!(lane & 1)) file_key((two ? keys_two : keys) + at, slot, d, pair);
    }
}

__global__ void __launch_bounds__(256) etch(const float* taps, const u32* rows, u32* x, float* scales, int from, const u32* order) {
    typedef Cols<HH, 8> C;
    typedef Part<ROOTS * HH> S;
    __shared__ float red[8];
    const int b = blockIdx.x / ROOTS, t = blockIdx.x % ROOTS, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    if (from + b >= asked(order, TAPPED_ROWS)) return;
    const Gptr<const float> at = uni_g(taps) + ((size_t) rows[from + b] * ROOTS + t) * HH;
    float z[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            load8(at + C::group(i, w) * 256 + lane * 8, z[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    const float sc = fmaxf(team_max<8>(am, w, (LdsReal*) red) * (1.f / 32639.f), kFloor), k = rcpn(sc);
    if (threadIdx.x == 0) scales[t * WIDE + b] = sc;
    const Gptr<u32> X = uni_g(x);
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int g = t * (HH / 256) + C::group(i, w);
            u32 high[2] = {0u, 0u}, low[2] = {0u, 0u};
            int sh = 0, sl = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = (int) __builtin_rintf(z[i][j] * k), hi = (q + 128) >> 8, lo = q - hi * 256;
                high[j & 1] |= (u32) (hi & 255) << (j >> 1) * 8;
                low[j & 1] |= (u32) (lo & 255) << (j >> 1) * 8;
                sh += hi;
                sl += lo;
            }
            const size_t word = (size_t) (g * 64 + lane * 2) * B + 2 * b;
            X[word] = high[0];
            X[word + 1] = low[0];
            X[word + B] = high[1];
            X[word + B + 1] = low[1];
            sh = wsum32i(sh);
            sl = wsum32i(sl);
            if (lane == 0) {
                X[S::SUMS + g * B + 2 * b] = __builtin_bit_cast(u32, (float) sh);
                X[S::SUMS + g * B + 2 * b + 1] = __builtin_bit_cast(u32, (float) sl);
            }
        }
}

__global__ void __launch_bounds__(256) weigh(const uint4* w, const SO* so, const u32* x, const float* scales, float* out_, int from, const u32* order) {
    typedef Part<ROOTS * HH> S;
    constexpr int G = HH / 256, RB = H / 32;
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), rb = j % RB, t = j / RB;
    if (t >= ROOTS || from >= asked(order, TAPPED_ROWS)) return;
    const u32 FORGE_AS4* const X = (const u32 FORGE_AS4*) x;
    float y[B];
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = 0.f;
    groups_sum<H, true>(y, (Gptr<const u32x4>) w + (size_t) t * G * 8 * H + rb * 32, (Gptr<const u32>) so + (size_t) rb * ROOTS * G * 32, X, (const float FORGE_AS4*) (X + S::SUMS), t * G, (t + 1) * G, (u32) lane_id() * 16u);
    const float FORGE_AS4* const scale = (const float FORGE_AS4*) scales + t * WIDE;
    const Gptr<float> out = (Gptr<float>) out_ + ((size_t) t * B + from) * H + rb * 32 + lane_id();
#pragma unroll
    for (int b = 0; b < WIDE; ++b) out[(size_t) b * H] = scale[b] * fmaf(y[2 * b], 256.f, y[2 * b + 1]);
}

constexpr int MEET_SITE = 8, MEET_ROW = HH / 2;
template <int STAGE>
__global__ void __launch_bounds__(256) meet(const float* part, const float* pre, u32* x, V* tx_, V* rx, V* rx_stop, V* tx_stop, u32* ledger, u32 read, u32 tag, int own, const u32* order) {
    typedef Cols<HH, 8> C;
    __shared__ float red_[17];
    LdsReal* const red = (LdsReal*) red_;
    const int g = blockIdx.x + (STAGE == SECOND ? B : 0), b = g % B, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    if (b >= asked(order, TAPPED_ROWS)) return;
    const bool giving = g < B;
    const int half = giving ? 1 - own : own;
    float z[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            load_parts<ROOTS>(uni_g(part) + (size_t) b * H + half * HH + C::group(i, w) * 256 + lane * 8, (size_t) B * H, 1.f, z[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(z[i][j]));
        }
    }
    if (giving) {
        const Tx tx(tx_);
        am = fmaxf(team_max<8>(am, w, red), kFloor);
        const float k = rcpn(am);
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) z[i][j] *= k;
                pair::put8<_Float16>(tx + (size_t) b * MEET_ROW, C::group(i, w) * 256 + lane * 8, z[i]);
            }
        drain();
        lds_barrier();
        if (threadIdx.x == 0) seal(tx + (size_t) B * MEET_ROW + b * kFlag, tag, am, 0.f);
        return;
    }
    if (threadIdx.x == 0) red[16] = __builtin_bit_cast(float, (u32) Wire{rx, rx_stop, tx_stop, ledger, read}.sealed(rx + (size_t) B * MEET_ROW + b * kFlag, tag, MEET_SITE).y);
    lds_barrier();
    const float k = red[16];
    float ss = 0.f;
    am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            float y[8], n[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) y[j] = 0.f;
            pair::add_halves(fresh(rx + (size_t) b * MEET_ROW + col / 2), y);
            load8(uni_g(pre) + col, n);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = fmaf(y[j], k, z[i][j]);
                ss = fmaf(v, v, ss);
                z[i][j] = v * n[j];
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    team_sum_max<8>(ss, am, w, red);
    keep_half<H, HH, 8>(z, x + own * Half<H>::WORDS, b, w, act_scale(am), ss);
}

__global__ void __launch_bounds__(256) look(const float* w_, const float* kept, float* out_) {
    constexpr int RB = SEL / 32, LONG = HH / PARTS_L;
    const int j = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), rb = j % RB, p = j / RB, lane = lane_id();
    if (p >= PARTS_L) return;
    const float FORGE_AS4* const x = (const float FORGE_AS4*) kept + (size_t) p * LONG * B;
    const Gptr<const float> w = (Gptr<const float>) w_ + ((size_t) rb * HH + p * LONG) * 32 + lane;
    float y[B];
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = 0.f;
    constexpr int DEEP = 8;
    float v[DEEP];
#pragma unroll
    for (int i = 0; i < DEEP; ++i) v[i] = w[(size_t) i * 32];
#pragma nounroll
    for (int c = 0; c < LONG; c += DEEP)
#pragma unroll
        for (int i = 0; i < DEEP; ++i) {
            const float now = v[i];
            v[i] = w[(size_t) (c + i + DEEP) * 32];
            FORGE_PIN();
            const u32x16 line = *(const u32x16 FORGE_AS4*) (x + (c + i) * B);
#pragma unroll
            for (int b = 0; b < B; ++b) y[b] = fmaf(now, __builtin_bit_cast(float, (u32) line[b]), y[b]);
            FORGE_PIN();
        }
    const Gptr<float> out = (Gptr<float>) out_ + (size_t) p * B * SEL + rb * 32 + lane;
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t) b * SEL] = y[b];
}
__global__ void __launch_bounds__(256) gather(const float* parts, const u32* x, float* to, int own) {
    const int b = blockIdx.x, i = threadIdx.x;
    float y = 0.f;
#pragma unroll
    for (int p = 0; p < PARTS_L; ++p) y += ((Gptr<const float>) parts)[((size_t) p * B + b) * SEL + i];
    to[b * SEL + i] = y * norm_of(x, own, b);
}

constexpr int SLIP_ROWS = 64, SLIP_CODES = H / 32, SLIP_SCALES = H / 256;
__global__ void __launch_bounds__(256) slip(const uint4* new_codes, const u32* new_scales, const u32* at, uint4* codes, u32* scales, int rows, int count) {
    const int i = blockIdx.x * 256 + threadIdx.x, n = i / SLIP_CODES, s = i % SLIP_CODES;
    if (n >= count) return;
    const int r = at[n];
    ((Gptr<u32x4>) codes)[(size_t) s * rows + r] = ((Gptr<const u32x4>) new_codes)[i];
    if (s < SLIP_SCALES) scales[((size_t) (r / 32) * SLIP_SCALES + s) * 32 + r % 32] = new_scales[n * SLIP_SCALES + s];
}

}
