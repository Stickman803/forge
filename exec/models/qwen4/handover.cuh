#pragma once

namespace forge::qwen4 {

constexpr int WHOLE_KEYS = 2 * DeltaD::KH, WHOLE_HEADS = DeltaD::VH, CELLS = 4, SCALES = 4;
constexpr int BLOCK_WORDS = CELLS * QSA_HD / 4, BLOCK_SCALES = CELLS * SCALES / 2;
constexpr size_t PAST_WORDS = (size_t) DeltaHalf::ROW * kHistory;
template <class D> constexpr int plain_head(int h) { return D::MAP == KeyMap::Blocks ? h / (D::VH / D::KH) + h % (D::VH / D::KH) * D::KH : h; }

struct Runs {
    int words, from_step, to_step, count;
    constexpr int teams() const { return (words / 4 * count + 255) / 256; }
};
constexpr Runs STATE_RUNS = {DeltaHalf::VH / 2 * 128, DeltaHalf::VH / 2 * 128, DeltaD::VH / 2 * 128, 128 * 2};
constexpr Runs PAST_RUNS = {DeltaHalf::KH * 128 * kHistory, DeltaHalf::KH * 128 * kHistory, DeltaD::KH * 128 * kHistory, 4};
constexpr Runs cell_runs(int blocks) { return {BLOCK_WORDS, BLOCK_WORDS, 2 * BLOCK_WORDS, blocks}; }
constexpr Runs scale_runs(int blocks) { return {BLOCK_SCALES, BLOCK_SCALES, 2 * BLOCK_SCALES, blocks}; }
static_assert(DeltaHalf::KH == DeltaHalf::VH / 2 && DeltaD::KH == DeltaD::VH / 2 && WHOLE_KEYS == WHOLE_HEADS);

__global__ void __launch_bounds__(256) k_move_runs(const u32* from_, u32* to_, int run_, int from_step_, int to_step_, int count_) {
    const int run = rfl(run_) / 4, count = rfl(count_), i = (int) (blockIdx.x * 256 + threadIdx.x), r = i / run;
    const Gptr<u32x4> to = (Gptr<u32x4>) (uni_g(to_) + (size_t) r * rfl(to_step_));
    const Gptr<const u32x4> from = (Gptr<const u32x4>) (uni_g(from_) + (size_t) r * rfl(from_step_));
    if (r < count) to[i % run] = from[i % run];
}

__global__ void __launch_bounds__(256) k_seat_runs(const u32* from_, u32* near_, const int* seat_, int first_, int run_, int from_step_, int to_step_, int count_) {
    const int run = rfl(run_) / 4, count = rfl(count_), first = rfl(first_), from_step = rfl(from_step_), to_step = rfl(to_step_), i = (int) (blockIdx.x * 256 + threadIdx.x), r = i / run;
    const Gptr<const int> seats = uni_g(seat_) + first;
    const Gptr<const u32> from = uni_g(from_);
    const Gptr<u32> to = uni_g(near_);
    const int seat = r < count ? seats[r] : -1;
    if (seat >= 0) ((Gptr<u32x4>) (to + (size_t) seat * to_step))[i % run] = ((Gptr<const u32x4>) (from + (size_t) r * from_step))[i % run];
}

__global__ void __launch_bounds__(32) k_keys_pack(const float* from_, u32* to_, float* scale_, int blocks_) {
    const int b = rfl((int) blockIdx.x), lane = lane_id();
    if (b >= rfl(blocks_)) return;
    const f32x4 v = *(Gptr<const f32x4>) (uni_g(from_) + (size_t) b * IDX_D + lane * 4);
    const float m = wmax32(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))), k = m > 0.f ? 127.f * rcpn(m) : 0.f;
    u32 q = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) q |= ((u32) (int) __builtin_rintf(v[j] * k) & 255u) << (8 * j);
    uni_g(to_)[(size_t) b * (IDX_D / 4) + lane] = q;
    const Gptr<float> scale = uni_g(scale_) + b;
    if (lane == 0) *scale = m * (1.f / 127.f);
}

__global__ void __launch_bounds__(32) k_keys_open(const u32* from_, const float* scale_, float* to_, int blocks_) {
    const int b = rfl((int) blockIdx.x), lane = lane_id();
    if (b >= rfl(blocks_)) return;
    const u32 q = uni_g(from_)[(size_t) b * (IDX_D / 4) + lane];
    const float s = uni_g(scale_)[b];
    f32x4 v;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = (float) ((int) (q << (24 - 8 * j)) >> 24) * s;
    *(Gptr<f32x4>) (uni_g(to_) + (size_t) b * IDX_D + lane * 4) = v;
}

template <class D> __global__ void __launch_bounds__(128) k_state_out(const float* state_, float* out_) {
    const int h = rfl((int) blockIdx.x), col = (int) threadIdx.x;
    const Gptr<const float> state = uni_g(state_) + (size_t) (h * D::S + col) * D::S;
    const Gptr<float> out = uni_g(out_) + (size_t) plain_head<D>(h) * D::S + col;
#pragma unroll 4
    for (int i = 0; i < D::S; i += 4) {
        const f32x4 v = *(Gptr<const f32x4>) (state + i);
#pragma unroll
        for (int k = 0; k < 4; ++k) out[(size_t) (i + k) * D::VH * D::S] = v[k];
    }
}

template <class D> __global__ void __launch_bounds__(128) k_state_in(const float* in_, float* state_, u32* half_) {
    const int h = rfl((int) blockIdx.x), col = (int) threadIdx.x;
    const Gptr<const float> in = uni_g(in_) + (size_t) plain_head<D>(h) * D::S + col;
    const Gptr<float> state = uni_g(state_) + (size_t) (h * D::S + col) * D::S;
    const Gptr<u32> half = uni_g(half_) + (size_t) (h * 2 * D::S + col) * D::HP;
    const auto cap = [](float v) __attribute__((always_inline)) { return fminf(fmaxf(v, -65504.f), 65504.f); };
#pragma unroll 4
    for (int i = 0; i < D::S; i += 4) {
        f32x4 v;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = in[(size_t) (i + k) * D::VH * D::S];
        *(Gptr<f32x4>) (state + i) = v;
        const Gptr<u32> to = half + (size_t) (i / (D::S / 2)) * D::S * D::HP + i % (D::S / 2) / 2;
        to[0] = pack_half(cap(v[0]), cap(v[1]));
        to[1] = pack_half(cap(v[2]), cap(v[3]));
    }
}

template <class D> __global__ void __launch_bounds__(128) k_past_move(float* past_, float* plain_, int out_) {
    const int g = rfl((int) blockIdx.x), c = (int) threadIdx.x, h = g - 2 * D::KH;
    const Gptr<float> past = uni_g(past_) + (size_t) g * D::S + c, plain = uni_g(plain_) + (size_t) ((h < 0 ? g : 2 * D::KH + plain_head<D>(h)) * D::S + c) * kHistory;
#pragma unroll
    for (int i = 0; i < kHistory; ++i) {
        if (rfl(out_)) plain[i] = past[(size_t) i * D::ROW];
        else past[(size_t) i * D::ROW] = plain[i];
    }
}

__global__ void __launch_bounds__(256) k_cells_out(const u32* K_, const u32* V_, const float* meta_, u32* k_, u32* v_, Half* ks_, Half* vs_, int first_, int cells_) {
    const int i = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    const int cells = rfl(cells_);
    if (i >= (cells + CELLS - 1) / CELLS * CELLS) return;
    if (i >= cells) {
        ((Gptr<u32x2>) (uni_g(k_) + (size_t) i * (QSA_HD / 4)))[lane] = u32x2{0u, 0u};
        ((Gptr<u32x2>) (uni_g(v_) + (size_t) i * (QSA_HD / 4)))[lane] = u32x2{0u, 0u};
        const Gptr<Half> none[2] = {uni_g(ks_) + (size_t) i * SCALES + lane, uni_g(vs_) + (size_t) i * SCALES + lane};
        if (lane < SCALES) *none[0] = *none[1] = (Half) 0.f;
        return;
    }
    const u32 at = (u32) (rfl(first_) + i);
    const Gptr<const u32x2> K = (Gptr<const u32x2>) (uni_g(K_) + (size_t) at * (QSA_HD / 4));
    ((Gptr<u32x2>) (uni_g(k_) + (size_t) i * (QSA_HD / 4)))[lane] = K[lane];
    const Gptr<const u32> V = uni_g(V_) + (size_t) (at / 4) * QSA_HD + lane * 8;
    const u32x4 a[2] = {*(Gptr<const u32x4>) V, *(Gptr<const u32x4>) (V + 4)};
    const u32 shift = at % 4 * 8;
    u32x2 row = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) row[j / 4] |= (a[j / 4][j % 4] >> shift & 255u) << (j % 4 * 8);
    ((Gptr<u32x2>) (uni_g(v_) + (size_t) i * (QSA_HD / 4)))[lane] = row;
    const Gptr<const float> meta = uni_g(meta_);
    const Gptr<Half> ks = uni_g(ks_) + (size_t) i * SCALES + lane, vs = uni_g(vs_) + (size_t) i * SCALES + lane;
    if (lane >= SCALES) return;
    *ks = (Half) meta[meta_at(at, 0)];
    *vs = (Half) rcpn(meta[meta_at(at, 2)]);
}

FORGE_FI float one_scale(Gptr<const u32> row, const Half* scales_, int lane, u32x2& to) {
    const u32x2 q = ((Gptr<const u32x2>) row)[lane];
    const float s = (float) uni_g(scales_)[lane / 8];
    float x[8], m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = (float) ((int) (q[j / 4] << (24 - j % 4 * 8)) >> 24) * s;
        m = fmaxf(m, fabsf(x[j]));
    }
    m = fmaxf(wmax32(m), 1.0e-20f);
    const float k = 127.f * rcpn(m);
    to = u32x2{0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) to[j / 4] |= ((u32) (int) __builtin_rintf(x[j] * k) & 255u) << (j % 4 * 8);
    return m;
}

__global__ void __launch_bounds__(256) k_cells_in(u32* K_, u32* V_, float* meta_, const u32* k_, const u32* v_, const Half* ks_, const Half* vs_, int first_, int cells_) {
    const int i = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    if (i >= rfl(cells_)) return;
    const u32 at = (u32) (rfl(first_) + i);
    u32x2 k, v;
    const float mk = one_scale(uni_g(k_) + (size_t) i * (QSA_HD / 4), ks_ + (size_t) i * SCALES, lane, k), mv = one_scale(uni_g(v_) + (size_t) i * (QSA_HD / 4), vs_ + (size_t) i * SCALES, lane, v);
    ((Gptr<u32x2>) (uni_g(K_) + (size_t) at * (QSA_HD / 4)))[lane] = k;
    const Gptr<uint8_t> V = (Gptr<uint8_t>) (uni_g(V_) + (size_t) (at / 4) * QSA_HD + lane * 8) + at % 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) V[j * 4] = (uint8_t) (v[j / 4] >> (j % 4 * 8));
    const Gptr<float> meta = uni_g(meta_);
    if (lane) return;
    meta[meta_at(at, 0)] = mk * (1.f / 127.f);
    meta[meta_at(at, 1)] = log2n(mv);
    meta[meta_at(at, 2)] = 127.f * rcpn(mv);
}

__global__ void __launch_bounds__(128) k_tail_move(Half* rows_, float* tail_, int cells_, int out_) {
    const int d = (int) threadIdx.x, cells = rfl(cells_), full = cells / IDX_BLOCK * IDX_BLOCK;
#pragma unroll
    for (int j = 0; j < IDX_BLOCK - 1; ++j) {
        if (full + j >= cells) continue;
        const Gptr<Half> row = uni_g(rows_) + (size_t) ((full + j) % IDX_RING) * IDX_D + d;
        const Gptr<float> tail = uni_g(tail_) + (size_t) j * IDX_D + d;
        if (rfl(out_)) *tail = (float) *row;
        else *row = (Half) *tail;
    }
}

}
