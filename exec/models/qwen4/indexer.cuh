#pragma once

namespace forge::qwen4 {

constexpr int IDX_D = Model::index_dim, IDX_QH = Model::index_heads, IDX_ROWS = IDX_D * (1 + IDX_QH), IDX_BLOCK = Model::index_ratio, IDX_KEEP = Model::index_budget / Model::index_ratio;
constexpr int IDX_ALL = IDX_KEEP * IDX_BLOCK + IDX_BLOCK - 1;
constexpr int IDX_BLOCKS = CONTEXT / IDX_BLOCK, IDX_PER = 64, IDX_NEAR = 256, IDX_FAR = 512;
constexpr int IDX_RING = 4096, IDX_WORDS = IDX_D / 4, IDX_ASK = B * IDX_QH, IDX_ASKED = (IDX_WORDS + 1) * IDX_ASK;
constexpr int IDX_SPAN = (IDX_KEEP + 1 + kQuads - 1) / kQuads, IDX_LIST = IDX_SPAN * kQuads;
constexpr size_t IDX_W_WORDS = (size_t) IDX_ROWS * H / 2;
using AttnRows = AttnShape<QSA_QH / 2, QSA_KVH / 2, QSA_HD, 8, Keys::I8, Feed::Lane8>;
static_assert(H == 8 * 256 && IDX_D == 128, "k_idx_proj reads 2048 columns a row and idx_turned norms 128 wide heads");
static_assert(IDX_RING >= TILES * B + 2 * IDX_BLOCK);
static_assert(IDX_BLOCKS <= IDX_PER * IDX_FAR && kQuads == 16 && AttnRows::RL == 1 && AttnRows::jobs(B, 1) == 1);
static_assert(AttnRows::key_words(1) == AttnHalf::key_words(1) && AttnRows::QD == AttnHalf::QD);

__global__ void __launch_bounds__(256) k_idx_proj(const u32* w_, const u32* x_, const float* scale_, float* raw_) {
    const int tile = (int) blockIdx.y, row = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), lane = lane_id();
    const Gptr<const u32> w = uni_g(w_) + (size_t) row * (H / 2) + lane * 32;
    const Gptr<const u32> x = uni_g(x_) + (size_t) tile * (B * H / 4) + lane * 16 * B;
    const float FORGE_AS4* scale = (const float FORGE_AS4*) uni(scale_) + tile * B;
    const Gptr<float> raw = uni_g(raw_) + (size_t) tile * B * IDX_ROWS + row;
    float y[B];
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = 0.f;
#pragma unroll 2
    for (int i = 0; i < 16; i += 2) {
        const u32x4 k = *(Gptr<const u32x4>) (w + i * 2);
        const u32 kw[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32x4 v = *(Gptr<const u32x4>) (x + (i + j) * B);
            const u32 vw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const u32 pair = kw[j * 2 + c / 2];
                const float g = __builtin_bit_cast(float, c & 1 ? pair & 0xffff0000u : pair << 16);
#pragma unroll
                for (int b = 0; b < B; ++b) y[b] = fmaf(g, (float) ((int) (vw[b] << (24 - 8 * c)) >> 24), y[b]);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = wsum32(y[b]) * scale[b];
        if (lane == 0) raw[(size_t) b * IDX_ROWS] = sum;
    }
}

FORGE_FI float idx_turned(float v, float gamma, u32 at, const u64* inc_, float eps, LdsReal* lds) {
    const int d = (int) threadIdx.x, w = d >> 5;
    const float ss = team_sum<4>(v * v, w, lds);
    const float y = v * rsqn(fmaf(ss, 1.f / (float) IDX_D, eps)) * gamma;
    lds_barrier();
    lds[d] = y;
    lds_barrier();
    const int pair = d % (QSA_ROT / 2);
    const Turn t = rope_turn(at, uni_g(inc_)[pair]);
    const float a = lds[pair], z = lds[pair + QSA_ROT / 2];
    return d >= QSA_ROT ? y : d < QSA_ROT / 2 ? fmaf(a, t.c, -(z * t.s)) : fmaf(a, t.s, z * t.c);
}

FORGE_FI float idx_bytes(float y, u32& word, LdsReal* lds) {
    const int d = (int) threadIdx.x;
    lds_barrier();
    const float m = team_max<4>(fabsf(y), d >> 5, lds), k = m > 0.f ? 127.f * rcpn(m) : 0.f;
    lds_barrier();
    lds[d] = y;
    lds_barrier();
    word = 0u;
    if (d < IDX_WORDS)
#pragma unroll
        for (int j = 0; j < 4; ++j) word |= ((u32) (int) __builtin_rintf(lds[d * 4 + j] * k) & 255u) << (8 * j);
    return m * (1.f / 127.f);
}

__global__ void __launch_bounds__(128) k_idx_keys(const float* raw_, const float* gamma_, const u64* inc_, _Float16* rows_, u32* keys_, float* scale_,
                                                  const u32* step_, int first, float eps) {
    __shared__ float lds[IDX_D];
    const int tile = (int) blockIdx.y, d = (int) threadIdx.x, from = (int) ((const u32 FORGE_AS4*) uni(step_))[0] + first + tile * B;
    const Gptr<const float> raw = uni_g(raw_) + (size_t) tile * B * IDX_ROWS + d, gamma = uni_g(gamma_);
    const Gptr<_Float16> rows = uni_g(rows_) + d;
    const Gptr<u32> keys = uni_g(keys_);
    const Gptr<float> scale = uni_g(scale_);
    const auto keep = [&](int block, float y) __attribute__((always_inline)) {
        u32 word;
        const float s = idx_bytes(y, word, (LdsReal*) lds);
        if (d < IDX_WORDS) keys[(size_t) block * IDX_WORDS + d] = word;
        if (d == 0) scale[block] = s;
    };
#pragma unroll
    for (int b = 0; b < B; ++b) rows[(size_t) ((from + b) % IDX_RING) * IDX_D] = (_Float16) raw[(size_t) b * IDX_ROWS];
    if (from == 0) keep(IDX_BLOCKS, idx_turned((float) (_Float16) raw[0], gamma[d], 0u, inc_, eps, (LdsReal*) lds));
    lds_barrier();
    const int done = (from + B) / IDX_BLOCK - 1;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < IDX_BLOCK; ++j) {
        const int at = done * IDX_BLOCK + j, r = at - from;
        sum += (float) (r >= 0 || tile > 0 ? (_Float16) raw[(ptrdiff_t) r * IDX_ROWS] : (_Float16) rows[(size_t) (at % IDX_RING) * IDX_D]);
    }
    keep(done, idx_turned(sum * (1.f / (float) IDX_BLOCK), gamma[d], (u32) (done * IDX_BLOCK), inc_, eps, (LdsReal*) lds));
}

__global__ void __launch_bounds__(128) k_idx_query(const float* raw_, const float* gamma_, const u64* inc_, u32* q_, const u32* step_, int first, float eps) {
    __shared__ float lds[IDX_D];
    const int tile = (int) blockIdx.y, job = (int) blockIdx.x, b = job / IDX_QH, h = job % IDX_QH, d = (int) threadIdx.x;
    const Gptr<const float> raw = uni_g(raw_) + (size_t) (tile * B + b) * IDX_ROWS + (1 + h) * IDX_D, gamma = uni_g(gamma_);
    const Gptr<u32> q = uni_g(q_) + (size_t) tile * IDX_ASKED + job;
    const u32 at = ((const u32 FORGE_AS4*) uni(step_))[0] + (u32) (first + tile * B + b);
    u32 word;
    const float s = idx_bytes(idx_turned(raw[d], gamma[d], at, inc_, eps, (LdsReal*) lds), word, (LdsReal*) lds);
    if (d < IDX_WORDS) q[(size_t) d * IDX_ASK] = word;
    if (d == 0) q[(size_t) IDX_WORDS * IDX_ASK] = __builtin_bit_cast(u32, s);
}

__global__ void __launch_bounds__(32) k_idx_score(const u32* q_, const u32* keys_, const float* scale_, float* scores_, int blocks) {
    const int tile = (int) blockIdx.y, block = (int) blockIdx.x * 32 + lane_id();
    const u32 FORGE_AS4* q = (const u32 FORGE_AS4*) uni(q_) + (size_t) tile * IDX_ASKED;
    const Gptr<const u32> key = uni_g(keys_) + (size_t) block * IDX_WORDS;
    const Gptr<const float> size = uni_g(scale_) + block;
    const Gptr<float> scores = uni_g(scores_) + (size_t) tile * B * IDX_BLOCKS + block;
    int y[IDX_ASK];
#pragma unroll
    for (int i = 0; i < IDX_ASK; ++i) y[i] = 0;
#pragma nounroll
    for (int c = 0; c < IDX_WORDS; c += 4) {
        const u32x4 v = *(Gptr<const u32x4>) (key + c);
        const u32 k[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < IDX_ASK; ++i) y[i] = dot4(k[j], q[(c + j) * IDX_ASK + i], y[i]);
    }
    if (block >= blocks) return;
    const float whole = *size;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float sum = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_QH; ++h) sum = fmaf((float) imax(y[b * IDX_QH + h], 0), __builtin_bit_cast(float, q[IDX_WORDS * IDX_ASK + b * IDX_QH + h]), sum);
        scores[(size_t) b * IDX_BLOCKS] = sum * whole;
    }
}

template <int TEAM> __global__ void __launch_bounds__(TEAM) k_idx_select(const float* scores_, u32* blocks_, u32* list_, const u32* step_, int first, int row_) {
    constexpr int WAVES = TEAM / 32, WORDS = IDX_PER * WAVES;
    __shared__ u32 lds_[WORDS * 3 + 256];
    LdsWord *lds = (LdsWord*) lds_, *hist = lds, *more = lds + 256, *same = more + WORDS, *base = same + WORDS;
    const int at = (int) blockIdx.y * B + (int) blockIdx.x, me = (int) threadIdx.x, wave = me >> 5, lane = me & 31;
    const int cells = (int) ((const u32 FORGE_AS4*) uni(step_))[0] + first + at + 1, full = cells / IDX_BLOCK, rest = cells % IDX_BLOCK;
    const Gptr<const u32> scores = (Gptr<const u32>) uni_g(scores_) + (size_t) at * IDX_BLOCKS;
    const Gptr<u32> blocks = uni_g(blocks_) + (size_t) at * IDX_LIST, list = uni_g(list_) + at;
    const u32 want = (u32) imin(full, IDX_KEEP);
    u32 key[IDX_PER], pre = 0u, above = 0u;
#pragma unroll
    for (int k = 0; k < IDX_PER; ++k) key[k] = k * TEAM + me < full ? scores[k * TEAM + me] : 0u;
#pragma nounroll
    for (int s = 24; s >= 0; s -= 8) {
        if (me < 256) hist[me] = 0u;
        lds_barrier();
#pragma unroll
        for (int k = 0; k < IDX_PER; ++k)
            if (k * TEAM + me < full && (u32) ((u64) key[k] >> (s + 8)) == pre)
                (void) __hip_atomic_fetch_add(hist + (key[k] >> s & 255u), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        lds_barrier();
        if (me == 0) {
            int c = 255;
            u32 seen = above;
#pragma nounroll
            for (; c > 0; --c) {
                const u32 n = hist[c];
                if (seen + n >= want) break;
                seen += n;
            }
            more[0] = (u32) c;
            more[1] = seen;
        }
        lds_barrier();
        pre = pre << 8 | more[0];
        above = more[1];
        lds_barrier();
    }
#pragma unroll
    for (int k = 0; k < IDX_PER; ++k) {
        const bool in = k * TEAM + me < full;
        const u32 up = ballot(in && key[k] > pre), eq = ballot(in && key[k] == pre);
        if (lane == 0) {
            more[k * WAVES + wave] = up;
            same[k * WAVES + wave] = eq;
        }
    }
    lds_barrier();
    if (me == 0) {
        u32 left = want - above, n = 0u;
#pragma nounroll
        for (int i = 0; i < WORDS; ++i) {
            u32 e = same[i], take = 0u;
            const u32 c = (u32) __builtin_popcount(e);
            if (c <= left) {
                take = e;
                left -= c;
            } else
#pragma nounroll
                for (; left; --left) {
                    const u32 low = e & (0u - e);
                    take |= low;
                    e ^= low;
                }
            const u32 all = more[i] | take;
            more[i] = all;
            base[i] = n;
            n += (u32) __builtin_popcount(all);
        }
    }
    lds_barrier();
#pragma unroll
    for (int k = 0; k < IDX_PER; ++k) {
        const u32 bits = more[k * WAVES + wave], id = (u32) (k * TEAM + me);
        if (bits >> lane & 1u) blocks[base[k * WAVES + wave] + (u32) __builtin_popcount(bits & ((1u << lane) - 1u))] = id << 4 | 15u;
    }
#pragma nounroll
    for (int i = me; i < IDX_LIST; i += TEAM)
        if (i >= (int) want) blocks[i] = i == (int) want && rest ? (u32) full << 4 | ((1u << rest) - 1u) : 0u;
    if (me == 0) {
        list[0] = (u32) (row_ + at) * IDX_SPAN;
        list[1] = (u32) (row_ + at + 1) * IDX_SPAN;
    }
}

__global__ void __launch_bounds__(32) k_idx_list(u32* list_, int rows) {
    const int i = (int) blockIdx.x * 32 + lane_id();
    if (i <= rows) uni_g(list_)[i] = (u32) (i * IDX_SPAN);
}

__global__ void __launch_bounds__(AttnRows::WV * 32) k_attn_rows(const u32* K_, const u32* V_, const u32* Q_, const float* meta_, const float* qf_,
                                                                const u32* blocks_, const u32* list_, float* part_, float2* zr_, int span) {
    using S = AttnRows;
    const int tile = (int) blockIdx.y, runs = (int) gridDim.x / S::jobs(B, 1);
    __shared__ float lds[attn_lds(S::WV)];
    attn_job<S, B, true>({K_, V_, Q_ + (size_t) tile * (B * S::QH * S::QD), meta_, qf_ + tile * (B * S::QH), nullptr, blocks_, list_ + tile * B, nullptr,
                          nullptr, nullptr, part_ + (size_t) tile * runs * (B * S::QH * S::HD), zr_ + (size_t) tile * runs * (B * S::QH), span, 1, 0.f},
                         (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) lds);
}

}
