#pragma once

namespace forge::qwen4 {

__global__ void __launch_bounds__(32) k_up(const PlanHead* head, const PlaneCall* calls,
        const u32* a, const u32* b, const u32* xf, const float* scale, float* hid) {
    using E = QwenMoE;
    const int tile = blockIdx.y, n = blockIdx.x / (E::UP / 32);
    const int row = (blockIdx.x % (E::UP / 32)) * 32 + lane_id();
    if ((u32)n >= ((const u32 FORGE_AS4*)uni(head + tile))[0]) return;
    const int call = tile * N_PICKS + n;
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*)uni(calls + call);
    const auto pa = uni_g(a) + (size_t)c[1] * (E::A_BYTES / 4);
    const auto pb = uni_g(b) + (size_t)c[2] * (E::B_BYTES / 4);
    const auto x = (const u32 FORGE_AS4*)uni(xf + tile * (B * H / 4));
    const auto sc = (const float FORGE_AS4*)uni(scale + tile * B);
    const auto out = uni_g(hid) + call * B * E::UP;
    u32 rows = c[3];
    by_rows(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
        float y[T];
        plane_rows<E::CODEC, H, T, true, B>(pa, pb, pa + E::AUX_AT / 4, 0, row, x, nullptr, B, who, y);
#pragma unroll
        for (int t = 0; t < T; ++t) out[who[t] * E::UP + row] = y[t] * sc[who[t]];
    });
}

__global__ void __launch_bounds__(32) k_mid(const PlanHead* head, const PlaneCall* calls, const float* hid, u32* hf,
                                              float* sums, float* scale) {
    const int tile = blockIdx.y, n = tile * N_PICKS;
    plane_mid_job<QwenMoE, B, Act::Silu>({head + tile, calls + n, hid + n * B * QwenMoE::UP, hf + n * B * (F / 4),
        sums + n * B * (F / 32), scale + n * B, 0.f}, blockIdx.x);
}

__global__ void __launch_bounds__(32) k_down(const PlanHead* head, const PlaneCall* calls, const u32* a, const u32* b,
        const u32* hf, const float* sums, float* stage) {
    using E = QwenMoE;
    const int tile = blockIdx.y, n = blockIdx.x / (H / 32);
    if ((u32)n >= ((const u32 FORGE_AS4*)uni(head + tile))[0]) return;
    const int row = blockIdx.x % (H / 32) * 32 + lane_id(), call = tile * N_PICKS + n;
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*)uni(calls + call);
    const auto pa = uni_g(a) + (size_t)c[1] * (E::A_BYTES / 4);
    const auto pb = uni_g(b) + (size_t)c[2] * (E::B_BYTES / 4);
    const auto x = (const u32 FORGE_AS4*)uni(hf + call * B * (F / 4));
    const auto gs = (const float FORGE_AS4*)uni(sums + call * B * (F / 32));
    const auto out = uni_g(stage) + call * B * H;
    u32 rows = c[3];
    by_rows(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
        float y[T];
        plane_rows<E::DOWN_CODEC, F, T, true, B>(pa + E::UP_CODES / 4, pb + E::UP_CODES / 4,
            pa + (E::AUX_AT + E::pad(E::UP_AUX)) / 4, 0, row, x, gs, B, who, y);
#pragma unroll
        for (int t = 0; t < T; ++t) out[who[t] * H + row] = y[t];
    });
}

__global__ void __launch_bounds__(32) k_ordered_sum(const PlanHead* head, const PlaneCall* calls, const float* stage,
        const float* scale, const float* gain, float* out) {
    const int tile = blockIdx.y, b = blockIdx.x / (H / 32);
    const int row = blockIdx.x % (H / 32) * 32 + lane_id(), first = tile * N_PICKS;
    const int count = ((const u32 FORGE_AS4*)uni(head + tile))[0];
    const auto list = (const u32 FORGE_AS4*)uni(calls + first);
    const auto y = uni_g(stage) + (first * B + b) * H + row;
    const auto sc = (const float FORGE_AS4*)uni(scale + first * B + b);
    const auto wt = (const float FORGE_AS4*)uni(gain + first * B + b);
    float acc = 0.f;
#pragma nounroll
    for (int n = 0; n < count; ++n)
        if (list[n * 4 + 3] & (1u << b))
            acc = fmaf(y[n * B * H], sc[n * B] * wt[n * B] * (1.f / Book<QwenMoE::DOWN_CODEC>::unit), acc);
    uni_g(out)[(tile * B + b) * H + row] = acc;
}

template <int WV = 8>
__global__ void __launch_bounds__(WV * 32) k_down_coop(const PlanHead* head, const PlaneCall* calls,
        const u32* a, const u32* b, const u32* hf, const float* sums, const float* scale, const float* gain, float* out) {
    __shared__ float red[plane_down_coop_lds<B, WV>()];
    const int tile = (int) blockIdx.y, first = tile * N_PICKS;
    plane_down_coop_job<QwenMoE, B, WV, true>({head + tile, calls + first, a, b, hf + (size_t) first * B * (F / 4),
        sums + (size_t) first * B * (F / 32), scale + (size_t) first * B, gain + (size_t) first * B,
        out + (size_t) tile * B * H}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}

__global__ void __launch_bounds__(256) k_up_coal(const PlanHead* head, const PlaneCall* calls,
        const u32* a, const u32* b, const u32* xf, const float* scale, float* hid) {
    using E = QwenMoE;
    constexpr int STRIPES = H / 128;
    constexpr int ROWS_PER_WG = 64;
    constexpr int WGS_PER_EXP = E::UP / ROWS_PER_WG;
    constexpr Swizzle Z = swizzle_of(Book<E::CODEC>::v);
    static_assert(STRIPES == 16 && E::UP % ROWS_PER_WG == 0);
    const int tile = (int) blockIdx.y;
    const int n = (int) blockIdx.x / WGS_PER_EXP;
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(head + tile))[0]) return;
    __shared__ u32 xs_lds[STRIPES * 132];
    const int tid = (int) threadIdx.x;
    {
        const int st_s = tid >> 4, st_i = tid & 15;
        const Gptr<const u32x4> xg4 = (Gptr<const u32x4>) (uni_g(xf) + (size_t) tile * (B * H / 4));
        const u32x4 v0 = xg4[st_s * 32 + st_i * 2];
        const u32x4 v1 = xg4[st_s * 32 + st_i * 2 + 1];
        u32* dst = xs_lds + st_s * 132 + st_i * 8;
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
    }
    lds_barrier();
    const int call = tile * N_PICKS + n;
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*) uni(calls + call);
    const Gptr<const u32> pa = uni_g(a) + (size_t) c[1] * (E::A_BYTES / 4);
    const Gptr<const u32> pb = uni_g(b) + (size_t) c[2] * (E::B_BYTES / 4);
    const Gptr<const u32> aux = pa + E::AUX_AT / 4;
    const float FORGE_AS4* sc_x = (const float FORGE_AS4*) uni(scale + tile * B);
    const Gptr<float> out = uni_g(hid) + (size_t) call * B * E::UP;
    const int wave = rfl(tid >> 5), lane = lane_id();
    const int s = lane & 15, r_off = lane >> 4;
    const int r_base = ((int) blockIdx.x % WGS_PER_EXP) * ROWS_PER_WG + wave * 8;
    const u32* x_s = xs_lds + s * 132;
    const auto load_pair = [&](int p, u32 (&aw)[8], u32 (&bw)[8], RawAux<E::CODEC>& ax) __attribute__((always_inline)) {
        const u32 stripe = (u32) ((r_base + p * 2 + r_off) * STRIPES + s);
        const size_t off = (size_t) stripe * 8;
        const u32x4 a0 = *(Gptr<const u32x4>) (pa + off);
        const u32x4 a1 = *(Gptr<const u32x4>) (pa + off + 4);
        const u32x4 b0 = *(Gptr<const u32x4>) (pb + off);
        const u32x4 b1 = *(Gptr<const u32x4>) (pb + off + 4);
        aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
        aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
        bw[0] = b0.x; bw[1] = b0.y; bw[2] = b0.z; bw[3] = b0.w;
        bw[4] = b1.x; bw[5] = b1.y; bw[6] = b1.z; bw[7] = b1.w;
        ax = load_aux<E::CODEC>(aux, stripe);
    };
    u32 rows = c[3];
    by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
#pragma nounroll
        for (int p = 0; p < 4; ++p) {
            u32 aw[8], bw[8];
            RawAux<E::CODEC> ax;
            load_pair(p, aw, bw, ax);
            FORGE_PIN();
            const int r = r_base + p * 2 + r_off;
            const u32 stripe = (u32) (r * STRIPES + s);
            float y[T];
#pragma unroll
            for (int t = 0; t < T; ++t) y[t] = 0.f;
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                int acc[T];
#pragma unroll
                for (int t = 0; t < T; ++t) acc[t] = 0;
                const u32 k2 = (u32) (2 * k);
                const u32 ash = k ? (k2 - 2u) : 0u;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    u32 xh[4][T];
                    if constexpr (T == 4) {
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
                            const u32x4 xv = *reinterpret_cast<const u32x4*>(x_s + (k * 8 + half * 4 + d0) * 4);
                            xh[d0][0] = xv.x; xh[d0][1] = xv.y; xh[d0][2] = xv.z; xh[d0][3] = xv.w;
                        }
                    } else {
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
                            const u32* xp = x_s + (k * 8 + half * 4 + d0) * 4;
#pragma unroll
                            for (int t = 0; t < T; ++t) xh[d0][t] = xp[who[t]];
                        }
                    }
                    FORGE_PIN();
#pragma unroll
                    for (int d0 = 0; d0 < 4; ++d0) {
                        const int d = half * 4 + d0;
                        const u32 av = k ? (aw[d] >> ash) : (aw[d] << 2);
                        const u32 code = (av & 0x0c0c0c0cu) | ((bw[d] >> k2) & 0x03030303u);
                        const u32 w = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u);
#pragma unroll
                        for (int t = 0; t < T; ++t) acc[t] = dot4(w, xh[d0][t], acc[t]);
                    }
                    FORGE_PIN();
                }
                float sc, sh;
                unpack_scale_k<E::CODEC>(ax, stripe, k, sc, sh);
#pragma unroll
                for (int t = 0; t < T; ++t) y[t] = fmaf(sc, (float) acc[t], y[t]);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = y[t];
                v += xlanef<8>(v);
                v += xlanef<4>(v);
                v += xlanef<2>(v);
                v += xlanef<1>(v);
                if (s == 0) out[(size_t) who[t] * E::UP + r] = v * sc_x[who[t]];
            }
        }
    });
}

template <int WV = 8>
__global__ void __launch_bounds__(WV * 32) k_down_coop_coal(const PlanHead* head, const PlaneCall* calls,
        const u32* a, const u32* b, const u32* hf, const float* sums, const float* scale, const float* gain, float* out) {
    using E = QwenMoE;
    constexpr int STRIPES = F / 128;
    constexpr int NS = WV / 4;
    constexpr Swizzle Z = swizzle_of(Book<E::DOWN_CODEC>::v);
    static_assert(WV == 8 && NS == 2 && STRIPES == 4 && B == 4);
    __shared__ float red[NS * B * 32];
    const int tile = (int) blockIdx.y, first = tile * N_PICKS;
    const int wg = (int) blockIdx.x, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const int w_grp = rfl(w >> 2), r_chunk = rfl(w & 3);
    const int s = lane & 3, r_off = lane >> 2;
    const int row = wg * 32 + r_chunk * 8 + r_off;
    const u32 stripe = (u32) (row * STRIPES + s);
    const size_t w_off = (size_t) stripe * 8;
    const int count = (int) ((const u32 FORGE_AS4*) uni(head + tile))[0];
    const u32 FORGE_AS4* list = (const u32 FORGE_AS4*) uni(calls + first);
    const Gptr<const u32> poolA = uni_g(a), poolB = uni_g(b);
    const Gptr<const u32> hf_base = uni_g(hf) + (size_t) first * B * (F / 4);
    const Gptr<const float> hs_base = uni_g(sums) + (size_t) first * B * (F / 32);
    const float FORGE_AS4* hn_base = (const float FORGE_AS4*) uni(scale + first * B);
    const float FORGE_AS4* gain_base = (const float FORGE_AS4*) uni(gain + first * B);
    float acc_out[B] = {};
#pragma nounroll
    for (int n = w_grp; n < count; n += NS) {
        const u32 sa = list[n * 4 + 1], sb = list[n * 4 + 2], rows = list[n * 4 + 3];
        const Gptr<const u32> pa = poolA + (size_t) sa * (E::A_BYTES / 4);
        const Gptr<const u32> pb = poolB + (size_t) sb * (E::B_BYTES / 4);
        const Gptr<const u32> codes = pa + E::UP_CODES / 4;
        const Gptr<const u32> rest = pb + E::UP_CODES / 4;
        const Gptr<const u32> aux = pa + (E::AUX_AT + E::pad(E::UP_AUX)) / 4;
        const u32x4 a0 = *(Gptr<const u32x4>) (codes + w_off);
        const u32x4 a1 = *(Gptr<const u32x4>) (codes + w_off + 4);
        const u32x4 b0 = *(Gptr<const u32x4>) (rest + w_off);
        const u32x4 b1 = *(Gptr<const u32x4>) (rest + w_off + 4);
        const RawAux<E::DOWN_CODEC> raw_aux = load_aux<E::DOWN_CODEC>(aux, stripe);
        const Gptr<const u32> xn = hf_base + (size_t) n * B * (F / 4) + (size_t) s * 128;
        const Gptr<const float> gsn = hs_base + (size_t) n * B * (F / 32) + (size_t) s * 16;
        const float FORGE_AS4* h = hn_base + n * B;
        const float FORGE_AS4* g = gain_base + n * B;
        FORGE_PIN();
        by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
            float y[T];
#pragma unroll
            for (int t = 0; t < T; ++t) y[t] = 0.f;
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                int dot_acc[T];
#pragma unroll
                for (int t = 0; t < T; ++t) dot_acc[t] = 0;
                const u32 k2 = (u32) (2 * k);
                const u32 ash = k ? (k2 - 2u) : 0u;
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const u32x4 ah = half ? a1 : a0;
                    const u32x4 bh = half ? b1 : b0;
                    const u32 av4[4] = {ah.x, ah.y, ah.z, ah.w};
                    const u32 bv4[4] = {bh.x, bh.y, bh.z, bh.w};
                    u32 xh[4][T];
                    if constexpr (T == 4) {
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
                            const u32x4 xv = *(Gptr<const u32x4>) (xn + (k * 8 + half * 4 + d0) * 4);
                            xh[d0][0] = xv.x; xh[d0][1] = xv.y; xh[d0][2] = xv.z; xh[d0][3] = xv.w;
                        }
                    } else {
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
#pragma unroll
                            for (int t = 0; t < T; ++t) xh[d0][t] = xn[(k * 8 + half * 4 + d0) * 4 + who[t]];
                        }
                    }
                    FORGE_PIN();
#pragma unroll
                    for (int d0 = 0; d0 < 4; ++d0) {
                        const u32 av = k ? (av4[d0] >> ash) : (av4[d0] << 2);
                        const u32 code = (av & 0x0c0c0c0cu) | ((bv4[d0] >> k2) & 0x03030303u);
                        const u32 wv = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u);
#pragma unroll
                        for (int t = 0; t < T; ++t) dot_acc[t] = dot4(wv, xh[d0][t], dot_acc[t]);
                    }
                    FORGE_PIN();
                }
                float sc, sh;
                unpack_scale_k<E::DOWN_CODEC>(raw_aux, stripe, k, sc, sh);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    y[t] = fmaf(sc, (float) dot_acc[t], y[t]);
                    y[t] = fmaf(sh, gsn[k * 4 + who[t]], y[t]);
                }
            }
#pragma unroll
            for (int b_idx = 0; b_idx < B; ++b_idx)
#pragma unroll
                for (int t = 0; t < T; ++t)
                    acc_out[b_idx] = who[t] == b_idx ? fmaf(y[t], h[b_idx] * g[b_idx] * (1.f / (float) Book<E::DOWN_CODEC>::unit), acc_out[b_idx]) : acc_out[b_idx];
        });
    }
#pragma unroll
    for (int b_idx = 0; b_idx < B; ++b_idx) {
        float v = acc_out[b_idx];
        v += xlanef<2>(v);
        v += xlanef<1>(v);
        if (s == 0) red[(w_grp * B + b_idx) * 32 + r_chunk * 8 + r_off] = v;
    }
    lds_barrier();
    const Gptr<float> dst = uni_g(out) + (size_t) tile * B * H;
    if (w < B) dst[(size_t) w * H + wg * 32 + lane] = red[w * 32 + lane] + red[(B + w) * 32 + lane];
}

template <int NS>
__global__ void __launch_bounds__(256) k_down_coop_coal_ns(const PlanHead* head, const PlaneCall* calls,
        const u32* a, const u32* b, const u32* hf, const float* sums, const float* scale, const float* gain, float* out) {
    using E = QwenMoE;
    constexpr int STRIPES = F / 128;
    constexpr int R_CHUNKS = 8 / NS;
    constexpr int ROWS_PER_WG = R_CHUNKS * 8;
    constexpr Swizzle Z = swizzle_of(Book<E::DOWN_CODEC>::v);
    static_assert((NS == 4 || NS == 8) && STRIPES == 4 && B == 4 && H % ROWS_PER_WG == 0);
    __shared__ float red[NS * B * ROWS_PER_WG];
    const int tile = (int) blockIdx.y, first = tile * N_PICKS;
    const int wg = (int) blockIdx.x, w = rfl((int) (threadIdx.x >> 5)), lane = lane_id();
    const int w_grp = (NS == 8) ? w : rfl(w >> 1);
    const int r_chunk = (NS == 8) ? 0 : rfl(w & 1);
    const int s = lane & 3, r_off = lane >> 2;
    const int row = wg * ROWS_PER_WG + r_chunk * 8 + r_off;
    const u32 stripe = (u32) (row * STRIPES + s);
    const size_t w_off = (size_t) stripe * 8;
    const int count = (int) ((const u32 FORGE_AS4*) uni(head + tile))[0];
    const u32 FORGE_AS4* list = (const u32 FORGE_AS4*) uni(calls + first);
    const Gptr<const u32> poolA = uni_g(a), poolB = uni_g(b);
    const Gptr<const u32> hf_base = uni_g(hf) + (size_t) first * B * (F / 4);
    const Gptr<const float> hs_base = uni_g(sums) + (size_t) first * B * (F / 32);
    const float FORGE_AS4* hn_base = (const float FORGE_AS4*) uni(scale + first * B);
    const float FORGE_AS4* gain_base = (const float FORGE_AS4*) uni(gain + first * B);
    float acc_out[B] = {};
#pragma nounroll
    for (int n = w_grp; n < count; n += NS) {
        const u32 sa = list[n * 4 + 1], sb = list[n * 4 + 2], rows = list[n * 4 + 3];
        const Gptr<const u32> pa = poolA + (size_t) sa * (E::A_BYTES / 4);
        const Gptr<const u32> pb = poolB + (size_t) sb * (E::B_BYTES / 4);
        const Gptr<const u32> codes = pa + E::UP_CODES / 4;
        const Gptr<const u32> rest = pb + E::UP_CODES / 4;
        const Gptr<const u32> aux = pa + (E::AUX_AT + E::pad(E::UP_AUX)) / 4;
        const u32x4 a0 = *(Gptr<const u32x4>) (codes + w_off);
        const u32x4 a1 = *(Gptr<const u32x4>) (codes + w_off + 4);
        const u32x4 b0 = *(Gptr<const u32x4>) (rest + w_off);
        const u32x4 b1 = *(Gptr<const u32x4>) (rest + w_off + 4);
        const RawAux<E::DOWN_CODEC> raw_aux = load_aux<E::DOWN_CODEC>(aux, stripe);
        const Gptr<const u32> xn = hf_base + (size_t) n * B * (F / 4) + (size_t) s * 128;
        const Gptr<const float> gsn = hs_base + (size_t) n * B * (F / 32) + (size_t) s * 16;
        const float FORGE_AS4* h = hn_base + n * B;
        const float FORGE_AS4* g = gain_base + n * B;
        FORGE_PIN();
        by_rows<B>(rows, [&]<int T>(const int (&who)[T]) __attribute__((always_inline)) {
            float y[T];
#pragma unroll
            for (int t = 0; t < T; ++t) y[t] = 0.f;
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                int dot_acc[T];
#pragma unroll
                for (int t = 0; t < T; ++t) dot_acc[t] = 0;
                const u32 k2 = (u32) (2 * k);
                const u32 ash = k ? (k2 - 2u) : 0u;
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    const u32x4 ah = half ? a1 : a0;
                    const u32x4 bh = half ? b1 : b0;
                    const u32 av4[4] = {ah.x, ah.y, ah.z, ah.w};
                    const u32 bv4[4] = {bh.x, bh.y, bh.z, bh.w};
                    u32 xh[4][T];
                    if constexpr (T == 4) {
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
                            const u32x4 xv = *(Gptr<const u32x4>) (xn + (k * 8 + half * 4 + d0) * 4);
                            xh[d0][0] = xv.x; xh[d0][1] = xv.y; xh[d0][2] = xv.z; xh[d0][3] = xv.w;
                        }
                    } else {
#pragma unroll
                        for (int d0 = 0; d0 < 4; ++d0) {
#pragma unroll
                            for (int t = 0; t < T; ++t) xh[d0][t] = xn[(k * 8 + half * 4 + d0) * 4 + who[t]];
                        }
                    }
                    FORGE_PIN();
#pragma unroll
                    for (int d0 = 0; d0 < 4; ++d0) {
                        const u32 av = k ? (av4[d0] >> ash) : (av4[d0] << 2);
                        const u32 code = (av & 0x0c0c0c0cu) | ((bv4[d0] >> k2) & 0x03030303u);
                        const u32 wv = perm(Z.low[1], Z.low[0], code) ^ perm(Z.high[1], Z.high[0], code ^ 0x08080808u);
#pragma unroll
                        for (int t = 0; t < T; ++t) dot_acc[t] = dot4(wv, xh[d0][t], dot_acc[t]);
                    }
                    FORGE_PIN();
                }
                float sc, sh;
                unpack_scale_k<E::DOWN_CODEC>(raw_aux, stripe, k, sc, sh);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    y[t] = fmaf(sc, (float) dot_acc[t], y[t]);
                    y[t] = fmaf(sh, gsn[k * 4 + who[t]], y[t]);
                }
            }
#pragma unroll
            for (int b_idx = 0; b_idx < B; ++b_idx)
#pragma unroll
                for (int t = 0; t < T; ++t)
                    acc_out[b_idx] = who[t] == b_idx ? fmaf(y[t], h[b_idx] * g[b_idx] * (1.f / (float) Book<E::DOWN_CODEC>::unit), acc_out[b_idx]) : acc_out[b_idx];
        });
    }
#pragma unroll
    for (int b_idx = 0; b_idx < B; ++b_idx) {
        float v = acc_out[b_idx];
        v += xlanef<2>(v);
        v += xlanef<1>(v);
        if (s == 0) red[(w_grp * B + b_idx) * ROWS_PER_WG + r_chunk * 8 + r_off] = v;
    }
    lds_barrier();
    const Gptr<float> dst = uni_g(out) + (size_t) tile * B * H;
    if (w < B && lane < ROWS_PER_WG) {
        float sum = red[w * ROWS_PER_WG + lane];
#pragma unroll
        for (int g = 1; g < NS; ++g) sum += red[(g * B + w) * ROWS_PER_WG + lane];
        dst[(size_t) w * H + wg * ROWS_PER_WG + lane] = sum;
    }
}

}

