#pragma once
#include "full_layer.cuh"
#include "ops/rdna2_deltanet.cuh"
#include "ops/rdna2_moe.cuh"

namespace forge::layer {

template <int C, int B> struct FlatInput {
    u32 x[C / 4 * B];
    float sum[C / 32 * B];
};

template <int C, int B>
__global__ void __launch_bounds__(32) flatten(const u32* x, u32* flat, float* sum) {
    const int tile = (int) blockIdx.y;
    x += tile * (B * C / 4);
    flat += tile * (B * C / 4);
    sum += tile * (B * C / 32);
    flat_job<C, B>({x, flat, sum}, blockIdx.x);
}

template <int C, int B, bool Q8 = false>
__global__ void __launch_bounds__(32) project_rows(const uint8_t* w_, const u32* x_, const float* sum_, float* out_, int rows) {
    const int row = blockIdx.x, lane = lane_id();
    const Gptr<const uint8_t> w = uni_g(w_);
    const Gptr<const u32> x = uni_g(x_);
    const Gptr<const float> sum = uni_g(sum_);
    const Gptr<float> out = uni_g(out_);
    float acc[B] = {};
#pragma nounroll
    for (int i = lane; i < C / 32; i += 32) {
        const int g = row * (C / 32) + i, sub = i & 7;
        const Gptr<const uint8_t> p = w + (size_t) (Q8 ? g * 34 : (g / 8) * 176);
        float scale = (float) *(Gptr<const _Float16>) p, shift = 0.f;
        u32 hi_w[8], lo_w[8];
        if constexpr (!Q8) {
            const u32x4 hdr = *(Gptr<const u32x4>) p;
            const u32 s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
            const int mul = sub < 4 ? (int) ((s0 >> (8 * sub)) & 63u) : (int) (((s2 >> (8 * (sub - 4))) & 15u) | (((s0 >> (8 * (sub - 4) + 6)) & 3u) << 4));
            const int off = sub < 4 ? (int) ((s1 >> (8 * sub)) & 63u) : (int) (((s2 >> (8 * (sub - 4) + 4)) & 15u) | (((s1 >> (8 * (sub - 4) + 6)) & 3u) << 4));
            scale *= (float) mul;
            shift = -(float) __builtin_bit_cast(_Float16, (uint16_t) (hdr.x >> 16)) * (float) off;
            const u32x4 h0 = *(Gptr<const u32x4>) (p + 16), h1 = *(Gptr<const u32x4>) (p + 32);
            const u32x4 l0 = *(Gptr<const u32x4>) (p + 48 + (sub >> 1) * 32), l1 = *(Gptr<const u32x4>) (p + 64 + (sub >> 1) * 32);
            hi_w[0] = h0.x; hi_w[1] = h0.y; hi_w[2] = h0.z; hi_w[3] = h0.w;
            hi_w[4] = h1.x; hi_w[5] = h1.y; hi_w[6] = h1.z; hi_w[7] = h1.w;
            lo_w[0] = l0.x; lo_w[1] = l0.y; lo_w[2] = l0.z; lo_w[3] = l0.w;
            lo_w[4] = l1.x; lo_w[5] = l1.y; lo_w[6] = l1.z; lo_w[7] = l1.w;
        }
        int v[B] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            u32 code;
            if constexpr (Q8) __builtin_memcpy(&code, (const uint8_t*) p + 2 + 4 * j, 4);
            else code = ((lo_w[j] >> (4 * (sub & 1))) & 0x0f0f0f0fu) | (((hi_w[j] >> sub) & 0x01010101u) << 4);
            if constexpr (B == 4) {
                const u32x4 xv = *(Gptr<const u32x4>) (x + (size_t) (i * 8 + j) * 4);
                v[0] = dot4(code, xv.x, v[0]);
                v[1] = dot4(code, xv.y, v[1]);
                v[2] = dot4(code, xv.z, v[2]);
                v[3] = dot4(code, xv.w, v[3]);
            } else {
#pragma unroll
                for (int b = 0; b < B; ++b) v[b] = dot4(code, x[(size_t) (i * 8 + j) * B + b], v[b]);
            }
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            acc[b] = fmaf(scale, (float) v[b], acc[b]);
            if constexpr (!Q8) acc[b] = fmaf(shift, sum[(size_t) i * B + b], acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float y = wsum32(acc[b]);
        if (!lane) out[(size_t) b * rows + row] = y;
    }
}

template <int C, int B>
__global__ void __launch_bounds__(32) gates(const float* w_, const float* x_, float* y_, int rows) {
    static_assert(C % 128 == 0);
    const int row = blockIdx.x, lane = lane_id();
    const Gptr<const f32x4> w = (Gptr<const f32x4>) uni_g(w_) + (size_t) row * (C / 4);
    const Gptr<const f32x4> x = (Gptr<const f32x4>) uni_g(x_);
    const Gptr<float> y = uni_g(y_);
    float a[B] = {};
#pragma nounroll
    for (int c = lane; c < C / 4; c += 32) {
        const f32x4 v = w[c];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const f32x4 xb = x[(size_t) b * (C / 4) + c];
            a[b] = fmaf(v.x, xb.x, fmaf(v.y, xb.y, fmaf(v.z, xb.z, fmaf(v.w, xb.w, a[b]))));
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float t = wsum32(a[b]);
        if (!lane) y[(size_t) b * rows + row] = t;
    }
}

template <int B> struct Chain {
    u32 prev[B], seen[B], anc[B], slot[B];
    constexpr Chain() : prev{}, seen{}, anc{}, slot{} {
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < kHistory; ++i) {
                const int t = b + i;
                prev[b] |= (t < kHistory ? (u32) t : kFromWindow + t - kHistory) << (8 * i);
            }
            anc[b] = (1u << b) - 1u;
            slot[b] = b;
        }
    }
    static constexpr u32 tail() { return B | (B + 1) << 8 | (B + 2) << 16; }
};

template <class D, int B>
__global__ void __launch_bounds__(D::WV * 32) scan(const float* raw, const float* scale, const float* z, const float* ab, const float* taps,
                                                  const float* dt, const float* rate, const float* gamma, const u32* half, const Chain<B>* chain,
                                                  float* past, float* logd, float* logc, float* out, u32* logk) {
    __shared__ float lds[delta_lds<D>(B)];
    delta_job<D, B, 1, 1, Act::Sigmoid>({raw, scale, z, scale, ab, taps, dt, rate, gamma, half, chain->prev, chain->seen,
                                       chain->anc, chain->slot, past, logd, logc, out, logk, 1e-6f, 1.f / sqrtf((float) D::S)},
                                      blockIdx.x, threadIdx.x >> 5, (LdsReal*) lds);
}

template <class D, int B, Act GATE>
__global__ void __launch_bounds__(D::WV * 32) scan_gated(const float* raw, const float* scale, const float* z, const float* ab, const float* taps,
                                                         const float* dt, const float* rate, const float* gamma, const u32* half, const Chain<B>* chain,
                                                         float* past, float* logd, float* logc, float* out, u32* logk) {
    __shared__ float lds[delta_lds<D>(B)];
    delta_job<D, B, 1, 1, GATE>({raw, scale, z, scale, ab, taps, dt, rate, gamma, half, chain->prev, chain->seen,
                                 chain->anc, chain->slot, past, logd, logc, out, logk, 1e-6f, 1.f / sqrtf((float) D::S)},
                                blockIdx.x, threadIdx.x >> 5, (LdsReal*) lds);
}

template <class D, int B>
__global__ void __launch_bounds__(D::S) fold(float* state, float* past, float* logc, u32* half, const u32* logk, const float* logd) {
    delta_fold_job<D>({state, past, logc, half, logk, logd, (1u << B) - 1u, Chain<B>::tail()}, blockIdx.x, threadIdx.x >> 5);
}

template <int C, int B>
__global__ void __launch_bounds__(128) pack_mixer(const float* x, u32* packed, float* sums, float* scale) {
    const int tile = (int) blockIdx.y;
    x += tile * (B * C);
    packed += tile * (B * C / 4);
    sums += tile * (B * C / 256);
    scale += tile * (B);
    __shared__ float red[4];
    const int w = threadIdx.x >> 5, b = blockIdx.x;
    float z[Cols<C, 4>::NG][8], m = 0.f;
#pragma unroll
    for (int i = 0; i < Cols<C, 4>::NG; ++i) {
        const int g = i * 4 + w;
        if (g < C / 256) {
            load8((Gptr<const float>) x + b * C + g * 256 + lane_id() * 8, z[i]);
#pragma unroll
            for (float v : z[i]) m = fmaxf(m, fabsf(v));
        }
    }
    const float sc = act_scale(team_max<4>(m, w, (LdsReal*) red));
    quant_cols<C, B, 4>(z, rcpn(sc), (Gptr<u32>) packed, (Gptr<float>) sums, b, w);
    if (!threadIdx.x) scale[b] = sc;
}

template <int NE, int K, int B>
__global__ void __launch_bounds__(32) route(const float* logits, const float* scale, u32* pick, float* weight) {
    const int tile = (int) blockIdx.y;
    logits += tile * (B * NE);
    scale += tile * (B);
    pick += tile * (B * K);
    weight += tile * (B * K);
    route_job<NE, K, 1, B, Score::Softmax>({logits, scale, nullptr, pick, weight}, blockIdx.x);
}

template <int NE, int K, int B>
__global__ void __launch_bounds__(32) dispatch(const u32* pick, const u32* where, const float* weight, PlanHead* head, PlaneCall* calls,
                                             u32* cold, float* gain) {
    const int tile = (int) blockIdx.y;
    pick += tile * (B * K);
    weight += tile * (B * K);
    head += tile * (1);
    calls += tile * (B * K);
    cold += tile * (2 * B * K);
    gain += tile * (B * K * B);
    __shared__ u32 lds[plan_lds<NE>()];
    plan_job<NE, K, B>({pick, where, weight, head, calls, cold, gain, 0.f}, (LdsWord*) lds);
}

template <class E, int B>
__global__ void __launch_bounds__(32) up(const PlanHead* head, const PlaneCall* calls, const u32* a, const u32* b, const u32* xf,
                                       const float* sums, const float* scale, float* hid) {
    plane_up_job<E, B>({head, calls, a, b, xf, sums, scale, hid}, blockIdx.x);
}

template <class E, int B>
__global__ void __launch_bounds__(32) mid(const PlanHead* head, const PlaneCall* calls, const float* hid, u32* hf, float* sums, float* scale) {
    plane_mid_job<E, B, Act::Silu>({head, calls, hid, hf, sums, scale, 0.f}, blockIdx.x);
}

template <class E, int B>
__global__ void __launch_bounds__(32) down(const PlanHead* head, const PlaneCall* calls, const u32* a, const u32* b, const u32* hf,
                                         const float* sums, const float* scale, const float* gain, float* out) {
    plane_down_job<E, B>({head, calls, a, b, hf, sums, scale, gain, out}, blockIdx.x);
}

template <class E, int B, int WV = 8>
__global__ void __launch_bounds__(WV * 32) down_coop(const PlanHead* head, const PlaneCall* calls, const u32* a, const u32* b, const u32* hf,
                                                     const float* sums, const float* scale, const float* gain, float* out) {
    __shared__ float red[plane_down_coop_lds<B, WV>()];
    plane_down_coop_job<E, B, WV>({head, calls, a, b, hf, sums, scale, gain, out}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}

template <int H>
__global__ void __launch_bounds__(256) combine(float* res, const float* local, const float* peer, const float* shared,
                                             const float* scale, const float* gate, const PlanHead* head) {
    const int b = blockIdx.x;
    if (head->cold && !peer) return;
    const float g = sigmn(gate[b]) * scale[b];
    for (int c = threadIdx.x; c < H; c += 256) {
        const int i = b * H + c;
        res[i] += fmaf(g, shared[i], local[i] + (peer ? peer[i] : 0.f));
    }
}

struct QwenWeights {
    const float *pre, *ffn, *ab, *taps, *dt, *rate, *gamma, *shared_gate;
    const uint8_t *qkv, *z, *o, *router, *shared_up, *shared_down;
};
struct Experts {
    const u32 *where, *a, *b;
};
struct State {
    float *state, *past;
    u32* half;
};

template <int B = 4, int H = 2048, int F = 512, int NE = 256, int K = 8, class D = DeltaShape<32, 16, 128, 24>>
struct Qwen {
    using E = PlaneShape<Codec::Iq4Xs, H, F, true, Codec::Q4_K>;
    static constexpr int A = D::VH * D::S, N = B * K;
    static_assert(B > 0 && B <= D::LOG && B <= 16 && A % 256 == 0);
    struct Input {
        FlatInput<H, B> flat;
        float scale[B], weight[N];
        u32 pick[N];
    };
    struct Shard {
        PlanHead head;
        PlaneCall calls[N];
        u32 cold[2 * N], hf[N * B * (F / 4)];
        float gain[N * B], hs[N * B * (F / 32)], hn[N * B];
        alignas(16) float hid[N * B * E::UP], partial[B * H];
    };
    struct Scratch {
        Quant<H, B> h;
        Quant<A, B> a;
        Quant<F, B> f;
        FlatInput<A, B> af;
        FlatInput<F, B> ff;
        Input input;
        Shard local;
        alignas(16) float raw[B * D::ROW], z[B * A], mixer[B * A], xf[B * H], y[B * H], gate_up[B * 2 * F];
        float ab[B * 2 * D::VH], logits[B * NE], sg[B], logd[D::log_delta_words()], logc[D::VH * D::LOG];
        u32 logk[D::log_key_words()];
    };
    static void mixer(Launch& run, const QwenWeights& w, State st, const Chain<B>* chain, Scratch& s, float* res) {
        auto& i = s.input;
        run(B, 256, normalize<H, B, 0>, res, nullptr, nullptr, nullptr, w.pre, s.xf, s.h.x, s.h.sums, s.h.scale, 1e-6f);
        run(flat_jobs<H, B>(), 32, flatten<H, B>, s.h.x, i.flat.x, i.flat.sum);
        run(D::ROW, 32, project_rows<H, B>, w.qkv, i.flat.x, i.flat.sum, s.raw, D::ROW);
        run(A, 32, project_rows<H, B>, w.z, i.flat.x, i.flat.sum, s.z, A);
        run(2 * D::VH, 32, gates<H, B>, w.ab, s.xf, s.ab, 2 * D::VH);
        run(D::VH, D::WV * 32, scan<D, B>, s.raw, s.h.scale, s.z, s.ab, w.taps, w.dt, w.rate, w.gamma, st.half, chain,
            st.past, s.logd, s.logc, s.mixer, s.logk);
        run(D::VH, D::S, fold<D, B>, st.state, st.past, s.logc, st.half, s.logk, s.logd);
        run(B, 128, pack_mixer<A, B>, s.mixer, s.a.x, s.a.sums, s.a.scale);
        run(flat_jobs<A, B>(), 32, flatten<A, B>, s.a.x, s.af.x, s.af.sum);
        run(H, 32, project_rows<A, B>, w.o, s.af.x, s.af.sum, s.y, H);
        run(B, 256, normalize<H, B, 1>, res, s.y, s.a.scale, nullptr, w.ffn, s.xf, s.h.x, s.h.sums, i.scale, 1e-6f);
        run(flat_jobs<H, B>(), 32, flatten<H, B>, s.h.x, i.flat.x, i.flat.sum);
        run(NE, 32, project_rows<H, B, true>, w.router, i.flat.x, i.flat.sum, s.logits, NE);
        run(B, 32, route<NE, K, B>, s.logits, i.scale, i.pick, i.weight);
    }
    static void experts(Launch& run, Experts e, const Input& i, Shard& s) {
        run(1, 32, dispatch<NE, K, B>, i.pick, e.where, i.weight, &s.head, s.calls, s.cold, s.gain);
        run(plane_up_jobs<E, N>(), 32, up<E, B>, &s.head, s.calls, e.a, e.b, i.flat.x, i.flat.sum, i.scale, s.hid);
        run(N * B, 32, mid<E, B>, &s.head, s.calls, s.hid, s.hf, s.hs, s.hn);
        run(H / 32, 8 * 32, down_coop<E, B, 8>, &s.head, s.calls, e.a, e.b, s.hf, s.hs, s.hn, s.gain, s.partial);
    }
    static void shared(Launch& run, const QwenWeights& w, Scratch& s) {
        auto& i = s.input;
        run(1, 32, gates<H, B>, w.shared_gate, s.xf, s.sg, 1);
        run(2 * F, 32, project_rows<H, B>, w.shared_up, i.flat.x, i.flat.sum, s.gate_up, 2 * F);
        run(B, 64, activate<F, B, 2>, s.gate_up, i.scale, s.f.x, s.f.sums, s.f.scale);
        run(flat_jobs<F, B>(), 32, flatten<F, B>, s.f.x, s.ff.x, s.ff.sum);
        run(H, 32, project_rows<F, B>, w.shared_down, s.ff.x, s.ff.sum, s.y, H);
    }
    static void finish(Launch& run, Scratch& s, float* res, const float* peer) {
        run(B, 256, combine<H>, res, s.local.partial, peer, s.y, s.f.scale, s.sg, &s.local.head);
    }
    static void forward(Launch& run, const QwenWeights& w, Experts e, State st, const Chain<B>* chain, Scratch& s, float* res) {
        mixer(run, w, st, chain, s, res);
        experts(run, e, s.input, s.local);
        shared(run, w, s);
        finish(run, s, res, nullptr);
    }
};

}
