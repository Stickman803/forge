#pragma once
#include "../../../core/ops/rdna2_broadcast.cuh"

namespace forge::qwen4 {

constexpr int RUN_ROWS = 64, PICKS_AT = image_bytes(H, 64) / 4, IMAGE = PICKS_AT + 2 * K, HID_IMAGE = image_bytes(F, 32) / 4, GLU_IMAGE = 144, LOW_IMAGE = 80;
static_assert(IMAGE % 16 == 0 && HID_IMAGE % 16 == 0 && GLU_IMAGE % 16 == 0 && LOW_IMAGE % 16 == 0);
static_assert(GLU_IMAGE * 4 >= image_bytes(F, 64) && LOW_IMAGE * 4 >= image_bytes(HC_LR, 64));
constexpr int most_runs(int rows, int experts) { return rows * K / RUN_ROWS + experts; }

__global__ void __launch_bounds__(256) k_read_image(const float* x_, const u32* pick_, const float* weight_, u32* image_) {
    const int t = (int) blockIdx.x, me = (int) threadIdx.x, lane = lane_id();
    const Gptr<const f32x4> x = (Gptr<const f32x4>) (uni_g(x_) + (size_t) t * H + me * 8);
    const f32x4 v[2] = {x[0], x[1]};
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i / 4][i % 4]));
    m = fmaxf(m, xlanef<1>(m));
    m = fmaxf(m, xlanef<2>(m));
    m = fmaxf(m, xlanef<4>(m));
    const float k = m > 0.f ? 127.f / m : 0.f;
    u32x2 q = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i / 4] |= ((u32) (int) __builtin_rintf(v[i / 4][i % 4] * k) & 255u) << (i % 4 * 8);
    const Gptr<u32> row = uni_g(image_) + (size_t) t * IMAGE;
    *(Gptr<u32x2>) (row + me * 2) = q;
    if (lane % 8 == 0) ((Gptr<float>) row)[H / 4 + me / 8] = m * (1.f / 127.f);
    if (!pick_) return;
    const Gptr<const u32> pick = uni_g(pick_) + (size_t) t * K, weight = (Gptr<const u32>) uni(weight_) + (size_t) t * K;
    if (me < K) {
        row[PICKS_AT + me] = pick[me];
        row[PICKS_AT + K + me] = weight[me];
    }
}

using Half = _Float16;
typedef Half f16x8 __attribute__((ext_vector_type(8)));
struct Eight {
    f32x4 v[2];
};
FORGE_FI Eight eight(Gptr<const Half> p) {
    const f16x8 h = *(Gptr<const f16x8>) p;
    Eight e;
#pragma unroll
    for (int i = 0; i < 8; ++i) e.v[i / 4][i % 4] = (float) h[i];
    return e;
}
FORGE_FI void put_eight(Gptr<Half> p, const f32x4 (&v)[2]) {
    f16x8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = (Half) v[i / 4][i % 4];
    *(Gptr<f16x8>) p = h;
}
FORGE_FI void put_bytes(Gptr<u32> bytes, Gptr<float> scales, int lane, const f32x4 (&v)[2]) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i / 4][i % 4]));
    m = fmaxf(m, xlanef<1>(m));
    m = fmaxf(m, xlanef<2>(m));
    m = fmaxf(m, xlanef<4>(m));
    const float k = m > 0.f ? 127.f / m : 0.f;
    u32x2 q = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i / 4] |= ((u32) (int) __builtin_rintf(v[i / 4][i % 4] * k) & 255u) << (i % 4 * 8);
    *(Gptr<u32x2>) (bytes + lane * 2) = q;
    if (lane % 8 == 0) scales[lane / 8] = m * (1.f / 127.f);
}

__global__ void __launch_bounds__(256) k_read_norm(const float* res_, const float* gamma_, Half* xn_, u32* image_, float eps) {
    __shared__ float red[8];
    const int t = (int) blockIdx.x / HC, c = (int) blockIdx.x % HC, me = (int) threadIdx.x, wave = me >> 5;
    const Gptr<const f32x4> R = (Gptr<const f32x4>) (uni_g(res_) + (size_t) blockIdx.x * H + me * 8);
    const Gptr<const f32x4> gamma = (Gptr<const f32x4>) (uni_g(gamma_) + (size_t) c * H + me * 8);
    f32x4 v[2] = {R[0], R[1]};
    const f32x4 g[2] = {gamma[0], gamma[1]};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i / 4][i % 4], v[i / 4][i % 4], ss);
    ss = team_sum<8>(ss, wave, (LdsReal*) red);
    const float inv = rsqn(fmaf(ss, 1.f / (float) H, eps));
    v[0] = v[0] * inv * g[0];
    v[1] = v[1] * inv * g[1];
    put_eight(uni_g(xn_) + (size_t) blockIdx.x * H + me * 8, v);
    const Gptr<u32> row = uni_g(image_) + (size_t) t * (image_bytes(HC_DIM, 64) / 4);
    put_bytes(row + c * (H / 4) + (me & ~31) * 2, (Gptr<float>) row + HC_DIM / 4 + c * (H / 64) + wave * 4, me & 31, v);
}

__global__ void __launch_bounds__(256) k_read_mean(const Half* xn_, const Half* gate_, float* mixed_, u32* image_) {
    const int t = (int) blockIdx.x, me = (int) threadIdx.x;
    const Gptr<const Half> xn = uni_g(xn_) + (size_t) t * HC_DIM + me * 8, gate = uni_g(gate_) + (size_t) t * HC_DIM + me * 8;
    f32x4 v[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const Eight x = eight(xn + c * H), g = eight(gate + c * H);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i / 4][i % 4] = fmaf(x.v[i / 4][i % 4], sigmn(g.v[i / 4][i % 4]), v[i / 4][i % 4]);
    }
    v[0] *= 1.f / (float) HC;
    v[1] *= 1.f / (float) HC;
    if (mixed_) {
        const Gptr<f32x4> mixed = (Gptr<f32x4>) (uni_g(mixed_) + (size_t) t * H + me * 8);
        mixed[0] = v[0];
        mixed[1] = v[1];
    }
    const Gptr<u32> row = uni_g(image_) + (size_t) t * IMAGE;
    put_bytes(row + (me & ~31) * 2, (Gptr<float>) row + H / 4 + (me >> 5) * 4, me & 31, v);
}

__global__ void __launch_bounds__(256) k_read_picks(const u32* pick_, const float* weight_, u32* image_, int T_) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i >= rfl(T_) * K) return;
    const Gptr<u32> row = uni_g(image_) + (size_t) (i / K) * IMAGE + PICKS_AT + i % K;
    row[0] = uni_g(pick_)[i];
    row[K] = ((Gptr<const u32>) uni_g(weight_))[i];
}

FORGE_FI f32x4 four(Gptr<const float> p) { return *(Gptr<const f32x4>) p; }
FORGE_FI f32x4 four(Gptr<const unsigned short> p) {
    const u32x2 h = *(Gptr<const u32x2>) p;
    return __builtin_bit_cast(f32x4, u32x4{h.x << 16, h.x & 0xffff0000u, h.y << 16, h.y & 0xffff0000u});
}
FORGE_FI f32x4 four_at(const float* x, int row, int col) { return four(uni_g(x) + (size_t) row * H + col); }
FORGE_FI f32x4 four_at(const u32* image, int row, int col) {
    const Gptr<const u32> x = uni_g(image) + (size_t) row * IMAGE;
    const u32 q = x[col / 4];
    const float s = ((Gptr<const float>) x)[H / 4 + col / 64];
    f32x4 v;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (float) ((int) (q << (24 - 8 * i)) >> 24) * s;
    return v;
}
template <class W, class X = float> __global__ void __launch_bounds__(256) k_read_dense(const W* w_, const X* x_, float* y_, int rows_, int step_, int T_) {
    const int rows = rfl(rows_), step = rfl(step_), T = rfl(T_), sets = (rows + 7) / 8, u = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), r0 = u % sets * 8, t0 = u / sets * 8, lane = lane_id();
    if (t0 >= T) return;
    const Gptr<const W> w = uni_g(w_) + lane * 4;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i / 8][i % 8] = 0.f;
#pragma nounroll
    for (int c = 0; c < H; c += 128) {
        f32x4 wv[8], xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i] = four(w + (size_t) imin(r0 + i, rows - 1) * H + c);
            xv[i] = four_at(x_, imin(t0 + i, T - 1), lane * 4 + c);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < 64; ++i) acc[i / 8][i % 8] = fmaf(wv[i / 8][k], xv[i % 8][k], acc[i / 8][i % 8]);
    }
    const Gptr<float> y = uni_g(y_);
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        const float a = wsum32(acc[i / 8][i % 8]);
        const int r = r0 + i / 8, t = t0 + i % 8;
        if (lane == 0 && r < rows && t < T) y[(size_t) t * step + r] = a;
    }
}

template <int N> FORGE_FI void team_sums(float (&v)[N], LdsReal* lds, int lane, int wave) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float s = wsum32(v[i]);
        if (lane == 0) lds[i * 8 + wave] = s;
    }
    lds_barrier();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v[i] += lds[i * 8 + w];
    }
}

constexpr int FIX_WORDS = 2 * H + 4;
FORGE_FI void two_ways(f32x4 (&v)[2], const float* fix_, LdsReal* lds, int me) {
    const Gptr<const f32x4> at = (Gptr<const f32x4>) (uni_g(fix_) + me * 16);
    const f32x4 u[4] = {at[0], at[1], at[2], at[3]};
    float s[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int k = 0; k < 2; ++k) s[k] = fmaf(v[i / 4][i % 4], u[i / 2][i % 2 * 2 + k], s[k]);
    team_sums(s, lds, me & 31, me >> 5);
    const f32x4 mix = *(const f32x4 FORGE_AS4*) (uni(fix_) + 2 * H);
    const float q[2] = {mix[0] * s[0] + mix[1] * s[1], mix[2] * s[0] + mix[3] * s[1]};
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i / 4][i % 4] += u[i / 2][i % 2 * 2] * q[0] + u[i / 2][i % 2 * 2 + 1] * q[1];
}

constexpr int FINE_LOW = H / 4, FINE_SCALES = FINE_LOW + H / 16, FINE = FINE_SCALES + H / 64;
__global__ void __launch_bounds__(256) k_fine_pack(const Half* from_, u32* to_) {
    const int t = (int) blockIdx.x, me = (int) threadIdx.x;
    const Eight x = eight(uni_g(from_) + (size_t) t * H + me * 8);
    const Gptr<u32> row = uni_g(to_) + (size_t) t * FINE;
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(x.v[i / 4][i % 4]));
    m = fmaxf(m, xlanef<1>(m));
    m = fmaxf(m, xlanef<2>(m));
    m = fmaxf(m, xlanef<4>(m));
    const float k = m > 0.f ? 511.f / m : 0.f;
    u32x2 high = {0u, 0u};
    u32 low = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const u32 q = (u32) (int) __builtin_rintf(x.v[i / 4][i % 4] * k);
        high[i / 4] |= (q >> 2 & 255u) << (i % 4 * 8);
        low |= (q & 3u) << (i * 2);
    }
    *(Gptr<u32x2>) (row + me * 2) = high;
    ((Gptr<unsigned short>) (row + FINE_LOW))[me] = (unsigned short) low;
    if (me % 8 == 0) ((Gptr<float>) row)[FINE_SCALES + me / 8] = m * (1.f / 511.f);
}
__global__ void __launch_bounds__(256) k_fine_open(const u32* from_, Half* to_) {
    const int t = (int) blockIdx.x, me = (int) threadIdx.x;
    const Gptr<const u32> row = uni_g(from_) + (size_t) t * FINE;
    const u32x2 high = *(Gptr<const u32x2>) (row + me * 2);
    const u32 low = ((Gptr<const unsigned short>) (row + FINE_LOW))[me];
    const float s = ((Gptr<const float>) row)[FINE_SCALES + me / 8];
    f32x4 v[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i / 4][i % 4] = (float) (((int) (high[i / 4] << (24 - i % 4 * 8)) >> 24) * 4 + (int) (low >> (i * 2) & 3u)) * s;
    put_eight(uni_g(to_) + (size_t) t * H + me * 8, v);
}

FORGE_FI void block_out(f32x4 (&v)[2], const Half* local_, const Half* peer_, const Half* shared_, const float* gate_, const float* fix_, LdsReal* lds, int t, int me) {
    const size_t at = (size_t) t * H + me * 8;
    const Eight a = eight(uni_g(local_) + at), b = eight(uni_g(peer_) + at);
    v[0] = a.v[0] + b.v[0];
    v[1] = a.v[1] + b.v[1];
    if (shared_) {
        const Eight s = eight(uni_g(shared_) + at);
        const float g = sigmn(((const float FORGE_AS4*) uni(gate_))[t]);
        v[0] += s.v[0] * g;
        v[1] += s.v[1] * g;
    }
    if (fix_) two_ways(v, fix_, lds, me);
}

__global__ void __launch_bounds__(256) k_read_write(float* res_, const Half* local_, const Half* peer_, const Half* shared_, const float* gate_, const float* fix_, const float* inject_) {
    __shared__ float lds_[2 * 8];
    const int t = (int) blockIdx.x, me = (int) threadIdx.x;
    f32x4 v[2];
    block_out(v, local_, peer_, shared_, gate_, fix_, (LdsReal*) lds_, t, me);
    const f32x4 in = *(const f32x4 FORGE_AS4*) (uni(inject_) + (size_t) t * HC);
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(res_) + (size_t) t * HC_DIM + me * 8);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float wt = 2.f * sigmn(in[c] * (1.f / (float) HC));
        R[(size_t) c * (H / 4)] += v[0] * wt;
        R[(size_t) c * (H / 4) + 1] += v[1] * wt;
    }
}

FORGE_FI void read_next(LdsReal* lds, float* res_, const Half* local_, const Half* peer_, const Half* shared_, const float* gate_, const float* fix_, const float* inject_,
                                                   const float* gamma_, Half* xn_, u32* image_, float eps) {
    const int t = (int) blockIdx.x, me = (int) threadIdx.x, wave = me >> 5, lane = me & 31;
    f32x4 v[2];
    block_out(v, local_, peer_, shared_, gate_, fix_, lds + HC * 8, t, me);
    const f32x4 in = *(const f32x4 FORGE_AS4*) (uni(inject_) + (size_t) t * HC);
    const Gptr<f32x4> R = (Gptr<f32x4>) (uni_g(res_) + (size_t) t * HC_DIM + me * 8);
    f32x4 r[HC][2];
    float ss[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float wt = 2.f * sigmn(in[c] * (1.f / (float) HC));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r[c][i] = R[(size_t) c * (H / 4) + i] + v[i] * wt;
            R[(size_t) c * (H / 4) + i] = r[c][i];
        }
        ss[c] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[c] = fmaf(r[c][i / 4][i % 4], r[c][i / 4][i % 4], ss[c]);
    }
    team_sums(ss, lds, lane, wave);
    const Gptr<const f32x4> gamma = (Gptr<const f32x4>) (uni_g(gamma_) + me * 8);
    const Gptr<Half> xn = uni_g(xn_) + (size_t) t * HC_DIM + me * 8;
    const Gptr<u32> row = uni_g(image_) + (size_t) t * (image_bytes(HC_DIM, 64) / 4);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float inv = rsqn(fmaf(ss[c], 1.f / (float) H, eps));
        const f32x4 x[2] = {r[c][0] * inv * gamma[(size_t) c * (H / 4)], r[c][1] * inv * gamma[(size_t) c * (H / 4) + 1]};
        put_eight(xn + c * H, x);
        put_bytes(row + c * (H / 4) + (me & ~31) * 2, (Gptr<float>) row + HC_DIM / 4 + c * (H / 64) + wave * 4, lane, x);
    }
}
__global__ void __launch_bounds__(256) k_read_next(float* res_, const Half* local_, const Half* peer_, const Half* shared_, const float* gate_, const float* fix_, const float* inject_,
                                                   const float* gamma_, Half* xn_, u32* image_, float eps) {
    __shared__ float lds_[(HC + 2) * 8];
    read_next((LdsReal*) lds_, res_, local_, peer_, shared_, gate_, fix_, inject_, gamma_, xn_, image_, eps);
}

__global__ void __launch_bounds__(256) k_read_ple(const float* key_, const float* key_gamma_, float* res_, const float* ask_gamma_, const float* value_,
                                                  const float* norm_gamma_, float* norm_, float eps) {
    __shared__ float lds_[4 * 8];
    const int c = (int) blockIdx.x % HC, me = (int) threadIdx.x;
    const size_t at = (size_t) blockIdx.x * H + me * 8, col = (size_t) c * H + me * 8;
    const Gptr<const f32x4> key = (Gptr<const f32x4>) (uni_g(key_) + at), kg = (Gptr<const f32x4>) (uni_g(key_gamma_) + col), ag = (Gptr<const f32x4>) (uni_g(ask_gamma_) + col);
    const Gptr<const f32x4> value = (Gptr<const f32x4>) (uni_g(value_) + (size_t) ((int) blockIdx.x / HC) * H + me * 8), ng = (Gptr<const f32x4>) (uni_g(norm_gamma_) + col);
    const Gptr<f32x4> res = (Gptr<f32x4>) (uni_g(res_) + at), norm = (Gptr<f32x4>) (uni_g(norm_) + at);
    const f32x4 r[2] = {res[0], res[1]}, v[2] = {value[0], value[1]};
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const f32x4 k = key[i], kn = k * kg[i], an = r[i] * ag[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[0] = fmaf(k[j], k[j], s[0]);
            s[1] = fmaf(r[i][j], r[i][j], s[1]);
            s[2] = fmaf(kn[j], an[j], s[2]);
            s[3] = fmaf(v[i][j], v[i][j], s[3]);
        }
    }
    team_sums(s, (LdsReal*) lds_, me & 31, me >> 5);
    const float score = s[2] * rsqn(fmaf(s[0], 1.f / (float) H, eps)) * rsqn(fmaf(s[1], 1.f / (float) H, eps)) * (1.f / sqrtf((float) H));
    const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f)), g = sigmn(score > 0.f ? mag : score < 0.f ? -mag : 0.f), inv = rsqn(fmaf(s[3] * g * g, 1.f / (float) H, eps));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const f32x4 y = v[i] * g;
        res[i] = r[i] + y;
        norm[i] = y * inv * ng[i];
    }
}

__global__ void __launch_bounds__(256) k_read_conv(const float* hist_, const float* norm_, const unsigned short* taps_, float* res_) {
    const int t = (int) blockIdx.x / (HC_DIM / 256), c = (int) blockIdx.x % (HC_DIM / 256) * 256 + (int) threadIdx.x;
    const Gptr<const float> hist = uni_g(hist_) + (size_t) c * PLE_HIST, norm = uni_g(norm_) + c;
    const u32x2 w = *(Gptr<const u32x2>) (uni_g(taps_) + (size_t) c * 4);
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - PLE_HIST + 3 * k;
        const float x = p >= 0 ? norm[(size_t) imax(p, 0) * HC_DIM] : hist[PLE_HIST + imin(p, -1)];
        sum = fmaf(x, (float) __builtin_bit_cast(_Float16, (unsigned short) (w[k / 2] >> (k % 2 * 16))), sum);
    }
    uni_g(res_)[(size_t) t * HC_DIM + c] += act<Act::Silu>(sum, 0.f);
}

__global__ void __launch_bounds__(256) k_read_past(float* hist_, const float* norm_, int T_) {
    const int c = (int) (blockIdx.x * 256 + threadIdx.x), T = rfl(T_);
    const Gptr<float> hist = uni_g(hist_) + (size_t) c * PLE_HIST;
    const Gptr<const float> norm = uni_g(norm_) + c;
    float x[PLE_HIST];
#pragma unroll
    for (int r = 0; r < PLE_HIST; ++r) {
        const int p = r + T - PLE_HIST;
        x[r] = p >= 0 ? norm[(size_t) imax(p, 0) * HC_DIM] : hist[imin(r + T, PLE_HIST - 1)];
    }
#pragma unroll
    for (int r = 0; r < PLE_HIST; ++r) hist[r] = x[r];
}

__global__ void __launch_bounds__(256) k_read_low(const float* parts_, const float* inject_parts_, u32* image_, float* inject_, int T_) {
    const int t = rfl((int) (blockIdx.x * 8 + (threadIdx.x >> 5))), T = rfl(T_), lane = lane_id();
    if (t >= T) return;
    const Gptr<const f32x4> parts = (Gptr<const f32x4>) (uni_g(parts_) + (size_t) t * HC_LR + lane * 8);
    f32x4 v[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float m = 0.f;
#pragma unroll
    for (int p = 0; p < HC_DIM / H; ++p) {
        v[0] += parts[(size_t) p * T * (HC_LR / 4)];
        v[1] += parts[(size_t) p * T * (HC_LR / 4) + 1];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i / 4][i % 4] = act<Act::Silu>(v[i / 4][i % 4] * (1.f / (float) HC), 0.f);
        m = fmaxf(m, fabsf(v[i / 4][i % 4]));
    }
    m = fmaxf(m, xlanef<1>(m));
    m = fmaxf(m, xlanef<2>(m));
    m = fmaxf(m, xlanef<4>(m));
    const float k = m > 0.f ? 127.f / m : 0.f;
    u32x2 q = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i / 4] |= ((u32) (int) __builtin_rintf(v[i / 4][i % 4] * k) & 255u) << (i % 4 * 8);
    const Gptr<u32> row = uni_g(image_) + (size_t) t * LOW_IMAGE;
    *(Gptr<u32x2>) (row + lane * 2) = q;
    if (lane % 8 == 0) ((Gptr<float>) row)[HC_LR / 4 + lane / 8] = m * (1.f / 127.f);
    if (!inject_parts_) return;
    const Gptr<const float> part = uni_g(inject_parts_) + (size_t) t * HC + lane;
    const Gptr<float> inject = uni_g(inject_) + (size_t) t * HC;
    if (lane < HC) {
        float y = 0.f;
#pragma unroll
        for (int p = 0; p < HC_DIM / H; ++p) y += part[(size_t) p * T * HC];
        inject[lane] = y;
    }
}

__global__ void __launch_bounds__(256) k_read_plan(const u32* image_, const u32* where_, u32* head_, u32* runs_, u32* member_, u32* slot_, int pairs_) {
    __shared__ u32 lds_[NE * 3];
    LdsWord* count = (LdsWord*) lds_;
    LdsWord* rows_at = count + NE;
    LdsWord* runs_at = rows_at + NE;
    const int me = threadIdx.x, pairs = rfl(pairs_);
    const Gptr<const u32> image = uni_g(image_) + PICKS_AT, where = uni_g(where_);
    const auto pick = [&](int i) __attribute__((always_inline)) { return image[(size_t) (i / K) * IMAGE + i % K]; };
    const Gptr<u32> member = uni_g(member_), slot = uni_g(slot_), head = uni_g(head_);
    const u32x2 at = *(const Gptr<const u32x2>) (where + me * 2);
    count[me] = 0u;
    lds_barrier();
#pragma nounroll
    for (int i = me; i < pairs; i += 256) (void) __hip_atomic_fetch_add(count + pick(i), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    lds_barrier();
    const u32 mine = at.x == kNotHeld ? 0u : count[me];
    lds_barrier();
    count[me] = mine;
    lds_barrier();
    if (me == 0) {
        u32 rows = 0u, runs = 0u;
#pragma nounroll
        for (int e = 0; e < NE; ++e) {
            rows_at[e] = rows;
            runs_at[e] = runs;
            rows += count[e];
            runs += (count[e] + RUN_ROWS - 1u) / RUN_ROWS;
        }
        head[0] = runs;
    }
    lds_barrier();
    const u32 first = rows_at[me];
    const Gptr<u32> runs = uni_g(runs_);
#pragma nounroll
    for (u32 done = 0u, n = runs_at[me]; done < mine; done += RUN_ROWS, ++n)
        *(Gptr<u32x4>) (runs + n * 4u) = u32x4{at.x, at.y, first + done, first + (mine - done < RUN_ROWS ? mine : done + RUN_ROWS)};
    lds_barrier();
    count[me] = at.x == kNotHeld ? 0x80000000u : 0u;
    lds_barrier();
#pragma nounroll
    for (int i = me; i < pairs; i += 256) {
        const u32 e = pick(i), n = __hip_atomic_fetch_add(count + e, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        const u32 to = n & 0x80000000u ? kNotHeld : rows_at[e] + n;
        slot[i] = to;
        if (to != kNotHeld) member[to] = (u32) i / K;
    }
}

struct PlaneExperts {
    using E = QwenMoE;
    static FORGE_FI void up(const u32* a_, const u32* b_, u32x4 c, int row, int col, u32 (&w)[4][16], float (&z)[4]) {
        const Gptr<const u32> a = uni_g(a_) + (size_t) c.x * (E::A_BYTES / 4), b = uni_g(b_) + (size_t) c.y * (E::B_BYTES / 4);
        hold_planes<E::CODEC>(a, b, a + E::AUX_AT / 4, (u32) (row * (H / 128) + col * 2), w, z);
    }
    static FORGE_FI void down(const u32* a_, const u32* b_, u32x4 c, int row, int col, u32 (&w)[4][16], float (&z)[4]) {
        const Gptr<const u32> a = uni_g(a_) + (size_t) c.x * (E::A_BYTES / 4), b = uni_g(b_) + (size_t) c.y * (E::B_BYTES / 4);
        hold_planes<E::DOWN_CODEC>(a + E::UP_CODES / 4, b + E::UP_CODES / 4, a + (E::AUX_AT + E::pad(E::UP_AUX)) / 4, (u32) (row * (F / 128) + col * 2), w, z);
    }
};
struct RowExperts {
    static constexpr int UP_BYTES = 2 * F * (H / 256) * RowsIq4::BYTES, BYTES = UP_BYTES + H * (F / 256) * RowsQ4K::BYTES;
    static FORGE_FI void up(const u32* a_, const u32*, u32x4 c, int row, int col, u32 (&w)[4][16], float (&z)[4]) {
        RowsIq4::hold((Gptr<const uint8_t>) uni_g(a_) + (size_t) c.x * BYTES + (row * (H / 256) + col) * RowsIq4::BYTES, w, z);
    }
    static FORGE_FI void down(const u32* a_, const u32*, u32x4 c, int row, int col, u32 (&w)[4][16], float (&z)[4]) {
        RowsQ4K::hold((Gptr<const uint8_t>) uni_g(a_) + (size_t) c.x * BYTES + UP_BYTES + (row * (F / 256) + col) * RowsQ4K::BYTES, w, z);
    }
};
static_assert(RowExperts::BYTES == 1703936);

template <class X> FORGE_FI void read_up(LdsReal* lds, const u32* head_, const u32* runs_, const u32* a_, const u32* b_, const u32* image_, const u32* member_, u32* hid_) {
    constexpr int TEAMS = F / 32;
    const int run = (int) blockIdx.x / TEAMS, set = (int) blockIdx.x % TEAMS, lane = lane_id(), wave = rfl((int) (threadIdx.x >> 5));
    if ((u32) run >= ((const u32 FORGE_AS4*) uni(head_))[0]) return;
    const u32x4 c = *(const u32x4 FORGE_AS4*) (uni(runs_) + run * 4);
    const u32 FORGE_AS4* member = (const u32 FORGE_AS4*) uni(member_);
    Held h;
#pragma unroll
    for (int s = 0; s < 2; ++s)
        X::up(a_, b_, c, s * F + set * 32 + lane, wave, h.w[s], h.z[s]);
#pragma nounroll
    for (int r = (int) c.z, side = 0; r < (int) c.w; r += kRowsFed, side ^= 1) {
        const int n = imin(kRowsFed, (int) c.w - r);
        int id[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) id[i] = (int) member[r + (i < n ? i : 0)];
        LdsReal* L = lds + side * (kFeedLds / 2);
        feed_rows<64>(id, image_, H, wave, n, IMAGE * 4, L, wave, h);
        lds_barrier();
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            g += L[(wave * 8 + k) * kRowsHeld + lane];
            u += L[(wave * 8 + k) * kRowsHeld + 32 + lane];
        }
        const float v = act<Act::Silu>(g, 0.f) * u, m = wmax32(fabsf(v));
        const Gptr<u32> row = uni_g(hid_) + (size_t) (r + wave) * HID_IMAGE;
        if (wave < n) {
            ((Gptr<uint8_t>) row)[set * 32 + lane] = (uint8_t) (int) __builtin_rintf(m > 0.f ? v * (127.f / m) : 0.f);
            if (lane == 0) ((Gptr<float>) row)[F / 4 + set] = m * (1.f / 127.f);
        }
    }
}
template <class X> __global__ void __launch_bounds__(256) k_read_up(const u32* head_, const u32* runs_, const u32* a_, const u32* b_, const u32* image_, const u32* member_, u32* hid_) {
    __shared__ float lds_[kFeedLds];
    read_up<X>((LdsReal*) lds_, head_, runs_, a_, b_, image_, member_, hid_);
}

template <class X, class Y> __global__ void __launch_bounds__(256) k_read_down(const u32* head_, const u32* runs_, const u32* a_, const u32* b_, const u32* hid_, Y* stage_) {
    __shared__ float lds_[kFeedLds];
    LdsReal* lds = (LdsReal*) lds_;
    constexpr int TEAMS = H / 256;
    const int run = (int) blockIdx.x / TEAMS, lane = lane_id(), wave = rfl((int) (threadIdx.x >> 5)), cb = wave & 1, row = ((int) blockIdx.x % TEAMS * 4 + wave / 2) * 64 + lane;
    if ((u32) run >= ((const u32 FORGE_AS4*) uni(head_))[0]) return;
    const u32x4 c = *(const u32x4 FORGE_AS4*) (uni(runs_) + run * 4);
    Held h;
#pragma unroll
    for (int s = 0; s < 2; ++s)
        X::down(a_, b_, c, row + s * 32, cb, h.w[s], h.z[s]);
    const Gptr<Y> y = uni_g(stage_) + row;
#pragma nounroll
    for (int r = (int) c.z, side = 0; r < (int) c.w; r += kRowsFed, side ^= 1) {
        const int n = imin(kRowsFed, (int) c.w - r);
        int id[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) id[i] = r + (i < n ? i : 0);
        LdsReal* L = lds + side * (kFeedLds / 2);
        feed_rows<32>(id, hid_, F, cb, n, HID_IMAGE * 4, L, wave, h);
        lds_barrier();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = cb * 4 + j;
            if (k >= n) continue;
#pragma unroll
            for (int s = 0; s < 2; ++s)
                y[(size_t) (r + k) * H + s * 32] = (Y) (L[(k * 8 + (wave & 6)) * kRowsHeld + s * 32 + lane] + L[(k * 8 + (wave | 1)) * kRowsHeld + s * 32 + lane]);
        }
    }
}

FORGE_FI Eight staged(Gptr<const float> p) { return {{((Gptr<const f32x4>) p)[0], ((Gptr<const f32x4>) p)[1]}}; }
FORGE_FI Eight staged(Gptr<const Half> p) { return eight(p); }

template <class Y> __global__ void __launch_bounds__(256) k_read_sum(const u32* image_, const u32* slot_, const Y* stage_, Half* out_) {
    const int t = (int) blockIdx.x;
    const u32 FORGE_AS4* slot = (const u32 FORGE_AS4*) uni(slot_) + t * K;
    const float FORGE_AS4* weight = (const float FORGE_AS4*) uni(image_) + (size_t) t * IMAGE + PICKS_AT + K;
    const Gptr<const Y> stage = uni_g(stage_) + threadIdx.x * 8;
    f32x4 v[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const u32 s = slot[k];
        if (s == kNotHeld) continue;
        const float f = weight[k];
        const Eight from = staged(stage + (size_t) s * H);
        v[0] += from.v[0] * f;
        v[1] += from.v[1] * f;
    }
    put_eight(uni_g(out_) + (size_t) t * H + threadIdx.x * 8, v);
}

}
