#pragma once

namespace forge::qwen4 {

constexpr int GB = 8;
constexpr int group_calls(int tiles) { return tiles * N_PICKS / GB + NE; }
constexpr int group_slots(int tiles) { return group_calls(tiles) * GB; }

__global__ void __launch_bounds__(256) k_group_plan(const u32* pick_, const u32* where_, u32* head_, u32* calls_, u32* member_,
                                                    u32* slot_, int pairs) {
    __shared__ u32 lds_[NE * 2];
    LdsWord* lds = (LdsWord*) lds_;
    LdsWord* base = lds + NE;
    const int me = threadIdx.x;
    const Gptr<const u32> pick = uni_g(pick_), where = uni_g(where_);
    const Gptr<u32> head = uni_g(head_), calls = uni_g(calls_), member = uni_g(member_), slot = uni_g(slot_);
    const u32x2 at = *(const Gptr<const u32x2>) (where + me * 2);
    lds[me] = 0u;
    lds_barrier();
#pragma nounroll
    for (int i = me; i < pairs; i += 256) (void) __hip_atomic_fetch_add(lds + pick[i], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    lds_barrier();
    const u32 count = at.x == kNotHeld ? 0u : lds[me];
    lds_barrier();
    lds[me] = (count + GB - 1u) / GB;
    lds_barrier();
    if (me == 0) {
        u32 sum = 0u;
#pragma nounroll
        for (int e = 0; e < NE; ++e) {
            base[e] = sum;
            sum += lds[e];
        }
        head[0] = sum;
    }
    lds_barrier();
    const u32 first = base[me];
#pragma nounroll
    for (u32 done = 0u, n = first; done < count; done += GB, ++n) {
        const u32 left = count - done;
        *(Gptr<u32x4>) (calls + n * 4u) = u32x4{(u32) me, at.x, at.y, left >= GB ? (1u << GB) - 1u : (1u << left) - 1u};
    }
    lds_barrier();
    lds[me] = at.x == kNotHeld ? 0x80000000u : 0u;
    lds_barrier();
#pragma nounroll
    for (int i = me; i < pairs; i += 256) {
        const u32 e = pick[i];
        const u32 n = __hip_atomic_fetch_add(lds + e, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        const u32 to = n & 0x80000000u ? kNotHeld : base[e] * GB + n;
        slot[i] = to;
        if (to != kNotHeld) member[to] = (u32) i / K;
    }
}

__global__ void __launch_bounds__(32) k_group_gather(const u32* head_, const u32* calls_, const u32* member_, const u32* xf_,
                                                     const float* scale_, u32* xg_, float* sg_) {
    const int n = blockIdx.x / GB, j = blockIdx.x % GB, lane = lane_id();
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(head_))[0]) return;
    if (!((((const u32 FORGE_AS4*) uni(calls_))[n * 4 + 3] >> j) & 1u)) return;
    const u32 t = ((const u32 FORGE_AS4*) uni(member_))[n * GB + j];
    const Gptr<const u32> from = uni_g(xf_) + (size_t) (t / B) * (B * H / 4) + t % B;
    const Gptr<u32> to = uni_g(xg_) + (size_t) n * (GB * H / 4) + j;
    const Gptr<const float> scale = uni_g(scale_);
    const Gptr<float> sg = uni_g(sg_);
#pragma unroll 4
    for (int d = lane; d < H / 4; d += 32) to[(size_t) d * GB] = from[(size_t) d * B];
    if (lane == 0) sg[n * GB + j] = scale[t];
}

__global__ void __launch_bounds__(32) k_group_up(const u32* head_, const u32* calls_, const u32* a_, const u32* b_, const u32* xg_,
                                                 const float* sg_, float* hid_) {
    using E = QwenMoE;
    const int n = blockIdx.x / (E::UP / 32), row = (blockIdx.x % (E::UP / 32)) * 32 + lane_id();
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(head_))[0]) return;
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*) uni(calls_) + n * 4;
    const auto pa = uni_g(a_) + (size_t) c[1] * (E::A_BYTES / 4);
    const auto pb = uni_g(b_) + (size_t) c[2] * (E::B_BYTES / 4);
    const auto x = (const u32 FORGE_AS4*) uni(xg_) + (size_t) n * (GB * H / 4);
    const auto sc = (const float FORGE_AS4*) uni(sg_) + n * GB;
    const auto out = uni_g(hid_) + (size_t) n * GB * E::UP + row;
    int who[GB];
#pragma unroll
    for (int t = 0; t < GB; ++t) who[t] = t;
    float y[GB];
    plane_rows<E::CODEC, H, GB, true, GB>(pa, pb, pa + E::AUX_AT / 4, 0, row, x, nullptr, GB, who, y);
    const u32 rows = c[3];
#pragma unroll
    for (int t = 0; t < GB; ++t)
        if (rows >> t & 1u) out[(size_t) t * E::UP] = y[t] * sc[t];
}

__global__ void __launch_bounds__(32) k_group_mid(const u32* head_, const u32* calls_, const float* hid_, u32* hf_, float* sums_, float* scale_) {
    plane_mid_job<QwenMoE, GB, Act::Silu>({(const PlanHead*) head_, (const PlaneCall*) calls_, hid_, hf_, sums_, scale_, 0.f}, blockIdx.x);
}

__global__ void __launch_bounds__(32) k_group_down(const u32* head_, const u32* calls_, const u32* a_, const u32* b_, const u32* hf_,
                                                   const float* sums_, float* stage_) {
    using E = QwenMoE;
    const int n = blockIdx.x / (H / 32), row = (blockIdx.x % (H / 32)) * 32 + lane_id();
    if ((u32) n >= ((const u32 FORGE_AS4*) uni(head_))[0]) return;
    const u32 FORGE_AS4* c = (const u32 FORGE_AS4*) uni(calls_) + n * 4;
    const auto pa = uni_g(a_) + (size_t) c[1] * (E::A_BYTES / 4);
    const auto pb = uni_g(b_) + (size_t) c[2] * (E::B_BYTES / 4);
    const auto x = (const u32 FORGE_AS4*) uni(hf_) + (size_t) n * GB * (F / 4);
    const auto gs = (const float FORGE_AS4*) uni(sums_) + (size_t) n * GB * (F / 32);
    const auto out = uni_g(stage_) + (size_t) n * GB * H + row;
    int who[GB];
#pragma unroll
    for (int t = 0; t < GB; ++t) who[t] = t;
    float y[GB];
    plane_rows<E::DOWN_CODEC, F, GB, true, GB>(pa + E::UP_CODES / 4, pb + E::UP_CODES / 4, pa + (E::AUX_AT + E::pad(E::UP_AUX)) / 4,
                                               0, row, x, gs, GB, who, y);
    const u32 rows = c[3];
#pragma unroll
    for (int t = 0; t < GB; ++t)
        if (rows >> t & 1u) out[(size_t) t * H] = y[t];
}

__global__ void __launch_bounds__(32) k_group_sum(const u32* pick_, const u32* slot_, const float* weight_, const float* stage_,
                                                  const float* scale_, float* out_) {
    const int t = blockIdx.x / (H / 32), row = (blockIdx.x % (H / 32)) * 32 + lane_id();
    const auto pick = (const u32 FORGE_AS4*) uni(pick_) + t * K;
    const auto slot = (const u32 FORGE_AS4*) uni(slot_) + t * K;
    const auto weight = (const float FORGE_AS4*) uni(weight_) + t * K;
    const auto scale = (const float FORGE_AS4*) uni(scale_);
    const auto stage = uni_g(stage_) + row;
    u32 id[K];
#pragma unroll
    for (int k = 0; k < K; ++k) id[k] = pick[k] * K + (u32) k;
    float acc = 0.f;
#pragma nounroll
    for (int i = 0; i < K; ++i) {
        u32 low = ~0u;
#pragma unroll
        for (int k = 0; k < K; ++k) low = id[k] < low ? id[k] : low;
#pragma unroll
        for (int k = 0; k < K; ++k) id[k] = id[k] == low ? ~0u : id[k];
        const u32 k = low % K, s = slot[k];
        if (s != kNotHeld) acc = fmaf(stage[(size_t) s * H], scale[s] * weight[k] * (1.f / Book<QwenMoE::DOWN_CODEC>::unit), acc);
    }
    uni_g(out_)[(size_t) t * H + row] = acc;
}

}
