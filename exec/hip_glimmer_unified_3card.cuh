#pragma once
#include "../core/split_glimmer.cuh"
#include "../core/pair_glimmer.cuh"
#include "../core/ops/rdna2_attn.cuh"

namespace forge::unified3 {

using namespace forge::ops;
using forge::split::B;
using forge::split::H;
using forge::split::HH;
using forge::split::HD;
using forge::split::QH;
using forge::split::HALF_A;
using forge::split::ROWS_A;
using forge::split::Int4;
using forge::split::AHEAD_X;
using forge::split::TAKERS;
using forge::split::Wire;
using forge::split::kBlind;
using forge::split::kFlag;
using forge::split::kScore;
using forge::split::seal;
using forge::split::wait_ready;
using forge::split::LATE;
using forge::pair::Post;
using forge::pair::Tx;
using forge::pair::V;
using forge::pair::add_halves;
using forge::pair::add_words;
using forge::pair::drain;
using forge::pair::fresh;
using forge::pair::put8;
using forge::pair::seal_row;
using forge::pair::v4;
using forge::pair::wire_words;

constexpr int V_ALL = 202048;
constexpr int F_ALL = 19968;
constexpr int F_HUB = 8192;
constexpr int F_TWIN = 7680;
constexpr int F_THIRD = 4096;
constexpr int HEAD_HUB = 92288;
constexpr int HEAD_TWIN = 69440;
constexpr int HEAD_THIRD = 40320;
constexpr int HEAD_OFF_HUB = 0;
constexpr int HEAD_OFF_TWIN = HEAD_HUB;
constexpr int HEAD_OFF_THIRD = HEAD_HUB + HEAD_TWIN;
constexpr int PARTS_A = 4;
constexpr int PARTS_O = 4;
constexpr int P_D_HUB = 4;
constexpr int P_D_TWIN = 5;
constexpr int P_D_THIRD = 4;
constexpr int kChunk = 128;
constexpr int kWinDefault = 2048;
constexpr int kRingDefault = 2176;
constexpr int kMaxLayers = 52;
constexpr int kNumTaps = 5;
constexpr int kTapLayers[kNumTaps] = {1, 13, 25, 37, 49};
constexpr int kRx6600MaxCoopWgs = 28;
constexpr int kDefaultSplitsLocal = 4;
constexpr int kDefaultSplitsGlobal = 15;
constexpr int kMaxSplits = 16;
constexpr int kPrefillYielded = 3;
constexpr float kSoftcapMul = 0.19611613513818404f / 20.f;

enum class SplitProfile : int { Cur = 0, Opt = 1 };

struct SplitLayout {
    SplitProfile profile;
    const char* name;
    int f[3];
    int head[3];
    int head_off[3];
    int p_d[3];
};

constexpr int F_OPT_HUB = 7168;
constexpr int F_OPT_TWIN = 7168;
constexpr int F_OPT_THIRD = 5632;
constexpr int HEAD_OPT_HUB = 78080;
constexpr int HEAD_OPT_TWIN = 71680;
constexpr int HEAD_OPT_THIRD = 52288;
constexpr int P_D_OPT_HUB = 4;
constexpr int P_D_OPT_TWIN = 4;
constexpr int P_D_OPT_THIRD = 2;

constexpr SplitLayout kSplitCur = {
    SplitProfile::Cur, "split3-cur",
    {F_HUB, F_TWIN, F_THIRD},
    {HEAD_HUB, HEAD_TWIN, HEAD_THIRD},
    {HEAD_OFF_HUB, HEAD_OFF_TWIN, HEAD_OFF_THIRD},
    {P_D_HUB, P_D_TWIN, P_D_THIRD}
};

constexpr SplitLayout kSplitOpt = {
    SplitProfile::Opt, "split3-opt",
    {F_OPT_HUB, F_OPT_TWIN, F_OPT_THIRD},
    {HEAD_OPT_HUB, HEAD_OPT_TWIN, HEAD_OPT_THIRD},
    {0, HEAD_OPT_HUB, HEAD_OPT_HUB + HEAD_OPT_TWIN},
    {P_D_OPT_HUB, P_D_OPT_TWIN, P_D_OPT_THIRD}
};

struct SplitCurCfg {
    static constexpr SplitProfile kProfile = SplitProfile::Cur;
    static constexpr int kF0 = F_HUB, kF1 = F_TWIN, kF2 = F_THIRD;
    static constexpr int kH0 = HEAD_HUB, kH1 = HEAD_TWIN, kH2 = HEAD_THIRD;
    static constexpr int kPD0 = P_D_HUB, kPD1 = P_D_TWIN, kPD2 = P_D_THIRD;
};

struct SplitOptCfg {
    static constexpr SplitProfile kProfile = SplitProfile::Opt;
    static constexpr int kF0 = F_OPT_HUB, kF1 = F_OPT_TWIN, kF2 = F_OPT_THIRD;
    static constexpr int kH0 = HEAD_OPT_HUB, kH1 = HEAD_OPT_TWIN, kH2 = HEAD_OPT_THIRD;
    static constexpr int kPD0 = P_D_OPT_HUB, kPD1 = P_D_OPT_TWIN, kPD2 = P_D_OPT_THIRD;
};

constexpr int choose_flash_splits(bool local, int n_pages, int max_splits) {
    const int cap = max_splits < 1 ? 1 : max_splits;
    if (n_pages < 1) return 1;
    if (local) {
        const int want = n_pages < 4 ? n_pages : 4;
        return want < cap ? want : cap;
    }
    int want = 1;
    if (n_pages >= 120) want = 15;
    else if (n_pages >= 64) want = 8;
    else want = (n_pages + 3) / 4;
    if (want < 1) want = 1;
    if (want > n_pages) want = n_pages;
    if (want > cap) want = cap;
    return want;
}

constexpr size_t half_words(int c, int mt) {
    const int row = c / 8;
    const int groups = c / 512;
    const int share = row * mt + groups * mt + mt;
    return (size_t)((share + mt + 63) & ~63);
}

constexpr size_t kUsableHubMiB = 10035;
constexpr size_t kUsableTwinMiB = 11468;
constexpr size_t kUsableThirdMiB = 7372;
constexpr size_t kPhysHubMiB = 12242;
constexpr size_t kPhysTwinMiB = 12242;
constexpr size_t kPhysThirdMiB = 8146;

constexpr int coop_wg_limit(bool is_gfx1032, int requested) {
    if (requested < 1) return 1;
    if (is_gfx1032 && requested > kRx6600MaxCoopWgs) return kRx6600MaxCoopWgs;
    return requested;
}

static_assert(F_HUB + F_TWIN + F_THIRD == F_ALL);
static_assert(HEAD_HUB + HEAD_TWIN + HEAD_THIRD == V_ALL);
static_assert(F_HUB % 256 == 0 && F_TWIN % 256 == 0 && F_THIRD % 256 == 0);
static_assert(HEAD_HUB % 64 == 0 && HEAD_TWIN % 64 == 0 && HEAD_THIRD % 64 == 0);
static_assert(TAKERS <= kRx6600MaxCoopWgs);
static_assert((F_HUB / 256) % P_D_HUB == 0 && (F_TWIN / 256) % P_D_TWIN == 0 && (F_THIRD / 256) % P_D_THIRD == 0);
static_assert(F_OPT_HUB + F_OPT_TWIN + F_OPT_THIRD == F_ALL);
static_assert(HEAD_OPT_HUB + HEAD_OPT_TWIN + HEAD_OPT_THIRD == V_ALL);
static_assert(F_OPT_HUB % 256 == 0 && F_OPT_TWIN % 256 == 0 && F_OPT_THIRD % 256 == 0);
static_assert(HEAD_OPT_HUB % 64 == 0 && HEAD_OPT_TWIN % 64 == 0 && HEAD_OPT_THIRD % 64 == 0);
static_assert((F_OPT_HUB / 256) % P_D_OPT_HUB == 0 && (F_OPT_TWIN / 256) % P_D_OPT_TWIN == 0 && (F_OPT_THIRD / 256) % P_D_OPT_THIRD == 0);

template <int C, int MT>
struct HalfM {
    static_assert(C % 512 == 0);
    static constexpr int ROW = C / 8;
    static constexpr int GROUPS = C / 512;
    static constexpr int SUMS = ROW * MT;
    static constexpr int SCALE = SUMS + GROUPS * MT;
    static constexpr int SHARE = SCALE + MT;
    static constexpr int WORDS = (SHARE + MT + 63) & ~63;
};

static_assert(HalfM<H, B>::WORDS == forge::split::Half<H>::WORDS);
static_assert(HalfM<H, B>::SCALE == forge::split::Half<H>::SCALE);
static_assert(HalfM<H, B>::SHARE == forge::split::Half<H>::SHARE);
static_assert(HalfM<2 * HALF_A, B>::WORDS == forge::split::Half<2 * HALF_A>::WORDS);
static_assert(HalfM<2 * F_HUB, B>::WORDS == forge::split::Half<2 * F_HUB>::WORDS);

using KvShape1 = AttnShape<QH, 1, HD, 8, Keys::I8, Feed::Scalar>;

struct UnifiedVramBudget {
    uint64_t weights_bytes[3];
    uint64_t kv_bytes[3];
    uint64_t scratch_bytes[3];
    uint64_t drafter_bytes[3];
    uint64_t total_bytes[3];
    uint64_t usable_cap_bytes[3];
    uint64_t phys_cap_bytes[3];
    int pool_pages;
    bool fits_usable;
    bool fits_phys;
};

constexpr uint64_t mat_bytes_int4(uint64_t rows, uint64_t cols) {
    return (rows * cols) / 2u + (rows * cols) / 64u;
}

constexpr uint64_t expected_pack_bytes(const SplitLayout& sp, int role, int layers) {
    const uint64_t nl = (uint64_t)layers;
    const uint64_t f = (uint64_t)sp.f[role];
    const uint64_t hd = (uint64_t)sp.head[role];
    if (role < 2) {
        return nl * (mat_bytes_int4(ROWS_A, H) + mat_bytes_int4(HH, 2 * HALF_A) + mat_bytes_int4(2u * f, H) + 2u * mat_bytes_int4(HH, f) + 4u * HH * 4u)
             + (layers == kMaxLayers ? (HH * 4u + mat_bytes_int4(hd, H)) : 0u);
    }
    return nl * (mat_bytes_int4(2u * f, H) + 2u * mat_bytes_int4(HH, f))
         + (layers == kMaxLayers ? mat_bytes_int4(hd, H) : 0u);
}

inline int parse_split_profile(const char* spec) {
    if (!spec || spec[0] == '\0') return -1;
    auto eq = [&](const char* a) {
        const char* p = spec;
        while (*p && *a) {
            char c0 = *p;
            char c1 = *a;
            if (c0 >= 'A' && c0 <= 'Z') c0 = char(c0 + ('a' - 'A'));
            if (c1 >= 'A' && c1 <= 'Z') c1 = char(c1 + ('a' - 'A'));
            if (c0 != c1) return false;
            ++p;
            ++a;
        }
        return *p == '\0' && *a == '\0';
    };
    if (eq("cur") || eq("split3-cur") || eq("8192/7680/4096") || eq("8192,7680,4096")) return (int)SplitProfile::Cur;
    if (eq("opt") || eq("split3-opt") || eq("7168/7168/5632") || eq("7168,7168,5632")) return (int)SplitProfile::Opt;
    return -2;
}

inline bool detect_split_layout(
    uint64_t hub_bytes, uint64_t twin_bytes, uint64_t third_bytes,
    int layers, const char* env_override, SplitLayout& out) {
    auto matches = [&](const SplitLayout& sp) {
        return hub_bytes == expected_pack_bytes(sp, 0, layers) &&
               twin_bytes == expected_pack_bytes(sp, 1, layers) &&
               third_bytes == expected_pack_bytes(sp, 2, layers);
    };
    const int ov = parse_split_profile(env_override);
    if (ov == -2) return false;
    if (ov == (int)SplitProfile::Cur) {
        if (!matches(kSplitCur)) return false;
        out = kSplitCur;
        return true;
    }
    if (ov == (int)SplitProfile::Opt) {
        if (!matches(kSplitOpt)) return false;
        out = kSplitOpt;
        return true;
    }
    if (matches(kSplitOpt)) {
        out = kSplitOpt;
        return true;
    }
    if (matches(kSplitCur)) {
        out = kSplitCur;
        return true;
    }
    return false;
}

constexpr uint64_t kv_pool_bytes_i8(int layers, int ctx, int ring) {
    const int pages = (ctx + kPage - 1) / kPage + 16;
    const int n_global = layers / 4;
    const int n_local = layers - n_global;
    const uint64_t per_slot = 128u + 128u + 16u;
    return (uint64_t)n_global * (uint64_t)pages * (uint64_t)kPage * per_slot +
           (uint64_t)n_local * (uint64_t)ring * per_slot;
}

inline UnifiedVramBudget compute_vram_budget(
    int layers, int ctx, int ring,
    int f_hub, int f_twin, int f_third,
    int h_hub, int h_twin, int h_third,
    int max_splits, bool include_drafter) {
    UnifiedVramBudget b{};
    b.pool_pages = (ctx + kPage - 1) / kPage + 16;
    const uint64_t nl = (uint64_t)layers;
    b.weights_bytes[0] = nl * (mat_bytes_int4(ROWS_A, H) + mat_bytes_int4(HH, 2 * HALF_A) + mat_bytes_int4(2 * (uint64_t)f_hub, H) + 2u * mat_bytes_int4(HH, (uint64_t)f_hub) + 4u * HH * 4u)
                       + (layers == kMaxLayers ? (HH * 4u + mat_bytes_int4((uint64_t)h_hub, H)) : 0u);
    b.weights_bytes[1] = nl * (mat_bytes_int4(ROWS_A, H) + mat_bytes_int4(HH, 2 * HALF_A) + mat_bytes_int4(2 * (uint64_t)f_twin, H) + 2u * mat_bytes_int4(HH, (uint64_t)f_twin) + 4u * HH * 4u)
                       + (layers == kMaxLayers ? (HH * 4u + mat_bytes_int4((uint64_t)h_twin, H)) : 0u);
    b.weights_bytes[2] = nl * (mat_bytes_int4(2 * (uint64_t)f_third, H) + 2u * mat_bytes_int4(HH, (uint64_t)f_third))
                       + (layers == kMaxLayers ? mat_bytes_int4((uint64_t)h_third, H) : 0u);
    const uint64_t kv1 = kv_pool_bytes_i8(layers, ctx, ring);
    b.kv_bytes[0] = kv1;
    b.kv_bytes[1] = kv1;
    b.kv_bytes[2] = 0u;
    const uint64_t cur_kv = nl * (16u * 32u + 4u * HD + 16u * 4u) * 4u;
    const uint64_t f_arr[3] = {(uint64_t)f_hub, (uint64_t)f_twin, (uint64_t)f_third};
    const uint64_t h_arr[3] = {(uint64_t)h_hub, (uint64_t)h_twin, (uint64_t)h_third};
    for (int i = 0; i < 3; ++i) {
        uint64_t sc = 0;
        sc += (uint64_t)HalfM<H, kChunk>::WORDS * 2u * 4u * 2u;
        sc += (uint64_t)((f_arr[i] / 4u + f_arr[i] / 256u + 2u) * kChunk + 64u) * 4u;
        sc += (uint64_t)kChunk * 2u * f_arr[i] * 4u;
        sc += (uint64_t)kChunk * HH * 4u * 2u;
        sc += (uint64_t)B * h_arr[i] * 4u * 2u;
        sc += (uint64_t)B * kNumTaps * HH * 4u;
        sc += (uint64_t)HalfM<H, B>::WORDS * 2u * 4u * 2u;
        sc += 2u << 20;
        if (i < 2) {
            sc += (uint64_t)HalfM<2 * HALF_A, kChunk>::WORDS * 2u * 4u;
            sc += (uint64_t)kChunk * ROWS_A * 4u;
            sc += (uint64_t)PARTS_A * B * ROWS_A * 4u;
            sc += (uint64_t)PARTS_O * B * HH * 4u;
            sc += (uint64_t)kChunk * HH * 4u * 2u;
            sc += (uint64_t)max_splits * kChunk * QH * HD * 4u;
            sc += (uint64_t)max_splits * kChunk * QH * 8u;
            sc += (uint64_t)kChunk * QH * HD;
            sc += (uint64_t)kChunk * QH * 4u;
            sc += cur_kv;
            sc += (uint64_t)(layers / 4) * (uint64_t)b.pool_pages * 4u;
            sc += 4u << 20;
        }
        b.scratch_bytes[i] = sc;
    }
    if (include_drafter) {
        const uint64_t dr_ffn_h = 5u * (mat_bytes_int4(2u * 9984u, H) + mat_bytes_int4(H, 9984u));
        const uint64_t dr_head_h = mat_bytes_int4(24576u, H);
        const uint64_t dr_fc = mat_bytes_int4(H, 5u * H);
        const uint64_t dr_attn = 5u * (mat_bytes_int4(6144u, H) + mat_bytes_int4(H, 4096u));
        const uint64_t dr_ffn_t = 5u * (mat_bytes_int4(2u * 9984u, H) + mat_bytes_int4(H, 9984u));
        const uint64_t dr_head_t = mat_bytes_int4(24576u, H);
        const uint64_t dr_kv = 5u * 2u * 8u * 2304u * HD * 2u;
        b.drafter_bytes[0] = dr_ffn_h + dr_head_h + (48u << 20);
        b.drafter_bytes[1] = dr_fc + dr_attn + dr_ffn_t + dr_head_t + dr_kv + (96u << 20);
        b.drafter_bytes[2] = 0u;
    }
    constexpr uint64_t MiB = 1ull << 20;
    b.usable_cap_bytes[0] = kUsableHubMiB * MiB;
    b.usable_cap_bytes[1] = kUsableTwinMiB * MiB;
    b.usable_cap_bytes[2] = kUsableThirdMiB * MiB;
    b.phys_cap_bytes[0] = kPhysHubMiB * MiB;
    b.phys_cap_bytes[1] = kPhysTwinMiB * MiB;
    b.phys_cap_bytes[2] = kPhysThirdMiB * MiB;
    b.fits_usable = true;
    b.fits_phys = true;
    for (int i = 0; i < 3; ++i) {
        b.total_bytes[i] = b.weights_bytes[i] + b.kv_bytes[i] + b.scratch_bytes[i] + b.drafter_bytes[i];
        if (b.total_bytes[i] > b.usable_cap_bytes[i]) b.fits_usable = false;
        if (b.total_bytes[i] > b.phys_cap_bytes[i]) b.fits_phys = false;
    }
    return b;
}

template <int MT>
constexpr u32 area_m(int row) { return (u32)(MT * row + MT * kFlag); }

template <int MT>
struct WireLayout {
    static constexpr u32 AT_XA = 0;
    static constexpr u32 AT_XO = AT_XA + area_m<MT>(HalfM<H, MT>::ROW);
    static constexpr u32 AT_XF = AT_XO + area_m<MT>(HalfM<2 * HALF_A, MT>::ROW);
    static constexpr u32 AT_D_HT = AT_XF + area_m<MT>(HalfM<H, MT>::ROW);
    static constexpr u32 AT_S1 = AT_D_HT + area_m<MT>((int)wire_words<float>(HH));
    static constexpr u32 AT_S2 = AT_S1 + area_m<MT>(0);
    static constexpr u32 WIRE_HT_WORDS = AT_S2 + area_m<MT>(0);
    static constexpr u32 WIRE_H3_XF_WORDS = area_m<MT>(HalfM<H, MT>::ROW);
    static constexpr u32 WIRE_H3_TOTAL_WORDS = 2u * WIRE_H3_XF_WORDS;
    static constexpr u32 AT3_XF = 0;
    static constexpr u32 AT3_XA = WIRE_H3_XF_WORDS;
    static constexpr u32 WIRE_32H_WORDS = area_m<MT>((int)wire_words<float>(HH));
};

constexpr u32 kWireHtWordsMax = WireLayout<kChunk>::WIRE_HT_WORDS;
constexpr u32 kWireH3WordsMax = WireLayout<kChunk>::WIRE_H3_TOTAL_WORDS;
constexpr u32 kWire32hWordsMax = WireLayout<kChunk>::WIRE_32H_WORDS;

template <int C, int MT>
FORGE_FI void give_half_dual_m_body(const u32* x, int own, Tx tx_peer, V* tx_host_raw, u32 tag, int g) {
    typedef HalfM<C, MT> S;
    const Gptr<const u32> mine = (Gptr<const u32>)x + (size_t)own * (size_t)S::WORDS;
    const bool has_host = tx_host_raw != nullptr;
    Tx tx_host(tx_host_raw);
#pragma nounroll
    for (int b = g; b < MT; b += TAKERS)
#pragma nounroll
        for (int c = (int)threadIdx.x * 4; c < S::ROW; c += (int)blockDim.x * 4) {
            v4 v;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = mine[(size_t)(c + i) * (size_t)MT + (size_t)b];
            (tx_peer + (size_t)b * (size_t)S::ROW + (size_t)c).store(v);
            if (has_host) (tx_host + (size_t)b * (size_t)S::ROW + (size_t)c).store(v);
        }
    drain();
    lds_barrier();
    if (threadIdx.x == 0)
#pragma nounroll
        for (int b = g; b < MT; b += TAKERS) {
            const float sc = __builtin_bit_cast(float, (u32)mine[(size_t)S::SCALE + (size_t)b]);
            const float ss = __builtin_bit_cast(float, (u32)mine[(size_t)S::SHARE + (size_t)b]);
            seal(tx_peer + (size_t)S::ROW * (size_t)MT + (size_t)b * kFlag, tag, sc, ss);
            if (has_host) seal(tx_host + (size_t)S::ROW * (size_t)MT + (size_t)b * kFlag, tag, sc, ss);
        }
}

template <int C, int MT>
__global__ void __launch_bounds__(256) k_uni_give_half_dual(const u32* x, V* tx_peer, V* tx_host, u32 tag, int own) {
    give_half_dual_m_body<C, MT>(x, own, Tx(tx_peer), tx_host, tag, (int)blockIdx.x);
}

template <int C, int MT>
__global__ void __launch_bounds__(256) k_uni_take_half_m(
    V* rx, V* rx_stop, V* tx_stop, u32* ledger, u32* dst, u32 read, u32 tag, int slot, int g_base) {
    typedef HalfM<C, MT> S;
    const int g = g_base + (int)blockIdx.x;
    const Gptr<u32> to = (Gptr<u32>)dst + (size_t)slot * (size_t)S::WORDS;
    const Wire wire{rx, rx_stop, tx_stop, ledger, read};
#pragma nounroll
    for (int b = g; b < MT; b += TAKERS) {
        lds_barrier();
        if (threadIdx.x == 0) {
            const v4 s = wire.sealed(rx + (size_t)S::ROW * (size_t)MT + (size_t)b * kFlag, tag, (u32)(C + slot));
            to[(size_t)S::SCALE + (size_t)b] = s.y;
            to[(size_t)S::SHARE + (size_t)b] = s.z;
        }
        lds_barrier();
        V* const row = rx + (size_t)b * (size_t)S::ROW;
        const int lim = (S::ROW + (int)blockDim.x * 4 - 1) / ((int)blockDim.x * 4) * ((int)blockDim.x * 4);
#pragma nounroll
        for (int c = (int)threadIdx.x * 4; c < lim; c += (int)blockDim.x * 4) {
            v4 v{};
            if (c < S::ROW) v = fresh(row + c);
            int s = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s = dot4(v[i], 0x01010101u, s);
                if (c < S::ROW) to[(size_t)(c + i) * (size_t)MT + (size_t)b] = v[i];
            }
            s += xlane<1>(s);
            s += xlane<2>(s);
            s += xlane<4>(s);
            s += xlane<8>(s);
            if (c < S::ROW && (lane_id() & 15) == 0) {
                to[(size_t)S::SUMS + (size_t)(c / 64) * (size_t)MT + (size_t)b] = __builtin_bit_cast(u32, (float)s);
            }
        }
    }
    drain();
}

template <int MT, int C, int DIM, int WV>
FORGE_FI void keep_half_m(const float (&z)[Cols<DIM, WV>::NG][8], u32* x, int b, int w, float sc, float ss) {
    typedef Cols<DIM, WV> S;
    typedef HalfM<C, MT> Hm;
    static_assert(DIM == C / 2);
    const int lane = lane_id();
    const float k = rcpn(sc);
    const Gptr<u32> X = uni_g(x);
#pragma unroll
    for (int i = 0; i < S::NG; ++i)
        if (S::on(i, w)) {
            const int g = S::group(i, w);
            u32 q[2] = {0u, 0u};
#pragma unroll
            for (int n = 0; n < 8; ++n) q[n & 1] = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(z[i][n] * k) + 128.f, (u32)(n >> 1), q[n & 1]);
            q[0] ^= 0x80808080u;
            q[1] ^= 0x80808080u;
            const size_t at = (size_t)(g * 64 + lane * 2);
            X[at * (size_t)MT + (size_t)b] = q[0];
            X[(at + 1u) * (size_t)MT + (size_t)b] = q[1];
            const int s = wsum32i(dot4(q[1], 0x01010101u, dot4(q[0], 0x01010101u, 0)));
            if (lane == 0) X[(size_t)Hm::SUMS + (size_t)g * (size_t)MT + (size_t)b] = __builtin_bit_cast(u32, (float)s);
        }
    if (threadIdx.x == 0) {
        X[(size_t)Hm::SCALE + (size_t)b] = __builtin_bit_cast(u32, sc);
        X[(size_t)Hm::SHARE + (size_t)b] = __builtin_bit_cast(u32, ss);
    }
}

template <int MT, int C, int DIM, int WV>
FORGE_FI void zero_half_m(u32* x, int b, int w) {
    typedef Cols<DIM, WV> S;
    typedef HalfM<C, MT> Hm;
    const int lane = lane_id();
    const Gptr<u32> X = uni_g(x);
#pragma unroll
    for (int i = 0; i < S::NG; ++i)
        if (S::on(i, w)) {
            const int g = S::group(i, w);
            const size_t at = (size_t)(g * 64 + lane * 2);
            X[at * (size_t)MT + (size_t)b] = 0u;
            X[(at + 1u) * (size_t)MT + (size_t)b] = 0u;
            if (lane == 0) X[(size_t)Hm::SUMS + (size_t)g * (size_t)MT + (size_t)b] = 0u;
        }
    if (threadIdx.x == 0) {
        X[(size_t)Hm::SCALE + (size_t)b] = __builtin_bit_cast(u32, 5.9604645e-8f);
        X[(size_t)Hm::SHARE + (size_t)b] = 0u;
    }
}

template <int MT>
__global__ void __launch_bounds__(256) k_uni_copy_res_half(const float* from, float* to, int rows, int step_from, int step_to) {
    const Gptr<const float> src = (Gptr<const float>)from;
    const Gptr<float> dst = (Gptr<float>)to;
    for (int i = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4; i < rows * HH; i += (int)gridDim.x * 1024) {
        const int r = i / HH;
        const int c = i % HH;
        *(Gptr<f32x4>)(dst + (size_t)r * (size_t)step_to + (size_t)c) = *(Gptr<const f32x4>)(src + (size_t)r * (size_t)step_from + (size_t)c);
    }
}

template <int MT>
__global__ void __launch_bounds__(256) k_uni_open_half(const float* res, const float* pre, u32* x, int n_valid) {
    typedef Cols<HH, 8> C;
    __shared__ float red_[16];
    LdsReal* const red = (LdsReal*)red_;
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    if (b >= n_valid) {
        zero_half_m<MT, H, HH, 8>(x, b, w);
        return;
    }
    float z[C::NG][8];
    float ss = 0.f, am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            float r[8], g[8];
            load8(uni_g(res) + (size_t)b * (size_t)HH + (size_t)col, r);
            load8(uni_g(pre) + (size_t)col, g);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss = fmaf(r[j], r[j], ss);
                z[i][j] = r[j] * g[j];
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    }
    team_sum_max<8>(ss, am, w, red);
    keep_half_m<MT, H, HH, 8>(z, x, b, w, act_scale(am), ss);
}

template <int TN, int TM, int NW, int BKS, int MT, int C, int HALF_MODE, bool NORM>
__global__ void __launch_bounds__(NW * 32) k_uni_gemm_half(
    const uint4* W_, const SO* so_, const u32* X_base_, float* out_, int nblk, int S, int own) {
    constexpr int BN = 32 * TN;
    constexpr int BT = NW * TM;
    constexpr int NT = NW * 32;
    constexpr int KD = BKS * 8;
    constexpr int RWS = KD + 4;
    constexpr int NSG = 8 / BKS;
    constexpr int WPT = (BN * BKS + NT - 1) / NT;
    constexpr int NTT = MT / BT;
    typedef HalfM<C, MT> Hm;
    static_assert(8 % BKS == 0 && MT % BT == 0 && (BN * BKS) % NT == 0 && RWS % 4 == 0);
    typedef u32 u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));
    __shared__ __attribute__((aligned(16))) u32 lw_[2][BN * RWS];
    LdsWord* const lw0 = (LdsWord*)lw_[0];
    LdsWord* const lw1 = (LdsWord*)lw_[1];
    const Gptr<const u32x4> W = (Gptr<const u32x4>)W_;
    const Gptr<const u32> so = (Gptr<const u32>)so_;
    const int half = HALF_MODE == 0 ? 0 : (HALF_MODE == 1 ? own : (1 - own));
    const u32 FORGE_AS4* const X_own = (const u32 FORGE_AS4*)X_base_ + (size_t)own * (size_t)Hm::WORDS;
    const u32 FORGE_AS4* const X_half = HALF_MODE == 0 ? (const u32 FORGE_AS4*)X_base_ : ((const u32 FORGE_AS4*)X_base_ + (size_t)half * (size_t)Hm::WORDS);
    const float FORGE_AS4* const GS_half = (const float FORGE_AS4*)(X_half + Hm::SUMS);
    Gptr<float> out = (Gptr<float>)out_;
    const int tid = (int)threadIdx.x;
    const int lane = lane_id();
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int rows = rfl(nblk * 32);
    const int G = rfl(S / 8);
    const int HG = rfl(HALF_MODE == 0 ? G : (G / 2));
    const int bid = rfl((int)blockIdx.x);
    const int tt = rfl(bid % NTT);
    const int rt = rfl(bid / NTT);
    const int n0 = rfl(rt * BN);
    const int tw = rfl(tt * BT + wv * TM);
    const int g0 = rfl(HALF_MODE == 0 ? 0 : (half * HG));
    const u32 FORGE_AS4* const X = X_half + tw;
    const float FORGE_AS4* const GS = GS_half + tw;
    const Gptr<const u32x4> Wt = W + n0;
    const Gptr<const u32> sot = so + (size_t)(n0 >> 5) * (size_t)G * 32u + (size_t)lane;
    u32x4 rw[WPT];
    u32 sq_raw[TN];
    int acc[TN][TM];
    float y[TN][TM];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            acc[j][i] = 0;
            y[j][i] = 0.f;
        }
    }
    const auto gload = [&](int stg) __attribute__((always_inline)) {
        const Gptr<const u32x4> w0 = Wt + (size_t)(g0 * 8 + stg * BKS) * (size_t)rows;
#pragma unroll
        for (int v = 0; v < WPT; ++v) {
            const int e = tid + NT * v;
            rw[v] = w0[(size_t)(e / BN) * (size_t)rows + (size_t)(e % BN)];
        }
    };
    const auto lstore = [&](int buf) __attribute__((always_inline)) {
        LdsWord* const base = buf ? lw1 : lw0;
#pragma unroll
        for (int v = 0; v < WPT; ++v) {
            const int e = tid + NT * v;
            const u32x4 q = rw[v];
            LdsWord* const d = base + (e % BN) * RWS + (e / BN) * 8;
            const u32 m = 0x0F0F0F0Fu;
            d[0] = q.x & m;
            d[1] = (q.x >> 4) & m;
            d[2] = q.y & m;
            d[3] = (q.y >> 4) & m;
            d[4] = q.z & m;
            d[5] = (q.z >> 4) & m;
            d[6] = q.w & m;
            d[7] = (q.w >> 4) & m;
        }
    };
    const int ns = rfl(HG * NSG);
    int buf = 0;
    gload(0);
    lstore(0);
    lds_barrier();
    const u32 rd_off = (u32)(lane * RWS);
#pragma nounroll
    for (int s = 0; s < ns; ++s) {
        const int gl = rfl(s / NSG);
        if (s + 1 < ns) gload(s + 1);
        if ((s % NSG) == 0) {
            const int g = rfl(g0 + gl);
#pragma unroll
            for (int j = 0; j < TN; ++j) sq_raw[j] = sot[((size_t)j * (size_t)G + (size_t)g) * 32u];
        }
        FORGE_PIN();
        LdsWord* const lbuf = (buf ? lw1 : lw0) + rd_off;
        const u32 FORGE_AS4* const Xs = X + (size_t)(s * BKS) * 8u * (size_t)MT;
        u32 xbuf[2][TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) xbuf[0][i] = Xs[i];
#pragma unroll
        for (int kq = 0; kq < KD / 4; ++kq) {
            u32x4_a16 bcur[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) bcur[j] = *(const FORGE_AS3 u32x4_a16*)(lbuf + 32 * j * RWS + 4 * kq);
            FORGE_PIN();
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int kk = 4 * kq + q;
                const int cur = kk & 1;
                const int nxt = cur ^ 1;
                if (kk + 1 < KD) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) xbuf[nxt][i] = Xs[(size_t)(kk + 1) * (size_t)MT + (size_t)i];
                }
                FORGE_PIN();
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const u32 bv = bcur[j][q];
#pragma unroll
                    for (int i = 0; i < TM; ++i) acc[j][i] = dot4(bv, xbuf[cur][i], acc[j][i]);
                }
            }
        }
        if ((s + 1) % NSG == 0) {
            float gs[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) gs[i] = GS[(size_t)gl * (size_t)MT + (size_t)i];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const SO sqj = __builtin_bit_cast(SO, sq_raw[j]);
                const float sc = (float)sqj.s;
                const float of = (float)sqj.o;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    y[j][i] += sc * ((float)acc[j][i] + of * gs[i]);
                    acc[j][i] = 0;
                }
            }
        }
        if (s + 1 < ns) lstore(buf ^ 1);
        lds_barrier();
        buf ^= 1;
    }
    if constexpr (HALF_MODE == 2) {
        const float FORGE_AS4* const sc_own_p = (const float FORGE_AS4*)(X_own + Hm::SCALE);
        const float FORGE_AS4* const sc_peer_p = (const float FORGE_AS4*)(X_half + Hm::SCALE);
        const float FORGE_AS4* const ss_own_p = (const float FORGE_AS4*)(X_own + Hm::SHARE);
        const float FORGE_AS4* const ss_peer_p = (const float FORGE_AS4*)(X_half + Hm::SHARE);
#pragma nounroll
        for (int i = 0; i < TM; ++i) {
            const int b = tw + i;
            const float sc_own = sc_own_p[b];
            const float sc_peer = sc_peer_p[b];
            const float ss_sum = own ? (ss_peer_p[b] + ss_own_p[b]) : (ss_own_p[b] + ss_peer_p[b]);
            const float mult = NORM ? rsqn(fmaf(ss_sum, 1.f / (float)C, 1e-5f)) : 1.f;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const size_t at = (size_t)b * (size_t)rows + (size_t)(n0 + lane + 32 * j);
                out[at] = (out[at] * sc_own + y[j][i] * sc_peer) * mult;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                out[(size_t)(tw + i) * (size_t)rows + (size_t)(n0 + lane + 32 * j)] = y[j][i];
            }
        }
    }
}

constexpr int uni_gemm_grid(int rows, int mt, int tn, int tm, int nw) {
    return (rows / (32 * tn)) * (mt / (nw * tm));
}

template <int MT, int PARTS, bool LOCAL>
__global__ void __launch_bounds__(256) k_uni_attn_prep_i8(
    const float* raw_, const u64* inc_, const int* row_pos_, const int* write_slot_,
    u32* Q_, float* qf_, u32* K_, u32* V_, float* meta_,
    u32* cur_K_, u32* cur_V_, float* cur_meta_,
    int active_rows, int write_cur) {
    constexpr int JOBS = QH + 2;
    const int j = rfl((int)(blockIdx.x * 8u + (threadIdx.x >> 5)));
    if (j >= active_rows * JOBS) return;
    const int b = rfl(j / JOBS);
    const int h = rfl(j % JOBS);
    const int lane = lane_id();
    const int p = ((const int FORGE_AS4*)uni(row_pos_))[b];
    const Gptr<const float> raw_base = uni_g(raw_);
    float x[4];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t off = (size_t)b * (size_t)ROWS_A + (size_t)h * (size_t)HD + (size_t)(i * 32 + lane);
        float v = raw_base[off];
#pragma unroll
        for (int s = 1; s < PARTS; ++s) v += raw_base[off + (size_t)s * (size_t)MT * (size_t)ROWS_A];
        x[i] = v;
        ss = fmaf(v, v, ss);
    }
    if (h <= QH) {
        const float n = rsqn(fmaf(wsum32(ss), 1.f / (float)HD, 1e-5f));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= n;
        if constexpr (LOCAL) {
            const Gptr<const u64> inc = uni_g(inc_);
#pragma unroll
            for (int i = 0; i < 2; ++i) rope_pair(x[i], x[i + 2], rope_turn(p, inc[i * 32 + lane]));
        }
    }
    if (!LOCAL && h >= QH) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = wmax32(x[i]);
            const float lo = -wmax32(-x[i]);
            const float sc = (float)(_Float16)fmaxf((hi > lo ? hi - lo : fabsf(hi)) / 15.f, 0x1p-24f);
            const float of = (float)(_Float16)(lo / sc);
            x[i] = (fminf(15.f, fmaxf(0.f, __builtin_rintf(x[i] / sc - of))) + of) * sc;
        }
    }
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(x[i]));
    m = fmaxf(wmax32(m), 1.0e-20f);
    const float k = 127.f * rcpn(m);
    u32 bytes[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) bytes[i] = (u32)(int)__builtin_rintf(x[i] * k) & 255u;

    if (h < QH) {
        Gptr<u32> Q = uni_g(Q_);
        Gptr<float> qf = uni_g(qf_);
        const size_t base = (size_t)(b * QH + h) * 32u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = i * 32 + lane;
            const u32 b0 = bytes[i];
            const u32 b1 = (u32)xlane<1>((int)b0);
            const u32 b2 = (u32)xlane<2>((int)b0);
            const u32 b3 = (u32)xlane<2>((int)b1);
            if ((lane & 3) == 0) Q[base + (size_t)(d >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) qf[(size_t)b * (size_t)QH + (size_t)h] = m * (kLog2e / 127.f) * kScore;
        return;
    }

    const int slot_pool = ((const int FORGE_AS4*)uni(write_slot_))[b];
    const auto write_k = [&](u32* dst_k, float* dst_m, u32 sl) __attribute__((always_inline)) {
        Gptr<u32> K = uni_g(dst_k);
        Gptr<float> meta = uni_g(dst_m);
        const size_t base = (size_t)sl * 32u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = i * 32 + lane;
            const u32 b0 = bytes[i];
            const u32 b1 = (u32)xlane<1>((int)b0);
            const u32 b2 = (u32)xlane<2>((int)b0);
            const u32 b3 = (u32)xlane<2>((int)b1);
            if ((lane & 3) == 0) K[base + (size_t)(d >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) meta[meta_at(sl, 0)] = m * (1.f / 127.f);
    };
    const auto write_v = [&](u32* dst_v, float* dst_m, u32 sl) __attribute__((always_inline)) {
        Gptr<unsigned char> Vb = (Gptr<unsigned char>)uni(dst_v);
        Gptr<float> meta = uni_g(dst_m);
        const size_t base = (size_t)(sl / 4u) * (size_t)HD * 4u + (size_t)(sl % 4u);
#pragma unroll
        for (int i = 0; i < 4; ++i) Vb[base + (size_t)(i * 32 + lane) * 4u] = (unsigned char)bytes[i];
        if (lane == 0) {
            meta[meta_at(sl, 1)] = log2n(m);
            meta[meta_at(sl, 2)] = 127.f * rcpn(m);
            meta[meta_at(sl, 3)] = 0.f;
        }
    };

    if (write_cur) {
        if (h == QH) write_k(cur_K_, cur_meta_, (u32)b);
        else write_v(cur_V_, cur_meta_, (u32)b);
    }
    if (slot_pool >= 0) {
        if (h == QH) write_k(K_, meta_, (u32)slot_pool);
        else write_v(V_, meta_, (u32)slot_pool);
    }
}

template <int MT, int BM, int HPG, bool LOCAL>
__global__ void __launch_bounds__(BM * HPG * 4) k_uni_flash_i8(
    const u32* K_, const u32* V_, const u32* Q_, const float* meta_, const float* qf_,
    const u32* page_table_, const int* pos_, float* part_, float2* zr_,
    int n_valid, int ring, int win, int pool_pages, int splits) {
    static_assert(BM == 8 && (HPG == 8 || HPG == 16) && QH % HPG == 0 && MT % BM == 0);
    constexpr int NT = BM * HPG * 4;
    constexpr int KV4_PER_T = (kPage * 32) / (NT * 4);
    constexpr int NTILES = (MT / BM) * (QH / HPG);
    constexpr int HW = 8;
    constexpr int HG_SHIFT = HPG == 16 ? 4 : 3;
    constexpr int HG_MASK = HPG - 1;
    constexpr int W_HSHIFT = HPG == 16 ? 1 : 0;
    typedef u32 u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));
    __shared__ __attribute__((aligned(16))) u32 lK_[kPage * 32];
    __shared__ __attribute__((aligned(16))) u32 lV_[kQuads * HD];
    __shared__ float lMs_[kPage];
    __shared__ float lMl_[kPage];
    __shared__ float lIv_[kPage];
    __shared__ u32 lEw_[2][BM * HPG * 4];
    __shared__ float lF_[2][BM * HPG];
    __shared__ float lMc_[2][BM * HPG];
    FORGE_AS3 u32x4_a16* const lK4 = (FORGE_AS3 u32x4_a16*)lK_;
    FORGE_AS3 u32x4_a16* const lV4 = (FORGE_AS3 u32x4_a16*)lV_;
    LdsReal* const lMs = (LdsReal*)lMs_;
    LdsReal* const lMl = (LdsReal*)lMl_;
    LdsReal* const lIv = (LdsReal*)lIv_;
    LdsWord* const lEw0 = (LdsWord*)lEw_[0];
    LdsWord* const lEw1 = (LdsWord*)lEw_[1];
    LdsReal* const lF0 = (LdsReal*)lF_[0];
    LdsReal* const lF1 = (LdsReal*)lF_[1];
    LdsReal* const lMc0 = (LdsReal*)lMc_[0];
    LdsReal* const lMc1 = (LdsReal*)lMc_[1];

    const int tid = (int)threadIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    const int bid = rfl((int)blockIdx.x);
    const int tile = rfl(bid % NTILES);
    const int split = rfl(bid / NTILES);
    const int bt = rfl(tile % (MT / BM));
    const int hg = rfl(tile / (MT / BM));
    const int b0 = rfl(bt * BM);
    const int h0 = rfl(hg * HPG);
    if (b0 >= n_valid) return;

    const Gptr<const u32x4_a16> K4 = (Gptr<const u32x4_a16>)uni(K_);
    const Gptr<const u32x4_a16> V4 = (Gptr<const u32x4_a16>)uni(V_);
    const Gptr<const u32> Q = uni_g(Q_);
    const Gptr<const float> meta = uni_g(meta_);
    const Gptr<const float> qf = uni_g(qf_);
    const Gptr<const u32> pt = uni_g(page_table_);
    const Gptr<const int> pos = uni_g(pos_);

    const int bh = tid >> 2;
    const int lb = bh >> HG_SHIFT;
    const int lh = bh & HG_MASK;
    const int sub = tid & 3;
    const int tb_valid = (b0 + lb) < n_valid;
    const int pq = tb_valid ? pos[b0 + lb] : 0;
    const int p_lo = LOCAL ? imax(0, pq - win + 1) : 0;
    const int p_hi = tb_valid ? pq : -1;
    const float cq = tb_valid ? qf[(size_t)(b0 + lb) * (size_t)QH + (size_t)(h0 + lh)] : 0.f;

    u32 q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = tb_valid ? Q[((size_t)(b0 + lb) * (size_t)QH + (size_t)(h0 + lh)) * 32u + (size_t)(sub * 8 + i)] : 0u;
    }

    int lo_min = 0x7fffffff;
    int hi_max = 0;
    for (int i = 0; i < BM; ++i) {
        if (b0 + i < n_valid) {
            const int pi = pos[b0 + i];
            const int li = LOCAL ? imax(0, pi - win + 1) : 0;
            lo_min = imin(lo_min, li);
            hi_max = imax(hi_max, pi);
        }
    }
    const int p_first = rfl(lo_min / kPage);
    const int p_last = rfl(hi_max / kPage);
    const int n_pages = rfl(p_last - p_first + 1);
    const int i0 = rfl(split * n_pages / splits);
    const int i1 = rfl((split + 1) * n_pages / splits);

    const int wb = rfl(w >> W_HSHIFT);
    const int wh0 = rfl(HPG == 16 ? ((w & 1) * HW) : 0);
    const int pv_valid = rfl((b0 + wb) < n_valid);

    float R = kBlind;
    float z = 0.f;
    float acc[HW][4];
#pragma unroll
    for (int h = 0; h < HW; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[h][c] = 0.f;

#pragma nounroll
    for (int pi = i0; pi < i1; ++pi) {
        const int lp = rfl(p_first + pi);
        const int phys_page = LOCAL ? rfl(lp % (ring / kPage)) : rfl(lp < pool_pages ? (int)pt[lp] : 0);
        const size_t kv4_base = (size_t)phys_page * (size_t)(kPage * 8);
#pragma unroll
        for (int i = 0; i < KV4_PER_T; ++i) lK4[tid + i * NT] = K4[kv4_base + (size_t)(tid + i * NT)];
#pragma unroll
        for (int i = 0; i < KV4_PER_T; ++i) lV4[tid + i * NT] = V4[kv4_base + (size_t)(tid + i * NT)];
        if (tid < kPage) {
            const u32 slot = (u32)(phys_page * kPage + tid);
            lMs[tid] = meta[meta_at(slot, 0)];
            lMl[tid] = meta[meta_at(slot, 1)];
            lIv[tid] = meta[meta_at(slot, 2)];
        }
        lds_barrier();

        const int page_tok0 = rfl(lp * kPage);
#pragma nounroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const int s0 = q4 * 16;
            const int tok0 = page_tok0 + s0;
            const bool full_q4 = tb_valid && (tok0 >= p_lo) && (tok0 + 15 <= p_hi);
            const bool all_full = ballot(!full_q4) == 0u;
            float l4[4] = {kBlind, kBlind, kBlind, kBlind};
            float M = kBlind;
            if (all_full) {
#pragma nounroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    const bool mine = (g4 == sub);
#pragma nounroll
                    for (int k = 0; k < 4; ++k) {
                        const int s = s0 + g4 * 4 + k;
                        const int koff = s * 8 + sub * 2;
                        const u32x4_a16 ka = lK4[koff];
                        const float ms_s = lMs[s];
                        const float ml_s = lMl[s];
                        int dot = dot4(ka.x, q[0], 0);
                        dot = dot4(ka.y, q[1], dot);
                        dot = dot4(ka.z, q[2], dot);
                        dot = dot4(ka.w, q[3], dot);
                        FORGE_PIN();
                        const u32x4_a16 kb = lK4[koff + 1];
                        dot = dot4(kb.x, q[4], dot);
                        dot = dot4(kb.y, q[5], dot);
                        dot = dot4(kb.z, q[6], dot);
                        dot = dot4(kb.w, q[7], dot);
                        dot += xlane<1>(dot);
                        dot += xlane<2>(dot);
                        const float val = fmaf((float)dot * ms_s, cq, ml_s);
                        if (mine) {
                            if (k == 0) l4[0] = val;
                            else if (k == 1) l4[1] = val;
                            else if (k == 2) l4[2] = val;
                            else l4[3] = val;
                        }
                        M = fmaxf(M, val);
                    }
                }
            } else {
#pragma nounroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    const bool mine = (g4 == sub);
#pragma nounroll
                    for (int k = 0; k < 4; ++k) {
                        const int j = g4 * 4 + k;
                        const int s = s0 + j;
                        const int koff = s * 8 + sub * 2;
                        const u32x4_a16 ka = lK4[koff];
                        const float ms_s = lMs[s];
                        const float ml_s = lMl[s];
                        int dot = dot4(ka.x, q[0], 0);
                        dot = dot4(ka.y, q[1], dot);
                        dot = dot4(ka.z, q[2], dot);
                        dot = dot4(ka.w, q[3], dot);
                        FORGE_PIN();
                        const u32x4_a16 kb = lK4[koff + 1];
                        dot = dot4(kb.x, q[4], dot);
                        dot = dot4(kb.y, q[5], dot);
                        dot = dot4(kb.z, q[6], dot);
                        dot = dot4(kb.w, q[7], dot);
                        dot += xlane<1>(dot);
                        dot += xlane<2>(dot);
                        const int tok = tok0 + j;
                        const bool seen = tb_valid && tok >= p_lo && tok <= p_hi;
                        const float val = seen ? fmaf((float)dot * ms_s, cq, ml_s) : kBlind;
                        if (mine) {
                            if (k == 0) l4[0] = val;
                            else if (k == 1) l4[1] = val;
                            else if (k == 2) l4[2] = val;
                            else l4[3] = val;
                        }
                        M = fmaxf(M, val);
                    }
                }
            }
            const bool valid = M > -1.0e20f;
            const float new_R = valid ? fmaxf(R, M) : R;
            const float f_old = valid ? (R > -1.0e20f ? exp2n(R - new_R) : 0.f) : 1.f;
            const float mc = valid ? exp2n(M - new_R) : 0.f;
            const float up = kTopWeight - fmaxf(M, -1.0e20f);
            u32 ew = 0u;
            float zc_part = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float r = valid ? __builtin_rintf(exp2n(l4[k] + up)) : 0.f;
                ew = __builtin_amdgcn_cvt_pk_u8_f32(r, (u32)k, ew);
                zc_part = fmaf(r, lIv[s0 + sub * 4 + k], zc_part);
            }
            zc_part += xlanef<1>(zc_part);
            zc_part += xlanef<2>(zc_part);
            const int ew_buf = q4 & 1;
            LdsWord* const lEw = ew_buf ? lEw1 : lEw0;
            LdsReal* const lF = ew_buf ? lF1 : lF0;
            LdsReal* const lMc = ew_buf ? lMc1 : lMc0;
            lEw[bh * 4 + sub] = ew;
            if (sub == 0) {
                lF[bh] = f_old;
                lMc[bh] = mc;
                z = fmaf(mc, zc_part, z * f_old);
                R = new_R;
            }
            lds_barrier();

            if (pv_valid) {
                const int idx0 = wb * HPG + wh0;
                {
                    const u32x4_a16 vv = lV4[(q4 * 4) * (HD / 4) + lane];
                    FORGE_PIN();
#pragma unroll
                    for (int h = 0; h < HW; ++h) {
                        const int idx = idx0 + h;
                        const u32 ewq = lEw[idx * 4];
                        const float fo = lF[idx];
                        const float mo = lMc[idx];
                        acc[h][0] = fmaf(mo, (float)dot4(vv.x, ewq, 0), acc[h][0] * fo);
                        acc[h][1] = fmaf(mo, (float)dot4(vv.y, ewq, 0), acc[h][1] * fo);
                        acc[h][2] = fmaf(mo, (float)dot4(vv.z, ewq, 0), acc[h][2] * fo);
                        acc[h][3] = fmaf(mo, (float)dot4(vv.w, ewq, 0), acc[h][3] * fo);
                        FORGE_PIN();
                    }
                }
#pragma nounroll
                for (int qu = 1; qu < 4; ++qu) {
                    const u32x4_a16 vv = lV4[(q4 * 4 + qu) * (HD / 4) + lane];
                    FORGE_PIN();
#pragma unroll
                    for (int h = 0; h < HW; ++h) {
                        const int idx = idx0 + h;
                        const u32 ewq = lEw[idx * 4 + qu];
                        const float mo = lMc[idx];
                        acc[h][0] = fmaf(mo, (float)dot4(vv.x, ewq, 0), acc[h][0]);
                        acc[h][1] = fmaf(mo, (float)dot4(vv.y, ewq, 0), acc[h][1]);
                        acc[h][2] = fmaf(mo, (float)dot4(vv.z, ewq, 0), acc[h][2]);
                        acc[h][3] = fmaf(mo, (float)dot4(vv.w, ewq, 0), acc[h][3]);
                        FORGE_PIN();
                    }
                }
            }
        }
        lds_barrier();
    }

    if (pv_valid) {
        Gptr<float> part = uni_g(part_);
        Gptr<f32x2> zr = uni_g((f32x2*)zr_);
#pragma unroll
        for (int h = 0; h < HW; ++h) {
            const size_t at = ((size_t)split * (size_t)MT + (size_t)(b0 + wb)) * (size_t)QH + (size_t)(h0 + wh0 + h);
            const size_t po = at * (size_t)HD + (size_t)(lane * 4);
            part[po + 0] = acc[h][0];
            part[po + 1] = acc[h][1];
            part[po + 2] = acc[h][2];
            part[po + 3] = acc[h][3];
        }
        if (sub == 0 && lb < BM && b0 + lb < n_valid) {
            const size_t at = ((size_t)split * (size_t)MT + (size_t)(b0 + lb)) * (size_t)QH + (size_t)(h0 + lh);
            zr[at] = f32x2{z, R};
        }
    }
}

template <int MT>
__global__ void __launch_bounds__(512) k_uni_attn_fin_half(
    const float* part_, const float2* zr_, const float* raw_,
    u32* xo_, int splits, int n_valid, int own) {
    __shared__ float red_[16];
    __shared__ int count_[16];
    LdsReal* const red = (LdsReal*)red_;
    FORGE_AS3 int* const count = (FORGE_AS3 int*)count_;
    typedef HalfM<2 * HALF_A, MT> Hm;
    const int b = (int)blockIdx.x;
    const int h = (int)(threadIdx.x >> 5);
    const int lane = lane_id();
    const Gptr<u32> X = uni_g(xo_) + (size_t)own * (size_t)Hm::WORDS;
    if (b >= n_valid) {
        const size_t at = (size_t)(h * (HD / 4) + lane);
        if (!(lane & 1)) {
            X[at * (size_t)MT + (size_t)b] = 0u;
            X[(at + 1u) * (size_t)MT + (size_t)b] = 0u;
        }
        if (lane == 0 && !(h & 1)) X[(size_t)Hm::SUMS + (size_t)(h >> 1) * (size_t)MT + (size_t)b] = 0u;
        if (threadIdx.x == 0) {
            X[(size_t)Hm::SCALE + (size_t)b] = __builtin_bit_cast(u32, 5.9604645e-8f);
            X[(size_t)Hm::SHARE + (size_t)b] = 0u;
        }
        return;
    }
    const Gptr<const float> part = uni_g(part_);
    const Gptr<const f32x2> zr = uni_g((const f32x2*)zr_);
    float top = kBlind;
#pragma nounroll
    for (int sp = 0; sp < splits; ++sp) {
        const size_t at = ((size_t)sp * (size_t)MT + (size_t)b) * (size_t)QH + (size_t)h;
        top = fmaxf(top, zr[at].y);
    }
    f32x4 acc{0.f, 0.f, 0.f, 0.f};
    float z = 0.f;
#pragma nounroll
    for (int sp = 0; sp < splits; ++sp) {
        const size_t at = ((size_t)sp * (size_t)MT + (size_t)b) * (size_t)QH + (size_t)h;
        const f32x2 t = zr[at];
        const float sc = (t.x > 0.f && top > -1.0e20f) ? exp2n(t.y - top) : 0.f;
        const f32x4 v = *(Gptr<const f32x4>)(part + at * (size_t)HD + (size_t)(lane * 4));
        z = fmaf(sc, t.x, z);
        acc += sc * v;
    }
    const f32x4 g = *(Gptr<const f32x4>)(uni_g(raw_) + (size_t)b * (size_t)ROWS_A + (size_t)(HALF_A + 2 * HD + h * HD + lane * 4));
    const float r = z > 0.f ? rcpn(z) : 0.f;
    float y[8];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[i] = acc[i] * r * sigmn(g[i]);
        am = fmaxf(am, fabsf(y[i]));
        y[4 + i] = xlanef<1>(y[i]);
    }
    const float sc = act_scale(team_max<16>(am, h, red));
    const float k = rcpn(sc);
    u32 w[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i & 1] = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(y[i] * k) + 128.f, (u32)(i >> 1), w[i & 1]);
    w[0] ^= 0x80808080u;
    w[1] ^= 0x80808080u;
    const bool even = !(lane & 1);
    const int s = wsum32i(even ? dot4(w[1], 0x01010101u, dot4(w[0], 0x01010101u, 0)) : 0);
    const size_t at = (size_t)(h * (HD / 4) + lane);
    if (even) {
        X[at * (size_t)MT + (size_t)b] = w[0];
        X[(at + 1u) * (size_t)MT + (size_t)b] = w[1];
    }
    if (lane == 0) count[h] = s;
    lds_barrier();
    if (lane == 0 && !(h & 1)) X[(size_t)Hm::SUMS + (size_t)(h >> 1) * (size_t)MT + (size_t)b] = __builtin_bit_cast(u32, (float)(count[h] + count[h + 1]));
    if (threadIdx.x == 0) {
        X[(size_t)Hm::SCALE + (size_t)b] = __builtin_bit_cast(u32, sc);
        X[(size_t)Hm::SHARE + (size_t)b] = 0u;
    }
}

FORGE_FI void attend_i8_slot(
    u32 q_lane, float cq,
    Gptr<const u32> K, Gptr<const u32> V, Gptr<const float> meta,
    u32 sl, int lane, float (&acc)[4], float& z, float& R) {
    const int dot = wsum32i(dot4(K[(size_t)sl * 32u + (size_t)lane], q_lane, 0));
    const float ms = meta[meta_at(sl, 0)];
    const float ml = meta[meta_at(sl, 1)];
    const float iv = meta[meta_at(sl, 2)];
    const float score = fmaf((float)dot * ms, cq, ml);
    const float new_R = fmaxf(R, score);
    const float f_old = R > -1.0e20f ? exp2n(R - new_R) : 0.f;
    const float up = kTopWeight - fmaxf(score, -1.0e20f);
    const float r = __builtin_rintf(exp2n(score + up));
    const float mc = exp2n(score - new_R);
    const float w_scale = mc * r;
    const Gptr<const unsigned char> Vb = (Gptr<const unsigned char>)V;
    const size_t v_base = (size_t)(sl / 4u) * (size_t)HD * 4u + (size_t)(sl % 4u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float vv = (float)(int)(signed char)Vb[v_base + (size_t)(lane * 4 + i) * 4u];
        acc[i] = fmaf(w_scale, vv, acc[i] * f_old);
    }
    z = fmaf(mc, r * iv, z * f_old);
    R = new_R;
}

template <bool LOCAL, int PARTS>
__global__ void __launch_bounds__(512) k_uni_attend_i8(
    const u32* Q_, const float* qf_,
    const u32* K_, const u32* V_, const float* meta_,
    const u32* cur_K_, const u32* cur_V_, const float* cur_meta_,
    const float* raw_, const int* row_pos_, const u32* anc_, const u32* page_table_,
    u32* xo_, int committed_len, int ring, int window, int active_rows) {
    __shared__ float red_[16];
    __shared__ int count_[16];
    LdsReal* const red = (LdsReal*)red_;
    FORGE_AS3 int* const count = (FORGE_AS3 int*)count_;
    const int b = (int)blockIdx.x;
    const int h = (int)(threadIdx.x >> 5);
    const int lane = lane_id();
    float y[8] = {};
    float am = 0.f;
    if (b < active_rows) {
        const Gptr<const u32> Q = uni_g(Q_);
        const Gptr<const float> qf = uni_g(qf_);
        const Gptr<const u32> K = uni_g(K_);
        const Gptr<const u32> V = uni_g(V_);
        const Gptr<const float> meta = uni_g(meta_);
        const Gptr<const u32> cK = uni_g(cur_K_);
        const Gptr<const u32> cV = uni_g(cur_V_);
        const Gptr<const float> cM = uni_g(cur_meta_);
        const Gptr<const int> row_pos = uni_g(row_pos_);
        const Gptr<const u32> anc = uni_g(anc_);
        const Gptr<const u32> pt = uni_g(page_table_);

        const int p = row_pos[b];
        const int lo = LOCAL ? imax(0, p - window + 1) : 0;
        const u32 q_lane = Q[(size_t)(b * QH + h) * 32u + (size_t)lane];
        const float cq = qf[(size_t)b * (size_t)QH + (size_t)h];

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        float z = 0.f;
        float R = kBlind;
        if (lo < committed_len) {
            if constexpr (LOCAL) {
                for (int t = lo; t < committed_len; ++t) {
                    attend_i8_slot(q_lane, cq, K, V, meta, (u32)(t % ring), lane, acc, z, R);
                }
            } else {
                const int p0 = lo >> 6;
                const int p1 = (committed_len - 1) >> 6;
                for (int lp = p0; lp <= p1; ++lp) {
                    const int s0 = lp << 6;
                    const int from = imax(lo, s0);
                    const int to = imin(committed_len, s0 + kPage);
                    const u32 phys = pt[lp];
                    for (int t = from; t < to; ++t) {
                        attend_i8_slot(q_lane, cq, K, V, meta, phys * (u32)kPage + (u32)(t - s0), lane, acc, z, R);
                    }
                }
            }
        }
        const u32 mask = anc[b];
        for (int j = 0; j < active_rows; ++j) {
            if (((mask >> j) & 1u) && (!LOCAL || row_pos[j] >= lo)) {
                attend_i8_slot(q_lane, cq, cK, cV, cM, (u32)j, lane, acc, z, R);
            }
        }
        const Gptr<const float> gate_base = uni_g(raw_) + (size_t)b * (size_t)ROWS_A + (size_t)(HALF_A + 2 * HD + h * HD + lane * 4);
        f32x4 g = *(Gptr<const f32x4>)gate_base;
#pragma unroll
        for (int s = 1; s < PARTS; ++s) g += *(Gptr<const f32x4>)(gate_base + (size_t)s * (size_t)B * (size_t)ROWS_A);
        const float r = z > 0.f ? rcpn(z) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            y[i] = acc[i] * r * sigmn(g[i]);
            am = fmaxf(am, fabsf(y[i]));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) y[4 + i] = xlanef<1>(y[i]);
    const float sc = act_scale(team_max<16>(am, h, red));
    const float k = rcpn(sc);
    u32 w[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i & 1] = __builtin_amdgcn_cvt_pk_u8_f32(__builtin_rintf(y[i] * k) + 128.f, (u32)(i >> 1), w[i & 1]);
    w[0] ^= 0x80808080u;
    w[1] ^= 0x80808080u;
    const bool even = !(lane & 1);
    const int s = wsum32i(even ? dot4(w[1], 0x01010101u, dot4(w[0], 0x01010101u, 0)) : 0);
    const u32 at = (u32)(h * (HD / 4) + lane);
    const Gptr<u32> X = uni_g(xo_);
    if (even) {
        X[at * B + b] = w[0];
        X[(at + 1u) * B + b] = w[1];
    }
    if (lane == 0) count[h] = s;
    lds_barrier();
    if (lane == 0 && !(h & 1)) X[HalfM<2 * HALF_A, B>::SUMS + (h >> 1) * B + b] = __builtin_bit_cast(u32, (float)(count[h] + count[h + 1]));
    if (threadIdx.x == 0) {
        X[HalfM<2 * HALF_A, B>::SCALE + b] = __builtin_bit_cast(u32, sc);
        X[HalfM<2 * HALF_A, B>::SHARE + b] = 0u;
    }
}

__global__ void __launch_bounds__(128) k_uni_commit_kv_i8(
    const unsigned long long* cur_k_ptrs_, const unsigned long long* cur_v_ptrs_, const unsigned long long* cur_m_ptrs_,
    const unsigned long long* pool_k_ptrs_, const unsigned long long* pool_v_ptrs_, const unsigned long long* pool_m_ptrs_,
    const int* layer_gidx_, const int* meta_, int layers, int count) {
    const int l = (int)(blockIdx.x / (u32)count);
    const int i = (int)(blockIdx.x % (u32)count);
    if (l >= layers) return;
    const Gptr<const int> meta = (Gptr<const int>)meta_;
    const int src = meta[64 + i];
    const int g = ((Gptr<const int>)layer_gidx_)[l];
    const int dst = g < 0 ? meta[80 + i] : meta[96 + g * 16 + i];
    if (src < 0 || src >= B || dst < 0) return;
    const int d = (int)threadIdx.x;
    const Gptr<const u32> ck = (Gptr<const u32>)(uintptr_t)((Gptr<const unsigned long long>)cur_k_ptrs_)[l];
    const Gptr<const unsigned char> cv = (Gptr<const unsigned char>)(uintptr_t)((Gptr<const unsigned long long>)cur_v_ptrs_)[l];
    const Gptr<const float> cm = (Gptr<const float>)(uintptr_t)((Gptr<const unsigned long long>)cur_m_ptrs_)[l];
    const Gptr<u32> pk = (Gptr<u32>)(uintptr_t)((Gptr<const unsigned long long>)pool_k_ptrs_)[l];
    const Gptr<unsigned char> pv = (Gptr<unsigned char>)(uintptr_t)((Gptr<const unsigned long long>)pool_v_ptrs_)[l];
    const Gptr<float> pm = (Gptr<float>)(uintptr_t)((Gptr<const unsigned long long>)pool_m_ptrs_)[l];
    if (d < 32) pk[(size_t)dst * 32u + (size_t)d] = ck[(size_t)src * 32u + (size_t)d];
    pv[((size_t)(dst / 4) * (size_t)HD + (size_t)d) * 4u + (size_t)(dst % 4)] =
        cv[((size_t)(src / 4) * (size_t)HD + (size_t)d) * 4u + (size_t)(src % 4)];
    if (d < 4) pm[meta_at((u32)dst, d)] = cm[meta_at((u32)src, d)];
}

template <int MT, int P, int STAGE>
__global__ void __launch_bounds__(256) k_uni_resid_o(
    float* res, const float* part, const float* post, const float* pre, u32* x,
    V* tx_ss, V* rx_ss, V* rx_stop, V* tx_stop, u32* ledger, u32 read, u32 tag, int own, int n_valid) {
    typedef Cols<HH, 8> C;
    __shared__ float red_[25];
    LdsReal* const red = (LdsReal*)red_;
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    if (b >= n_valid) {
        if constexpr ((STAGE & split::FIRST) != 0) {
            if (threadIdx.x == 0) {
                seal(Tx(tx_ss) + (size_t)b * kFlag, tag, 0.f, 0.f);
                drain();
            }
        }
        if constexpr ((STAGE & split::SECOND) != 0) {
            if (threadIdx.x == 0) (void)Wire{rx_ss, rx_stop, tx_stop, ledger, read}.sealed(rx_ss + (size_t)b * kFlag, tag, 1);
            lds_barrier();
            zero_half_m<MT, H, HH, 8>(x + (size_t)own * (size_t)HalfM<H, MT>::WORDS, b, w);
        }
        return;
    }
    float z[C::NG][8], y[C::NG][8];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = y[i][j] = 0.f;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) load_parts<P>(uni_g(part) + (size_t)b * (size_t)HH + (size_t)(C::group(i, w) * 256 + lane * 8), (size_t)MT * (size_t)HH, 1.f, y[i]);
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(y[i][j], y[i][j], ss);
    ss = team_sum<8>(ss, w, red);
    if (threadIdx.x == 0) {
        if constexpr ((STAGE & split::FIRST) != 0) {
            seal(Tx(tx_ss) + (size_t)b * kFlag, tag, ss, 0.f);
            drain();
        }
        if constexpr ((STAGE & split::SECOND) != 0) {
            const float peer = __builtin_bit_cast(float, (u32)Wire{rx_ss, rx_stop, tx_stop, ledger, read}.sealed(rx_ss + (size_t)b * kFlag, tag, 1).y);
            red[24] = own ? peer + ss : ss + peer;
        }
    }
    if constexpr (STAGE == split::FIRST) return;
    lds_barrier();
    const float n = rsqn(fmaf(red[24], 1.f / (float)H, 1e-8f));
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            float g[8];
            load8(uni_g(post) + (size_t)(C::group(i, w) * 256 + lane * 8), g);
#pragma unroll
            for (int j = 0; j < 8; ++j) y[i][j] *= g[j] * n;
        }
    float ss2 = 0.f, am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            const Gptr<float> at = uni_g(res) + (size_t)b * (size_t)HH + (size_t)col;
            float r[8], g[8];
            load8(at, r);
            load8(uni_g(pre) + (size_t)col, g);
#pragma unroll
            for (int j = 0; j < 8; ++j) r[j] += y[i][j];
            store8(at, r);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss2 = fmaf(r[j], r[j], ss2);
                z[i][j] = r[j] * g[j];
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    team_sum_max<8>(ss2, am, w, red + 8);
    keep_half_m<MT, H, HH, 8>(z, x + (size_t)own * (size_t)HalfM<H, MT>::WORDS, b, w, act_scale(am), ss2);
}

template <int F, int MT>
__global__ void __launch_bounds__(512) k_uni_swiglu(const float* part, u32* x, int n_valid) {
    typedef Cols<F, 16> C;
    __shared__ float red[16];
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    if (b >= n_valid) {
        zero_half_m<MT, 2 * F, F, 16>(x, b, w);
        return;
    }
    float z[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) z[i][j] = 0.f;
        if (C::on(i, w)) {
            const Gptr<const float> at = uni_g(part) + (size_t)b * (size_t)(2 * F) + (size_t)(C::group(i, w) * 256 + lane * 8);
            float u[8];
            load8(at, z[i]);
            load8(at + F, u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                z[i][j] = z[i][j] * sigmn(z[i][j]) * u[j];
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    }
    keep_half_m<MT, 2 * F, F, 16>(z, x, b, w, act_scale(team_max<16>(am, w, (LdsReal*)red)), 0.f);
}

template <int MT, int P, class W>
__global__ void __launch_bounds__(256) k_uni_give_d_half(const float* part, const float* xs, V* tx, u32 tag, int n_valid) {
    typedef Cols<HH, 8> C;
    constexpr u32 ROW = wire_words<W>(HH);
    const int g = (int)blockIdx.x;
    const int w = (int)(threadIdx.x >> 5);
#pragma nounroll
    for (int b = g; b < MT; b += TAKERS) {
        if (b < n_valid) {
#pragma unroll
            for (int i = 0; i < C::NG; ++i)
                if (C::on(i, w)) {
                    const int at = C::group(i, w) * 256 + lane_id() * 8;
                    float y[8];
                    load_parts<P>(uni_g(part) + (size_t)b * (size_t)HH + (size_t)at, (size_t)MT * (size_t)HH, ((const float FORGE_AS4*)uni(xs))[b], y);
                    put8<W>(Tx(tx) + (size_t)b * (size_t)ROW, (u32)at, y);
                }
        } else {
#pragma unroll
            for (int i = 0; i < C::NG; ++i)
                if (C::on(i, w)) {
                    const int at = C::group(i, w) * 256 + lane_id() * 8;
                    float y[8] = {};
                    put8<W>(Tx(tx) + (size_t)b * (size_t)ROW, (u32)at, y);
                }
        }
        seal_row(Tx(tx), ROW, (u32)MT, b, tag);
    }
}

template <int MT, int P, class W, int STAGE>
__global__ void __launch_bounds__(256) k_uni_resid_d_3card(
    float* res, const float* part, const float* xs, const float* post, const float* pre, u32* x,
    V* rx_peer, V* rx_third, V* tx_ss, V* rx_ss,
    V* rx_stop_ht, V* tx_stop_ht, V* rx_stop_3, V* tx_stop_3,
    u32* ledger, u32 read, u32 tag, int own, int n_valid) {
    typedef Cols<HH, 8> C;
    constexpr u32 ROW = wire_words<W>(HH);
    __shared__ float red_[25];
    LdsReal* const red = (LdsReal*)red_;
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    if (b >= n_valid) {
        if (rx_peer) Post{rx_peer, rx_stop_ht, tx_stop_ht, ledger, read, tag, 2}.row(ROW, b);
        if (rx_third) Post{rx_third, rx_stop_3, tx_stop_3, ledger, read, tag, 3}.row(ROW, b);
        if constexpr ((STAGE & split::FIRST) != 0) {
            if (threadIdx.x == 0) {
                seal(Tx(tx_ss) + (size_t)b * kFlag, tag, 0.f, 0.f);
                drain();
            }
        }
        if constexpr ((STAGE & split::SECOND) != 0) {
            if (threadIdx.x == 0) (void)Wire{rx_ss, rx_stop_ht, tx_stop_ht, ledger, read}.sealed(rx_ss + (size_t)b * kFlag, tag, 1);
            lds_barrier();
            zero_half_m<MT, H, HH, 8>(x + (size_t)own * (size_t)HalfM<H, MT>::WORDS, b, w);
        }
        return;
    }
    float y[C::NG][8], z[C::NG][8];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = z[i][j] = 0.f;
    const float sc_own = ((const float FORGE_AS4*)uni(xs))[b];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) load_parts<P>(uni_g(part) + (size_t)b * (size_t)HH + (size_t)(C::group(i, w) * 256 + lane * 8), (size_t)MT * (size_t)HH, sc_own, y[i]);
    if (rx_peer) {
        Post{rx_peer, rx_stop_ht, tx_stop_ht, ledger, read, tag, 2}.row(ROW, b);
        V* const row = rx_peer + (size_t)b * (size_t)ROW;
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
                const u32 col = (u32)(C::group(i, w) * 256 + lane * 8);
                if constexpr (sizeof(W) == 2) add_halves(fresh(row + col / 2), y[i]);
                else {
                    add_words(fresh(row + col), y[i], 0);
                    add_words(fresh(row + col + 4), y[i], 4);
                }
            }
    }
    if (rx_third) {
        Post{rx_third, rx_stop_3, tx_stop_3, ledger, read, tag, 3}.row(ROW, b);
        V* const row = rx_third + (size_t)b * (size_t)ROW;
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
                const u32 col = (u32)(C::group(i, w) * 256 + lane * 8);
                if constexpr (sizeof(W) == 2) add_halves(fresh(row + col / 2), y[i]);
                else {
                    add_words(fresh(row + col), y[i], 0);
                    add_words(fresh(row + col + 4), y[i], 4);
                }
            }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(y[i][j], y[i][j], ss);
    ss = team_sum<8>(ss, w, red);
    if (threadIdx.x == 0) {
        if constexpr ((STAGE & split::FIRST) != 0) {
            seal(Tx(tx_ss) + (size_t)b * kFlag, tag, ss, 0.f);
            drain();
        }
        if constexpr ((STAGE & split::SECOND) != 0) {
            const float peer = __builtin_bit_cast(float, (u32)Wire{rx_ss, rx_stop_ht, tx_stop_ht, ledger, read}.sealed(rx_ss + (size_t)b * kFlag, tag, 1).y);
            red[24] = own ? peer + ss : ss + peer;
        }
    }
    if constexpr (STAGE == split::FIRST) return;
    lds_barrier();
    const float n = rsqn(fmaf(red[24], 1.f / (float)H, 1e-8f));
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            float g[8];
            load8(uni_g(post) + (size_t)(C::group(i, w) * 256 + lane * 8), g);
#pragma unroll
            for (int j = 0; j < 8; ++j) y[i][j] *= g[j] * n;
        }
    float ss2 = 0.f, am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            const Gptr<float> dst = uni_g(res) + (size_t)b * (size_t)HH + (size_t)col;
            float r[8], g[8];
            load8(dst, r);
            load8(uni_g(pre) + (size_t)col, g);
#pragma unroll
            for (int j = 0; j < 8; ++j) r[j] += y[i][j];
            store8(dst, r);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ss2 = fmaf(r[j], r[j], ss2);
                z[i][j] = r[j] * g[j];
                am = fmaxf(am, fabsf(z[i][j]));
            }
        }
    team_sum_max<8>(ss2, am, w, red + 8);
    keep_half_m<MT, H, HH, 8>(z, x + (size_t)own * (size_t)HalfM<H, MT>::WORDS, b, w, act_scale(am), ss2);
}

template <int MT, int P, class W>
__global__ void __launch_bounds__(256) k_uni_d_recv_sum(
    const float* part, const float* xs, float* d_sum_out,
    V* rx_peer, V* rx_third, V* tx_ss,
    V* rx_stop_ht, V* tx_stop_ht, V* rx_stop_3, V* tx_stop_3,
    u32* ledger, u32 read, u32 tag, int n_valid) {
    typedef Cols<HH, 8> C;
    constexpr u32 ROW = wire_words<W>(HH);
    __shared__ float red_[8];
    LdsReal* const red = (LdsReal*)red_;
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    if (b >= n_valid) {
        if (rx_peer) Post{rx_peer, rx_stop_ht, tx_stop_ht, ledger, read, tag, 2}.row(ROW, b);
        if (rx_third) Post{rx_third, rx_stop_3, tx_stop_3, ledger, read, tag, 3}.row(ROW, b);
        if (threadIdx.x == 0) {
            seal(Tx(tx_ss) + (size_t)b * kFlag, tag, 0.f, 0.f);
            drain();
        }
        return;
    }
    float y[C::NG][8];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = 0.f;
    const float sc_own = ((const float FORGE_AS4*)uni(xs))[b];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) load_parts<P>(uni_g(part) + (size_t)b * (size_t)HH + (size_t)(C::group(i, w) * 256 + lane * 8), (size_t)MT * (size_t)HH, sc_own, y[i]);
    if (rx_peer) {
        Post{rx_peer, rx_stop_ht, tx_stop_ht, ledger, read, tag, 2}.row(ROW, b);
        V* const row = rx_peer + (size_t)b * (size_t)ROW;
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
                const u32 col = (u32)(C::group(i, w) * 256 + lane * 8);
                if constexpr (sizeof(W) == 2) add_halves(fresh(row + col / 2), y[i]);
                else {
                    add_words(fresh(row + col), y[i], 0);
                    add_words(fresh(row + col + 4), y[i], 4);
                }
            }
    }
    if (rx_third) {
        Post{rx_third, rx_stop_3, tx_stop_3, ledger, read, tag, 3}.row(ROW, b);
        V* const row = rx_third + (size_t)b * (size_t)ROW;
#pragma unroll
        for (int i = 0; i < C::NG; ++i)
            if (C::on(i, w)) {
                const u32 col = (u32)(C::group(i, w) * 256 + lane * 8);
                if constexpr (sizeof(W) == 2) add_halves(fresh(row + col / 2), y[i]);
                else {
                    add_words(fresh(row + col), y[i], 0);
                    add_words(fresh(row + col + 4), y[i], 4);
                }
            }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            store8(uni_g(d_sum_out) + (size_t)b * (size_t)HH + (size_t)col, y[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(y[i][j], y[i][j], ss);
        }
    ss = team_sum<8>(ss, w, red);
    if (threadIdx.x == 0) {
        seal(Tx(tx_ss) + (size_t)b * kFlag, tag, ss, 0.f);
        drain();
    }
}

template <int MT>
__global__ void __launch_bounds__(256) k_uni_d_finish(
    float* res, const float* d_sum_in, const float* post, const float* pre, u32* x,
    V* rx_ss, V* rx_stop_ht, V* tx_stop_ht,
    u32* ledger, u32 read, u32 tag, int own, int n_valid) {
    typedef Cols<HH, 8> C;
    __shared__ float red_[17];
    LdsReal* const red = (LdsReal*)red_;
    const int b = (int)blockIdx.x;
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    if (b >= n_valid) {
        if (threadIdx.x == 0) (void)Wire{rx_ss, rx_stop_ht, tx_stop_ht, ledger, read}.sealed(rx_ss + (size_t)b * kFlag, tag, 1);
        lds_barrier();
        zero_half_m<MT, H, HH, 8>(x + (size_t)own * (size_t)HalfM<H, MT>::WORDS, b, w);
        return;
    }
    float y[C::NG][8], z[C::NG][8];
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = z[i][j] = 0.f;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            load8(uni_g(d_sum_in) + (size_t)b * (size_t)HH + (size_t)col, y[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(y[i][j], y[i][j], ss);
        }
    ss = team_sum<8>(ss, w, red);
    if (threadIdx.x == 0) {
        const float peer = __builtin_bit_cast(float, (u32)Wire{rx_ss, rx_stop_ht, tx_stop_ht, ledger, read}.sealed(rx_ss + (size_t)b * kFlag, tag, 1).y);
        red[16] = own ? peer + ss : ss + peer;
    }
    lds_barrier();
    const float n = rsqn(fmaf(red[16], 1.f / (float)H, 1e-8f));
    float ss2 = 0.f, am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i)
        if (C::on(i, w)) {
            const int col = C::group(i, w) * 256 + lane * 8;
            const Gptr<float> dst = uni_g(res) + (size_t)b * (size_t)HH + (size_t)col;
            float r[8], gp[8], gr[8];
            load8(uni_g(post) + (size_t)col, gp);
            load8(dst, r);
            load8(uni_g(pre) + (size_t)col, gr);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                r[j] += y[i][j] * gp[j] * n;
                ss2 = fmaf(r[j], r[j], ss2);
                z[i][j] = r[j] * gr[j];
                am = fmaxf(am, fabsf(z[i][j]));
            }
            store8(dst, r);
        }
    team_sum_max<8>(ss2, am, w, red);
    keep_half_m<MT, H, HH, 8>(z, x + (size_t)own * (size_t)HalfM<H, MT>::WORDS, b, w, act_scale(am), ss2);
}

__global__ void __launch_bounds__(256) k_uni_extract_last_half(
    const u32* x128_, u32* x16_, int src_row, int own) {
    typedef HalfM<H, kChunk> S128;
    typedef HalfM<H, B> S16;
    const Gptr<const u32> src = (Gptr<const u32>)x128_ + (size_t)own * (size_t)S128::WORDS;
    const Gptr<u32> dst = (Gptr<u32>)x16_ + (size_t)own * (size_t)S16::WORDS;
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    for (int c = tid; c < S16::ROW; c += (int)gridDim.x * 256) {
        const u32 v = src[(size_t)c * (size_t)kChunk + (size_t)src_row];
        dst[(size_t)c * (size_t)B] = v;
        for (int r = 1; r < B; ++r) dst[(size_t)c * (size_t)B + (size_t)r] = 0u;
    }
    if (tid < S16::GROUPS) {
        dst[(size_t)S16::SUMS + (size_t)tid * (size_t)B] = src[(size_t)S128::SUMS + (size_t)tid * (size_t)kChunk + (size_t)src_row];
        for (int r = 1; r < B; ++r) dst[(size_t)S16::SUMS + (size_t)tid * (size_t)B + (size_t)r] = 0u;
    }
    if (tid == 0) {
        dst[(size_t)S16::SCALE] = src[(size_t)S128::SCALE + (size_t)src_row];
        dst[(size_t)S16::SHARE] = src[(size_t)S128::SHARE + (size_t)src_row];
        for (int r = 1; r < B; ++r) {
            dst[(size_t)S16::SCALE + (size_t)r] = __builtin_bit_cast(u32, 5.9604645e-8f);
            dst[(size_t)S16::SHARE + (size_t)r] = 0u;
        }
    }
}

__global__ void __launch_bounds__(256) k_uni_capture_tap_half(const float* res_, float* taps_, int tap_idx, int active_rows) {
    const int b = (int)(blockIdx.x / 4u);
    const int tile = (int)(blockIdx.x % 4u);
    if (b >= active_rows) return;
    const int i = (tile * 256 + (int)threadIdx.x) * 4;
    if (i >= HH) return;
    const Gptr<const float> src = (Gptr<const float>)res_ + (size_t)b * (size_t)HH + (size_t)i;
    const Gptr<float> dst = (Gptr<float>)taps_ + ((size_t)b * (size_t)kNumTaps + (size_t)tap_idx) * (size_t)HH + (size_t)i;
    *(Gptr<f32x4>)dst = *(Gptr<const f32x4>)src;
}

__global__ void __launch_bounds__(256) k_uni_tap_gather_half(
    const float* src_taps_, const int* meta_, int n, float* dst_half_) {
    constexpr int kFeat4 = kNumTaps * HH / 4;
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n * kFeat4) return;
    const int b = i / kFeat4;
    const int e = i % kFeat4;
    const int r = ((Gptr<const int>)meta_)[320 + b];
    if (r < 0 || r >= B) return;
    const f32x4 v = ((Gptr<const f32x4>)src_taps_)[(size_t)r * (size_t)kFeat4 + (size_t)e];
#ifdef FORGE_LANES
    ((Gptr<f32x4>)dst_half_)[(size_t)b * (size_t)kFeat4 + (size_t)e] = v;
#else
    tp::st4((V*)((Gptr<f32x4>)dst_half_ + (size_t)b * (size_t)kFeat4 + (size_t)e), __builtin_bit_cast(v4, v));
#endif
}

__global__ void __launch_bounds__(32) k_uni_tap_signal(unsigned int* flag_, unsigned int seq) {
#ifdef FORGE_LANES
    if (threadIdx.x == 0) *flag_ = seq;
#else
    if (threadIdx.x == 0) {
        FENCE;
        tp::stv((V*)flag_, seq);
    }
#endif
}

__global__ void __launch_bounds__(32) k_uni_tap_wait(V* twin_flag_, unsigned int seq) {
#ifdef FORGE_LANES
    (void)twin_flag_;
    (void)seq;
#else
    if (threadIdx.x == 0) {
        const u64 start = tp::rtc();
        while (tp::ldv(twin_flag_) != seq && tp::rtc() - start < relay::kMaxTicks) __builtin_amdgcn_s_sleep(1);
    }
#endif
}

__global__ void __launch_bounds__(256) k_uni_tap_merge_push(
    const float* hub_taps_, const float* twin_half_host_, const int* meta_,
    int n, float* dst_feats_) {
    constexpr int kHalf4 = HH / 4;
    constexpr int kFull4 = H / 4;
    constexpr int kTotal4 = kNumTaps * kFull4;
    const int total = n * kTotal4;
    const int tid = (int)threadIdx.x;
    for (int i = (int)blockIdx.x * 256 + tid; i < total; i += (int)gridDim.x * 256) {
        const int b = i / kTotal4;
        const int rem = i % kTotal4;
        const int t = rem / kFull4;
        const int c = rem % kFull4;
        const int r = ((Gptr<const int>)meta_)[320 + b];
        if (r < 0 || r >= B) continue;
        f32x4 v;
        if (c < kHalf4) {
            v = ((Gptr<const f32x4>)hub_taps_)[((size_t)r * (size_t)kNumTaps + (size_t)t) * (size_t)kHalf4 + (size_t)c];
        } else {
#ifdef FORGE_LANES
            v = ((Gptr<const f32x4>)twin_half_host_)[((size_t)b * (size_t)kNumTaps + (size_t)t) * (size_t)kHalf4 + (size_t)(c - kHalf4)];
#else
            const v4 raw = tp::ld4((V*)((Gptr<const f32x4>)twin_half_host_ + ((size_t)b * (size_t)kNumTaps + (size_t)t) * (size_t)kHalf4 + (size_t)(c - kHalf4)));
            v = __builtin_bit_cast(f32x4, raw);
#endif
        }
#ifdef FORGE_LANES
        ((Gptr<f32x4>)dst_feats_)[(size_t)b * (size_t)kTotal4 + (size_t)rem] = v;
#else
        tp::st4((V*)((Gptr<f32x4>)dst_feats_ + (size_t)b * (size_t)kTotal4 + (size_t)rem), __builtin_bit_cast(v4, v));
#endif
    }
}

__global__ void __launch_bounds__(256) k_uni_head_argmax4(
    const float* oh_, int rows, int active_rows, int id_offset, int* out_ids_, float* out_vals_) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int b = (int)(blockIdx.x / 4u);
    const int ch = (int)(blockIdx.x % 4u);
    if (b >= active_rows) return;
    const int rows4 = rows / 4;
    const int chunk4 = (rows4 + 3) / 4;
    const int c0 = ch * chunk4;
    const int c1 = imin(rows4, c0 + chunk4);
    const Gptr<const f32x4> row = (Gptr<const f32x4>)oh_ + (size_t)b * (size_t)rows4;
    float bv = -3.4e38f;
    int bi = 0x7fffffff;
    for (int j = c0 + (int)threadIdx.x; j < c1; j += 256) {
        const f32x4 v = row[j];
        const int base = j * 4;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
        if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
        if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
    }
    const int lane = lane_id();
    const int w = (int)(threadIdx.x >> 5);
    auto argmax_step = [&](float ov, int oi) {
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    };
    argmax_step(xlanef<16>(bv), xlane<16>(bi));
    argmax_step(xlanef<8>(bv), xlane<8>(bi));
    argmax_step(xlanef<4>(bv), xlane<4>(bi));
    argmax_step(xlanef<2>(bv), xlane<2>(bi));
    argmax_step(xlanef<1>(bv), xlane<1>(bi));
    if (lane == 0) {
        sv[w] = bv;
        si[w] = bi;
    }
    lds_barrier();
    if (w == 0) {
        bv = lane < 8 ? sv[lane] : -3.4e38f;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
        argmax_step(xlanef<4>(bv), xlane<4>(bi));
        argmax_step(xlanef<2>(bv), xlane<2>(bi));
        argmax_step(xlanef<1>(bv), xlane<1>(bi));
        if (lane == 0) {
            ((Gptr<int>)out_ids_)[b * 4 + ch] = bi + id_offset;
            ((Gptr<float>)out_vals_)[b * 4 + ch] = 20.f * tanhf(bv * kSoftcapMul);
        }
    }
}

__global__ void __launch_bounds__(32) k_uni_head_gmax(const float* oh_, float* gm_, int rows, int hwg) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = lane_id();
    const Gptr<const float> oh = (Gptr<const float>)oh_ + (size_t)b * (size_t)rows;
    float m = -3.4e38f;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r < rows) m = fmaxf(m, oh[r]);
    }
    m = wmax32(m);
    if (ln == 0) ((Gptr<float>)gm_)[(size_t)b * 512u + (size_t)wg] = m;
}

__global__ void __launch_bounds__(256) k_uni_head_thr(const float* gm_, float* thr_, int* cnt_, int hwg, int want_k) {
    __shared__ float v[512];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const Gptr<const float> gm = (Gptr<const float>)gm_;
    for (int i = tid; i < 512; i += 256) v[i] = i < hwg ? gm[(size_t)b * 512u + (size_t)i] : -3.4e38f;
    lds_barrier();
    const int target_rank = (hwg < want_k ? hwg : want_k) - 1;
    for (int i = tid; i < hwg; i += 256) {
        int rank = 0;
        const float me = v[i];
        for (int j = 0; j < hwg; ++j) rank += (v[j] > me || (v[j] == me && j < i)) ? 1 : 0;
        if (rank == target_rank) ((Gptr<float>)thr_)[b] = me;
    }
    if (tid == 0) ((Gptr<int>)cnt_)[b] = 0;
}

__global__ void __launch_bounds__(32) k_uni_head_cand(
    const float* oh_, const float* thr_, int* cnt_, int* ids_, float* vals_, int rows, int hwg, int id_offset) {
    const int b = (int)(blockIdx.x / (u32)hwg);
    const int wg = (int)(blockIdx.x % (u32)hwg);
    const int ln = lane_id();
    const float th = ((Gptr<const float>)thr_)[b];
    const Gptr<const float> oh = (Gptr<const float>)oh_ + (size_t)b * (size_t)rows;
    const Gptr<int> ids = (Gptr<int>)ids_;
    const Gptr<float> vals = (Gptr<float>)vals_;
    for (int k = 0; k < 16; ++k) {
        const int r = wg * 512 + k * 32 + ln;
        if (r >= rows) break;
        const float raw_v = oh[r];
        if (raw_v >= th) {
            const int n = atomicAdd(&cnt_[b], 1);
            if (n < 1024) {
                ids[(size_t)b * 1024u + (size_t)n] = r + id_offset;
                vals[(size_t)b * 1024u + (size_t)n] = 20.f * tanhf(raw_v * kSoftcapMul);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_uni_logits_out_shard(const float* raw, float* to, int rows) {
    const int i = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    if (i >= B * rows) return;
    const Gptr<const f32x4> r = (Gptr<const f32x4>)raw;
    const Gptr<f32x4> t = (Gptr<f32x4>)to;
    const f32x4 rv = r[i >> 2];
    f32x4 y;
#pragma unroll
    for (int k = 0; k < 4; ++k) y[k] = 20.f * tanhf(rv[k] * kSoftcapMul);
    t[i >> 2] = y;
}

template <int ROWS, int COLS, int HALF_IDX, bool NORM>
FORGE_FI void half_dot_store_b16(const uint4* W_, const SO* so_, const u32* x_, float* out_, int rb) {
    typedef HalfM<COLS, B> S;
    constexpr int G = COLS / 256, HG = G / 2;
    constexpr size_t STRIDE = (size_t)ROWS;
    static_assert(ROWS % 32 == 0 && G % 2 == 0);
    const int lane = lane_id();
    const u32 at16 = (u32)lane * 16u;
    const u32 FORGE_AS4* const base = (const u32 FORGE_AS4*)x_;
    const u32 FORGE_AS4* const X = base + HALF_IDX * S::WORDS;
    const float FORGE_AS4* const GS = (const float FORGE_AS4*)(X + S::SUMS);
    float y[B];
    if constexpr (HALF_IDX == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) y[b] = 0.f;
    } else {
        const float FORGE_AS4* const sc0_p = (const float FORGE_AS4*)(base + S::SCALE);
        const float FORGE_AS4* const sc1_p = (const float FORGE_AS4*)(base + S::WORDS + S::SCALE);
        const Gptr<const float> prev = (Gptr<const float>)out_ + rb * 32 + lane;
#pragma unroll
        for (int b = 0; b < B; ++b) y[b] = prev[(size_t)b * (size_t)ROWS] * (sc0_p[b] / sc1_p[b]);
    }
    Gptr<const u32x4> w = (Gptr<const u32x4>)W_ + (size_t)(HALF_IDX * HG) * 8u * STRIDE + (size_t)(rb * 32);
    const Gptr<const u32> q = (Gptr<const u32>)so_ + ((size_t)rb * (size_t)G + (size_t)(HALF_IDX * HG)) * 32u;
    u32x4 v = *(Gptr<const u32x4>)((Gptr<const char>)w + at16);
#pragma nounroll
    for (int g = 0; g < HG; ++g) {
        int acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0;
#pragma nounroll
        for (int s = 0; s < 8; ++s) {
            u32 nib[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) nib[c] = (c & 1 ? v[c >> 1] >> 4 : v[c >> 1]) & 0x0F0F0F0Fu;
            w += g + 1 < HG || s < 7 ? STRIDE : 0;
            v = *(Gptr<const u32x4>)((Gptr<const char>)w + at16);
            FORGE_PIN();
            const forge::split::u32x16 FORGE_AS4* const x = (const forge::split::u32x16 FORGE_AS4*)(X + (size_t)(g * 8 + s) * 8u * B);
            forge::split::u32x16 line[AHEAD_X];
#pragma unroll
            for (int c = 0; c < AHEAD_X; ++c) line[c] = x[c];
            FORGE_PIN();
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const u32 n = nib[c];
#pragma unroll
                for (int b = 0; b < B; ++b) acc[b] = dot4(n, line[c % AHEAD_X][b], acc[b]);
                if (c + AHEAD_X < 8) line[c % AHEAD_X] = x[c + AHEAD_X];
                FORGE_PIN();
            }
        }
        const u32 at4 = quarter(at16);
        const SO e = __builtin_bit_cast(SO, *(Gptr<const u32>)((Gptr<const char>)(q + g * 32) + at4));
        const float sc = (float)e.s, of = (float)e.o;
#pragma unroll
        for (int b = 0; b < B; ++b) y[b] += sc * ((float)acc[b] + of * GS[(size_t)g * B + b]);
    }
    const Gptr<float> out = (Gptr<float>)out_ + rb * 32 + lane;
    if constexpr (HALF_IDX == 1) {
        const float FORGE_AS4* const sc1_p = (const float FORGE_AS4*)(base + S::WORDS + S::SCALE);
        const float FORGE_AS4* const ss0_p = (const float FORGE_AS4*)(base + S::SHARE);
        const float FORGE_AS4* const ss1_p = (const float FORGE_AS4*)(base + S::WORDS + S::SHARE);
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float n = NORM ? rsqn(fmaf(ss0_p[b] + ss1_p[b], 1.f / (float)COLS, 1e-5f)) : 1.f;
            out[(size_t)b * (size_t)ROWS] = y[b] * (sc1_p[b] * n);
        }
    } else {
#pragma unroll
        for (int b = 0; b < B; ++b) out[(size_t)b * (size_t)ROWS] = y[b];
    }
}

template <int ROWS, int COLS>
__global__ void __launch_bounds__(256) k_uni_gemv_third_half0(const uint4* w, const SO* so, const u32* x, float* out) {
    const int rb = rfl((int)(blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (rb >= ROWS / 32) return;
    half_dot_store_b16<ROWS, COLS, 0, false>(w, so, x, out, rb);
}

template <int ROWS, int COLS, bool NORM>
__global__ void __launch_bounds__(256) k_uni_gemv_third_half1(const uint4* w, const SO* so, const u32* x, float* out) {
    const int rb = rfl((int)(blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (rb >= ROWS / 32) return;
    half_dot_store_b16<ROWS, COLS, 1, NORM>(w, so, x, out, rb);
}

template <int ROWS, int COLS, int P>
__global__ void __launch_bounds__(256) k_uni_gemv_local_d(const uint4* W_, const SO* so_, const u32* xd_, float* out_) {
    typedef HalfM<2 * COLS, B> S;
    constexpr int G = COLS / 256;
    constexpr size_t STRIDE = (size_t)ROWS;
    static_assert(ROWS % 32 == 0 && G % P == 0);
    const int j = rfl((int)(blockIdx.x * 8 + (threadIdx.x >> 5)));
    if (j >= ROWS / 32 * P) return;
    const int rb = j % (ROWS / 32);
    const int p = j / (ROWS / 32);
    const int lane = lane_id();
    const int lo = p * (G / P), hi = (p + 1) * (G / P);
    const u32 at16 = (u32)lane * 16u;
    const u32 FORGE_AS4* const X = (const u32 FORGE_AS4*)xd_;
    const float FORGE_AS4* const GS = (const float FORGE_AS4*)(X + S::SUMS);
    float y[B];
#pragma unroll
    for (int b = 0; b < B; ++b) y[b] = 0.f;
    Gptr<const u32x4> w = (Gptr<const u32x4>)W_ + (size_t)lo * 8u * STRIDE + (size_t)(rb * 32);
    const Gptr<const u32> q = (Gptr<const u32>)so_ + (size_t)rb * (size_t)G * 32u;
    u32x4 v = *(Gptr<const u32x4>)((Gptr<const char>)w + at16);
#pragma nounroll
    for (int g = lo; g < hi; ++g) {
        int acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0;
#pragma nounroll
        for (int s = 0; s < 8; ++s) {
            u32 nib[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) nib[c] = (c & 1 ? v[c >> 1] >> 4 : v[c >> 1]) & 0x0F0F0F0Fu;
            w += g + 1 < hi || s < 7 ? STRIDE : 0;
            v = *(Gptr<const u32x4>)((Gptr<const char>)w + at16);
            FORGE_PIN();
            const forge::split::u32x16 FORGE_AS4* const x = (const forge::split::u32x16 FORGE_AS4*)(X + (size_t)(g * 8 + s) * 8u * B);
            forge::split::u32x16 line[AHEAD_X];
#pragma unroll
            for (int c = 0; c < AHEAD_X; ++c) line[c] = x[c];
            FORGE_PIN();
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const u32 n = nib[c];
#pragma unroll
                for (int b = 0; b < B; ++b) acc[b] = dot4(n, line[c % AHEAD_X][b], acc[b]);
                if (c + AHEAD_X < 8) line[c % AHEAD_X] = x[c + AHEAD_X];
                FORGE_PIN();
            }
        }
        const u32 at4 = quarter(at16);
        const SO e = __builtin_bit_cast(SO, *(Gptr<const u32>)((Gptr<const char>)(q + g * 32) + at4));
        const float sc = (float)e.s, of = (float)e.o;
#pragma unroll
        for (int b = 0; b < B; ++b) y[b] += sc * ((float)acc[b] + of * GS[(size_t)g * B + b]);
    }
    const Gptr<float> out = (Gptr<float>)out_ + (size_t)p * B * (size_t)ROWS + rb * 32 + lane;
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t)b * (size_t)ROWS] = y[b];
}

template <int M, int C, int P, bool NORM>
__global__ void __launch_bounds__(256) k_uni_product_dual_b16(
    const uint4* w, const SO* so, u32* x, float* out_,
    V* tx_peer, V* tx_host, V* rx, V* rx_stop, V* tx_stop,
    u32* ledger, u32* ready, u32 want, u32 read, u32 tag, int own) {
    const int g = (int)blockIdx.x;
    if (g < TAKERS) {
        if (tx_peer) give_half_dual_m_body<C, B>(x, own, Tx(tx_peer), tx_host, tag, g);
        return;
    }
    if (g < 2 * TAKERS) {
        forge::split::take_half<C, NORM>(x, own, {rx, rx_stop, tx_stop, ledger, read}, ready, tag, g - TAKERS);
        return;
    }
    const int j = rfl((int)((g - 2 * TAKERS) * 8 + (int)(threadIdx.x >> 5)));
    const int rb = j % (M / 32);
    const int p = j / (M / 32);
    if (j >= M / 32 * P) return;
    float y[B];
    forge::split::halves_sum<M, C, P>(y, w, so, x, ready, want, own, rb, p);
    const Gptr<float> out = (Gptr<float>)out_ + (size_t)p * B * (size_t)M + rb * 32 + lane_id();
#pragma unroll
    for (int b = 0; b < B; ++b) out[(size_t)b * (size_t)M] = y[b];
}

}
