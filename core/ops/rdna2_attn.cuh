#pragma once
#include "rdna2_norms.cuh"

namespace forge::ops {

constexpr int kPage = 64, kQuads = kPage / 4;
constexpr float kBlind = -1.0e30f, kTopWeight = 6.98868469f, kReach = 64.f;
constexpr u32 kOwnPage = 0x80000000u, kNoSlot = ~0u;

enum class Keys : int { I8, I4, I4Fast };
enum class Feed : int { Scalar, Row16, Lane8 };
enum class Pairing : int { Halves, Neighbours };

struct PageRef {
    u32 page;
    int base;
    u32 rows, fill;
};
static_assert(sizeof(PageRef) == 16);
constexpr u32 block_ref(u32 page, u32 quad, u32 seen) { return (page * kQuads + quad) << 4 | seen; }

template <int QH_, int KVH_, int HD_, int WV_ = 8, Keys KEYS_ = Keys::I8, Feed FEED_ = Feed::Scalar, bool ONE_LIST_ = false, int SUMS_ = 1> struct AttnShape {
    static constexpr int SUMS = SUMS_;
    static constexpr bool ONE_LIST = ONE_LIST_;
    static constexpr int QH = QH_, KVH = KVH_, HD = HD_, WV = WV_;
    static constexpr Keys KEYS = KEYS_;
    static constexpr Feed FEED = FEED_;
    static constexpr int HK = QH / KVH, SLICES = HK > 32 ? HK / 32 : 1, HL = HK / SLICES, RT = 32 / HL;
    static constexpr int GL = FEED == Feed::Scalar ? 32 : FEED == Feed::Row16 ? 16 : 8, RL = GL > HL ? GL / HL : 1;
    static constexpr int SW = kPage / WV, QW = SW / 4, DW = HD / WV;
    static constexpr int KD = KEYS == Keys::I8 ? HD / 4 : HD / 8, QD = KEYS == Keys::I4Fast ? HD / 8 : HD / 4;
    static constexpr int KS = SW * KD / 16 / GL, VS = DW / GL, KB = KS > 1 ? 2 : 1, VB = VS > 1 ? 2 : 1;
    static_assert(QH % KVH == 0 && HK % SLICES == 0 && 32 % HL == 0 && kPage % (4 * WV) == 0 && DW % 16 == 0);
    static_assert(FEED == Feed::Scalar || (KEYS == Keys::I8 && KS >= 1 && VS >= 1 && KS % KB == 0 && VS % VB == 0 && HL >= GL / RL));
    static constexpr int jobs(int rows, int runs) { return runs * (rows / RT) * KVH * SLICES; }
    static constexpr size_t key_words(int pages) { return (size_t) pages * KVH * kPage * KD; }
    static constexpr size_t value_words(int pages) { return (size_t) pages * KVH * kQuads * HD; }
    static constexpr size_t meta_words(int pages) { return (size_t) pages * KVH * kPage * 4; }
};
template <class S, int CAP_> struct Softcapped : S {
    static constexpr int CAP = CAP_;
    static_assert(CAP > 0);
};
template <class S> struct TwoLists : S {
    static constexpr bool TWO_LISTS = true;
};
template <class S> constexpr bool two_lists() { return requires { S::TWO_LISTS; }; }
template <class S> constexpr int soft_cap() {
    if constexpr (requires { S::CAP; }) return S::CAP;
    else return 0;
}
template <class S> FORGE_FI float capped(float bits) {
    constexpr float cap = (float) soft_cap<S>();
    return softcapn(bits, cap * kLog2e, 2.f / cap);
}
constexpr int attn_span(int pages, int most) {
    const int want = (pages + 1) / 2, runs = want < most ? want : most;
    return runs > 1 ? (pages + runs - 1) / runs : pages;
}
constexpr int attn_lds(int waves) { return (waves + kQuads) * 32; }

template <int I> struct At {
    static constexpr int v = I;
};
template <int N, int I = 0, class F> FORGE_FI void each(F&& f) {
    if constexpr (I < N) {
        f(At<I>{});
        each<N, I + 1>(f);
    }
}
template <class T> FORGE_FI T peek(const void* base, u32 bytes) {
    return *(Gptr<const T>) ((Gptr<const char>) base + (size_t) bytes);
}
template <class T> FORGE_FI void poke(void* base, u32 bytes, T v) { *(Gptr<T>) ((Gptr<char>) base + (size_t) bytes) = v; }

#ifndef FORGE_LANES
FORGE_FI void arrive(u32 s) { asm volatile("" :: "s"(s)); }
template <class T> FORGE_FI T* apart(T* p) {
    u64 v = (u64) p;
    asm("" : "+s"(v));
    return (T*) v;
}
FORGE_FI int dot4_first(u32 s, u32 v) {
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "s"(s), "v"(v));
    return r;
}
FORGE_FI int dot8_first(u32 s, u32 v) {
    int r;
    asm("v_dot8_i32_i4 %0, %1, %2, 0" : "=v"(r) : "s"(s), "v"(v));
    return r;
}
template <int GL, int L> FORGE_FI void dot4c_share(int& a, u32 k, u32 q) {
    if constexpr (GL == 16) asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(k), "v"(q), "n"(L));
    else asm("v_dot4c_i32_i8_dpp %0, %1, %2 dpp8:[%3,%3,%3,%3,%3,%3,%3,%3]" : "+v"(a) : "v"(k), "v"(q), "n"(L));
}
#endif
template <int GL, int L> FORGE_FI float spread(float v) {
    if constexpr (GL == 16) return share<L>(v);
    else return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(__builtin_bit_cast(u32, v), L * 0x249249));
}

struct Attn {
    const u32 *K, *V, *Q;
    const float *meta, *qf;
    const PageRef* refs;
    const u32 *blocks, *list, *anc;
    const int *lo, *hi;
    float* part;
    float2* zr;
    int span, ahead;
    float cut;
};

template <class S> FORGE_FI u32 slot_at(u32 page, int kv, int s) { return (page * S::KVH + kv) * kPage + s; }
FORGE_FI u32 meta_at(u32 slot, int what) { return slot / 8 * 32 + slot % 8 + what * 8; }
FORGE_FI void put4(u32* to, u32x4 t) {
    to[0] = t.x;
    to[1] = t.y;
    to[2] = t.z;
    to[3] = t.w;
}
typedef u32 u32x16 __attribute__((ext_vector_type(16), aligned(4)));
FORGE_FI u32x16 pull16(const u32 FORGE_AS4* p) { return *(const u32x16 FORGE_AS4*) p; }

template <class S> FORGE_FI u32 seen_bits(uint4 r, int b, int s0, int lo, int hi, u32 anc) {
    const int n = (int) (r.w & 255u);
    const bool own = (r.w & kOwnPage) != 0;
    int from = own ? 0 : lo - (int) r.y, to = own ? n : imin(n, hi - (int) r.y + 1);
    from = imin(imax(from - s0, 0), S::SW);
    to = imin(imax(to - s0, 0), S::SW);
    u32 m = ((1u << to) - 1u) & ~((1u << from) - 1u);
    if (own) m &= s0 < 32 ? anc >> s0 : 0u;
    return (r.z >> b) & 1u ? m : 0u;
}

template <class S, int B, bool GATHER>
FORGE_JOB void attn_job(const Attn& a, int job_, int w_, LdsReal* lds) {
    constexpr int SW = S::SW, DW = S::DW, HD = S::HD, GL = S::GL, KD = S::KD, WV = S::WV, PER = B / S::RT * S::KVH * S::SLICES, PC = KD / 16;
    constexpr bool SCALAR = S::FEED == Feed::Scalar;
    constexpr u32 ALL = (1u << SW) - 1u, TEAM = (u32) ((1ull << S::RT) - 1ull);
    static_assert(B % S::RT == 0 && B <= 32 && !(GATHER && SCALAR));
    LdsReal* top = lds;
    LdsWord* wt = (LdsWord*) (lds + WV * 32);
    const int job = rfl(job_), w = rfl(w_), lane = lane_id(), run = job / PER, in = job % PER, kv = in / S::SLICES % S::KVH, rg = in / (S::SLICES * S::KVH);
    const int b = rg * S::RT + lane / S::HL, qh = kv * S::HK + in % S::SLICES * 32 + lane % S::HL, li = S::ONE_LIST ? 0 : SCALAR ? rg : b / S::RL, gl = lane % GL, s0 = w * SW;
    const u32 *K = apart(uni(a.K)), *V = apart(uni(a.V)), *list = uni(a.list);
    const float* meta = apart(uni(a.meta));
    const int span = rfl(a.span), first = run * span;
    const float cut = a.cut;

    u32 q[S::QD];
    const u32 qo = (u32) (b * S::QH + qh) * S::QD * 4;
#pragma unroll
    for (int i = 0; i < S::QD; i += 4) put4(q + i, peek<u32x4>(uni(a.Q), qo + i * 4));
    const float cq = peek<float>(uni(a.qf), (u32) (b * S::QH + qh) * 4);
    int lo = 0, hi = 0;
    u32 anc = 0;
    if constexpr (!GATHER) {
        lo = peek<int>(uni(a.lo), b * 4);
        hi = peek<int>(uni(a.hi), b * 4);
        anc = peek<u32>(uni(a.anc), b * 4);
    }

    float acc[DW], z = 0.f, R = kBlind;
#pragma unroll
    for (int d = 0; d < DW; ++d) acc[d] = 0.f;

    const auto weigh = [&](const float (&l)[SW], const float (&iv)[SW]) __attribute__((always_inline)) {
        float M = l[0];
#pragma unroll
        for (int s = 1; s < SW; ++s) M = fmaxf(M, l[s]);
        top[w * 32 + lane] = M;
        lds_barrier();
        M = top[lane];
#pragma unroll
        for (int x = 1; x < WV; ++x) M = fmaxf(M, top[x * 32 + lane]);
        const float up = kTopWeight - fmaxf(M, -1.0e20f);
        float zc = 0.f;
        u32 e[S::QW];
#pragma unroll
        for (int s = 0; s < SW; ++s) {
            const float r = __builtin_rintf(exp2n(l[s] + up));
            e[s >> 2] = __builtin_amdgcn_cvt_pk_u8_f32(r, (u32) (s & 3), s & 3 ? e[s >> 2] : 0u);
            zc = s ? fmaf(r, iv[s], zc) : r * iv[s];
        }
#pragma unroll
        for (int t = 0; t < S::QW; ++t) wt[(w * S::QW + t) * 32 + lane] = e[t];
        const bool leap = M > R + kReach;
        if (ballot(leap)) {
            const float f = leap ? exp2n(R - M) : 1.f;
#pragma unroll
            for (int d = 0; d < DW; ++d) acc[d] *= f;
            z *= f;
            R = leap ? M : R;
        }
        const float mc = exp2n(M - R);
        z = fmaf(mc, zc, z);
        hold(__builtin_bit_cast(u32, z));
        lds_barrier();
        return mc;
    };
    const auto mask = [&](float (&l)[SW], float (&iv)[SW], u32 seen) __attribute__((always_inline)) {
#pragma unroll
        for (int s = 0; s < SW; ++s) {
            const bool on = (seen >> s) & 1u;
            l[s] = on ? l[s] : kBlind;
            iv[s] = on ? iv[s] : 0.f;
        }
    };

    const auto level = [&](float dot, float scale, float value) __attribute__((always_inline)) {
        if constexpr (soft_cap<S>() > 0) return capped<S>(dot * scale) + value;
        else return fmaf(dot, scale, value);
    };

    if constexpr (SCALAR) {
        constexpr int KP = SW * PC / 2, VP = DW / 2, LN = HD / (2 * WV);
        const u32 FORGE_AS4* L = (const u32 FORGE_AS4*) list;
        int which = li, span_ = span, first_ = first;
        if constexpr (two_lists<S>()) {
            which = rfl(rg * S::RT >= (int) L[3] ? 1 : 0);
            span_ = (int) L[4 + which];
            first_ = run * span_;
        }
        const u32 FORGE_AS4* ref = (const u32 FORGE_AS4*) apart(uni(a.refs) + (L[which] + first_));
        const int n = imin((int) (L[which + 1] - L[which]) - first_, span_), ahead = rfl(a.ahead);
        const int lo_top = rfl((int) wmax32((float) lo)), hi_low = rfl((int) -wmax32((float) -hi));
        bool did_pp = false;
        if constexpr (S::HD >= 256) {
            if (ahead == 1) {
                constexpr int NK = SW * PC;
                if (n > 0) {
                    for (int i = 0; i < S::QD; i += 4) hold(q[i]);
                    hold(__builtin_bit_cast(u32, cq));
                }
#pragma nounroll
                for (int e = 0; e < n; ++e) {
                    typedef u32 u32x4_s __attribute__((ext_vector_type(4), aligned(4)));
                    const u32x4_s r4 = *(const u32x4_s FORGE_AS4*) (ref + e * 4);
                    const u32 next_page = (e + 1 < n) ? ref[(e + 1) * 4] : 0u;
                    FORGE_PIN();
                    u32 warm = 0, more = 0;
                    if (e + 1 < n) {
                        const u32 i = (u32) (w * LN + lane % LN), ps = slot_at<S>(next_page, kv, 0);
                        const u32 ko = (ps * KD + i * (KD * kPage / (LN * WV))) * 4, vo = (ps / 4 * HD + i * 32) * 4;
                        warm = peek<u32>(lane < LN ? K : V, lane < LN ? ko : vo);
                        more = peek<u32>(meta, meta_at(ps + s0, 0) * 4);
                    }
                    const uint4 r = make_uint4(r4.x, r4.y, r4.z, r4.w);
                    const u32 rows = (r.z >> (rg * S::RT)) & TEAM;
                    if (rows == 0u) continue;
                    const u32 sa = slot_at<S>(r.x, kv, 0);
                    const u32 FORGE_AS4* k = (const u32 FORGE_AS4*) K + (size_t) (sa + s0) * KD;
                    const u32 FORGE_AS4* v = (const u32 FORGE_AS4*) V + (size_t) (sa / 4) * HD + w * DW;
                    const float FORGE_AS4* mt = (const float FORGE_AS4*) meta + meta_at(sa + s0, 0);
                    const auto value_at = [&](int c) __attribute__((always_inline)) { return v + c % kQuads * HD + c / kQuads * 16; };

                    u32x16 kr0 = pull16(k), kr1{};
                    FORGE_PIN();
                    int sum[SW], low[SW];
                    float ms[SW], ml[SW], iv[SW];
                    const auto k_chunk = [&](int c, const u32x16& cur, u32x16& nxt) __attribute__((always_inline)) {
                        {
                            const int j0 = c * 16, s = j0 / KD, p = j0 % KD;
                            const u32 x0 = cur[0];
                            if constexpr (S::KEYS == Keys::I8) sum[s] = p ? dot4(x0, q[p], sum[s]) : dot4_first(x0, q[0]);
                            else {
                                sum[s] = p ? dot8(x0, q[p], sum[s]) : dot8_first(x0, q[0]);
                                if constexpr (S::KEYS == Keys::I4) low[s] = p ? dot8(x0, q[KD + p], low[s]) : dot8_first(x0, q[KD]);
                            }
                        }
                        FORGE_PIN();
                        if (c + 1 < NK) {
                            nxt = pull16(k + (c + 1) * 16);
                        } else {
#pragma unroll
                            for (int i = 0; i < SW; ++i) {
                                ms[i] = mt[i];
                                ml[i] = mt[8 + i];
                                iv[i] = mt[16 + i];
                            }
                        }
                        FORGE_PIN();
#pragma unroll
                        for (int i = 1; i < 16; ++i) {
                            const int j = c * 16 + i, s = j / KD, p = j % KD;
                            const u32 x = cur[i];
                            if constexpr (S::KEYS == Keys::I8) sum[s] = p ? dot4(x, q[p], sum[s]) : dot4_first(x, q[0]);
                            else {
                                sum[s] = p ? dot8(x, q[p], sum[s]) : dot8_first(x, q[0]);
                                if constexpr (S::KEYS == Keys::I4) low[s] = p ? dot8(x, q[KD + p], low[s]) : dot8_first(x, q[KD]);
                            }
                        }
                        FORGE_PIN();
                    };
#pragma unroll
                    for (int m = 0; m < KP; ++m) {
                        k_chunk(m * 2, kr0, kr1);
                        k_chunk(m * 2 + 1, kr1, kr0);
                    }
                    float l[SW];
#pragma unroll
                    for (int s = 0; s < SW; ++s) l[s] = level((float) (S::KEYS == Keys::I4 ? (sum[s] << 4) + low[s] : sum[s]) * ms[s], cq, ml[s]);
                    FORGE_PIN();
                    u32x16 vr0 = pull16(value_at(0)), vr1{};
                    FORGE_PIN();
                    const bool whole = r.w == (u32) kPage && (int) r.y >= lo_top && (int) r.y + kPage - 1 <= hi_low && rows == TEAM;
                    if (!whole) mask(l, iv, seen_bits<S>(r, b, s0, lo, hi, anc));
                    const float mc = weigh(l, iv);
                    if (ballot(mc > cut)) {
                        u32 g0 = wt[lane], g1 = 0u;
                        int ih[16];
                        const auto v_chunk = [&](int c, const u32x16& cur, u32 gc, u32x16& nxt_v, u32& nxt_g) __attribute__((always_inline)) {
                            ih[0] = c % kQuads ? dot4(cur[0], gc, ih[0]) : dot4_first(cur[0], gc);
                            FORGE_PIN();
                            if (c + 1 < DW) {
                                nxt_v = pull16(value_at(c + 1));
                                nxt_g = wt[((c + 1) % kQuads) * 32 + lane];
                            }
                            FORGE_PIN();
#pragma unroll
                            for (int d = 1; d < 16; ++d) {
                                ih[d] = c % kQuads ? dot4(cur[d], gc, ih[d]) : dot4_first(cur[d], gc);
                            }
                            FORGE_PIN();
                            if (c % kQuads == kQuads - 1)
#pragma unroll
                                for (int d = 0; d < 16; ++d) acc[(c / kQuads) * 16 + d] = fmaf(mc, (float) ih[d], acc[(c / kQuads) * 16 + d]);
                        };
#pragma unroll
                        for (int m = 0; m < VP; ++m) {
                            v_chunk(m * 2, vr0, g0, vr1, g1);
                            v_chunk(m * 2 + 1, vr1, g1, vr0, g0);
                        }
                    }
                    hold(warm);
                    hold(more);
                }
                did_pp = true;
            }
        }
        if (!did_pp) {
#pragma nounroll
            for (int e = 0; e < n; ++e) {
                u32 warm = 0, more = 0;
                if (e + ahead < n) {
                    const u32 i = (u32) (w * LN + lane % LN), ps = slot_at<S>(ref[(e + ahead) * 4], kv, 0);
                    const u32 ko = (ps * KD + i * (KD * kPage / (LN * WV))) * 4, vo = (ps / 4 * HD + i * 32) * 4;
                    warm = peek<u32>(lane < LN ? K : V, lane < LN ? ko : vo);
                    more = peek<u32>(meta, meta_at(ps + s0, 0) * 4);
                }
                typedef u32 u32x4_s __attribute__((ext_vector_type(4), aligned(4)));
                const u32x4_s r4 = *(const u32x4_s FORGE_AS4*) (ref + e * 4);
                const uint4 r = make_uint4(r4.x, r4.y, r4.z, r4.w);
                const u32 rows = (r.z >> (rg * S::RT)) & TEAM;
                if (rows == 0u) continue;
                if constexpr (S::HD == 128 && S::KEYS == Keys::I8 && KP == 8 && VP == 8 && kQuads == 16) {
                    const u32 sa = slot_at<S>(r.x, kv, 0);
                    const u32 FORGE_AS4* k = (const u32 FORGE_AS4*) K + (size_t) (sa + s0) * KD;
                    constexpr int KB4 = KP / 2;
                    u32x16 ring[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) ring[i] = pull16(k + i * 16);
                    FORGE_PIN();
                    int sum[SW], share[S::SUMS];
                    float ms[SW], ml[SW], iv[SW];
#pragma unroll
                    for (int m = 0; m < KB4; ++m) {
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            const int j = m * 64 + i, s = j / KD, p = j % KD;
                            const u32 x = ring[i >> 4][i & 15];
                            int& to = share[p % S::SUMS];
                            to = p >= S::SUMS ? dot4(x, q[p], to) : dot4_first(x, q[p]);
                            if (p == KD - 1) {
                                sum[s] = share[0];
#pragma unroll
                                for (int c = 1; c < S::SUMS; ++c) sum[s] += share[c];
                            }
                        }
                        if (m + 1 == KB4) {
                            const float FORGE_AS4* mt = (const float FORGE_AS4*) meta + meta_at(slot_at<S>(r.x, kv, 0) + s0, 0);
#pragma unroll
                            for (int i = 0; i < SW; ++i) {
                                ms[i] = mt[i];
                                ml[i] = mt[8 + i];
                                iv[i] = mt[16 + i];
                            }
                            FORGE_PIN();
                        }
#pragma unroll
                        for (int i = 32; i < 64; ++i) {
                            const int j = m * 64 + i, s = j / KD, p = j % KD;
                            const u32 x = ring[i >> 4][i & 15];
                            int& to = share[p % S::SUMS];
                            to = p >= S::SUMS ? dot4(x, q[p], to) : dot4_first(x, q[p]);
                            if (p == KD - 1) {
                                sum[s] = share[0];
#pragma unroll
                                for (int c = 1; c < S::SUMS; ++c) sum[s] += share[c];
                            }
                        }
                        FORGE_PIN();
                        if (m + 1 < KB4) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) ring[i] = pull16(k + (m + 1) * 64 + i * 16);
                            FORGE_PIN();
                        }
                    }
                    float l[SW];
#pragma unroll
                    for (int s = 0; s < SW; ++s) l[s] = level((float) sum[s] * ms[s], cq, ml[s]);
                    FORGE_PIN();
                    const u32 FORGE_AS4* v = (const u32 FORGE_AS4*) V + (size_t) (slot_at<S>(r.x, kv, 0) / 4) * HD + w * DW;
                    const auto value_at = [&](int c) __attribute__((always_inline)) { return v + c % kQuads * HD + c / kQuads * 16; };
                    u32x16 v0 = pull16(value_at(0)), v1 = pull16(value_at(1));
                    FORGE_PIN();
                    const bool whole = r.w == (u32) kPage && (int) r.y >= lo_top && (int) r.y + kPage - 1 <= hi_low && rows == TEAM;
                    if (!whole) mask(l, iv, seen_bits<S>(r, b, s0, lo, hi, anc));
                    const float mc = weigh(l, iv);
                    if (ballot(mc > cut)) {
                        u32 g[4];
                        g[0] = wt[0 * 32 + lane];
                        g[1] = wt[1 * 32 + lane];
                        int ih[16];
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            const int c = i >> 4, d = i & 15;
                            const u32 x = (c ? v1 : v0)[d];
                            ih[d] = c ? dot4(x, g[c], ih[d]) : dot4_first(x, g[0]);
                        }
                        FORGE_PIN();
                        u32x16 vr[4];
                        const auto do4 = [&](int base) __attribute__((always_inline)) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) vr[i] = pull16(value_at(base + i));
                            FORGE_PIN();
#pragma unroll
                            for (int i = 0; i < 4; ++i) g[i] = wt[(base + i) % kQuads * 32 + lane];
                            FORGE_PIN();
#pragma unroll
                            for (int i = 0; i < 64; ++i) ih[i & 15] = dot4(vr[i >> 4][i & 15], g[i >> 4], ih[i & 15]);
                            FORGE_PIN();
                        };
                        do4(2);
                        do4(6);
                        do4(10);
#pragma unroll
                        for (int i = 0; i < 2; ++i) vr[i] = pull16(value_at(14 + i));
                        FORGE_PIN();
#pragma unroll
                        for (int i = 0; i < 2; ++i) g[i] = wt[(14 + i) % kQuads * 32 + lane];
                        FORGE_PIN();
#pragma unroll
                        for (int i = 0; i < 32; ++i) ih[i & 15] = dot4(vr[i >> 4][i & 15], g[i >> 4], ih[i & 15]);
#pragma unroll
                        for (int d = 0; d < 16; ++d) acc[d] = fmaf(mc, (float) ih[d], acc[d]);
                    }
                } else {
                    const u32 sa = slot_at<S>(r.x, kv, 0);
                    const u32 FORGE_AS4* k = (const u32 FORGE_AS4*) K + (size_t) (sa + s0) * KD;
                    const u32 FORGE_AS4* v = (const u32 FORGE_AS4*) V + (size_t) (sa / 4) * HD + w * DW;
                    const float FORGE_AS4* mt = (const float FORGE_AS4*) meta + meta_at(sa + s0, 0);
                    const auto value_at = [&](int c) __attribute__((always_inline)) { return v + c % kQuads * HD + c / kQuads * 16; };

                    u32x16 ring[2];
                    ring[0] = pull16(k);
                    ring[1] = pull16(k + 16);
                    FORGE_PIN();
                    int sum[SW], low[SW], share[S::SUMS];
                    float ms[SW], ml[SW], iv[SW];
#pragma unroll
                    for (int m = 0; m < KP; ++m) {
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            const int j = m * 32 + i, s = j / KD, p = j % KD;
                            const u32 x = ring[i >> 4][i & 15];
                            if constexpr (S::KEYS == Keys::I8) {
                                int& to = share[p % S::SUMS];
                                to = p >= S::SUMS ? dot4(x, q[p], to) : dot4_first(x, q[p]);
                                if (p == KD - 1) {
                                    sum[s] = share[0];
#pragma unroll
                                    for (int c = 1; c < S::SUMS; ++c) sum[s] += share[c];
                                }
                            }
                            else {
                                sum[s] = p ? dot8(x, q[p], sum[s]) : dot8_first(x, q[0]);
                                if constexpr (S::KEYS == Keys::I4) low[s] = p ? dot8(x, q[KD + p], low[s]) : dot8_first(x, q[KD]);
                            }
                        }
                        FORGE_PIN();
                        if (m + 1 < KP) {
                            ring[0] = pull16(k + (m + 1) * 32);
                            ring[1] = pull16(k + (m + 1) * 32 + 16);
                        } else {
#pragma unroll
                            for (int i = 0; i < SW; ++i) {
                                ms[i] = mt[i];
                                ml[i] = mt[8 + i];
                                iv[i] = mt[16 + i];
                            }
                        }
                        FORGE_PIN();
                    }
                    float l[SW];
#pragma unroll
                    for (int s = 0; s < SW; ++s) l[s] = level((float) (S::KEYS == Keys::I4 ? (sum[s] << 4) + low[s] : sum[s]) * ms[s], cq, ml[s]);
                    FORGE_PIN();
                    u32x16 vring[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) vring[i] = pull16(value_at(i));
                    FORGE_PIN();
                    const bool whole = r.w == (u32) kPage && (int) r.y >= lo_top && (int) r.y + kPage - 1 <= hi_low && rows == TEAM;
                    if (!whole) mask(l, iv, seen_bits<S>(r, b, s0, lo, hi, anc));
                    const float mc = weigh(l, iv);
                    if (ballot(mc > cut)) {
                        u32 g[2];
#pragma unroll
                        for (int i = 0; i < 2; ++i) g[i] = wt[i * 32 + lane];
                        int ih[16];
#pragma unroll
                        for (int m = 0; m < VP; ++m) {
#pragma unroll
                            for (int i = 0; i < 32; ++i) {
                                const int c = m * 2 + (i >> 4), d = i & 15;
                                const u32 x = vring[i >> 4][d];
                                ih[d] = c % kQuads ? dot4(x, g[i >> 4], ih[d]) : dot4_first(x, g[0]);
                            }
                            FORGE_PIN();
                            if (m + 1 < VP)
#pragma unroll
                                for (int i = 0; i < 2; ++i) {
                                    const int c = (m + 1) * 2 + i;
                                    vring[i] = pull16(value_at(c));
                                    g[i] = wt[c % kQuads * 32 + lane];
                                }
                            FORGE_PIN();
                            if (m % (kQuads / 2) == kQuads / 2 - 1)
#pragma unroll
                                for (int d = 0; d < 16; ++d) acc[m / (kQuads / 2) * 16 + d] = fmaf(mc, (float) ih[d], acc[m / (kQuads / 2) * 16 + d]);
                        }
                    }
                }
                hold(warm);
                hold(more);
            }
        }
    } else {
        const u32 l0 = peek<u32>(list, li * 4), l1 = peek<u32>(list, li * 4 + 4);
        const int mine = imin((int) (l1 - l0) - first, span), n = rfl((int) wmax32((float) mine));
        const void* from = GATHER ? (const void*) uni(a.blocks) : (const void*) uni(a.refs);
        const auto ref_of = [&](int e) __attribute__((always_inline)) {
            const bool ok = e < mine;
            const u32 at = ok ? l0 + first + e : 0u;
            uint4 r;
            if constexpr (GATHER) {
                const u32 o = at * kQuads * 4;
                r.x = peek<u32>(from, o + w * S::QW * 4);
                r.y = peek<u32>(from, o + (w * S::QW + S::QW - 1) * 4);
                r.z = peek<u32>(from, o + gl * 4);
                r.w = GL == 8 ? peek<u32>(from, o + (gl + 8) * 4) : 0u;
            } else {
                const u32x4 t = peek<u32x4>(from, at * 16);
                r = make_uint4(t.x, t.y, t.z, t.w);
            }
            return make_uint4(ok ? r.x : 0u, ok ? r.y : 0u, ok ? r.z : 0u, ok ? r.w : 0u);
        };
        const auto slot_of = [&](uint4 r, int s) __attribute__((always_inline)) {
            if constexpr (GATHER) {
                const u32 m = (s >> 2 ? r.y : r.x) >> 4;
                return slot_at<S>(m / kQuads, kv, (int) (m % kQuads) * 4 + (s & 3));
            } else return slot_at<S>(r.x, kv, s0 + s);
        };
        const auto quad_of = [&](uint4 r, int u) __attribute__((always_inline)) {
            if constexpr (GATHER) {
                const u32 m = (u >= GL ? r.w : r.z) >> 4;
                return (m / kQuads * S::KVH + kv) * kQuads + m % kQuads;
            } else return (r.x * S::KVH + kv) * kQuads + u;
        };
        const auto fill16 = [&](u32 (&to)[16], const u32* base, u32 o) __attribute__((always_inline)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) put4(to + 4 * i, peek<u32x4>(base, o + i * 16));
        };
        const auto load_k = [&](u32 (&to)[16], uint4 r, int step) __attribute__((always_inline)) {
            const int c = step * GL + gl;
            fill16(to, K, (slot_of(r, c / PC) * KD + c % PC * 16) * 4);
        };
        const auto load_v = [&](u32 (&to)[16], uint4 r, int step) __attribute__((always_inline)) {
            const int c = step * GL + gl;
            fill16(to, V, (quad_of(r, c % kQuads) * HD + w * DW + c / kQuads * 16) * 4);
        };
        float mt[3];
        const auto load_m = [&](uint4 r) __attribute__((always_inline)) {
            const u32 o = meta_at(slot_of(r, gl % SW), 0) * 4;
#pragma unroll
            for (int i = 0; i < 3; ++i) mt[i] = peek<float>(meta, o + i * 32);
        };

        uint4 cur = ref_of(0), nxt = ref_of(1);
        u32 kb[S::KB][16], vb[S::VB][16];
#pragma unroll
        for (int t = 0; t < S::KB; ++t) load_k(kb[t], cur, t);
        load_m(cur);
#pragma unroll
        for (int t = 0; t < S::VB; ++t) load_v(vb[t], cur, t);
#pragma nounroll
        for (int e = 0; e < n; ++e) {
            int sum[SW];
#pragma unroll
            for (int s = 0; s < SW; ++s) sum[s] = 0;
            each<S::KS>([&](auto t) __attribute__((always_inline)) {
                constexpr int T = decltype(t)::v, NT = T + S::KB;
                each<GL>([&](auto y) __attribute__((always_inline)) {
                    constexpr int Y = decltype(y)::v, C = T * GL + Y;
#pragma unroll
                    for (int j = 0; j < 16; ++j) dot4c_share<GL, Y>(sum[C / PC], kb[T % S::KB][j], q[C % PC * 16 + j]);
                });
                load_k(kb[T % S::KB], NT >= S::KS ? nxt : cur, NT % S::KS);
            });
            float l[SW], iv[SW];
            each<SW>([&](auto s) __attribute__((always_inline)) {
                constexpr int I = decltype(s)::v;
                if constexpr (soft_cap<S>() > 0) l[I] = capped<S>(spread<GL, I>(mt[0]) * ((float) sum[I] * cq)) + spread<GL, I>(mt[1]);
                else l[I] = spread<GL, I>(mt[0]) * ((float) sum[I] * cq) + spread<GL, I>(mt[1]);
                iv[I] = spread<GL, I>(mt[2]);
            });
            load_m(nxt);
            u32 seen;
            if constexpr (GATHER) seen = S::QW > 1 ? (cur.x & 15u) | (cur.y & 15u) << 4 : cur.x & 15u;
            else seen = seen_bits<S>(cur, b, s0, lo, hi, anc);
            if (ballot(seen != ALL)) mask(l, iv, seen);
            const float mc = weigh(l, iv);
            const bool go = ballot(mc > cut) != 0;
            int ih[16];
            each<S::VS>([&](auto t) __attribute__((always_inline)) {
                constexpr int T = decltype(t)::v, NT = T + S::VB, U0 = T * GL % kQuads, D = T * GL / kQuads;
                if constexpr (U0 == 0)
#pragma unroll
                    for (int d = 0; d < 16; ++d) ih[d] = 0;
                if (go)
                    each<GL>([&](auto y) __attribute__((always_inline)) {
                        constexpr int Y = decltype(y)::v;
                        const u32 g = wt[(U0 + Y) * 32 + lane];
#pragma unroll
                        for (int d = 0; d < 16; ++d) dot4c_share<GL, Y>(ih[d], vb[T % S::VB][d], g);
                    });
                load_v(vb[T % S::VB], NT >= S::VS ? nxt : cur, NT % S::VS);
                if constexpr (U0 + GL == kQuads)
#pragma unroll
                    for (int d = 0; d < 16; ++d) acc[D * 16 + d] = fmaf(mc, (float) ih[d], acc[D * 16 + d]);
            });
            cur = nxt;
            nxt = ref_of(e + 2);
        }
    }

    const u32 at = (u32) (run * B + b) * S::QH + qh;
    float* part = uni(a.part);
#pragma unroll
    for (int d = 0; d < DW; d += 4) poke<f32x4>(part, (at * HD + w * DW + d) * 4, f32x4{acc[d], acc[d + 1], acc[d + 2], acc[d + 3]});
    top[w * 32 + lane] = z;
    lds_barrier();
    float2* zr = uni(a.zr);
    if (w == 0) {
        z = top[lane];
#pragma unroll
        for (int x = 1; x < WV; ++x) z += top[x * 32 + lane];
        poke<f32x2>(zr, at * 8, f32x2{z, R});
    }
}

template <int HOP>
FORGE_FI void merge_runs(const float* part, const float2* totals, int row, int lane, int runs, bool prefetch, f32x4& acc, float& z) {
    const Gptr<const f32x2> t = (Gptr<const f32x2>) totals + row;
    const Gptr<const f32x4> v = (Gptr<const f32x4>) part + row * 32 + lane;
    float top = kBlind;
#pragma nounroll
    for (int r = lane; r < ((runs + 31) & ~31); r += 32) top = fmaxf(top, r < runs ? t[(size_t) r * HOP][1] : kBlind);
    top = wmax32(top);
    const auto add = [&](f32x2 now, f32x4 values) __attribute__((always_inline)) {
        const float f = exp2n(now[1] - top);
        z = fmaf(f, now[0], z);
        acc += f * values;
    };
    int r = 0;
    if (prefetch) {
#pragma nounroll
        for (; r + 4 <= runs; r += 4) {
            f32x2 ends[4];
            f32x4 values[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ends[i] = t[(size_t) (r + i) * HOP];
                values[i] = v[(size_t) (r + i) * HOP * 32];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) add(ends[i], values[i]);
        }
    }
#pragma nounroll
    for (; r < runs; ++r) add(t[(size_t) r * HOP], v[(size_t) r * HOP * 32]);
}

struct AttnFin {
    const float* part;
    const float2* zr;
    const float *gate, *gxs;
    float *xn, *GS, *out;
    u32* X;
    int runs, gate_rows, gate_at, gate_step;
};
constexpr int attn_fin_lds(int waves) { return waves; }

FORGE_FI float meet_runs(Gptr<const float> part, const float2* zr, u32 row, u32 hop, int runs, int hd, int d0, float (&y)[8]) {
    if (runs == 1) {
        load8(part + (size_t) row * hd + d0, y);
        return peek<f32x2>(zr, row * 8).x;
    }
    constexpr int AT = 4;
    f32x2 t[AT];
    const auto ends = [&](int j) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < AT; ++i) t[i] = peek<f32x2>(zr, (row + (u32) imin(j + i, runs - 1) * hop) * 8);
    };
    float top = kBlind, Z = 0.f;
#pragma nounroll
    for (int j = 0; j < runs; j += AT) {
        ends(j);
#pragma unroll
        for (int i = 0; i < AT; ++i) top = fmaxf(top, t[i].y);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = 0.f;
#pragma nounroll
    for (int j = 0; j < runs; j += AT) {
        float v[AT][8];
        ends(j);
#pragma unroll
        for (int i = 0; i < AT; ++i) load8(part + (size_t) (row + (u32) imin(j + i, runs - 1) * hop) * hd + d0, v[i]);
#pragma unroll
        for (int i = 0; i < AT; ++i) {
            const float f = j + i < runs ? exp2n(t[i].y - top) : 0.f;
            Z = fmaf(f, t[i].x, Z);
#pragma unroll
            for (int k = 0; k < 8; ++k) y[k] = fmaf(f, v[i][k], y[k]);
        }
    }
    return Z;
}

template <class S, int B, int WV, int GP, bool HALF = false>
FORGE_JOB void attn_fin_job(const AttnFin& a, int b_, int w_, LdsReal* red) {
    typedef Cols<S::QH * S::HD, WV> C;
    const int b = rfl(b_), w = rfl(w_), lane = lane_id(), runs = rfl(a.runs);
    const Gptr<const float> part = uni_g(a.part), gate = uni_g(a.gate);
    const float2* zr = uni(a.zr);
    const Gptr<float> out = uni_g(a.out), xn = uni_g(a.xn), GS = uni_g(a.GS);
    const Gptr<u32> X = uni_g(a.X);
    float y[C::NG][8], am = 0.f;
#pragma unroll
    for (int i = 0; i < C::NG; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) y[i][k] = 0.f;
        if (C::on(i, w)) {
            const int c0 = C::group(i, w) * 256 + lane * 8, h = c0 / S::HD, d0 = c0 % S::HD;
            const float Z = meet_runs(part, zr, (u32) b * S::QH + h, (u32) B * S::QH, runs, S::HD, d0, y[i]);
            const float n = rcpn(fmaxf(Z, 1.0e-30f));
#pragma unroll
            for (int k = 0; k < 8; ++k) y[i][k] *= n;
            if constexpr (GP > 0) {
                float g[8];
                const int rows = rfl(a.gate_rows);
                load_parts<GP>(gate + (size_t) b * rows + rfl(a.gate_at) + h * rfl(a.gate_step) + d0, (size_t) B * rows, ((const float FORGE_AS4*) uni(a.gxs))[b], g);
#pragma unroll
                for (int k = 0; k < 8; ++k) y[i][k] *= sigmn(g[k]);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) am = fmaxf(am, fabsf(y[i][k]));
            if (out) store8(out + (size_t) b * (S::QH * S::HD) + c0, y[i]);
        }
    }
    if (X) {
        const float sc = input_scale<HALF>(team_max<WV>(am, w, red));
        quant_cols<S::QH * S::HD, B, WV>(y, rcpn(sc), X, GS, b, w);
        if (w == 0 && lane == 0) xn[b] = sc;
    }
}

struct AttnPrep {
    const float *raw, *xs, *gq, *gk;
    const u64* inc;
    const u32 *pos, *slot;
    u32 *Q, *K, *V;
    float *qf, *meta;
    int rows, q_at, q_step, k_at, k_step, v_at, v_step;
    float eps, score;
};
template <class S> constexpr int attn_prep_jobs(int rows) { return rows * (S::QH + 2 * S::KVH); }

template <class S, int B, int P, int RD, Pairing PAIR = Pairing::Halves, int AXES = 1, bool NORM = true, Gain GAIN = Gain::Weight>
FORGE_JOB void attn_prep_job(const AttnPrep& a, int v_) {
    constexpr int N = S::HD / 32, NQ = B * S::QH, HALF = RD / 64;
    static_assert(S::HD % 32 == 0 && RD <= S::HD && RD % 64 == 0);
    const int v = rfl(v_), lane = lane_id(), kind = v < NQ ? 0 : 1 + (v - NQ) % 2, i = v < NQ ? v : (v - NQ) / 2;
    const int b = kind ? i / S::KVH : i / S::QH, h = kind ? i % S::KVH : i % S::QH;
    const int at = kind == 0 ? rfl(a.q_at) + h * rfl(a.q_step) : kind == 1 ? rfl(a.k_at) + h * rfl(a.k_step) : rfl(a.v_at) + h * rfl(a.v_step);
    const int rows = rfl(a.rows);
    const Gptr<const float> raw = uni_g(a.raw), gq = uni_g(a.gq), gk = uni_g(a.gk);
    const float f = ((const float FORGE_AS4*) uni(a.xs))[b];
    float x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        x[j] = 0.f;
#pragma unroll
        for (int p = 0; p < P; ++p) x[j] += raw[(size_t) (p * B + b) * rows + at + j * 32 + lane];
        x[j] *= f;
    }
    if (kind < 2) {
        if constexpr (NORM) {
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < N; ++j) ss = fmaf(x[j], x[j], ss);
            const float n = rsqn(fmaf(wsum32(ss), 1.f / (float) S::HD, a.eps));
            const Gptr<const float> g = kind ? gk : gq;
            if (g) {
                float gw[N];
#pragma unroll
                for (int j = 0; j < N; ++j) gw[j] = g[j * 32 + lane];
#pragma unroll
                for (int j = 0; j < N; ++j) x[j] *= gained<GAIN>(n, gw[j]);
            } else {
#pragma unroll
                for (int j = 0; j < N; ++j) x[j] *= n;
            }
        }
        if constexpr (RD > 0) {
            const Gptr<const u32> pos = uni_g(a.pos);
            const Gptr<const u64> inc = uni_g(a.inc);
            const auto turn = [&](int pair) __attribute__((always_inline)) { return rope_turn(pos[b * AXES + pair % AXES], inc[pair]); };
            if constexpr (PAIR == Pairing::Halves) {
#pragma unroll
                for (int j = 0; j < HALF; ++j) rope_pair(x[j], x[j + HALF], turn(j * 32 + lane));
            } else {
#pragma unroll
                for (int j = 0; j < RD / 32; ++j) {
                    const Turn t = turn((j * 32 + lane) >> 1);
                    const float y = xlanef<1>(x[j]);
                    x[j] = fmaf(x[j], t.c, lane & 1 ? y * t.s : -(y * t.s));
                }
            }
        }
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j) m = fmaxf(m, fabsf(x[j]));
    m = fmaxf(wmax32(m), 1.0e-20f);
    const auto nibbles = [&](void* to, u32 o, float k, int plane) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int c = (int) __builtin_rintf(x[j] * k), hi = (c + 8) >> 4, n = plane == 0 ? c : plane == 1 ? hi : c - 16 * hi, y = xlane<1>(n);
            if (!(lane & 1)) poke<uint8_t>(to, o + j * 16 + (lane >> 1), (uint8_t) ((n & 15) | (y & 15) << 4));
        }
    };
    const auto bytes = [&](void* to, u32 o, u32 hop, float k) __attribute__((always_inline)) {
        if (hop == 1u) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const u32 q0 = (u32) (int) __builtin_rintf(x[j] * k) & 255u;
                const u32 p16 = q0 | ((u32) xlane<1>((int) q0) << 8);
                const u32 p32 = p16 | ((u32) xlane<2>((int) p16) << 16);
                if ((lane & 3) == 0) poke<u32>(to, o + (u32) (j * 32 + lane), p32);
            }
        } else {
#pragma unroll
            for (int j = 0; j < N; ++j) poke<uint8_t>(to, o + (u32) (j * 32 + lane) * hop, (uint8_t) (int) __builtin_rintf(x[j] * k));
        }
    };
    if (kind == 0) {
        u32* Q = uni(a.Q);
        const Gptr<float> qf = uni_g(a.qf);
        const u32 o = (u32) i * S::QD * 4;
        constexpr float TOP = S::KEYS == Keys::I8 ? 127.f : S::KEYS == Keys::I4 ? 119.f : 7.f;
        const float k = TOP * rcpn(m);
        if constexpr (S::KEYS == Keys::I8) bytes(Q, o, 1, k);
        else if constexpr (S::KEYS == Keys::I4) {
            nibbles(Q, o, k, 1);
            nibbles(Q, o + S::HD / 2, k, 2);
        } else nibbles(Q, o, k, 0);
        if (lane == 0) qf[i] = m * (kLog2e / TOP) * a.score;
        return;
    }
    const u32 slot = ((const u32 FORGE_AS4*) uni(a.slot))[b];
    if (slot == kNoSlot) return;
    const u32 sa = slot_at<S>(slot / kPage, h, (int) (slot % kPage));
    const Gptr<float> meta = uni_g(a.meta);
    if (kind == 1) {
        u32* K = uni(a.K);
        constexpr float TOP = S::KEYS == Keys::I8 ? 127.f : 7.f;
        if constexpr (S::KEYS == Keys::I8) bytes(K, sa * S::HD, 1, TOP * rcpn(m));
        else nibbles(K, sa * (S::HD / 2), TOP * rcpn(m), 0);
        if (lane == 0) meta[meta_at(sa, 0)] = m * (1.f / TOP);
    } else {
        u32* V = uni(a.V);
        bytes(V, sa / 4 * S::HD * 4 + sa % 4, 4, 127.f * rcpn(m));
        if (lane == 0) {
            meta[meta_at(sa, 1)] = log2n(m);
            meta[meta_at(sa, 2)] = 127.f * rcpn(m);
        }
    }
}

struct KvMove {
    u32 *K, *V;
    float* meta;
    const uint2* moves;
};
template <class S> FORGE_JOB void kv_move_job(const KvMove& a, int j_) {
    const int j = rfl(j_), lane = lane_id(), kv = j % S::KVH;
    const Gptr<u32> K = uni_g(a.K), V = uni_g(a.V);
    const Gptr<float> meta = uni_g(a.meta);
    const u32 FORGE_AS4* mv = (const u32 FORGE_AS4*) uni(a.moves) + j / S::KVH * 2;
    const u32 from = slot_at<S>(mv[0] / kPage, kv, (int) (mv[0] % kPage)), to = slot_at<S>(mv[1] / kPage, kv, (int) (mv[1] % kPage));
    constexpr int KN = (S::KD + 31) / 32, VN = S::HD / 32;
    u32 k[KN], v[VN];
#pragma unroll
    for (int t = 0; t < KN; ++t) k[t] = K[(size_t) from * S::KD + (t * 32 + lane) % S::KD];
#pragma unroll
    for (int t = 0; t < VN; ++t) v[t] = V[(size_t) (from / 4) * S::HD + t * 32 + lane];
#pragma unroll
    for (int t = 0; t < KN; ++t) K[(size_t) to * S::KD + (t * 32 + lane) % S::KD] = k[t];
#pragma unroll
    for (int t = 0; t < VN; ++t) poke<uint8_t>(uni(a.V), ((to / 4) * S::HD + t * 32 + lane) * 4 + to % 4, (uint8_t) (v[t] >> (8 * (from % 4))));
    if (lane < 3) meta[meta_at(to, lane)] = meta[meta_at(from, lane)];
}

template <class S, int B>
__global__ void __launch_bounds__(S::WV * 32) k_attn_pairs(const u32* K, const u32* V, const u32* Q, const float* meta, const float* qf, const PageRef* refs,
                                                          const u32* list, const u32* anc, const int* lo, const int* hi, float* part, float2* zr, int span, int pairs) {
    static_assert(S::RT == 2 && S::ONE_LIST && S::jobs(B, 1) == B / 2);
    const u32 j = blockIdx.x, run = j / (u32) pairs, job = run * (B / 2) + j % (u32) pairs;
    __shared__ float lds[attn_lds(S::WV)];
    attn_job<S, B, false>({K, V, Q, meta, qf, refs, nullptr, list, anc, lo, hi, part, zr, span, 2, 0.f}, (int) job, (int) (threadIdx.x >> 5), (LdsReal*) lds);
}

template <class S, int B, bool GATHER>
__global__ void __launch_bounds__(S::WV * 32) k_attn(const u32* K, const u32* V, const u32* Q, const float* meta, const float* qf, const PageRef* refs, const u32* blocks,
                                                    const u32* list, const u32* anc, const int* lo, const int* hi, float* part, float2* zr, int span, int ahead, float cut) {
    const int tile = (int) blockIdx.y;
    if (tile) {
        const int runs = (int) gridDim.x / S::jobs(B, 1);
        Q += tile * (B * S::QH * S::QD);
        qf += tile * (B * S::QH);
        refs += tile * (runs * span + 1);
        list += tile * (2);
        anc += tile * (B);
        lo += tile * (B);
        hi += tile * (B);
        part += (size_t) tile * runs * (B * S::QH * S::HD);
        zr += (size_t) tile * runs * (B * S::QH);
    }
    __shared__ float lds[attn_lds(S::WV)];
    attn_job<S, B, GATHER>({K, V, Q, meta, qf, refs, blocks, list, anc, lo, hi, part, zr, span, ahead, cut}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) lds);
}
template <class S, int B, int WV, int GP>
__global__ void __launch_bounds__(WV * 32) k_attn_fin(const float* part, const float2* zr, const float* gate, const float* gxs, float* xn, float* GS, float* out, u32* X,
                                                     int runs, int gate_rows, int gate_at, int gate_step) {
    const int tile = (int) blockIdx.y;
    if (tile) {
        part += (size_t) tile * runs * (B * S::QH * S::HD);
        zr += (size_t) tile * runs * (B * S::QH);
        if (gate) gate += tile * (B * gate_rows);
        if (gxs) gxs += tile * (B);
        if (xn) xn += tile * (B);
        if (GS) GS += tile * (B * S::QH * S::HD / 256);
        if (out) out += tile * (B * S::QH * S::HD);
        if (X) X += tile * (B * S::QH * S::HD / 4);
    }
    __shared__ float red[attn_fin_lds(WV)];
    attn_fin_job<S, B, WV, GP>({part, zr, gate, gxs, xn, GS, out, X, runs, gate_rows, gate_at, gate_step}, (int) blockIdx.x, (int) (threadIdx.x >> 5), (LdsReal*) red);
}
template <class S, int B, int P, int RD, Pairing PAIR, int AXES, bool NORM>
__global__ void __launch_bounds__(256) k_attn_prep(const float* raw, const float* xs, const float* gq, const float* gk, const u64* inc, const u32* pos, const u32* slot,
                                                   u32* Q, u32* K, u32* V, float* qf, float* meta, int rows, int q_at, int q_step, int k_at, int k_step, int v_at, int v_step,
                                                   float eps, float score) {
    const int v = (int) (blockIdx.x * 8 + (threadIdx.x >> 5));
    if (v < attn_prep_jobs<S>(B))
        attn_prep_job<S, B, P, RD, PAIR, AXES, NORM>({raw, xs, gq, gk, inc, pos, slot, Q, K, V, qf, meta, rows, q_at, q_step, k_at, k_step, v_at, v_step, eps, score}, v);
}
template <class S, int B, int P, int RD, Pairing PAIR, int AXES>
__global__ void __launch_bounds__(256) k_attn_prep_plus(const float* raw, const float* xs, const float* gq, const float* gk, const u64* inc, const u32* pos, const u32* slot,
                                                        u32* Q, u32* K, u32* V, float* qf, float* meta, int rows, int q_at, int q_step, int k_at, int k_step, int v_at, int v_step,
                                                        float eps, float score) {
    const int v = (int) (blockIdx.x * 8 + (threadIdx.x >> 5));
    if (v < attn_prep_jobs<S>(B))
        attn_prep_job<S, B, P, RD, PAIR, AXES, true, Gain::OnePlus>({raw, xs, gq, gk, inc, pos, slot, Q, K, V, qf, meta, rows, q_at, q_step, k_at, k_step, v_at, v_step, eps, score}, v);
}
template <class S> __global__ void __launch_bounds__(32) k_kv_move(u32* K, u32* V, float* meta, const uint2* moves) { kv_move_job<S>({K, V, meta, moves}, (int) blockIdx.x); }

}
