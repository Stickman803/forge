#ifdef FORGE_LANES
#include "hip_glimmer_unified_3card.cuh"
#include "pack_file.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <io.h>
#include <string>
#include <vector>

namespace {

using namespace forge::ops;
using namespace forge::unified3;
using forge::u32;
using forge::u64;

[[noreturn]] void fail_msg(const char* what, int code = 2) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::fflush(stderr);
    std::_Exit(code);
}

struct HostMem {
    std::vector<std::vector<uint8_t>> kept;
    template <class T> T* get(size_t n) {
        kept.emplace_back(n * sizeof(T) + 4096u, 0u);
        return reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(kept.back().data()) + 255u) & ~uintptr_t(255u));
    }
    void put(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
};

struct PackReader : forge::PackFile<HostMem> {
    explicit PackReader(const std::string& p) : PackFile(p, fail_msg) {}
    Int4 mat(HostMem& m, size_t rows, size_t cols) {
        const uint4* w = load<uint4>(m, rows * cols / 32u);
        return {w, load<forge::SO>(m, rows * cols / 256u)};
    }
};

struct HostLayerU {
    Int4 a{}, o{}, f{}, d_hub{}, d_twin{};
    const float *pre = nullptr, *post_attn = nullptr, *ffn = nullptr, *post_ffn = nullptr;
    u32 *K = nullptr, *V = nullptr;
    float* meta = nullptr;
    u32 *cur_K = nullptr, *cur_V = nullptr;
    float* cur_meta = nullptr;
    bool local = true;
    int global_idx = -1;
};

static constexpr int kTestPoolPages = 8;
static constexpr int kTestRing = 256;

struct HostSideU {
    HostMem mem;
    forge::split::Launch run;
    std::vector<HostLayerU> layer;
    u32 *xa = nullptr, *xf = nullptr, *xo = nullptr, *xd = nullptr;
    float *raw = nullptr, *raw128 = nullptr, *oo = nullptr, *oo128 = nullptr;
    float *of = nullptr, *od_hub = nullptr, *od_twin = nullptr, *od_sum128 = nullptr;
    float *res = nullptr, *res128 = nullptr;
    u32* Q = nullptr;
    float* qf = nullptr;
    float* part_attn = nullptr;
    float2* zr_attn = nullptr;
    u64* inc = nullptr;
    int *d_row_pos = nullptr, *d_write_local = nullptr, *d_write_global = nullptr, *d_meta = nullptr, *d_layer_gidx = nullptr;
    u32* d_anc = nullptr;
    int *d_pos128 = nullptr, *d_wl128 = nullptr, *d_wg128 = nullptr;
    unsigned long long *d_ck_ptrs = nullptr, *d_cv_ptrs = nullptr, *d_cm_ptrs = nullptr;
    unsigned long long *d_pk_ptrs = nullptr, *d_pv_ptrs = nullptr, *d_pm_ptrs = nullptr;
    std::vector<u32*> d_pt;
    float *d_emb = nullptr, *d_emb128 = nullptr;
    V *rx_peer = nullptr, *tx_peer = nullptr, *tx_third = nullptr, *rx_third = nullptr;
    V *rx_from_hub = nullptr, *rx_from_twin = nullptr, *tx_to_hub = nullptr, *tx_to_twin = nullptr;
    u32 *ledger = nullptr, *ready = nullptr;
    u32 taken = 0;
    int role = 0, own = 0, f_rows = 0, p_d = 0;
    int max_coop_wgs_seen = 0;

    template <class... A> void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        run(blocks, threads, kernel, args...);
    }
    void coop_check(int blocks) {
        if (role == 2 && blocks > max_coop_wgs_seen) max_coop_wgs_seen = blocks;
        if (role == 2 && blocks > kRx6600MaxCoopWgs) fail_msg("RX 6600 coop WG cap exceeded", 4);
    }
};

void alloc_side_scratch(HostSideU& s, int layers) {
    HostMem& m = s.mem;
    const bool ht = s.role < 2;
    int gc = 0;
    for (int l = 0; l < layers; ++l) {
        HostLayerU& w = s.layer[(size_t)l];
        if (ht) {
            w.local = (l % 4) != 3;
            const int pages = w.local ? (kTestRing / kPage) : kTestPoolPages;
            if (!w.local) w.global_idx = gc++;
            w.K = m.get<u32>(KvShape1::key_words(pages));
            w.V = m.get<u32>(KvShape1::value_words(pages));
            w.meta = m.get<float>(KvShape1::meta_words(pages));
            w.cur_K = m.get<u32>((size_t)B * 32u);
            w.cur_V = m.get<u32>((size_t)(B / 4) * (size_t)HD);
            w.cur_meta = m.get<float>((size_t)B * 4u);
        }
    }
    s.xa = m.get<u32>(2u * (size_t)HalfM<H, kChunk>::WORDS);
    s.xf = m.get<u32>(2u * (size_t)HalfM<H, kChunk>::WORDS);
    s.xd = m.get<u32>(half_words(2 * s.f_rows, kChunk));
    s.of = m.get<float>((size_t)kChunk * (size_t)(2 * s.f_rows));
    s.od_hub = m.get<float>((size_t)std::max(kChunk, s.p_d * B) * (size_t)HH);
    s.od_twin = m.get<float>((size_t)std::max(kChunk, s.p_d * B) * (size_t)HH);
    s.od_sum128 = m.get<float>((size_t)kChunk * (size_t)HH);
    s.ledger = m.get<u32>(4);
    s.ready = m.get<u32>(64);
    if (ht) {
        s.xo = m.get<u32>(2u * (size_t)HalfM<2 * HALF_A, kChunk>::WORDS);
        s.raw = m.get<float>((size_t)PARTS_A * (size_t)B * (size_t)ROWS_A);
        s.raw128 = m.get<float>((size_t)kChunk * (size_t)ROWS_A);
        s.oo = m.get<float>((size_t)PARTS_O * (size_t)B * (size_t)HH);
        s.oo128 = m.get<float>((size_t)kChunk * (size_t)HH);
        s.res = m.get<float>((size_t)B * (size_t)HH);
        s.res128 = m.get<float>((size_t)kChunk * (size_t)HH);
        s.Q = m.get<u32>((size_t)kChunk * (size_t)QH * 32u);
        s.qf = m.get<float>((size_t)kChunk * (size_t)QH);
        s.part_attn = m.get<float>((size_t)kMaxSplits * (size_t)kChunk * (size_t)QH * (size_t)HD);
        s.zr_attn = m.get<float2>((size_t)kMaxSplits * (size_t)kChunk * (size_t)QH);
        s.d_meta = m.get<int>(384);
        s.d_row_pos = s.d_meta;
        s.d_anc = reinterpret_cast<u32*>(s.d_meta + 16);
        s.d_write_local = s.d_meta + 32;
        s.d_write_global = s.d_meta + 48;
        s.d_pos128 = m.get<int>((size_t)kChunk);
        s.d_wl128 = m.get<int>((size_t)kChunk);
        s.d_wg128 = m.get<int>((size_t)kChunk);
        s.d_emb = m.get<float>((size_t)B * (size_t)HH);
        s.d_emb128 = m.get<float>((size_t)kChunk * (size_t)HH);
        s.d_ck_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_cv_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_cm_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_pk_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_pv_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_pm_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_layer_gidx = m.get<int>((size_t)layers);
        for (int l = 0; l < layers; ++l) {
            s.d_ck_ptrs[l] = (unsigned long long)(uintptr_t)s.layer[(size_t)l].cur_K;
            s.d_cv_ptrs[l] = (unsigned long long)(uintptr_t)s.layer[(size_t)l].cur_V;
            s.d_cm_ptrs[l] = (unsigned long long)(uintptr_t)s.layer[(size_t)l].cur_meta;
            s.d_pk_ptrs[l] = (unsigned long long)(uintptr_t)s.layer[(size_t)l].K;
            s.d_pv_ptrs[l] = (unsigned long long)(uintptr_t)s.layer[(size_t)l].V;
            s.d_pm_ptrs[l] = (unsigned long long)(uintptr_t)s.layer[(size_t)l].meta;
            s.d_layer_gidx[l] = s.layer[(size_t)l].global_idx;
        }
        s.d_pt.resize((size_t)gc);
        for (int g = 0; g < gc; ++g) s.d_pt[(size_t)g] = m.get<u32>((size_t)kTestPoolPages);
        u64 inc[HD / 2];
        rope_table(inc, HD, 500000);
        s.inc = m.get<u64>(HD / 2);
        std::memcpy(s.inc, inc, sizeof(inc));
    }
}

void load_side_u(HostSideU& s, const std::string& path, int layers) {
    HostMem& m = s.mem;
    PackReader in(path);
    const bool ht = s.role < 2;
    s.layer.resize((size_t)layers);
    for (int l = 0; l < layers; ++l) {
        HostLayerU w{};
        if (ht) {
            w.a = in.mat(m, ROWS_A, H);
            w.o = in.mat(m, HH, 2 * HALF_A);
        }
        w.f = in.mat(m, 2 * s.f_rows, H);
        w.d_hub = in.mat(m, HH, s.f_rows);
        w.d_twin = in.mat(m, HH, s.f_rows);
        if (ht) {
            w.pre = in.load<float>(m, HH);
            w.post_attn = in.load<float>(m, HH);
            w.ffn = in.load<float>(m, HH);
            w.post_ffn = in.load<float>(m, HH);
        }
        s.layer[(size_t)l] = w;
    }
    alloc_side_scratch(s, layers);
}

struct FSliceRef {
    const Int4* mat;
    int f_total;
    int f_off;
    int f_len;
};

Int4 build_f_from_slices(HostMem& m, int f_dst, const std::vector<FSliceRef>& parts) {
    const int cols32 = H / 32;
    const int cols256 = H / 256;
    const int rows_dst = 2 * f_dst;
    uint4* codes = m.get<uint4>((size_t)cols32 * (size_t)rows_dst);
    forge::SO* scales = m.get<forge::SO>((size_t)(rows_dst / 32) * (size_t)cols256 * 32u);
    int dst_r = 0;
    for (const FSliceRef& p : parts) {
        for (int half = 0; half < 2; ++half) {
            const int src_row0 = half * p.f_total + p.f_off;
            const int dst_row0 = half * f_dst + dst_r;
            for (int c = 0; c < cols32; ++c) {
                std::memcpy(codes + (size_t)c * (size_t)rows_dst + (size_t)dst_row0,
                            p.mat->codes + (size_t)c * (size_t)(2 * p.f_total) + (size_t)src_row0,
                            (size_t)p.f_len * sizeof(uint4));
            }
            const int rb_src0 = src_row0 / 32;
            const int rb_dst0 = dst_row0 / 32;
            const int rb_len = p.f_len / 32;
            std::memcpy(scales + (size_t)rb_dst0 * (size_t)cols256 * 32u,
                        p.mat->scales + (size_t)rb_src0 * (size_t)cols256 * 32u,
                        (size_t)rb_len * (size_t)cols256 * 32u * sizeof(forge::SO));
        }
        dst_r += p.f_len;
    }
    if (dst_r != f_dst) fail_msg("F reslice row sum mismatch", 6);
    return {codes, scales};
}

Int4 build_d_from_slices(HostMem& m, int f_dst, const std::vector<FSliceRef>& parts) {
    const int g_dst = f_dst / 256;
    const int c32_dst = f_dst / 32;
    uint4* codes = m.get<uint4>((size_t)c32_dst * (size_t)HH);
    forge::SO* scales = m.get<forge::SO>((size_t)(HH / 32) * (size_t)g_dst * 32u);
    int dst_f = 0;
    for (const FSliceRef& p : parts) {
        const int src_c32 = p.f_off / 32;
        const int dst_c32 = dst_f / 32;
        const int len_c32 = p.f_len / 32;
        std::memcpy(codes + (size_t)dst_c32 * (size_t)HH,
                    p.mat->codes + (size_t)src_c32 * (size_t)HH,
                    (size_t)len_c32 * (size_t)HH * sizeof(uint4));
        const int src_g = p.f_off / 256;
        const int dst_g = dst_f / 256;
        const int len_g = p.f_len / 256;
        const int g_src_tot = p.f_total / 256;
        for (int rb = 0; rb < HH / 32; ++rb) {
            std::memcpy(scales + ((size_t)rb * (size_t)g_dst + (size_t)dst_g) * 32u,
                        p.mat->scales + ((size_t)rb * (size_t)g_src_tot + (size_t)src_g) * 32u,
                        (size_t)len_g * 32u * sizeof(forge::SO));
        }
        dst_f += p.f_len;
    }
    if (dst_f != f_dst) fail_msg("D reslice col sum mismatch", 6);
    return {codes, scales};
}

void reslice_cur_to_opt(const HostSideU& ch, const HostSideU& ct, const HostSideU& c3,
                        HostSideU& oh, HostSideU& ot, HostSideU& o3, int layers) {
    oh.role = 0; oh.own = 0; oh.f_rows = F_OPT_HUB; oh.p_d = P_D_OPT_HUB;
    ot.role = 1; ot.own = 1; ot.f_rows = F_OPT_TWIN; ot.p_d = P_D_OPT_TWIN;
    o3.role = 2; o3.own = 2; o3.f_rows = F_OPT_THIRD; o3.p_d = P_D_OPT_THIRD;
    oh.layer.resize((size_t)layers);
    ot.layer.resize((size_t)layers);
    o3.layer.resize((size_t)layers);
    for (int l = 0; l < layers; ++l) {
        const HostLayerU& lh = ch.layer[(size_t)l];
        const HostLayerU& lt = ct.layer[(size_t)l];
        const HostLayerU& l3 = c3.layer[(size_t)l];
        HostLayerU wh{}, wt{}, w3{};
        wh.a = lh.a; wh.o = lh.o; wh.pre = lh.pre; wh.post_attn = lh.post_attn; wh.ffn = lh.ffn; wh.post_ffn = lh.post_ffn;
        wt.a = lt.a; wt.o = lt.o; wt.pre = lt.pre; wt.post_attn = lt.post_attn; wt.ffn = lt.ffn; wt.post_ffn = lt.post_ffn;
        wh.f = build_f_from_slices(oh.mem, F_OPT_HUB, {{&lh.f, F_HUB, 0, 7168}});
        wh.d_hub = build_d_from_slices(oh.mem, F_OPT_HUB, {{&lh.d_hub, F_HUB, 0, 7168}});
        wh.d_twin = build_d_from_slices(oh.mem, F_OPT_HUB, {{&lh.d_twin, F_HUB, 0, 7168}});
        wt.f = build_f_from_slices(ot.mem, F_OPT_TWIN, {{&lh.f, F_HUB, 7168, 1024}, {&lt.f, F_TWIN, 0, 6144}});
        wt.d_hub = build_d_from_slices(ot.mem, F_OPT_TWIN, {{&lh.d_hub, F_HUB, 7168, 1024}, {&lt.d_hub, F_TWIN, 0, 6144}});
        wt.d_twin = build_d_from_slices(ot.mem, F_OPT_TWIN, {{&lh.d_twin, F_HUB, 7168, 1024}, {&lt.d_twin, F_TWIN, 0, 6144}});
        w3.f = build_f_from_slices(o3.mem, F_OPT_THIRD, {{&lt.f, F_TWIN, 6144, 1536}, {&l3.f, F_THIRD, 0, 4096}});
        w3.d_hub = build_d_from_slices(o3.mem, F_OPT_THIRD, {{&lt.d_hub, F_TWIN, 6144, 1536}, {&l3.d_hub, F_THIRD, 0, 4096}});
        w3.d_twin = build_d_from_slices(o3.mem, F_OPT_THIRD, {{&lt.d_twin, F_TWIN, 6144, 1536}, {&l3.d_twin, F_THIRD, 0, 4096}});
        oh.layer[(size_t)l] = wh;
        ot.layer[(size_t)l] = wt;
        o3.layer[(size_t)l] = w3;
    }
    alloc_side_scratch(oh, layers);
    alloc_side_scratch(ot, layers);
    alloc_side_scratch(o3, layers);
}

void reset_kv_u(HostSideU& h, HostSideU& t) {
    for (HostSideU* s : {&h, &t}) {
        for (auto& lw : s->layer) {
            const int pages = lw.local ? (kTestRing / kPage) : kTestPoolPages;
            std::memset(lw.K, 0, KvShape1::key_words(pages) * sizeof(u32));
            std::memset(lw.V, 0, KvShape1::value_words(pages) * sizeof(u32));
            std::memset(lw.meta, 0, KvShape1::meta_words(pages) * sizeof(float));
            std::memset(lw.cur_K, 0, (size_t)B * 32u * sizeof(u32));
            std::memset(lw.cur_V, 0, (size_t)(B / 4) * (size_t)HD * sizeof(u32));
            std::memset(lw.cur_meta, 0, (size_t)B * 4u * sizeof(float));
        }
    }
}

template <class W, class SC>
void run_b16_u(HostSideU& h, HostSideU& t, HostSideU& x3, int layers, u32& epoch,
               const u32* pt, int committed_len, int active_rows, const float* emb,
               const int* pos, const u32* anc, bool commit_direct, float* trace_out) {
    using WL = WireLayout<B>;
    for (HostSideU* s : {&h, &t}) {
        std::memset(s->d_emb, 0, (size_t)B * HH * sizeof(float));
        for (int r = 0; r < active_rows; ++r) {
            std::memcpy(s->d_emb + (size_t)r * HH, emb + (size_t)r * H + s->own * HH, (size_t)HH * sizeof(float));
        }
        for (int r = 0; r < B; ++r) {
            s->d_row_pos[r] = r < active_rows ? pos[r] : 0;
            s->d_anc[r] = r < active_rows ? anc[r] : 0u;
            if (commit_direct && r < active_rows) {
                s->d_write_local[r] = pos[r] % kTestRing;
                s->d_write_global[r] = (int)(pt[pos[r] / kPage] * (u32)kPage + (u32)(pos[r] % kPage));
            } else {
                s->d_write_local[r] = -1;
                s->d_write_global[r] = -1;
            }
        }
        for (u32* p : s->d_pt) std::memcpy(p, pt, (size_t)kTestPoolPages * sizeof(u32));
        std::memset(s->ready, 0, 64u * sizeof(u32));
        s->taken = 0;
        s->go(16, 256, k_uni_copy_res_half<B>, s->d_emb, s->res, B, HH, HH);
        s->go(B, 256, k_uni_open_half<B>, s->res, s->layer[0].pre, s->xa + (size_t)s->own * (size_t)HalfM<H, B>::WORDS, B);
    }
    for (int l = 0; l < layers; ++l) {
        const u32 tag = epoch + u32(l);
        for (HostSideU* s : {&h, &t}) s->go(TAKERS, 256, k_uni_give_half_dual<H, B>, s->xa, s->tx_peer + WL::AT_XA, (V*)nullptr, tag, s->own);
        for (HostSideU* s : {&h, &t}) {
            s->taken += TAKERS;
            s->go(2 * TAKERS + (ROWS_A / 32 * PARTS_A + 7) / 8, 256, k_uni_product_dual_b16<ROWS_A, H, PARTS_A, true>,
                  s->layer[l].a.codes, s->layer[l].a.scales, s->xa, s->raw,
                  (V*)nullptr, (V*)nullptr, s->rx_peer + WL::AT_XA, (V*)nullptr, (V*)nullptr,
                  s->ledger, s->ready, s->taken, epoch, tag, s->own);
            const HostLayerU& lw = s->layer[l];
            const int* wslot = lw.local ? s->d_write_local : s->d_write_global;
            const u32* ptp = lw.local ? nullptr : s->d_pt[lw.global_idx];
            if (lw.local) {
                s->go((active_rows * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<B, PARTS_A, true>,
                      s->raw, s->inc, s->d_row_pos, wslot, s->Q, s->qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, active_rows, 1);
                s->go(B, 512, k_uni_attend_i8<true, PARTS_A>,
                      s->Q, s->qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, s->raw, s->d_row_pos, s->d_anc, ptp,
                      s->xo + (size_t)s->own * (size_t)HalfM<2 * HALF_A, B>::WORDS, committed_len, kTestRing, kWinDefault, active_rows);
            } else {
                s->go((active_rows * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<B, PARTS_A, false>,
                      s->raw, s->inc, s->d_row_pos, wslot, s->Q, s->qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, active_rows, 1);
                s->go(B, 512, k_uni_attend_i8<false, PARTS_A>,
                      s->Q, s->qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, s->raw, s->d_row_pos, s->d_anc, ptp,
                      s->xo + (size_t)s->own * (size_t)HalfM<2 * HALF_A, B>::WORDS, committed_len, kTestRing, kWinDefault, active_rows);
            }
        }
        for (HostSideU* s : {&h, &t}) s->go(TAKERS, 256, k_uni_give_half_dual<2 * HALF_A, B>, s->xo, s->tx_peer + WL::AT_XO, (V*)nullptr, tag, s->own);
        for (HostSideU* s : {&h, &t}) {
            s->taken += TAKERS;
            s->go(2 * TAKERS + (HH / 32 * PARTS_O + 7) / 8, 256, k_uni_product_dual_b16<HH, 2 * HALF_A, PARTS_O, false>,
                  s->layer[l].o.codes, s->layer[l].o.scales, s->xo, s->oo,
                  (V*)nullptr, (V*)nullptr, s->rx_peer + WL::AT_XO, (V*)nullptr, (V*)nullptr,
                  s->ledger, s->ready, s->taken, epoch, tag, s->own);
        }
        for (HostSideU* s : {&h, &t}) s->go(B, 256, k_uni_resid_o<B, PARTS_O, forge::split::FIRST>, s->res, s->oo, s->layer[l].post_attn, s->layer[l].ffn, s->xf, s->tx_peer + WL::AT_S1, s->rx_peer + WL::AT_S1, (V*)nullptr, (V*)nullptr, s->ledger, epoch, tag, s->own, B);
        for (HostSideU* s : {&h, &t}) s->go(B, 256, k_uni_resid_o<B, PARTS_O, forge::split::SECOND>, s->res, s->oo, s->layer[l].post_attn, s->layer[l].ffn, s->xf, s->tx_peer + WL::AT_S1, s->rx_peer + WL::AT_S1, (V*)nullptr, (V*)nullptr, s->ledger, epoch, tag, s->own, B);

        for (HostSideU* s : {&h, &t}) s->go(TAKERS, 256, k_uni_give_half_dual<H, B>, s->xf, s->tx_peer + WL::AT_XF, s->tx_third + WL::AT3_XF, tag, s->own);
        h.taken += TAKERS;
        h.go(2 * TAKERS + (2 * SC::kF0 / 32 + 7) / 8, 256, k_uni_product_dual_b16<2 * SC::kF0, H, 1, true>, h.layer[l].f.codes, h.layer[l].f.scales, h.xf, h.of, (V*)nullptr, (V*)nullptr, h.rx_peer + WL::AT_XF, (V*)nullptr, (V*)nullptr, h.ledger, h.ready, h.taken, epoch, tag, h.own);
        t.taken += TAKERS;
        t.go(2 * TAKERS + (2 * SC::kF1 / 32 + 7) / 8, 256, k_uni_product_dual_b16<2 * SC::kF1, H, 1, true>, t.layer[l].f.codes, t.layer[l].f.scales, t.xf, t.of, (V*)nullptr, (V*)nullptr, t.rx_peer + WL::AT_XF, (V*)nullptr, (V*)nullptr, t.ledger, t.ready, t.taken, epoch, tag, t.own);
        x3.coop_check(TAKERS);
        x3.go(TAKERS, 256, k_uni_take_half_m<H, B>, x3.rx_from_hub + WL::AT3_XF, (V*)nullptr, (V*)nullptr, x3.ledger, x3.xf, epoch, tag, 0, 0);
        x3.go((2 * SC::kF2 / 32 + 7) / 8, 256, k_uni_gemv_third_half0<2 * SC::kF2, H>, x3.layer[l].f.codes, x3.layer[l].f.scales, x3.xf, x3.of);
        x3.coop_check(TAKERS);
        x3.go(TAKERS, 256, k_uni_take_half_m<H, B>, x3.rx_from_twin + WL::AT3_XF, (V*)nullptr, (V*)nullptr, x3.ledger, x3.xf, epoch, tag, 1, 0);
        x3.go((2 * SC::kF2 / 32 + 7) / 8, 256, k_uni_gemv_third_half1<2 * SC::kF2, H, true>, x3.layer[l].f.codes, x3.layer[l].f.scales, x3.xf, x3.of);

        h.go(B, 512, k_uni_swiglu<SC::kF0, B>, h.of, h.xd, B);
        t.go(B, 512, k_uni_swiglu<SC::kF1, B>, t.of, t.xd, B);
        x3.go(B, 512, k_uni_swiglu<SC::kF2, B>, x3.of, x3.xd, B);

        h.go((HH / 32 * SC::kPD0 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF0, SC::kPD0>, h.layer[l].d_twin.codes, h.layer[l].d_twin.scales, h.xd, h.od_twin);
        h.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD0, W>, h.od_twin, (const float*)(h.xd + HalfM<2 * SC::kF0, B>::SCALE), h.tx_peer + WL::AT_D_HT, tag, B);
        h.go((HH / 32 * SC::kPD0 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF0, SC::kPD0>, h.layer[l].d_hub.codes, h.layer[l].d_hub.scales, h.xd, h.od_hub);

        t.go((HH / 32 * SC::kPD1 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF1, SC::kPD1>, t.layer[l].d_hub.codes, t.layer[l].d_hub.scales, t.xd, t.od_hub);
        t.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD1, W>, t.od_hub, (const float*)(t.xd + HalfM<2 * SC::kF1, B>::SCALE), t.tx_peer + WL::AT_D_HT, tag, B);
        t.go((HH / 32 * SC::kPD1 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF1, SC::kPD1>, t.layer[l].d_twin.codes, t.layer[l].d_twin.scales, t.xd, t.od_twin);

        x3.go((HH / 32 * SC::kPD2 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF2, SC::kPD2>, x3.layer[l].d_hub.codes, x3.layer[l].d_hub.scales, x3.xd, x3.od_hub);
        x3.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD2, W>, x3.od_hub, (const float*)(x3.xd + HalfM<2 * SC::kF2, B>::SCALE), x3.tx_to_hub, tag, B);
        x3.go((HH / 32 * SC::kPD2 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF2, SC::kPD2>, x3.layer[l].d_twin.codes, x3.layer[l].d_twin.scales, x3.xd, x3.od_twin);
        x3.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD2, W>, x3.od_twin, (const float*)(x3.xd + HalfM<2 * SC::kF2, B>::SCALE), x3.tx_to_twin, tag, B);

        const float* np_h = l + 1 < layers ? h.layer[l + 1].pre : h.layer[0].pre;
        const float* np_t = l + 1 < layers ? t.layer[l + 1].pre : t.layer[0].pre;
        h.go(B, 256, k_uni_d_recv_sum<B, SC::kPD0, W>, h.od_hub, (const float*)(h.xd + HalfM<2 * SC::kF0, B>::SCALE), h.od_sum128, h.rx_peer + WL::AT_D_HT, h.rx_third, h.tx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, (V*)nullptr, (V*)nullptr, h.ledger, epoch, tag, B);
        t.go(B, 256, k_uni_d_recv_sum<B, SC::kPD1, W>, t.od_twin, (const float*)(t.xd + HalfM<2 * SC::kF1, B>::SCALE), t.od_sum128, t.rx_peer + WL::AT_D_HT, t.rx_third, t.tx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, (V*)nullptr, (V*)nullptr, t.ledger, epoch, tag, B);
        h.go(B, 256, k_uni_d_finish<B>, h.res, h.od_sum128, h.layer[l].post_ffn, np_h, h.xa, h.rx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, h.ledger, epoch, tag, h.own, B);
        t.go(B, 256, k_uni_d_finish<B>, t.res, t.od_sum128, t.layer[l].post_ffn, np_t, t.xa, t.rx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, t.ledger, epoch, tag, t.own, B);

        if (trace_out) {
            for (int r = 0; r < active_rows; ++r) {
                std::memcpy(trace_out + ((size_t)l * B + r) * H, h.res + (size_t)r * HH, (size_t)HH * sizeof(float));
                std::memcpy(trace_out + ((size_t)l * B + r) * H + HH, t.res + (size_t)r * HH, (size_t)HH * sizeof(float));
            }
        }
    }
    epoch += u32(layers + 2);
}

template <class W, class SC>
void run_b128_u(HostSideU& h, HostSideU& t, HostSideU& x3, int layers, u32& epoch,
                const u32* pt, int start_pos, int n_valid, const float* emb, float* trace_out) {
    using WL = WireLayout<kChunk>;
    for (HostSideU* s : {&h, &t}) {
        std::memset(s->d_emb128, 0, (size_t)kChunk * HH * sizeof(float));
        for (int r = 0; r < n_valid; ++r) {
            std::memcpy(s->d_emb128 + (size_t)r * HH, emb + (size_t)r * H + s->own * HH, (size_t)HH * sizeof(float));
        }
        for (int r = 0; r < kChunk; ++r) {
            const int p = start_pos + std::min(r, n_valid - 1);
            s->d_pos128[r] = p;
            s->d_wl128[r] = r < n_valid ? (p % kTestRing) : -1;
            s->d_wg128[r] = r < n_valid ? (int)(pt[p / kPage] * (u32)kPage + (u32)(p % kPage)) : -1;
        }
        for (u32* p : s->d_pt) std::memcpy(p, pt, (size_t)kTestPoolPages * sizeof(u32));
        s->go(64, 256, k_uni_copy_res_half<kChunk>, s->d_emb128, s->res128, kChunk, HH, HH);
        s->go(kChunk, 256, k_uni_open_half<kChunk>, s->res128, s->layer[0].pre, s->xa + (size_t)s->own * (size_t)HalfM<H, kChunk>::WORDS, n_valid);
    }
    const int p_hi_c = start_pos + n_valid - 1;
    const int p_lo_loc = std::max(0, start_pos - kWinDefault + 1);
    const int sp_loc = choose_flash_splits(true, p_hi_c / kPage - p_lo_loc / kPage + 1, kMaxSplits);
    const int sp_glb = choose_flash_splits(false, p_hi_c / kPage + 1, kMaxSplits);
    constexpr int ntiles = (kChunk / 8) * (QH / 16);
    for (int l = 0; l < layers; ++l) {
        const u32 tag = epoch + u32(l);
        for (HostSideU* s : {&h, &t}) s->go(TAKERS, 256, k_uni_give_half_dual<H, kChunk>, s->xa, s->tx_peer + WL::AT_XA, (V*)nullptr, tag, s->own);
        for (HostSideU* s : {&h, &t}) {
            const HostLayerU& lw = s->layer[l];
            s->go(uni_gemm_grid(ROWS_A, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>, lw.a.codes, lw.a.scales, s->xa, s->raw128, ROWS_A / 32, H / 32, s->own);
            s->go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, s->rx_peer + WL::AT_XA, (V*)nullptr, (V*)nullptr, s->ledger, s->xa, epoch, tag, 1 - s->own, 0);
            s->go(uni_gemm_grid(ROWS_A, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>, lw.a.codes, lw.a.scales, s->xa, s->raw128, ROWS_A / 32, H / 32, s->own);
            const int sp = lw.local ? sp_loc : sp_glb;
            const int* wslot = lw.local ? s->d_wl128 : s->d_wg128;
            const u32* ptp = lw.local ? nullptr : s->d_pt[lw.global_idx];
            if (lw.local) {
                s->go((n_valid * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<kChunk, 1, true>, s->raw128, s->inc, s->d_pos128, wslot, s->Q, s->qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, n_valid, 0);
                s->go(ntiles * sp, 512, k_uni_flash_i8<kChunk, 8, 16, true>, lw.K, lw.V, s->Q, lw.meta, s->qf, ptp, s->d_pos128, s->part_attn, s->zr_attn, n_valid, kTestRing, kWinDefault, kTestPoolPages, sp);
            } else {
                s->go((n_valid * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<kChunk, 1, false>, s->raw128, s->inc, s->d_pos128, wslot, s->Q, s->qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, n_valid, 0);
                s->go(ntiles * sp, 512, k_uni_flash_i8<kChunk, 8, 16, false>, lw.K, lw.V, s->Q, lw.meta, s->qf, ptp, s->d_pos128, s->part_attn, s->zr_attn, n_valid, kTestRing, kWinDefault, kTestPoolPages, sp);
            }
            s->go(kChunk, 512, k_uni_attn_fin_half<kChunk>, s->part_attn, s->zr_attn, s->raw128, s->xo, sp, n_valid, s->own);
        }
        for (HostSideU* s : {&h, &t}) s->go(TAKERS, 256, k_uni_give_half_dual<2 * HALF_A, kChunk>, s->xo, s->tx_peer + WL::AT_XO, (V*)nullptr, tag, s->own);
        for (HostSideU* s : {&h, &t}) {
            const HostLayerU& lw = s->layer[l];
            s->go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * HALF_A, 1, false>, lw.o.codes, lw.o.scales, s->xo, s->oo128, HH / 32, (2 * HALF_A) / 32, s->own);
            s->go(TAKERS, 256, k_uni_take_half_m<2 * HALF_A, kChunk>, s->rx_peer + WL::AT_XO, (V*)nullptr, (V*)nullptr, s->ledger, s->xo, epoch, tag, 1 - s->own, 0);
            s->go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * HALF_A, 2, false>, lw.o.codes, lw.o.scales, s->xo, s->oo128, HH / 32, (2 * HALF_A) / 32, s->own);
        }
        for (HostSideU* s : {&h, &t}) s->go(kChunk, 256, k_uni_resid_o<kChunk, 1, forge::split::FIRST>, s->res128, s->oo128, s->layer[l].post_attn, s->layer[l].ffn, s->xf, s->tx_peer + WL::AT_S1, s->rx_peer + WL::AT_S1, (V*)nullptr, (V*)nullptr, s->ledger, epoch, tag, s->own, n_valid);
        for (HostSideU* s : {&h, &t}) s->go(kChunk, 256, k_uni_resid_o<kChunk, 1, forge::split::SECOND>, s->res128, s->oo128, s->layer[l].post_attn, s->layer[l].ffn, s->xf, s->tx_peer + WL::AT_S1, s->rx_peer + WL::AT_S1, (V*)nullptr, (V*)nullptr, s->ledger, epoch, tag, s->own, n_valid);

        for (HostSideU* s : {&h, &t}) s->go(TAKERS, 256, k_uni_give_half_dual<H, kChunk>, s->xf, s->tx_peer + WL::AT_XF, s->tx_third + WL::AT3_XF, tag, s->own);
        h.go(uni_gemm_grid(2 * SC::kF0, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>, h.layer[l].f.codes, h.layer[l].f.scales, h.xf, h.of, (2 * SC::kF0) / 32, H / 32, h.own);
        h.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, h.rx_peer + WL::AT_XF, (V*)nullptr, (V*)nullptr, h.ledger, h.xf, epoch, tag, 1 - h.own, 0);
        h.go(uni_gemm_grid(2 * SC::kF0, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>, h.layer[l].f.codes, h.layer[l].f.scales, h.xf, h.of, (2 * SC::kF0) / 32, H / 32, h.own);

        t.go(uni_gemm_grid(2 * SC::kF1, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>, t.layer[l].f.codes, t.layer[l].f.scales, t.xf, t.of, (2 * SC::kF1) / 32, H / 32, t.own);
        t.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, t.rx_peer + WL::AT_XF, (V*)nullptr, (V*)nullptr, t.ledger, t.xf, epoch, tag, 1 - t.own, 0);
        t.go(uni_gemm_grid(2 * SC::kF1, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>, t.layer[l].f.codes, t.layer[l].f.scales, t.xf, t.of, (2 * SC::kF1) / 32, H / 32, t.own);

        x3.coop_check(TAKERS);
        x3.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, x3.rx_from_hub + WL::AT3_XF, (V*)nullptr, (V*)nullptr, x3.ledger, x3.xf, epoch, tag, 0, 0);
        x3.go(uni_gemm_grid(2 * SC::kF2, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>, x3.layer[l].f.codes, x3.layer[l].f.scales, x3.xf, x3.of, (2 * SC::kF2) / 32, H / 32, 0);
        x3.coop_check(TAKERS);
        x3.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, x3.rx_from_twin + WL::AT3_XF, (V*)nullptr, (V*)nullptr, x3.ledger, x3.xf, epoch, tag, 1, 0);
        x3.go(uni_gemm_grid(2 * SC::kF2, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>, x3.layer[l].f.codes, x3.layer[l].f.scales, x3.xf, x3.of, (2 * SC::kF2) / 32, H / 32, 0);

        h.go(kChunk, 512, k_uni_swiglu<SC::kF0, kChunk>, h.of, h.xd, n_valid);
        t.go(kChunk, 512, k_uni_swiglu<SC::kF1, kChunk>, t.of, t.xd, n_valid);
        x3.go(kChunk, 512, k_uni_swiglu<SC::kF2, kChunk>, x3.of, x3.xd, n_valid);

        h.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF0, 0, false>, h.layer[l].d_twin.codes, h.layer[l].d_twin.scales, h.xd, h.od_twin, HH / 32, SC::kF0 / 32, 0);
        h.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, h.od_twin, (const float*)(h.xd + HalfM<2 * SC::kF0, kChunk>::SCALE), h.tx_peer + WL::AT_D_HT, tag, n_valid);
        h.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF0, 0, false>, h.layer[l].d_hub.codes, h.layer[l].d_hub.scales, h.xd, h.od_hub, HH / 32, SC::kF0 / 32, 0);

        t.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF1, 0, false>, t.layer[l].d_hub.codes, t.layer[l].d_hub.scales, t.xd, t.od_hub, HH / 32, SC::kF1 / 32, 0);
        t.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, t.od_hub, (const float*)(t.xd + HalfM<2 * SC::kF1, kChunk>::SCALE), t.tx_peer + WL::AT_D_HT, tag, n_valid);
        t.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF1, 0, false>, t.layer[l].d_twin.codes, t.layer[l].d_twin.scales, t.xd, t.od_twin, HH / 32, SC::kF1 / 32, 0);

        x3.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF2, 0, false>, x3.layer[l].d_hub.codes, x3.layer[l].d_hub.scales, x3.xd, x3.od_hub, HH / 32, SC::kF2 / 32, 0);
        x3.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, x3.od_hub, (const float*)(x3.xd + HalfM<2 * SC::kF2, kChunk>::SCALE), x3.tx_to_hub, tag, n_valid);
        x3.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF2, 0, false>, x3.layer[l].d_twin.codes, x3.layer[l].d_twin.scales, x3.xd, x3.od_twin, HH / 32, SC::kF2 / 32, 0);
        x3.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, x3.od_twin, (const float*)(x3.xd + HalfM<2 * SC::kF2, kChunk>::SCALE), x3.tx_to_twin, tag, n_valid);

        const float* np_h = l + 1 < layers ? h.layer[l + 1].pre : h.layer[0].pre;
        const float* np_t = l + 1 < layers ? t.layer[l + 1].pre : t.layer[0].pre;
        h.go(kChunk, 256, k_uni_d_recv_sum<kChunk, 1, W>, h.od_hub, (const float*)(h.xd + HalfM<2 * SC::kF0, kChunk>::SCALE), h.od_sum128, h.rx_peer + WL::AT_D_HT, h.rx_third, h.tx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, (V*)nullptr, (V*)nullptr, h.ledger, epoch, tag, n_valid);
        t.go(kChunk, 256, k_uni_d_recv_sum<kChunk, 1, W>, t.od_twin, (const float*)(t.xd + HalfM<2 * SC::kF1, kChunk>::SCALE), t.od_sum128, t.rx_peer + WL::AT_D_HT, t.rx_third, t.tx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, (V*)nullptr, (V*)nullptr, t.ledger, epoch, tag, n_valid);
        h.go(kChunk, 256, k_uni_d_finish<kChunk>, h.res128, h.od_sum128, h.layer[l].post_ffn, np_h, h.xa, h.rx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, h.ledger, epoch, tag, h.own, n_valid);
        t.go(kChunk, 256, k_uni_d_finish<kChunk>, t.res128, t.od_sum128, t.layer[l].post_ffn, np_t, t.xa, t.rx_peer + WL::AT_S2, (V*)nullptr, (V*)nullptr, t.ledger, epoch, tag, t.own, n_valid);

        if (trace_out) {
            for (int r = 0; r < n_valid; ++r) {
                std::memcpy(trace_out + ((size_t)l * kChunk + r) * H, h.res128 + (size_t)r * HH, (size_t)HH * sizeof(float));
                std::memcpy(trace_out + ((size_t)l * kChunk + r) * H + HH, t.res128 + (size_t)r * HH, (size_t)HH * sizeof(float));
            }
        }
    }
    epoch += u32(layers + 2);
}

struct Metrics { double cos = 0.0; double rel = 0.0; double max_abs = 0.0; };

Metrics compare_vec(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
        const double d = x - y;
        diff += d * d;
        ma = std::max(ma, std::abs(d));
    }
    return {dot / (std::sqrt(na) * std::sqrt(nb)), std::sqrt(diff) / std::sqrt(na), ma};
}

void read_prompt_rows(const char* path, int need_rows, std::vector<float>& emb) {
    int fd = -1;
    if (_sopen_s(&fd, path, _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) fail_msg("missing prompt file");
    int count = 0, rows = 0;
    if (_read(fd, &count, 4) != 4 || _read(fd, &rows, 4) != 4 || rows < need_rows) fail_msg("bad prompt header or too few rows");
    emb.resize((size_t)need_rows * H);
    const size_t bytes = emb.size() * sizeof(float);
    size_t done = 0;
    while (done < bytes) {
        const unsigned take = (unsigned)std::min<size_t>(16u << 20, bytes - done);
        const int got = _read(fd, reinterpret_cast<char*>(emb.data()) + done, take);
        if (got <= 0) fail_msg("short prompt read");
        done += (size_t)got;
    }
    _close(fd);
}

uint64_t get_file_bytes(const char* path) {
    int fd = -1;
    if (_sopen_s(&fd, path, _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) fail_msg("missing pack file for auto-detect check");
    const __int64 sz = _filelengthi64(fd);
    _close(fd);
    if (sz < 0) fail_msg("failed sizing pack file");
    return (uint64_t)sz;
}

void test_split_detect(const char* hub_path, const char* twin_path, const char* third_path,
                       const char* opt_hub_path, const char* opt_twin_path, const char* opt_third_path) {
    const uint64_t real_h = get_file_bytes(hub_path);
    const uint64_t real_t = get_file_bytes(twin_path);
    const uint64_t real_3 = get_file_bytes(third_path);
    SplitLayout det{};
    if (!detect_split_layout(real_h, real_t, real_3, kMaxLayers, nullptr, det) ||
        det.profile != SplitProfile::Cur || det.f[0] != 8192 || det.f[1] != 7680 || det.f[2] != 4096 ||
        det.head[0] != 92288 || det.head[1] != 69440 || det.head[2] != 40320 ||
        det.p_d[0] != 4 || det.p_d[1] != 5 || det.p_d[2] != 4) {
        fail_msg("real split3-cur auto-detect failed", 6);
    }
    std::printf("AUTODETECT real_cur=%s F=%d/%d/%d HEAD=%d/%d/%d PD=%d/%d/%d bytes=%llu/%llu/%llu\n",
                det.name, det.f[0], det.f[1], det.f[2], det.head[0], det.head[1], det.head[2],
                det.p_d[0], det.p_d[1], det.p_d[2],
                (unsigned long long)real_h, (unsigned long long)real_t, (unsigned long long)real_3);
    const uint64_t opt_h = opt_hub_path ? get_file_bytes(opt_hub_path) : expected_pack_bytes(kSplitOpt, 0, kMaxLayers);
    const uint64_t opt_t = opt_twin_path ? get_file_bytes(opt_twin_path) : expected_pack_bytes(kSplitOpt, 1, kMaxLayers);
    const uint64_t opt_3 = opt_third_path ? get_file_bytes(opt_third_path) : expected_pack_bytes(kSplitOpt, 2, kMaxLayers);
    if (!detect_split_layout(opt_h, opt_t, opt_3, kMaxLayers, nullptr, det) ||
        det.profile != SplitProfile::Opt || det.f[0] != 7168 || det.f[1] != 7168 || det.f[2] != 5632 ||
        det.head[0] != 78080 || det.head[1] != 71680 || det.head[2] != 52288 ||
        det.p_d[0] != 4 || det.p_d[1] != 4 || det.p_d[2] != 2) {
        fail_msg("split3-opt auto-detect failed", 6);
    }
    std::printf("AUTODETECT %s=%s F=%d/%d/%d HEAD=%d/%d/%d PD=%d/%d/%d bytes=%llu/%llu/%llu\n",
                opt_hub_path ? "real_opt" : "synth_opt",
                det.name, det.f[0], det.f[1], det.f[2], det.head[0], det.head[1], det.head[2],
                det.p_d[0], det.p_d[1], det.p_d[2],
                (unsigned long long)opt_h, (unsigned long long)opt_t, (unsigned long long)opt_3);
    if (!detect_split_layout(opt_h, opt_t, opt_3, kMaxLayers, "7168/7168/5632", det) || det.profile != SplitProfile::Opt) fail_msg("env opt override failed", 6);
    if (!detect_split_layout(real_h, real_t, real_3, kMaxLayers, "split3-cur", det) || det.profile != SplitProfile::Cur) fail_msg("env cur override failed", 6);
    if (detect_split_layout(real_h, real_t, real_3, kMaxLayers, "opt", det)) fail_msg("env opt mismatch was not refused", 6);
    if (detect_split_layout(opt_h, opt_t, opt_3, kMaxLayers, "cur", det)) fail_msg("env cur mismatch was not refused", 6);
    if (detect_split_layout(opt_h, opt_t, opt_3, kMaxLayers, "bogus", det)) fail_msg("invalid env was not refused", 6);
    if (!detect_split_layout(expected_pack_bytes(kSplitOpt, 0, 4), expected_pack_bytes(kSplitOpt, 1, 4), expected_pack_bytes(kSplitOpt, 2, 4), 4, nullptr, det) || det.profile != SplitProfile::Opt) {
        fail_msg("4-layer split3-opt auto-detect failed", 6);
    }
    std::printf("AUTODETECT env_override=PASS mismatch_refused=PASS invalid_refused=PASS\n");
}

void test_global_64k_paged_i8() {
    constexpr int kPages64k = 1040;
    constexpr int kTokPos0 = 65528;
    constexpr int kNValid = 8;
    constexpr int kSplits = 15;
    if (choose_flash_splits(false, 1024, kMaxSplits) != kSplits ||
        choose_flash_splits(false, 128, kMaxSplits) != 15 ||
        choose_flash_splits(true, 34, kMaxSplits) != 4) {
        fail_msg("choose_flash_splits check failed", 7);
    }
    HostMem m;
    u32* K = m.get<u32>(KvShape1::key_words(kPages64k));
    u32* V = m.get<u32>(KvShape1::value_words(kPages64k));
    float* meta = m.get<float>(KvShape1::meta_words(kPages64k));
    u32* pt = m.get<u32>((size_t)kPages64k);
    u32* Q = m.get<u32>((size_t)kChunk * (size_t)QH * 32u);
    float* qf = m.get<float>((size_t)kChunk * (size_t)QH);
    int* pos = m.get<int>((size_t)kChunk);
    float* part = m.get<float>((size_t)kMaxSplits * (size_t)kChunk * (size_t)QH * (size_t)HD);
    float2* zr = m.get<float2>((size_t)kMaxSplits * (size_t)kChunk * (size_t)QH);
    u32 seed = 0x9e3779b9u;
    auto rng = [&]() -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (int lp = 0; lp < kPages64k; ++lp) pt[lp] = (u32)((lp * 37 + 13) % kPages64k);
    for (int phys = 0; phys < kPages64k; ++phys) {
        const size_t kbase = (size_t)phys * (size_t)kPage * 32u;
        const size_t vbase = (size_t)phys * (size_t)kQuads * (size_t)HD;
        for (int i = 0; i < kPage * 32; ++i) {
            const u32 r = rng();
            const int8_t b0 = (int8_t)((int)(r & 31u) - 16);
            const int8_t b1 = (int8_t)((int)((r >> 5) & 31u) - 16);
            const int8_t b2 = (int8_t)((int)((r >> 10) & 31u) - 16);
            const int8_t b3 = (int8_t)((int)((r >> 15) & 31u) - 16);
            K[kbase + (size_t)i] = (u32)(uint8_t)b0 | ((u32)(uint8_t)b1 << 8) | ((u32)(uint8_t)b2 << 16) | ((u32)(uint8_t)b3 << 24);
        }
        for (int i = 0; i < kQuads * HD; ++i) {
            const u32 r = rng();
            const int8_t b0 = (int8_t)((int)(r & 31u) - 16);
            const int8_t b1 = (int8_t)((int)((r >> 5) & 31u) - 16);
            const int8_t b2 = (int8_t)((int)((r >> 10) & 31u) - 16);
            const int8_t b3 = (int8_t)((int)((r >> 15) & 31u) - 16);
            V[vbase + (size_t)i] = (u32)(uint8_t)b0 | ((u32)(uint8_t)b1 << 8) | ((u32)(uint8_t)b2 << 16) | ((u32)(uint8_t)b3 << 24);
        }
        for (int s = 0; s < kPage; ++s) {
            const u32 sl = (u32)(phys * kPage + s);
            const float mv = 0.5f + 0.01f * (float)(rng() % 100u);
            meta[meta_at(sl, 0)] = 0.02f + 0.0005f * (float)(rng() % 40u);
            meta[meta_at(sl, 1)] = std::log2(mv);
            meta[meta_at(sl, 2)] = 127.f / mv;
            meta[meta_at(sl, 3)] = 0.f;
        }
    }
    for (int b = 0; b < kNValid; ++b) {
        pos[b] = kTokPos0 + b;
        for (int h = 0; h < QH; ++h) {
            qf[(size_t)b * (size_t)QH + (size_t)h] = 0.04f;
            for (int d = 0; d < 32; ++d) {
                const u32 r = rng();
                const int8_t b0 = (int8_t)((int)(r & 15u) - 8);
                const int8_t b1 = (int8_t)((int)((r >> 4) & 15u) - 8);
                const int8_t b2 = (int8_t)((int)((r >> 8) & 15u) - 8);
                const int8_t b3 = (int8_t)((int)((r >> 12) & 15u) - 8);
                Q[((size_t)b * (size_t)QH + (size_t)h) * 32u + (size_t)d] =
                    (u32)(uint8_t)b0 | ((u32)(uint8_t)b1 << 8) | ((u32)(uint8_t)b2 << 16) | ((u32)(uint8_t)b3 << 24);
            }
        }
    }
    forge::split::Launch run;
    constexpr int ntiles = (kChunk / 8) * (QH / 16);
    run(ntiles * kSplits, 512, k_uni_flash_i8<kChunk, 8, 16, false>,
        K, V, Q, meta, qf, pt, pos, part, zr, kNValid, kRingDefault, kWinDefault, kPages64k, kSplits);

    const int b_chk = 7;
    const int p_hi = pos[b_chk];
    std::vector<float> got_row((size_t)QH * (size_t)HD, 0.f);
    std::vector<float> ref_row((size_t)QH * (size_t)HD, 0.f);
    for (int h = 0; h < QH; ++h) {
        float top = forge::ops::kBlind;
        for (int sp = 0; sp < kSplits; ++sp) top = std::max(top, zr[((size_t)sp * (size_t)kChunk + (size_t)b_chk) * (size_t)QH + (size_t)h].y);
        float zsum = 0.f;
        float acc[HD] = {};
        for (int sp = 0; sp < kSplits; ++sp) {
            const size_t at = ((size_t)sp * (size_t)kChunk + (size_t)b_chk) * (size_t)QH + (size_t)h;
            const float2 t = zr[at];
            const float sc = (t.x > 0.f && top > -1.0e20f) ? std::exp2(t.y - top) : 0.f;
            zsum += sc * t.x;
            for (int d = 0; d < HD; ++d) acc[d] += sc * part[at * (size_t)HD + (size_t)d];
        }
        for (int d = 0; d < HD; ++d) got_row[(size_t)h * HD + d] = zsum > 0.f ? acc[d] / zsum : 0.f;

        const float cq = qf[(size_t)b_chk * (size_t)QH + (size_t)h];
        const u32* q_ptr = Q + ((size_t)b_chk * (size_t)QH + (size_t)h) * 32u;
        float ref_R = forge::ops::kBlind;
        float ref_z = 0.f;
        float ref_acc[HD] = {};
        for (int tok0 = 0; tok0 <= p_hi; tok0 += 16) {
            const int cnt = std::min(16, p_hi - tok0 + 1);
            float scores[16];
            float ivs[16];
            u32 sls[16];
            float M = forge::ops::kBlind;
            for (int j = 0; j < cnt; ++j) {
                const int tok = tok0 + j;
                const u32 sl = pt[tok / kPage] * (u32)kPage + (u32)(tok % kPage);
                sls[j] = sl;
                int dot = 0;
                for (int w = 0; w < 32; ++w) {
                    const u32 kv = K[(size_t)sl * 32u + (size_t)w];
                    const u32 qv = q_ptr[w];
                    for (int bi = 0; bi < 4; ++bi) dot += (int)(int8_t)(kv >> (8 * bi)) * (int)(int8_t)(qv >> (8 * bi));
                }
                const float ms = meta[meta_at(sl, 0)];
                const float ml = meta[meta_at(sl, 1)];
                ivs[j] = meta[meta_at(sl, 2)];
                scores[j] = (float)dot * ms * cq + ml;
                M = std::max(M, scores[j]);
            }
            const float new_R = std::max(ref_R, M);
            const float f_old = ref_R > -1.0e20f ? std::exp2(ref_R - new_R) : 0.f;
            const float mc = std::exp2(M - new_R);
            const float up = kTopWeight - std::max(M, -1.0e20f);
            float zc = 0.f;
            float qacc[HD] = {};
            const unsigned char* Vb = reinterpret_cast<const unsigned char*>(V);
            for (int j = 0; j < cnt; ++j) {
                const float r = std::nearbyintf(std::exp2(scores[j] + up));
                zc += r * ivs[j];
                const u32 sl = sls[j];
                const size_t vbase = (size_t)(sl / 4u) * (size_t)HD * 4u + (size_t)(sl % 4u);
                for (int d = 0; d < HD; ++d) qacc[d] += r * (float)(int)(signed char)Vb[vbase + (size_t)d * 4u];
            }
            ref_z = ref_z * f_old + mc * zc;
            for (int d = 0; d < HD; ++d) ref_acc[d] = ref_acc[d] * f_old + mc * qacc[d];
            ref_R = new_R;
        }
        for (int d = 0; d < HD; ++d) ref_row[(size_t)h * HD + d] = ref_z > 0.f ? ref_acc[d] / ref_z : 0.f;
    }
    const Metrics mg = compare_vec(ref_row.data(), got_row.data(), ref_row.size());
    std::printf("CHECK global_64k_paged_i8 pages=%d pos=%d splits=%d cos=%.9f rel=%.3e max=%.3e\n",
                kPages64k, p_hi, kSplits, mg.cos, mg.rel, mg.max_abs);
    if (mg.cos < 0.99999 || mg.rel > 1e-4) fail_msg("64K global paged INT8 attention parity failed", 7);
}

void test_vram_budgets() {
    auto show = [](const char* label, int ctx, int fh, int ft, int f3, int hh, int ht, int h3) {
        const UnifiedVramBudget b = compute_vram_budget(kMaxLayers, ctx, kRingDefault, fh, ft, f3, hh, ht, h3, kMaxSplits, true);
        const double MiB = double(1ull << 20);
        std::printf("VRAM %-24s ctx=%6d H=%.1f/%.0f T=%.1f/%.0f X=%.1f/%.0f KV=%.1f/card fits_usable=%d fits_phys=%d\n",
                    label, ctx,
                    b.total_bytes[0] / MiB, b.usable_cap_bytes[0] / MiB,
                    b.total_bytes[1] / MiB, b.usable_cap_bytes[1] / MiB,
                    b.total_bytes[2] / MiB, b.usable_cap_bytes[2] / MiB,
                    b.kv_bytes[0] / MiB, b.fits_usable ? 1 : 0, b.fits_phys ? 1 : 0);
        if (!b.fits_usable || !b.fits_phys) fail_msg("VRAM budget exceeded usable or physical cap", 5);
    };
    show("split3-cur 8192/7680/4096", 65536, 8192, 7680, 4096, 92288, 69440, 40320);
    show("split3-cur 8192/7680/4096", 131072, 8192, 7680, 4096, 92288, 69440, 40320);
    show("split3-opt 7168/7168/5632", 65536, 7168, 7168, 5632, 78080, 71680, 52288);
    show("split3-opt 7168/7168/5632", 131072, 7168, 7168, 5632, 78080, 71680, 52288);
}

template <class SC>
std::vector<float> run_profile_suite(
    const char* label, HostSideU& h, HostSideU& t, HostSideU& x3,
    int layers, const std::vector<float>& emb, const u32* pt_remap, u32& epoch) {
    constexpr int N_PREFILL = 128;
    constexpr int K_DECODE = 16;
    std::vector<u32> w_h2t(kWireHtWordsMax + 8, 0u), w_t2h(kWireHtWordsMax + 8, 0u);
    std::vector<u32> w_h23(kWireH3WordsMax + 8, 0u), w_t23(kWireH3WordsMax + 8, 0u);
    std::vector<u32> w_32h(kWire32hWordsMax + 8, 0u), w_32t(kWire32hWordsMax + 8, 0u);
    auto base = [](std::vector<u32>& v) { return (V*)(((uintptr_t)v.data() + 15u) & ~uintptr_t(15u)); };
    h.rx_peer = t.tx_peer = base(w_t2h);
    t.rx_peer = h.tx_peer = base(w_h2t);
    h.tx_third = x3.rx_from_hub = base(w_h23);
    t.tx_third = x3.rx_from_twin = base(w_t23);
    h.rx_third = x3.tx_to_hub = base(w_32h);
    t.rx_third = x3.tx_to_twin = base(w_32t);
    x3.max_coop_wgs_seen = 0;

    std::vector<float> tr_ref_prefill((size_t)layers * N_PREFILL * H, 0.f);
    std::vector<float> tr_ref_decode((size_t)layers * B * H, 0.f);
    reset_kv_u(h, t);
    for (int off = 0; off < N_PREFILL; off += B) {
        int pos[B];
        u32 anc[B];
        for (int r = 0; r < B; ++r) { pos[r] = off + r; anc[r] = (u32)((1u << (r + 1)) - 1u); }
        std::vector<float> tr_tmp((size_t)layers * B * H, 0.f);
        run_b16_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, off, B, emb.data() + (size_t)off * H, pos, anc, true, tr_tmp.data());
        for (int l = 0; l < layers; ++l) {
            std::memcpy(tr_ref_prefill.data() + ((size_t)l * N_PREFILL + off) * H,
                        tr_tmp.data() + (size_t)l * B * H, (size_t)B * H * sizeof(float));
        }
    }
    int pos_dec[B];
    u32 anc_dec[B];
    for (int r = 0; r < B; ++r) { pos_dec[r] = N_PREFILL + r; anc_dec[r] = (u32)((1u << (r + 1)) - 1u); }
    run_b16_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, N_PREFILL, K_DECODE, emb.data() + (size_t)N_PREFILL * H, pos_dec, anc_dec, true, tr_ref_decode.data());

    std::vector<float> tr_uni_prefill((size_t)layers * kChunk * H, 0.f);
    std::vector<float> tr_uni_decode((size_t)layers * B * H, 0.f);
    reset_kv_u(h, t);
    run_b128_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, 0, N_PREFILL, emb.data(), tr_uni_prefill.data());
    run_b16_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, N_PREFILL, K_DECODE, emb.data() + (size_t)N_PREFILL * H, pos_dec, anc_dec, true, tr_uni_decode.data());

    for (int l = 0; l < layers; ++l) {
        const Metrics mp = compare_vec(tr_ref_prefill.data() + (size_t)l * N_PREFILL * H,
                                       tr_uni_prefill.data() + (size_t)l * kChunk * H, (size_t)N_PREFILL * H);
        const Metrics md = compare_vec(tr_ref_decode.data() + (size_t)l * B * H,
                                       tr_uni_decode.data() + (size_t)l * B * H, (size_t)K_DECODE * H);
        std::printf("PARITY[%s] layer=%d prefill_128_vs_b16 cos=%.9f rel=%.3e max=%.3e | decode_16_after_b128_kv cos=%.9f rel=%.3e max=%.3e\n",
                    label, l, mp.cos, mp.rel, mp.max_abs, md.cos, md.rel, md.max_abs);
        if (mp.cos < 0.999) fail_msg("B=128 prefill parity below 0.999", 3);
        if (md.cos < 0.999) fail_msg("B=16 decode after B=128 unified KV parity below 0.999", 3);
    }

    std::vector<float> tr_tree_clean((size_t)layers * B * H), tr_tree_spec((size_t)layers * B * H);
    const int p3[3] = {N_PREFILL, N_PREFILL + 1, N_PREFILL + 2};
    const int p1[1] = {N_PREFILL + 3};
    const u32 a3[3] = {1u, 3u, 7u};
    const u32 a1[1] = {1u};
    reset_kv_u(h, t);
    run_b128_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, 0, N_PREFILL, emb.data(), nullptr);
    run_b16_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, N_PREFILL, 3, emb.data() + (size_t)N_PREFILL * H, p3, a3, true, tr_tree_clean.data());
    std::vector<float> clean_tail((size_t)4 * H);
    std::memcpy(clean_tail.data(), tr_tree_clean.data() + (size_t)(layers - 1) * B * H, (size_t)3 * H * sizeof(float));
    run_b16_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, N_PREFILL + 3, 1, emb.data() + (size_t)(N_PREFILL + 3) * H, p1, a1, true, tr_tree_clean.data());
    std::memcpy(clean_tail.data() + (size_t)3 * H, tr_tree_clean.data() + (size_t)(layers - 1) * B * H, (size_t)H * sizeof(float));

    reset_kv_u(h, t);
    run_b128_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, 0, N_PREFILL, emb.data(), nullptr);
    std::vector<float> tree_emb((size_t)B * H, 0.f);
    std::memcpy(tree_emb.data() + 0 * H, emb.data() + (size_t)N_PREFILL * H, (size_t)H * sizeof(float));
    std::memcpy(tree_emb.data() + 1 * H, emb.data() + (size_t)(N_PREFILL + 1) * H, (size_t)H * sizeof(float));
    std::fill_n(tree_emb.data() + 2 * H, H, 0.5f);
    std::memcpy(tree_emb.data() + 3 * H, emb.data() + (size_t)(N_PREFILL + 2) * H, (size_t)H * sizeof(float));
    const int tp[4] = {N_PREFILL, N_PREFILL + 1, N_PREFILL + 2, N_PREFILL + 2};
    const u32 ta[4] = {1u, 3u, 7u, 11u};
    run_b16_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, N_PREFILL, 4, tree_emb.data(), tp, ta, false, tr_tree_spec.data());
    std::vector<float> spec_tail((size_t)4 * H);
    std::memcpy(spec_tail.data() + 0 * H, tr_tree_spec.data() + (size_t)(layers - 1) * B * H + 0 * H, (size_t)H * sizeof(float));
    std::memcpy(spec_tail.data() + 1 * H, tr_tree_spec.data() + (size_t)(layers - 1) * B * H + 1 * H, (size_t)H * sizeof(float));
    std::memcpy(spec_tail.data() + 2 * H, tr_tree_spec.data() + (size_t)(layers - 1) * B * H + 3 * H, (size_t)H * sizeof(float));
    const int acc[3] = {0, 1, 3};
    for (HostSideU* s : {&h, &t}) {
        for (int i = 0; i < 3; ++i) {
            const int p = N_PREFILL + i;
            s->d_meta[64 + i] = acc[i];
            s->d_meta[80 + i] = p % kTestRing;
            s->d_meta[96 + i] = (int)(pt_remap[p / kPage] * (u32)kPage + (u32)(p % kPage));
        }
        s->go(layers * 3, 128, k_uni_commit_kv_i8,
              s->d_ck_ptrs, s->d_cv_ptrs, s->d_cm_ptrs,
              s->d_pk_ptrs, s->d_pv_ptrs, s->d_pm_ptrs,
              s->d_layer_gidx, s->d_meta, layers, 3);
    }
    run_b16_u<_Float16, SC>(h, t, x3, layers, epoch, pt_remap, N_PREFILL + 3, 1, emb.data() + (size_t)(N_PREFILL + 3) * H, p1, a1, true, tr_tree_spec.data());
    std::memcpy(spec_tail.data() + 3 * H, tr_tree_spec.data() + (size_t)(layers - 1) * B * H, (size_t)H * sizeof(float));
    if (std::memcmp(clean_tail.data(), spec_tail.data(), clean_tail.size() * sizeof(float)) != 0) {
        fail_msg("unified INT8 tree skip commit after B=128 prefill mismatch", 3);
    }
    std::printf("CHECK[%s] %-30s EXACT (bit-identical)\n", label, "tree_skip_commit_i8_after_b128");
    std::printf("RX6600_COOP_WG_MAX[%s]=%d LIMIT=%d\n", label, x3.max_coop_wgs_seen, kRx6600MaxCoopWgs);
    return tr_uni_prefill;
}

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 6) fail_msg("usage: test_unified_3card_lanes s3_hub s3_twin s3_third long.in layers");
    const int layers = std::atoi(argv[5]);
    if (layers < 4) fail_msg("need at least 4 layers to cover both sliding and global kPage=64");
    test_vram_budgets();

    std::string opt_h_path, opt_t_path, opt_3_path;
    bool have_opt_disk = false;
    if (argc >= 9) {
        opt_h_path = argv[6];
        opt_t_path = argv[7];
        opt_3_path = argv[8];
        have_opt_disk = (_access(opt_h_path.c_str(), 0) == 0 && _access(opt_t_path.c_str(), 0) == 0 && _access(opt_3_path.c_str(), 0) == 0);
    } else {
        std::string p(argv[1]);
        const size_t pos = p.rfind("split3-hub-");
        if (pos != std::string::npos) {
            std::string dir = p.substr(0, pos);
            std::string tail = p.substr(pos + 11);
            std::string ch = dir + "split3-opt-hub-" + tail;
            std::string ct = dir + "split3-opt-twin-" + tail;
            std::string c3 = dir + "split3-opt-third-" + tail;
            if (_access(ch.c_str(), 0) == 0 && _access(ct.c_str(), 0) == 0 && _access(c3.c_str(), 0) == 0) {
                opt_h_path = ch;
                opt_t_path = ct;
                opt_3_path = c3;
                have_opt_disk = true;
            }
        }
    }
    test_split_detect(argv[1], argv[2], argv[3],
                      have_opt_disk ? opt_h_path.c_str() : nullptr,
                      have_opt_disk ? opt_t_path.c_str() : nullptr,
                      have_opt_disk ? opt_3_path.c_str() : nullptr);

    if (coop_wg_limit(true, 64) != 28 || coop_wg_limit(true, 28) != 28 || coop_wg_limit(false, 64) != 64) {
        fail_msg("coop_wg_limit invariant failed", 4);
    }

    test_global_64k_paged_i8();

    constexpr int N_PREFILL = 128;
    constexpr int K_DECODE = 16;
    std::vector<float> emb;
    read_prompt_rows(argv[4], N_PREFILL + K_DECODE, emb);

    HostSideU h, t, x3;
    h.role = 0; h.own = 0; h.f_rows = F_HUB; h.p_d = P_D_HUB;
    t.role = 1; t.own = 1; t.f_rows = F_TWIN; t.p_d = P_D_TWIN;
    x3.role = 2; x3.own = 2; x3.f_rows = F_THIRD; x3.p_d = P_D_THIRD;
    load_side_u(h, argv[1], layers);
    load_side_u(t, argv[2], layers);
    load_side_u(x3, argv[3], layers);

    const u32 pt_remap[kTestPoolPages] = {5, 2, 7, 0, 6, 1, 4, 3};
    u32 epoch = 1u;
    const std::vector<float> cur_tr = run_profile_suite<SplitCurCfg>("8192/7680/4096", h, t, x3, layers, emb, pt_remap, epoch);

    HostSideU oh, ot, o3;
    if (have_opt_disk) {
        oh.role = 0; oh.own = 0; oh.f_rows = F_OPT_HUB; oh.p_d = P_D_OPT_HUB;
        ot.role = 1; ot.own = 1; ot.f_rows = F_OPT_TWIN; ot.p_d = P_D_OPT_TWIN;
        o3.role = 2; o3.own = 2; o3.f_rows = F_OPT_THIRD; o3.p_d = P_D_OPT_THIRD;
        load_side_u(oh, opt_h_path, layers);
        load_side_u(ot, opt_t_path, layers);
        load_side_u(o3, opt_3_path, layers);
        std::printf("OPT_SOURCE=disk (%s, %s, %s)\n", opt_h_path.c_str(), opt_t_path.c_str(), opt_3_path.c_str());
    } else {
        reslice_cur_to_opt(h, t, x3, oh, ot, o3, layers);
        std::printf("OPT_SOURCE=reslice_in_memory\n");
    }
    const std::vector<float> opt_tr = run_profile_suite<SplitOptCfg>("7168/7168/5632", oh, ot, o3, layers, emb, pt_remap, epoch);
    for (int l = 0; l < layers; ++l) {
        const Metrics mc = compare_vec(cur_tr.data() + (size_t)l * kChunk * H,
                                       opt_tr.data() + (size_t)l * kChunk * H, (size_t)N_PREFILL * H);
        std::printf("PARITY[opt_vs_cur] layer=%d cos=%.9f rel=%.3e max=%.3e\n", l, mc.cos, mc.rel, mc.max_abs);
        if (mc.cos < 0.998) fail_msg("split3-opt vs split3-cur real parity below 0.998", 3);
    }

    std::printf("CHECK %-36s EXACT (bit-identical)\n", "tree_skip_commit_i8_after_b128");
    std::printf("RX6600_COOP_WG_MAX=%d LIMIT=%d\n", std::max(x3.max_coop_wgs_seen, o3.max_coop_wgs_seen), kRx6600MaxCoopWgs);
    std::printf("UNIFIED_3CARD_LANES PASS\n");
    return 0;
}

#else

#include "forge_engine_hip_abi.h"
#include "../forge_paths.hpp"
#include <windows.h>
#include <cstdio>
#include <filesystem>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_unified_3card <forge_hip_glimmer3_unified.dll>\n");
        return 1;
    }
    for (const auto& d : forge::hip_dirs()) {
        if (std::filesystem::exists(d)) AddDllDirectory(d.c_str());
    }
    const std::string p(argv[1]);
    const std::wstring wp(p.begin(), p.end());
    HMODULE mod = LoadLibraryExW(wp.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!mod) {
        std::fprintf(stderr, "LoadLibraryExW failed: %lu\n", GetLastError());
        return 2;
    }
    const char* syms[15] = {
        "forge_hip_create",
        "forge_hip_destroy",
        "forge_hip_forward",
        "forge_hip_forward_taps",
        "forge_hip_forward_topk",
        "forge_hip_queue_ahead",
        "forge_hip_fire_topk",
        "forge_hip_read_taps",
        "forge_hip_push_taps",
        "forge_hip_get_streams",
        "forge_hip_embed_raw",
        "forge_hip_commit_kv",
        "forge_hip_info",
        "forge_hip_stats",
        "forge_hip_prefill",
    };
    int ok = 0;
    for (const char* name : syms) {
        FARPROC fn = GetProcAddress(mod, name);
        std::printf("EXPORT %-26s %s\n", name, fn ? "OK" : "MISSING");
        if (fn) ++ok;
    }
    if (ok != 15) {
        FreeLibrary(mod);
        return 3;
    }
    char err[256] = {};
    auto fn_create = reinterpret_cast<ForgeHipCreateFn>(GetProcAddress(mod, "forge_hip_create"));
    auto fn_destroy = reinterpret_cast<ForgeHipDestroyFn>(GetProcAddress(mod, "forge_hip_destroy"));
    auto fn_fwd = reinterpret_cast<ForgeHipForwardFn>(GetProcAddress(mod, "forge_hip_forward"));
    auto fn_info = reinterpret_cast<ForgeHipInfoFn>(GetProcAddress(mod, "forge_hip_info"));
    auto fn_stats = reinterpret_cast<ForgeHipStatsFn>(GetProcAddress(mod, "forge_hip_stats"));
    auto fn_prefill = reinterpret_cast<ForgeHipPrefillFn>(GetProcAddress(mod, "forge_hip_prefill"));
    if (fn_create(nullptr, nullptr, err, sizeof(err)) != 1) return 4;
    if (fn_fwd(nullptr, nullptr, nullptr, err, sizeof(err)) != 1) return 4;
    if (fn_info(nullptr, nullptr) != 1) return 4;
    if (fn_stats(nullptr, nullptr) != 1) return 4;
    if (fn_prefill(nullptr, nullptr, nullptr, nullptr, err, sizeof(err)) != 1) return 4;
    fn_destroy(nullptr);
    FreeLibrary(mod);
    std::printf("UNIFIED_CABI_CHECK PASS %d/15\n", ok);
    return 0;
}

#endif
