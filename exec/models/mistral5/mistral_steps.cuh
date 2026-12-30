#pragma once
#include "../../../core/ops/rdna2_lanerow.cuh"
#include "../../../core/ops/rdna2_scout.cuh"
#include "../../../core/ops/rdna2_active.cuh"
#include "../../../core/steps.cuh"
#include "mistral_mtp.cuh"
#include "mistral_ends.cuh"
#include "mistral_parts.cuh"
#ifndef FORGE_LANES
#include "../../relay.hpp"
#endif

namespace forge::mistral::ops {

using forge::ops::Grid;
using forge::ops::k_lane_rows;
using forge::ops::k_plane_down_coop_coal;
using forge::ops::k_plane_up_coal;
using forge::ops::k_route;
using forge::ops::lane_lds;
using forge::ops::lane_rows_job;
using forge::steps::Args;

enum Op : u32 {
    kNoOp, kRinit, kRead, kWrite, kTurn, kTap, kLanes8, kLanes8Fp8, kPlan, kUp, kMid, kDown, kDownAcross, kGdp, kGdpTree, kRoute, kPack, kUnpack,
    kGive, kTake, kSplice, kWait, kMeet, kTakeRoute, kCopy, kFlag, kZero, kLn, kDual, kKeep, kScore, kSelect, kAttend, kRms, kAdd, kHotPick, kHotPickScout, kNudge,
    kKeepKeys, kPatch, kArgmax, kGmax, kTally, kTrim, kCandidates, kScoutX, kScoutScan, kScoutBar, kScoutExact, kActive,
    kIdxZero, kIdxScoreMulti, kIdxPickByte, kIdxHistByte, kIdxBandFilter, kIdxFinish
};
static_assert(kPickOver == forge::steps::kEnough);

__global__ void __launch_bounds__(32)
k_nudge_m5(u32* peer, u32* ram, u32 times, u32 gap) {
    forge::steps::nudge_job((int) threadIdx.x, peer, ram, times, gap);
}

constexpr int kRouteRows = 16;
constexpr int up_jobs(int rows) { return rows == 1 ? 80 : 160; }
constexpr int mid_jobs(int rows) { return rows == 1 ? kTopK : 80; }

template <int B> constexpr int pass_lds() {
    int most = kPickLds > forge::ops::plane_down_coop_coal_lds<M5ExpertShape, B, 8, false>() ? kPickLds : forge::ops::plane_down_coop_coal_lds<M5ExpertShape, B, 8, false>();
    for (const int n : {forge::ops::plan_lds<kExperts>(), gdp_lds<kGdpQkDim, kGdpVDim, kGdpSteps>(), lane_lds<B, 8>(),
                        forge::ops::plane_up_coal_lds<M5ExpertShape, B>(), 1032, kAttnLds})
        most = most > n ? most : n;
    return most;
}

template <int B> struct PassOps {
    template <class F, class Fn> FORGE_FI static void with(const unsigned char FORGE_AS4* body, Fn&& fn) { Args<F>::call(body, static_cast<Fn&&>(fn)); }

    template <class... A> FORGE_FI static void up(const Spot& at, const PlanHead* head, A... a) {
        const int end = (int) ((const u32 FORGE_AS4*) uni(head))[0] * forge::ops::plane_up_coal_jobs<M5ExpertShape, 1>();
        bool load = true;
#pragma nounroll
        for (int g = rfl(at.job); g < end; g += up_jobs(B)) {
            forge::ops::plane_up_coal_job<M5ExpertShape, B>({head, a...}, g, at.tid, at.lds, load);
            load = false;
        }
    }
    template <class... A> FORGE_FI static void mid(const Spot& at, const PlanHead* head, A... a) {
        const int end = (int) ((const u32 FORGE_AS4*) uni(head))[0] * B;
#pragma nounroll
        for (int g = rfl(at.job); g < end; g += mid_jobs(B)) {
            plane_mid_256_job(Spot{g, at.tid, at.lds}, head, a...);
            lds_barrier();
        }
    }

    FORGE_FI static void scout_exact(const Spot& at, int blocks, const u32* W, const float* x, const int* cnt, const int* ids, int* told, float* vals, float* back, int rows, int xs, int offset, int T, int) {
        forge::ops::scout_exact_job<kDim>(at.job * 8 + (at.tid >> 5), blocks * 8, W, x, cnt, ids, told, vals, back, rows, xs, offset, T);
    }

    FORGE_FI static void run(u32 op, const Spot& at, int blocks, const unsigned char FORGE_AS4* body, LdsWord* broken) {
        switch (op) {
        case kRinit: with<decltype(k_rinit_m5)>(body, [&](auto... a) { rinit_job(at, a...); }); break;
        case kRead: with<decltype(k_read_m5)>(body, [&](auto... a) { read_job(at, a...); }); break;
        case kWrite: with<decltype(k_write_m5)>(body, [&](auto... a) { write_job(at, a...); }); break;
        case kTurn: with<decltype(k_turn_m5)>(body, [&](auto... a) { turn_job(at, a...); }); break;
        case kTap: with<decltype(k_capture_tap_m5)>(body, [&](auto... a) { capture_tap_job(at, a...); }); break;
        case kLanes8: with<decltype(k_lane_rows<Grid::Fp6, B, 8>)>(body, [&](auto... a) { lane_rows_job<Grid::Fp6, B, 8>(at, a...); }); break;
        case kLanes8Fp8: with<decltype(k_lane_rows<Grid::Fp8, B, 8>)>(body, [&](auto... a) { lane_rows_job<Grid::Fp8, B, 8>(at, a...); }); break;
        case kPlan: with<decltype(k_plan_and_quant_m5<kExperts, kTopK, B>)>(body, [&](auto... a) { plan_and_quant_job<kExperts, kTopK, B>(at, a...); }); break;
        case kUp: with<decltype(k_plane_up_coal<M5ExpertShape, B>)>(body, [&](auto... a) { up(at, a...); }); break;
        case kMid: with<decltype(k_plane_mid_256_m5)>(body, [&](auto... a) { mid(at, a...); }); break;
        case kDown: with<decltype(k_plane_down_coop_coal<M5ExpertShape, B, 8, false, false>)>(body, [&](auto... a) {
            forge::ops::plane_down_coop_coal_job<M5ExpertShape, B, 8, false, false>({a...}, at.job, at.tid >> 5, (LdsReal*) at.lds);
        }); break;
        case kDownAcross: with<decltype(k_plane_down_coop_coal<M5ExpertShape, B, 8, false, true>)>(body, [&](auto... a) {
            forge::ops::plane_down_coop_coal_job<M5ExpertShape, B, 8, false, true>({a...}, at.job, at.tid >> 5, (LdsReal*) at.lds);
        }); break;
        case kGdp: with<decltype(k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>)>(body, [&](auto... a) { gdp_job<kGdpQkDim, kGdpVDim, kGdpSteps>(at, a...); }); break;
        case kGdpTree: with<decltype(k_gdp_tree_m5<kGdpQkDim, kGdpVDim, kGdpSteps>)>(body, [&](auto... a) { gdp_tree_job<kGdpQkDim, kGdpVDim, kGdpSteps>(at, a...); }); break;
        case kRoute: {
            const int row = rfl(at.job) * 8 + rfl(at.tid >> 5);
            if (row < blocks) with<decltype(k_route<kExperts, kTopK, 1, kRouteRows, Score::Sigmoid>)>(body, [&](auto... a) { forge::ops::route_job<kExperts, kTopK, 1, kRouteRows, Score::Sigmoid>({a...}, row); });
            break;
        }
        case kPack: with<decltype(k_pack_and_stage_moe_in_m5)>(body, [&](auto... a) { pack_and_stage_moe_in_job(at, a...); }); break;
        case kUnpack: with<decltype(k_unpack_moe_in_m5)>(body, [&](auto... a) { unpack_moe_in_job(at, a...); }); break;
#ifndef FORGE_LANES
        case kGive: with<decltype(forge::relay::give_cells)>(body, [&](auto... a) { if (!forge::relay::give_job((u32) at.job, (u32) blocks, (forge::tp::LV*) at.lds, a...)) *broken = 1u; }); break;
        case kTake: with<decltype(forge::relay::take_cells)>(body, [&](auto... a) { if (!forge::relay::take_job((u32) at.job, (u32) blocks, (forge::tp::LV*) at.lds, a...)) *broken = 1u; }); break;
#endif
        case kSplice: with<decltype(k_splice_gdp_m5)>(body, [&](auto... a) { splice_gdp_job(at, a...); }); break;
        case kWait: if (at.tid < 32) with<decltype(k_wait_part_m5)>(body, [&](auto... a) { if (!wait_part_job(at, a...)) *broken = 1u; }); break;
        case kMeet: with<decltype(k_meet_parts_m5)>(body, [&](auto... a) { meet_parts_job(at, a...); }); break;
        case kTakeRoute: with<decltype(k_take_route_m5)>(body, [&](auto... a) { take_route_job(at, a...); }); break;
        case kCopy: with<decltype(k_copy_u32_m5)>(body, [&](auto... a) { copy_u32_job(at, a...); }); break;
        case kFlag: if (at.tid < 32) with<decltype(k_set_flag_m5)>(body, [&](auto... a) { set_flag_job(at, a...); }); break;
        case kZero: if (at.tid < 32) with<decltype(k_zero_f32_m5)>(body, [&](auto... a) { zero_f32_job(at, a...); }); break;
        case kLn: with<decltype(k_ln_m5)>(body, [&](auto... a) { ln_job(at, a...); }); break;
        case kDual: {
            const int j = rfl(at.job) * 2 + rfl(at.tid >> 7);
            if (j < blocks) with<decltype(k_gemv_bf16_dual_m5)>(body, [&](auto... a) { gemv_bf16_dual_job(Spot{j, at.tid & 127, at.lds}, a...); });
            break;
        }
        case kKeep: with<decltype(k_kvstore_paged_m5)>(body, [&](auto... a) { kvstore_paged_job(at, a...); }); break;
        case kScore: with<decltype(k_idx_score_paged_m5)>(body, [&](auto... a) { idx_score_paged_job(at, a...); }); break;
        case kSelect: with<decltype(k_idx_select_paged_m5)>(body, [&](auto... a) { idx_select_paged_job(at, a...); }); break;
        case kAttend: with<decltype(k_attn_paged_m5)>(body, [&](auto... a) { attn_paged_job(at, a...); }); break;
        case kRms: with<decltype(k_rms_m5)>(body, [&](auto... a) { rms_job(at, a...); }); break;
        case kAdd: if constexpr (B == 1) with<decltype(k_add_m5)>(body, [&](auto... a) { add_job(at, a...); }); break;
        case kHotPick: if constexpr (B == 1) with<decltype(k_hot_pick_m5)>(body, [&](auto... a) { hot_pick_job(at, a...); }); break;
        case kHotPickScout: if constexpr (B == 1) with<decltype(k_hot_pick_scout_m5)>(body, [&](auto... a) { hot_pick_scout_job(at, a...); }); break;
        case kIdxZero: with<decltype(k_idx_zero_m5)>(body, [&](auto... a) { idx_zero_job(at, a...); }); break;
        case kIdxScoreMulti: with<decltype(k_idx_score_multi_m5)>(body, [&](auto... a) { idx_score_multi_job(at, a...); }); break;
        case kIdxPickByte: with<decltype(k_idx_pick_byte_m5)>(body, [&](auto... a) { idx_pick_byte_job(at, a...); }); break;
        case kIdxHistByte: with<decltype(k_idx_hist_byte_m5)>(body, [&](auto... a) { idx_hist_byte_job(at, a...); }); break;
        case kIdxBandFilter: with<decltype(k_idx_band_filter_m5)>(body, [&](auto... a) { idx_band_filter_job(at, a...); }); break;
        case kIdxFinish: with<decltype(k_idx_finish_m5)>(body, [&](auto... a) { idx_finish_job(at, a...); }); break;
        case kNudge: with<decltype(k_nudge_m5)>(body, [&](auto... a) { forge::steps::nudge_job(at.tid, a...); }); break;
        case kKeepKeys: with<decltype(k_commit_dsa_all_m5)>(body, [&](auto... a) { commit_dsa_all_job(at, a...); }); break;
        case kPatch: with<decltype(k_patch_table_m5)>(body, [&](auto... a) { patch_table_job(rfl(at.job) * 256 + at.tid, a...); }); break;
        case kArgmax: with<decltype(k_m5_head_argmax4)>(body, [&](auto... a) { m5_head_argmax4_job(at, a...); }); break;
        case kGmax: {
            const int j = rfl(at.job) * 8 + rfl(at.tid >> 5);
            if (j < blocks) with<decltype(k_m5_head_gmax)>(body, [&](auto... a) { m5_head_gmax_job(Spot{j, at.tid & 31, nullptr}, a...); });
            break;
        }
        case kTally: {
            const int j = rfl(at.job) * 8 + rfl(at.tid >> 5);
            if (j < blocks) with<decltype(forge::ops::k_scout_tally)>(body, [&](auto... a) { forge::ops::scout_tally_job(Spot{j, at.tid & 31, nullptr}, a...); });
            break;
        }
        case kTrim: {
            const int j = rfl(at.job) * 8 + rfl(at.tid >> 5);
            if (j < blocks) with<decltype(forge::ops::k_scout_trim)>(body, [&](auto... a) { forge::ops::scout_trim_job(Spot{j, at.tid & 31, nullptr}, a...); });
            break;
        }
        case kCandidates: {
            const int j = rfl(at.job) * 8 + rfl(at.tid >> 5);
            if (j < blocks) with<decltype(k_m5_head_cand)>(body, [&](auto... a) { m5_head_cand_job(Spot{j, at.tid & 31, nullptr}, a...); });
            break;
        }
        case kScoutX: with<decltype(forge::ops::k_scout_x)>(body, [&](auto... a) { forge::ops::scout_x_job(at, a...); }); break;
        case kScoutScan: with<decltype(forge::ops::k_scout_scan<B>)>(body, [&](auto... a) { forge::ops::scout_scan_job<B>(at, a...); }); break;
        case kScoutBar: with<decltype(forge::ops::k_scout_bar)>(body, [&](auto... a) { forge::ops::scout_bar_job(at, a...); }); break;
        case kActive: with<decltype(forge::ops::k_active_columns<B>)>(body, [&](auto... a) { forge::ops::active_columns_job<B>(at, a...); }); break;
        case kScoutExact: with<decltype(forge::ops::k_scout_exact<kDim>)>(body, [&](auto... a) { scout_exact(at, blocks, a...); }); break;
        default: break;
        }
    }
};

template <int B>
__global__ void __launch_bounds__(256) FORGE_M5_WAVES(8, 8)
k_pass_m5(const u32* steps, u32* board, u32* marks, u32* late, u32 mains, u32 eager, u32 count, u32 round = 0u, const u32* order = nullptr) {
    __shared__ u32 lds[forge::steps::kControl + pass_lds<B>()];
    if (order) {
        const auto told = [&](int k) { return (u32) rfl((int) forge::steps::look(order + k)); };
        if (told(kOrderRows) != (u32) B) return;
        mains = told(kOrderMains);
        eager = told(kOrderEager);
        count = told(kOrderSteps);
        round = told(kOrderRound);
    }
    forge::steps::run_steps<PassOps<B>>((const forge::steps::Step*) steps, (forge::steps::Board*) board, (forge::steps::Marks*) marks, late, mains, eager, count, (LdsWord*) lds, round);
}

#if !defined(__HIP_DEVICE_COMPILE__)
struct Known {
    const void* kernel;
    u32 op;
};
template <int B> std::vector<Known> known_kernels() {
    const auto at = [](auto* k) { return reinterpret_cast<const void*>(k); };
    std::vector<Known> all{
        {at(&k_rinit_m5), kRinit}, {at(&k_read_m5), kRead}, {at(&k_write_m5), kWrite}, {at(&k_turn_m5), kTurn}, {at(&k_capture_tap_m5), kTap},
        {at(&k_lane_rows<Grid::Fp6, B, 8>), kLanes8}, {at(&k_lane_rows<Grid::Fp8, B, 8>), kLanes8Fp8},
        {at(&k_plan_and_quant_m5<kExperts, kTopK, B>), kPlan}, {at(&k_plane_up_coal<M5ExpertShape, B>), kUp}, {at(&k_plane_mid_256_m5), kMid},
        {at(&k_plane_down_coop_coal<M5ExpertShape, B, 8, false, false>), kDown}, {at(&k_plane_down_coop_coal<M5ExpertShape, B, 8, false, true>), kDownAcross},
        {at(&k_gdp_m5<kGdpQkDim, kGdpVDim, kGdpSteps>), kGdp}, {at(&k_gdp_tree_m5<kGdpQkDim, kGdpVDim, kGdpSteps>), kGdpTree},
        {at(&k_route<kExperts, kTopK, 1, kRouteRows, Score::Sigmoid>), kRoute}, {at(&k_pack_and_stage_moe_in_m5), kPack}, {at(&k_unpack_moe_in_m5), kUnpack},
#ifndef FORGE_LANES
        {at(&forge::relay::give_cells), kGive}, {at(&forge::relay::take_cells), kTake},
#endif
        {at(&k_splice_gdp_m5), kSplice}, {at(&k_wait_part_m5), kWait}, {at(&k_meet_parts_m5), kMeet}, {at(&k_take_route_m5), kTakeRoute},
        {at(&k_copy_u32_m5), kCopy}, {at(&k_set_flag_m5), kFlag}, {at(&k_zero_f32_m5), kZero}, {at(&k_ln_m5), kLn}, {at(&k_gemv_bf16_dual_m5), kDual},
        {at(&k_kvstore_paged_m5), kKeep}, {at(&k_idx_score_paged_m5), kScore}, {at(&k_idx_select_paged_m5), kSelect}, {at(&k_attn_paged_m5), kAttend}, {at(&k_rms_m5), kRms}, {at(&k_nudge_m5), kNudge},
        {at(&k_commit_dsa_all_m5), kKeepKeys}, {at(&k_patch_table_m5), kPatch}, {at(&k_m5_head_argmax4), kArgmax}, {at(&k_m5_head_gmax), kGmax},
        {at(&forge::ops::k_scout_tally), kTally}, {at(&forge::ops::k_scout_trim), kTrim}, {at(&k_m5_head_cand), kCandidates},
        {at(&forge::ops::k_scout_x), kScoutX}, {at(&forge::ops::k_scout_scan<B>), kScoutScan}, {at(&forge::ops::k_scout_bar), kScoutBar}, {at(&forge::ops::k_scout_exact<kDim>), kScoutExact},
        {at(&forge::ops::k_active_columns<B>), kActive},
        {at(&k_idx_zero_m5), kIdxZero}, {at(&k_idx_score_multi_m5), kIdxScoreMulti}, {at(&k_idx_pick_byte_m5), kIdxPickByte},
        {at(&k_idx_hist_byte_m5), kIdxHistByte}, {at(&k_idx_band_filter_m5), kIdxBandFilter}, {at(&k_idx_finish_m5), kIdxFinish}};
    if (B == 1) all.insert(all.end(), {{at(&k_add_m5), kAdd}, {at(&k_hot_pick_m5), kHotPick}, {at(&k_hot_pick_scout_m5), kHotPickScout}});
    return all;
}
inline int step_jobs(u32 op, int blocks, int threads, int rows) {
    const int jobs = (blocks * threads + 255) / 256;
    return op == kUp ? up_jobs(rows) : op == kMid ? mid_jobs(rows) : jobs;
}
#endif

}
