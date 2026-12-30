#include "qwen4_prog.cuh"
#include "indexer.cuh"
#include "chunk.cuh"
#include "block.cuh"
#include "reader.cuh"
#include "slabs.hpp"
#include "trunk.hpp"
#include "handover.cuh"
#include "../../../mem/card_memory.hpp"
#include "../../pack_file.hpp"
#include "../../relay.hpp"
#if defined(FORGE_HIP_BUILD_DLL) && !defined(FORGE_LANES)
#define FORGE_WHOLE 1
#include "whole.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#include <immintrin.h>
#endif

namespace forge::qwen4 {

constexpr char PACK_MAGIC[8] = {'Q', 'W', 'E', 'N', '4', 'F', '0', '1'};
constexpr int RELAY_RING = 32, GATHER_SITE = LAYERS * 4, HIST_SITE = GATHER_SITE + 16, TAP_SITE = GATHER_SITE + RELAY_RING, HEAD_SITE = TAP_SITE + 5 * RELAY_RING, PICK_SITE = HEAD_SITE + RELAY_RING + 8;
constexpr u32 RELAY_SITES = PICK_SITE + LAYERS * 4;
static_assert(GATHER_SITE % RELAY_RING == 0 && PICK_SITE % RELAY_RING == 8);
constexpr int MAX_HEAD = 2, HOST_SLOTS = 6;
[[maybe_unused]] constexpr int SLOTS = 3;
constexpr size_t RELAY_MAX_BYTES = (size_t) TWIN_WIRE_WORDS * 4;
constexpr int HALF_WIRE_WORDS = TWIN_WIRE_WORDS / 2, NARROW = 64;
[[maybe_unused]] constexpr size_t LEG_BYTES = (size_t) HALF_WIRE_WORDS * 4 * (TILES / 2);
constexpr int SHARE = TILES / 2 * B, IDX_LEG = TILES / 4;
static_assert(HALF_WIRE_WORDS >= B * IMAGE && SHARE >= 2 * NARROW * B);
constexpr u32 HEAD_HUB = 124160;
constexpr u32 HEAD_TWIN = V_ALL - HEAD_HUB;
static_assert(HEAD_HUB == HEAD_TWIN && HEAD_HUB + HEAD_TWIN == V_ALL);
static_assert(RELAY_MAX_BYTES == 32 * 1024);
#ifndef FORGE_LANES
static_assert(RELAY_MAX_BYTES == tp::kTaggedLimit);
#endif

struct PackHeader {
    char magic[8];
    u64 version;
    u64 layers;
    u64 hub;
    u64 has_trunk;
    u64 expert_start;
    u64 expert_count;
    u64 head_start;
    u64 head_count;
    u64 h;
    u64 f;
    u64 ne;
    u64 k;
    u64 hc;
    u64 hc_lr;
    u64 vocab;
    u64 pad;
    u64 extra[15];
};
static_assert(sizeof(PackHeader) == 256);

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

#ifdef FORGE_HIP_BUILD_DLL
#define QWEN_SAY(...) std::fprintf(stderr, __VA_ARGS__)
#else
#define QWEN_SAY(...) std::printf(__VA_ARGS__)
#endif

[[noreturn]] void quit(const char* what, int code = 2) {
#if defined(FORGE_HIP_BUILD_DLL) && !defined(__HIP_DEVICE_COMPILE__)
    throw std::runtime_error(what);
#endif
    std::printf("STOPPED: %s\n", what);
    std::fflush(stdout);
    std::_Exit(code);
}

struct Watch {
    std::atomic<const char*> stage{"start"};
    std::atomic<int> step{0};
    std::atomic<double> until{1e300};
    void at(const char* name, int i, double limit) {
        stage = name;
        step = i;
        until = seconds() + limit;
    }
    void start() {
        std::thread([this] {
            for (;; std::this_thread::sleep_for(std::chrono::milliseconds(50)))
                if (seconds() > until) {
                    std::printf("stuck in: %s %d\n", stage.load(), step.load());
                    quit("a step took too long", 5);
                }
        }).detach();
    }
} watch;

#ifndef FORGE_LANES
void ok(hipError_t e) {
    if (e != hipSuccess) quit(hipGetErrorName(e));
}
[[maybe_unused]] static const bool unpacked = (arena::habit = {0, 0}, true);
#endif
using Memory = CardMemory<MemoryRules{(size_t) 4 << 20, true}>;

struct LayerWeights {
    const unsigned short *ple_key = nullptr, *ple_value = nullptr, *ple_conv1d = nullptr;
    const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    const uint8_t *hc_attn_down = nullptr, *hc_attn_up = nullptr, *hc_attn_inject = nullptr;
    const uint8_t *hc_ffn_down = nullptr, *hc_ffn_up = nullptr, *hc_ffn_inject = nullptr;
    const uint8_t *gdn_qkv = nullptr, *gdn_z = nullptr, *gdn_alpha = nullptr, *gdn_beta = nullptr, *gdn_out = nullptr;
    const float *gdn_taps = nullptr, *gdn_dt = nullptr, *gdn_rate = nullptr, *gdn_gamma = nullptr;
    const uint8_t *qsa_q = nullptr, *qsa_k = nullptr, *qsa_v = nullptr, *qsa_o = nullptr;
    const float *qsa_qn = nullptr, *qsa_kn = nullptr;
    const float *router = nullptr, *shared_gate = nullptr;
    const unsigned short *router16 = nullptr, *shared_gate16 = nullptr;
    const uint8_t *router8 = nullptr, *idx8 = nullptr;
    Cut qkv_cut, z_cut, out_cut;
    const uint8_t *shared_up = nullptr, *shared_up2 = nullptr, *shared_down = nullptr;
    const u32 *plane_a = nullptr, *plane_b = nullptr, *where = nullptr;
    const float* fix[2] = {};
    float *gdn_state = nullptr, *gdn_past = nullptr, *gdn_logd = nullptr, *gdn_logc = nullptr;
    u32 *gdn_half = nullptr, *gdn_logk = nullptr;
    u32 *kv_k = nullptr, *kv_v = nullptr;
    float *kv_meta = nullptr;
    const float *idx_kn = nullptr, *idx_qn = nullptr;
    const u32 *idx_w = nullptr;
    Half* idx_rows = nullptr;
    u32* idx_keys = nullptr;
    float* idx_scale = nullptr;
};

static bool g_prog_hc = false;
static bool g_prog_gdn = false;
static bool g_prog_qsa = true;
static bool g_prog_moe = false;
static bool g_down_coop = true;
static bool g_moe_coal = true;
static bool g_hc_fuse = false;
static bool g_fold_coal = true;
static bool g_proj_r2 = true;
static bool g_f32_vec = true;
static bool g_chunk = false;
static bool g_wide = true;
static std::string g_leap, g_fix;
static bool g_native = false;
static int g_hub_experts = 110;
static double g_hub_share = .42;
static int g_attn_teams = 20;
static bool g_eight = true;
static bool g_half_stage = true;
static bool g_router8 = true;
static bool g_index8 = true;
static bool g_weave = true;
[[maybe_unused]] constexpr u32 COMBINE_PIECES = 5, DOWN_PIECES = 5, INJECT_PIECES = 1;

[[maybe_unused]] static void read_settings() {
    const auto word = [](const char* name) {
        const char* v = std::getenv(name);
        return std::string(v ? v : "");
    };
    g_leap = word("FORGE_LEAP");
    g_fix = word("FORGE_FIX");
    g_native = word("FORGE_TRUNK") == "1" && !g_leap.empty();
    if (const std::string v = word("FORGE_HUB_EXPERTS"); !v.empty()) g_hub_experts = std::atoi(v.c_str());
    g_eight = word("FORGE_QWEN_EIGHT") != "0";
    g_half_stage = word("FORGE_QWEN_STAGE16") != "0";
    g_router8 = word("FORGE_QWEN_ROUTER8") != "0";
    g_index8 = word("FORGE_QWEN_INDEX8") != "0";
    g_weave = word("FORGE_QWEN_WEAVE") != "0";
    if (const std::string v = word("FORGE_HUB_SHARE"); !v.empty()) g_hub_share = std::atof(v.c_str());
}

static bool env_flag(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return v[0] != '0';
}

enum Phase { kMixing, kAttending, kExperts, kWords, kPhases };

struct Side {
    Memory mem;
    Launch run;
    bool hub = false, has_trunk = false, tp_trunk = false, native = false, beside = false, roomy = false;
    u32 expert_start = 0, expert_count = 0, most_experts = 0, head_start = 0, head_count = 0;
    std::vector<LayerWeights> layer;
    const float* out_hc_norm = nullptr;
    const uint8_t *out_hc_down = nullptr, *out_hc_up = nullptr, *head = nullptr;

    float *res = nullptr, *xn = nullptr, *lo = nullptr, *gate = nullptr, *mixed = nullptr, *inject = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_qry = nullptr, *ple_val = nullptr, *ple_gated = nullptr, *ple_ng = nullptr, *ple_hist = nullptr;
    u32 *hc_qx = nullptr, *hc_fx = nullptr, *lo_qx = nullptr, *lo_fx = nullptr;
    float *hc_qs = nullptr, *hc_fs = nullptr, *hc_sc = nullptr, *lo_qs = nullptr, *lo_fs = nullptr, *lo_sc = nullptr;
    u32 *h_qx = nullptr, *h_fx = nullptr, *a_qx = nullptr, *a_fx = nullptr, *f_qx = nullptr, *f_fx = nullptr;
    float *h_qs = nullptr, *h_fs = nullptr, *h_sc = nullptr, *a_qs = nullptr, *a_fs = nullptr, *a_sc = nullptr, *f_qs = nullptr, *f_fs = nullptr, *f_sc = nullptr;
    float *gdn_raw = nullptr, *gdn_z = nullptr, *gdn_alpha = nullptr, *gdn_beta = nullptr, *gdn_ab = nullptr, *gdn_mixer = nullptr, *gdn_y = nullptr;
    float *gdn_qk = nullptr, *gdn_val = nullptr, *gdn_read = nullptr, *gdn_gram = nullptr, *gdn_gates = nullptr;
    u32 *rd_image = nullptr, *rd_mixer = nullptr, *rd_wide = nullptr, *rd_low = nullptr, *rd_glu = nullptr;
    u32 *rd_head = nullptr, *rd_runs = nullptr, *rd_member = nullptr, *rd_slot = nullptr, *rd_hid = nullptr;
    float *rd_parts = nullptr, *rd_inject = nullptr, *rd_stage = nullptr, *rd_tap = nullptr;
    Half *rd_own = nullptr, *rd_give = nullptr, *rd_take = nullptr;
    u32 *fine_give = nullptr, *fine_take = nullptr;
    float *qsa_qfull = nullptr, *qsa_k = nullptr, *qsa_v = nullptr, *qsa_qf = nullptr, *qsa_part = nullptr, *qsa_o = nullptr, *ones = nullptr;
    float2 *qsa_zr = nullptr;
    u32 *qsa_q = nullptr, *qsa_pos = nullptr, *qsa_slot = nullptr, *qsa_anc = nullptr, *qsa_list = nullptr;
    int *qsa_lo = nullptr, *qsa_hi = nullptr;
    PageRef *qsa_refs = nullptr;
    u64 *rope_inc = nullptr;
    bool indexed = false;
    float *idx_raw = nullptr, *idx_scores = nullptr;
    u32* idx_q = nullptr;
    u32 *idx_blocks = nullptr, *idx_list = nullptr;
    float *logits = nullptr, *sg = nullptr, *gate_up = nullptr, *sh_out = nullptr, *peer_partial = nullptr, *head_part = nullptr;
    u32 *pick = nullptr;
    float *weight = nullptr;
    PlanHead* plan_head = nullptr;
    PlaneCall* plan_calls = nullptr;
    u32 *plan_cold = nullptr, *hf = nullptr;
    float *stage = nullptr, *gain = nullptr, *hs = nullptr, *hn = nullptr, *hid = nullptr, *partial = nullptr;
    u32 *wire_tx = nullptr, *wire_rx = nullptr;
    u32 *prog_buf = nullptr, *step = nullptr;
    u32 prog_ph_cur = 0u;
    int last_tiles = 1, head_keep = 0, at = 0;
    struct Kept {
        float *res = nullptr, *mixed = nullptr, *inject = nullptr, *ple_emb = nullptr, *sg = nullptr, *sh_out = nullptr;
        u32 *rd_image = nullptr, *fine_give = nullptr, *step = nullptr;
        Half* rd_own = nullptr;
    } second;
    void turn_over() {
        std::swap(res, second.res);
        std::swap(mixed, second.mixed);
        std::swap(inject, second.inject);
        std::swap(ple_emb, second.ple_emb);
        std::swap(sg, second.sg);
        std::swap(sh_out, second.sh_out);
        std::swap(rd_image, second.rd_image);
        std::swap(fine_give, second.fine_give);
        std::swap(step, second.step);
        std::swap(rd_own, second.rd_own);
    }
    bool defer = false;
    int *best_id = nullptr, *some_count = nullptr, *some_id = nullptr;
    float *best_value = nullptr, *most = nullptr, *bar = nullptr, *some_value = nullptr;
    u32 *h_done_flag = nullptr, *d_done_flag = nullptr;
    u32 done_seq = 0u;
    Chain<B>* chain = nullptr;
    u32 *stamps = nullptr, *clock = nullptr;
    std::vector<const char*> marks;
#ifndef FORGE_LANES
    struct Parcel {
        const u32* payload = nullptr;
        tp::V *tx = nullptr, *rx_stop = nullptr;
        u32* ledger = nullptr;
        u32 read = 0, tag = 0, site = 0, words = 0, flags = 0, sent = 0;
    } parcel;
    u32 ration = 0;
#endif
    size_t leased[kPhases] = {};
    std::vector<std::function<void(uint8_t*)>> leases;

#ifdef FORGE_LANES
    static constexpr size_t ROOM_STEP = 256, ROOM_BLOCK = 1;
#else
    static constexpr size_t ROOM_STEP = 4096, ROOM_BLOCK = (size_t) 96 << 20;
#endif
    static constexpr size_t ROOM_CLEAR = (size_t) 4 << 20;
    struct Tenant {
        std::function<void(uint8_t*)> seat;
        std::function<size_t(int, int)> bytes;
    };
    std::vector<Tenant> tenants;
    std::vector<uint8_t*> room;
    size_t room_bytes = 0;
    int room_upto = 0;

    template <class T> void lodge(T*& p, size_t n) {
        if (!roomy) p = mem.get<T>(n);
        else if (n) tenants.push_back({[&p](uint8_t* at) { p = (T*) at; }, [n](int, int) { return n * sizeof(T); }});
    }
    void layout_room(int from, int upto, std::vector<size_t>& size, std::vector<size_t>& clear, std::vector<size_t>& at, std::vector<size_t>& in) const {
        size.assign(1, 0);
        clear.assign(1, 0);
        at.assign(tenants.size(), 0);
        in.assign(tenants.size(), 0);
        std::vector<size_t> bytes(tenants.size());
        for (size_t i = 0; i < tenants.size(); ++i) bytes[i] = tenants[i].bytes(from, upto);
        for (const bool little : {true, false})
            for (size_t i = 0; i < tenants.size(); ++i) {
                if ((bytes[i] < ROOM_CLEAR) != little) continue;
                if (size.back() >= ROOM_BLOCK) size.push_back(0), clear.push_back(0);
                in[i] = size.size() - 1;
                at[i] = size.back();
                size.back() += (bytes[i] + ROOM_STEP - 1) / ROOM_STEP * ROOM_STEP;
                if (little) clear.back() = size.back();
            }
        if (const size_t end = size.size() - 1; end && size[end] < ROOM_BLOCK) {
            for (size_t i = 0; i < tenants.size(); ++i)
                if (in[i] == end) at[i] += size[end - 1], --in[i];
            if (clear[end]) clear[end - 1] = size[end - 1] + clear[end];
            size[end - 1] += size[end];
            size.pop_back();
            clear.pop_back();
        }
        if (!size.back()) size.clear(), clear.clear();
    }
    size_t plan_room_bytes(int from, int upto) const {
        std::vector<size_t> size, clear, at, in;
        layout_room(from, upto, size, clear, at, in);
        size_t total = 0;
        for (size_t b : size) total += b;
        return total;
    }
    bool open_room(int from, int upto) {
        std::vector<size_t> size, clear, at, in;
        layout_room(from, upto, size, clear, at, in);
        room_bytes = 0;
        for (size_t b = 0; b < size.size(); ++b) {
            uint8_t* const p = mem.open(size[b]);
            if (!p) {
                close_room();
                return false;
            }
            room.push_back(p);
            room_bytes += size[b];
            if (clear[b]) mem.zero(p, clear[b]);
        }
        for (size_t i = 0; i < tenants.size(); ++i) tenants[i].seat(room.empty() ? nullptr : room[in[i]] + at[i]);
        room_upto = upto;
        return true;
    }
    void close_room() {
        for (const Tenant& t : tenants) t.seat(nullptr);
        for (; !room.empty(); room.pop_back()) mem.shut(room.back());
        room_bytes = 0;
        room_upto = 0;
    }

    template <class T> void lease(Phase phase, T*& p, size_t n) {
        if (!beside && !roomy) {
            p = mem.get<T>(n);
            return;
        }
        const size_t at = leased[phase];
        leased[phase] += (n * sizeof(T) + 255) / 256 * 256;
        leases.push_back([&p, at](uint8_t* base) { p = base ? (T*) (base + at) : nullptr; });
    }
    void open_leases() {
        if (leases.empty()) return;
        const size_t bytes = *std::max_element(leased, leased + kPhases);
        const auto seat = [gives = std::exchange(leases, {})](uint8_t* base) {
            for (const auto& give : gives) give(base);
        };
        if (roomy) tenants.push_back({seat, [bytes](int, int) { return bytes; }});
        else seat(mem.get<uint8_t>(bytes));
    }

    u32* next_ph(u32 n) {
        if (prog_ph_cur + n > (u32) kProgPhSlots) quit("prog_ph overflow");
        u32* p = prog_buf + 16 + (size_t) prog_ph_cur * 16u;
        prog_ph_cur += n;
        return p;
    }

    template <class... A> void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        mem.here();
        run(blocks, threads, kernel, args...);
    }
    void mark(const char* name) {
#ifndef FORGE_LANES
        if (!stamps) return;
        const int saved = run.batches;
        run.batches = 1;
        go(1, 32, k_stamp, stamps + marks.size());
        run.batches = saved;
        marks.push_back(name);
#else
        (void) name;
#endif
    }
};

struct Pack : PackFile<Memory> {
    bool skip = false;
    explicit Pack(const std::string& path) : PackFile(path, quit) {}
    template <class T> T* load(Memory& m, size_t n) {
        if (!skip) return PackFile<Memory>::template load<T>(m, n);
        pass_by(n * sizeof(T));
        return nullptr;
    }
    PackHeader header() {
        PackHeader h{};
        char* p = (char*) &h;
        for (size_t done = 0; done < sizeof(h);) {
            if (!more()) quit("the pack file header is short");
            const size_t part = std::min(left, sizeof(h) - done);
            std::memcpy(p + done, host[now].data() + at, part);
            done += part;
            at += part;
            left -= part;
        }
        if (std::memcmp(h.magic, PACK_MAGIC, 8) != 0 || h.version != 1) quit("not a QWEN4F01 pack file");
        if (h.h != H || h.f != F || h.ne != NE || h.k != K || h.hc != HC || h.hc_lr != HC_LR || h.vocab != V_ALL)
            quit("pack file dimensions do not match Qwen4 35B-A3B");
        if (h.extra[1] != 1)
            quit("pack predates GDN key-head pairing (extra[1] != 1); repack with real_qwen.py");
        return h;
    }
    void pass_by(size_t bytes) {
        while (bytes) {
            if (!more()) quit("the weight file is short");
            const size_t part = std::min(left, bytes);
            bytes -= part;
            at += part;
            left -= part;
        }
    }
};

static int room_pages(int upto) { return std::min(QSA_MAX_PAGES, (upto + kPage - 1) / kPage + 1); }

template <class T, class F> static void lodge_layer(Side& s, LayerWeights& w, int l, T* LayerWeights::* to, size_t most, F words) {
    if (!s.roomy) w.*to = s.mem.get<T>(most);
    else s.tenants.push_back({[&s, l, to](uint8_t* at) { s.layer[(size_t) l].*to = (T*) at; }, [words](int, int upto) { return words(upto) * sizeof(T); }});
}
template <class T> static void lodge_layer(Side& s, LayerWeights& w, int l, T* LayerWeights::* to, size_t n) {
    lodge_layer(s, w, l, to, n, [n](int) { return n; });
}

static void own_state(Side& s, LayerWeights& w, int l) {
    Memory& m = s.mem;
    if (l % 4 != 3) {
        lodge_layer(s, w, l, &LayerWeights::gdn_state, s.tp_trunk ? DeltaHalf::state_words() : DeltaD::state_words());
        lodge_layer(s, w, l, &LayerWeights::gdn_past, s.tp_trunk ? DeltaHalf::past_words() : DeltaD::past_words());
        lodge_layer(s, w, l, &LayerWeights::gdn_half, s.tp_trunk ? DeltaHalf::half_words() : DeltaD::half_words());
        if (s.beside) return;
        w.gdn_logd = m.get<float>(s.tp_trunk ? DeltaHalf::log_delta_words() : DeltaD::log_delta_words());
        w.gdn_logc = m.get<float>((size_t) (s.tp_trunk ? DeltaHalf::VH : DeltaD::VH) * DeltaD::LOG);
        w.gdn_logk = m.get<u32>(s.tp_trunk ? DeltaHalf::log_key_words() : DeltaD::log_key_words());
    } else {
        const bool half = s.tp_trunk;
        const auto keys = [half](int pages) { return half ? AttnHalf::key_words(pages) : AttnS::key_words(pages); };
        const auto values = [half](int pages) { return half ? AttnHalf::value_words(pages) : AttnS::value_words(pages); };
        const auto meta = [half](int pages) { return half ? AttnHalf::meta_words(pages) : AttnS::meta_words(pages); };
        lodge_layer(s, w, l, &LayerWeights::kv_k, keys(QSA_MAX_PAGES), [keys](int upto) { return keys(room_pages(upto)); });
        lodge_layer(s, w, l, &LayerWeights::kv_v, values(QSA_MAX_PAGES), [values](int upto) { return values(room_pages(upto)); });
        lodge_layer(s, w, l, &LayerWeights::kv_meta, meta(QSA_MAX_PAGES), [meta](int upto) { return meta(room_pages(upto)); });
    }
}

static void alloc_common(Side& s, int layers) {
    Memory& m = s.mem;
    const size_t few = s.beside ? 0 : NARROW, some = s.beside ? 0 : PLAIN_TILES;
    s.h_qx = m.get<u32>(few * (H / 4 * B));
    s.h_fx = m.get<u32>(few * (H / 4 * B));
    s.h_qs = m.get<float>(few * (H / 256 * B));
    s.h_fs = m.get<float>(few * (H / 32 * B));
    s.h_sc = m.get<float>(few * (B));
    s.lodge(s.pick, (size_t) SHARE * K);
    s.lodge(s.weight, (size_t) SHARE * K);
    s.plan_head = m.get<PlanHead>(few * (1));
    s.plan_calls = m.get<PlaneCall>(few * (N_PICKS));
    s.plan_cold = m.get<u32>(few * (2 * N_PICKS));
    s.hf = m.get<u32>(some * ((size_t) N_PICKS * B * (F / 4)));
    s.gain = m.get<float>(few * ((size_t) N_PICKS * B));
    s.hs = m.get<float>(few * ((size_t) N_PICKS * B * (F / 32)));
    s.hn = m.get<float>(few * ((size_t) N_PICKS * B));
    s.hid = m.get<float>(some * ((size_t) N_PICKS * B * QwenMoE::UP));
    s.stage = m.get<float>(some * N_PICKS * B * H);
    if (g_wide && s.tp_trunk) {
        constexpr size_t rows = (size_t) TILES * B, half = SHARE;
        s.lodge(s.rd_image, rows * IMAGE);
        s.lodge(s.rd_mixer, rows * IMAGE);
        s.lodge(s.rd_head, 4);
        s.lodge(s.rd_runs, (size_t) most_runs((int) rows, (int) s.most_experts) * 4);
        s.lodge(s.rd_member, rows * K + 8);
        s.lodge(s.rd_slot, rows * K);
        s.lease(kExperts, s.rd_hid, rows * K * HID_IMAGE);
        s.lease(kExperts, s.rd_stage, rows * K * H);
        s.lodge(s.rd_wide, half * (image_bytes(HC_DIM, 64) / 4));
        s.lodge(s.rd_low, half * LOW_IMAGE);
        s.lodge(s.rd_glu, half * GLU_IMAGE);
        s.lodge(s.rd_parts, half * (HC_DIM / H) * HC_LR);
        s.lodge(s.rd_inject, half * (HC_DIM / H) * HC);
        s.lodge(s.rd_tap, half * H * (s.hub ? 1 : 5));
        for (Half** p : {&s.rd_own, &s.rd_give, &s.rd_take}) s.lodge(*p, half * H);
        for (u32** p : {&s.fine_give, &s.fine_take}) s.lodge(*p, half * FINE);
        if (s.beside) {
            Side::Kept& o = s.second;
            s.lodge(o.res, half * HC_DIM);
            s.lodge(o.mixed, half * H);
            s.lodge(o.inject, half * HC);
            s.lodge(o.ple_emb, half * H);
            s.lodge(o.sg, half);
            s.lodge(o.sh_out, half * H / 2);
            s.lodge(o.rd_image, rows * IMAGE);
            s.lodge(o.fine_give, half * FINE);
            s.lodge(o.rd_own, half * H);
            s.lodge(o.step, STEP_WORDS);
        }
    }
    s.partial = m.get<float>(few * ((size_t) B * H));
    s.wire_tx = m.get<u32>(few * (RELAY_MAX_BYTES / 4));
    s.wire_rx = m.get<u32>(few * (RELAY_MAX_BYTES / 4));
    s.prog_buf = m.get<u32>(kProgBufWords);
    if (layers == LAYERS) s.lodge(s.head_part, MAX_HEAD * ((size_t) B * s.head_count));
    if (s.has_trunk || s.tp_trunk) {
        const int gdn_a = s.tp_trunk ? GDN_A_HALF : GDN_A;
        const int gdn_row = s.tp_trunk ? DeltaHalf::ROW : DeltaD::ROW;
        const int gdn_vh = s.tp_trunk ? DeltaHalf::VH : DeltaD::VH;
        const int qsa_qfull = s.tp_trunk ? QSA_QFULL_HALF : QSA_QFULL;
        const int qsa_kv = s.tp_trunk ? QSA_KV_HALF : QSA_KV;
        const int qsa_qh = s.tp_trunk ? (QSA_QH / 2) : QSA_QH;
        s.a_qx = m.get<u32>(few * (gdn_a / 4 * B));
        s.a_fx = m.get<u32>(few * (gdn_a / 4 * B));
        s.a_qs = m.get<float>(few * (gdn_a / 256 * B));
        s.a_fs = m.get<float>(few * (gdn_a / 32 * B));
        s.a_sc = m.get<float>(few * (B));
        s.lease(kMixing, s.gdn_raw, TILES * ((size_t) B * gdn_row));
        s.lease(kMixing, s.gdn_z, TILES * ((size_t) B * gdn_a));
        s.gdn_alpha = m.get<float>(few * ((size_t) B * gdn_vh));
        s.gdn_beta = m.get<float>(few * ((size_t) B * gdn_vh));
        s.lease(kMixing, s.gdn_ab, TILES * ((size_t) B * 2 * gdn_vh));
        s.lodge(s.gdn_mixer, TILES * ((size_t) B * gdn_a));
        s.gdn_y = m.get<float>(few * ((size_t) B * H));
        if ((g_chunk || g_wide) && s.tp_trunk) {
            s.lease(kMixing, s.gdn_qk, (size_t) TILES * B * 2 * DeltaHalf::KH * DeltaHalf::S);
            s.lease(kMixing, s.gdn_val, (size_t) TILES * B * GDN_A_HALF);
            s.lease(kMixing, s.gdn_read, (size_t) TILES * B * GDN_A_HALF);
            s.lease(kMixing, s.gdn_gram, (size_t) run_blocks(TILES * B) * DeltaHalf::KH * GRAM);
            s.lease(kMixing, s.gdn_gates, (size_t) run_blocks(TILES * B) * DeltaHalf::VH * GATES);
        }
        s.lease(kAttending, s.qsa_qfull, TILES * ((size_t) B * qsa_qfull));
        s.lease(kAttending, s.qsa_k, TILES * ((size_t) B * qsa_kv));
        s.lease(kAttending, s.qsa_v, TILES * ((size_t) B * qsa_kv));
        s.lease(kAttending, s.qsa_q, TILES * ((size_t) B * qsa_qh * AttnS::QD));
        s.lease(kAttending, s.qsa_qf, TILES * ((size_t) B * qsa_qh));
        s.lease(kAttending, s.qsa_part, TILES * ((size_t) B * qsa_qh * QSA_HD));
        s.lease(kAttending, s.qsa_zr, TILES * ((size_t) B * qsa_qh));
        s.qsa_o = m.get<float>(few * ((size_t) B * H));
        s.ones = m.get<float>(TILES * (B));
        s.lodge(s.qsa_pos, TILES * (B * AXES));
        s.lodge(s.qsa_slot, TILES * (B));
        s.lodge(s.qsa_lo, TILES * (B));
        s.lodge(s.qsa_hi, TILES * (B));
        s.lodge(s.qsa_anc, TILES * (B));
        s.lodge(s.qsa_refs, TILES * (QSA_MAX_PAGES + 1));
        s.lodge(s.qsa_list, TILES * (2));
        u64 inc[QSA_ROT / 2];
        rope_table(inc, QSA_ROT, (double) QSA_ROPE_THETA);
        s.rope_inc = m.get<u64>(QSA_ROT / 2);
        m.put(s.rope_inc, inc, sizeof(inc));
        float ones_h[TILES * B];
        std::fill_n(ones_h, TILES * B, 1.f);
        m.put(s.ones, ones_h, sizeof(ones_h));
        Chain<B> ch;
        s.chain = m.get<Chain<B>>(1);
        m.put(s.chain, &ch, sizeof(ch));
    }
    if (!s.has_trunk && !(g_wide && s.tp_trunk)) return;
    s.lodge(s.res, (size_t) (s.has_trunk && !s.beside ? TILES * B : SHARE) * HC_DIM);
    s.lodge(s.xn, (size_t) SHARE * HC_DIM / 2);
    s.lodge(s.ple_emb, (size_t) SHARE * H);
    s.lease(kWords, s.ple_key, (size_t) SHARE * HC_DIM);
    s.lease(kWords, s.ple_val, (size_t) SHARE * H);
    s.lease(kWords, s.ple_ng, (size_t) SHARE * HC_DIM);
    s.lodge(s.ple_hist, (size_t) PLE_HIST * HC_DIM);
    s.lodge(s.logits, (size_t) SHARE * NE);
    s.lodge(s.sg, SHARE);
    s.lodge(s.gate_up, (size_t) SHARE * 2 * F);
    s.lodge(s.mixed, (size_t) SHARE * H);
    s.lodge(s.inject, (size_t) SHARE * HC);
    s.lodge(s.gate, (size_t) SHARE * HC_DIM / 2);
    s.lodge(s.sh_out, (size_t) SHARE * H / 2);
    if (!s.has_trunk) return;
    s.lo = m.get<float>(few * ((size_t) B * HC_LR));
    s.hc_qx = m.get<u32>(few * (HC_DIM / 4 * B));
    s.hc_fx = m.get<u32>(few * (HC_DIM / 4 * B));
    s.hc_qs = m.get<float>(few * (HC_DIM / 256 * B));
    s.hc_fs = m.get<float>(few * (HC_DIM / 32 * B));
    s.hc_sc = m.get<float>(few * (B));
    s.lo_qx = m.get<u32>(few * (HC_LR / 4 * B));
    s.lo_fx = m.get<u32>(few * (HC_LR / 4 * B));
    s.lo_qs = m.get<float>(few * (HC_LR / 256 * B));
    s.lo_fs = m.get<float>(few * (HC_LR / 32 * B));
    s.lo_sc = m.get<float>(few * (B));
    s.ple_qry = m.get<float>(few * ((size_t) B * HC_DIM));
    s.ple_gated = m.get<float>(few * ((size_t) B * HC_DIM));
    s.f_qx = m.get<u32>(few * (F / 4 * B));
    s.f_fx = m.get<u32>(few * (F / 4 * B));
    s.f_qs = m.get<float>(few * (F / 256 * B));
    s.f_fs = m.get<float>(few * (F / 32 * B));
    s.f_sc = m.get<float>(few * (B));
    s.peer_partial = m.get<float>(few * ((size_t) B * H));
}

static void load_side(Side& s, const std::string& path, int want_layers) {
    const double from = seconds();
    Pack in(path);
    const PackHeader hdr = in.header();
    if ((int) hdr.layers != want_layers) quit("pack file layer count does not match argument");
    s.hub = hdr.hub != 0;
    s.has_trunk = hdr.has_trunk != 0;
    s.tp_trunk = hdr.extra[0] != 0;
    s.expert_start = (u32) hdr.expert_start;
    s.expert_count = (u32) hdr.expert_count;
    s.most_experts = g_leap.empty() ? (int) s.expert_count : s.hub ? g_hub_experts : NE - g_hub_experts;
    s.head_start = (u32) hdr.head_start;
    s.head_count = (u32) hdr.head_count;
    Memory& m = s.mem;
    s.native = in.skip = g_native;
    s.layer.reserve(want_layers);
    for (int l = 0; l < want_layers; ++l) {
        watch.at(s.hub ? "loading hub layer" : "loading twin layer", l, 25);
        LayerWeights w{};
        if (s.has_trunk) {
            if (l == PLE_LAYER) {
                w.ple_key = in.load<unsigned short>(m, (size_t) HC_DIM * H);
                w.ple_value = in.load<unsigned short>(m, (size_t) H * H);
                w.ple_norm_key = in.load<float>(m, HC_DIM);
                w.ple_norm_query = in.load<float>(m, HC_DIM);
                w.ple_norm_conv = in.load<float>(m, HC_DIM);
                w.ple_conv1d = in.load<unsigned short>(m, (size_t) HC_DIM * 4);
            }
            w.hc_attn_norm = in.load<float>(m, HC_DIM);
            w.hc_attn_down = in.load<uint8_t>(m, (size_t) HC_LR * (HC_DIM / 32) * 34);
            w.hc_attn_up = in.load<uint8_t>(m, (size_t) HC_DIM * (HC_LR / 256) * 210);
            w.hc_attn_inject = in.load<uint8_t>(m, (size_t) HC * (HC_DIM / 32) * 34);
        }
        if (s.has_trunk || s.tp_trunk) {
            const int gdn_row = s.tp_trunk ? DeltaHalf::ROW : DeltaD::ROW;
            const int gdn_a = s.tp_trunk ? GDN_A_HALF : GDN_A;
            const int gdn_vh = s.tp_trunk ? DeltaHalf::VH : DeltaD::VH;
            const int qsa_qfull = s.tp_trunk ? QSA_QFULL_HALF : QSA_QFULL;
            const int qsa_kv = s.tp_trunk ? QSA_KV_HALF : QSA_KV;
            const int qsa_a = s.tp_trunk ? QSA_A_HALF : QSA_A;
            if (l % 4 != 3) {
                w.gdn_qkv = in.load<uint8_t>(m, (size_t) gdn_row * (H / 256) * 176);
                w.gdn_z = in.load<uint8_t>(m, (size_t) gdn_a * (H / 256) * 176);
                w.gdn_alpha = in.load<uint8_t>(m, (size_t) gdn_vh * (H / 32) * 34);
                w.gdn_beta = in.load<uint8_t>(m, (size_t) gdn_vh * (H / 32) * 34);
                w.gdn_taps = in.load<float>(m, (size_t) gdn_row * 4);
                w.gdn_dt = in.load<float>(m, gdn_vh);
                w.gdn_rate = in.load<float>(m, gdn_vh);
                w.gdn_gamma = in.load<float>(m, DeltaD::S);
                w.gdn_out = in.load<uint8_t>(m, (size_t) H * (gdn_a / 32) * 34);
            } else {
                w.qsa_q = in.load<uint8_t>(m, (size_t) qsa_qfull * (H / 32) * 34);
                w.qsa_k = in.load<uint8_t>(m, (size_t) qsa_kv * (H / 32) * 34);
                w.qsa_v = in.load<uint8_t>(m, (size_t) qsa_kv * (H / 32) * 34);
                w.qsa_qn = in.load<float>(m, QSA_HD);
                w.qsa_kn = in.load<float>(m, QSA_HD);
                w.qsa_o = in.load<uint8_t>(m, (size_t) H * (qsa_a / 32) * 34);
            }
            own_state(s, w, l);
        }
        if (s.has_trunk) {
            w.hc_ffn_norm = in.load<float>(m, HC_DIM);
            w.hc_ffn_down = in.load<uint8_t>(m, (size_t) HC_LR * (HC_DIM / 32) * 34);
            w.hc_ffn_up = in.load<uint8_t>(m, (size_t) HC_DIM * (HC_LR / 256) * 210);
            w.hc_ffn_inject = in.load<uint8_t>(m, (size_t) HC * (HC_DIM / 32) * 34);
            w.router = in.load<float>(m, (size_t) NE * H);
            w.shared_gate = in.load<float>(m, H);
            w.shared_up = in.load<uint8_t>(m, (size_t) (2 * F) * (H / 32) * 34);
            w.shared_down = in.load<uint8_t>(m, (size_t) H * (F / 32) * 34);
        }
        if (g_leap.empty()) {
            w.plane_a = in.load<u32>(m, (size_t) s.expert_count * (QwenMoE::A_BYTES / 4));
            w.plane_b = in.load<u32>(m, (size_t) s.expert_count * (QwenMoE::B_BYTES / 4));
        } else {
            in.pass_by((size_t) hdr.expert_count * (QwenMoE::A_BYTES + QwenMoE::B_BYTES));
        }
        u32 where_host[NE * 2];
        std::fill(where_host, where_host + NE * 2, kNotHeld);
        for (u32 i = 0; i < s.expert_count; ++i) {
            const u32 e = s.expert_start + i;
            where_host[e * 2] = i;
            where_host[e * 2 + 1] = i;
        }
        u32* where = m.get<u32>(NE * 2);
        m.put(where, where_host, sizeof(where_host));
        w.where = where;
        s.layer.push_back(w);
    }
    if (want_layers == LAYERS) {
        watch.at(s.hub ? "loading hub head" : "loading twin head", 0, 30);
        in.skip = false;
        if (s.has_trunk) {
            s.out_hc_norm = in.load<float>(m, HC_DIM);
            s.out_hc_down = in.load<uint8_t>(m, (size_t) HC_LR * (HC_DIM / 32) * 34);
            s.out_hc_up = in.load<uint8_t>(m, (size_t) HC_DIM * (HC_LR / 32) * 34);
        }
        s.head = in.load<uint8_t>(m, (size_t) s.head_count * (H / 256) * 210);
    }
    if (in.more()) quit("pack file trailing data", 2);
    alloc_common(s, want_layers);
    QWEN_SAY("%s pack loaded in %.2f s: %.2f waiting for the disk, %.2f copying to the card\n", s.hub ? "hub" : "twin", seconds() - from, in.reading, in.writing);
}

static void load_experts(Side* const (&side)[2], int layers) {
    const double from = seconds();
    const ExpertShare share = share_experts(g_leap, LAYERS, layers, NE, g_hub_experts, g_hub_share);
    uint8_t* base[2];
    for (int c = 0; c < 2; ++c) {
        Memory& m = side[c]->mem;
        base[c] = m.get<uint8_t>((size_t) layers * share.per[c] * RowExperts::BYTES);
        for (int l = 0; l < layers; ++l) {
            LayerWeights& w = side[c]->layer[l];
            u32 where[NE * 2];
            for (int e = 0; e < NE; ++e) where[e * 2] = where[e * 2 + 1] = (u32) share.slot[c][(size_t) l * NE + e];
            u32* to = m.get<u32>(NE * 2);
            m.put(to, where, sizeof(where));
            w.where = to;
            w.plane_a = (const u32*) base[c];
        }
    }
    read_experts_file(g_leap + "pack-gptq/", share, layers, NE, (size_t) RowExperts::UP_BYTES, (size_t) RowExperts::BYTES, [&](int c, int l, const char* blob, size_t bytes) {
        watch.at("loading experts", l, 25);
        side[c]->mem.put(base[c] + (size_t) l * bytes, blob, bytes);
    });
    QWEN_SAY("experts loaded in %.2f s\n", seconds() - from);
}

static void load_fix(Side* const (&side)[2], int layers, const std::string& path) {
    const std::vector<char> file = whole_file(path);
    constexpr size_t sites = (size_t) LAYERS * 2, table = 16 + sites * 4;
    const int* head = (const int*) file.data();
    if (file.size() != table + sites * FIX_WORDS * 4 || head[0] != 0x3155524C || head[1] != LAYERS || head[2] != H || head[3] != 2) quit("not a table of weight corrections");
    for (Side* s : side)
        for (int i = 0; i < layers * 2; ++i) {
            if (!head[4 + i]) continue;
            float* to = s->mem.get<float>(FIX_WORDS);
            s->mem.put(to, file.data() + table + (size_t) i * FIX_WORDS * 4, (size_t) FIX_WORDS * 4);
            s->layer[i / 2].fix[i % 2] = to;
        }
}

static void open_indexer(Side& s) {
    for (int l = 3; l < (int) s.layer.size(); l += 4) {
        lodge_layer(s, s.layer[l], l, &LayerWeights::idx_rows, (size_t) IDX_RING * IDX_D);
        lodge_layer(s, s.layer[l], l, &LayerWeights::idx_keys, (size_t) (IDX_BLOCKS + 1) * IDX_WORDS);
        lodge_layer(s, s.layer[l], l, &LayerWeights::idx_scale, (size_t) IDX_BLOCKS + 1);
    }
    s.lease(kAttending, s.idx_raw, (size_t) TILES * B * IDX_ROWS);
    s.lease(kAttending, s.idx_q, (size_t) TILES * IDX_ASKED);
    s.lease(kAttending, s.idx_scores, (size_t) IDX_LEG * B * IDX_BLOCKS);
    s.lease(kAttending, s.idx_blocks, (size_t) TILES * B * IDX_LIST);
    s.lease(kAttending, s.idx_list, TILES * B + 1);
    s.open_leases();
    s.indexed = true;
}

struct Lent {
    const void* (*weight)(const std::string&) = nullptr;
    const void* (*twin_gate)(int) = nullptr;
};

static void load_trunk(Side* const (&side)[2], int layers, const std::string& folder, Lent lent = {}) {
    struct Tensor {
        std::string name;
        std::vector<char> b;
    };
    constexpr int HANDS = 8;
    constexpr size_t ROW = (size_t) (H / 256) * RowsQ5K::BYTES, HC_BYTES = (size_t) HC_LR * (HC_DIM / 256) * RowsQ5K::BYTES;
    std::mutex filling[2];
    Slabs slabs[2];
    const auto load_layer = [&](TrunkFiles& files, int l) {
        watch.at("loading the trunk", l, 25);
        const std::string at = "blk." + std::to_string(l) + ".";
        const auto put = [&](Side& s, const std::vector<char>& b) {
            const std::lock_guard<std::mutex> alone(filling[&s == side[1]]);
            uint8_t* to = slabs[&s == side[1]].take(b.size(), [&](size_t n) { return s.mem.get<uint8_t>(n); });
            s.mem.put(to, b.data(), b.size());
            return to;
        };
        const auto whole = [&](int c, const Tensor& t) -> const void* {
            const void* there = !c && lent.weight && !t.name.empty() ? lent.weight(t.name) : nullptr;
            return there ? there : put(*side[c], t.b);
        };
        const auto each = [&](const Tensor& t, auto LayerWeights::* to) {
            for (int c = 0; c < 2; ++c) side[c]->layer[l].*to = (std::remove_reference_t<decltype(side[c]->layer[l].*to)>) whole(c, t);
        };
        const auto rows = [&](const Tensor& t, size_t row, int half, int runs, auto LayerWeights::* to, Cut LayerWeights::* cut, const void* on_twin = nullptr) {
            for (int c = 0; c < 2; ++c) {
                LayerWeights& w = side[c]->layer[l];
                const bool all = !c && cut;
                if (c && on_twin) {
                    w.*to = (std::remove_reference_t<decltype(w.*to)>) ((const uint8_t*) on_twin + (size_t) half * row);
                    w.*cut = Cut{half, 0, 0};
                    continue;
                }
                w.*to = (std::remove_reference_t<decltype(w.*to)>) (all ? whole(c, t) : put(*side[c], cut_out(t.b, row, c * half, half, 2 * half, runs)));
                if (all) w.*cut = Cut{half, 0, 0};
            }
        };
        const auto columns = [&](const Tensor& t, int run, int runs, auto LayerWeights::* to) {
            for (int c = 0; c < 2; ++c) {
                LayerWeights& w = side[c]->layer[l];
                w.*to = (const uint8_t*) (c ? put(*side[c], cut_out(t.b, RowsQ5K::BYTES, run, run, 2 * run, H * runs)) : whole(c, t));
                w.out_cut = c ? Cut{} : Cut{0, runs > 1 ? run : 0, 2 * run * runs};
            }
        };
        const auto five = [&](const char* name, size_t bytes) { return Tensor{at + name, files.blocks(at + name, bytes)}; };
        const auto plain = [&](const char* name, size_t bytes) { return Tensor{at + name, files.plain(at + name, bytes)}; };
        const auto eight = [&](const char* name, size_t values) { return Tensor{"", files.bytes_of_16(at + name, values)}; };
        each(plain("hc_attn_norm.weight", HC_DIM * 4), &LayerWeights::hc_attn_norm);
        each(five("hc_attn_down.weight", HC_BYTES), &LayerWeights::hc_attn_down);
        each(five("hc_attn_up.weight", HC_BYTES), &LayerWeights::hc_attn_up);
        each(eight("hc_attn_inject.weight", (size_t) HC * HC_DIM), &LayerWeights::hc_attn_inject);
        each(plain("hc_ffn_norm.weight", HC_DIM * 4), &LayerWeights::hc_ffn_norm);
        each(five("hc_ffn_down.weight", HC_BYTES), &LayerWeights::hc_ffn_down);
        each(five("hc_ffn_up.weight", HC_BYTES), &LayerWeights::hc_ffn_up);
        each(eight("hc_ffn_inject.weight", (size_t) HC * HC_DIM), &LayerWeights::hc_ffn_inject);
        if (g_router8) each(eight("ffn_gate_inp.weight", (size_t) NE * H), &LayerWeights::router8);
        else each(plain("ffn_gate_inp.weight", (size_t) NE * H * 2), &LayerWeights::router16);
        each(plain("ffn_gate_inp_shexp.weight", H * 2), &LayerWeights::shared_gate16);
        each(five("ffn_gate_shexp.weight", F * ROW), &LayerWeights::shared_up);
        each(five("ffn_up_shexp.weight", F * ROW), &LayerWeights::shared_up2);
        each(five("ffn_down_shexp.weight", F * ROW), &LayerWeights::shared_down);
        if (l == PLE_LAYER) {
            each(Tensor{at + "ple_key.weight", files.blocks(at + "ple_key.weight", (size_t) HC_DIM * (H / 256) * RowsQ4K::BYTES, ".k4")}, &LayerWeights::ple_key);
            each(five("ple_value.weight", H * ROW), &LayerWeights::ple_value);
            each(plain("ple_norm_key.weight", HC_DIM * 4), &LayerWeights::ple_norm_key);
            each(plain("ple_norm_query.weight", HC_DIM * 4), &LayerWeights::ple_norm_query);
            each(plain("ple_norm_conv.weight", HC_DIM * 4), &LayerWeights::ple_norm_conv);
            each(plain("ple_conv1d.weight", (size_t) HC_DIM * 4 * 2), &LayerWeights::ple_conv1d);
        }
        if (l % 4 != 3) {
            constexpr int HEADS = DeltaOwn::VH / 2, RUN = HEADS * DeltaOwn::S;
            rows(five("attn_qkv.weight", (size_t) 2 * DeltaOwn::ROW * ROW), ROW, RUN, DeltaOwn::ROW / RUN, &LayerWeights::gdn_qkv, &LayerWeights::qkv_cut);
            rows(five("attn_gate.weight", (size_t) GDN_A * ROW), ROW, RUN, 2, &LayerWeights::gdn_z, &LayerWeights::z_cut, lent.twin_gate ? lent.twin_gate(l) : nullptr);
            rows(eight("ssm_alpha.weight", (size_t) DeltaD::VH * H), (size_t) H / 32 * 34, HEADS, 2, &LayerWeights::gdn_alpha, nullptr);
            rows(eight("ssm_beta.weight", (size_t) DeltaD::VH * H), (size_t) H / 32 * 34, HEADS, 2, &LayerWeights::gdn_beta, nullptr);
            rows(plain("ssm_conv1d.weight", (size_t) DeltaD::ROW * 16), 16, RUN, DeltaOwn::ROW / RUN, &LayerWeights::gdn_taps, nullptr);
            rows(plain("ssm_dt.bias", DeltaD::VH * 4), 4, HEADS, 2, &LayerWeights::gdn_dt, nullptr);
            rows(plain("ssm_a", DeltaD::VH * 4), 4, HEADS, 2, &LayerWeights::gdn_rate, nullptr);
            each(plain("ssm_norm.weight", DeltaOwn::S * 4), &LayerWeights::gdn_gamma);
            columns(five("ssm_out.weight", (size_t) H * (GDN_A / 256) * RowsQ5K::BYTES), RUN / 256, 2, &LayerWeights::gdn_out);
        } else {
            rows(five("attn_q.weight", (size_t) QSA_QFULL * ROW), ROW, QSA_QFULL_HALF, 1, &LayerWeights::qsa_q, &LayerWeights::qkv_cut);
            rows(five("attn_k.weight", (size_t) QSA_KV * ROW), ROW, QSA_KV_HALF, 1, &LayerWeights::qsa_k, &LayerWeights::qkv_cut);
            rows(five("attn_v.weight", (size_t) QSA_KV * ROW), ROW, QSA_KV_HALF, 1, &LayerWeights::qsa_v, &LayerWeights::qkv_cut);
            for (Side* s : side) s->layer[l].qkv_cut = Cut{};
            each(plain("attn_q_norm.weight", QSA_HD * 4), &LayerWeights::qsa_qn);
            each(plain("attn_k_norm.weight", QSA_HD * 4), &LayerWeights::qsa_kn);
            columns(five("attn_output.weight", (size_t) H * (QSA_A / 256) * RowsQ5K::BYTES), QSA_A_HALF / 256, 1, &LayerWeights::qsa_o);
            Tensor pair{"", files.plain(at + "indexer.k_proj.weight", (size_t) IDX_D * H * 2)};
            const auto asks = files.plain(at + "indexer.q_proj.weight", (size_t) IDX_QH * IDX_D * H * 2);
            pair.b.insert(pair.b.end(), asks.begin(), asks.end());
            each(pair, &LayerWeights::idx_w);
            pair = eight("indexer.k_proj.weight", (size_t) IDX_D * H);
            const auto asks8 = eight("indexer.q_proj.weight", (size_t) IDX_QH * IDX_D * H).b;
            pair.b.insert(pair.b.end(), asks8.begin(), asks8.end());
            each(pair, &LayerWeights::idx8);
            each(plain("indexer.k_norm.weight", IDX_D * 4), &LayerWeights::idx_kn);
            each(plain("indexer.q_norm.weight", IDX_D * 4), &LayerWeights::idx_qn);
        }
    };
    std::atomic<int> next{0};
    std::vector<std::future<void>> hands;
    for (int i = 0; i < HANDS; ++i)
        hands.push_back(std::async(std::launch::async, [&] {
            TrunkFiles files(folder);
            for (int l; (l = next++) < layers;) load_layer(files, l);
        }));
    for (auto& h : hands) h.get();
    for (Side* s : side) open_indexer(*s);
}

static void lend_trunk(Side& from, Side& to) {
    std::vector<char> hold;
    const auto lend = [&](auto*& p, size_t n) {
        const size_t bytes = n * sizeof(*p);
        hold.resize(std::max(hold.size(), bytes));
        from.mem.take(hold.data(), p, bytes);
        auto* q = to.mem.get<std::remove_const_t<std::remove_pointer_t<std::decay_t<decltype(p)>>>>(n);
        to.mem.put(q, hold.data(), bytes);
        p = q;
    };
    constexpr size_t down = (size_t) HC_LR * (HC_DIM / 32) * 34, up = (size_t) HC_DIM * (HC_LR / 256) * 210, inject = (size_t) HC * (HC_DIM / 32) * 34;
    for (size_t l = 0; l < from.layer.size(); ++l) {
        watch.at("sharing the trunk weights", (int) l, 25);
        LayerWeights w = from.layer[l], &mine = to.layer[l];
        lend(mine.hc_attn_norm = w.hc_attn_norm, HC_DIM);
        lend(mine.hc_attn_down = w.hc_attn_down, down);
        lend(mine.hc_attn_up = w.hc_attn_up, up);
        lend(mine.hc_attn_inject = w.hc_attn_inject, inject);
        lend(mine.hc_ffn_norm = w.hc_ffn_norm, HC_DIM);
        lend(mine.hc_ffn_down = w.hc_ffn_down, down);
        lend(mine.hc_ffn_up = w.hc_ffn_up, up);
        lend(mine.hc_ffn_inject = w.hc_ffn_inject, inject);
        lend(mine.router = w.router, (size_t) NE * H);
        lend(mine.shared_gate = w.shared_gate, H);
        lend(mine.shared_up = w.shared_up, (size_t) (2 * F) * (H / 32) * 34);
        lend(mine.shared_down = w.shared_down, (size_t) H * (F / 32) * 34);
        if (l != PLE_LAYER) continue;
        lend(mine.ple_key = w.ple_key, (size_t) HC_DIM * H);
        lend(mine.ple_value = w.ple_value, (size_t) H * H);
        lend(mine.ple_norm_key = w.ple_norm_key, HC_DIM);
        lend(mine.ple_norm_query = w.ple_norm_query, HC_DIM);
        lend(mine.ple_norm_conv = w.ple_norm_conv, HC_DIM);
        lend(mine.ple_conv1d = w.ple_conv1d, (size_t) HC_DIM * 4);
    }
}

static void reset_state(Side& s) {
    if (!s.has_trunk && !s.tp_trunk) return;
    const auto clear = [&](void* p, size_t bytes) {
#ifdef FORGE_LANES
        s.mem.zero(p, bytes);
#else
        if (!p) return;
        s.mem.here();
        ok(hipMemsetAsync(p, 0, bytes, s.run.stream));
#endif
    };
    if (s.has_trunk) clear(s.ple_hist, (size_t) PLE_HIST * HC_DIM * sizeof(float));
    const size_t logd_w = s.tp_trunk ? DeltaHalf::log_delta_words() : DeltaD::log_delta_words();
    const size_t logc_w = (size_t) (s.tp_trunk ? DeltaHalf::VH : DeltaD::VH) * DeltaD::LOG;
    const size_t logk_w = s.tp_trunk ? DeltaHalf::log_key_words() : DeltaD::log_key_words();
    for (auto& w : s.layer) {
        if (w.gdn_state) {
            clear(w.gdn_logd, logd_w * sizeof(float));
            clear(w.gdn_logc, logc_w * sizeof(float));
            clear(w.gdn_logk, logk_w * sizeof(u32));
            clear(w.gdn_state, (s.tp_trunk ? DeltaHalf::state_words() : DeltaD::state_words()) * sizeof(float));
            clear(w.gdn_past, (s.tp_trunk ? DeltaHalf::past_words() : DeltaD::past_words()) * sizeof(float));
            clear(w.gdn_half, (s.tp_trunk ? DeltaHalf::half_words() : DeltaD::half_words()) * sizeof(u32));
        }
        if (w.kv_k && !s.beside && !s.roomy) {
            clear(w.kv_k, (s.tp_trunk ? AttnHalf::key_words(QSA_MAX_PAGES) : AttnS::key_words(QSA_MAX_PAGES)) * sizeof(u32));
            clear(w.kv_v, (s.tp_trunk ? AttnHalf::value_words(QSA_MAX_PAGES) : AttnS::value_words(QSA_MAX_PAGES)) * sizeof(u32));
            clear(w.kv_meta, (s.tp_trunk ? AttnHalf::meta_words(QSA_MAX_PAGES) : AttnS::meta_words(QSA_MAX_PAGES)) * sizeof(float));
        }
    }
}

#ifdef FORGE_LANES
struct HostWire {
    std::vector<relay::Cell> slots[2][RELAY_SITES];
    u32 read = 1;
    void open() {
        for (int c = 0; c < 2; ++c)
            for (auto& s : slots[c]) s.clear();
    }
    struct Port {
        std::vector<relay::Cell>* cells;
        const u32* from;
        u32* to;
        bool dead(u32) const { return false; }
        bool halted(u32) const { return false; }
        void halt(u32) const {}
        void fail(u32, u32, u32, u32) const { quit("host relay failed", 4); }
        u64 now() const { return 0; }
        void nap() const {}
        relay::Cell load(u32 c) const { return (*cells)[c]; }
        void store(u32 c, relay::Cell v) const { (*cells)[c] = v; }
        u32 word(u32 i) const { return from[i]; }
        void land(u32 i, u32 v) const { to[i] = v; }
    };
    relay::Handoff leg(int from_card, u32 site, u32 words) const { return {read, read + (u32) from_card, site, words, 1000000u, 1000000u}; }
    void give(int from_card, u32 site, const u32* src, u32 words) {
        slots[from_card][site].assign(relay::cells_of(words), relay::Cell{});
        if (relay::give(Port{&slots[from_card][site], src, nullptr}, leg(from_card, site, words), 0, relay::cells_of(words), 1) != relay::kFine) quit("host relay give failed", 4);
    }
    void take(int from_card, u32 site, u32* dst, u32 words) {
        if (slots[from_card][site].size() != relay::cells_of(words)) quit("host relay take before its give", 4);
        if (relay::take(Port{&slots[from_card][site], nullptr, dst}, leg(from_card, site, words), 0, relay::cells_of(words), 1) != relay::kFine) quit("host relay take failed", 4);
        slots[from_card][site].clear();
    }
    void xfer(int from_card, u32 site, const u32* src, u32* dst, u32 words) {
        give(from_card, site, src, words);
        take(from_card, site, dst, words);
    }
};
#endif

static void hc_read(Side& s, const float* norm_w, const uint8_t* down_w, const uint8_t* up_w, const uint8_t* inj_w,
                    bool up_is_q8, int tail_mode = 0, const float* router_w = nullptr) {
    if (g_prog_hc && s.run.batches == 1) {
        using namespace prog_detail;
        const u32 nph = (tail_mode == 2) ? 9u : (tail_mode == 1 ? 7u : 6u);
        u32* ph = s.next_ph(nph);
        u32* hd = s.prog_buf;
#ifndef FORGE_LANES
        if (up_is_q8) {
            s.go(kProgWgs, 256, k_prog_hc<true, false, 0>, ph, hd, s.res, norm_w, down_w, up_w, inj_w, router_w,
                 s.ones, s.xn, s.hc_fx, s.hc_sc, s.lo, s.inject, s.lo_fx, s.lo_sc, s.gate, s.mixed, s.h_fx, s.h_fs,
                 s.h_sc, s.logits, s.pick, s.weight, s.wire_tx);
        } else if (tail_mode == 1) {
            s.go(kProgWgs, 256, k_prog_hc<false, true, 1>, ph, hd, s.res, norm_w, down_w, up_w, inj_w, router_w,
                 s.ones, s.xn, s.hc_fx, s.hc_sc, s.lo, s.inject, s.lo_fx, s.lo_sc, s.gate, s.mixed, s.h_fx, s.h_fs,
                 s.h_sc, s.logits, s.pick, s.weight, s.wire_tx);
        } else if (tail_mode == 2) {
            s.go(kProgWgs, 256, k_prog_hc<false, true, 2>, ph, hd, s.res, norm_w, down_w, up_w, inj_w, router_w,
                 s.ones, s.xn, s.hc_fx, s.hc_sc, s.lo, s.inject, s.lo_fx, s.lo_sc, s.gate, s.mixed, s.h_fx, s.h_fs,
                 s.h_sc, s.logits, s.pick, s.weight, s.wire_tx);
        } else {
            s.go(kProgWgs, 256, k_prog_hc<false, true, 0>, ph, hd, s.res, norm_w, down_w, up_w, inj_w, router_w,
                 s.ones, s.xn, s.hc_fx, s.hc_sc, s.lo, s.inject, s.lo_fx, s.lo_sc, s.gate, s.mixed, s.h_fx, s.h_fs,
                 s.h_sc, s.logits, s.pick, s.weight, s.wire_tx);
        }
#else
        const HcKArgs ka{ph, hd, s.res, norm_w, down_w, up_w, inj_w, router_w, s.ones, s.xn, s.hc_fx, s.hc_sc, s.lo,
                         s.inject, s.lo_fx, s.lo_sc, s.gate, s.mixed, s.h_fx, s.h_fs, s.h_sc, s.logits, s.pick,
                         s.weight, s.wire_tx};
        s.go(B * HC, 256, kl_hc_p0, &ka);
        s.go(B, 256, kl_hc_p1, &ka);
        if (inj_w) s.go(kProgWgs, 256, kl_hc_p2<true>, &ka);
        else s.go(kProgWgs, 256, kl_hc_p2<false>, &ka);
        s.go(1, 256, kl_hc_p3, &ka);
        if (up_is_q8) s.go(kProgWgs, 256, kl_hc_p4<true>, &ka);
        else s.go(kProgWgs, 256, kl_hc_p4<false>, &ka);
        s.go(B, 256, kl_hc_p5, &ka);
        if (tail_mode == 1) {
            s.go(1, 256, kl_hc_trunk, &ka);
        } else if (tail_mode == 2) {
            s.go(NE, 32, kl_hc_rproj, &ka);
            s.go(B, 32, kl_hc_route, &ka);
            s.go(1, 256, kl_hc_hub, &ka);
        }
#endif
        return;
    }
    s.go(B * HC, 256, k_hc_norm<H, HC, B>, s.res, norm_w, s.xn, RMS_EPS);
    s.go(B, 256, k_quant_flat<HC_DIM, B, 8, false>, s.xn, s.hc_fx, (float*) nullptr, s.hc_sc);
    if (inj_w) {
        if (g_proj_r2)
            s.go((HC_LR + 3) / 4 + (HC + 3) / 4, 128, k_proj_q8_dual_w4<HC_DIM, B>, down_w, inj_w, s.hc_fx, s.hc_sc, s.lo, s.inject, HC_LR, HC);
        else
            s.go((HC_LR + 7) / 8 + (HC + 7) / 8, 256, k_proj_q8_dual<HC_DIM, B>, down_w, inj_w, s.hc_fx, s.hc_sc, s.lo, s.inject, HC_LR, HC);
    } else
        s.go((HC_LR + 7) / 8, 256, k_proj_q8<HC_DIM, B>, down_w, s.hc_fx, s.hc_sc, s.lo, HC_LR);
    s.go(B, 32, k_hc_down_silu_quant_flat<HC_LR, HC, B>, s.lo, s.lo_fx, s.lo_sc);
    if (up_is_q8) {
        s.go((HC_DIM + 7) / 8, 256, k_proj_q8<HC_LR, B>, up_w, s.lo_fx, s.lo_sc, s.gate, HC_DIM);
        s.go(B, 256, k_hc_gate_mean_quant_flat<H, HC, B>, s.xn, s.gate, s.mixed, s.h_fx, s.h_fs, s.h_sc);
    } else if (g_hc_fuse) {
        s.go(H / 16, 256, k_hc_up_mean_q6k<H, HC, B>, up_w, s.lo_fx, s.lo_sc, s.xn, s.mixed);
        s.go(B, 256, k_quant_flat<H, B, 8, true>, s.mixed, s.h_fx, s.h_fs, s.h_sc);
    } else {
        s.go((HC_DIM + 7) / 8, 256, k_proj_q6k<HC_LR, B>, up_w, s.lo_fx, s.lo_sc, s.gate, HC_DIM);
        s.go(B, 256, k_hc_gate_mean_quant_flat<H, HC, B>, s.xn, s.gate, s.mixed, s.h_fx, s.h_fs, s.h_sc);
    }
}

template <class... A> static void once(Side& s, int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
    const int batches = s.run.batches;
    s.run.batches = 1;
    s.go(blocks, threads, kernel, args...);
    s.run.batches = batches;
}

static void fold_ple_owed(Side& s) {
    once(s, (HC_DIM + 255) / 256, 256, k_ple_hist_step<HC_DIM, PLE_HIST, B>, s.ple_hist, s.ple_ng + (s.last_tiles - 1) * B * HC_DIM, s.step);
}

static void run_ple(Side& s, const LayerWeights& w) {
    const int batches = s.run.batches;
    if (s.defer) fold_ple_owed(s);
    s.go((HC_DIM + 7) / 8, 256, k_proj_bf16<H, B>, w.ple_key, s.ple_emb, s.ple_key, HC_DIM);
    s.go((H + 7) / 8, 256, k_proj_bf16<H, B>, w.ple_value, s.ple_emb, s.ple_val, H);
    s.go(B * HC, 256, k_hc_norm<H, HC, B>, s.ple_key, w.ple_norm_key, s.ple_key, RMS_EPS);
    s.go(B * HC, 256, k_hc_norm<H, HC, B>, s.res, w.ple_norm_query, s.ple_qry, RMS_EPS);
    s.go(B * HC, 256, k_ple_gate_bcast<H, HC, B>, s.ple_key, s.ple_qry, s.ple_val, s.ple_gated);
    s.go(B * HC, 256, k_hc_norm<H, HC, B>, s.ple_gated, w.ple_norm_conv, s.ple_ng, RMS_EPS);
    s.go((B * HC_DIM + 255) / 256, 256, k_add_inplace<HC_DIM, B>, s.res, s.ple_gated);
    s.run.batches = 1;
    for (int i = 0; i < batches; ++i)
        s.go((HC_DIM + 255) / 256, 256, s.defer && i + 1 == batches ? k_ple_conv_res<HC_DIM, PLE_HIST, B, true> : k_ple_conv_res<HC_DIM, PLE_HIST, B, false>,
             s.ple_hist, s.ple_ng + i * B * HC_DIM, w.ple_conv1d, s.res + i * B * HC_DIM);
    s.run.batches = batches;
}

template <class D> static void fold_rows(Side& s, const LayerWeights& w) {
    if (g_fold_coal)
        s.go(D::VH * 8, 256, k_delta_fold_coal<D, B>, w.gdn_state, w.gdn_past, w.gdn_logc, w.gdn_half, w.gdn_logk, w.gdn_logd);
    else
        s.go(D::VH, D::S, fold<D, B>, w.gdn_state, w.gdn_past, w.gdn_logc, w.gdn_half, w.gdn_logk, w.gdn_logd);
}

template <class D> static void fold_owed(Side& s, const LayerWeights& w) {
    if (s.defer) once(s, D::VH * 8, 256, k_delta_fold_owed<D, B>, w.gdn_state, w.gdn_past, w.gdn_logc, w.gdn_half, w.gdn_logk, w.gdn_logd, s.step);
}

static int down_ns_cfg() {
    static const int v = [] {
        const char* s = std::getenv("FORGE_DOWN_NS");
        if (!s || !*s) return 2;
        const int n = std::atoi(s);
        return (n == 2 || n == 4 || n == 8) ? n : 4;
    }();
    return v;
}

static bool gdn_ab_fuse_cfg() {
    static const bool v = env_flag("FORGE_GDN_AB_FUSE", true);
    return v;
}

static void run_gdn(Side& s, const LayerWeights& w) {
    if (g_prog_gdn && s.run.batches == 1) {
        using namespace prog_detail;
        u32* ph = s.next_ph(4u);
        u32* hd = s.prog_buf;
#ifndef FORGE_LANES
        s.go(kProgWgs, 256, k_prog_gdn<DeltaD, GDN_A, true>, ph, hd, w.gdn_qkv, w.gdn_z, w.gdn_alpha, w.gdn_beta,
             w.gdn_out, w.gdn_taps, w.gdn_dt, w.gdn_rate, w.gdn_gamma, s.h_fx, s.h_fs, s.h_sc, s.chain, s.gdn_raw,
             s.gdn_z, s.gdn_ab, w.gdn_state, w.gdn_past, w.gdn_half, w.gdn_logd, w.gdn_logc, w.gdn_logk, s.gdn_mixer,
             s.a_fx, s.a_sc, s.gdn_y, s.res, s.inject);
#else
        const GdnKArgs ka{ph, hd, w.gdn_qkv, w.gdn_z, w.gdn_alpha, w.gdn_beta, w.gdn_out, w.gdn_taps, w.gdn_dt,
                          w.gdn_rate, w.gdn_gamma, s.h_fx, s.h_fs, s.h_sc, s.chain, s.gdn_raw, s.gdn_z, s.gdn_ab,
                          w.gdn_state, w.gdn_past, w.gdn_half, w.gdn_logd, w.gdn_logc, w.gdn_logk, s.gdn_mixer,
                          s.a_fx, s.a_sc, s.gdn_y, s.res, s.inject};
        s.go(kProgWgs, 256, kl_gdn_p0<DeltaD, GDN_A>, &ka);
        s.go(DeltaD::VH, 256, kl_gdn_p1<DeltaD, GDN_A>, &ka);
        s.go(DeltaD::VH / 2 + B, 256, kl_gdn_p2<DeltaD, GDN_A>, &ka);
        s.go(kProgWgs, 256, kl_gdn_p3<DeltaD, GDN_A, true>, &ka);
#endif
        return;
    }
    if (g_proj_r2 && gdn_ab_fuse_cfg()) {
        s.go((DeltaD::ROW + 15) / 16 + (GDN_A + 15) / 16 + (2 * DeltaD::VH + 15) / 16, 256,
             k_proj_q5k_dual_r2_ab<H, DeltaD::VH, B>, w.gdn_qkv, w.gdn_z, w.gdn_alpha, w.gdn_beta, s.h_fx, s.h_fs,
             s.h_sc, s.gdn_raw, s.gdn_z, s.gdn_ab, DeltaD::ROW, GDN_A);
    } else {
        if (g_proj_r2)
            s.go((DeltaD::ROW + 15) / 16 + (GDN_A + 15) / 16, 256, k_proj_q5k_dual_r2<H, B>, w.gdn_qkv, w.gdn_z, s.h_fx, s.h_fs,
                 (const float*) nullptr, s.gdn_raw, s.gdn_z, DeltaD::ROW, GDN_A);
        else
            s.go((DeltaD::ROW + 7) / 8 + (GDN_A + 7) / 8, 256, k_proj_q5k_dual<H, B>, w.gdn_qkv, w.gdn_z, s.h_fx, s.h_fs,
                 (const float*) nullptr, s.gdn_raw, s.gdn_z, DeltaD::ROW, GDN_A);
        s.go(DeltaD::VH * 2, 32, k_gdn_ab<H, DeltaD::VH, B>, w.gdn_alpha, w.gdn_beta, s.h_fx, s.h_sc, s.gdn_ab);
    }
    const int batches = s.run.batches;
    s.run.batches = 1;
    fold_owed<DeltaD>(s, w);
    for (int i = 0; i < batches; ++i) {
        s.go(DeltaD::VH, DeltaD::WV * 32, scan<DeltaD, B>, s.gdn_raw + i * B * DeltaD::ROW, s.h_sc + i * B,
             s.gdn_z + i * B * GDN_A, s.gdn_ab + i * B * 2 * DeltaD::VH, w.gdn_taps, w.gdn_dt, w.gdn_rate,
             w.gdn_gamma, w.gdn_half, s.chain, w.gdn_past, w.gdn_logd, w.gdn_logc, s.gdn_mixer + i * B * GDN_A, w.gdn_logk);
        if (!s.defer || i + 1 < batches) fold_rows<DeltaD>(s, w);
    }
    s.run.batches = batches;
    s.go(B, 256, k_quant_flat<GDN_A, B, 8, false>, s.gdn_mixer, s.a_fx, (float*) nullptr, s.a_sc);
    if (g_proj_r2)
        s.go((H + 15) / 16, 256, k_proj_q8_r2<GDN_A, B>, w.gdn_out, s.a_fx, s.a_sc, s.gdn_y, H);
    else
        s.go((H + 7) / 8, 256, k_proj_q8<GDN_A, B>, w.gdn_out, s.a_fx, s.a_sc, s.gdn_y, H);
    s.go(B * (H / 128), 32, k_hc_write_wide<H, HC, B>, s.res, s.gdn_y, s.inject);
}

template <class S> static int page_span(int cells, int tiles) {
    return tiles > 1 ? QSA_MAX_PAGES : attn_span((cells + kPage - 1) / kPage, g_attn_teams / S::jobs(B, 1));
}
template <class S> static int page_runs(int cells, int span) { return ((cells + kPage - 1) / kPage + span - 1) / span; }

static void run_qsa(Side& s, const LayerWeights& w, int p0 = 0) {
    const int cells = s.at + p0 + s.run.batches * B, span = page_span<AttnS>(cells, s.run.batches), runs = page_runs<AttnS>(cells, span);
    if (g_prog_qsa && s.run.batches == 1) {
        using namespace prog_detail;
        u32* ph = s.next_ph(5u);
        u32* hd = s.prog_buf;
#ifndef FORGE_LANES
        s.go(kProgWgs, 256, k_prog_qsa<AttnS, QSA_QFULL, QSA_KV, QSA_A, true>, ph, hd, w.qsa_q, w.qsa_k, w.qsa_v,
             w.qsa_o, w.qsa_qn, w.qsa_kn, s.rope_inc, s.h_fx, s.h_sc, s.qsa_qfull, s.qsa_k, s.qsa_v, s.qsa_q,
             w.kv_k, w.kv_v, s.qsa_qf, w.kv_meta, s.qsa_pos, s.qsa_slot, s.qsa_lo, s.qsa_hi, s.qsa_anc, s.qsa_refs,
             s.qsa_list, s.qsa_part, s.qsa_zr, s.a_fx, s.a_sc, s.qsa_o, s.res, s.inject, s.step, p0, span);
#else
        const QsaKArgs ka{ph, hd, w.qsa_q, w.qsa_k, w.qsa_v, w.qsa_o, w.qsa_qn, w.qsa_kn, s.rope_inc, s.h_fx, s.h_sc,
                          s.qsa_qfull, s.qsa_k, s.qsa_v, s.qsa_q, w.kv_k, w.kv_v, s.qsa_qf, w.kv_meta, s.qsa_pos,
                          s.qsa_slot, s.qsa_lo, s.qsa_hi, s.qsa_anc, s.qsa_refs, s.qsa_list, s.qsa_part, s.qsa_zr,
                          s.a_fx, s.a_sc, s.qsa_o, s.res, s.inject, s.step, p0, span};
        s.go(kProgWgs, 256, kl_qsa_p0<QSA_QFULL, QSA_KV>, &ka);
        s.go(B * (AttnS::QH + 2 * AttnS::KVH), 32, kl_qsa_p1<AttnS>, &ka);
        s.go(AttnS::jobs(B, runs), AttnS::WV * 32, kl_qsa_p2<AttnS>, &ka);
        s.go(B, 256, kl_qsa_p3<AttnS, QSA_QFULL, QSA_A>, &ka);
        s.go(kProgWgs, 256, kl_qsa_p4<QSA_A, true>, &ka);
#endif
        return;
    }
    s.go((QSA_QFULL + 7) / 8, 256, k_proj_q8<H, B>, w.qsa_q, s.h_fx, s.h_sc, s.qsa_qfull, QSA_QFULL);
    s.go((QSA_KV + 7) / 8 * 2, 256, k_proj_q8_dual<H, B>, w.qsa_k, w.qsa_v, s.h_fx, s.h_sc, s.qsa_k, s.qsa_v, QSA_KV, QSA_KV);
    s.go(1, 32, k_qsa_meta, s.step, p0, s.qsa_pos, s.qsa_slot, s.qsa_lo, s.qsa_hi, s.qsa_anc, s.qsa_refs, s.qsa_list);
    s.go((B * (QSA_QH + 2 * QSA_KVH) + 7) / 8, 256, k_qsa_prep<AttnS, B, QSA_ROT>, s.qsa_qfull, s.qsa_k, s.qsa_v,
         w.qsa_qn, w.qsa_kn, s.rope_inc, s.qsa_pos, s.qsa_slot, s.qsa_q, w.kv_k, w.kv_v, s.qsa_qf, w.kv_meta,
         RMS_EPS, QSA_SCORE);
    s.go(AttnS::jobs(B, runs), AttnS::WV * 32, k_attn<AttnS, B, false>, w.kv_k, w.kv_v, s.qsa_q, w.kv_meta, s.qsa_qf,
         s.qsa_refs, (const u32*) nullptr, s.qsa_list, s.qsa_anc, s.qsa_lo, s.qsa_hi, s.qsa_part, s.qsa_zr,
         span, 1, 0.f);
    s.go(B, 128, k_attn_fin<AttnS, B, 4, 1>, s.qsa_part, s.qsa_zr, s.qsa_qfull, s.ones, s.a_sc, s.a_qs,
         (float*) nullptr, s.a_qx, runs, QSA_QFULL, QSA_HD, 2 * QSA_HD);
    s.go(flat_jobs<QSA_A, B>(), 32, flatten<QSA_A, B>, s.a_qx, s.a_fx, s.a_fs);
    s.go((H + 7) / 8, 256, k_proj_q8<QSA_A, B>, w.qsa_o, s.a_fx, s.a_sc, s.qsa_o, H);
    s.go(B * (H / 128), 32, k_hc_write_wide<H, HC, B>, s.res, s.qsa_o, s.inject);
}

static void run_gdn_half(Side& s, const LayerWeights& w, int start, bool opens, bool closes) {
    const u32* h_fx = s.h_fx + start * (B * H / 4);
    const float* h_fs = s.h_fs + start * (B * H / 32);
    const float* h_sc = s.h_sc + start * B;
    float* gdn_y = s.gdn_y + start * (B * H);
    if (g_prog_gdn && s.run.batches == 1) {
        using namespace prog_detail;
        u32* ph = s.next_ph(4u);
        u32* hd = s.prog_buf;
#ifndef FORGE_LANES
        s.go(kProgWgs, 256, k_prog_gdn<DeltaHalf, GDN_A_HALF, false>, ph, hd, w.gdn_qkv, w.gdn_z, w.gdn_alpha, w.gdn_beta,
             w.gdn_out, w.gdn_taps, w.gdn_dt, w.gdn_rate, w.gdn_gamma, h_fx, h_fs, h_sc, s.chain, s.gdn_raw,
             s.gdn_z, s.gdn_ab, w.gdn_state, w.gdn_past, w.gdn_half, w.gdn_logd, w.gdn_logc, w.gdn_logk, s.gdn_mixer,
             s.a_fx, s.a_sc, gdn_y, (float*) nullptr, (const float*) nullptr);
#else
        const GdnKArgs ka{ph, hd, w.gdn_qkv, w.gdn_z, w.gdn_alpha, w.gdn_beta, w.gdn_out, w.gdn_taps, w.gdn_dt,
                          w.gdn_rate, w.gdn_gamma, h_fx, h_fs, h_sc, s.chain, s.gdn_raw, s.gdn_z, s.gdn_ab,
                          w.gdn_state, w.gdn_past, w.gdn_half, w.gdn_logd, w.gdn_logc, w.gdn_logk, s.gdn_mixer,
                          s.a_fx, s.a_sc, gdn_y, nullptr, nullptr};
        s.go(kProgWgs, 256, kl_gdn_p0<DeltaHalf, GDN_A_HALF>, &ka);
        s.go(DeltaHalf::VH, 256, kl_gdn_p1<DeltaHalf, GDN_A_HALF>, &ka);
        s.go(DeltaHalf::VH / 2 + B, 256, kl_gdn_p2<DeltaHalf, GDN_A_HALF>, &ka);
        s.go(kProgWgs, 256, kl_gdn_p3<DeltaHalf, GDN_A_HALF, false>, &ka);
#endif
        return;
    }
    if (g_proj_r2 && gdn_ab_fuse_cfg()) {
        s.go((DeltaHalf::ROW + 15) / 16 + (GDN_A_HALF + 15) / 16 + (2 * DeltaHalf::VH + 15) / 16, 256,
             k_proj_q5k_dual_r2_ab<H, DeltaHalf::VH, B>, w.gdn_qkv, w.gdn_z, w.gdn_alpha, w.gdn_beta, h_fx, h_fs,
             h_sc, s.gdn_raw, s.gdn_z, s.gdn_ab, DeltaHalf::ROW, GDN_A_HALF);
    } else {
        if (g_proj_r2)
            s.go((DeltaHalf::ROW + 15) / 16 + (GDN_A_HALF + 15) / 16, 256, k_proj_q5k_dual_r2<H, B>, w.gdn_qkv, w.gdn_z, h_fx, h_fs,
                 (const float*) nullptr, s.gdn_raw, s.gdn_z, DeltaHalf::ROW, GDN_A_HALF);
        else
            s.go((DeltaHalf::ROW + 7) / 8 + (GDN_A_HALF + 7) / 8, 256, k_proj_q5k_dual<H, B>, w.gdn_qkv, w.gdn_z, h_fx, h_fs,
                 (const float*) nullptr, s.gdn_raw, s.gdn_z, DeltaHalf::ROW, GDN_A_HALF);
        s.go(DeltaHalf::VH * 2, 32, k_gdn_ab<H, DeltaHalf::VH, B>, w.gdn_alpha, w.gdn_beta, h_fx, h_sc, s.gdn_ab);
    }
    const int batches = s.run.batches;
    if (opens) fold_owed<DeltaHalf>(s, w);
    if (g_chunk && batches > 1 && !s.defer) {
        s.go(kChunkGroups<DeltaHalf>, 128, k_chunk_ready<DeltaHalf>, s.gdn_raw, h_sc, w.gdn_taps, w.gdn_past, s.gdn_qk, s.gdn_val, 1e-6f);
        s.run.batches = 1;
        s.go(DeltaHalf::VH, 128, k_chunk_run<DeltaHalf>, w.gdn_state, w.gdn_past, w.gdn_half, s.gdn_qk, s.gdn_val, s.gdn_ab, w.gdn_dt, w.gdn_rate,
             s.gdn_raw, h_sc, s.gdn_read, batches * B, 1.f / sqrtf((float) DeltaHalf::S));
        s.run.batches = batches;
        s.go(DeltaHalf::VH, 128, k_chunk_gate<DeltaHalf>, s.gdn_read, s.gdn_z, h_sc, w.gdn_gamma, s.gdn_mixer, 1e-6f);
    } else {
        s.run.batches = 1;
        for (int i = 0; i < batches; ++i) {
            s.go(DeltaHalf::VH, DeltaHalf::WV * 32, scan<DeltaHalf, B>, s.gdn_raw + i * B * DeltaHalf::ROW, h_sc + i * B,
                 s.gdn_z + i * B * GDN_A_HALF, s.gdn_ab + i * B * 2 * DeltaHalf::VH, w.gdn_taps, w.gdn_dt, w.gdn_rate,
                 w.gdn_gamma, w.gdn_half, s.chain, w.gdn_past, w.gdn_logd, w.gdn_logc, s.gdn_mixer + i * B * GDN_A_HALF, w.gdn_logk);
            if (!s.defer || !closes || i + 1 < batches) fold_rows<DeltaHalf>(s, w);
        }
        s.run.batches = batches;
    }
    s.go(B, 256, k_quant_flat<GDN_A_HALF, B, 8, false>, s.gdn_mixer, s.a_fx, (float*) nullptr, s.a_sc);
    if (g_proj_r2)
        s.go((H + 15) / 16, 256, k_proj_q8_r2<GDN_A_HALF, B>, w.gdn_out, s.a_fx, s.a_sc, gdn_y, H);
    else
        s.go((H + 7) / 8, 256, k_proj_q8<GDN_A_HALF, B>, w.gdn_out, s.a_fx, s.a_sc, gdn_y, H);
}

static void load_indexer(Side& s, const std::string& pack) {
    std::ifstream in(pack.substr(0, pack.find_last_of("/\\") + 1) + "qwen4-indexer.bin", std::ios::binary);
    if (!in || !s.tp_trunk) return;
    std::vector<float> norms(2 * IDX_D);
    std::vector<u32> w(IDX_W_WORDS);
    for (int l = 3; l < (int) s.layer.size(); l += 4) {
        in.read((char*) norms.data(), norms.size() * 4);
        in.read((char*) w.data(), w.size() * 4);
        if (!in) quit("the indexer file is short");
        LayerWeights& to = s.layer[l];
        float* n = s.mem.get<float>(norms.size());
        u32* p = s.mem.get<u32>(w.size());
        s.mem.put(n, norms.data(), norms.size() * 4);
        s.mem.put(p, w.data(), w.size() * 4);
        to.idx_kn = n;
        to.idx_qn = n + IDX_D;
        to.idx_w = p;
    }
    open_indexer(s);
}

template <class W, class X> static void dense(Side& s, const W* w, const X* x, float* y, int rows, int T, int step = 0) {
    once(s, ((T + 7) / 8 * ((rows + 7) / 8) + 7) / 8, 256, k_read_dense<W, X>, w, x, y, rows, step ? step : rows, T);
}

static bool run_indexer(Side& s, const LayerWeights& w, const u32* h_fx, const float* h_sc, int first, bool projected = false, bool ends = false) {
    const int tiles = s.run.batches, end = s.at + first + tiles * B;
    if (!s.indexed) {
        if (end > IDX_ALL) quit("past 2,051 tokens this model needs qwen4-indexer.bin beside its pack");
        return false;
    }
    if (!projected) s.go((IDX_ROWS + 7) / 8, 256, k_idx_proj, w.idx_w, h_fx, h_sc, s.idx_raw);
    s.go(1, 128, k_idx_keys, s.idx_raw, w.idx_kn, s.rope_inc, w.idx_rows, w.idx_keys, w.idx_scale, s.step, first, RMS_EPS);
    if (ends || end <= IDX_ALL) return false;
    s.go(B * IDX_QH, 128, k_idx_query, s.idx_raw, w.idx_qn, s.rope_inc, s.idx_q, s.step, first, RMS_EPS);
    for (int from = 0; from < tiles; from += IDX_LEG) {
        const int n = std::min(tiles - from, IDX_LEG), row = from * B, blocks = (s.at + first + row + n * B) / IDX_BLOCK;
        s.run.batches = n;
        s.go((blocks + 31) / 32, 32, k_idx_score, s.idx_q + (size_t) from * IDX_ASKED, w.idx_keys, w.idx_scale, s.idx_scores, blocks);
        s.go(B, blocks > IDX_PER * IDX_NEAR ? IDX_FAR : IDX_NEAR, blocks > IDX_PER * IDX_NEAR ? k_idx_select<IDX_FAR> : k_idx_select<IDX_NEAR>, s.idx_scores, s.idx_blocks + (size_t) row * IDX_LIST, s.idx_list + row, s.step, first + row, row);
    }
    s.run.batches = tiles;
    return true;
}

static void run_qsa_half(Side& s, const LayerWeights& w, int p0, int start = 0) {
    const u32* h_fx = s.h_fx + start * (B * H / 4);
    const float* h_sc = s.h_sc + start * B;
    float* qsa_o = s.qsa_o + start * (B * H);
    const bool picked = run_indexer(s, w, h_fx, h_sc, p0);
    const int tiles = s.run.batches, cells = s.at + p0 + tiles * B;
    const int span = picked ? attn_span(IDX_SPAN, g_attn_teams / tiles) : page_span<AttnHalf>(cells, tiles);
    const int runs = picked ? (IDX_SPAN + span - 1) / span : page_runs<AttnHalf>(cells, span);
    if (g_prog_qsa && s.run.batches == 1 && !picked) {
        using namespace prog_detail;
        u32* ph = s.next_ph(5u);
        u32* hd = s.prog_buf;
#ifndef FORGE_LANES
        s.go(kProgWgs, 256, k_prog_qsa<AttnHalf, QSA_QFULL_HALF, QSA_KV_HALF, QSA_A_HALF, false>, ph, hd, w.qsa_q,
             w.qsa_k, w.qsa_v, w.qsa_o, w.qsa_qn, w.qsa_kn, s.rope_inc, h_fx, h_sc, s.qsa_qfull, s.qsa_k, s.qsa_v,
             s.qsa_q, w.kv_k, w.kv_v, s.qsa_qf, w.kv_meta, s.qsa_pos, s.qsa_slot, s.qsa_lo, s.qsa_hi, s.qsa_anc,
             s.qsa_refs, s.qsa_list, s.qsa_part, s.qsa_zr, s.a_fx, s.a_sc, qsa_o, (float*) nullptr,
             (const float*) nullptr, s.step, p0, span);
#else
        const QsaKArgs ka{ph, hd, w.qsa_q, w.qsa_k, w.qsa_v, w.qsa_o, w.qsa_qn, w.qsa_kn, s.rope_inc, h_fx, h_sc,
                          s.qsa_qfull, s.qsa_k, s.qsa_v, s.qsa_q, w.kv_k, w.kv_v, s.qsa_qf, w.kv_meta, s.qsa_pos,
                          s.qsa_slot, s.qsa_lo, s.qsa_hi, s.qsa_anc, s.qsa_refs, s.qsa_list, s.qsa_part, s.qsa_zr,
                          s.a_fx, s.a_sc, qsa_o, nullptr, nullptr, s.step, p0, span};
        s.go(kProgWgs, 256, kl_qsa_p0<QSA_QFULL_HALF, QSA_KV_HALF>, &ka);
        s.go(B * (AttnHalf::QH + 2 * AttnHalf::KVH), 32, kl_qsa_p1<AttnHalf>, &ka);
        s.go(AttnHalf::jobs(B, runs), AttnHalf::WV * 32, kl_qsa_p2<AttnHalf>, &ka);
        s.go(B, 256, kl_qsa_p3<AttnHalf, QSA_QFULL_HALF, QSA_A_HALF>, &ka);
        s.go(kProgWgs, 256, kl_qsa_p4<QSA_A_HALF, false>, &ka);
#endif
        return;
    }
    if (g_proj_r2)
        s.go((QSA_QFULL_HALF + 15) / 16, 256, k_proj_q8_r2<H, B>, w.qsa_q, h_fx, h_sc, s.qsa_qfull, QSA_QFULL_HALF);
    else
        s.go((QSA_QFULL_HALF + 7) / 8, 256, k_proj_q8<H, B>, w.qsa_q, h_fx, h_sc, s.qsa_qfull, QSA_QFULL_HALF);
    s.go((QSA_KV_HALF + 7) / 8 * 2, 256, k_proj_q8_dual<H, B>, w.qsa_k, w.qsa_v, h_fx, h_sc, s.qsa_k, s.qsa_v, QSA_KV_HALF, QSA_KV_HALF);
    s.go(1, 32, k_qsa_meta, s.step, p0, s.qsa_pos, s.qsa_slot, s.qsa_lo, s.qsa_hi, s.qsa_anc, s.qsa_refs, s.qsa_list);
    s.go((B * (AttnHalf::QH + 2 * AttnHalf::KVH) + 7) / 8, 256, k_qsa_prep<AttnHalf, B, QSA_ROT>, s.qsa_qfull, s.qsa_k, s.qsa_v,
         w.qsa_qn, w.qsa_kn, s.rope_inc, s.qsa_pos, s.qsa_slot, s.qsa_q, w.kv_k, w.kv_v, s.qsa_qf, w.kv_meta,
         RMS_EPS, QSA_SCORE);
    if (picked)
        s.go(AttnRows::jobs(B, runs), AttnRows::WV * 32, k_attn_rows, w.kv_k, w.kv_v, s.qsa_q, w.kv_meta, s.qsa_qf, s.idx_blocks, s.idx_list, s.qsa_part, s.qsa_zr, span);
    else
        s.go(AttnHalf::jobs(B, runs), AttnHalf::WV * 32, k_attn<AttnHalf, B, false>, w.kv_k, w.kv_v, s.qsa_q, w.kv_meta, s.qsa_qf,
         s.qsa_refs, (const u32*) nullptr, s.qsa_list, s.qsa_anc, s.qsa_lo, s.qsa_hi, s.qsa_part, s.qsa_zr,
         span, 1, 0.f);
    s.go(B, 128, k_attn_fin<AttnHalf, B, 4, 1>, s.qsa_part, s.qsa_zr, s.qsa_qfull, s.ones, s.a_sc, s.a_qs,
         (float*) nullptr, s.a_qx, runs, QSA_QFULL_HALF, QSA_HD, 2 * QSA_HD);
    s.go(flat_jobs<QSA_A_HALF, B>(), 32, flatten<QSA_A_HALF, B>, s.a_qx, s.a_fx, s.a_fs);
    if (g_proj_r2)
        s.go((H + 15) / 16, 256, k_proj_q8_r2<QSA_A_HALF, B>, w.qsa_o, s.a_fx, s.a_sc, qsa_o, H);
    else
        s.go((H + 7) / 8, 256, k_proj_q8<QSA_A_HALF, B>, w.qsa_o, s.a_fx, s.a_sc, qsa_o, H);
}

static void run_moe_prog(Side& s, const LayerWeights& w, bool with_shared, int start = 0) {
    using namespace prog_detail;
    u32* ph = s.next_ph(5u);
    u32* hd = s.prog_buf;
    const u32* pick = s.pick + start * N_PICKS;
    const float* wt = s.weight + start * N_PICKS;
    const u32* h_fx = s.h_fx + start * (B * H / 4);
    const float* h_sc = s.h_sc + start * B;
    float* partial = s.partial + start * B * H;
#ifndef FORGE_LANES
    if (with_shared) {
        s.go(kProgWgs, 256, k_prog_moe<true>, ph, hd, pick, w.where, wt, w.plane_a, w.plane_b, h_fx, h_sc, s.mixed,
             w.shared_gate, w.shared_up, w.shared_down, s.ones, s.plan_head, s.plan_calls, s.plan_cold, s.gain,
             s.hid, s.hf, s.hs, s.hn, s.stage, partial, s.sg, s.gate_up, s.f_fx, s.f_sc, s.sh_out);
    } else {
        s.go(kProgWgs, 256, k_prog_moe<false>, ph, hd, pick, w.where, wt, w.plane_a, w.plane_b, h_fx, h_sc,
             (const float*) nullptr, (const float*) nullptr, (const uint8_t*) nullptr, (const uint8_t*) nullptr,
             (const float*) nullptr, s.plan_head, s.plan_calls, s.plan_cold, s.gain, s.hid, s.hf, s.hs, s.hn,
             s.stage, partial, (float*) nullptr, (float*) nullptr, (u32*) nullptr, (float*) nullptr, (float*) nullptr);
    }
#else
    const MoeKArgs ka{ph, hd, pick, w.where, wt, w.plane_a, w.plane_b, h_fx, h_sc, s.mixed, w.shared_gate, w.shared_up,
                      w.shared_down, s.ones, s.plan_head, s.plan_calls, s.plan_cold, s.gain, s.hid, s.hf, s.hs, s.hn,
                      s.stage, partial, s.sg, s.gate_up, s.f_fx, s.f_sc, s.sh_out};
    if (with_shared) {
        s.go(32, 256, kl_moe_p0<true>, &ka);
        s.go(1, 32, kl_moe_shgate, &ka);
    }
    s.go(1, 32, kl_moe_disp, &ka);
    const u32 count = s.plan_head->calls;
    const u32 j1 = count * (u32) (QwenMoE::UP / 32) + (with_shared ? (u32) B : 0u);
    if (j1 > 0u) {
        if (with_shared) s.go((int) j1, 32, kl_moe_p1<true>, &ka);
        else s.go((int) j1, 32, kl_moe_p1<false>, &ka);
    }
    const u32 j2 = count * (u32) B + (with_shared ? 128u : 0u);
    if (j2 > 0u) {
        if (with_shared) s.go((int) j2, 32, kl_moe_p2<true>, &ka);
        else s.go((int) j2, 32, kl_moe_p2<false>, &ka);
    }
    const u32 j3 = count * (u32) (H / 32);
    if (j3 > 0u) s.go((int) j3, 32, kl_moe_p3, &ka);
    s.go(B * (H / 32), 32, kl_moe_p4, &ka);
#endif
}

static void run_experts(Side& s, const LayerWeights& w, int start = 0) {
    if (s.run.batches > PLAIN_TILES) quit("more tiles than the plain expert path holds");
    s.go(1, 32, dispatch<NE, K, B>, s.pick + start * N_PICKS, w.where, s.weight + start * N_PICKS, s.plan_head, s.plan_calls, s.plan_cold, s.gain);
    if (g_moe_coal) {
        s.go(N_PICKS * (QwenMoE::UP / 64), 256, k_up_coal, s.plan_head, s.plan_calls, w.plane_a, w.plane_b,
             s.h_fx + start * (B * H / 4), s.h_sc + start * B, s.hid);
    } else {
        s.go(plane_up_jobs<QwenMoE, N_PICKS>(), 32, k_up, s.plan_head, s.plan_calls, w.plane_a, w.plane_b,
             s.h_fx + start * (B * H / 4), s.h_sc + start * B, s.hid);
    }
    s.go(N_PICKS * B, 32, k_mid, s.plan_head, s.plan_calls, s.hid, s.hf, s.hs, s.hn);
    if (g_down_coop) {
        if (g_moe_coal) {
            const int ns = down_ns_cfg();
            if (ns == 8)
                s.go(H / 8, 8 * 32, k_down_coop_coal_ns<8>, s.plan_head, s.plan_calls, w.plane_a, w.plane_b, s.hf, s.hs, s.hn, s.gain, s.partial + start * B * H);
            else if (ns == 4)
                s.go(H / 16, 8 * 32, k_down_coop_coal_ns<4>, s.plan_head, s.plan_calls, w.plane_a, w.plane_b, s.hf, s.hs, s.hn, s.gain, s.partial + start * B * H);
            else
                s.go(H / 32, 8 * 32, k_down_coop_coal<8>, s.plan_head, s.plan_calls, w.plane_a, w.plane_b, s.hf, s.hs, s.hn, s.gain, s.partial + start * B * H);
        } else
            s.go(H / 32, 8 * 32, k_down_coop<8>, s.plan_head, s.plan_calls, w.plane_a, w.plane_b, s.hf, s.hs, s.hn, s.gain, s.partial + start * B * H);
    } else {
        s.go(N_PICKS * (H / 32), 32, k_down, s.plan_head, s.plan_calls, w.plane_a, w.plane_b, s.hf, s.hs, s.stage);
        s.go(B * (H / 32), 32, k_ordered_sum, s.plan_head, s.plan_calls, s.stage, s.hn, s.gain, s.partial + start * B * H);
    }
}

static void run_shared(Side& s, const LayerWeights& w) {
    if (g_f32_vec) s.go(1, 32, k_proj_f32_w1_vec4<H, B>, w.shared_gate, s.mixed, s.sg, 1);
    else s.go(1, 32, k_proj_f32_w1<H, B>, w.shared_gate, s.mixed, s.sg, 1);
    if (g_proj_r2) s.go((2 * F + 15) / 16, 256, k_proj_q8_r2<H, B>, w.shared_up, s.h_fx, s.h_sc, s.gate_up, 2 * F);
    else s.go((2 * F + 7) / 8, 256, k_proj_q8<H, B>, w.shared_up, s.h_fx, s.h_sc, s.gate_up, 2 * F);
    s.go(B, 64, k_activate_flat<F, B, 2>, s.gate_up, s.ones, s.f_fx, s.f_sc);
    if (g_proj_r2) s.go((H + 15) / 16, 256, k_proj_q8_r2<F, B>, w.shared_down, s.f_fx, s.ones, s.sh_out, H);
    else s.go((H + 7) / 8, 256, k_proj_q8<F, B>, w.shared_down, s.f_fx, s.ones, s.sh_out, H);
}

#ifndef FORGE_LANES
__global__ void __launch_bounds__(256) k_give_rest(const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 site, u32 words, u32 flags, u32 sent) {
    __shared__ u32 skip;
    (void) relay::give_job(sent + blockIdx.x, relay::groups_for(words), (tp::LV*) &skip, payload, tx, rx_stop, ledger, read, tag, site, words, flags);
}
static void drop(Side& s) {
    const Side::Parcel p = std::exchange(s.parcel, {});
    if (!p.payload) return;
    const u32 jobs = relay::groups_for(p.words);
    if (!p.sent) once(s, (int) jobs, relay::kTeam, relay::give_cells, p.payload, p.tx, p.rx_stop, p.ledger, p.read, p.tag, p.site, p.words, p.flags);
    else once(s, (int) (jobs - p.sent), relay::kTeam, k_give_rest, p.payload, p.tx, p.rx_stop, p.ledger, p.read, p.tag, p.site, p.words, p.flags, p.sent);
}
static std::pair<Side::Parcel, u32> carried(Side& s) {
    Side::Parcel p = s.parcel;
    const u32 left = relay::groups_for(p.words) - p.sent, n = s.ration && s.ration < left ? s.ration : left;
    if (n == left) s.parcel = {};
    else s.parcel.sent += n;
    return {p, n};
}
FORGE_FI int post_lines(u32 count) { return (int) ((count + gridDim.x - 1) / gridDim.x); }
FORGE_FI bool post_first(LdsReal* lds, int lines, const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 site, u32 words, u32 flags, u32 sent, u32 count) {
    if ((int) blockIdx.y >= lines) return false;
    const u32 job = blockIdx.y * gridDim.x + blockIdx.x, jobs = relay::groups_for(words);
    if (job < count) (void) relay::give_job(sent + job, jobs, (tp::LV*) lds, payload, tx, rx_stop, ledger, read, tag, site, words, flags);
    return true;
}
template <class W, int COLS, int STEP, class Y>
__global__ void __launch_bounds__(256) k_wide_post(const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 site, u32 words, u32 flags, u32 sent, u32 count,
                                                   const uint8_t* w_, const u32* image_, Y* y_, int rows_, int step_, int T_, int run_, int teams_, int split_, int jump_, int all_) {
    __shared__ float lds_[kFeedLds];
    const int lines = post_lines(count);
    if (post_first((LdsReal*) lds_, lines, payload, tx, rx_stop, ledger, read, tag, site, words, flags, sent, count)) return;
    wide_rows<W, COLS, STEP, false>((LdsReal*) lds_, w_, nullptr, image_, y_, rows_, step_, T_, run_, teams_, split_, jump_, all_, lines);
}
template <class W, int COLS, int STEP>
__global__ void __launch_bounds__(256) k_gated_post(const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 site, u32 words, u32 flags, u32 sent, u32 count,
                                                    const uint8_t* gate_, const uint8_t* up_, const u32* image_, float* y_, int rows_, int step_, int T_, int run_, int teams_) {
    __shared__ float lds_[kFeedLds];
    const int lines = post_lines(count);
    if (post_first((LdsReal*) lds_, lines, payload, tx, rx_stop, ledger, read, tag, site, words, flags, sent, count)) return;
    wide_rows<W, COLS, STEP, true>((LdsReal*) lds_, gate_, up_, image_, y_, rows_, step_, T_, run_, teams_, 0, 0, COLS / 256, lines);
}
static int posted(const Side& s, int blocks) {
    if (!s.parcel.payload) return 0;
    const int left = (int) (relay::groups_for(s.parcel.words) - s.parcel.sent), n = s.ration && (int) s.ration < left ? (int) s.ration : left;
    return (n + blocks - 1) / blocks;
}
#endif

template <class W, int COLS, int STEP = image_bytes(COLS, 64), class Y = float>
static void wide(Side& s, const uint8_t* w, const u32* image, Y* y, int rows, int step, int T, Cut cut = {}) {
    const WideLaunch L = wide_launch<COLS>(rows, T);
    const int batches = s.run.batches;
#ifndef FORGE_LANES
    if constexpr (std::is_same_v<W, RowsQ5K> || COLS == HC_DIM) {
        if (const int lines = posted(s, L.blocks)) {
            const auto [p, n] = carried(s);
            s.run.batches = L.batches + lines;
            s.go(L.blocks, 256, k_wide_post<W, COLS, STEP, Y>, p.payload, p.tx, p.rx_stop, p.ledger, p.read, p.tag, p.site, p.words, p.flags, p.sent, n,
                 w, image, y, rows, step, T, L.run, L.teams, cut.rows, cut.parts, cut.all ? cut.all : COLS / 256);
            s.run.batches = batches;
            return;
        }
    }
    drop(s);
#endif
    s.run.batches = L.batches;
    s.go(L.blocks, 256, k_wide<W, COLS, STEP, Y>, w, image, y, rows, step, T, L.run, L.teams, cut.rows, cut.parts, cut.all ? cut.all : COLS / 256);
    s.run.batches = batches;
}

template <class W, int COLS, int STEP>
static void wide_gated(Side& s, const uint8_t* gate, const uint8_t* up, const u32* image, float* y, int rows, int T) {
    const WideLaunch L = wide_launch<COLS>(2 * rows, T);
    const int batches = s.run.batches;
#ifndef FORGE_LANES
    if constexpr (std::is_same_v<W, RowsQ5K> && COLS == H) {
        if (const int lines = posted(s, L.blocks)) {
            const auto [p, n] = carried(s);
            s.run.batches = L.batches + lines;
            s.go(L.blocks, 256, k_gated_post<W, COLS, STEP>, p.payload, p.tx, p.rx_stop, p.ledger, p.read, p.tag, p.site, p.words, p.flags, p.sent, n, gate, up, image, y, rows, rows, T, L.run, L.teams);
            s.run.batches = batches;
            return;
        }
    }
    drop(s);
#endif
    s.run.batches = L.batches;
    s.go(L.blocks, 256, k_wide_gated<W, COLS, STEP>, gate, up, image, y, rows, rows, T, L.run, L.teams);
    s.run.batches = batches;
}

static Half* halves(float* p) { return (Half*) p; }

#ifndef FORGE_LANES
template <class X>
__global__ void __launch_bounds__(256) k_read_up_post(const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 site, u32 words, u32 flags, u32 sent, u32 count,
                                                      const u32* head_, const u32* runs_, const u32* a_, const u32* b_, const u32* image_, const u32* member_, u32* hid_) {
    __shared__ float lds_[kFeedLds];
    if (post_first((LdsReal*) lds_, 1, payload, tx, rx_stop, ledger, read, tag, site, words, flags, sent, count)) return;
    read_up<X>((LdsReal*) lds_, head_, runs_, a_, b_, image_, member_, hid_);
}
#endif

static void read_hc(Side& s, const uint8_t* down, const uint8_t* up, const uint8_t* inject, float* mixed, u32* image, int T) {
#ifndef FORGE_LANES
    s.ration = DOWN_PIECES;
#endif
    s.native ? wide<RowsQ5K, HC_DIM>(s, down, s.rd_wide, s.rd_parts, HC_LR, HC_LR, T) : wide<RowsQ8, HC_DIM>(s, down, s.rd_wide, s.rd_parts, HC_LR, HC_LR, T);
#ifndef FORGE_LANES
    s.ration = INJECT_PIECES;
#endif
    if (inject) wide<RowsQ8, HC_DIM>(s, inject, s.rd_wide, s.rd_inject, HC, HC, T);
#ifndef FORGE_LANES
    s.ration = 0;
#endif
    once(s, (T + 7) / 8, 256, k_read_low, s.rd_parts, inject ? s.rd_inject : nullptr, s.rd_low, s.inject, T);
    s.native ? wide<RowsQ5K, HC_LR, LOW_IMAGE * 4>(s, up, s.rd_low, halves(s.gate), HC_DIM, HC_DIM, T) : wide<RowsQ6K, HC_LR, LOW_IMAGE * 4>(s, up, s.rd_low, halves(s.gate), HC_DIM, HC_DIM, T);
    once(s, T, 256, k_read_mean, halves(s.xn), halves(s.gate), mixed, image);
}

#ifndef FORGE_LANES
__global__ void __launch_bounds__(256) k_read_next_post(const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 site, u32 words, u32 flags, u32 sent, u32 count,
                                                        float* res_, const Half* local_, const Half* peer_, const Half* shared_, const float* gate_, const float* fix_, const float* inject_,
                                                        const float* gamma_, Half* xn_, u32* image_, float eps) {
    __shared__ float lds_[(HC + 2) * 8];
    if (post_first((LdsReal*) lds_, 1, payload, tx, rx_stop, ledger, read, tag, site, words, flags, sent, count)) return;
    read_next((LdsReal*) lds_, res_, local_, peer_, shared_, gate_, fix_, inject_, gamma_, xn_, image_, eps);
}
#endif
static void read_combine(Side& s, int n, const Half* shared, const float* gate, const float* fix, const float* norm) {
#ifndef FORGE_LANES
    s.ration = COMBINE_PIECES;
    if (posted(s, n) == 1) {
        const auto [p, m] = carried(s);
        s.ration = 0;
        const int batches = std::exchange(s.run.batches, 2);
        s.go(n, 256, k_read_next_post, p.payload, p.tx, p.rx_stop, p.ledger, p.read, p.tag, p.site, p.words, p.flags, p.sent, m,
             s.res, s.rd_own, s.rd_take, shared, gate, fix, s.inject, norm, halves(s.xn), s.rd_wide, RMS_EPS);
        s.run.batches = batches;
        return;
    }
    s.ration = 0;
#endif
    once(s, n, 256, k_read_next, s.res, s.rd_own, s.rd_take, shared, gate, fix, s.inject, norm, halves(s.xn), s.rd_wide, RMS_EPS);
}

struct Rows {
    int from, n;
    u32* image(const Side& s) const { return s.rd_image + (size_t) from * IMAGE; }
    const u32* mixer(const Side& s) const { return s.rd_mixer + (size_t) from * IMAGE; }
};

static void read_gdn_in(Side& s, const LayerWeights& w, Rows r) {
    const u32* image = r.image(s);
    float *raw = s.gdn_raw + (size_t) r.from * DeltaHalf::ROW, *ab = s.gdn_ab + (size_t) r.from * 2 * DeltaHalf::VH;
    wide<RowsQ5K, H, IMAGE * 4>(s, w.gdn_qkv, image, raw, DeltaHalf::ROW, DeltaHalf::ROW, r.n, w.qkv_cut);
    wide<RowsQ5K, H, IMAGE * 4>(s, w.gdn_z, image, s.gdn_z + (size_t) r.from * GDN_A_HALF, GDN_A_HALF, GDN_A_HALF, r.n, w.z_cut);
    wide<RowsQ8, H, IMAGE * 4>(s, w.gdn_alpha, image, ab, DeltaHalf::VH, 2 * DeltaHalf::VH, r.n);
    wide<RowsQ8, H, IMAGE * 4>(s, w.gdn_beta, image, ab + DeltaHalf::VH, DeltaHalf::VH, 2 * DeltaHalf::VH, r.n);
}

template <class D> static void read_gdn_run(Side& s, const LayerWeights& w, int T) {
    if (g_eight) {
        const int batches = std::exchange(s.run.batches, run_blocks(T));
        s.go(D::KH, 128, k_block_keys<D>, s.gdn_raw, w.gdn_taps, w.gdn_past, s.gdn_qk, s.gdn_gram, T, 1e-6f);
        s.go(D::VH, 128, k_block_values<D>, s.gdn_raw, w.gdn_taps, w.gdn_past, s.gdn_ab, w.gdn_dt, w.gdn_rate, s.gdn_val, s.gdn_gates, T);
        s.mark("gdn_ready");
        once(s, D::VH, 128, k_block_run<D>, w.gdn_state, w.gdn_past, w.gdn_half, s.gdn_qk, s.gdn_gram, s.gdn_val, s.gdn_gates, s.gdn_raw, s.gdn_read, T, 1.f / sqrtf((float) D::S));
        s.mark("gdn_run");
        s.go(D::VH, 128, k_block_gate<D>, s.gdn_read, s.gdn_z, w.gdn_gamma, s.gdn_mixer, 1e-6f);
        s.run.batches = batches;
        s.mark("gdn_gate");
        return;
    }
    s.go(kChunkGroups<D>, 128, k_chunk_ready<D>, s.gdn_raw, s.ones, w.gdn_taps, w.gdn_past, s.gdn_qk, s.gdn_val, 1e-6f);
    once(s, D::VH, 128, k_chunk_run<D>, w.gdn_state, w.gdn_past, w.gdn_half, s.gdn_qk, s.gdn_val, s.gdn_ab, w.gdn_dt, w.gdn_rate,
         s.gdn_raw, s.ones, s.gdn_read, T, 1.f / sqrtf((float) D::S));
    s.go(D::VH, 128, k_chunk_gate<D>, s.gdn_read, s.gdn_z, s.ones, w.gdn_gamma, s.gdn_mixer, 1e-6f);
}

static void read_index_in(Side& s, const LayerWeights& w, Rows r, bool keys_only) {
    if (s.indexed && g_index8 && w.idx8) return wide<RowsQ8, H, IMAGE * 4>(s, w.idx8, r.image(s), s.idx_raw + (size_t) r.from * IDX_ROWS, keys_only ? IDX_D : IDX_ROWS, IDX_ROWS, r.n);
    if (s.indexed) dense(s, (const unsigned short*) w.idx_w, r.image(s), s.idx_raw + (size_t) r.from * IDX_ROWS, keys_only ? IDX_D : IDX_ROWS, r.n, IDX_ROWS);
}

static void read_index_half(Side& s, const LayerWeights& w, Rows own, int tiles) {
    s.run.batches = tiles;
    s.go(1, 128, k_idx_keys, s.idx_raw, w.idx_kn, s.rope_inc, w.idx_rows, w.idx_keys, w.idx_scale, s.step, 0, RMS_EPS);
    s.run.batches = own.n / B;
    s.go(B * IDX_QH, 128, k_idx_query, s.idx_raw + (size_t) own.from * IDX_ROWS, w.idx_qn, s.rope_inc, s.idx_q, s.step, own.from, RMS_EPS);
    for (int from = 0; from < own.n / B; from += IDX_LEG) {
        const int n = std::min(own.n / B - from, IDX_LEG), row = own.from + from * B, blocks = (s.at + row + n * B) / IDX_BLOCK;
        const bool distant = blocks > IDX_PER * IDX_NEAR;
        s.run.batches = n;
        s.go((blocks + 31) / 32, 32, k_idx_score, s.idx_q + (size_t) from * IDX_ASKED, w.idx_keys, w.idx_scale, s.idx_scores, blocks);
        s.go(B, distant ? IDX_FAR : IDX_NEAR, distant ? k_idx_select<IDX_FAR> : k_idx_select<IDX_NEAR>, s.idx_scores, s.idx_blocks + (size_t) row * IDX_LIST, s.idx_list + row, s.step, row, row);
    }
    s.run.batches = tiles;
}

static void read_qsa_in(Side& s, const LayerWeights& w, Rows r, bool ends) {
    const u32* image = r.image(s);
    const auto part = [&](const uint8_t* from, float* to, int rows) {
        s.native ? wide<RowsQ5K, H, IMAGE * 4>(s, from, image, to + (size_t) r.from * rows, rows, rows, r.n) : wide<RowsQ8, H, IMAGE * 4>(s, from, image, to + (size_t) r.from * rows, rows, rows, r.n);
    };
    if (!ends) part(w.qsa_q, s.qsa_qfull, QSA_QFULL_HALF);
    part(w.qsa_k, s.qsa_k, QSA_KV_HALF);
    part(w.qsa_v, s.qsa_v, QSA_KV_HALF);
}

static void read_qsa_run(Side& s, const LayerWeights& w, bool ends, bool halved) {
    const bool picked = halved || run_indexer(s, w, nullptr, nullptr, 0, true, ends);
    const int tiles = s.run.batches, cells = s.at + tiles * B;
    const int span = picked ? attn_span(IDX_SPAN, g_attn_teams / tiles) : page_span<AttnHalf>(cells, tiles);
    const int runs = picked ? (IDX_SPAN + span - 1) / span : page_runs<AttnHalf>(cells, span);
    s.mark("indexer");
    s.go(1, 32, k_qsa_meta, s.step, 0, s.qsa_pos, s.qsa_slot, s.qsa_lo, s.qsa_hi, s.qsa_anc, s.qsa_refs, s.qsa_list);
    s.go((B * (AttnHalf::QH + 2 * AttnHalf::KVH) + 7) / 8, 256, k_qsa_prep<AttnHalf, B, QSA_ROT>, s.qsa_qfull, s.qsa_k, s.qsa_v,
         w.qsa_qn, w.qsa_kn, s.rope_inc, s.qsa_pos, s.qsa_slot, s.qsa_q, w.kv_k, w.kv_v, s.qsa_qf, w.kv_meta, RMS_EPS, QSA_SCORE);
    if (ends) return;
    if (picked)
        s.go(AttnRows::jobs(B, runs), AttnRows::WV * 32, k_attn_rows, w.kv_k, w.kv_v, s.qsa_q, w.kv_meta, s.qsa_qf, s.idx_blocks, s.idx_list, s.qsa_part, s.qsa_zr, span);
    else
        s.go(AttnHalf::jobs(B, runs), AttnHalf::WV * 32, k_attn<AttnHalf, B, false>, w.kv_k, w.kv_v, s.qsa_q, w.kv_meta, s.qsa_qf, s.qsa_refs,
             (const u32*) nullptr, s.qsa_list, s.qsa_anc, s.qsa_lo, s.qsa_hi, s.qsa_part, s.qsa_zr, span, 1, 0.f);
    s.go(B, 128, k_attn_fin<AttnHalf, B, 4, 1>, s.qsa_part, s.qsa_zr, s.qsa_qfull, s.ones, (float*) nullptr, (float*) nullptr, s.gdn_mixer, (u32*) nullptr,
         runs, QSA_QFULL_HALF, QSA_HD, 2 * QSA_HD);
}

template <class X> static void read_picked(Side& s, const LayerWeights& w, int most) {
    const int teams = most * (F / 32);
#ifndef FORGE_LANES
    if (posted(s, teams) == 1) {
        const auto [p, n] = carried(s);
        const int batches = std::exchange(s.run.batches, 2);
        s.go(teams, 256, k_read_up_post<X>, p.payload, p.tx, p.rx_stop, p.ledger, p.read, p.tag, p.site, p.words, p.flags, p.sent, n,
             s.rd_head, s.rd_runs, w.plane_a, w.plane_b, s.rd_image, s.rd_member, s.rd_hid);
        s.run.batches = batches;
    } else
#endif
        once(s, teams, 256, k_read_up<X>, s.rd_head, s.rd_runs, w.plane_a, w.plane_b, s.rd_image, s.rd_member, s.rd_hid);
    s.mark("expert_up");
    if (g_half_stage) once(s, most * (H / 256), 256, k_read_down<X, Half>, s.rd_head, s.rd_runs, w.plane_a, w.plane_b, s.rd_hid, halves(s.rd_stage));
    else once(s, most * (H / 256), 256, k_read_down<X, float>, s.rd_head, s.rd_runs, w.plane_a, w.plane_b, s.rd_hid, s.rd_stage);
    s.mark("expert_down");
}

static void read_experts(Side& s, const LayerWeights& w, int T) {
    once(s, 1, 256, k_read_plan, s.rd_image, w.where, s.rd_head, s.rd_runs, s.rd_member, s.rd_slot, T * K);
    s.mark("expert_plan");
    w.plane_b ? read_picked<PlaneExperts>(s, w, most_runs(T, (int) s.most_experts)) : read_picked<RowExperts>(s, w, most_runs(T, (int) s.most_experts));
}

static void read_sum(Side& s, const u32* image, int from, int n, Half* to) {
    if (g_half_stage) once(s, n, 256, k_read_sum<Half>, image, s.rd_slot + (size_t) from * K, halves(s.rd_stage), to);
    else once(s, n, 256, k_read_sum<float>, image, s.rd_slot + (size_t) from * K, s.rd_stage, to);
}

static void read_shared_up(Side& s, const LayerWeights& w, Rows r) {
    const uint8_t* up = s.native ? w.shared_up2 : w.shared_up + (size_t) F * (H / 256) * RowsQ8::BYTES;
    s.native ? wide_gated<RowsQ5K, H, IMAGE * 4>(s, w.shared_up, up, r.image(s), s.gate_up, F, r.n) : wide_gated<RowsQ8, H, IMAGE * 4>(s, w.shared_up, up, r.image(s), s.gate_up, F, r.n);
    once(s, (r.n * (F / 256) + 7) / 8, 256, k_image<F, 64, GLU_IMAGE * 4>, s.gate_up, s.rd_glu, r.n);
}
static void read_shared_down(Side& s, const LayerWeights& w, Rows r) {
    s.native ? wide<RowsQ5K, F, GLU_IMAGE * 4>(s, w.shared_down, s.rd_glu, halves(s.sh_out), H, H, r.n) : wide<RowsQ8, F, GLU_IMAGE * 4>(s, w.shared_down, s.rd_glu, halves(s.sh_out), H, H, r.n);
    s.native ? dense(s, w.shared_gate16, s.mixed, s.sg, 1, r.n) : dense(s, w.shared_gate, s.mixed, s.sg, 1, r.n);
}

static void pick_head(Side& s, const float* part, int rows, float* out_logits) {
    if (s.head_keep == 1) {
        s.go(4 * B, 256, k_head_argmax4, part, rows, B, (int) s.head_start, s.best_id, s.best_value);
    } else if (s.head_keep > 1) {
        const int teams = (rows + 511) / 512;
        s.go(B * teams, 32, k_head_gmax, part, s.most, rows, teams);
        s.go(B, 256, k_head_thr, s.most, s.bar, s.some_count, teams, s.head_keep);
        s.go(B * teams, 32, k_head_cand, part, s.bar, s.some_count, s.some_id, s.some_value, rows, teams, (int) s.head_start);
        s.go(B, 256, k_head_some, s.some_count, s.some_id, s.some_value, s.best_id, s.best_value);
    } else if (rows == V_ALL) {
        s.go((B * V_ALL + 31) / 32, 32, k_copy_f32, part, out_logits, B * V_ALL);
    } else {
        s.go((B * HEAD_HUB + 255) / 256, 256, k_scatter_logits<HEAD_HUB>, part, (int) s.head_start, V_ALL, out_logits);
    }
}

static void run_head_local(Side& s, float* out_logits) {
    static_assert(HEAD_HUB == HEAD_TWIN && HEAD_ROWS == B);
    if (g_proj_r2) s.go((HEAD_HUB + 15) / 16, 256, k_proj_q6k_r2<H, B>, s.head, s.h_fx, s.h_sc, s.head_part, HEAD_HUB);
    else s.go((HEAD_HUB + 7) / 8, 256, k_proj_q6k<H, B>, s.head, s.h_fx, s.h_sc, s.head_part, HEAD_HUB);
    pick_head(s, s.head_part, HEAD_HUB, out_logits);
}

struct Whole {
    struct Layer {
        float *state = nullptr, *past = nullptr, *tail = nullptr, *spare = nullptr, *pooled_scale = nullptr;
        u32* pooled = nullptr;
        u32 *k = nullptr, *v = nullptr;
        Half *ks = nullptr, *vs = nullptr;
        u32 *near_k = nullptr, *near_v = nullptr;
        Half *near_ks = nullptr, *near_vs = nullptr;
        const int* seat = nullptr;
    };
    std::vector<Layer> layer;
    float* words = nullptr;
};
constexpr int HAND_BLOCKS = 768, HAND_LEGS = 4, HAND_WORDS = 2 * BLOCK_WORDS + 2 * BLOCK_SCALES;
constexpr int HAND_STATE = (int) DeltaHalf::state_words(), HAND_LEG = HAND_BLOCKS * (HAND_WORDS + IDX_D) + 4 * IDX_D;
static_assert((size_t) HAND_LEG * 4 <= LEG_BYTES && (size_t) HAND_STATE + PAST_WORDS <= (size_t) HAND_LEG && (size_t) SHARE * K * H >= 2 * (size_t) HAND_LEG);

struct Engine {
    struct Flight {
        u32 key = 0, read = 0, first = 0;
        int slot = 0;
        bool gated = false;
        double from = 0;
    };

    Side hub, twin;
    int layers = 0;
    float *emb_host = nullptr, *ple_host = nullptr, *logits_host = nullptr;
    u32 *step_host = nullptr, *notes_host = nullptr;
    int owed = 0;
    int slot = 0;
    bool gather = false;
    bool one_program = false, beside = false, stays = false;
    double room_ms = 0;
#ifdef FORGE_WHOLE
    bus::Card aid;
    Launch aid_run;
    bool launched_before = false;
#endif
    double launched = 0;
    float *trace = nullptr, *given = nullptr, *taps = nullptr;
#ifdef FORGE_LANES
    HostWire wire;
#else
    relay::Relay wire;
    static constexpr int GAVE_UP = 8;
    tp::V* flag = nullptr;
    u32 tries = 0;
#endif

    Engine() = default;
    Engine(const std::string& p_hub, const std::string& p_twin, int want_layers, [[maybe_unused]] bool finish_later = false) : layers(want_layers) {
#ifndef FORGE_LANES
        bus::Card cards[3];
        bool three = false;
#ifdef FORGE_WHOLE
        int seen = 0;
        three = whole::holds(p_hub) && hipGetDeviceCount(&seen) == hipSuccess && seen == 3;
#endif
        if (three) bus::select({3, 6, 12}, cards);
        else bus::select({3, 6}, cards);
        hub.mem.card = cards[0];
        twin.mem.card = cards[1];
#endif
#ifdef FORGE_WHOLE
        if (whole::holds(p_hub)) {
            const char* copies = std::getenv("FORGE_QWEN_COPIES");
            if (three && !(copies && *copies == '0')) aid = cards[2];
            open_whole(p_hub);
            if (!finish_later) whole::finish();
            return;
        }
#endif
        {
#ifdef FORGE_LANES
            hub.roomy = twin.roomy = env_flag("FORGE_QWEN_ROOM", false);
#endif
            auto other = std::async(std::launch::async, [&] { load_side(twin, p_twin, layers); });
            load_side(hub, p_hub, layers);
            other.get();
        }
        if (g_native) load_trunk({&hub, &twin}, layers, g_leap);
        else {
            load_indexer(hub, p_hub);
            load_indexer(twin, p_twin);
            if (g_wide && hub.tp_trunk && twin.tp_trunk) lend_trunk(hub, twin);
        }
        if (!g_leap.empty()) load_experts({&hub, &twin}, layers);
        if (!g_fix.empty()) load_fix({&hub, &twin}, layers, g_fix);
        if (!hub.hub || !hub.has_trunk) quit("first pack must be the hub with trunk weights");
        if (twin.hub) quit("second pack must be the twin");
        if (hub.tp_trunk != twin.tp_trunk) quit("hub and twin packs disagree on tp_trunk mode");
        if (hub.expert_start != 0 || twin.expert_start != hub.expert_count || hub.expert_count + twin.expert_count != NE)
            quit("hub and twin expert ranges do not partition 0..255");
        if (layers == LAYERS && (hub.head_start != 0 || twin.head_start != HEAD_HUB || hub.head_count != HEAD_HUB || twin.head_count != HEAD_TWIN))
            quit("hub and twin head ranges must be 124160/124160");
        open_mail();
        logits_host = hub.mem.shared<float>((size_t) MAX_HEAD * B * V_ALL);
#ifndef FORGE_HIP_BUILD_DLL
        trace = hub.mem.get<float>((size_t) layers * MAX_HEAD * B * HC_DIM);
        given = hub.mem.get<float>((size_t) layers * MAX_HEAD * B * HC_DIM);
#endif
#ifdef FORGE_LANES
        for (Side* s : {&hub, &twin}) s->open_leases();
        wire.open();
#else
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            ok(hipDeviceSynchronize());
            ok(hipStreamCreate(&s->run.stream));
            s->clock = s->mem.get<u32>(4096);
        }
        open_wire();
#endif
    }

    void open_mail() {
        emb_host = hub.mem.shared<float>((size_t) HOST_SLOTS * TILES * B * H);
        ple_host = hub.mem.shared<float>((size_t) HOST_SLOTS * TILES * B * H);
        step_host = hub.mem.shared<u32>(HOST_SLOTS * STEP_WORDS);
        notes_host = hub.mem.shared<u32>(HOST_SLOTS * 16);
        for (Side* s : {&hub, &twin}) s->step = s->mem.get<u32>(STEP_WORDS);
    }

#ifndef FORGE_LANES
    void open_wire() {
        flag = (tp::V*) hub.mem.shared<u32>(16);
        watch.at("opening PeerChannel relay", 0, 15);
        if (!wire.open({hub.mem.card.dev, hub.run.stream}, {twin.mem.card.dev, twin.run.stream}, RELAY_SITES, LEG_BYTES, RELAY_RING))
            quit("PeerChannel relay failed to open");
        if (!wire.channel().direct() || wire.channel().pinned_bytes()) quit("direct VRAM required");
        QWEN_SAY("link: %s (sites=%u, max_bytes=%zu)\n", wire.channel().direct() ? "card to card (direct VRAM)" : "through host memory",
                    RELAY_SITES, LEG_BYTES);
    }
#endif

#ifdef FORGE_WHOLE
    Engine(const Engine& writer, const std::string& folder) : layers(LAYERS), beside(true) {
        Side* const both_sides[2] = {&hub, &twin};
        const Side* const from[2] = {&writer.hub, &writer.twin};
        for (int c = 0; c < 2; ++c) {
            Side& s = *both_sides[c];
            const whole::Experts held = whole::experts(c);
            s.mem.card = from[c]->mem.card;
            s.run.stream = from[c]->run.stream;
            s.hub = s.has_trunk = !c;
            s.tp_trunk = s.native = s.beside = s.roomy = true;
            s.expert_count = s.most_experts = (u32) held.each;
            s.layer.resize(LAYERS);
            for (int l = 0; l < LAYERS; ++l) {
                LayerWeights& w = s.layer[l];
                u32 where[NE * 2];
                for (int e = 0; e < NE; ++e) where[e * 2] = where[e * 2 + 1] = (u32) held.slot[l * NE + e];
                u32* to = s.mem.get<u32>(NE * 2);
                s.mem.put(to, where, sizeof(where));
                w.where = to;
                w.plane_a = (const u32*) held.base;
                own_state(s, w, l);
            }
            alloc_common(s, LAYERS);
        }
        load_trunk(both_sides, LAYERS, folder + "/", {whole::weight, whole::twin_gate});
        load_fix(both_sides, LAYERS, folder + "/undo_stock.bin");
        open_mail();
        for (Side* s : both_sides) s->clock = s->mem.get<u32>(4096);
        open_wire();
        watch.at("reading", 0, 1e9);
    }

    size_t room_bytes(bool on_twin) const { return on_twin ? twin.room_bytes : hub.room_bytes; }

    static Whole writer_state() {
        Whole w;
        w.words = whole::table_past();
        for (int l = 0; l < LAYERS; ++l) {
            const whole::Layer x = whole::layer(l);
            w.layer.push_back({x.state, x.past, x.tail, x.spare, x.pooled_scale, (u32*) x.pooled_bytes, (u32*) x.k, (u32*) x.v, (Half*) x.k_scale, (Half*) x.v_scale,
                               (u32*) x.near_k, (u32*) x.near_v, (Half*) x.near_k_scale, (Half*) x.near_v_scale, x.seat});
        }
        return w;
    }

    void open_whole(const std::string& folder) {
        one_program = true;
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            ok(hipStreamCreate(&s->run.stream));
        }
        if (aid.dev >= 0) {
            ok(hipSetDevice(aid.dev));
            ok(hipStreamCreate(&aid_run.stream));
        }
        whole::open(hub.mem.card.dev, twin.mem.card.dev, aid.dev, hub.run.stream, twin.run.stream, aid_run.stream, folder);
        emb_host = whole::words_in();
        ple_host = whole::tables_in();
        notes_host = hub.mem.shared<u32>(16);
        flag = (tp::V*) hub.mem.shared<u32>(16);
        logits_host = hub.mem.shared<float>((size_t) whole::Shape::rows * V_ALL);
    }

    Flight submit_whole(bool want_head) {
        Flight f;
        f.from = seconds();
        f.gated = true;
        f.key = ++tries;
        if (!std::exchange(launched_before, true)) open(f);
        hub.run.batches = twin.run.batches = 1;
        whole::prepare();
        hub.go(1, 32, k_gate, flag, f.key);
        twin.go(1, 32, k_gate, flag, f.key);
        if (whole::aided()) {
            ok(hipSetDevice(aid.dev));
            aid_run.batches = 1;
            aid_run(1, 32, k_gate, flag, f.key);
            ok(aid_run.status);
        }
        const int most = !want_head ? 0 : searches(hub.head_keep) ? hub.head_keep : -1;
        whole::submit(most, (int) HEAD_SOME, hub.best_id, hub.best_value);
        if (most < 0) hub.go((whole::Shape::rows * V_ALL + 31) / 32, 32, k_copy_f32, whole::scores(), logits_host, whole::Shape::rows * V_ALL);
        whole::note(false, notes_host + 12, f.key);
        whole::note(true, notes_host + 4, f.key);
        for (Side* s : {&hub, &twin}) ok(s->run.status);
        launched = seconds() - f.from;
        return f;
    }
#endif

    bool searches(int most) const {
#ifdef FORGE_WHOLE
        static const bool on = [] { const char* v = std::getenv("FORGE_QWEN_SEARCH"); return !v || *v != '0'; }();
        return one_program && on && most > 0 && most <= whole::Shape::searched;
#else
        (void) most;
        return false;
#endif
    }
    int most_rows() const {
#ifdef FORGE_WHOLE
        if (one_program) return whole::Shape::rows;
#endif
        return B;
    }
    int width(int count) const { return one_program ? std::min(most_rows(), count) : B; }
    int positions() const {
#ifdef FORGE_WHOLE
        if (one_program) return whole::Shape::context;
#endif
        return CONTEXT;
    }
    void tap(float* to) {
        taps = to;
#ifdef FORGE_WHOLE
        if (one_program) whole::tap(to, 5 * H);
#endif
    }
    void see() {
#ifdef FORGE_WHOLE
        if (one_program) whole::see();
#endif
    }
    void plain(int from, int upto) {
#ifdef FORGE_WHOLE
        if (one_program) whole::plain(from, upto);
#else
        (void) from;
        (void) upto;
#endif
    }
    void stood(int position) {
        owed = 0;
#ifdef FORGE_WHOLE
        if (one_program) whole::stand(position);
#else
        (void) position;
#endif
    }

    ~Engine() {
#ifdef FORGE_WHOLE
        if (one_program) {
            if (aid.dev >= 0) {
                (void) hipSetDevice(aid.dev);
                (void) hipStreamSynchronize(aid_run.stream);
            }
            whole::close();
        } else
#endif
#ifndef FORGE_LANES
        (void) wire.close();
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            if (s->run.stream && !beside) (void) hipStreamDestroy(s->run.stream);
        }
#endif
    }

    void reset() {
#ifndef FORGE_LANES
        flag[GAVE_UP] = 0;
#endif
#ifdef FORGE_WHOLE
        if (one_program) {
            whole::reset();
            owed = 0;
            return;
        }
#endif
        reset_state(hub);
        reset_state(twin);
        owed = 0;
    }

#ifndef FORGE_LANES
    bool ran_early(const Flight& f) const { return f.first && flag[GAVE_UP] && (int) (flag[GAVE_UP] - f.first) >= 0; }

    void wait(double from) {
        std::vector<std::pair<int, hipStream_t>> all;
        for (Side* s : {&hub, &twin}) all.push_back({s->mem.card.dev, s->run.stream});
#ifdef FORGE_WHOLE
        if (one_program && aid.dev >= 0) all.push_back({aid.dev, aid_run.stream});
#endif
        for (const auto& [card, stream] : all) {
            ok(hipSetDevice(card));
            for (;;) {
                const hipError_t e = hipStreamQuery(stream);
                if (e == hipSuccess) break;
                if (e != hipErrorNotReady) quit(hipGetErrorName(e));
                if (seconds() - from > 20.0) quit("a pass did not end in 20 s", 3);
            }
        }
    }

#endif

    int held = 0;
    bool hold(int words) {
        leave();
        if (!enter(0, words)) return false;
        held = words;
        return true;
    }

    bool enter(int from, int upto) {
        room_ms = 0;
        if (!hub.roomy || stays || held >= upto) return true;
        leave();
        const double since = seconds();
        auto other = std::async(std::launch::async, [&] { return twin.open_room(from, upto); });
        const bool mine = hub.open_room(from, upto), its = other.get();
        room_ms = 1e3 * (seconds() - since);
        if (mine && its) return true;
        leave();
        return false;
    }
    void leave() {
        if (!hub.roomy || stays || (hub.room.empty() && twin.room.empty())) return;
#ifndef FORGE_LANES
        wait(seconds());
#endif
        const double since = seconds();
        for (Side* s : {&hub, &twin}) {
#ifndef FORGE_LANES
            s->parcel = {};
#endif
            s->close_room();
        }
        taps = nullptr;
        held = 0;
        room_ms += 1e3 * (seconds() - since);
    }

#ifndef FORGE_LANES
    void settle_owed() {
#ifdef FORGE_WHOLE
        if (one_program) {
            whole::settle(owed);
            wait(seconds());
            owed = 0;
            return;
        }
#endif
        if (!owed) return;
        step_host[1] = (u32) owed;
        hub.run.batches = twin.run.batches = 1;
        for (Side* s : {&hub, &twin}) {
            s->run.status = hipSuccess;
            s->go(1, 32, k_step_in, step_host, s->step);
            if (s->has_trunk) fold_ple_owed(*s);
            for (const LayerWeights& w : s->layer) {
                if (!w.gdn_state) continue;
                if (s->tp_trunk) fold_owed<DeltaHalf>(*s, w);
                else fold_owed<DeltaD>(*s, w);
            }
            ok(s->run.status);
            (void) hipStreamQuery(s->run.stream);
        }
        wait(seconds());
        owed = 0;
    }
#endif

    void defer(bool on) {
        if (on && g_prog_gdn) quit("the one-program recurrence folds its own rows");
        hub.defer = twin.defer = on;
    }

    void keep_best(int most) {
        for (Side* s : {&hub, &twin}) {
            if (!s->best_id) {
                s->best_id = s->mem.shared<int>(most_rows() * (1 + HEAD_SOME));
                s->best_value = s->mem.shared<float>(most_rows() * HEAD_SOME);
                s->most = s->mem.get<float>(B * 512);
                s->bar = s->mem.get<float>(B);
                s->some_count = s->mem.get<int>(B);
                s->some_id = s->mem.get<int>(B * HEAD_SOME);
                s->some_value = s->mem.get<float>(B * HEAD_SOME);
                std::fill_n(s->best_value, most_rows() * HEAD_SOME, -INFINITY);
                std::fill_n(s->best_id, most_rows(), 0);
            }
            s->head_keep = most;
        }
    }

    int best(int row, float* score = nullptr) const {
        int id = 0;
        float value = -INFINITY;
        for (const Side* s : {&hub, &twin})
            for (int k = row * 4; k < row * 4 + 4; ++k)
                if (s->best_value[k] > value || (s->best_value[k] == value && s->best_id[k] < id)) {
                    value = s->best_value[k];
                    id = s->best_id[k];
                }
        if (score) *score = value;
        return id;
    }

    void send_in(int leg, int site, int n, int start, bool gated) {
        u32* payload = hub.wire_tx + start * HUB_WIRE_WORDS;
#ifdef FORGE_LANES
        (void)leg; (void)gated;
        wire.xfer(0, site, payload, twin.wire_rx, n * HUB_WIRE_WORDS);
#else
        if (!wire.give(0, 2 * leg, site, payload, n * HUB_WIRE_WORDS)) quit("activation relay", 4);
        if (!gated) {
            hub.mem.here();
            (void) hipStreamQuery(hub.run.stream);
        }
        if (!wire.take(1, 2 * leg, site, twin.wire_rx, n * HUB_WIRE_WORDS)) quit("activation relay", 4);
#endif
    }

    void send_trunk_in(int leg, int site, int n, int start, bool gated) {
        u32* payload = hub.wire_tx + start * TRUNK_WIRE_WORDS;
#ifdef FORGE_LANES
        (void)leg; (void)gated;
        wire.xfer(0, site, payload, twin.wire_rx, n * TRUNK_WIRE_WORDS);
#else
        if (!wire.give(0, 2 * leg, site, payload, n * TRUNK_WIRE_WORDS)) quit("trunk relay", 4);
        if (!gated) {
            hub.mem.here();
            (void) hipStreamQuery(hub.run.stream);
        }
        if (!wire.take(1, 2 * leg, site, twin.wire_rx, n * TRUNK_WIRE_WORDS)) quit("trunk relay", 4);
#endif
    }

    void trunk_tp2(int l, int tiles, bool gated) {
        const bool is_qsa = (l % 4 == 3);
        const int legs = tiles > 1 ? 2 : 1;
        const int split = (tiles + 1) / 2;
        hub.run.batches = tiles;
        if (!(g_prog_hc && tiles == 1))
            hub.go(1, 256, k_pack_trunk_wire, hub.h_fx, hub.h_fs, hub.h_sc, hub.wire_tx);
        for (int j = 0; j < legs; ++j) {
            const int first = j * split, n = std::min(tiles - first, split), site = l * 4 + j;
            hub.run.batches = twin.run.batches = n;
            send_trunk_in(j, site, n, first, gated);
            twin.mark("take_trunk");
            twin.go(1, 256, k_unpack_trunk_wire, twin.wire_rx, twin.h_fx, twin.h_fs, twin.h_sc);
            if (!is_qsa) run_gdn_half(twin, twin.layer[l], 0, j == 0, j + 1 == legs);
            else run_qsa_half(twin, twin.layer[l], first * B, 0);
            twin.mark(is_qsa ? "qsa_twin" : "gdn_twin");
            const float* twin_out = is_qsa ? twin.qsa_o : twin.gdn_y;
#ifdef FORGE_LANES
            wire.xfer(1, site, (const u32*) twin_out, (u32*) hub.peer_partial + first * TWIN_WIRE_WORDS, n * TWIN_WIRE_WORDS);
            (void) gated;
#else
            if (!wire.give(1, 2 * j + 1, site, (const u32*) twin_out, n * TWIN_WIRE_WORDS)) quit("trunk return", 4);
            if (!gated) {
                twin.mem.here();
                (void) hipStreamQuery(twin.run.stream);
            }
#endif
            twin.mark("give_trunk");
            if (!is_qsa) run_gdn_half(hub, hub.layer[l], first, j == 0, j + 1 == legs);
            else run_qsa_half(hub, hub.layer[l], first * B, first);
        }
        hub.run.batches = tiles;
        hub.mark(is_qsa ? "qsa" : "gdn");
#ifndef FORGE_LANES
        for (int j = 0; j < legs; ++j) {
            const int first = j * split, n = std::min(tiles - first, split);
            if (!wire.take(0, 2 * j + 1, l * 4 + j, (u32*) hub.peer_partial + first * TWIN_WIRE_WORDS, n * TWIN_WIRE_WORDS))
                quit("trunk receive", 4);
        }
#endif
        hub.mark("take_trunk_peer");
        hub.go(B * (H / 128), 32, k_hc_write_tp2_wide<H, HC, B>, hub.res, is_qsa ? hub.qsa_o : hub.gdn_y, hub.peer_partial, hub.inject);
    }

    bool paired = false;
    int turn = 0;
    static constexpr int TURN_RING = RELAY_RING / 2;
    u32 lane(int card) const { return (u32) (card + 2 * turn); }
    void post(int card, int site, const void* from, size_t words) {
#ifndef FORGE_LANES
        Side& s = card ? twin : hub;
        if (s.native) {
            drop(s);
            const auto keep = [&](u32, u32, auto*, const u32* payload, tp::V* tx, tp::V* rx_stop, u32* ledger, u32 read, u32 tag, u32 at, u32 count, u32 flags) {
                s.parcel = {payload, tx, rx_stop, ledger, read, tag, at, count, flags};
            };
            if (!wire.give(keep, card, lane(card), (u32) site, (const u32*) from, (u32) words)) quit("reading, post", 4);
            return;
        }
#endif
        send(card, site, from, words);
    }
    void send(int card, int site, const void* from, size_t words) {
#ifdef FORGE_LANES
        wire.give(card, (u32) site, (const u32*) from, (u32) words);
#else
        if (!wire.give(card, lane(card), (u32) site, (const u32*) from, (u32) words)) quit("reading, give", 4);
#endif
    }
    void take(int card, int site, void* to, size_t words) {
#ifdef FORGE_LANES
        wire.take(1 - card, (u32) site, (u32*) to, (u32) words);
#else
        Side& s = card ? twin : hub;
        if (!paired || s.parcel.site == (u32) site) drop(s);
        if (!wire.take(card, lane(1 - card), (u32) site, (u32*) to, (u32) words)) quit("reading, take", 4);
#endif
    }
    void post_out(int card, Side& s, int site, int n) {
        once(s, n, 256, k_fine_pack, s.rd_give, s.fine_give);
        s.mark("fine_pack");
        post(card, site, s.fine_give, (size_t) n * FINE);
    }
    void take_out(int card, Side& s, int site, int n) {
        take(card, site, s.fine_take, (size_t) n * FINE);
        s.mark("wait_fine");
        once(s, n, 256, k_fine_open, s.fine_take, s.rd_take);
        s.mark("fine_open");
    }
    template <class F1> void both(int tiles, F1&& on) {
        const int split = (tiles + 1) / 2 * B, rest = tiles * B - split;
        on(0, hub, Rows{0, split}, Rows{split, rest});
        on(1, twin, Rows{split, rest}, Rows{0, split});
    }

    void read_begin(int tiles) {
        both(tiles, [&](int, Side& s, Rows own, Rows) {
            s.run.batches = own.n / B;
            s.go(B, 256, k_broadcast_emb<H, HC, B>, emb_host + ((size_t) slot * TILES * B + own.from) * H, s.res);
            s.go((B * H + 31) / 32, 32, k_copy_f32, ple_host + ((size_t) slot * TILES * B + own.from) * H, s.ple_emb, B * H);
            read_norm(s, s.layer[0], own.n);
            s.mark("embed");
        });
    }

    static void read_norm(Side& s, const LayerWeights& w, int n) {
        once(s, n * HC, 256, k_read_norm, s.res, w.hc_attn_norm, halves(s.xn), s.rd_wide, RMS_EPS);
    }

    void read_ple(int tiles) {
        if (hub.defer) fold_ple_owed(hub);
        both(tiles, [&](int card, Side& s, Rows own, Rows) {
            const LayerWeights& w = s.layer[PLE_LAYER];
            if (s.native) {
                once(s, own.n, 256, k_read_image, s.ple_emb, (const u32*) nullptr, (const float*) nullptr, own.image(s));
                wide<RowsQ4K, H, IMAGE * 4>(s, (const uint8_t*) w.ple_key, own.image(s), s.ple_key, HC_DIM, HC_DIM, own.n);
                wide<RowsQ5K, H, IMAGE * 4>(s, (const uint8_t*) w.ple_value, own.image(s), s.ple_val, H, H, own.n);
            } else {
                dense(s, w.ple_key, s.ple_emb, s.ple_key, HC_DIM, own.n);
                dense(s, w.ple_value, s.ple_emb, s.ple_val, H, own.n);
            }
            once(s, own.n * HC, 256, k_read_ple, s.ple_key, w.ple_norm_key, s.res, w.ple_norm_query, s.ple_val, w.ple_norm_conv, s.ple_ng, RMS_EPS);
            if (card) take(1, HIST_SITE, s.ple_hist, (size_t) PLE_HIST * HC_DIM);
            once(s, own.n * (HC_DIM / 256), 256, k_read_conv, s.ple_hist, s.ple_ng, w.ple_conv1d, s.res);
            once(s, HC_DIM / 256, 256, k_read_past, s.ple_hist, s.ple_ng, own.n);
            send(card, HIST_SITE, s.ple_hist, (size_t) PLE_HIST * HC_DIM);
            read_norm(s, w, own.n);
        });
        take(0, HIST_SITE, hub.ple_hist, (size_t) PLE_HIST * HC_DIM);
        for (Side* s : {&hub, &twin}) s->mark("ple");
    }

    void read_layer(int l, int tiles, bool ends = false) {
        for (int part = 0; part < (ends ? 2 : 5); ++part) read_part(part, l, tiles, ends);
    }
    void read_part(int part, int l, int tiles, bool ends) {
        const int T = tiles * B, trunk = l * 4 + turn * TURN_RING, ffn = trunk + 2, picks = PICK_SITE + trunk, tap = l >= 20 && l <= 36 && l % 4 == 0 && taps ? (l - 20) / 4 : -1;
        const bool is_qsa = l % 4 == 3;
        constexpr int TAP_ROWS = LEG_BYTES / (H * 4);
        const int tap_site = TAP_SITE + tap * RELAY_RING + (paired ? trunk + 8 : l * 4 + RELAY_RING / 2) % RELAY_RING;
        const bool halved = is_qsa && !ends && hub.indexed && twin.indexed && hub.at + T > IDX_ALL;
        if (part == 0) both(tiles, [&](int card, Side& s, Rows own, Rows) {
            const LayerWeights& w = s.layer[l];
            read_hc(s, w.hc_attn_down, w.hc_attn_up, ends ? nullptr : w.hc_attn_inject, tap < 0 ? nullptr : s.mixed, own.image(s), own.n);
            post(card, trunk, own.image(s), (size_t) own.n * IMAGE);
            s.mark("hc_attn");
        });
        if (part == 1) both(tiles, [&](int card, Side& s, Rows own, Rows peer) {
            const LayerWeights& w = s.layer[l];
            if (!is_qsa) fold_owed<DeltaHalf>(s, w);
            is_qsa ? read_qsa_in(s, w, own, ends) : read_gdn_in(s, w, own);
            if (is_qsa) read_index_in(s, w, own, ends);
            s.mark(is_qsa ? "qsa_in" : "gdn_in");
            take(card, trunk, peer.image(s), (size_t) peer.n * IMAGE);
            s.mark("wait_mixer");
            if (is_qsa) read_index_in(s, w, peer, ends || halved);
            if (halved) {
                read_index_half(s, w, own, tiles);
                post(card, picks, s.idx_blocks + (size_t) own.from * IDX_LIST, (size_t) own.n * IDX_LIST);
                s.mark("indexer");
            }
            is_qsa ? read_qsa_in(s, w, peer, ends) : read_gdn_in(s, w, peer);
            s.mark(is_qsa ? "qsa_in" : "gdn_in");
            if (halved) {
                take(card, picks, s.idx_blocks + (size_t) peer.from * IDX_LIST, (size_t) peer.n * IDX_LIST);
                once(s, T / 32 + 1, 32, k_idx_list, s.idx_list, T);
                s.mark("wait_picks");
            }
            s.run.batches = tiles;
            is_qsa ? read_qsa_run(s, w, ends, halved) : s.native ? read_gdn_run<DeltaOwn>(s, w, T) : read_gdn_run<DeltaHalf>(s, w, T);
            s.mark(is_qsa ? "qsa_run" : "gdn_run");
            if (ends) return;
            once(s, T, 256, k_read_image, s.gdn_mixer, (const u32*) nullptr, (const float*) nullptr, s.rd_mixer);
            const auto put = [&](Rows r, Half* to) {
                if (s.native) return is_qsa ? wide<RowsQ5K, QSA_A_HALF, IMAGE * 4>(s, w.qsa_o, r.mixer(s), to, H, H, r.n, w.out_cut) : wide<RowsQ5K, GDN_A_HALF, IMAGE * 4>(s, w.gdn_out, r.mixer(s), to, H, H, r.n, w.out_cut);
                is_qsa ? wide<RowsQ8, QSA_A_HALF, IMAGE * 4>(s, w.qsa_o, r.mixer(s), to, H, H, r.n) : wide<RowsQ8, GDN_A_HALF, IMAGE * 4>(s, w.gdn_out, r.mixer(s), to, H, H, r.n);
            };
            put(peer, s.rd_give);
            if (!paired) post_out(card, s, trunk + 1, peer.n);
            put(own, s.rd_own);
            s.mark(is_qsa ? "qsa_out" : "gdn_out");
            if (tap >= 0 && card) {
                float* keep = s.rd_tap + (size_t) tap * SHARE * H;
                once(s, (own.n * H + 31) / 32, 32, k_copy_f32, s.mixed, keep, own.n * H);
                for (int r = 0; r < own.n; r += TAP_ROWS) send(1, tap_site + r / TAP_ROWS, keep + (size_t) r * H, (size_t) std::min(own.n - r, TAP_ROWS) * H);
            } else if (tap >= 0) {
                s.run.batches = own.n / B;
                s.go(B, 256, k_tap_row, s.mixed, taps + (size_t) tap * H);
            }
            if (paired) post_out(card, s, trunk + 1, peer.n);
        });
        if (part == 2) both(tiles, [&](int card, Side& s, Rows own, Rows) {
            const LayerWeights& w = s.layer[l];
            take_out(card, s, trunk + 1, own.n);
            s.mark("wait_mixed");
            read_combine(s, own.n, nullptr, nullptr, w.fix[0], w.hc_ffn_norm);
            s.mark("combine");
            read_hc(s, w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject, s.mixed, own.image(s), own.n);
            s.mark("hc_ffn");
            if (s.native && g_router8) wide<RowsQ8, H, IMAGE * 4>(s, w.router8, own.image(s), s.logits, NE, NE, own.n);
            else s.native ? dense(s, w.router16, s.mixed, s.logits, NE, own.n) : dense(s, w.router, s.mixed, s.logits, NE, own.n);
            s.run.batches = own.n / B;
            s.go(B, 32, route<NE, K, B>, s.logits, s.ones, s.pick, s.weight);
            once(s, (own.n * K + 255) / 256, 256, k_read_picks, s.pick, s.weight, own.image(s), own.n);
            s.mark("router");
            if (paired) return post(card, ffn, own.image(s), (size_t) own.n * IMAGE);
            if (g_weave) {
                post(card, ffn, own.image(s), (size_t) own.n * IMAGE);
                read_shared_up(s, w, own);
                s.mark("shared");
                return;
            }
            send(card, ffn, own.image(s), (size_t) own.n * IMAGE);
            s.mark("route");
        });
        if (part == 3) both(tiles, [&](int card, Side& s, Rows own, Rows peer) {
            const LayerWeights& w = s.layer[l];
            take(card, ffn, peer.image(s), (size_t) peer.n * IMAGE);
            s.mark("wait_route");
            read_experts(s, w, T);
            read_sum(s, peer.image(s), peer.from, peer.n, s.rd_give);
            s.mark("expert_sum");
            if (!paired) post_out(card, s, ffn + 1, peer.n);
            if (paired || !g_weave) read_shared_up(s, w, own);
            read_shared_down(s, w, own);
            s.mark("shared");
            read_sum(s, own.image(s), own.from, own.n, s.rd_own);
            s.mark("expert_sum");
            if (paired) post_out(card, s, ffn + 1, peer.n);
            if (tap < 0 || card) return;
            for (int r = 0; r < peer.n; r += TAP_ROWS) take(0, tap_site + r / TAP_ROWS, s.rd_tap + (size_t) r * H, (size_t) std::min(peer.n - r, TAP_ROWS) * H);
            s.run.batches = peer.n / B;
            s.go(B, 256, k_tap_row, s.rd_tap, taps + ((size_t) peer.from * 5 + tap) * H);
            s.mark("taps");
        });
        if (part == 4) both(tiles, [&](int card, Side& s, Rows own, Rows) {
            const LayerWeights& w = s.layer[l];
            take_out(card, s, ffn + 1, own.n);
            s.mark("wait_experts");
            if (l + 1 < layers && l + 1 != PLE_LAYER)
                read_combine(s, own.n, halves(s.sh_out), s.sg, w.fix[1], s.layer[l + 1].hc_attn_norm);
            else
                once(s, own.n, 256, k_read_write, s.res, s.rd_own, s.rd_take, halves(s.sh_out), s.sg, w.fix[1], s.inject);
            s.mark("combine");
        });
    }

    static void place(Side& s, const void* from, void* to, Runs r, bool into) {
        if (into) s.go(r.teams(), 256, k_move_runs, (const u32*) from, (u32*) to, r.words, r.from_step, r.to_step, r.count);
        else s.go(r.teams(), 256, k_move_runs, (const u32*) to, (u32*) from, r.words, r.to_step, r.from_step, r.count);
    }
    static void copy_words(Side& s, const float* from, float* to, int words) {
        if (words > 0) s.go((words + 31) / 32, 32, k_copy_f32, from, to, words);
    }
    void hand(int card, int site, const float* from, int words) {
#ifdef FORGE_LANES
        wire.give(card, (u32) site, (const u32*) from, (u32) words);
#else
        if (!wire.give(card, (u32) card, (u32) site, (const u32*) from, (u32) words)) quit("handing over", 4);
#endif
    }

    template <class D> static void half_state(Side& s, int l, float* half, bool out) {
        const LayerWeights& w = s.layer[l];
        if (out) s.go(D::VH, 128, k_state_out<D>, w.gdn_state, half);
        else s.go(D::VH, 128, k_state_in<D>, half, w.gdn_state, w.gdn_half);
        s.go(D::ROW / 128, 128, k_past_move<D>, w.gdn_past, half + HAND_STATE, out ? 1 : 0);
    }

    void hand_state(Whole::Layer& to, int l, bool out) {
        float *mine = hub.rd_stage, *other = mine + HAND_LEG;
        const int words = HAND_STATE + (int) PAST_WORDS;
        const auto both_parts = [&](float* half, int card, bool into) {
            place(hub, half, to.state + (size_t) card * STATE_RUNS.words, STATE_RUNS, into);
            place(hub, half + HAND_STATE, to.past + (size_t) card * PAST_RUNS.words, PAST_RUNS, into);
        };
        const auto pack = [&](Side& s, float* half) { s.native ? half_state<DeltaOwn>(s, l, half, true) : half_state<DeltaHalf>(s, l, half, true); };
        const auto unpack = [&](Side& s, float* half) { s.native ? half_state<DeltaOwn>(s, l, half, false) : half_state<DeltaHalf>(s, l, half, false); };
        if (out) {
            pack(twin, twin.rd_stage);
            hand(1, l * 4, twin.rd_stage, words);
            pack(hub, mine);
            both_parts(mine, 0, true);
            take(0, l * 4, other, words);
            both_parts(other, 1, true);
        } else {
            both_parts(other, 1, false);
            hand(0, l * 4, other, words);
            both_parts(mine, 0, false);
            unpack(hub, mine);
            take(1, l * 4, twin.rd_stage, words);
            unpack(twin, twin.rd_stage);
        }
    }

    void hand_cells(Whole::Layer& to, int l, int leg, int first, int blocks, int upto, bool out) {
        const int start = first * CELLS, cells = std::min(upto - start, blocks * CELLS), full = std::min(upto / IDX_BLOCK, first + blocks), keys = std::max(full - first, 0), words = keys * (IDX_WORDS + 1), body = blocks * HAND_WORDS;
        const bool last = first + blocks >= (upto + CELLS - 1) / CELLS;
        float *mine = hub.rd_stage, *other = mine + HAND_LEG;
        const auto parts = [&](float* at, u32*& k, u32*& v, Half*& ks, Half*& vs) {
            k = (u32*) at;
            v = k + blocks * BLOCK_WORDS;
            ks = (Half*) (v + blocks * BLOCK_WORDS);
            vs = ks + blocks * CELLS * SCALES;
        };
        const auto spread_out = [&](float* half, int card, bool into) {
            u32 *k, *v;
            Half *ks, *vs;
            parts(half, k, v, ks, vs);
            place(hub, k, to.k + ((size_t) first * 2 + card) * BLOCK_WORDS, cell_runs(blocks), into);
            place(hub, v, to.v + ((size_t) first * 2 + card) * BLOCK_WORDS, cell_runs(blocks), into);
            place(hub, ks, (u32*) to.ks + ((size_t) first * 2 + card) * BLOCK_SCALES, scale_runs(blocks), into);
            place(hub, vs, (u32*) to.vs + ((size_t) first * 2 + card) * BLOCK_SCALES, scale_runs(blocks), into);
            if (!into || !to.seat) return;
            const auto seated = [&](const void* from, void* near_, Runs r) { hub.go(r.teams(), 256, k_seat_runs, (const u32*) from, (u32*) near_ + card * r.words, to.seat, first, r.words, r.from_step, r.to_step, r.count); };
            seated(k, to.near_k, cell_runs(blocks));
            seated(v, to.near_v, cell_runs(blocks));
            seated(ks, to.near_ks, scale_runs(blocks));
            seated(vs, to.near_vs, scale_runs(blocks));
        };
        const auto pack = [&](Side& s, float* half) {
            u32 *k, *v;
            Half *ks, *vs;
            parts(half, k, v, ks, vs);
            const LayerWeights& w = s.layer[l];
            s.go((cells + 7) / 8, 256, k_cells_out, w.kv_k, w.kv_v, w.kv_meta, k, v, ks, vs, start, cells);
        };
        const auto unpack = [&](Side& s, float* half) {
            u32 *k, *v;
            Half *ks, *vs;
            parts(half, k, v, ks, vs);
            const LayerWeights& w = s.layer[l];
            s.go((cells + 7) / 8, 256, k_cells_in, w.kv_k, w.kv_v, w.kv_meta, k, v, ks, vs, start, cells);
        };
        const auto index_in = [&](Side& s, const float* index) {
            const LayerWeights& w = s.layer[l];
            if (!w.idx_keys) return;
            copy_words(s, index, (float*) w.idx_keys + (size_t) first * IDX_WORDS, keys * IDX_WORDS);
            copy_words(s, index + keys * IDX_WORDS, w.idx_scale + first, keys);
            if (!last) return;
            s.go(1, 128, k_tail_move, w.idx_rows, (float*) index + words, upto, 0);
            s.go(1, 32, k_keys_pack, index + words + 3 * IDX_D, w.idx_keys + (size_t) IDX_BLOCKS * IDX_WORDS, w.idx_scale + IDX_BLOCKS, 1);
        };
        if (out) {
            pack(twin, twin.rd_stage);
            hand(1, l * 4 + leg, twin.rd_stage, body);
            pack(hub, mine);
            spread_out(mine, 0, true);
            take(0, l * 4 + leg, other, body);
            spread_out(other, 1, true);
            const LayerWeights& w = hub.layer[l];
            if (!w.idx_keys) return;
            const auto copy_keys = [&](int from, int at, int n) {
                copy_words(hub, (const float*) w.idx_keys + (size_t) from * IDX_WORDS, (float*) to.pooled + (size_t) at * IDX_WORDS, n * IDX_WORDS);
                copy_words(hub, w.idx_scale + from, to.pooled_scale + at, n);
            };
            copy_keys(first, first, keys);
            if (!last) return;
            copy_keys(IDX_BLOCKS, upto / IDX_BLOCK, 1);
            hub.go(1, 32, k_keys_open, w.idx_keys + (size_t) IDX_BLOCKS * IDX_WORDS, w.idx_scale + IDX_BLOCKS, to.spare, 1);
            hub.go(1, 128, k_tail_move, w.idx_rows, to.tail, upto, 1);
        } else {
            float* index = other + body;
            spread_out(other, 1, false);
            copy_words(hub, (const float*) to.pooled + (size_t) first * IDX_WORDS, index, keys * IDX_WORDS);
            copy_words(hub, to.pooled_scale + first, index + keys * IDX_WORDS, keys);
            copy_words(hub, to.tail, index + words, 3 * IDX_D);
            copy_words(hub, to.spare, index + words + 3 * IDX_D, IDX_D);
            hand(0, l * 4 + leg, other, body + words + 4 * IDX_D);
            spread_out(mine, 0, false);
            unpack(hub, mine);
            index_in(hub, index);
            take(1, l * 4 + leg, twin.rd_stage, body + words + 4 * IDX_D);
            unpack(twin, twin.rd_stage);
            index_in(twin, twin.rd_stage + body);
        }
    }

    double hand_over(Whole& w, int from, int upto, bool out) {
        if (!hub.tp_trunk || owed || from < 0 || upto <= from || upto > CONTEXT) quit("nothing to hand over");
        const int first = from / CELLS, end = (upto + CELLS - 1) / CELLS;
        double all = 0;
        for (int at = first; at < end; at += HAND_BLOCKS * HAND_LEGS) {
            Flight f = start(true, 1500000);
            const int giver = out ? 1 : 0;
            for (int l = 0; l < layers; ++l) {
                if (l >= 4) {
                    hand(1 - giver, (l - 4) * 4, (1 - giver ? twin : hub).rd_stage, 4);
                    take(giver, (l - 4) * 4, (giver ? twin : hub).rd_member, 4);
                }
                if (l % 4 != 3) {
                    if (at == first) hand_state(w.layer[l], l, out);
                } else {
                    for (int leg = 0, b = at; leg < HAND_LEGS && b < end; ++leg, b += HAND_BLOCKS) hand_cells(w.layer[l], l, leg, b, std::min(HAND_BLOCKS, end - b), upto, out);
                }
            }
            if (at == first) out ? copy_words(hub, hub.ple_hist, w.words, PLE_HIST * HC_DIM) : copy_words(hub, w.words, hub.ple_hist, PLE_HIST * HC_DIM);
            this->end(f);
            open(f);
            const double spent = finish(f);
            if (spent < 0) return spent;
            all += spent;
        }
        return all;
    }

    void read_end(int tiles, bool all) {
        constexpr int LEG_ROWS = LEG_BYTES / (HC_DIM * 4);
        const int split = (tiles + 1) / 2 * B, T = tiles * B;
        for (int r = all ? split : T - B, leg = 0; r < T; r += LEG_ROWS, ++leg) {
            const size_t words = (size_t) std::min(T - r, LEG_ROWS) * HC_DIM;
            send(1, GATHER_SITE + leg, twin.res + (size_t) (r - split) * HC_DIM, words);
            take(0, GATHER_SITE + leg, hub.res + (size_t) r * HC_DIM, words);
        }
        for (Side* s : {&hub, &twin}) s->mark("gather");
    }

    void experts(int l, int tiles, bool gated) {
        const int legs = tiles > 1 ? 2 : 1;
        const int split = (tiles + 1) / 2;
        for (int j = 0; j < legs; ++j) {
            const int first = j * split, n = std::min(tiles - first, split), site = l * 4 + 2 + j;
            hub.run.batches = twin.run.batches = n;
            send_in(j, site, n, first, gated);
            twin.mark("take_in");
            twin.go(1, 256, k_unpack_twin_wire, twin.wire_rx, twin.h_fx, twin.h_sc, twin.pick, twin.weight);
            if (g_prog_moe && n == 1) run_moe_prog(twin, twin.layer[l], false);
            else run_experts(twin, twin.layer[l]);
            twin.mark("experts");
#ifdef FORGE_LANES
            wire.xfer(1, site, (const u32*)twin.partial, (u32*)hub.peer_partial + first * TWIN_WIRE_WORDS, n * TWIN_WIRE_WORDS);
            (void) gated;
#else
            if (!wire.give(1, 2 * j + 1, site, (const u32*)twin.partial, n * TWIN_WIRE_WORDS)) quit("expert return", 4);
            if (!gated) {
                twin.mem.here();
                (void) hipStreamQuery(twin.run.stream);
            }
#endif
            twin.mark("give_out");
            if (g_prog_moe && tiles == 1) run_moe_prog(hub, hub.layer[l], true, first);
            else run_experts(hub, hub.layer[l], first);
        }
        hub.run.batches = tiles;
        if (!(g_prog_moe && tiles == 1)) run_shared(hub, hub.layer[l]);
        hub.mark("moe_local");
#ifndef FORGE_LANES
        for (int j = 0; j < legs; ++j) {
            const int first = j * split, n = std::min(tiles - first, split);
            if (!wire.take(0, 2 * j + 1, l * 4 + 2 + j, (u32*)hub.peer_partial + first * TWIN_WIRE_WORDS, n * TWIN_WIRE_WORDS))
                quit("expert receive", 4);
        }
#endif
        hub.mark("take_peer");
    }

    double pass(int p0, const float* emb, const float* ple, bool want_head, bool traced, bool replay,
                int tiles = 1, bool last_only = false) {
        if (tiles < 1 || tiles > TILES || p0 < 0 || p0 + tiles * B > CONTEXT ||
            ((traced || replay || (want_head && !last_only)) && tiles > MAX_HEAD) || (tiles > NARROW && !reads(tiles)) || (!g_leap.empty() && !reads(tiles))) quit("invalid tile count");
        watch.at("pass, first position", p0, 8);
        load(p0, emb, ple, tiles * B);
        Flight f = submit(want_head, traced, replay, tiles, last_only, p0);
        open(f);
        return finish(f);
    }

    void load(int p0, const float* emb, const float* ple, int rows, const u32* places = nullptr, int into = 0) {
        const bool wide = reads(rows / B);
#ifdef FORGE_WHOLE
        if (one_program) whole::load(p0, owed, rows, places);
        else
#endif
        {
            u32* const step = step_host + into * STEP_WORDS;
            step[0] = (u32) p0;
            step[1] = (u32) owed;
            for (int i = 0; i < rows * AXES; ++i) step[STEP_HEAD + i] = places ? places[i] : (u32) (p0 + i / AXES);
        }
        owed = wide ? 0 : B;
        if (!emb) return;
        std::memcpy(emb_host + (size_t) into * TILES * B * H, emb, sizeof(float) * rows * H);
        std::memcpy(ple_host + (size_t) into * TILES * B * H, ple, sizeof(float) * rows * H);
    }

    void open(Flight& f) {
#ifndef FORGE_LANES
        if (!f.gated) return;
        _mm_sfence();
        f.from = seconds();
        *flag = f.key;
#else
        (void) f;
#endif
    }

    double finish(const Flight& f) {
#ifdef FORGE_LANES
        return seconds() - f.from;
#else
        const volatile u32* const notes = notes_host + f.slot * 16;
        for (u32 i = 1; (int) (notes[4] - f.key) < 0 || (int) (notes[12] - f.key) < 0; ++i) {
            _mm_pause();
            if (i % 65536) continue;
            for (Side* s : {&hub, &twin}) {
                s->mem.here();
                const hipError_t e = hipStreamQuery(s->run.stream);
                if (e != hipSuccess && e != hipErrorNotReady) quit(hipGetErrorName(e));
            }
            if (seconds() - f.from > 20.0) quit("a pass did not end in 20 s", 3);
        }
        const double spent = seconds() - f.from;
        if (notes[4] != f.key || notes[12] != f.key) return -1.;
#ifdef FORGE_WHOLE
        if (one_program) return whole::lost() || ran_early(f) ? -1. : spent;
#endif
        if (ran_early(f)) return -1.;
        const relay::Verdict v = relay::Relay::judge(notes_host + f.slot * 16, notes_host + f.slot * 16 + 8, f.read);
        if (!v.ok) {
            QWEN_SAY("relay lost: why=%u chunk=%u site=%u, %.0f ms after its start, last launching took %.0f ms\n", v.why, v.chunk, v.site, 1e3 * spent, 1e3 * launched);
            return -1.;
        }
        return spent;
#endif
    }

    bool reads(int tiles) const { return g_wide && hub.tp_trunk && tiles > 1; }

    int most_tiles() const { return one_program ? 1 : g_wide && hub.tp_trunk ? TILES : PLAIN_TILES; }

    Flight start(bool gated, u32 wait_us) {
        Flight f;
        f.from = seconds();
        f.gated = gated;
        f.slot = slot;
        hub.run.batches = twin.run.batches = 1;
#ifndef FORGE_LANES
        if (!wire.begin_behind(4, wait_us, wait_us * 4)) quit("relay begin failed", 4);
        f.key = ++tries;
        f.read = wire.read();
        if (gated) {
            hub.go(1, 32, k_gate, flag, f.key);
            twin.go(1, 32, k_gate, flag, f.key);
        }
#else
        (void) wait_us;
#endif
        return f;
    }

    void end([[maybe_unused]] Flight& f) {
        hub.run.batches = twin.run.batches = 1;
#ifdef FORGE_LANES
        ++wire.read;
#else
        for (int card = 0; card < 2; ++card)
            if (!wire.note(card, (tp::V*) notes_host + f.slot * 16 + card * 8, f.key)) quit("note launch", 4);
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            ok(s->run.status);
            (void) hipStreamQuery(s->run.stream);
        }
        launched = seconds() - f.from;
#endif
    }

    bool pairs() const { return beside && hub.native && twin.native && hub.second.res && twin.second.res && !gather; }

    Flight submit_pair(int tiles, const int (&at)[2], const int (&use)[2], float* const (&tap)[2]) {
        slot = use[0];
        Flight f = start(true, 1500000);
        hub.mark("go");
        twin.mark("go");
        paired = true;
        int swaps = 0;
        struct PairGuard {
            Engine& self;
            int& swaps;
            bool done = false;
            ~PairGuard() {
                if (done) return;
                if (swaps & 1) {
                    self.hub.turn_over();
                    self.twin.turn_over();
                }
                self.turn = 0;
                self.paired = false;
            }
        } guard{*this, swaps};
        const auto turns = [&](auto&& run) {
            for (turn = 0; turn < 2; ++turn) {
                slot = use[turn];
                taps = tap[turn];
                hub.at = twin.at = at[turn];
                run();
                hub.turn_over();
                twin.turn_over();
                ++swaps;
            }
            turn = 0;
        };
        turns([&] {
            hub.run.batches = twin.run.batches = 1;
            for (Side* s : {&hub, &twin}) s->go(1, 32, k_step_in, step_host + slot * STEP_WORDS, s->step);
            read_begin(tiles);
            read_part(0, 0, tiles, false);
        });
        const int ends = layers % 4 ? layers : layers - 1;
        for (int l = 0; l < layers; ++l) {
            for (int part = 1; part < (l == ends ? 2 : 4); ++part) turns([&] { read_part(part, l, tiles, l == ends); });
            if (l == ends) break;
            turns([&] {
                read_part(4, l, tiles, false);
                if (l + 1 == PLE_LAYER) read_ple(tiles);
                if (l + 1 < layers) read_part(0, l + 1, tiles, l + 1 == ends);
            });
        }
        paired = false;
        slot = use[0];
        hub.last_tiles = tiles;
        end(f);
        guard.done = true;
        return f;
    }

    Flight submit(bool want_head, bool traced, bool replay, int tiles, bool last_only, int at, int use = 0) {
#ifdef FORGE_WHOLE
        if (one_program) return submit_whole(want_head);
#endif
        slot = use;
        Flight f = start(tiles <= MAX_HEAD || reads(tiles), tiles > NARROW ? 1500000 : 500000);
        const bool reading = reads(tiles) && !traced && !replay;
        hub.at = twin.at = at;
        hub.mark("go");
        twin.mark("go");
        hub.prog_ph_cur = 0u;
        twin.prog_ph_cur = 0u;
#ifndef FORGE_LANES
        if (g_prog_hc || g_prog_gdn || g_prog_qsa || g_prog_moe) {
            hub.go((kProgBufWords + 255) / 256, 256, walk_reset<256>, hub.prog_buf, (u32) kProgBufWords);
            twin.go((kProgBufWords + 255) / 256, 256, walk_reset<256>, twin.prog_buf, (u32) kProgBufWords);
        }
#endif
        for (Side* s : {&hub, &twin}) s->go(1, 32, k_step_in, step_host + slot * STEP_WORDS, s->step);
        if (reading) {
            read_begin(tiles);
            const int ends = gather || want_head || layers % 4 ? layers : layers - 1;
            for (int l = 0; l < layers; ++l) {
                if (l == PLE_LAYER) read_ple(tiles);
                read_layer(l, tiles, l == ends);
            }
            if (gather || want_head) read_end(tiles, gather);
        }
        hub.run.batches = tiles;
        if (!reading) {
            hub.go(B, 256, k_broadcast_emb<H, HC, B>, emb_host, hub.res);
            hub.go((B * H + 31) / 32, 32, k_copy_f32, ple_host, hub.ple_emb, B * H);
            hub.mark("embed");
        }
        for (int l = 0; !reading && l < layers; ++l) {
            const LayerWeights& w = hub.layer[l];
            if (l == PLE_LAYER) {
                run_ple(hub, w);
                hub.mark("ple");
            }
            hc_read(hub, w.hc_attn_norm, w.hc_attn_down, w.hc_attn_up, w.hc_attn_inject, false, hub.tp_trunk ? 1 : 0);
            if (taps && l >= 20 && l <= 36 && l % 4 == 0) hub.go(B, 256, k_tap_row, hub.mixed, taps + (size_t) (l - 20) / 4 * H);
            hub.mark("hc_attn");
            if (hub.tp_trunk) {
                trunk_tp2(l, tiles, f.gated);
            } else if (l % 4 != 3) {
                run_gdn(hub, w);
                hub.mark("gdn");
            } else {
                if (at + tiles * B > IDX_ALL) quit("past 2,051 tokens this model needs a two-card pack with its indexer");
                run_qsa(hub, w);
                hub.mark("qsa");
            }
            hc_read(hub, w.hc_ffn_norm, w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject, false, 2, w.router);
            hub.mark("hc_ffn");
            if (!(g_prog_hc && tiles == 1)) {
                if (g_f32_vec) hub.go(NE, 32, k_proj_f32_w1_vec4<H, B>, w.router, hub.mixed, hub.logits, NE);
                else hub.go(NE, 32, k_proj_f32_w1<H, B>, w.router, hub.mixed, hub.logits, NE);
                hub.go(B, 32, route<NE, K, B>, hub.logits, hub.ones, hub.pick, hub.weight);
                hub.go(1, 256, k_pack_hub_wire, hub.h_fx, hub.h_sc, hub.pick, hub.weight, hub.wire_tx);
            }
            hub.mark("route");
            experts(l, tiles, f.gated);
            hub.go(B * (H / 128), 32, k_hc_combine_write_wide<H, HC, B>, hub.res, hub.partial, hub.peer_partial, hub.sh_out, hub.f_sc,
                   hub.sg, hub.inject);
            hub.mark("combine");
            if (traced) hub.go((B * HC_DIM + 31) / 32, 32, k_copy_f32, hub.res, trace + (size_t) l * tiles * B * HC_DIM, B * HC_DIM);
            if (replay) hub.go((B * HC_DIM + 31) / 32, 32, k_copy_f32, given + (size_t) l * tiles * B * HC_DIM, hub.res, B * HC_DIM);
        }
        if (want_head) head(last_only ? tiles - 1 : 0, last_only ? 1 : tiles);
        hub.last_tiles = tiles;
        end(f);
        return f;
    }

    double heads(int first, int count) {
        Flight f = start(true, 1500000);
        head(first, count);
        end(f);
        open(f);
        return finish(f);
    }

    void head(int first, int count) {
        hub.run.batches = twin.run.batches = count;
        float* base = hub.res;
        hub.res += (size_t) first * B * HC_DIM;
        hc_read(hub, hub.out_hc_norm, hub.out_hc_down, hub.out_hc_up, nullptr, true);
        hub.res = base;
        hub.go(1, 256, k_pack_head_wire, hub.h_fx, hub.h_sc, hub.wire_tx);
#ifdef FORGE_LANES
        wire.xfer(0, HEAD_SITE, hub.wire_tx, twin.wire_rx, count * HEAD_WIRE_WORDS);
#else
        if (!wire.give(0, 0, HEAD_SITE, hub.wire_tx, count * HEAD_WIRE_WORDS) ||
            !wire.take(1, 0, HEAD_SITE, twin.wire_rx, count * HEAD_WIRE_WORDS)) quit("head relay", 4);
#endif
        twin.go(1, 256, k_unpack_head_wire, twin.wire_rx, twin.h_fx, twin.h_sc);
        run_head_local(hub, logits_host);
        run_head_local(twin, logits_host);
        hub.mark("head");
        twin.mark("head");
    }
};

#ifndef FORGE_HIP_BUILD_DLL
struct Prompt {
    int rows = 0;
    std::vector<float> emb, ple;
};

static void row(const char* name, std::vector<double> ms) {
    if (ms.empty()) return;
    double sum = 0;
    for (double x : ms) sum += x;
    std::sort(ms.begin(), ms.end());
    std::printf("T {\"arm\": \"%s\", \"passes\": %zu, \"mean_ms\": %.3f, \"p50_ms\": %.3f, \"min_ms\": %.3f, \"max_ms\": %.3f}\n",
                name, ms.size(), sum / ms.size(), ms[ms.size() / 2], ms.front(), ms.back());
    std::fflush(stdout);
}

static bool over() {
    const char* stop = std::getenv("FORGE_STOP_FILE");
    return stop && std::ifstream(stop).good();
}

static void run_prompts(Engine& e, const std::vector<Prompt>& prompts, std::ofstream& out, bool traced, const char* name,
                        std::ifstream* given = nullptr) {
    const bool want_head = e.layers == LAYERS;
    for (const auto& p : prompts) {
        e.reset();
        std::vector<double> ms;
        for (int p0 = 0; p0 < p.rows; p0 += B) {
            if (given) {
                std::vector<float> g((size_t) e.layers * B * HC_DIM);
                if (!given->read((char*) g.data(), g.size() * sizeof(float))) quit("replay residuals short");
                e.hub.mem.put(e.given, g.data(), g.size() * sizeof(float));
            }
            const double spent = e.pass(p0, p.emb.data() + (size_t) p0 * H, p.ple.data() + (size_t) p0 * H, want_head, traced, given != nullptr);
            if (spent < 0) quit("PeerChannel hand-off failed", 4);
            ms.push_back(1e3 * spent);
            if (want_head) out.write((const char*) e.logits_host, sizeof(float) * B * V_ALL);
            if (traced) {
                std::vector<float> t((size_t) e.layers * B * HC_DIM);
                e.hub.mem.take(t.data(), e.trace, t.size() * sizeof(float));
                out.write((const char*) t.data(), t.size() * sizeof(float));
            }
        }
        row(name, ms);
    }
}

#ifndef FORGE_LANES
static void warm(Engine& e, const Prompt& p) {
    e.reset();
    for (int i = 0; i < 4; ++i) {
        const double s = e.pass(0, p.emb.data(), p.ple.data(), e.layers == LAYERS, false, false, g_leap.empty() ? 1 : 2, !g_leap.empty());
        std::printf("warm-up pass %d: %.2f ms\n", i, 1e3 * s);
        if (s > 0 && i >= 1) return;
    }
    quit("no warm-up pass succeeded", 4);
}

static void score_row(std::ofstream& out, int pos, int want, const float* x) {
    int best = 0;
    for (int i = 1; i < V_ALL; ++i) if (x[i] > x[best]) best = i;
    double sum = 0;
    for (int i = 0; i < V_ALL; ++i) sum += std::exp((double) (x[i] - x[best]));
    const double lse = x[best] + std::log(sum);
    std::vector<int> id(V_ALL);
    for (int i = 0; i < V_ALL; ++i) id[i] = i;
    std::partial_sort(id.begin(), id.begin() + 40, id.end(), [x](int a, int b) { return x[a] > x[b]; });
    int rank = 1;
    for (int i = 0; i < V_ALL; ++i) rank += x[i] > x[want];
    char s[96];
    std::snprintf(s, sizeof s, "%d\t%d\t%.9f\t%d\t%.9f\t%d\t0\t0", pos, want, x[want] - lse, best, x[best] - lse, rank);
    out << s;
    for (int i = 0; i < 40; ++i) {
        std::snprintf(s, sizeof s, "\t%d:%.6f", id[i], x[id[i]] - lse);
        out << s;
    }
    out << "\n";
}

static void score(Engine& e, const std::vector<Prompt>& prompts, std::ofstream& out, const char* ids_file) {
    std::ifstream in(ids_file, std::ios::binary);
    int total = 0;
    for (const auto& p : prompts) {
        int first = 0;
        std::vector<int> ids(p.rows + 1);
        in.read((char*) &first, 4);
        in.read((char*) ids.data(), ids.size() * 4);
        if (!in) quit("score ids short");
        e.reset();
        std::vector<double> ms;
        e.gather = true;
        const int most = g_wide ? std::max(1, std::atoi(std::getenv("FORGE_SCORE_TILES") ? std::getenv("FORGE_SCORE_TILES") : "1")) : 1;
        for (int p0 = 0; p0 < p.rows && !over() && most > 1;) {
            const int tiles = std::min(most, (p.rows - p0) / B);
            if (tiles == 1 && !g_leap.empty()) break;
            double spent = e.pass(p0, p.emb.data() + (size_t) p0 * H, p.ple.data() + (size_t) p0 * H, false, false, false, tiles, true);
            ms.push_back(1e3 * spent);
            for (int t = 0; t < tiles && spent >= 0 && !over(); t += MAX_HEAD) {
                const int count = std::min(MAX_HEAD, tiles - t);
                if (p0 + (t + count) * B < first) continue;
                spent = e.heads(t, count);
                for (int r = 0; r < count * B; ++r) {
                    const int pos = p0 + t * B + r + 1;
                    if (pos < first || pos >= p.rows) continue;
                    score_row(out, pos, ids[pos], e.logits_host + (size_t) r * V_ALL);
                    ++total;
                }
            }
            if (spent < 0) quit("PeerChannel hand-off failed", 4);
            p0 += tiles * B;
        }
        const int chunk = NARROW * B, ahead = (first - 1) / chunk * chunk;
        for (int p0 = 0; p0 < p.rows && !over() && most == 1;) {
            const int tiles = p0 < ahead ? NARROW : 1;
            const bool head = tiles == 1 && p0 + B >= first;
            const double spent = e.pass(p0, p.emb.data() + (size_t) p0 * H, p.ple.data() + (size_t) p0 * H, head, false, false, tiles, true);
            if (spent < 0) quit("PeerChannel hand-off failed", 4);
            if (head) {
                ms.push_back(1e3 * spent);
                for (int r = 0; r < B; ++r) {
                    const int pos = p0 + r + 1;
                    if (pos < first || pos >= p.rows) continue;
                    score_row(out, pos, ids[pos], e.logits_host + (size_t) r * V_ALL);
                    ++total;
                }
            }
            p0 += tiles * B;
        }
        row("score", ms);
        if (over()) break;
    }
    std::printf("SCORED rows=%d\n", total);
}

static void race(Engine& e, const Prompt& p, const char* name, double limit) {
    std::vector<double> ms;
    const int p0 = p.rows - B;
    for (const double until = seconds() + limit; seconds() < until && !over();) {
        const double spent = e.pass(p0, p.emb.data() + (size_t) p0 * H, p.ple.data() + (size_t) p0 * H, e.layers == LAYERS, false, false);
        if (spent < 0) quit("PeerChannel hand-off failed", 4);
        ms.push_back(1e3 * spent);
    }
    row(name, ms);
}

static void phases(Engine& e, const Prompt& p, int tiles = 1, int rows = 0) {
    for (Side* s : {&e.hub, &e.twin}) s->stamps = s->clock;
    const int p0 = (rows ? rows : p.rows) - tiles * B;
    const double ms = 1e3 * e.pass(p0, p.emb.data() + (size_t) p0 * H, p.ple.data() + (size_t) p0 * H, e.layers == LAYERS, false, false, tiles, tiles > 1);
    for (Side* s : {&e.hub, &e.twin}) {
        std::vector<u32> at(s->marks.size());
        s->mem.take(at.data(), s->stamps, at.size() * 4);
        std::vector<std::pair<std::string, double>> sum;
        for (size_t i = 1; i < at.size(); ++i) {
            auto hit = std::find_if(sum.begin(), sum.end(), [&](const auto& q) { return q.first == s->marks[i]; });
            if (hit == sum.end()) hit = sum.insert(sum.end(), {s->marks[i], 0.});
            hit->second += (double) (at[i] - at[i - 1]) / (double) (1000 * tp::kTicksPerUs);
        }
        std::printf("P {\"card\": \"%s\", \"stamped_pass_ms\": %.3f, \"ms\": {", s->hub ? "hub" : "twin", ms);
        for (size_t i = 0; i < sum.size(); ++i) std::printf("%s\"%s\": %.3f", i ? ", " : "", sum[i].first.c_str(), sum[i].second);
        std::printf("}}\n");
        s->stamps = nullptr;
        s->marks.clear();
    }
    std::fflush(stdout);
}
#endif

static Whole make_whole(Engine& e, int positions) {
    Memory& m = e.hub.mem;
    const size_t blocks = (size_t) positions / CELLS + 2;
    Whole w;
    w.words = m.get<float>((size_t) PLE_HIST * HC_DIM);
    for (int l = 0; l < e.layers; ++l) {
        Whole::Layer x;
        if (l % 4 != 3) {
            x.state = m.get<float>(DeltaD::state_words());
            x.past = m.get<float>((size_t) DeltaD::ROW * kHistory);
        } else {
            x.k = m.get<u32>(blocks * 2 * BLOCK_WORDS);
            x.v = m.get<u32>(blocks * 2 * BLOCK_WORDS);
            x.ks = m.get<Half>(blocks * 2 * CELLS * SCALES);
            x.vs = m.get<Half>(blocks * 2 * CELLS * SCALES);
            x.pooled = m.get<u32>(blocks * (IDX_D / 4));
            x.pooled_scale = m.get<float>(blocks);
            x.tail = m.get<float>(3 * IDX_D);
            x.spare = m.get<float>(IDX_D);
        }
        w.layer.push_back(x);
    }
    return w;
}

static void forget(Engine& e) {
    e.reset();
    for (Side* s : {&e.hub, &e.twin})
        for (const LayerWeights& w : s->layer) {
            if (!w.idx_keys) continue;
            s->mem.zero(w.idx_keys, (size_t) (IDX_BLOCKS + 1) * IDX_WORDS * sizeof(u32));
            s->mem.zero(w.idx_scale, (size_t) (IDX_BLOCKS + 1) * sizeof(float));
            s->mem.zero(w.idx_rows, (size_t) IDX_RING * IDX_D * sizeof(Half));
        }
}

#ifndef FORGE_LANES
static void at_depth(Engine& e, const Prompt& p, const char* depths, int passes, std::ofstream& out) {
    const int split = g_attn_teams;
    for (const char* at = depths; *at && !over(); at += *at == ',') {
        char* end = nullptr;
        const int depth = (int) std::strtol(at, &end, 10);
        if (end == at || depth < TILES * B || depth % (TILES * B) || depth + passes * B > p.rows) quit("a depth is a multiple of 1,024 inside the prompt");
        at = end;
        const auto pass = [&](int p0, bool head, int tiles) {
            const double spent = e.pass(p0, p.emb.data() + (size_t) p0 * H, p.ple.data() + (size_t) p0 * H, head, false, false, tiles, tiles > 1);
            if (spent < 0) quit("PeerChannel hand-off failed", 4);
            return 1e3 * spent;
        };
        for (int leg = 0; leg < 4 && !over(); ++leg) {
            g_attn_teams = split;
            forget(e);
            for (int p0 = 0; p0 < depth; p0 += TILES * B) pass(p0, false, TILES);
            g_attn_teams = leg == 0 || leg == 3 ? 1 : split;
            std::vector<double> ms;
            for (int i = 0; i < passes; ++i) {
                ms.push_back(pass(depth + i * B, true, 1));
                if (i >= passes - 16) out.write((const char*) e.logits_host, sizeof(float) * B * V_ALL);
            }
            std::printf("depth %d teams %d\n", depth, g_attn_teams);
            row(g_attn_teams == 1 ? "one group" : "spread", ms);
            for (int tiles = 2; tiles <= 16; tiles *= 2) {
                std::vector<double> some;
                for (int i = 0; i < 16; ++i) some.push_back(pass(depth, false, tiles));
                std::printf("a read of %d: ", tiles * B);
                row(g_attn_teams == 1 ? "one group" : "spread", some);
            }
            for (int i = 0; i < 3; ++i) phases(e, p, 1, depth + passes * B);
        }
    }
    g_attn_teams = split;
}
#endif

static void try_handover(Engine& e, const Prompt& p, int tiles, std::ofstream& to_file) {
    const int step = tiles * B, count = p.rows / step * step, half = count / 2 / step * step;
    if (tiles < 2 || half < step) quit("the hand-over test needs two passes of two tiles or more");
    e.gather = true;
    const bool whole_model = e.layers == LAYERS;
    std::vector<float> got[2];
    const auto read = [&](int from, int upto) {
        for (int at = from; at < upto; at += step)
            if (e.pass(at, p.emb.data() + (size_t) at * H, p.ple.data() + (size_t) at * H, whole_model && at + step == count, false, false, tiles, true) < 0) quit("PeerChannel hand-off failed", 4);
    };
    const auto keep = [&](std::vector<float>& to) {
        to.resize(whole_model ? (size_t) B * V_ALL : (size_t) step * HC_DIM);
        if (whole_model) std::memcpy(to.data(), e.logits_host, to.size() * 4);
        else e.hub.mem.take(to.data(), e.hub.res, to.size() * 4);
    };
    const auto enter = [&](int from, int upto) {
        e.leave();
        if (!e.enter(from, upto)) quit("no room for the reader");
        forget(e);
    };
    enter(0, count);
    read(0, count);
    keep(got[0]);
    Whole w = make_whole(e, count);
    enter(0, half);
    read(0, half);
    const double out = e.hand_over(w, 0, half, true);
    enter(half, count);
    const double in = e.hand_over(w, 0, half, false), little = e.hand_over(w, half - std::min(half, 1024), half, true);
    if (out < 0 || in < 0 || little < 0) quit("PeerChannel hand-off failed", 4);
    read(half, count);
    keep(got[1]);
    e.leave();
    for (const auto& x : got) to_file.write((const char*) x.data(), (std::streamsize) (x.size() * 4));
    double worst = 0, num = 0, den = 0;
    size_t off = 0;
    for (size_t i = 0; i < got[0].size(); ++i) {
        const double d = (double) got[1][i] - got[0][i];
        off += d != 0;
        worst = std::max(worst, std::fabs(d));
        num += d * d;
        den += (double) got[0][i] * got[0][i];
    }
    std::printf("HANDOVER %d words out %.1f ms, back %.1f ms, the last 1,024 out %.1f ms; then %d more: %zu of %zu values differ, relative %.2e, worst %.2e\n", half, 1e3 * out, 1e3 * in, 1e3 * little,
                count - half, off, got[0].size(), std::sqrt(num / den), worst);
}

static void try_ends(Engine& e, const Prompt& p, int tiles) {
    const int step = tiles * B;
    if (tiles < 2 || p.rows % step || e.layers % 4) quit("the last-layer test needs whole passes of two tiles or more, and layers in fours");
    std::vector<uint8_t> kept[2];
    for (int i = 0; i < 2; ++i) {
        e.gather = !i;
        forget(e);
        for (int at = 0; at < p.rows; at += step) {
            const double spent = e.pass(at, p.emb.data() + (size_t) at * H, p.ple.data() + (size_t) at * H, false, false, false, tiles, true);
            if (spent < 0) quit("PeerChannel hand-off failed", 4);
            std::printf("%s pass at %d: %.2f ms\n", i ? "short" : "full", at, 1e3 * spent);
        }
        watch.at("reading the last layer back", i, 25);
        for (Side* s : {&e.hub, &e.twin}) {
            const LayerWeights& w = s->layer.back();
            const auto add = [&](const void* from, size_t bytes) {
                if (!from) return;
                kept[i].resize(kept[i].size() + bytes);
                s->mem.take(kept[i].data() + kept[i].size() - bytes, from, bytes);
            };
            add(w.kv_k, AttnHalf::key_words(QSA_MAX_PAGES) * sizeof(u32));
            add(w.kv_v, AttnHalf::value_words(QSA_MAX_PAGES) * sizeof(u32));
            add(w.kv_meta, AttnHalf::meta_words(QSA_MAX_PAGES) * sizeof(float));
            add(w.idx_rows, (size_t) IDX_RING * IDX_D * sizeof(Half));
            add(w.idx_keys, (size_t) (IDX_BLOCKS + 1) * IDX_D * sizeof(float));
        }
    }
    size_t off = 0, live = 0;
    for (size_t i = 0; i < kept[0].size(); ++i) off += kept[0][i] != kept[1][i], live += kept[0][i] != 0;
    std::printf("ENDS %d words, %d a pass, indexer %d: %zu of %zu bytes the last layer keeps differ, %zu are not zero: %s\n", p.rows, step, (int) e.hub.indexed, off, kept[0].size(), live,
                !off && live ? "OK" : "WRONG");
    if (off || !live) quit("the last layer kept something else");
}

int execute(int n, char** v) {
    if (n < 6) return 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    g_prog_hc = env_flag("FORGE_PROG_HC", false);
    g_prog_gdn = env_flag("FORGE_PROG_GDN", false);
    g_prog_qsa = env_flag("FORGE_PROG_QSA", true);
    g_prog_moe = env_flag("FORGE_PROG_MOE", false);
    g_down_coop = env_flag("FORGE_DOWN_COOP", true);
    if (const char* v = std::getenv("FORGE_ATTN_TEAMS")) g_attn_teams = std::atoi(v);
    g_chunk = env_flag("FORGE_CHUNK", false);
    g_wide = env_flag("FORGE_WIDE", true);
    read_settings();
    if (g_wide) g_chunk = true;
    std::printf("chunk: %d wide: %d\n", (int) g_chunk, (int) g_wide);
    std::printf("prog: hc=%d gdn=%d qsa=%d moe=%d coop=%d\n", (int) g_prog_hc, (int) g_prog_gdn, (int) g_prog_qsa,
                (int) g_prog_moe, (int) g_down_coop);
    g_moe_coal = env_flag("FORGE_MOE_COAL", true);
    g_hc_fuse = env_flag("FORGE_HC_FUSE", false);
    g_fold_coal = env_flag("FORGE_FOLD_COAL", true);
    g_proj_r2 = env_flag("FORGE_PROJ_R2", true);
    g_f32_vec = env_flag("FORGE_F32_VEC", true);
    std::printf("prog: hc=%d gdn=%d qsa=%d moe=%d coop=%d coal=%d hcfuse=%d fold=%d r2=%d f32v=%d\n", (int) g_prog_hc, (int) g_prog_gdn,
                (int) g_prog_qsa, (int) g_prog_moe, (int) g_down_coop, (int) g_moe_coal, (int) g_hc_fuse,
                (int) g_fold_coal, (int) g_proj_r2, (int) g_f32_vec);
    const int layers = std::atoi(v[5]);
    if (layers < 1 || layers > LAYERS) return 1;
    std::ifstream in(v[3], std::ios::binary);
    int count = 0;
    in.read((char*) &count, 4);
    std::vector<Prompt> prompts(count);
    for (auto& p : prompts) {
        in.read((char*) &p.rows, 4);
        if (p.rows < B || p.rows % B || p.rows > CONTEXT) quit("prompt rows must be a multiple of 4 and fit the context");
        p.emb.resize((size_t) p.rows * H);
        p.ple.resize((size_t) p.rows * H);
        in.read((char*) p.emb.data(), p.emb.size() * sizeof(float));
        in.read((char*) p.ple.data(), p.ple.size() * sizeof(float));
    }
    if (!in) quit("prompt file short");
#ifndef FORGE_LANES
    watch.start();
#endif
    const double from = seconds();
    Engine e(v[1], v[2], layers);
    std::printf("loaded %d layers in %.1f s (hub experts %u..%u, twin %u..%u)\n", layers, seconds() - from,
                e.hub.expert_start, e.hub.expert_start + e.hub.expert_count - 1,
                e.twin.expert_start, e.twin.expert_start + e.twin.expert_count - 1);
    std::ofstream out(v[4], std::ios::binary);
    const bool prefill_mode = n > 6 && std::strncmp(v[6], "prefill:", 8) == 0;
    const bool score_mode = n > 7 && std::strcmp(v[6], "score") == 0;
    const bool handover_mode = n > 6 && std::strncmp(v[6], "handover:", 9) == 0;
    const bool ends_mode = n > 6 && std::strncmp(v[6], "ends:", 5) == 0;
    const bool depth_mode = n > 7 && std::strncmp(v[6], "depth:", 6) == 0;
    const bool replay = n > 7 && !depth_mode && !prefill_mode && !score_mode && !handover_mode && !ends_mode;
    std::ifstream given;
    if (replay) given.open(v[7], std::ios::binary);
#ifndef FORGE_LANES
    if (handover_mode || ends_mode) warm(e, prompts[0]);
#endif
    if (ends_mode) {
        try_ends(e, prompts[0], std::atoi(v[6] + 5));
        std::printf("REAL_QWEN DONE\n");
        return 0;
    }
    if (handover_mode) {
        try_handover(e, prompts[0], std::atoi(v[6] + 9), out);
        std::printf("REAL_QWEN DONE\n");
        return 0;
    }
#ifdef FORGE_LANES
    if (n > 6 && std::atoi(v[6]) > 1) {
        const auto& p = prompts.front();
        const int tiles = std::atoi(v[6]);
        if (tiles > TILES || p.rows % (tiles * B) || layers == LAYERS) quit("invalid host test shape");
        e.gather = true;
        e.reset();
        for (int pos = 0; pos < p.rows; pos += tiles * B) {
            const bool trace_all = tiles <= MAX_HEAD;
            e.pass(pos, p.emb.data() + pos * H, p.ple.data() + pos * H, false, trace_all, false, tiles);
            out.write((const char*)(trace_all ? e.trace : e.hub.res), (trace_all ? layers : 1) * tiles * B * HC_DIM * sizeof(float));
        }
    } else run_prompts(e, prompts, out, true, "processor");
    if (replay) run_prompts(e, {prompts[0]}, out, true, "processor, replay", &given);
#else
    if (depth_mode) {
        warm(e, prompts[0]);
        at_depth(e, prompts[0], v[6] + 6, std::atoi(v[7]), out);
    } else if (score_mode) {
        warm(e, prompts[0]);
        score(e, prompts, out, v[7]);
    } else if (prefill_mode) {
        const int tiles = std::atoi(v[6] + 8);
        const int max_chunks = n > 7 ? std::atoi(v[7]) : 0;
        const auto& p = prompts.front();
        if (tiles < 1 || tiles > TILES || p.rows % (tiles * B)) quit("invalid prefill tiles");
        warm(e, p);
        e.reset();
        const int total_chunks = p.rows / (tiles * B);
        const int run_chunks = (max_chunks > 0 && max_chunks < total_chunks) ? max_chunks : total_chunks;
        std::vector<double> ms;
        const double t0 = seconds();
        for (int c = 0; c < run_chunks && !over(); ++c) {
            const int pos = c * tiles * B;
            const bool last = (c + 1 == run_chunks);
            const double spent = e.pass(pos, p.emb.data() + (size_t) pos * H, p.ple.data() + (size_t) pos * H,
                                        last && layers == LAYERS, false, false, tiles, true);
            if (spent < 0) quit("PeerChannel hand-off failed", 4);
            ms.push_back(1e3 * spent);
            if (last && layers == LAYERS) out.write((const char*) e.logits_host, sizeof(float) * B * V_ALL);
        }
        const double wall = seconds() - t0;
        row("peer_relay, prefill", ms);
        std::printf("PREFILL tokens=%d tiles=%d chunks=%zu wall_ms=%.3f tok_s=%.1f\n",
                    (int) ms.size() * tiles * B, tiles, ms.size(), 1e3 * wall,
                    (ms.size() * tiles * B) / std::max(wall, 1e-9));
        if (env_flag("FORGE_PREFILL_PHASES", false))
            for (int i = 0; i < 3; ++i) phases(e, p, tiles);
    } else {
        const double secs = n > 6 ? std::atof(v[6]) : 0;
        warm(e, prompts[0]);
        run_prompts(e, {prompts[0]}, out, true, "peer_relay, traced");
        if (layers == LAYERS) run_prompts(e, prompts, out, false, "peer_relay");
        if (replay) run_prompts(e, {prompts[0]}, out, true, "peer_relay, replay", &given);
        if (secs > 0) {
            race(e, prompts.back(), "peer_relay, last pass", secs);
            phases(e, prompts.back());
        }
    }
#endif
    watch.at("closing", 0, 60);
    out.close();
    if (!out) quit("failed writing output");
    std::printf("REAL_QWEN DONE\n");
    return 0;
}

#endif
}

#ifndef FORGE_HIP_BUILD_DLL
int main(int n, char** v) {
    const int code = forge::qwen4::execute(n, v);
    std::fflush(stdout);
    std::_Exit(code);
}
#endif
