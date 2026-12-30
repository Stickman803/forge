#include "hip_glimmer_unified_3card.cuh"
#ifndef FORGE_LANES
#include "../core/bus_select.hpp"
#endif
#include "forge_engine_hip_abi.h"
#include "hip_glimmer_embed.hpp"

#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <immintrin.h>
#endif

namespace forge::unified3::rt {

using namespace forge::unified3;

#ifndef FORGE_LANES

inline void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorName(e));
}

inline int discover_third_bus(int bus_hub, int bus_twin) {
    const char* env = std::getenv("FORGE_BUS_THIRD");
    if (env && env[0] != '\0') {
        const int b = std::atoi(env);
        if (b == bus_hub || b == bus_twin || !forge::bus::spec_for(b)) {
            throw std::runtime_error(std::string("invalid FORGE_BUS_THIRD=") + env);
        }
        return b;
    }
    for (const forge::bus::CardSpec& s : forge::bus::kCards) {
        if (s.bus != bus_hub && s.bus != bus_twin) return s.bus;
    }
    throw std::runtime_error("no 3rd card found in bus_select table");
}

inline std::string resolve_third_pack(const char* hub_pack) {
    const char* env = std::getenv("FORGE_THIRD_PACK");
    if (env && env[0] != '\0') return std::string(env);
    std::string p(hub_pack);
    const size_t pos = p.rfind("hub-");
    if (pos != std::string::npos) {
        std::string cand = p;
        cand.replace(pos, 4, "third-");
        if (_access(cand.c_str(), 0) == 0) return cand;
    }
    const size_t slash = p.find_last_of("/\\");
    const size_t name_pos = slash == std::string::npos ? 0 : slash + 1;
    const size_t hpos = p.find("hub", name_pos);
    if (hpos != std::string::npos) {
        std::string cand = p;
        cand.replace(hpos, 3, "third");
        if (_access(cand.c_str(), 0) == 0) return cand;
    }
    return p + ".third";
}

inline void select_3cards_or_throw(int bus_hub, int bus_twin, int bus_third, forge::bus::Card out[3]) {
    const char* vis = std::getenv("HIP_VISIBLE_DEVICES");
    if (!vis || vis[0] == '\0') {
        throw std::runtime_error("HIP_VISIBLE_DEVICES is unset or empty; name the three cards in it");
    }
    int n = 0;
    const hipError_t e = hipGetDeviceCount(&n);
    if (e != hipSuccess || n <= 0) {
        throw std::runtime_error(std::string("no HIP device visible (") + hipGetErrorName(e) + ")");
    }
    const int want[3] = {bus_hub, bus_twin, bus_third};
    for (int k = 0; k < 3; ++k) {
        const forge::bus::CardSpec* s = forge::bus::spec_for(want[k]);
        if (!s) throw std::runtime_error("requested PCI bus is not a known card: " + std::to_string(want[k]));
        out[k] = forge::bus::Card{};
        out[k].spec = s;
    }
    for (int i = 0; i < n; ++i) {
        char pci[64] = {};
        const int bus = forge::bus::bus_of(i, pci);
        if (bus < 0) throw std::runtime_error("HIP device returned invalid PCI bus id");
        int hit = -1;
        for (int k = 0; k < 3; ++k) {
            if (out[k].spec->bus == bus) hit = k;
        }
        if (hit < 0) continue;
        if (out[hit].dev >= 0) throw std::runtime_error("duplicate PCI bus visible: " + std::to_string(bus));
        hipDeviceProp_t p{};
        check_hip(hipGetDeviceProperties(&p, i), "hipGetDeviceProperties");
        const char* arch = out[hit].spec->arch;
        if (std::strncmp(p.gcnArchName, arch, std::strlen(arch)) != 0) {
            throw std::runtime_error("PCI bus " + std::to_string(bus) + " arch mismatch");
        }
        out[hit].dev = i;
        std::memcpy(out[hit].pci, pci, sizeof(pci));
        std::strncpy(out[hit].arch, p.gcnArchName, sizeof(out[hit].arch) - 1);
    }
    for (int k = 0; k < 3; ++k) {
        if (out[k].dev < 0) throw std::runtime_error("required card not visible on bus " + std::to_string(want[k]));
    }
}

struct Memory {
    forge::bus::Card card;
    std::vector<void*> kept;
    std::vector<void*> pinned;
    size_t kv_bytes = 0;

    void here() const { check_hip(hipSetDevice(card.dev), "hipSetDevice"); }
    template <class T> T* get(size_t n) {
        here();
        void* p = nullptr;
        const size_t bytes = n * sizeof(T) + 4096u;
        check_hip(hipMalloc(&p, bytes), "hipMalloc");
        kept.push_back(p);
        if (n * sizeof(T) < (1u << 22)) check_hip(hipMemset(p, 0, n * sizeof(T)), "hipMemset");
        return static_cast<T*>(p);
    }
    template <class T> T* get_kv(size_t n) {
        kv_bytes += n * sizeof(T);
        return get<T>(n);
    }
    template <class T> T* shared(size_t n) {
        here();
        void* p = nullptr;
        check_hip(hipHostMalloc(&p, n * sizeof(T), hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable), "hipHostMalloc");
        std::memset(p, 0, n * sizeof(T));
        pinned.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T> T* shared_dev(T* host_ptr) {
        here();
        void* dp = nullptr;
        check_hip(hipHostGetDevicePointer(&dp, host_ptr, 0), "hipHostGetDevicePointer");
        return static_cast<T*>(dp);
    }
    void put(void* to, const void* from, size_t bytes) {
        here();
        check_hip(hipMemcpy(to, from, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    void take(void* to, const void* from, size_t bytes) {
        here();
        check_hip(hipMemcpy(to, from, bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
    }
    ~Memory() {
        if (card.dev >= 0) (void)hipSetDevice(card.dev);
        for (void* p : kept) (void)hipFree(p);
        for (void* p : pinned) (void)hipHostFree(p);
    }
};

struct SafePackFile {
    static constexpr size_t PART = 32u << 20;
    int file = -1;
    std::string path;
    std::vector<char> host[2];
    size_t left = 0;
    size_t at = 0;
    int now = 1;
    std::future<size_t> next;

    explicit SafePackFile(const std::string& p) : path(p), host{std::vector<char>(PART), std::vector<char>(PART)} {
        if (_sopen_s(&file, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) {
            throw std::runtime_error("missing weight pack: " + path);
        }
        fetch(0);
    }
    SafePackFile(const SafePackFile&) = delete;
    ~SafePackFile() {
        if (next.valid()) {
            try { (void)next.get(); } catch (...) {}
        }
        if (file >= 0) _close(file);
    }
    void fetch(int i) {
        next = std::async(std::launch::async, [this, i] {
            size_t have = 0;
            for (int got; have < PART && (got = _read(file, host[i].data() + have, static_cast<unsigned>(PART - have))) != 0; have += size_t(got)) {
                if (got < 0) throw std::runtime_error("failed reading weight pack: " + path);
            }
            return have;
        });
    }
    bool more() {
        if (left) return true;
        if (!next.valid()) return false;
        left = next.get();
        now ^= 1;
        at = 0;
        if (left) fetch(now ^ 1);
        return left > 0;
    }
    template <class T> T* load(Memory& m, size_t n) {
        T* p = m.get<T>(n);
        for (size_t done = 0, bytes = n * sizeof(T); done < bytes;) {
            if (!more()) throw std::runtime_error("weight pack is truncated: " + path);
            const size_t part = std::min(left, bytes - done);
            m.put(reinterpret_cast<char*>(p) + done, host[now].data() + at, part);
            done += part;
            at += part;
            left -= part;
        }
        return p;
    }
};

inline double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void check_third_coop_wgs(int blocks) {
    const int lim = coop_wg_limit(true, blocks);
    if (blocks > lim) {
        throw std::logic_error("RX 6600 cooperative WG count exceeds 28: " + std::to_string(blocks));
    }
}

struct UnifiedLayer {
    Int4 a{}, o{}, f{}, d_hub{}, d_twin{};
    const float *pre = nullptr, *post_attn = nullptr, *ffn = nullptr, *post_ffn = nullptr;
    u32 *K = nullptr, *V = nullptr;
    float* meta = nullptr;
    u32 *cur_K = nullptr, *cur_V = nullptr;
    float* cur_meta = nullptr;
    bool local = true;
    int global_idx = -1;
};

struct Side {
    Memory mem;
    forge::split::Launch run;
    std::vector<UnifiedLayer> layer;
    Int4 head{};
    const float* last_norm = nullptr;
    u32 *xa = nullptr, *xf = nullptr, *xo = nullptr, *xd = nullptr;
    u32 *xa16_last = nullptr;
    float *raw = nullptr, *raw128 = nullptr, *oo = nullptr, *oo128 = nullptr;
    float *of = nullptr, *od_hub = nullptr, *od_twin = nullptr, *od_sum128 = nullptr;
    float *res = nullptr, *res128 = nullptr, *oh = nullptr, *d_logits_shard = nullptr, *d_taps_half = nullptr;
    u32* Q = nullptr;
    float* qf = nullptr;
    float* part_attn = nullptr;
    float2* zr_attn = nullptr;
    u64* inc = nullptr;
    int* d_row_pos = nullptr;
    u32* d_anc = nullptr;
    int *d_write_local = nullptr, *d_write_global = nullptr;
    int* h_meta = nullptr;
    int* d_meta = nullptr;
    int* h_pos128 = nullptr;
    int* d_pos128 = nullptr;
    int* h_wl128 = nullptr;
    int* d_wl128 = nullptr;
    int* h_wg128 = nullptr;
    int* d_wg128 = nullptr;
    unsigned long long *d_ck_ptrs = nullptr, *d_cv_ptrs = nullptr, *d_cm_ptrs = nullptr;
    unsigned long long *d_pk_ptrs = nullptr, *d_pv_ptrs = nullptr, *d_pm_ptrs = nullptr;
    int* d_layer_gidx = nullptr;
    float *h_emb = nullptr, *d_emb = nullptr;
    float *h_emb128 = nullptr, *d_emb128 = nullptr;
    int *h_arg_ids = nullptr, *d_arg_ids = nullptr;
    float *h_arg_vals = nullptr, *d_arg_vals = nullptr;
    float *d_gm = nullptr, *d_thr = nullptr;
    int *d_tk_cnt = nullptr, *d_tk_ids = nullptr, *h_tk_cnt = nullptr, *h_tk_ids = nullptr;
    float *d_tk_vals = nullptr, *h_tk_vals = nullptr;
    std::vector<int*> d_commit_dst_global;
    std::vector<u32*> d_page_tables;
    std::vector<std::vector<u32>> pt_shadow;
    V *rx_peer = nullptr, *tx_peer = nullptr, *rx_stop_ht = nullptr, *tx_stop_ht = nullptr;
    V *tx_third = nullptr, *rx_third = nullptr, *rx_stop_3 = nullptr, *tx_stop_3 = nullptr;
    V *rx_from_hub = nullptr, *rx_from_twin = nullptr, *tx_to_hub = nullptr, *tx_to_twin = nullptr;
    V *rx_stop_h3 = nullptr, *tx_stop_h3 = nullptr, *rx_stop_t3 = nullptr, *tx_stop_t3 = nullptr;
    V* flag = nullptr;
    u32* h_flag = nullptr;
    u32 *ledger = nullptr, *h_ledger = nullptr;
    u32 *ready = nullptr, *h_ready = nullptr;
    u32 taken = 0;
    int role = 0;
    int own = 0;
    int f_rows = 0;
    int head_rows = 0;
    int head_offset = 0;
    int p_d = 0;
    const char* name = "";

    template <class... A> void go(int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
        run(blocks, threads, kernel, args...);
    }
    ~Side() {
        if (run.stream && mem.card.dev >= 0) {
            (void)hipSetDevice(mem.card.dev);
            (void)hipStreamDestroy(run.stream);
        }
    }
};

inline Int4 load_matrix(SafePackFile& in, Memory& m, size_t rows, size_t cols) {
    const uint4* w = in.load<uint4>(m, rows * cols / 32u);
    return {w, in.load<forge::SO>(m, rows * cols / 256u)};
}

inline uint64_t pack_file_size(const std::string& path) {
    int fd = -1;
    if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) {
        throw std::runtime_error("missing weight pack: " + path);
    }
    const __int64 sz = _filelengthi64(fd);
    _close(fd);
    if (sz < 0) throw std::runtime_error("failed sizing weight pack: " + path);
    return (uint64_t)sz;
}

inline void load_side(Side& s, const std::string& path, int layers, int ring, int pool_pages, int max_splits, int& global_count_out) {
    Memory& m = s.mem;
    SafePackFile in(path);
    const int F = s.f_rows;
    const bool ht = s.role < 2;
    int global_count = 0;
    for (int l = 0; l < layers; ++l) {
        UnifiedLayer w{};
        if (ht) {
            w.a = load_matrix(in, m, ROWS_A, H);
            w.o = load_matrix(in, m, HH, 2 * HALF_A);
        }
        w.f = load_matrix(in, m, 2 * F, H);
        w.d_hub = load_matrix(in, m, HH, F);
        w.d_twin = load_matrix(in, m, HH, F);
        if (ht) {
            w.pre = in.load<float>(m, HH);
            w.post_attn = in.load<float>(m, HH);
            w.ffn = in.load<float>(m, HH);
            w.post_ffn = in.load<float>(m, HH);
            w.local = (l % 4) != 3;
            const int pages = w.local ? (ring / kPage) : pool_pages;
            if (!w.local) w.global_idx = global_count++;
            w.K = m.get_kv<u32>(KvShape1::key_words(pages));
            w.V = m.get_kv<u32>(KvShape1::value_words(pages));
            w.meta = m.get_kv<float>(KvShape1::meta_words(pages));
            w.cur_K = m.get<u32>((size_t)B * 32u);
            w.cur_V = m.get<u32>((size_t)(B / 4) * (size_t)HD);
            w.cur_meta = m.get<float>((size_t)B * 4u);
        }
        s.layer.push_back(w);
    }
    if (layers == kMaxLayers) {
        if (ht) s.last_norm = in.load<float>(m, HH);
        s.head = load_matrix(in, m, s.head_rows, H);
        if (in.more()) throw std::runtime_error("weight pack is longer than expected: " + path);
        s.oh = m.get<float>((size_t)B * (size_t)s.head_rows);
        s.d_logits_shard = m.get<float>((size_t)B * (size_t)s.head_rows);
    }
    global_count_out = global_count;
    s.xa = m.get<u32>(2u * (size_t)HalfM<H, kChunk>::WORDS);
    s.xf = m.get<u32>(2u * (size_t)HalfM<H, kChunk>::WORDS);
    s.xd = m.get<u32>(half_words(2 * F, kChunk));
    s.xa16_last = m.get<u32>(2u * (size_t)HalfM<H, B>::WORDS);
    s.of = m.get<float>((size_t)kChunk * (size_t)(2 * F));
    s.od_hub = m.get<float>((size_t)std::max(kChunk, s.p_d * B) * (size_t)HH);
    s.od_twin = m.get<float>((size_t)std::max(kChunk, s.p_d * B) * (size_t)HH);
    s.od_sum128 = m.get<float>((size_t)kChunk * (size_t)HH);
    s.h_ledger = m.shared<u32>(4);
    s.ledger = m.shared_dev(s.h_ledger);
    s.h_flag = m.shared<u32>(16);
    s.flag = reinterpret_cast<V*>(m.shared_dev(s.h_flag));
    s.h_ready = m.shared<u32>(64);
    s.ready = m.shared_dev(s.h_ready);
    s.h_arg_ids = m.shared<int>((size_t)B * 4u);
    s.d_arg_ids = m.shared_dev(s.h_arg_ids);
    s.h_arg_vals = m.shared<float>((size_t)B * 4u);
    s.d_arg_vals = m.shared_dev(s.h_arg_vals);
    s.d_gm = m.get<float>((size_t)B * 512u);
    s.d_thr = m.get<float>((size_t)B);
    s.d_tk_cnt = m.get<int>((size_t)B);
    s.d_tk_ids = m.get<int>((size_t)B * 1024u);
    s.d_tk_vals = m.get<float>((size_t)B * 1024u);
    s.h_tk_cnt = m.shared<int>((size_t)B);
    s.h_tk_ids = m.shared<int>((size_t)B * 1024u);
    s.h_tk_vals = m.shared<float>((size_t)B * 1024u);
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
        s.part_attn = m.get<float>((size_t)max_splits * (size_t)kChunk * (size_t)QH * (size_t)HD);
        s.zr_attn = m.get<float2>((size_t)max_splits * (size_t)kChunk * (size_t)QH);
        s.d_taps_half = m.get<float>((size_t)B * (size_t)kNumTaps * (size_t)HH);
        s.h_meta = m.shared<int>(384);
        s.d_meta = m.shared_dev(s.h_meta);
        s.d_row_pos = s.d_meta;
        s.d_anc = reinterpret_cast<u32*>(s.d_meta + 16);
        s.d_write_local = s.d_meta + 32;
        s.d_write_global = s.d_meta + 48;
        s.h_pos128 = m.shared<int>((size_t)kChunk);
        s.d_pos128 = m.shared_dev(s.h_pos128);
        s.h_wl128 = m.shared<int>((size_t)kChunk);
        s.d_wl128 = m.shared_dev(s.h_wl128);
        s.h_wg128 = m.shared<int>((size_t)kChunk);
        s.d_wg128 = m.shared_dev(s.h_wg128);
        s.h_emb = m.shared<float>((size_t)B * (size_t)HH);
        s.d_emb = m.shared_dev(s.h_emb);
        s.h_emb128 = m.shared<float>((size_t)kChunk * (size_t)HH);
        s.d_emb128 = m.shared_dev(s.h_emb128);
        std::vector<unsigned long long> ckp((size_t)layers), cvp((size_t)layers), cmp((size_t)layers);
        std::vector<unsigned long long> pkp((size_t)layers), pvp((size_t)layers), pmp((size_t)layers);
        std::vector<int> lgidx((size_t)layers, -1);
        for (int l = 0; l < layers; ++l) {
            const UnifiedLayer& lw = s.layer[(size_t)l];
            ckp[(size_t)l] = (unsigned long long)(uintptr_t)lw.cur_K;
            cvp[(size_t)l] = (unsigned long long)(uintptr_t)lw.cur_V;
            cmp[(size_t)l] = (unsigned long long)(uintptr_t)lw.cur_meta;
            pkp[(size_t)l] = (unsigned long long)(uintptr_t)lw.K;
            pvp[(size_t)l] = (unsigned long long)(uintptr_t)lw.V;
            pmp[(size_t)l] = (unsigned long long)(uintptr_t)lw.meta;
            lgidx[(size_t)l] = lw.global_idx;
        }
        s.d_ck_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_cv_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_cm_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_pk_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_pv_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_pm_ptrs = m.get<unsigned long long>((size_t)layers);
        s.d_layer_gidx = m.get<int>((size_t)layers);
        m.put(s.d_ck_ptrs, ckp.data(), (size_t)layers * sizeof(unsigned long long));
        m.put(s.d_cv_ptrs, cvp.data(), (size_t)layers * sizeof(unsigned long long));
        m.put(s.d_cm_ptrs, cmp.data(), (size_t)layers * sizeof(unsigned long long));
        m.put(s.d_pk_ptrs, pkp.data(), (size_t)layers * sizeof(unsigned long long));
        m.put(s.d_pv_ptrs, pvp.data(), (size_t)layers * sizeof(unsigned long long));
        m.put(s.d_pm_ptrs, pmp.data(), (size_t)layers * sizeof(unsigned long long));
        m.put(s.d_layer_gidx, lgidx.data(), (size_t)layers * sizeof(int));
        s.d_commit_dst_global.resize((size_t)global_count);
        s.d_page_tables.resize((size_t)global_count);
        s.pt_shadow.resize((size_t)global_count);
        for (int g = 0; g < global_count; ++g) {
            s.d_commit_dst_global[(size_t)g] = s.d_meta + 96 + g * 16;
            s.d_page_tables[(size_t)g] = m.get<u32>((size_t)pool_pages);
        }
        u64 inc[HD / 2];
        rope_table(inc, HD, 500000);
        s.inc = m.get<u64>(HD / 2);
        m.put(s.inc, inc, sizeof(inc));
    }
}

struct UnifiedEngine3 {
    Side hub;
    Side twin;
    Side third;
    tp::PeerChannel link_ht;
    u32* h_xf_h23 = nullptr;
    u32* h_xf_t23 = nullptr;
    u32* h_d_32h = nullptr;
    u32* h_d_32t = nullptr;
    u32* h_stop_h3 = nullptr;
    u32* h_stop_t3 = nullptr;
    float* h_tap_twin = nullptr;
    u32* h_tap_flag = nullptr;
    float* d_tap_twin_on_twin = nullptr;
    float* d_tap_twin_on_hub = nullptr;
    u32* d_tap_flag_on_twin = nullptr;
    V* d_tap_flag_on_hub = nullptr;
    forge::hip_bridge::EmbedTable embed;
    std::vector<float> emb_scratch;
    std::vector<float> logits_tmp_;
    std::vector<float> tap_half_h_;
    std::vector<float> tap_half_t_;
    std::vector<float> prefill_logits_tmp_;
    int layers = kMaxLayers;
    int window = kWinDefault;
    int ring = kRingDefault;
    int pool_pages = 1040;
    int global_layers = 13;
    int splits_local = kDefaultSplitsLocal;
    int splits_global = kDefaultSplitsGlobal;
    int max_splits = kMaxSplits;
    SplitLayout split_layout = kSplitCur;
    bool fp16_wire = true;
    double load_seconds = 0.0;
    u32 tries = 0;
    u64 pass_count = 0;
    u32 last_epoch_wrap = 0;
    u32 q_epoch_active_ = 1;
    ForgeHipStats stats{};
    uint32_t* cached_flag_host = nullptr;
    uint32_t* cached_flag_dev = nullptr;
    bool queued = false;
    u32 q_epoch = 0;
    u32 q_key = 0;
    u64 q_pass_idx = 0;
    int q_committed = 0;
    int q_active_rows = 0;
    int q_need_logits = 0;
    int q_direct = 0;
    int q_logits_mode = 0;
    int q_max_k = 0;
    int last_emb_rows = B;

    void clear_host_links() {
        std::memset(h_xf_h23, 0, kWireH3WordsMax * 4u);
        std::memset(h_xf_t23, 0, kWireH3WordsMax * 4u);
        std::memset(h_d_32h, 0, kWire32hWordsMax * 4u);
        std::memset(h_d_32t, 0, kWire32hWordsMax * 4u);
        std::memset(h_stop_h3, 0, 16u * 4u);
        std::memset(h_stop_t3, 0, 16u * 4u);
    }

    explicit UnifiedEngine3(const ForgeHipConfig& cfg)
        : emb_scratch((size_t)kChunk * H, 0.0f),
          layers(cfg.layers > 0 ? cfg.layers : kMaxLayers),
          window(cfg.window > 0 ? cfg.window : kWinDefault),
          ring(cfg.ring > 0 ? cfg.ring : kRingDefault),
          pool_pages(cfg.pool_pages > 0 ? cfg.pool_pages : (cfg.ctx + kPage - 1) / kPage + 16),
          fp16_wire(cfg.use_fp16_wire != 0) {
        if (!cfg.hub_pack || !cfg.twin_pack || !cfg.model_dir) {
            throw std::invalid_argument("hub_pack, twin_pack, and model_dir are required");
        }
        if (layers < 1 || layers > kMaxLayers) throw std::invalid_argument("layers must be in [1, 52]");
        if (ring < window + kChunk || (ring % kPage) != 0 || pool_pages < 1) {
            throw std::invalid_argument("ring must be multiple of 64 and >= window + 128");
        }
        const std::string third_pack = resolve_third_pack(cfg.hub_pack);
        const uint64_t sz_hub = pack_file_size(cfg.hub_pack);
        const uint64_t sz_twin = pack_file_size(cfg.twin_pack);
        const uint64_t sz_third = pack_file_size(third_pack);
        const char* f_split_env = std::getenv("FORGE_F_SPLIT");
        if (!detect_split_layout(sz_hub, sz_twin, sz_third, layers, f_split_env, split_layout)) {
            throw std::runtime_error(
                "unsupported or mismatched split3 pack sizes (hub=" + std::to_string(sz_hub) +
                " twin=" + std::to_string(sz_twin) + " third=" + std::to_string(sz_third) +
                " layers=" + std::to_string(layers) +
                (f_split_env && f_split_env[0] ? (std::string(" FORGE_F_SPLIT=") + f_split_env) : std::string()) + ")");
        }

        const double t0 = now_seconds();
        const int bus_hub = cfg.bus_hub > 0 ? cfg.bus_hub : 3;
        const int bus_twin = cfg.bus_twin > 0 ? cfg.bus_twin : 6;
        const int bus_third = discover_third_bus(bus_hub, bus_twin);
        forge::bus::Card cards[3];
        select_3cards_or_throw(bus_hub, bus_twin, bus_third, cards);

        hub.role = 0; hub.own = 0; hub.f_rows = split_layout.f[0]; hub.head_rows = split_layout.head[0]; hub.head_offset = split_layout.head_off[0]; hub.p_d = split_layout.p_d[0]; hub.name = "hub"; hub.mem.card = cards[0];
        twin.role = 1; twin.own = 1; twin.f_rows = split_layout.f[1]; twin.head_rows = split_layout.head[1]; twin.head_offset = split_layout.head_off[1]; twin.p_d = split_layout.p_d[1]; twin.name = "twin"; twin.mem.card = cards[1];
        third.role = 2; third.own = 2; third.f_rows = split_layout.f[2]; third.head_rows = split_layout.head[2]; third.head_offset = split_layout.head_off[2]; third.p_d = split_layout.p_d[2]; third.name = "third"; third.mem.card = cards[2];

        embed.load(cfg.model_dir);

        int hg = 0, tg = 0, g3 = 0;
        load_side(hub, cfg.hub_pack, layers, ring, pool_pages, max_splits, hg);
        load_side(twin, cfg.twin_pack, layers, ring, pool_pages, max_splits, tg);
        load_side(third, third_pack, layers, ring, pool_pages, max_splits, g3);
        global_layers = hg;
        if (hg != tg) throw std::logic_error("global layer count mismatch between hub and twin");

        for (Side* s : {&hub, &twin, &third}) {
            s->mem.here();
            check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize after load");
        }
        if (!link_ht.open(cards[0].dev, cards[1].dev, kWireHtWordsMax * 4u)) {
            throw std::runtime_error("failed to open peer channel between hub and twin");
        }
        h_xf_h23 = hub.mem.shared<u32>(kWireH3WordsMax);
        h_xf_t23 = twin.mem.shared<u32>(kWireH3WordsMax);
        h_d_32h = third.mem.shared<u32>(kWire32hWordsMax);
        h_d_32t = third.mem.shared<u32>(kWire32hWordsMax);
        h_stop_h3 = hub.mem.shared<u32>(16);
        h_stop_t3 = twin.mem.shared<u32>(16);
        h_tap_twin = hub.mem.shared<float>((size_t)B * (size_t)kNumTaps * (size_t)HH);
        h_tap_flag = hub.mem.shared<u32>(16);

        hub.tx_third = reinterpret_cast<V*>(hub.mem.shared_dev(h_xf_h23));
        hub.rx_third = reinterpret_cast<V*>(hub.mem.shared_dev(h_d_32h));
        hub.rx_stop_3 = reinterpret_cast<V*>(hub.mem.shared_dev(h_stop_h3));
        hub.tx_stop_3 = hub.rx_stop_3 + 8;

        twin.tx_third = reinterpret_cast<V*>(twin.mem.shared_dev(h_xf_t23));
        twin.rx_third = reinterpret_cast<V*>(twin.mem.shared_dev(h_d_32t));
        twin.rx_stop_3 = reinterpret_cast<V*>(twin.mem.shared_dev(h_stop_t3));
        twin.tx_stop_3 = twin.rx_stop_3 + 8;

        third.rx_from_hub = reinterpret_cast<V*>(third.mem.shared_dev(h_xf_h23));
        third.rx_from_twin = reinterpret_cast<V*>(third.mem.shared_dev(h_xf_t23));
        third.tx_to_hub = reinterpret_cast<V*>(third.mem.shared_dev(h_d_32h));
        third.tx_to_twin = reinterpret_cast<V*>(third.mem.shared_dev(h_d_32t));
        third.tx_stop_h3 = reinterpret_cast<V*>(third.mem.shared_dev(h_stop_h3));
        third.rx_stop_h3 = third.tx_stop_h3 + 8;
        third.tx_stop_t3 = reinterpret_cast<V*>(third.mem.shared_dev(h_stop_t3));
        third.rx_stop_t3 = third.tx_stop_t3 + 8;

        d_tap_twin_on_hub = hub.mem.shared_dev(h_tap_twin);
        d_tap_twin_on_twin = twin.mem.shared_dev(h_tap_twin);
        d_tap_flag_on_hub = reinterpret_cast<V*>(hub.mem.shared_dev(h_tap_flag));
        d_tap_flag_on_twin = twin.mem.shared_dev(h_tap_flag);

        Side* ht_sides[2] = {&hub, &twin};
        for (int i = 0; i < 2; ++i) {
            Side& s = *ht_sides[i];
            s.mem.here();
            check_hip(hipStreamCreate(&s.run.stream), "hipStreamCreate");
            s.rx_peer = link_ht[i].rx;
            s.tx_peer = link_ht[i].tx.argument();
            s.rx_stop_ht = link_ht[i].rx_stop;
            s.tx_stop_ht = link_ht[i].tx_stop.argument();
        }
        third.mem.here();
        check_hip(hipStreamCreate(&third.run.stream), "hipStreamCreate third");
        for (Side* s : {&hub, &twin, &third})
            if (!link_ht.keep(s->mem.card.dev, s->h_ledger, true)) throw std::runtime_error("the peer channel cannot keep another ledger");

        load_seconds = now_seconds() - t0;
    }

    ~UnifiedEngine3() {
        for (Side* s : {&hub, &twin, &third}) {
            if (s->run.stream && s->mem.card.dev >= 0) {
                (void)hipSetDevice(s->mem.card.dev);
                (void)hipStreamSynchronize(s->run.stream);
            }
        }
        link_ht.close();
    }

    void reset_ready_counters() {
        for (Side* s : {&hub, &twin}) {
            std::memset(s->h_ready, 0, 64u * sizeof(u32));
            s->taken = 0;
        }
#ifdef _WIN32
        _mm_sfence();
#endif
    }

    u32 next_epoch() {
        const u32 e = link_ht.reserve(u32(layers + 2));
        if (!e) throw std::runtime_error("no peer tags left");
        if (e < last_epoch_wrap) clear_host_links();
        last_epoch_wrap = e;
        return e;
    }

    void update_page_tables(int num_global_layers, int num_global_pages, const uint32_t* const* pts, bool use_async) {
        if (num_global_pages <= 0) return;
        if (num_global_pages > pool_pages) throw std::out_of_range("num_global_pages exceeds allocated pool_pages");
        if (num_global_layers != global_layers) throw std::invalid_argument("global layer count mismatch");
        for (Side* s : {&hub, &twin}) {
            bool set = false;
            for (int g = 0; g < global_layers; ++g) {
                auto& sh = s->pt_shadow[(size_t)g];
                const u32* src = pts[g];
                bool dirty = int(sh.size()) != num_global_pages;
                if (!dirty && std::memcmp(sh.data(), src, (size_t)num_global_pages * sizeof(u32)) != 0) dirty = true;
                if (!dirty) continue;
                if (!set) {
                    s->mem.here();
                    set = true;
                }
                sh.assign(src, src + num_global_pages);
                if (use_async) {
                    check_hip(hipMemcpyAsync(s->d_page_tables[(size_t)g], sh.data(), (size_t)num_global_pages * sizeof(u32), hipMemcpyHostToDevice, s->run.stream), "hipMemcpyAsync pt");
                } else {
                    check_hip(hipMemcpy(s->d_page_tables[(size_t)g], sh.data(), (size_t)num_global_pages * sizeof(u32), hipMemcpyHostToDevice), "hipMemcpy pt");
                }
            }
        }
    }

    template <int M, int C, int P, bool NORM>
    void launch_product_dual(Side& s, const Int4& w, u32* x, float* out, u32 at_peer, V* tx_host, u32 tag) {
        s.taken += TAKERS;
        s.go(2 * TAKERS + (M / 32 * P + 7) / 8, 256, k_uni_product_dual_b16<M, C, P, NORM>,
             w.codes, w.scales, x, out, s.tx_peer + at_peer, tx_host, s.rx_peer + at_peer,
             s.rx_stop_ht, s.tx_stop_ht, s.ledger, s.ready, s.taken, q_epoch_active_, tag, s.own);
    }

    void attention_b16_side(Side& s, int l, int committed_len, int active_rows) {
        const UnifiedLayer& w = s.layer[(size_t)l];
        const int* wslot = w.local ? s.d_write_local : s.d_write_global;
        const u32* pt = w.local ? nullptr : s.d_page_tables[(size_t)w.global_idx];
        if (w.local) {
            s.go((active_rows * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<B, PARTS_A, true>,
                 s.raw, s.inc, s.d_row_pos, wslot, s.Q, s.qf, w.K, w.V, w.meta, w.cur_K, w.cur_V, w.cur_meta, active_rows, 1);
            s.go(B, 512, k_uni_attend_i8<true, PARTS_A>,
                 s.Q, s.qf, w.K, w.V, w.meta, w.cur_K, w.cur_V, w.cur_meta, s.raw, s.d_row_pos, s.d_anc, pt,
                 s.xo + (size_t)s.own * (size_t)HalfM<2 * HALF_A, B>::WORDS, committed_len, ring, window, active_rows);
        } else {
            s.go((active_rows * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<B, PARTS_A, false>,
                 s.raw, s.inc, s.d_row_pos, wslot, s.Q, s.qf, w.K, w.V, w.meta, w.cur_K, w.cur_V, w.cur_meta, active_rows, 1);
            s.go(B, 512, k_uni_attend_i8<false, PARTS_A>,
                 s.Q, s.qf, w.K, w.V, w.meta, w.cur_K, w.cur_V, w.cur_meta, s.raw, s.d_row_pos, s.d_anc, pt,
                 s.xo + (size_t)s.own * (size_t)HalfM<2 * HALF_A, B>::WORDS, committed_len, ring, window, active_rows);
        }
    }

    void launch_head_side(Side& s, int active_rows, int logits_mode, int want_k) {
        if (logits_mode == 1) {
            s.go(active_rows * 4, 256, k_uni_head_argmax4, s.oh, s.head_rows, active_rows, s.head_offset, s.d_arg_ids, s.d_arg_vals);
        } else if (logits_mode == 2) {
            const int hwg = (s.head_rows + 511) / 512;
            s.go(active_rows * hwg, 32, k_uni_head_gmax, s.oh, s.d_gm, s.head_rows, hwg);
            s.go(active_rows, 256, k_uni_head_thr, s.d_gm, s.d_thr, s.d_tk_cnt, hwg, want_k);
            s.go(active_rows * hwg, 32, k_uni_head_cand, s.oh, s.d_thr, s.d_tk_cnt, s.d_tk_ids, s.d_tk_vals, s.head_rows, hwg, s.head_offset);
            check_hip(hipMemcpyAsync(s.h_tk_cnt, s.d_tk_cnt, (size_t)active_rows * sizeof(int), hipMemcpyDeviceToHost, s.run.stream), "d2h tk_cnt");
            check_hip(hipMemcpyAsync(s.h_tk_ids, s.d_tk_ids, (size_t)active_rows * 1024u * sizeof(int), hipMemcpyDeviceToHost, s.run.stream), "d2h tk_ids");
            check_hip(hipMemcpyAsync(s.h_tk_vals, s.d_tk_vals, (size_t)active_rows * 1024u * sizeof(float), hipMemcpyDeviceToHost, s.run.stream), "d2h tk_vals");
        } else {
            s.go((B * s.head_rows + 1023) / 1024, 256, k_uni_logits_out_shard, s.oh, s.d_logits_shard, s.head_rows);
        }
    }

    template <class W, class SC>
    void launch_ht_b16_side(Side& s, u32 epoch, int committed_len, int active_rows, bool need_logits, int logits_mode, int want_k) {
        using WL = WireLayout<B>;
        s.mem.here();
        s.go(16, 256, k_uni_copy_res_half<B>, s.d_emb, s.res, B, HH, HH);
        s.go(B, 256, k_uni_open_half<B>, s.res, s.layer[0].pre, s.xa + (size_t)s.own * (size_t)HalfM<H, B>::WORDS, B);
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + u32(l);
            const UnifiedLayer& lw = s.layer[(size_t)l];
            launch_product_dual<ROWS_A, H, PARTS_A, true>(s, lw.a, s.xa, s.raw, WL::AT_XA, nullptr, tag);
            attention_b16_side(s, l, committed_len, active_rows);
            launch_product_dual<HH, 2 * HALF_A, PARTS_O, false>(s, lw.o, s.xo, s.oo, WL::AT_XO, nullptr, tag);
            s.go(B, 256, k_uni_resid_o<B, PARTS_O, split::WHOLE>, s.res, s.oo, lw.post_attn, lw.ffn,
                 s.xf, s.tx_peer + WL::AT_S1, s.rx_peer + WL::AT_S1, s.rx_stop_ht, s.tx_stop_ht, s.ledger, epoch, tag, s.own, B);
            const float* next_pre = l + 1 < layers ? s.layer[(size_t)(l + 1)].pre : (s.last_norm ? s.last_norm : lw.pre);
            if (s.own == 0) {
                launch_product_dual<2 * SC::kF0, H, 1, true>(s, lw.f, s.xf, s.of, WL::AT_XF, s.tx_third + WL::AT3_XF, tag);
                s.go(B, 512, k_uni_swiglu<SC::kF0, B>, s.of, s.xd, B);
                s.go((HH / 32 * SC::kPD0 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF0, SC::kPD0>, lw.d_twin.codes, lw.d_twin.scales, s.xd, s.od_twin);
                s.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD0, W>, s.od_twin, (const float*)(s.xd + HalfM<2 * SC::kF0, B>::SCALE), s.tx_peer + WL::AT_D_HT, tag, B);
                s.go((HH / 32 * SC::kPD0 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF0, SC::kPD0>, lw.d_hub.codes, lw.d_hub.scales, s.xd, s.od_hub);
                s.go(B, 256, k_uni_d_recv_sum<B, SC::kPD0, W>, s.od_hub, (const float*)(s.xd + HalfM<2 * SC::kF0, B>::SCALE), s.od_sum128,
                     s.rx_peer + WL::AT_D_HT, s.rx_third, s.tx_peer + WL::AT_S2,
                     s.rx_stop_ht, s.tx_stop_ht, s.rx_stop_3, s.tx_stop_3, s.ledger, epoch, tag, B);
                s.go(B, 256, k_uni_d_finish<B>, s.res, s.od_sum128, lw.post_ffn, next_pre, s.xa,
                     s.rx_peer + WL::AT_S2, s.rx_stop_ht, s.tx_stop_ht, s.ledger, epoch, tag, s.own, B);
            } else {
                launch_product_dual<2 * SC::kF1, H, 1, true>(s, lw.f, s.xf, s.of, WL::AT_XF, s.tx_third + WL::AT3_XF, tag);
                s.go(B, 512, k_uni_swiglu<SC::kF1, B>, s.of, s.xd, B);
                s.go((HH / 32 * SC::kPD1 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF1, SC::kPD1>, lw.d_hub.codes, lw.d_hub.scales, s.xd, s.od_hub);
                s.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD1, W>, s.od_hub, (const float*)(s.xd + HalfM<2 * SC::kF1, B>::SCALE), s.tx_peer + WL::AT_D_HT, tag, B);
                s.go((HH / 32 * SC::kPD1 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF1, SC::kPD1>, lw.d_twin.codes, lw.d_twin.scales, s.xd, s.od_twin);
                s.go(B, 256, k_uni_d_recv_sum<B, SC::kPD1, W>, s.od_twin, (const float*)(s.xd + HalfM<2 * SC::kF1, B>::SCALE), s.od_sum128,
                     s.rx_peer + WL::AT_D_HT, s.rx_third, s.tx_peer + WL::AT_S2,
                     s.rx_stop_ht, s.tx_stop_ht, s.rx_stop_3, s.tx_stop_3, s.ledger, epoch, tag, B);
                s.go(B, 256, k_uni_d_finish<B>, s.res, s.od_sum128, lw.post_ffn, next_pre, s.xa,
                     s.rx_peer + WL::AT_S2, s.rx_stop_ht, s.tx_stop_ht, s.ledger, epoch, tag, s.own, B);
            }
            for (int ti = 0; ti < kNumTaps; ++ti) {
                if (l == kTapLayers[ti]) {
                    s.go(B * 4, 256, k_uni_capture_tap_half, s.res, s.d_taps_half, ti, active_rows);
                    break;
                }
            }
        }
        if (need_logits) {
            const u32 tag_h = epoch + u32(layers);
            if (s.own == 0) launch_product_dual<SC::kH0, H, 1, true>(s, s.head, s.xa, s.oh, WL::AT_XA, s.tx_third + WL::AT3_XA, tag_h);
            else launch_product_dual<SC::kH1, H, 1, true>(s, s.head, s.xa, s.oh, WL::AT_XA, s.tx_third + WL::AT3_XA, tag_h);
            launch_head_side(s, active_rows, logits_mode, want_k);
        }
    }

    template <class W, class SC>
    void launch_third_b16(u32 epoch, int active_rows, bool need_logits, int logits_mode, int want_k) {
        using WL = WireLayout<B>;
        Side& s = third;
        s.mem.here();
        check_third_coop_wgs(TAKERS);
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + u32(l);
            const UnifiedLayer& lw = s.layer[(size_t)l];
            s.go(TAKERS, 256, k_uni_take_half_m<H, B>, s.rx_from_hub + WL::AT3_XF, s.rx_stop_h3, s.tx_stop_h3, s.ledger, s.xf, epoch, tag, 0, 0);
            s.go((2 * SC::kF2 / 32 + 7) / 8, 256, k_uni_gemv_third_half0<2 * SC::kF2, H>, lw.f.codes, lw.f.scales, s.xf, s.of);
            s.go(TAKERS, 256, k_uni_take_half_m<H, B>, s.rx_from_twin + WL::AT3_XF, s.rx_stop_t3, s.tx_stop_t3, s.ledger, s.xf, epoch, tag, 1, 0);
            s.go((2 * SC::kF2 / 32 + 7) / 8, 256, k_uni_gemv_third_half1<2 * SC::kF2, H, true>, lw.f.codes, lw.f.scales, s.xf, s.of);
            s.go(B, 512, k_uni_swiglu<SC::kF2, B>, s.of, s.xd, B);
            s.go((HH / 32 * SC::kPD2 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF2, SC::kPD2>, lw.d_hub.codes, lw.d_hub.scales, s.xd, s.od_hub);
            s.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD2, W>, s.od_hub, (const float*)(s.xd + HalfM<2 * SC::kF2, B>::SCALE), s.tx_to_hub, tag, B);
            s.go((HH / 32 * SC::kPD2 + 7) / 8, 256, k_uni_gemv_local_d<HH, SC::kF2, SC::kPD2>, lw.d_twin.codes, lw.d_twin.scales, s.xd, s.od_twin);
            s.go(TAKERS, 256, k_uni_give_d_half<B, SC::kPD2, W>, s.od_twin, (const float*)(s.xd + HalfM<2 * SC::kF2, B>::SCALE), s.tx_to_twin, tag, B);
        }
        if (need_logits) {
            const u32 tag_h = epoch + u32(layers);
            s.go(TAKERS, 256, k_uni_take_half_m<H, B>, s.rx_from_hub + WL::AT3_XA, s.rx_stop_h3, s.tx_stop_h3, s.ledger, s.xa, epoch, tag_h, 0, 0);
            s.go((SC::kH2 / 32 + 7) / 8, 256, k_uni_gemv_third_half0<SC::kH2, H>, s.head.codes, s.head.scales, s.xa, s.oh);
            s.go(TAKERS, 256, k_uni_take_half_m<H, B>, s.rx_from_twin + WL::AT3_XA, s.rx_stop_t3, s.tx_stop_t3, s.ledger, s.xa, epoch, tag_h, 1, 0);
            s.go((SC::kH2 / 32 + 7) / 8, 256, k_uni_gemv_third_half1<SC::kH2, H, true>, s.head.codes, s.head.scales, s.xa, s.oh);
            launch_head_side(s, active_rows, logits_mode, want_k);
        }
    }

    template <class W, class SC>
    void launch_ht_b128_side(Side& s, u32 epoch, int start_pos, int n_valid, bool need_logits) {
        using WL = WireLayout<kChunk>;
        s.mem.here();
        s.go(64, 256, k_uni_copy_res_half<kChunk>, s.d_emb128, s.res128, kChunk, HH, HH);
        s.go(kChunk, 256, k_uni_open_half<kChunk>, s.res128, s.layer[0].pre, s.xa + (size_t)s.own * (size_t)HalfM<H, kChunk>::WORDS, n_valid);
        const int p_hi_c = start_pos + n_valid - 1;
        const int p_lo_loc = std::max(0, start_pos - window + 1);
        const int sp_loc = choose_flash_splits(true, p_hi_c / kPage - p_lo_loc / kPage + 1, max_splits);
        const int sp_glb = choose_flash_splits(false, p_hi_c / kPage + 1, max_splits);
        constexpr int ntiles = (kChunk / 8) * (QH / 16);
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + u32(l);
            const UnifiedLayer& lw = s.layer[(size_t)l];
            s.go(TAKERS, 256, k_uni_give_half_dual<H, kChunk>, s.xa, s.tx_peer + WL::AT_XA, (V*)nullptr, tag, s.own);
            s.go(uni_gemm_grid(ROWS_A, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>,
                 lw.a.codes, lw.a.scales, s.xa, s.raw128, ROWS_A / 32, H / 32, s.own);
            s.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, s.rx_peer + WL::AT_XA, s.rx_stop_ht, s.tx_stop_ht, s.ledger, s.xa, epoch, tag, 1 - s.own, 0);
            s.go(uni_gemm_grid(ROWS_A, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>,
                 lw.a.codes, lw.a.scales, s.xa, s.raw128, ROWS_A / 32, H / 32, s.own);

            const int sp = lw.local ? sp_loc : sp_glb;
            const int* wslot = lw.local ? s.d_wl128 : s.d_wg128;
            const u32* pt = lw.local ? nullptr : s.d_page_tables[(size_t)lw.global_idx];
            if (lw.local) {
                s.go((n_valid * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<kChunk, 1, true>,
                     s.raw128, s.inc, s.d_pos128, wslot, s.Q, s.qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, n_valid, 0);
                s.go(ntiles * sp, 512, k_uni_flash_i8<kChunk, 8, 16, true>,
                     lw.K, lw.V, s.Q, lw.meta, s.qf, pt, s.d_pos128, s.part_attn, s.zr_attn, n_valid, ring, window, pool_pages, sp);
            } else {
                s.go((n_valid * (QH + 2) + 7) / 8, 256, k_uni_attn_prep_i8<kChunk, 1, false>,
                     s.raw128, s.inc, s.d_pos128, wslot, s.Q, s.qf, lw.K, lw.V, lw.meta, lw.cur_K, lw.cur_V, lw.cur_meta, n_valid, 0);
                s.go(ntiles * sp, 512, k_uni_flash_i8<kChunk, 8, 16, false>,
                     lw.K, lw.V, s.Q, lw.meta, s.qf, pt, s.d_pos128, s.part_attn, s.zr_attn, n_valid, ring, window, pool_pages, sp);
            }
            s.go(kChunk, 512, k_uni_attn_fin_half<kChunk>, s.part_attn, s.zr_attn, s.raw128, s.xo, sp, n_valid, s.own);

            s.go(TAKERS, 256, k_uni_give_half_dual<2 * HALF_A, kChunk>, s.xo, s.tx_peer + WL::AT_XO, (V*)nullptr, tag, s.own);
            s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * HALF_A, 1, false>,
                 lw.o.codes, lw.o.scales, s.xo, s.oo128, HH / 32, (2 * HALF_A) / 32, s.own);
            s.go(TAKERS, 256, k_uni_take_half_m<2 * HALF_A, kChunk>, s.rx_peer + WL::AT_XO, s.rx_stop_ht, s.tx_stop_ht, s.ledger, s.xo, epoch, tag, 1 - s.own, 0);
            s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * HALF_A, 2, false>,
                 lw.o.codes, lw.o.scales, s.xo, s.oo128, HH / 32, (2 * HALF_A) / 32, s.own);

            s.go(kChunk, 256, k_uni_resid_o<kChunk, 1, split::FIRST>, s.res128, s.oo128, lw.post_attn, lw.ffn,
                 s.xf, s.tx_peer + WL::AT_S1, s.rx_peer + WL::AT_S1, s.rx_stop_ht, s.tx_stop_ht, s.ledger, epoch, tag, s.own, n_valid);
            s.go(kChunk, 256, k_uni_resid_o<kChunk, 1, split::SECOND>, s.res128, s.oo128, lw.post_attn, lw.ffn,
                 s.xf, s.tx_peer + WL::AT_S1, s.rx_peer + WL::AT_S1, s.rx_stop_ht, s.tx_stop_ht, s.ledger, epoch, tag, s.own, n_valid);

            s.go(TAKERS, 256, k_uni_give_half_dual<H, kChunk>, s.xf, s.tx_peer + WL::AT_XF, s.tx_third + WL::AT3_XF, tag, s.own);
            const float* next_pre = l + 1 < layers ? s.layer[(size_t)(l + 1)].pre : (s.last_norm ? s.last_norm : lw.pre);
            if (s.own == 0) {
                s.go(uni_gemm_grid(2 * SC::kF0, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>,
                     lw.f.codes, lw.f.scales, s.xf, s.of, (2 * SC::kF0) / 32, H / 32, s.own);
                s.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, s.rx_peer + WL::AT_XF, s.rx_stop_ht, s.tx_stop_ht, s.ledger, s.xf, epoch, tag, 1 - s.own, 0);
                s.go(uni_gemm_grid(2 * SC::kF0, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>,
                     lw.f.codes, lw.f.scales, s.xf, s.of, (2 * SC::kF0) / 32, H / 32, s.own);
                s.go(kChunk, 512, k_uni_swiglu<SC::kF0, kChunk>, s.of, s.xd, n_valid);
                s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF0, 0, false>,
                     lw.d_twin.codes, lw.d_twin.scales, s.xd, s.od_twin, HH / 32, SC::kF0 / 32, 0);
                s.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, s.od_twin, (const float*)(s.xd + HalfM<2 * SC::kF0, kChunk>::SCALE), s.tx_peer + WL::AT_D_HT, tag, n_valid);
                s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF0, 0, false>,
                     lw.d_hub.codes, lw.d_hub.scales, s.xd, s.od_hub, HH / 32, SC::kF0 / 32, 0);
                s.go(kChunk, 256, k_uni_d_recv_sum<kChunk, 1, W>, s.od_hub, (const float*)(s.xd + HalfM<2 * SC::kF0, kChunk>::SCALE), s.od_sum128,
                     s.rx_peer + WL::AT_D_HT, s.rx_third, s.tx_peer + WL::AT_S2,
                     s.rx_stop_ht, s.tx_stop_ht, s.rx_stop_3, s.tx_stop_3, s.ledger, epoch, tag, n_valid);
            } else {
                s.go(uni_gemm_grid(2 * SC::kF1, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>,
                     lw.f.codes, lw.f.scales, s.xf, s.of, (2 * SC::kF1) / 32, H / 32, s.own);
                s.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, s.rx_peer + WL::AT_XF, s.rx_stop_ht, s.tx_stop_ht, s.ledger, s.xf, epoch, tag, 1 - s.own, 0);
                s.go(uni_gemm_grid(2 * SC::kF1, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>,
                     lw.f.codes, lw.f.scales, s.xf, s.of, (2 * SC::kF1) / 32, H / 32, s.own);
                s.go(kChunk, 512, k_uni_swiglu<SC::kF1, kChunk>, s.of, s.xd, n_valid);
                s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF1, 0, false>,
                     lw.d_hub.codes, lw.d_hub.scales, s.xd, s.od_hub, HH / 32, SC::kF1 / 32, 0);
                s.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, s.od_hub, (const float*)(s.xd + HalfM<2 * SC::kF1, kChunk>::SCALE), s.tx_peer + WL::AT_D_HT, tag, n_valid);
                s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF1, 0, false>,
                     lw.d_twin.codes, lw.d_twin.scales, s.xd, s.od_twin, HH / 32, SC::kF1 / 32, 0);
                s.go(kChunk, 256, k_uni_d_recv_sum<kChunk, 1, W>, s.od_twin, (const float*)(s.xd + HalfM<2 * SC::kF1, kChunk>::SCALE), s.od_sum128,
                     s.rx_peer + WL::AT_D_HT, s.rx_third, s.tx_peer + WL::AT_S2,
                     s.rx_stop_ht, s.tx_stop_ht, s.rx_stop_3, s.tx_stop_3, s.ledger, epoch, tag, n_valid);
            }
            s.go(kChunk, 256, k_uni_d_finish<kChunk>, s.res128, s.od_sum128, lw.post_ffn, next_pre, s.xa,
                 s.rx_peer + WL::AT_S2, s.rx_stop_ht, s.tx_stop_ht, s.ledger, epoch, tag, s.own, n_valid);
        }
        if (need_logits) {
            const u32 tag_h = epoch + u32(layers);
            s.go(16, 256, k_uni_extract_last_half, s.xa, s.xa16_last, n_valid - 1, s.own);
            if (s.own == 0) launch_product_dual<SC::kH0, H, 1, true>(s, s.head, s.xa16_last, s.oh, WireLayout<B>::AT_XA, s.tx_third + WireLayout<B>::AT3_XA, tag_h);
            else launch_product_dual<SC::kH1, H, 1, true>(s, s.head, s.xa16_last, s.oh, WireLayout<B>::AT_XA, s.tx_third + WireLayout<B>::AT3_XA, tag_h);
            s.go((s.head_rows + 1023) / 1024, 256, k_uni_logits_out_shard, s.oh, s.d_logits_shard, s.head_rows);
        }
    }

    template <class W, class SC>
    void launch_third_b128(u32 epoch, int n_valid, bool need_logits) {
        using WL = WireLayout<kChunk>;
        Side& s = third;
        s.mem.here();
        check_third_coop_wgs(TAKERS);
        for (int l = 0; l < layers; ++l) {
            const u32 tag = epoch + u32(l);
            const UnifiedLayer& lw = s.layer[(size_t)l];
            s.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, s.rx_from_hub + WL::AT3_XF, s.rx_stop_h3, s.tx_stop_h3, s.ledger, s.xf, epoch, tag, 0, 0);
            s.go(uni_gemm_grid(2 * SC::kF2, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 1, true>,
                 lw.f.codes, lw.f.scales, s.xf, s.of, (2 * SC::kF2) / 32, H / 32, 0);
            s.go(TAKERS, 256, k_uni_take_half_m<H, kChunk>, s.rx_from_twin + WL::AT3_XF, s.rx_stop_t3, s.tx_stop_t3, s.ledger, s.xf, epoch, tag, 1, 0);
            s.go(uni_gemm_grid(2 * SC::kF2, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, H, 2, true>,
                 lw.f.codes, lw.f.scales, s.xf, s.of, (2 * SC::kF2) / 32, H / 32, 0);
            s.go(kChunk, 512, k_uni_swiglu<SC::kF2, kChunk>, s.of, s.xd, n_valid);
            s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF2, 0, false>,
                 lw.d_hub.codes, lw.d_hub.scales, s.xd, s.od_hub, HH / 32, SC::kF2 / 32, 0);
            s.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, s.od_hub, (const float*)(s.xd + HalfM<2 * SC::kF2, kChunk>::SCALE), s.tx_to_hub, tag, n_valid);
            s.go(uni_gemm_grid(HH, kChunk, 2, 16, 4), 128, k_uni_gemm_half<2, 16, 4, 2, kChunk, 2 * SC::kF2, 0, false>,
                 lw.d_twin.codes, lw.d_twin.scales, s.xd, s.od_twin, HH / 32, SC::kF2 / 32, 0);
            s.go(TAKERS, 256, k_uni_give_d_half<kChunk, 1, W>, s.od_twin, (const float*)(s.xd + HalfM<2 * SC::kF2, kChunk>::SCALE), s.tx_to_twin, tag, n_valid);
        }
        if (need_logits) {
            const u32 tag_h = epoch + u32(layers);
            s.go(TAKERS, 256, k_uni_take_half_m<H, B>, s.rx_from_hub + WireLayout<B>::AT3_XA, s.rx_stop_h3, s.tx_stop_h3, s.ledger, s.xa16_last, epoch, tag_h, 0, 0);
            s.go((SC::kH2 / 32 + 7) / 8, 256, k_uni_gemv_third_half0<SC::kH2, H>, s.head.codes, s.head.scales, s.xa16_last, s.oh);
            s.go(TAKERS, 256, k_uni_take_half_m<H, B>, s.rx_from_twin + WireLayout<B>::AT3_XA, s.rx_stop_t3, s.tx_stop_t3, s.ledger, s.xa16_last, epoch, tag_h, 1, 0);
            s.go((SC::kH2 / 32 + 7) / 8, 256, k_uni_gemv_third_half1<SC::kH2, H, true>, s.head.codes, s.head.scales, s.xa16_last, s.oh);
            s.go((s.head_rows + 1023) / 1024, 256, k_uni_logits_out_shard, s.oh, s.d_logits_shard, s.head_rows);
        }
    }

    template <class W>
    void run_pass_b16(u32 epoch, int committed_len, int active_rows, bool need_logits, int logits_mode, int want_k) {
        q_epoch_active_ = epoch;
        if (split_layout.profile == SplitProfile::Opt) {
            launch_ht_b16_side<W, SplitOptCfg>(hub, epoch, committed_len, active_rows, need_logits, logits_mode, want_k);
            launch_ht_b16_side<W, SplitOptCfg>(twin, epoch, committed_len, active_rows, need_logits, logits_mode, want_k);
            launch_third_b16<W, SplitOptCfg>(epoch, active_rows, need_logits, logits_mode, want_k);
        } else {
            launch_ht_b16_side<W, SplitCurCfg>(hub, epoch, committed_len, active_rows, need_logits, logits_mode, want_k);
            launch_ht_b16_side<W, SplitCurCfg>(twin, epoch, committed_len, active_rows, need_logits, logits_mode, want_k);
            launch_third_b16<W, SplitCurCfg>(epoch, active_rows, need_logits, logits_mode, want_k);
        }
    }

    void wait_streams(u32 epoch, u64 pass_idx, int committed_len, int active_rows, double from) {
        for (Side* s : {&hub, &twin, &third}) {
            s->mem.here();
            for (;;) {
                const hipError_t e = hipStreamQuery(s->run.stream);
                if (e == hipSuccess) break;
                if (e != hipErrorNotReady) check_hip(e, "hipStreamQuery");
                if (now_seconds() - from > 30.0) throw std::runtime_error("unified 3-card pass timed out after 30 s");
            }
        }
        std::string errs;
        for (Side* s : {&hub, &twin, &third}) {
            const volatile u32* note = s->h_ledger;
            if (note[0] == epoch) {
                if (!errs.empty()) errs += "; ";
                errs += std::string(s->name) + " reason=" + std::to_string(note[1]) +
                        " layer=" + std::to_string(note[2] - epoch) + " site=" + std::to_string(note[3]);
            }
            if (s->role < 2 && s->h_ready[LATE]) {
                if (!errs.empty()) errs += "; ";
                errs += std::string(s->name) + " late_half=1";
            }
        }
        if (!errs.empty()) {
            throw std::runtime_error("unified 3-card hand-off lost (" + errs + ") pass=" + std::to_string(pass_idx) +
                                     " committed=" + std::to_string(committed_len) + " rows=" + std::to_string(active_rows));
        }
    }

    void write_batch_inputs(const ForgeHipBatch& batch) {
        const double te0 = now_seconds();
        for (int r = 0; r < batch.active_rows; ++r) {
            float* dst = emb_scratch.data() + (size_t)r * H;
            embed.embed_row(batch.row_tokens[r], dst);
            std::memcpy(hub.h_emb + (size_t)r * HH, dst, (size_t)HH * sizeof(float));
            std::memcpy(twin.h_emb + (size_t)r * HH, dst + HH, (size_t)HH * sizeof(float));
        }
        if (batch.active_rows < last_emb_rows) {
            std::memset(hub.h_emb + (size_t)batch.active_rows * HH, 0, (size_t)(B - batch.active_rows) * HH * sizeof(float));
            std::memset(twin.h_emb + (size_t)batch.active_rows * HH, 0, (size_t)(B - batch.active_rows) * HH * sizeof(float));
        }
        last_emb_rows = batch.active_rows;
        int pos[B] = {}, wl[B] = {}, wg[B] = {};
        u32 anc[B] = {};
        for (int r = 0; r < B; ++r) {
            if (r < batch.active_rows) {
                pos[r] = batch.row_pos[r];
                anc[r] = batch.anc[r];
                wl[r] = batch.commit_direct ? batch.write_slots_local[r] : -1;
                wg[r] = batch.commit_direct ? batch.write_slots_global[r] : -1;
            } else {
                wl[r] = -1;
                wg[r] = -1;
            }
        }
        for (Side* s : {&hub, &twin}) {
            std::memcpy(s->h_meta, pos, sizeof(pos));
            std::memcpy(s->h_meta + 16, anc, sizeof(anc));
            std::memcpy(s->h_meta + 32, wl, sizeof(wl));
            std::memcpy(s->h_meta + 48, wg, sizeof(wg));
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        stats.embed_ms += (now_seconds() - te0) * 1000.0;
    }

    void collect_topk(int active_rows, int logits_mode, int max_k, ForgeHipTopKRow* out_topk) {
        const double tl0 = now_seconds();
        const int want_k = std::clamp(max_k, 1, 256);
        for (int r = 0; r < active_rows; ++r) {
            ForgeHipTopKRow& row = out_topk[r];
            if (logits_mode == 1) {
                int best_id = 0x7fffffff;
                float best_v = -3.4e38f;
                for (Side* s : {&hub, &twin, &third}) {
                    for (int ch = 0; ch < 4; ++ch) {
                        const int id = s->h_arg_ids[r * 4 + ch];
                        const float v = s->h_arg_vals[r * 4 + ch];
                        if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
                    }
                }
                row.count = 1; row.overflow = 0; row.ids[0] = best_id; row.logits[0] = best_v;
            } else {
                bool ovf = false;
                struct Pair { float v; int id; };
                Pair buf[3072];
                int n = 0;
                for (Side* s : {&hub, &twin, &third}) {
                    const int c = s->h_tk_cnt[r];
                    if (c > 1024) { ovf = true; break; }
                    const int* ids = s->h_tk_ids + r * 1024;
                    const float* vals = s->h_tk_vals + r * 1024;
                    for (int i = 0; i < c; ++i) buf[n++] = {vals[i], ids[i]};
                }
                if (ovf || n == 0) {
                    row.count = 0; row.overflow = 1; ++stats.topk_fallbacks; continue;
                }
                const int take = std::min(n, want_k);
                std::partial_sort(buf, buf + take, buf + n, [](const Pair& a, const Pair& b) {
                    return a.v > b.v || (a.v == b.v && a.id < b.id);
                });
                row.count = take; row.overflow = 0;
                for (int i = 0; i < take; ++i) { row.ids[i] = buf[i].id; row.logits[i] = buf[i].v; }
            }
        }
        stats.logits_ms += (now_seconds() - tl0) * 1000.0;
    }

    void read_logits_full(int rows_out, float* out_logits) {
        const size_t need = (size_t)rows_out * (size_t)HEAD_HUB;
        if (logits_tmp_.size() < need) logits_tmp_.resize(need);
        for (Side* s : {&hub, &twin, &third}) {
            s->mem.take(logits_tmp_.data(), s->d_logits_shard, (size_t)rows_out * (size_t)s->head_rows * sizeof(float));
            for (int r = 0; r < rows_out; ++r) {
                std::memcpy(out_logits + (size_t)r * V_ALL + s->head_offset,
                            logits_tmp_.data() + (size_t)r * (size_t)s->head_rows,
                            (size_t)s->head_rows * sizeof(float));
            }
        }
    }

    void read_taps_internal(const int32_t* rows, int32_t count, float* out_taps) {
        constexpr size_t kHalfFeat = (size_t)kNumTaps * (size_t)HH;
        constexpr size_t kFullFeat = (size_t)kNumTaps * (size_t)H;
        if (tap_half_h_.size() < kHalfFeat) tap_half_h_.resize(kHalfFeat);
        if (tap_half_t_.size() < kHalfFeat) tap_half_t_.resize(kHalfFeat);
        for (int32_t i = 0; i < count; ++i) {
            const int32_t r = rows[i];
            if (r < 0 || r >= B) throw std::out_of_range("tap row out of bounds");
            hub.mem.take(tap_half_h_.data(), hub.d_taps_half + (size_t)r * kHalfFeat, kHalfFeat * sizeof(float));
            twin.mem.take(tap_half_t_.data(), twin.d_taps_half + (size_t)r * kHalfFeat, kHalfFeat * sizeof(float));
            for (int t = 0; t < kNumTaps; ++t) {
                float* dst = out_taps + (size_t)i * kFullFeat + (size_t)t * H;
                std::memcpy(dst, tap_half_h_.data() + (size_t)t * HH, (size_t)HH * sizeof(float));
                std::memcpy(dst + HH, tap_half_t_.data() + (size_t)t * HH, (size_t)HH * sizeof(float));
            }
        }
    }

    void launch_gates(u32 key) {
        for (Side* s : {&hub, &twin, &third}) {
            s->run.status = hipSuccess;
            s->mem.here();
            if (s->role == 2) check_third_coop_wgs(1);
            s->go(1, 32, forge::pair::gate, s->flag, key);
        }
    }

    void flush_streams(const char* what) {
        for (Side* s : {&hub, &twin, &third}) {
            check_hip(s->run.status, what);
            s->mem.here();
            (void)hipStreamQuery(s->run.stream);
        }
    }

    void ring_gates(u32 key) {
        *hub.h_flag = key;
        *twin.h_flag = key;
        *third.h_flag = key;
#ifdef _WIN32
        _mm_sfence();
#endif
    }

    void queue_ahead(int committed_len, int active_rows, int need_logits, int commit_direct,
                     int num_global_layers, int num_global_pages, const uint32_t* const* pts, int max_k) {
        if (queued) return;
        if (active_rows < 1 || active_rows > B) throw std::invalid_argument("active_rows must be in [1, 16]");
        if (need_logits && !hub.head.codes) throw std::logic_error("lm_head not loaded");
        const double tl0 = now_seconds();
        update_page_tables(num_global_layers, num_global_pages, pts, true);
        reset_ready_counters();
        const u32 epoch = next_epoch();
        const u32 key = ++tries;
        const u64 pass_idx = pass_count++;
        const int logits_mode = !need_logits ? 0 : (max_k == 1 ? 1 : (max_k >= 2 && max_k <= 256 ? 2 : 0));
        const int want_k = std::clamp(max_k, 1, 256);
        launch_gates(key);
        if (fp16_wire) run_pass_b16<_Float16>(epoch, committed_len, active_rows, need_logits != 0, logits_mode, want_k);
        else run_pass_b16<float>(epoch, committed_len, active_rows, need_logits != 0, logits_mode, want_k);
        flush_streams("queue_ahead launch");
        queued = true; q_epoch = epoch; q_key = key; q_pass_idx = pass_idx;
        q_committed = committed_len; q_active_rows = active_rows; q_need_logits = need_logits;
        q_direct = commit_direct; q_logits_mode = logits_mode; q_max_k = max_k;
        ++stats.queue_aheads;
        stats.launch_ms += (now_seconds() - tl0) * 1000.0;
    }

    void fire_topk(const ForgeHipBatch& batch, ForgeHipTopKRow* out_topk, int max_k) {
        if (!queued || q_committed != batch.committed_len || q_active_rows != batch.active_rows ||
            q_need_logits != batch.need_logits || q_direct != batch.commit_direct || q_max_k != max_k) {
            throw std::logic_error("fire_topk called with mismatched queue_ahead batch");
        }
        queued = false;
        write_batch_inputs(batch);
        const double from = now_seconds();
        ring_gates(q_key);
        wait_streams(q_epoch, q_pass_idx, q_committed, q_active_rows, from);
        stats.gpu_wait_ms += (now_seconds() - from) * 1000.0;
        ++stats.forwards;
        if (batch.need_logits && out_topk) collect_topk(batch.active_rows, q_logits_mode, max_k, out_topk);
    }

    void forward_impl(const ForgeHipBatch& batch, float* out_logits, ForgeHipTopKRow* out_topk, int max_k, float* out_taps) {
        if (batch.active_rows < 1 || batch.active_rows > B) throw std::invalid_argument("active_rows must be in [1, 16]");
        if (batch.need_logits && !hub.head.codes) throw std::logic_error("lm_head not loaded");
        const int logits_mode = (!batch.need_logits || !out_topk) ? 0 : (max_k == 1 ? 1 : (max_k >= 2 && max_k <= 256 ? 2 : 0));
        const int want_k = std::clamp(max_k, 1, 256);
        const double tl0 = now_seconds();
        write_batch_inputs(batch);
        update_page_tables(batch.num_global_layers, batch.num_global_pages, batch.global_page_tables, true);
        reset_ready_counters();
        const u32 epoch = next_epoch();
        const u32 key = ++tries;
        const u64 pass_idx = pass_count++;
        launch_gates(key);
        if (fp16_wire) run_pass_b16<_Float16>(epoch, batch.committed_len, batch.active_rows, batch.need_logits != 0, logits_mode, want_k);
        else run_pass_b16<float>(epoch, batch.committed_len, batch.active_rows, batch.need_logits != 0, logits_mode, want_k);
        flush_streams("kernel launch");
        stats.launch_ms += (now_seconds() - tl0) * 1000.0;
        const double from = now_seconds();
        ring_gates(key);
        wait_streams(epoch, pass_idx, batch.committed_len, batch.active_rows, from);
        stats.gpu_wait_ms += (now_seconds() - from) * 1000.0;
        ++stats.forwards;
        if (batch.need_logits) {
            if (out_topk && logits_mode != 0) collect_topk(batch.active_rows, logits_mode, max_k, out_topk);
            else if (out_logits) {
                const double tlg = now_seconds();
                read_logits_full(batch.active_rows, out_logits);
                stats.logits_ms += (now_seconds() - tlg) * 1000.0;
            }
        }
        if (out_taps) {
            const double tt = now_seconds();
            int32_t seq_rows[B];
            for (int r = 0; r < batch.active_rows; ++r) seq_rows[r] = r;
            read_taps_internal(seq_rows, batch.active_rows, out_taps);
            stats.tap_ms += (now_seconds() - tt) * 1000.0;
        }
    }

    int prefill(const ForgeHipPrefillReq& req, float* out_last_logits, ForgeHipPrefillStats* out_stats) {
        if (queued) throw std::logic_error("cannot call prefill while queue_ahead pass is pending");
        if (!req.tokens || req.count <= 0) throw std::invalid_argument("invalid prefill token range");
        if (req.start_pos < 0 || req.start_pos + req.count > pool_pages * kPage) {
            throw std::out_of_range("prefill range exceeds pool_pages");
        }
        if (req.want_logits && !hub.head.codes) throw std::logic_error("lm_head not loaded");
        update_page_tables(req.num_global_layers, req.num_global_pages, req.global_page_tables, false);

        const double t0 = now_seconds();
        double emb_ms = 0.0, wait_ms = 0.0, logits_ms = 0.0;
        int done = 0;
        int chunks = 0;
        int yielded = 0;
        const int max_chunks = req.max_chunks > 0 ? req.max_chunks : (1 << 30);

        while (done < req.count) {
            if (chunks >= max_chunks || (req.cancel_flag && *req.cancel_flag != 0)) {
                yielded = 1;
                break;
            }
            const int rem = req.count - done;
            if (rem <= B) {
                int32_t pos_b[B] = {}, wl_b[B] = {}, wg_b[B] = {};
                u32 anc_b[B] = {};
                for (int r = 0; r < rem; ++r) {
                    const int p = req.start_pos + done + r;
                    pos_b[r] = p;
                    anc_b[r] = (u32)((1u << (r + 1)) - 1u);
                    wl_b[r] = p % ring;
                    const int lp = p / kPage;
                    const u32 phys = global_layers > 0 ? req.global_page_tables[0][lp] : 0u;
                    wg_b[r] = (int)(phys * (u32)kPage + (u32)(p % kPage));
                }
                ForgeHipBatch b{};
                b.committed_len = req.start_pos + done;
                b.active_rows = rem;
                b.need_logits = req.want_logits ? 1 : 0;
                b.commit_direct = 1;
                b.row_tokens = req.tokens + done;
                b.row_pos = pos_b;
                b.anc = anc_b;
                b.write_slots_local = wl_b;
                b.write_slots_global = wg_b;
                b.num_global_layers = req.num_global_layers;
                b.num_global_pages = req.num_global_pages;
                b.global_page_tables = req.global_page_tables;
                const size_t pf_need = req.want_logits ? (size_t)rem * (size_t)V_ALL : 1u;
                if (prefill_logits_tmp_.size() < pf_need) prefill_logits_tmp_.resize(pf_need);
                forward_impl(b, req.want_logits ? prefill_logits_tmp_.data() : nullptr, nullptr, 0, nullptr);
                if (req.want_logits && out_last_logits) {
                    std::memcpy(out_last_logits, prefill_logits_tmp_.data() + (size_t)(rem - 1) * (size_t)V_ALL, (size_t)V_ALL * sizeof(float));
                }
                done += rem;
                ++chunks;
                break;
            }

            const int n_valid = std::min(kChunk, rem);
            const bool is_last = (done + n_valid == req.count);
            const bool want_head = (req.want_logits != 0) && is_last;
            const double te0 = now_seconds();
            for (int r = 0; r < n_valid; ++r) {
                float* dst = emb_scratch.data() + (size_t)r * H;
                embed.embed_row(req.tokens[done + r], dst);
                std::memcpy(hub.h_emb128 + (size_t)r * HH, dst, (size_t)HH * sizeof(float));
                std::memcpy(twin.h_emb128 + (size_t)r * HH, dst + HH, (size_t)HH * sizeof(float));
            }
            if (n_valid < kChunk) {
                std::memset(hub.h_emb128 + (size_t)n_valid * HH, 0, (size_t)(kChunk - n_valid) * HH * sizeof(float));
                std::memset(twin.h_emb128 + (size_t)n_valid * HH, 0, (size_t)(kChunk - n_valid) * HH * sizeof(float));
            }
            for (int r = 0; r < kChunk; ++r) {
                const int p = req.start_pos + done + std::min(r, n_valid - 1);
                const int lp = p / kPage;
                const u32 phys = global_layers > 0 ? req.global_page_tables[0][lp] : 0u;
                for (Side* s : {&hub, &twin}) {
                    s->h_pos128[r] = p;
                    s->h_wl128[r] = r < n_valid ? (p % ring) : -1;
                    s->h_wg128[r] = r < n_valid ? (int)(phys * (u32)kPage + (u32)(p % kPage)) : -1;
                }
            }
#ifdef _WIN32
            _mm_sfence();
#endif
            emb_ms += (now_seconds() - te0) * 1000.0;
            reset_ready_counters();
            const u32 epoch = next_epoch();
            const u32 key = ++tries;
            const u64 pass_idx = pass_count++;
            q_epoch_active_ = epoch;
            launch_gates(key);
            const int chunk_pos = req.start_pos + done;
            if (fp16_wire) {
                if (split_layout.profile == SplitProfile::Opt) {
                    launch_ht_b128_side<_Float16, SplitOptCfg>(hub, epoch, chunk_pos, n_valid, want_head);
                    launch_ht_b128_side<_Float16, SplitOptCfg>(twin, epoch, chunk_pos, n_valid, want_head);
                    launch_third_b128<_Float16, SplitOptCfg>(epoch, n_valid, want_head);
                } else {
                    launch_ht_b128_side<_Float16, SplitCurCfg>(hub, epoch, chunk_pos, n_valid, want_head);
                    launch_ht_b128_side<_Float16, SplitCurCfg>(twin, epoch, chunk_pos, n_valid, want_head);
                    launch_third_b128<_Float16, SplitCurCfg>(epoch, n_valid, want_head);
                }
            } else {
                if (split_layout.profile == SplitProfile::Opt) {
                    launch_ht_b128_side<float, SplitOptCfg>(hub, epoch, chunk_pos, n_valid, want_head);
                    launch_ht_b128_side<float, SplitOptCfg>(twin, epoch, chunk_pos, n_valid, want_head);
                    launch_third_b128<float, SplitOptCfg>(epoch, n_valid, want_head);
                } else {
                    launch_ht_b128_side<float, SplitCurCfg>(hub, epoch, chunk_pos, n_valid, want_head);
                    launch_ht_b128_side<float, SplitCurCfg>(twin, epoch, chunk_pos, n_valid, want_head);
                    launch_third_b128<float, SplitCurCfg>(epoch, n_valid, want_head);
                }
            }
            flush_streams("prefill launch");
            const double tw0 = now_seconds();
            ring_gates(key);
            wait_streams(epoch, pass_idx, req.start_pos + done, n_valid, tw0);
            wait_ms += (now_seconds() - tw0) * 1000.0;
            if (want_head && out_last_logits) {
                const double tlg = now_seconds();
                read_logits_full(1, out_last_logits);
                logits_ms += (now_seconds() - tlg) * 1000.0;
            }
            done += n_valid;
            ++chunks;
        }

        const double total_ms = (now_seconds() - t0) * 1000.0;
        if (out_stats) {
            out_stats->tokens_done = done;
            out_stats->chunks_done = chunks;
            out_stats->yielded = yielded;
            out_stats->total_ms = total_ms;
            out_stats->tok_per_s = total_ms > 0.0 ? (done / (total_ms * 1e-3)) : 0.0;
            out_stats->embed_ms = emb_ms;
            out_stats->gpu_wait_ms = wait_ms;
            out_stats->logits_ms = logits_ms;
        }
        return yielded ? kPrefillYielded : 0;
    }

    void forward(const ForgeHipBatch& batch, float* out_logits, float* out_taps = nullptr) {
        forward_impl(batch, out_logits, nullptr, 0, out_taps);
    }

    void forward_topk(const ForgeHipBatch& batch, ForgeHipTopKRow* out_topk, int max_k, float* out_taps = nullptr) {
        forward_impl(batch, nullptr, out_topk, max_k, out_taps);
    }

    void push_taps(const int32_t* rows, int32_t count, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq) {
        if (count <= 0) return;
        if (count > B) throw std::invalid_argument("push_taps count exceeds B=16");
        const double tt0 = now_seconds();
        for (int i = 0; i < count; ++i) {
            const int r = rows[i];
            if (r < 0 || r >= B) throw std::out_of_range("tap row out of bounds");
            hub.h_meta[320 + i] = r;
            twin.h_meta[320 + i] = r;
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        constexpr int kHalfFeat4 = kNumTaps * HH / 4;
        constexpr int kFullFeat4 = kNumTaps * H / 4;
        hub.mem.here();
        if (cached_flag_host != dst_flag_dev) {
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, dst_flag_dev, 0) == hipSuccess && dp) cached_flag_dev = static_cast<uint32_t*>(dp);
            else cached_flag_dev = dst_flag_dev;
            cached_flag_host = dst_flag_dev;
        }
        twin.mem.here();
        twin.run.status = hipSuccess;
        twin.go((count * kHalfFeat4 + 255) / 256, 256, k_uni_tap_gather_half, twin.d_taps_half, twin.d_meta, count, d_tap_twin_on_twin);
        twin.go(1, 32, k_uni_tap_signal, d_tap_flag_on_twin, seq);
        check_hip(twin.run.status, "push_taps twin launch");
        (void)hipStreamQuery(twin.run.stream);
        hub.mem.here();
        hub.run.status = hipSuccess;
        hub.go(1, 32, k_uni_tap_wait, d_tap_flag_on_hub, seq);
        hub.go((count * kFullFeat4 + 255) / 256, 256, k_uni_tap_merge_push, hub.d_taps_half, d_tap_twin_on_hub, hub.d_meta, count, dst_ctx_feats);
        hub.go(1, 32, k_uni_tap_signal, cached_flag_dev, seq);
        check_hip(hub.run.status, "push_taps hub launch");
        (void)hipStreamQuery(hub.run.stream);
        ++stats.tap_pushes;
        stats.tap_ms += (now_seconds() - tt0) * 1000.0;
    }

    void read_taps(const int32_t* rows, int32_t count, float* out_taps) {
        if (count <= 0) return;
        if (!rows || !out_taps) throw std::invalid_argument("null args in read_taps");
        const double tt0 = now_seconds();
        read_taps_internal(rows, count, out_taps);
        stats.tap_ms += (now_seconds() - tt0) * 1000.0;
    }

    void embed_raw(int32_t token_id, float* out_hidden) const {
        if (!out_hidden) throw std::invalid_argument("null out_hidden in embed_raw");
        embed.embed_row_raw(token_id, out_hidden);
    }

    void commit(const ForgeHipCommit& c) {
        if (c.count <= 0) return;
        if (c.count > B) throw std::invalid_argument("commit count exceeds batch size B=16");
        if (c.num_global_layers != global_layers) throw std::invalid_argument("commit global layer mismatch");
        const double tc0 = now_seconds();
        for (Side* s : {&hub, &twin}) {
            std::memcpy(s->h_meta + 64, c.src_rows, (size_t)c.count * sizeof(int));
            std::memcpy(s->h_meta + 80, c.dst_slots_local, (size_t)c.count * sizeof(int));
            for (int g = 0; g < global_layers; ++g) {
                std::memcpy(s->h_meta + 96 + g * 16, c.dst_slots_global[g], (size_t)c.count * sizeof(int));
            }
        }
#ifdef _WIN32
        _mm_sfence();
#endif
        for (Side* s : {&hub, &twin}) {
            s->mem.here();
            s->run.status = hipSuccess;
            s->go(layers * c.count, 128, k_uni_commit_kv_i8,
                  s->d_ck_ptrs, s->d_cv_ptrs, s->d_cm_ptrs,
                  s->d_pk_ptrs, s->d_pv_ptrs, s->d_pm_ptrs,
                  s->d_layer_gidx, s->d_meta, layers, c.count);
            check_hip(s->run.status, "k_uni_commit_kv_i8 launch");
            (void)hipStreamQuery(s->run.stream);
        }
        ++stats.commits;
        stats.commit_ms += (now_seconds() - tc0) * 1000.0;
    }
};

#endif

}

#ifndef FORGE_LANES

namespace {
void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}
}

extern "C" FORGE_HIP_API int forge_hip_create(const ForgeHipConfig* cfg, void** out_handle, char* err_buf, size_t err_cap) {
    if (!cfg || !out_handle) { write_err(err_buf, err_cap, "null arguments to forge_hip_create"); return 1; }
    *out_handle = nullptr;
    try { *out_handle = new forge::unified3::rt::UnifiedEngine3(*cfg); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API void forge_hip_destroy(void* handle) {
    delete static_cast<forge::unified3::rt::UnifiedEngine3*>(handle);
}

extern "C" FORGE_HIP_API int forge_hip_forward(void* handle, const ForgeHipBatch* batch, float* out_logits, char* err_buf, size_t err_cap) {
    if (!handle || !batch) { write_err(err_buf, err_cap, "null arguments to forge_hip_forward"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->forward(*batch, out_logits, nullptr); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_forward_taps(void* handle, const ForgeHipBatch* batch, float* out_logits, float* out_taps, char* err_buf, size_t err_cap) {
    if (!handle || !batch) { write_err(err_buf, err_cap, "null arguments to forge_hip_forward_taps"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->forward(*batch, out_logits, out_taps); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_forward_topk(void* handle, const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk, int32_t max_k, float* out_taps, char* err_buf, size_t err_cap) {
    if (!handle || !batch) { write_err(err_buf, err_cap, "null arguments to forge_hip_forward_topk"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->forward_topk(*batch, out_topk, max_k, out_taps); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_queue_ahead(void* handle, int32_t committed_len, int32_t active_rows, int32_t need_logits, int32_t commit_direct, int32_t num_global_layers, int32_t num_global_pages, const uint32_t* const* global_page_tables, int32_t max_k, char* err_buf, size_t err_cap) {
    if (!handle) { write_err(err_buf, err_cap, "null handle in forge_hip_queue_ahead"); return 1; }
    try {
        static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->queue_ahead(
            committed_len, active_rows, need_logits, commit_direct, num_global_layers, num_global_pages, global_page_tables, max_k);
        return 0;
    } catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_fire_topk(void* handle, const ForgeHipBatch* batch, ForgeHipTopKRow* out_topk, int32_t max_k, char* err_buf, size_t err_cap) {
    if (!handle || !batch) { write_err(err_buf, err_cap, "null arguments in forge_hip_fire_topk"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->fire_topk(*batch, out_topk, max_k); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_push_taps(void* handle, const int32_t* rows, int32_t count, float* dst_ctx_feats, uint32_t* dst_flag_dev, uint32_t seq, char* err_buf, size_t err_cap) {
    if (!handle || (!rows && count > 0) || !dst_ctx_feats || !dst_flag_dev) { write_err(err_buf, err_cap, "null arguments in forge_hip_push_taps"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->push_taps(rows, count, dst_ctx_feats, dst_flag_dev, seq); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_get_streams(void* handle, void** out_hub_stream, void** out_twin_stream, int32_t* out_direct_p2p) {
    if (!handle) return 1;
    const auto* e = static_cast<const forge::unified3::rt::UnifiedEngine3*>(handle);
    if (out_hub_stream) *out_hub_stream = e->hub.run.stream;
    if (out_twin_stream) *out_twin_stream = e->twin.run.stream;
    if (out_direct_p2p) *out_direct_p2p = e->link_ht.direct() ? 1 : 0;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_stats(void* handle, ForgeHipStats* stats) {
    if (!handle || !stats) return 1;
    *stats = static_cast<const forge::unified3::rt::UnifiedEngine3*>(handle)->stats;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_read_taps(void* handle, const int32_t* rows, int32_t count, float* out_taps, char* err_buf, size_t err_cap) {
    if (!handle) { write_err(err_buf, err_cap, "null handle in forge_hip_read_taps"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->read_taps(rows, count, out_taps); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_embed_raw(void* handle, int32_t token_id, float* out_hidden, char* err_buf, size_t err_cap) {
    if (!handle || !out_hidden) { write_err(err_buf, err_cap, "null arguments to forge_hip_embed_raw"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->embed_raw(token_id, out_hidden); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_commit_kv(void* handle, const ForgeHipCommit* commit, char* err_buf, size_t err_cap) {
    if (!handle || !commit) { write_err(err_buf, err_cap, "null arguments to forge_hip_commit_kv"); return 1; }
    try { static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->commit(*commit); return 0; }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

extern "C" FORGE_HIP_API int forge_hip_info(void* handle, ForgeHipInfo* info) {
    if (!handle || !info) return 1;
    const auto* e = static_cast<const forge::unified3::rt::UnifiedEngine3*>(handle);
    info->layers = e->layers;
    info->vocab = forge::unified3::V_ALL;
    info->kv_heads = 2;
    info->head_dim = forge::unified3::HD;
    info->rows = forge::unified3::B;
    info->direct_p2p = e->link_ht.direct() ? 1 : 0;
    info->fp16_wire = e->fp16_wire ? 1 : 0;
    info->hub_kv_bytes = e->hub.mem.kv_bytes;
    info->twin_kv_bytes = e->twin.mem.kv_bytes;
    info->load_seconds = e->load_seconds;
    return 0;
}

extern "C" FORGE_HIP_API int forge_hip_prefill(void* handle, const ForgeHipPrefillReq* req, float* out_last_logits, ForgeHipPrefillStats* out_stats, char* err_buf, size_t err_cap) {
    if (!handle || !req) { write_err(err_buf, err_cap, "null arguments to forge_hip_prefill"); return 1; }
    try { return static_cast<forge::unified3::rt::UnifiedEngine3*>(handle)->prefill(*req, out_last_logits, out_stats); }
    catch (const std::exception& e) { write_err(err_buf, err_cap, e.what()); return 2; }
}

#endif
