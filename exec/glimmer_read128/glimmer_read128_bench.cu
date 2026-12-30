#include "../../forge_paths.hpp"
#include "hip_glimmer_read128.cuh"
#include "glimmer_read128_api.h"
#include "../../core/bus_select.hpp"
#include "../hip_glimmer_embed.hpp"

#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <immintrin.h>
#endif

namespace forge::read128::runtime {

constexpr int kPipeSlots = 6;
constexpr int kDefaultSplitsLocal = 2;
constexpr int kDefaultSplitsGlobal = 8;

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorName(e));
}

inline size_t mat_wbytes(size_t rows, size_t cols) { return rows * cols / 2u; }
inline size_t mat_sbytes(size_t rows, size_t cols) { return (rows * cols / 256u) * sizeof(SO); }

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
__attribute__((target("avx2,f16c")))
inline void convert_f32_to_f16_row(const float* src, unsigned short* dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = __builtin_bit_cast(unsigned short, (_Float16)src[i]);
}
#else
inline void convert_f32_to_f16_row(const float* src, unsigned short* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = __builtin_bit_cast(unsigned short, (_Float16)src[i]);
}
#endif

inline void pack_w12b_host(const float* src, u32* codes, unsigned short* scales, size_t n) {
    const size_t groups = n / 32u;
    for (size_t g = 0; g < groups; ++g) {
        const float* x = src + g * 32u;
        float am = 0.f;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[i]));
        const uint16_t sb = wire12b::group_scale_bf16(am, true);
        scales[g] = sb;
        const float sc = wire12b::bf16_to_f32(sb);
        const float inv = sc > 0.f ? (1.0f / sc) : 0.f;
        for (int p = 0; p < 4; ++p) {
            int32_t q[8];
            for (int k = 0; k < 8; ++k) q[k] = wire12b::quant_q12(x[p * 8 + k], inv);
            u32 w0, w1, w2;
            wire12b::join8(q, w0, w1, w2);
            u32* cd = codes + (g * 4u + (size_t)p) * 3u;
            cd[0] = w0;
            cd[1] = w1;
            cd[2] = w2;
        }
    }
}

struct DevMat {
    const uint4* codes = nullptr;
    const SO* scales = nullptr;
    int rows = 0;
    int cols = 0;
};

struct StageMem {
    int dev = -1;
    std::vector<void*> kept;
    size_t bytes = 0;

    void here() const { ck(hipSetDevice(dev), "hipSetDevice"); }
    template <class T> T* alloc(size_t n) {
        here();
        void* p = nullptr;
        const size_t nb = std::max<size_t>(n * sizeof(T), 64u);
        ck(hipMalloc(&p, nb), "hipMalloc");
        kept.push_back(p);
        bytes += nb;
        return static_cast<T*>(p);
    }
    void put(void* dst, const void* src, size_t nb) {
        here();
        ck(hipMemcpy(dst, src, nb, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    void release() {
        if (dev < 0) return;
        (void)hipSetDevice(dev);
        for (void* p : kept) (void)hipFree(p);
        kept.clear();
        bytes = 0;
    }
    ~StageMem() { release(); }
};

struct PackReader {
    static constexpr size_t kBuf = 32u << 20;
    int fd = -1;
    std::string path;
    std::vector<char> buf[2];
    size_t at = 0;
    size_t avail = 0;
    int cur = 1;
    std::future<size_t> fut;

    explicit PackReader(const std::string& p) : path(p), buf{std::vector<char>(kBuf), std::vector<char>(kBuf)} {
        if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) {
            throw std::runtime_error("missing pack: " + path);
        }
    }
    PackReader(const PackReader&) = delete;
    ~PackReader() {
        drain_future();
        if (fd >= 0) _close(fd);
    }
    void drain_future() {
        if (fut.valid()) {
            try { (void)fut.get(); } catch (...) {}
        }
    }
    void seek_to(int64_t off) {
        drain_future();
        at = 0;
        avail = 0;
        cur = 1;
        if (_lseeki64(fd, off, SEEK_SET) < 0) throw std::runtime_error("seek failed: " + path);
        launch(0);
    }
    void launch(int idx) {
        fut = std::async(std::launch::async, [this, idx] {
            size_t got = 0;
            while (got < kBuf) {
                const int r = _read(fd, buf[idx].data() + got, static_cast<unsigned>(kBuf - got));
                if (r < 0) throw std::runtime_error("read failed: " + path);
                if (r == 0) break;
                got += size_t(r);
            }
            return got;
        });
    }
    bool refill() {
        if (avail) return true;
        if (!fut.valid()) return false;
        avail = fut.get();
        cur ^= 1;
        at = 0;
        if (avail) launch(cur ^ 1);
        return avail > 0;
    }
    void skip_bytes(uint64_t nb) {
        uint64_t left = nb;
        while (left > 0) {
            if (avail > 0) {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(avail, left));
                at += take;
                avail -= take;
                left -= take;
            } else {
                if (!refill()) throw std::runtime_error("truncated pack skip: " + path);
            }
        }
    }
    template <class T> T* load(StageMem& m, size_t n) {
        T* dst = m.alloc<T>(n);
        size_t done = 0;
        const size_t total = n * sizeof(T);
        while (done < total) {
            if (!refill()) throw std::runtime_error("truncated pack: " + path);
            const size_t part = std::min(avail, total - done);
            m.put(reinterpret_cast<char*>(dst) + done, buf[cur].data() + at, part);
            done += part;
            at += part;
            avail -= part;
        }
        return dst;
    }
    DevMat load_mat(StageMem& m, int rows, int cols) {
        const uint4* w = load<uint4>(m, (size_t)rows * (size_t)cols / 32u);
        const SO* s = load<SO>(m, (size_t)rows * (size_t)cols / 256u);
        return {w, s, rows, cols};
    }
};

inline uint64_t hub_layer_bytes() {
    return mat_wbytes(kAHalf, kH) + mat_sbytes(kAHalf, kH)
         + mat_wbytes(kH, kOIn) + mat_sbytes(kH, kOIn)
         + mat_wbytes(2 * kFHub, kH) + mat_sbytes(2 * kFHub, kH)
         + mat_wbytes(kH, kFHub) + mat_sbytes(kH, kFHub)
         + 4u * (uint64_t)kH * sizeof(float);
}

inline uint64_t twin_layer_bytes() {
    return mat_wbytes(kAHalf, kH) + mat_sbytes(kAHalf, kH)
         + mat_wbytes(2 * kFTwin, kH) + mat_sbytes(2 * kFTwin, kH)
         + mat_wbytes(kH, kFTwin) + mat_sbytes(kH, kFTwin);
}

struct StageLayer {
    DevMat a0, a1, o, f0, d0, f1, d1;
    const float* pre = nullptr;
    const float* post_attn = nullptr;
    const float* ffn = nullptr;
    const float* post_ffn = nullptr;
    u32* K[2]{nullptr, nullptr};
    u32* V[2]{nullptr, nullptr};
    float* meta[2]{nullptr, nullptr};
    bool local = true;
};

struct Stage {
    StageMem mem;
    hipStream_t st = nullptr;
    int bus = 0;
    int dev = -1;
    int l0 = 0;
    int l1 = 0;
    bool is_gfx1032 = false;
    int coop_limit = 1;
    std::vector<StageLayer> layers;
    const float* last_norm = nullptr;
    DevMat head0, head1;
    u32 *xa = nullptr, *xf = nullptr, *xo = nullptr, *xd0 = nullptr, *xd1 = nullptr;
    float *res = nullptr, *raw0 = nullptr, *raw1 = nullptr, *oo = nullptr;
    float *of0 = nullptr, *of1 = nullptr, *od0 = nullptr, *od1 = nullptr;
    float *part0 = nullptr, *part1 = nullptr;
    float2 *zr0 = nullptr, *zr1 = nullptr;
    u32 *q0 = nullptr, *q1 = nullptr;
    float *qf0 = nullptr, *qf1 = nullptr;
    u64* inc = nullptr;
    u32* d_pos = nullptr;
    u32* d_pt = nullptr;
    u32* d_err = nullptr;
    float* d_logits = nullptr;
    float* d_oh = nullptr;
    u32* d_stamps = nullptr;
    u32* h_flags_dev = nullptr;
    u32* h_err_dev = nullptr;
    float* h_slots_f32_dev = nullptr;
    unsigned short* h_slots_f16_dev = nullptr;
    u32* h_slots_w12_codes_dev = nullptr;
    unsigned short* h_slots_w12_scales_dev = nullptr;
    u32* h_pos_dev = nullptr;

    ~Stage() {
        if (st && dev >= 0) {
            (void)hipSetDevice(dev);
            (void)hipStreamDestroy(st);
        }
    }
};

struct Read128Engine {
    Stage stages[kMaxStages];
    int stage_count = 3;
    int ctx = 65536;
    int window = kWin;
    int ring = kRingDefault;
    int pool_pages = 1040;
    int splits_local = kDefaultSplitsLocal;
    int splits_global = kDefaultSplitsGlobal;
    int wire_mode = 1;
    int gemm_mode = 3;
    int flash_mode = 6;
    int runtime_mode = 1;
    bool load_head = true;
    double load_seconds = 0.0;
    forge::hip_bridge::EmbedTable embed;
    u32* h_flags = nullptr;
    float* h_slots_f32 = nullptr;
    unsigned short* h_slots_f16 = nullptr;
    u32* h_slots_w12_codes = nullptr;
    unsigned short* h_slots_w12_scales = nullptr;
    u32* h_pos = nullptr;
    u32* h_err = nullptr;
    float* h_last_logits = nullptr;

    explicit Read128Engine(const ForgeRead128Config& cfg) {
        if (!cfg.hub_pack || !cfg.twin_pack || !cfg.model_dir) {
            throw std::invalid_argument("hub_pack, twin_pack, and model_dir are required");
        }
        stage_count = cfg.stage_count > 0 ? cfg.stage_count : 3;
        if (stage_count < 1 || stage_count > kMaxStages) throw std::invalid_argument("stage_count must be in [1, 3]");
        ctx = cfg.ctx > 0 ? cfg.ctx : 65536;
        window = cfg.window > 0 ? cfg.window : kWin;
        ring = cfg.ring > 0 ? cfg.ring : kRingDefault;
        if (ring < window + kChunk || (ring % kPage) != 0) throw std::invalid_argument("ring must be multiple of 64 and >= window + 128");
        pool_pages = (ctx + kPage - 1) / kPage + 16;
        wire_mode = cfg.fp16_interstage == 2 ? 2 : (cfg.fp16_interstage != 0 ? 1 : 0);
        if (const char* ew = std::getenv("FORGE_READ128_WIRE")) {
            const int v = std::atoi(ew);
            if (v >= 0 && v <= 2) wire_mode = v;
        }
        if (const char* eg = std::getenv("FORGE_READ128_GEMM")) {
            const int v = std::atoi(eg);
            if (v >= 0 && v <= 3) gemm_mode = v;
        }
        if (const char* ef = std::getenv("FORGE_READ128_FLASH")) {
            const int v = std::atoi(ef);
            if (v >= 0 && v <= 7) flash_mode = v;
        }
        if (const char* er = std::getenv("FORGE_READ128_RUNTIME")) {
            const int v = std::atoi(er);
            if (v >= 0 && v <= 1) runtime_mode = v;
        }
        if (const char* eb = std::getenv("FORGE_READ128_GLOBAL_BM16")) {
            if (std::atoi(eb) != 0) flash_mode = 2;
        }
        splits_local = cfg.attn_splits_local > 0 ? cfg.attn_splits_local : kDefaultSplitsLocal;
        splits_global = cfg.attn_splits_global > 0 ? cfg.attn_splits_global : kDefaultSplitsGlobal;
        load_head = cfg.load_head != 0;

        int sum_l = 0;
        for (int i = 0; i < stage_count; ++i) {
            if (cfg.stage_layers[i] <= 0) throw std::invalid_argument("stage_layers must be positive");
            stages[i].l0 = sum_l;
            sum_l += cfg.stage_layers[i];
            stages[i].l1 = sum_l;
            stages[i].bus = cfg.buses[i];
        }
        if (sum_l != kLayers) throw std::invalid_argument("stage_layers must sum to 52");

        const double t0 = now_s();
        forge::bus::Card cards[kMaxStages];
        if (stage_count == 1) forge::bus::select({cfg.buses[0]}, cards);
        else if (stage_count == 2) forge::bus::select({cfg.buses[0], cfg.buses[1]}, cards);
        else forge::bus::select({cfg.buses[0], cfg.buses[1], cfg.buses[2]}, cards);

        embed.load(cfg.model_dir);

        for (int i = 0; i < stage_count; ++i) {
            Stage& s = stages[i];
            s.dev = cards[i].dev;
            s.mem.dev = s.dev;
            s.is_gfx1032 = std::strncmp(cards[i].arch, "gfx1032", 7) == 0;
            s.coop_limit = coop_wg_limit(s.is_gfx1032, s.is_gfx1032 ? 32 : 40);
            s.mem.here();
            int lo_prio = 0, hi_prio = 0;
            if (runtime_mode != 0 && hipDeviceGetStreamPriorityRange(&lo_prio, &hi_prio) == hipSuccess) {
                ck(hipStreamCreateWithPriority(&s.st, hipStreamNonBlocking, hi_prio), "hipStreamCreateWithPriority");
            } else {
                ck(hipStreamCreateWithFlags(&s.st, hipStreamNonBlocking), "hipStreamCreateWithFlags");
            }
        }

        const size_t slot_elems = (size_t)kChunk * (size_t)kH;
        const size_t total_slots = (size_t)stage_count * (size_t)kPipeSlots * slot_elems;
        ck(hipSetDevice(stages[0].dev), "hipSetDevice host");
        ck(hipHostMalloc((void**)&h_flags, 64u * sizeof(u32), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc flags");
        ck(hipHostMalloc((void**)&h_pos, (size_t)kPipeSlots * (size_t)kChunk * sizeof(u32), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc pos");
        ck(hipHostMalloc((void**)&h_err, 64u * sizeof(u32), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc err");
        if (wire_mode == 2) {
            const size_t code_words = wire12b::code_words_for(total_slots);
            const size_t scale_elems = wire12b::scale_elems_for(total_slots);
            ck(hipHostMalloc((void**)&h_slots_w12_codes, code_words * sizeof(u32), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc w12 codes");
            ck(hipHostMalloc((void**)&h_slots_w12_scales, scale_elems * sizeof(unsigned short), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc w12 scales");
            std::memset(h_slots_w12_codes, 0, code_words * sizeof(u32));
            std::memset(h_slots_w12_scales, 0, scale_elems * sizeof(unsigned short));
        } else if (wire_mode == 1) {
            ck(hipHostMalloc((void**)&h_slots_f16, total_slots * sizeof(unsigned short), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc slots f16");
            std::memset(h_slots_f16, 0, total_slots * sizeof(unsigned short));
        } else {
            ck(hipHostMalloc((void**)&h_slots_f32, total_slots * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc slots f32");
            std::memset(h_slots_f32, 0, total_slots * sizeof(float));
        }
        ck(hipHostMalloc((void**)&h_last_logits, (size_t)kVocab * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "hipHostMalloc logits");
        std::memset(h_flags, 0, 64u * sizeof(u32));
        std::memset(h_err, 0, 64u * sizeof(u32));

        std::vector<std::thread> th;
        std::atomic<bool> failed{false};
        std::string first_err;
        for (int i = 0; i < stage_count; ++i) {
            th.emplace_back([&, i] {
                try {
                    load_stage(i, cfg.hub_pack, cfg.twin_pack);
                } catch (const std::exception& e) {
                    if (!failed.exchange(true)) first_err = e.what();
                }
            });
        }
        for (auto& t : th) t.join();
        if (failed.load()) throw std::runtime_error(first_err);
        load_seconds = now_s() - t0;
    }

    ~Read128Engine() {
        for (int i = 0; i < stage_count; ++i) {
            if (stages[i].st && stages[i].dev >= 0) {
                (void)hipSetDevice(stages[i].dev);
                (void)hipStreamSynchronize(stages[i].st);
            }
        }
        if (h_flags) (void)hipHostFree(h_flags);
        if (h_pos) (void)hipHostFree(h_pos);
        if (h_err) (void)hipHostFree(h_err);
        if (h_slots_f16) (void)hipHostFree(h_slots_f16);
        if (h_slots_f32) (void)hipHostFree(h_slots_f32);
        if (h_slots_w12_codes) (void)hipHostFree(h_slots_w12_codes);
        if (h_slots_w12_scales) (void)hipHostFree(h_slots_w12_scales);
        if (h_last_logits) (void)hipHostFree(h_last_logits);
    }

    void load_stage(int si, const std::string& hub_path, const std::string& twin_path) {
        Stage& s = stages[si];
        StageMem& m = s.mem;
        m.here();
        PackReader hub_in(hub_path);
        PackReader twin_in(twin_path);
        hub_in.seek_to((int64_t)((uint64_t)s.l0 * hub_layer_bytes()));
        twin_in.seek_to((int64_t)((uint64_t)s.l0 * twin_layer_bytes()));

        using S16 = AttnShape<kQHHalf, kKVHHalf, kHD, 8, Keys::I8, Feed::Scalar>;
        const int n_layers = s.l1 - s.l0;
        s.layers.resize((size_t)n_layers);
        for (int li = 0; li < n_layers; ++li) {
            const int l = s.l0 + li;
            StageLayer& lw = s.layers[(size_t)li];
            lw.local = (l % 4) != 3;
            lw.a0 = hub_in.load_mat(m, kAHalf, kH);
            lw.o = hub_in.load_mat(m, kH, kOIn);
            lw.f0 = hub_in.load_mat(m, 2 * kFHub, kH);
            lw.d0 = hub_in.load_mat(m, kH, kFHub);
            lw.pre = hub_in.load<float>(m, kH);
            lw.post_attn = hub_in.load<float>(m, kH);
            lw.ffn = hub_in.load<float>(m, kH);
            lw.post_ffn = hub_in.load<float>(m, kH);

            lw.a1 = twin_in.load_mat(m, kAHalf, kH);
            lw.f1 = twin_in.load_mat(m, 2 * kFTwin, kH);
            lw.d1 = twin_in.load_mat(m, kH, kFTwin);

            const int pages = lw.local ? (ring / kPage) : pool_pages;
            for (int hd = 0; hd < 2; ++hd) {
                lw.K[hd] = m.alloc<u32>(S16::key_words(pages));
                lw.V[hd] = m.alloc<u32>(S16::value_words(pages));
                lw.meta[hd] = m.alloc<float>(S16::meta_words(pages));
            }
        }
        if (s.l1 == kLayers && load_head) {
            hub_in.skip_bytes((uint64_t)(kLayers - s.l1) * hub_layer_bytes());
            s.last_norm = hub_in.load<float>(m, kH);
            s.head0 = hub_in.load_mat(m, kHeadHub, kH);
            twin_in.skip_bytes((uint64_t)(kLayers - s.l1) * twin_layer_bytes());
            s.head1 = twin_in.load_mat(m, kHeadTwin, kH);
            s.d_oh = m.alloc<float>((size_t)kChunk * (size_t)kHeadHub);
            s.d_logits = m.alloc<float>((size_t)kVocab);
        }

        s.xa = m.alloc<u32>(quant_i4_words<kH, kChunk>);
        s.xf = m.alloc<u32>(quant_i4_words<kH, kChunk>);
        s.xo = m.alloc<u32>(quant_i4_words<kOIn, kChunk>);
        s.xd0 = m.alloc<u32>(quant_i4_words<kFHub, kChunk>);
        s.xd1 = m.alloc<u32>(quant_i4_words<kFTwin, kChunk>);
        s.res = m.alloc<float>((size_t)kChunk * (size_t)kH);
        s.raw0 = m.alloc<float>((size_t)kChunk * (size_t)kAHalf);
        s.raw1 = m.alloc<float>((size_t)kChunk * (size_t)kAHalf);
        s.oo = m.alloc<float>((size_t)kChunk * (size_t)kH);
        s.of0 = m.alloc<float>((size_t)kChunk * (size_t)(2 * kFHub));
        s.of1 = m.alloc<float>((size_t)kChunk * (size_t)(2 * kFTwin));
        s.od0 = m.alloc<float>((size_t)kChunk * (size_t)kH);
        s.od1 = m.alloc<float>((size_t)kChunk * (size_t)kH);
        const int max_sp = std::max(splits_local, splits_global);
        s.part0 = m.alloc<float>((size_t)max_sp * (size_t)kChunk * (size_t)kQHHalf * (size_t)kHD);
        s.part1 = m.alloc<float>((size_t)max_sp * (size_t)kChunk * (size_t)kQHHalf * (size_t)kHD);
        s.zr0 = m.alloc<float2>((size_t)max_sp * (size_t)kChunk * (size_t)kQHHalf);
        s.zr1 = m.alloc<float2>((size_t)max_sp * (size_t)kChunk * (size_t)kQHHalf);
        s.q0 = m.alloc<u32>((size_t)kChunk * (size_t)kQHHalf * 32u);
        s.q1 = m.alloc<u32>((size_t)kChunk * (size_t)kQHHalf * 32u);
        s.qf0 = m.alloc<float>((size_t)kChunk * (size_t)kQHHalf);
        s.qf1 = m.alloc<float>((size_t)kChunk * (size_t)kQHHalf);
        u64 inc_h[kHD / 2];
        rope_table(inc_h, kHD, 500000.0);
        s.inc = m.alloc<u64>(kHD / 2);
        m.put(s.inc, inc_h, sizeof(inc_h));
        s.d_pos = m.alloc<u32>((size_t)kChunk);
        std::vector<u32> pt_h((size_t)pool_pages);
        std::iota(pt_h.begin(), pt_h.end(), 0u);
        s.d_pt = m.alloc<u32>((size_t)pool_pages);
        m.put(s.d_pt, pt_h.data(), pt_h.size() * sizeof(u32));
        s.d_err = m.alloc<u32>(16u);
        ck(hipMemset(s.d_err, 0, 16u * sizeof(u32)), "d_err zero");
        s.d_stamps = m.alloc<u32>((size_t)kPipeSlots * 8u);

        void* dp = nullptr;
        ck(hipHostGetDevicePointer(&dp, h_flags, 0), "hipHostGetDevicePointer flags");
        s.h_flags_dev = static_cast<u32*>(dp);
        ck(hipHostGetDevicePointer(&dp, h_err, 0), "hipHostGetDevicePointer err");
        s.h_err_dev = static_cast<u32*>(dp);
        ck(hipHostGetDevicePointer(&dp, h_pos, 0), "hipHostGetDevicePointer pos");
        s.h_pos_dev = static_cast<u32*>(dp);
        if (wire_mode == 2) {
            ck(hipHostGetDevicePointer(&dp, h_slots_w12_codes, 0), "hipHostGetDevicePointer w12 codes");
            s.h_slots_w12_codes_dev = static_cast<u32*>(dp);
            ck(hipHostGetDevicePointer(&dp, h_slots_w12_scales, 0), "hipHostGetDevicePointer w12 scales");
            s.h_slots_w12_scales_dev = static_cast<unsigned short*>(dp);
        } else if (wire_mode == 1) {
            ck(hipHostGetDevicePointer(&dp, h_slots_f16, 0), "hipHostGetDevicePointer f16");
            s.h_slots_f16_dev = static_cast<unsigned short*>(dp);
        } else {
            ck(hipHostGetDevicePointer(&dp, h_slots_f32, 0), "hipHostGetDevicePointer f32");
            s.h_slots_f32_dev = static_cast<float*>(dp);
        }
        ck(hipDeviceSynchronize(), "hipDeviceSynchronize stage load");
    }

    void queue_chunk(int si, int ci, int n_valid, bool want_logits) {
        Stage& s = stages[si];
        s.mem.here();
        hipStream_t st = s.st;
        const int slot = ci % kPipeSlots;
        const size_t slot_elems = (size_t)kChunk * (size_t)kH;
        const size_t valid_elems = (size_t)n_valid * (size_t)kH;
        const size_t in_off = ((size_t)si * (size_t)kPipeSlots + (size_t)slot) * slot_elems;
        const int wait_wg = coop_wg_limit(s.is_gfx1032, 1);
        const u32* const pos_slot_dev = s.h_pos_dev + (size_t)slot * (size_t)kChunk;

        if (runtime_mode == 0) {
            k_read128_stage_wait<<<wait_wg, 32, 0, st>>>(s.h_flags_dev + si, (u32)(ci + 1), s.h_err_dev + si, 15000u);
            k_read128_stamp<<<1, 32, 0, st>>>(s.d_stamps + (size_t)slot * 4u);
            ck(hipMemcpyAsync(s.d_pos, h_pos + (size_t)slot * (size_t)kChunk, (size_t)kChunk * sizeof(u32), hipMemcpyHostToDevice, st), "pos copy");
            if (wire_mode == 2) {
                const size_t c_off = wire12b::code_words_for(in_off);
                const size_t s_off = wire12b::scale_elems_for(in_off);
                const int blocks = std::max(1, ((int)valid_elems / 8 + 255) / 256);
                k_read128_unpack_w12b_pos<<<blocks, 256, 0, st>>>(s.h_slots_w12_codes_dev + c_off, s.h_slots_w12_scales_dev + s_off, s.res, nullptr, nullptr, (int)valid_elems, 0);
            } else if (wire_mode == 1) {
                k_read128_unpack_f16<<<((int)slot_elems / 8 + 255) / 256, 256, 0, st>>>(s.h_slots_f16_dev + in_off, s.res, (int)slot_elems);
            } else {
                ck(hipMemcpyAsync(s.res, h_slots_f32 + in_off, slot_elems * sizeof(float), hipMemcpyHostToDevice, st), "res copy in");
            }
        } else {
            k_read128_stage_wait_stamp<<<wait_wg, 32, 0, st>>>(s.h_flags_dev + si, (u32)(ci + 1), s.h_err_dev + si, 15000u, s.d_stamps + (size_t)slot * 4u);
            if (wire_mode == 2) {
                const size_t c_off = wire12b::code_words_for(in_off);
                const size_t s_off = wire12b::scale_elems_for(in_off);
                const int blocks = std::max(1, ((int)valid_elems / 8 + 255) / 256);
                k_read128_unpack_w12b_pos<<<blocks, 256, 0, st>>>(s.h_slots_w12_codes_dev + c_off, s.h_slots_w12_scales_dev + s_off, s.res, pos_slot_dev, s.d_pos, (int)valid_elems, kChunk);
            } else if (wire_mode == 1) {
                const int blocks = std::max(1, ((int)valid_elems / 8 + 255) / 256);
                k_read128_unpack_f16_pos<<<blocks, 256, 0, st>>>(s.h_slots_f16_dev + in_off, s.res, pos_slot_dev, s.d_pos, (int)valid_elems, kChunk);
            } else {
                const int blocks = std::max(1, ((int)valid_elems / 4 + 255) / 256);
                k_read128_unpack_f32_pos<<<blocks, 256, 0, st>>>(s.h_slots_f32_dev + in_off, s.res, pos_slot_dev, s.d_pos, (int)valid_elems, kChunk);
            }
        }

        const bool use_i4 = gemm_mode >= 2;
        if (use_i4) {
            k_read128_norm_quant<kH, kChunk, 8, 0, true, true><<<kChunk, 256, 0, st>>>(s.res, s.oo, x_scale_ptr<kH, kChunk>(s.xa), s.od1, x_scale_ptr<kFTwin, kChunk>(s.xd1), s.layers[0].pre, s.layers[0].pre, s.xa, n_valid, 1e-8f, 1e-5f);
        } else {
            k_read128_norm_quant<kH, kChunk, 8, 0, true, false><<<kChunk, 256, 0, st>>>(s.res, s.oo, x_scale_ptr<kH, kChunk>(s.xa), s.od1, x_scale_ptr<kFTwin, kChunk>(s.xd1), s.layers[0].pre, s.layers[0].pre, s.xa, n_valid, 1e-8f, 1e-5f);
        }
        const int n_layers = s.l1 - s.l0;
        const int prep_grid = (n_valid * 18 + 7) / 8;
        const auto run_gemm = [&](const DevMat& m, const u32* x, const float* gs, float* out) {
            if (gemm_mode == 0) {
                k_read128_gemm_base<2, 16, 4, 2, kChunk><<<read128_gemm_grid(m.rows, kChunk, 1, 2, 16, 4), 128, 0, st>>>(m.codes, m.scales, x, gs, out, m.rows / 32, m.cols / 32, 1);
            } else if (gemm_mode == 1) {
                k_read128_gemm<2, 16, 8, 4, kChunk><<<read128_gemm_grid(m.rows, kChunk, 1, 2, 16, 8), 256, 0, st>>>(m.codes, m.scales, x, gs, out, m.rows / 32, m.cols / 32, 1);
            } else {
                k_gemm_i4_u4<kChunk><<<gemm_i4_grid(m.rows, kChunk, 1), kGemmI4Threads, 0, st>>>(m.codes, m.scales, x, out, m.rows / 32, m.cols / 32, 1);
            }
        };
        for (int li = 0; li < n_layers; ++li) {
            const StageLayer& lw = s.layers[(size_t)li];
            const int sp = lw.local ? splits_local : splits_global;
            if (gemm_mode == 0) {
                run_gemm(lw.a0, s.xa, x_sums_ptr<kH, kChunk>(s.xa), s.raw0);
                run_gemm(lw.a1, s.xa, x_sums_ptr<kH, kChunk>(s.xa), s.raw1);
            } else if (gemm_mode == 1) {
                k_read128_gemm_pair<2, 16, 8, 4, kChunk><<<dim3(read128_gemm_grid(kAHalf, kChunk, 1, 2, 16, 8), 2), 256, 0, st>>>(
                    lw.a0.codes, lw.a0.scales, s.raw0, lw.a1.codes, lw.a1.scales, s.raw1, s.xa, x_sums_ptr<kH, kChunk>(s.xa), kAHalf / 32, kH / 32, 1);
            } else {
                k_gemm_i4_u4_pair<kChunk><<<dim3(gemm_i4_grid(kAHalf, kChunk, 1), 2), kGemmI4Threads, 0, st>>>(
                    lw.a0.codes, lw.a0.scales, s.raw0, lw.a1.codes, lw.a1.scales, s.raw1, s.xa, kAHalf / 32, kH / 32, 1);
            }
            if (lw.local) {
                k_read128_attn_prep_pair<kChunk, true><<<dim3(prep_grid, 2), 256, 0, st>>>(
                    s.raw0, s.q0, lw.K[0], lw.V[0], s.qf0, lw.meta[0],
                    s.raw1, s.q1, lw.K[1], lw.V[1], s.qf1, lw.meta[1],
                    x_scale_ptr<kH, kChunk>(s.xa), s.inc, s.d_pos, s.d_pt, n_valid, ring, pool_pages);
                if (flash_mode == 0) {
                    k_read128_flash_i8<kChunk, 8, 8, true><<<dim3(32, sp), 256, 0, st>>>(lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.d_pt, s.d_pos, s.part0, s.zr0, n_valid, ring, window, pool_pages, sp);
                    k_read128_flash_i8<kChunk, 8, 8, true><<<dim3(32, sp), 256, 0, st>>>(lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.d_pt, s.d_pos, s.part1, s.zr1, n_valid, ring, window, pool_pages, sp);
                } else if (flash_mode >= 3) {
                    k_read128_flash_i8_pipe_pair<kChunk, true><<<dim3(16, sp, 2), 512, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                } else {
                    k_read128_flash_i8_pair<kChunk, 8, 16, true><<<dim3(16, sp, 2), 512, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                }
            } else {
                k_read128_attn_prep_pair<kChunk, false><<<dim3(prep_grid, 2), 256, 0, st>>>(
                    s.raw0, s.q0, lw.K[0], lw.V[0], s.qf0, lw.meta[0],
                    s.raw1, s.q1, lw.K[1], lw.V[1], s.qf1, lw.meta[1],
                    x_scale_ptr<kH, kChunk>(s.xa), s.inc, s.d_pos, s.d_pt, n_valid, ring, pool_pages);
                if (flash_mode == 0) {
                    k_read128_flash_i8<kChunk, 8, 8, false><<<dim3(32, sp), 256, 0, st>>>(lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.d_pt, s.d_pos, s.part0, s.zr0, n_valid, ring, window, pool_pages, sp);
                    k_read128_flash_i8<kChunk, 8, 8, false><<<dim3(32, sp), 256, 0, st>>>(lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.d_pt, s.d_pos, s.part1, s.zr1, n_valid, ring, window, pool_pages, sp);
                } else if (flash_mode == 2) {
                    k_read128_flash_i8_pair<kChunk, 16, 16, false><<<dim3(8, sp, 2), 512, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                } else if (flash_mode == 3) {
                    k_read128_flash_i8_pipe_pair<kChunk, false><<<dim3(16, sp, 2), 512, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                } else if (flash_mode == 4) {
                    k_read128_flash_i8_pipe_wide_pair<kChunk, 16><<<dim3(8, sp, 2), 1024, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                } else if (flash_mode == 5) {
                    k_read128_flash_i8_pipe_wide_pair<kChunk, 32><<<dim3(4, sp, 2), 1024, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                } else if (flash_mode == 6) {
                    k_read128_flash_i8_pipe_pair<kChunk, false, 4><<<dim3(16, sp, 2), 512, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                } else if (flash_mode == 7) {
                    k_read128_flash_i8_pipe_bm16_512_pair<kChunk><<<dim3(8, sp, 2), 512, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                } else {
                    k_read128_flash_i8_pair<kChunk, 8, 16, false><<<dim3(16, sp, 2), 512, 0, st>>>(
                        lw.K[0], lw.V[0], s.q0, lw.meta[0], s.qf0, s.part0, s.zr0,
                        lw.K[1], lw.V[1], s.q1, lw.meta[1], s.qf1, s.part1, s.zr1,
                        s.d_pt, s.d_pos, n_valid, ring, window, pool_pages, sp);
                }
            }
            if (use_i4) {
                k_read128_attn_fin_pair<kChunk, 8, true, true><<<kChunk, 256, 0, st>>>(s.part0, s.zr0, s.raw0, s.part1, s.zr1, s.raw1, x_scale_ptr<kH, kChunk>(s.xa), s.xo, sp, n_valid);
            } else {
                k_read128_attn_fin_pair<kChunk, 8, true, false><<<kChunk, 256, 0, st>>>(s.part0, s.zr0, s.raw0, s.part1, s.zr1, s.raw1, x_scale_ptr<kH, kChunk>(s.xa), s.xo, sp, n_valid);
            }
            run_gemm(lw.o, s.xo, x_sums_ptr<kOIn, kChunk>(s.xo), s.oo);
            if (use_i4) {
                k_read128_norm_quant<kH, kChunk, 8, 1, true, true><<<kChunk, 256, 0, st>>>(s.res, s.oo, x_scale_ptr<kOIn, kChunk>(s.xo), s.od1, x_scale_ptr<kFTwin, kChunk>(s.xd1), lw.post_attn, lw.ffn, s.xf, n_valid, 1e-8f, 1e-5f);
            } else {
                k_read128_norm_quant<kH, kChunk, 8, 1, true, false><<<kChunk, 256, 0, st>>>(s.res, s.oo, x_scale_ptr<kOIn, kChunk>(s.xo), s.od1, x_scale_ptr<kFTwin, kChunk>(s.xd1), lw.post_attn, lw.ffn, s.xf, n_valid, 1e-8f, 1e-5f);
            }
            if (gemm_mode == 3) {
                const int gf0 = gemm_i4_grid(lw.f0.rows, kChunk, 1);
                const int gf1 = gemm_i4_grid(lw.f1.rows, kChunk, 1);
                k_gemm_i4_u4_hetero_pair<kChunk><<<gf0 + gf1, kGemmI4Threads, 0, st>>>(
                    lw.f0.codes, lw.f0.scales, s.xf, s.of0, lw.f0.rows / 32, lw.f0.cols / 32, gf0,
                    lw.f1.codes, lw.f1.scales, s.xf, s.of1, lw.f1.rows / 32, lw.f1.cols / 32, 1);
                k_read128_swiglu_quant_pair<kFHub, kFTwin, kChunk, 16, true, true><<<dim3(kChunk, 2), 512, 0, st>>>(
                    s.of0, s.xd0, s.of1, s.xd1, s.xf, n_valid);
                const int gd0 = gemm_i4_grid(lw.d0.rows, kChunk, 1);
                const int gd1 = gemm_i4_grid(lw.d1.rows, kChunk, 1);
                k_gemm_i4_u4_hetero_pair<kChunk><<<gd0 + gd1, kGemmI4Threads, 0, st>>>(
                    lw.d0.codes, lw.d0.scales, s.xd0, s.od0, lw.d0.rows / 32, lw.d0.cols / 32, gd0,
                    lw.d1.codes, lw.d1.scales, s.xd1, s.od1, lw.d1.rows / 32, lw.d1.cols / 32, 1);
            } else if (use_i4) {
                run_gemm(lw.f0, s.xf, x_sums_ptr<kH, kChunk>(s.xf), s.of0);
                k_read128_swiglu_quant<kFHub, kChunk, 16, true, true><<<kChunk, 512, 0, st>>>(s.of0, s.xf, s.xd0, n_valid);
                run_gemm(lw.d0, s.xd0, x_sums_ptr<kFHub, kChunk>(s.xd0), s.od0);
                run_gemm(lw.f1, s.xf, x_sums_ptr<kH, kChunk>(s.xf), s.of1);
                k_read128_swiglu_quant<kFTwin, kChunk, 16, true, true><<<kChunk, 512, 0, st>>>(s.of1, s.xf, s.xd1, n_valid);
                run_gemm(lw.d1, s.xd1, x_sums_ptr<kFTwin, kChunk>(s.xd1), s.od1);
            } else {
                run_gemm(lw.f0, s.xf, x_sums_ptr<kH, kChunk>(s.xf), s.of0);
                k_read128_swiglu_quant<kFHub, kChunk, 16, true, false><<<kChunk, 512, 0, st>>>(s.of0, s.xf, s.xd0, n_valid);
                run_gemm(lw.d0, s.xd0, x_sums_ptr<kFHub, kChunk>(s.xd0), s.od0);
                run_gemm(lw.f1, s.xf, x_sums_ptr<kH, kChunk>(s.xf), s.of1);
                k_read128_swiglu_quant<kFTwin, kChunk, 16, true, false><<<kChunk, 512, 0, st>>>(s.of1, s.xf, s.xd1, n_valid);
                run_gemm(lw.d1, s.xd1, x_sums_ptr<kFTwin, kChunk>(s.xd1), s.od1);
            }
            const float* next_pre = (li + 1 < n_layers) ? s.layers[(size_t)(li + 1)].pre : (s.last_norm ? s.last_norm : lw.pre);
            if (use_i4) {
                k_read128_norm_quant<kH, kChunk, 8, 2, true, true><<<kChunk, 256, 0, st>>>(s.res, s.od0, x_scale_ptr<kFHub, kChunk>(s.xd0), s.od1, x_scale_ptr<kFTwin, kChunk>(s.xd1), lw.post_ffn, next_pre, s.xa, n_valid, 1e-8f, 1e-5f);
            } else {
                k_read128_norm_quant<kH, kChunk, 8, 2, true, false><<<kChunk, 256, 0, st>>>(s.res, s.od0, x_scale_ptr<kFHub, kChunk>(s.xd0), s.od1, x_scale_ptr<kFTwin, kChunk>(s.xd1), lw.post_ffn, next_pre, s.xa, n_valid, 1e-8f, 1e-5f);
            }
        }
        if (want_logits && s.l1 == kLayers && s.head0.codes) {
            run_gemm(s.head0, s.xa, x_sums_ptr<kH, kChunk>(s.xa), s.d_oh);
            k_read128_logits_cap<<<(kHeadHub / 4 + 255) / 256, 256, 0, st>>>(s.d_oh + (size_t)(n_valid - 1) * (size_t)kHeadHub, x_scale_ptr<kH, kChunk>(s.xa) + (n_valid - 1), s.d_logits, kHeadHub, 1, kVocab, 0);
            run_gemm(s.head1, s.xa, x_sums_ptr<kH, kChunk>(s.xa), s.d_oh);
            k_read128_logits_cap<<<(kHeadTwin / 4 + 255) / 256, 256, 0, st>>>(s.d_oh + (size_t)(n_valid - 1) * (size_t)kHeadTwin, x_scale_ptr<kH, kChunk>(s.xa) + (n_valid - 1), s.d_logits, kHeadTwin, 1, kVocab, kHeadHub);
        }
        if (si + 1 < stage_count) {
            const size_t out_off = ((size_t)(si + 1) * (size_t)kPipeSlots + (size_t)slot) * slot_elems;
            if (wire_mode == 2) {
                const size_t c_off = wire12b::code_words_for(out_off);
                const size_t s_off = wire12b::scale_elems_for(out_off);
                k_read128_pack_w12b<<<((int)valid_elems / 8 + 255) / 256, 256, 0, st>>>(s.res, s.h_slots_w12_codes_dev + c_off, s.h_slots_w12_scales_dev + s_off, (int)valid_elems);
            } else if (wire_mode == 1) {
                k_read128_pack_f16<<<((int)valid_elems / 8 + 255) / 256, 256, 0, st>>>(s.res, s.h_slots_f16_dev + out_off, (int)valid_elems);
            } else {
                k_read128_copy_rows<kChunk><<<((int)valid_elems / 4 + 255) / 256, 256, 0, st>>>(s.res, s.h_slots_f32_dev + out_off, n_valid, kH);
            }
        }
        k_read128_stage_signal_stamp<<<1, 32, 0, st>>>(s.h_flags_dev + (si + 1), (u32)(ci + 1), s.d_stamps + (size_t)slot * 4u + 2u);
    }

    void flush_streams() {
        for (int si = 0; si < stage_count; ++si) {
            stages[si].mem.here();
            const hipError_t qe = hipStreamQuery(stages[si].st);
            if (qe != hipSuccess && qe != hipErrorNotReady) ck(qe, "hipStreamQuery");
        }
    }

    std::string stage_diag(const char* why, int ci, int nch) {
        std::string msg = std::string(why) + " ci=" + std::to_string(ci) + "/" + std::to_string(nch) + " flags=[";
        for (int i = 0; i <= stage_count; ++i) {
            if (i) msg += ",";
            msg += std::to_string(((volatile u32*)h_flags)[i]);
        }
        msg += "] h_err=[";
        for (int i = 0; i < stage_count; ++i) {
            if (i) msg += ",";
            msg += std::to_string(((volatile u32*)h_err)[i]);
        }
        msg += "] d_err=[";
        for (int i = 0; i < stage_count; ++i) {
            u32 de = 0u;
            stages[i].mem.here();
            const hipError_t ce = hipMemcpy(&de, stages[i].d_err, sizeof(u32), hipMemcpyDeviceToHost);
            if (i) msg += ",";
            msg += ce == hipSuccess ? std::to_string(de) : hipGetErrorName(ce);
        }
        msg += "] streams=[";
        for (int i = 0; i < stage_count; ++i) {
            stages[i].mem.here();
            const hipError_t qe = hipStreamQuery(stages[i].st);
            if (i) msg += ",";
            msg += hipGetErrorName(qe);
        }
        msg += "]";
        return msg;
    }

    bool any_stage_err() const {
        const volatile u32* ev = h_err;
        for (int i = 0; i < stage_count; ++i) {
            if (ev[i]) return true;
        }
        return false;
    }

    ForgeRead128Stats prefill(const int32_t* tokens, int32_t count, int32_t start_pos, int32_t want_logits, float* out_last_logits) {
        if (count <= 0) throw std::invalid_argument("token count must be positive");
        if (start_pos + count > ctx) throw std::out_of_range("prompt exceeds configured ctx");
        const int nch = (count + kChunk - 1) / kChunk;
        std::memset(h_flags, 0, 64u * sizeof(u32));
        std::memset(h_err, 0, 64u * sizeof(u32));
        for (int si = 0; si < stage_count; ++si) {
            stages[si].mem.here();
            ck(hipMemsetAsync(stages[si].d_err, 0, 16u * sizeof(u32), stages[si].st), "d_err reset");
        }
        _mm_sfence();
        volatile u32* const in_flag = h_flags;
        volatile u32* const done_flag = h_flags + stage_count;

        const double t0 = now_s();
        double host_fill_ms = 0.0;
        std::vector<float> emb_tmp((size_t)kChunk * (size_t)kH, 0.f);
        for (int ci = 0; ci < nch; ++ci) {
            const double w0 = now_s();
            u64 polls = 0;
            while (ci >= kPipeSlots && (int)(*done_flag) < ci - kPipeSlots + 1) {
                if ((++polls & 1023u) == 0u) flush_streams();
                if (any_stage_err()) throw std::runtime_error(stage_diag("stage wait timeout in drain", ci, nch));
                if (now_s() - w0 > 20.0) throw std::runtime_error(stage_diag("pipeline drain timeout", ci, nch));
                _mm_pause();
            }
            const double f0 = now_s();
            const int slot = ci % kPipeSlots;
            const int off = ci * kChunk;
            const int n_valid = std::min(kChunk, count - off);
            const size_t slot_elems = (size_t)kChunk * (size_t)kH;
            const size_t valid_elems = (size_t)n_valid * (size_t)kH;
            for (int r = 0; r < kChunk; ++r) {
                h_pos[(size_t)slot * (size_t)kChunk + (size_t)r] = (u32)(start_pos + off + std::min(r, n_valid - 1));
            }
            if (wire_mode == 0) {
                float* dst = h_slots_f32 + (size_t)slot * slot_elems;
                for (int r = 0; r < n_valid; ++r) embed.embed_row(tokens[off + r], dst + (size_t)r * (size_t)kH);
            } else if (wire_mode == 1) {
                unsigned short* dst_f16 = h_slots_f16 + (size_t)slot * slot_elems;
                for (int r = 0; r < n_valid; ++r) embed.embed_row_f16(tokens[off + r], dst_f16 + (size_t)r * (size_t)kH);
            } else {
                for (int r = 0; r < n_valid; ++r) embed.embed_row(tokens[off + r], emb_tmp.data() + (size_t)r * (size_t)kH);
                const size_t base_el = (size_t)slot * slot_elems;
                pack_w12b_host(emb_tmp.data(), h_slots_w12_codes + wire12b::code_words_for(base_el), h_slots_w12_scales + wire12b::scale_elems_for(base_el), valid_elems);
            }
            _mm_sfence();
            for (int si = 0; si < stage_count; ++si) queue_chunk(si, ci, n_valid, want_logits != 0 && ci == nch - 1);
            *in_flag = (u32)(ci + 1);
            _mm_sfence();
            flush_streams();
            host_fill_ms += (now_s() - f0) * 1e3;
        }
        const double w1 = now_s();
        u64 polls = 0;
        while ((int)(*done_flag) < nch) {
            if ((++polls & 1023u) == 0u) flush_streams();
            if (any_stage_err()) throw std::runtime_error(stage_diag("stage wait timeout in finish", nch, nch));
            if (now_s() - w1 > 30.0) throw std::runtime_error(stage_diag("pipeline finish timeout", nch, nch));
            _mm_pause();
        }
        for (int si = 0; si < stage_count; ++si) {
            stages[si].mem.here();
            ck(hipStreamSynchronize(stages[si].st), "hipStreamSynchronize finish");
            u32 err = 0u;
            ck(hipMemcpy(&err, stages[si].d_err, sizeof(u32), hipMemcpyDeviceToHost), "err copy");
            if (err || ((volatile u32*)h_err)[si]) throw std::runtime_error(stage_diag(("stage wait timeout on stage " + std::to_string(si)).c_str(), nch, nch));
        }
        const double total_ms = (now_s() - t0) * 1e3;
        ForgeRead128Stats st{};
        st.chunks = nch;
        st.tokens = count;
        st.total_ms = total_ms;
        st.tok_per_s = count / (total_ms * 1e-3);
        st.host_fill_ms = host_fill_ms;
        if (want_logits && out_last_logits && stages[stage_count - 1].d_logits) {
            stages[stage_count - 1].mem.here();
            ck(hipMemcpy(out_last_logits, stages[stage_count - 1].d_logits, (size_t)kVocab * sizeof(float), hipMemcpyDeviceToHost), "logits d2h");
        }
        return st;
    }
};

}

extern "C" {

static void set_err(char* buf, size_t cap, const char* msg) {
    if (!buf || !cap) return;
    std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

FORGE_READ128_API int forge_read128_create(const ForgeRead128Config* cfg, void** out_handle, char* err_buf, size_t err_cap) {
    if (!cfg || !out_handle) {
        set_err(err_buf, err_cap, "null cfg or out_handle");
        return -1;
    }
    try {
        *out_handle = new forge::read128::runtime::Read128Engine(*cfg);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

FORGE_READ128_API void forge_read128_destroy(void* handle) {
    delete static_cast<forge::read128::runtime::Read128Engine*>(handle);
}

FORGE_READ128_API int forge_read128_info(void* handle, ForgeRead128Info* info) {
    if (!handle || !info) return -1;
    auto* e = static_cast<forge::read128::runtime::Read128Engine*>(handle);
    std::memset(info, 0, sizeof(*info));
    info->stage_count = e->stage_count;
    info->chunk_rows = forge::read128::kChunk;
    info->layers = forge::read128::kLayers;
    info->ctx = e->ctx;
    info->window = e->window;
    info->ring = e->ring;
    info->vocab = forge::read128::kVocab;
    info->load_seconds = e->load_seconds;
    for (int i = 0; i < e->stage_count; ++i) {
        info->stage_layers[i] = e->stages[i].l1 - e->stages[i].l0;
        info->stage_buses[i] = e->stages[i].bus;
        info->stage_is_gfx1032[i] = e->stages[i].is_gfx1032 ? 1 : 0;
        info->stage_coop_wg_limit[i] = e->stages[i].coop_limit;
        info->stage_vram_bytes[i] = e->stages[i].mem.bytes;
    }
    return 0;
}

FORGE_READ128_API int forge_read128_prefill(
    void* handle, const int32_t* tokens, int32_t count, int32_t start_pos,
    int32_t want_logits, float* out_last_logits, ForgeRead128Stats* out_stats,
    char* err_buf, size_t err_cap) {
    if (!handle || !tokens) {
        set_err(err_buf, err_cap, "null handle or tokens");
        return -1;
    }
    try {
        auto* e = static_cast<forge::read128::runtime::Read128Engine*>(handle);
        const ForgeRead128Stats st = e->prefill(tokens, count, start_pos, want_logits, out_last_logits);
        if (out_stats) *out_stats = st;
        return 0;
    } catch (const std::exception& ex) {
        set_err(err_buf, err_cap, ex.what());
        return -1;
    }
}

}

#ifdef FORGE_READ128_BUILD_EXE
static std::vector<int32_t> load_ids_file(const char* path) {
    int fd = -1;
    if (_sopen_s(&fd, path, _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) throw std::runtime_error("missing ids file");
    std::string text;
    char buf[65536];
    int got = 0;
    while ((got = _read(fd, buf, sizeof(buf))) > 0) text.append(buf, (size_t)got);
    _close(fd);
    std::vector<int32_t> ids;
    const char* p = text.c_str();
    while (*p) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) ++p;
        if (!*p) break;
        char* nxt = nullptr;
        const long v = std::strtol(p, &nxt, 10);
        if (nxt == p) break;
        ids.push_back((int32_t)v);
        p = nxt;
    }
    return ids;
}

static void parse_csv(const char* s, int32_t out[3], int& count) {
    count = 0;
    const char* p = s;
    while (*p && count < 3) {
        char* nxt = nullptr;
        out[count++] = (int32_t)std::strtol(p, &nxt, 10);
        if (nxt == p) break;
        p = *nxt == ',' ? nxt + 1 : nxt;
    }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    ForgeRead128Config cfg{};
    static const std::string hub_pack = forge::model_path("forge/hub-52.pack");
    cfg.hub_pack = hub_pack.c_str();
    static const std::string twin_pack = forge::model_path("forge/twin-52.pack");
    cfg.twin_pack = twin_pack.c_str();
    static const std::string model_dir = forge::model_path("muse-glimmer-1.5/int4");
    cfg.model_dir = model_dir.c_str();
    cfg.stage_count = 3;
    cfg.stage_layers[0] = 20; cfg.stage_layers[1] = 20; cfg.stage_layers[2] = 12;
    cfg.buses[0] = 3; cfg.buses[1] = 6; cfg.buses[2] = 12;
    cfg.ctx = 65536;
    cfg.window = 2048;
    cfg.ring = 2176;
    cfg.fp16_interstage = 1;
    cfg.attn_splits_local = 2;
    cfg.attn_splits_global = 8;
    cfg.load_head = 1;
    int tokens_n = 8000;
    int reps = 1;
    const char* ids_file = nullptr;
    const char* batch_spec = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--hub-pack") cfg.hub_pack = v;
        else if (k == "--twin-pack") cfg.twin_pack = v;
        else if (k == "--model-dir") cfg.model_dir = v;
        else if (k == "--pipe") parse_csv(v, cfg.stage_layers, cfg.stage_count);
        else if (k == "--buses") { int bc = 0; parse_csv(v, cfg.buses, bc); }
        else if (k == "--ctx") cfg.ctx = std::atoi(v);
        else if (k == "--tokens") tokens_n = std::atoi(v);
        else if (k == "--prompt-ids") ids_file = v;
        else if (k == "--fp16-stage") cfg.fp16_interstage = std::atoi(v);
        else if (k == "--splits-local") cfg.attn_splits_local = std::atoi(v);
        else if (k == "--splits-global") cfg.attn_splits_global = std::atoi(v);
        else if (k == "--load-head") cfg.load_head = std::atoi(v);
        else if (k == "--reps") reps = std::atoi(v);
        else if (k == "--batch") batch_spec = v;
    }
    try {
        struct BatchItem { std::string label; int gemm; int flash; int tokens; };
        std::vector<BatchItem> batch_items;
        int max_tok = tokens_n;
        if (batch_spec && *batch_spec) {
            std::string s(batch_spec);
            size_t pos = 0;
            while (pos < s.size()) {
                const size_t comma = s.find(',', pos);
                const std::string part = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                pos = comma == std::string::npos ? s.size() : comma + 1;
                const size_t c1 = part.find(':');
                const size_t c2 = c1 == std::string::npos ? std::string::npos : part.find(':', c1 + 1);
                const size_t c3 = c2 == std::string::npos ? std::string::npos : part.find(':', c2 + 1);
                if (c1 == std::string::npos || c2 == std::string::npos || c3 == std::string::npos) {
                    throw std::invalid_argument("invalid --batch item: " + part);
                }
                BatchItem bi{part.substr(0, c1), std::atoi(part.substr(c1 + 1, c2 - c1 - 1).c_str()),
                             std::atoi(part.substr(c2 + 1, c3 - c2 - 1).c_str()), std::atoi(part.substr(c3 + 1).c_str())};
                if (bi.tokens > max_tok) max_tok = bi.tokens;
                batch_items.push_back(bi);
            }
        }
        std::vector<int32_t> ids = ids_file ? load_ids_file(ids_file) : std::vector<int32_t>((size_t)max_tok, 200000);
        if (!ids_file) {
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = 100 + (int32_t)(i % 4096);
        }
        void* h = nullptr;
        char err[512] = {};
        if (forge_read128_create(&cfg, &h, err, sizeof(err)) != 0) {
            std::printf("READ128_ERROR %s\n", err);
            return 2;
        }
        auto* eng = static_cast<forge::read128::runtime::Read128Engine*>(h);
        ForgeRead128Info info{};
        forge_read128_info(h, &info);
        std::printf("READ128_INFO {\"stages\":%d,\"pipe\":[%d,%d,%d],\"buses\":[%d,%d,%d],\"gfx1032_wg_limit\":[%d,%d,%d],\"load_s\":%.2f,\"gemm\":%d,\"flash\":%d,\"runtime\":%d,\"wire\":%d}\n",
                    info.stage_count, info.stage_layers[0], info.stage_layers[1], info.stage_layers[2],
                    info.stage_buses[0], info.stage_buses[1], info.stage_buses[2],
                    info.stage_coop_wg_limit[0], info.stage_coop_wg_limit[1], info.stage_coop_wg_limit[2],
                    info.load_seconds, eng->gemm_mode, eng->flash_mode, eng->runtime_mode, eng->wire_mode);
        std::vector<float> logits(cfg.load_head ? (size_t)forge::read128::kVocab : 1u, 0.f);
        if (!batch_items.empty()) {
            for (size_t bi = 0; bi < batch_items.size(); ++bi) {
                eng->gemm_mode = batch_items[bi].gemm;
                eng->flash_mode = batch_items[bi].flash;
                const int run_n = std::min((int)ids.size(), batch_items[bi].tokens);
                ForgeRead128Stats st{};
                if (forge_read128_prefill(h, ids.data(), run_n, 0, cfg.load_head, cfg.load_head ? logits.data() : nullptr, &st, err, sizeof(err)) != 0) {
                    std::printf("READ128_ERROR %s\n", err);
                    forge_read128_destroy(h);
                    return 3;
                }
                int argmax = 0;
                uint64_t fnv = 1469598103934665603ull;
                if (cfg.load_head) {
                    for (int i = 1; i < forge::read128::kVocab; ++i) if (logits[(size_t)i] > logits[(size_t)argmax]) argmax = i;
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(logits.data());
                    for (size_t i = 0; i < logits.size() * sizeof(float); ++i) fnv = (fnv ^ bp[i]) * 1099511628211ull;
                }
                std::printf("READ128_SUMMARY {\"label\":\"%s\",\"gemm\":%d,\"flash\":%d,\"runtime\":%d,\"wire\":%d,\"rep\":%d,\"tokens\":%d,\"chunks\":%d,\"ms\":%.2f,\"tok_per_s\":%.2f,\"host_fill_ms\":%.2f,\"argmax\":%d,\"fnv1a\":\"%016llx\"}\n",
                            batch_items[bi].label.c_str(), eng->gemm_mode, eng->flash_mode, eng->runtime_mode, eng->wire_mode,
                            (int)bi, st.tokens, st.chunks, st.total_ms, st.tok_per_s, st.host_fill_ms, argmax, (unsigned long long)fnv);
                std::fflush(stdout);
            }
        } else {
            for (int r = 0; r < reps; ++r) {
                ForgeRead128Stats st{};
                if (forge_read128_prefill(h, ids.data(), (int32_t)ids.size(), 0, cfg.load_head, cfg.load_head ? logits.data() : nullptr, &st, err, sizeof(err)) != 0) {
                    std::printf("READ128_ERROR %s\n", err);
                    forge_read128_destroy(h);
                    return 3;
                }
                int argmax = 0;
                uint64_t fnv = 1469598103934665603ull;
                if (cfg.load_head) {
                    for (int i = 1; i < forge::read128::kVocab; ++i) if (logits[(size_t)i] > logits[(size_t)argmax]) argmax = i;
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(logits.data());
                    for (size_t i = 0; i < logits.size() * sizeof(float); ++i) fnv = (fnv ^ bp[i]) * 1099511628211ull;
                }
                std::printf("READ128_SUMMARY {\"rep\":%d,\"tokens\":%d,\"chunks\":%d,\"ms\":%.2f,\"tok_per_s\":%.2f,\"host_fill_ms\":%.2f,\"argmax\":%d,\"fnv1a\":\"%016llx\"}\n",
                            r, st.tokens, st.chunks, st.total_ms, st.tok_per_s, st.host_fill_ms, argmax, (unsigned long long)fnv);
                std::fflush(stdout);
            }
        }
        forge_read128_destroy(h);
        return 0;
    } catch (const std::exception& e) {
        std::printf("READ128_ERROR %s\n", e.what());
        return 4;
    }
}
#endif
