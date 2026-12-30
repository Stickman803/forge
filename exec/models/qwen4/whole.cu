#include "whole.hpp"
#include <hip/hip_fp16.h>
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <immintrin.h>
#include "slabs.hpp"
#include "../../paced_read.hpp"
#include "../../../core/card_blocks.hpp"
#include "../../../core/card_room.hpp"
#define LP_FQ 13
#define LP_FO 13
#define LP_FP 13
#define LP_FD 13
#define LP_FH 13
#define __uint_as_float(x) __builtin_bit_cast(float, (uint32_t) (x))
#define __float_as_uint(x) __builtin_bit_cast(uint32_t, (float) (x))
#define STRATA_GDN_QH(head, h_k, h_v) ((head) % (h_k))
#undef P_WAIT
#undef P_NOWAIT
#undef near
#undef far
#undef small
#undef FAR
#undef NEAR
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1032__)
#define WHOLE_AID 1
#endif
#include "whole/rdna_side.cuh"
#include "whole/rdna_prog2.cuh"
#include "whole/rdna_peer_prog.cuh"
#ifndef WHOLE_AID
#include "whole/rdna_peer_prog40.cuh"
#include "whole/search.cuh"
#endif
#pragma clang diagnostic pop
#ifndef WHOLE_AID

namespace forge::qwen4::whole {
namespace side = strata::kernels::side;
namespace lp = side::lp2;
namespace pp = side::pp40;
namespace pa = side::pp;
using side::Q81;
using u32 = uint32_t;
using u64 = unsigned long long;
constexpr int B = Shape::rows, H = Shape::hidden, V_ALL = Shape::vocab, LAYERS = Model::layers, NE = Model::experts, CELLS = Shape::context, BLOCKS = CELLS / 4;
static const int SEATS = [] {
    const char* v = std::getenv("FORGE_QWEN_HELD");
    return std::clamp(v ? std::atoi(v) : (int) Shape::held, 32768, (int) CELLS) / 4 + 32;
}();
constexpr size_t FAR = (size_t) (BLOCKS + 32) * (2 * 2048 + 2 * 64);
constexpr int HUB_EACH = 108, TWIN_HEADS = 16, WORDS = 64, KEPT = 32, WIDTH = 36, PLACES = 40, AXES = 3;
static_assert(B * 4 <= KEPT && KEPT + 3 <= WIDTH && WIDTH < PLACES && PLACES + B * AXES <= WORDS);
constexpr size_t BLOB = 1703936, GU = 557056;
constexpr size_t PART[3] = {GU, GU, BLOB - 2 * GU}, PART_AT[3] = {0, GU, 2 * GU};
constexpr u32 COST[6] = {112, 82, 232, 46, 224, 107};
constexpr int FETCHERS = 4;
static_assert(sizeof(pa::Run) == sizeof(pp::Run) && sizeof(pa::Args) == sizeof(pp::Args));

__global__ void k_embed(const float* e, float* R) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= B * H) return;
    const float v = e[i];
    const int t = i / H, c = i % H;
    for (int s = 0; s < Model::streams; ++s) R[(size_t) t * Size::trunk + s * H + c] = v;
}
__global__ void k_q81(const float* x, Q81* y) {
    const int lane = threadIdx.x & 31, b = blockIdx.x * 8 + (threadIdx.x >> 5);
    lp::q81(y, b, x[(size_t) b * 32 + lane], lane);
}
__global__ void k_conv_keep(float* const* hist, const float* const* qkv, const int* keep) {
    const int n = keep[0];
    if (!n) return;
    const int c = blockIdx.x * 256 + threadIdx.x;
    float* h = hist[blockIdx.y];
    const float* q = qkv[blockIdx.y];
    float s[3];
    for (int j = 0; j < 3; ++j) {
        const int k = n + j;
        s[j] = k < 3 ? h[c * 3 + k] : q[(size_t) (k - 3) * Size::rec_row + c];
    }
    for (int j = 0; j < 3; ++j) h[c * 3 + j] = s[j];
}

__global__ void k_tail(float* const* tail, const float* const* snap, const float* const* raw, const int* keep) {
    if (!keep[1]) return;
    const int s = blockIdx.x, l = blockIdx.y, d = threadIdx.x, p0 = keep[2], pe = p0 + keep[0], c = (pe & ~3) + s;
    if (c < pe) tail[l][s * 128 + d] = c >= p0 ? (float) (_Float16) raw[l][(c - p0) * 128 + d] : snap[l][s * 128 + d];
}
__global__ void k_count(int* count, const int* keep) {
    if (!keep[1]) return;
    const int was = count[0];
    count[0] = (was > lp::LN ? 0 : was) + keep[0];
    count[1] = keep[2] + keep[0];
}
__global__ void __launch_bounds__(256) k_guess_turn(const float* x, const _Float16* turn, search::Work* w, int rows, Q81* y) {
    if (blockIdx.x < search::TURN) return search::turn_body(x, turn, w, rows);
    const int at = ((int) blockIdx.x - search::TURN) * 256 + (int) threadIdx.x;
    lp::q81(y, at >> 5, x[at], at & 31);
}
template <int D> __global__ void __launch_bounds__(256) k_guess_scan(const uint8_t* __restrict__ plane, const float* __restrict__ length, search::Work* __restrict__ w, int chunks, const float* fn, const float* look, const u32* err, float* out) {
    __shared__ u32 buf[8 * 8 * search::QL];
    if (blockIdx.x < 40) return search::scan_body<8>(plane, length, w, chunks, buf);
    const int b = (int) blockIdx.x - 40, i = threadIdx.x, lane = i & 31;
    if (!b && i < 16) reinterpret_cast<u32*>(out)[i] = err[i];
    for (int k = 0; k < 4; ++k) {
        const int rank = b * 32 + (i >> 5) * 4 + k;
        float v[D] = {};
        for (int c = lane; c < H; c += 32) {
            const float a = look[rank * H + c];
#pragma unroll
            for (int d = 0; d < D; ++d) v[d] = fmaf(a, fn[(d + 1) * H + c], v[d]);
        }
        for (int d = 0; d < D; ++d) {
            const float s = search::wsum(v[d]);
            if (!lane) out[16 + d * 256 + rank] = s;
        }
    }
}
__global__ void k_words(const int* from, int* to, int first, int last) {
    const int i = threadIdx.x;
    if (i >= first && i < last) to[i] = from[i];
}
__global__ void k_open(const int* words, int* step, u32* stop) {
    if (threadIdx.x) return;
    step[WIDTH] = words[WIDTH];
    stop[1] = (u32) lp::rtc();
}
__global__ void k_place(const int* step, int* table) {
    const int i = threadIdx.x;
    if (i < B * AXES) table[step[0] * AXES + i] = step[PLACES + i];
}
__global__ void k_note(volatile u32* to, u32 key) {
    if (threadIdx.x == 0) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        *to = key;
    }
}

[[noreturn]] static void quit(const std::string& why, const std::string& what = "") { throw std::runtime_error("whole-pass program: " + why + (what.empty() ? "" : " " + what)); }
#define OK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) quit(#x, hipGetErrorName(e_)); } while (0)

struct Card {
    int dev = 0;
    hipStream_t q = nullptr;
    size_t used = 0;
    std::vector<void*> got;
    void here() const { OK(hipSetDevice(dev)); }
    template <class T> T* get(size_t n, bool zero = true) {
        here();
        void* p = nullptr;
        const size_t b = std::max<size_t>(n * sizeof(T), 256);
        OK(hipMalloc(&p, b));
        got.push_back(p);
        if (zero) OK(hipMemset(p, 0, b));
        used += b;
        return (T*) p;
    }
    void put(void* to, const void* from, size_t n) const { here(); OK(hipMemcpy(to, from, n, hipMemcpyHostToDevice)); }
};
static Card hub, twin, aid;
static bool held_back = false;
static std::vector<void*> pinned;
template <class T> static T* shared(size_t n) {
    void* p = nullptr;
    OK(hipHostMalloc(&p, n * sizeof(T) + 4096, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
    pinned.push_back(p);
    std::memset(p, 0, n * sizeof(T) + 4096);
    return (T*) p;
}

struct Where { u64 at, bytes; };
static std::map<std::string, Where> dense;
static std::vector<char> pool;
static std::string dir;
struct WeightFile {
    int file = -1;
    explicit WeightFile(const std::string& path) {
        if (_sopen_s(&file, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) quit("missing file", path);
    }
    WeightFile(const WeightFile&) = delete;
    ~WeightFile() { if (file >= 0) _close(file); }
    void read(u64 at, char* to, size_t n, bool in_turn = true) const {
        if (_lseeki64(file, (long long) at, SEEK_SET) < 0) quit("file seek");
        for (size_t have = 0; have < n;) {
            const int got = in_turn ? forge::paced_read(file, to + have, n - have) : _read(file, to + have, (unsigned) std::min<size_t>(n - have, 32u << 20));
            if (got <= 0) quit("the file is short");
            have += got;
        }
    }
};
static std::vector<char> slurp(const std::string& p, bool in_turn = false) {
    const WeightFile f(p);
    std::vector<char> b((size_t) _filelengthi64(f.file));
    f.read(0, b.data(), b.size(), in_turn);
    return b;
}
static double clock() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<char> read_wide(const std::string& path, u64 at, size_t n) {
    constexpr int HANDS = 4;
    std::vector<char> b(n);
    std::vector<std::future<void>> t;
    for (int i = 0; i < HANDS; ++i)
        t.push_back(std::async(std::launch::async, [&, i] { WeightFile(path).read(at + n * i / HANDS, b.data() + n * i / HANDS, n * (i + 1) / HANDS - n * i / HANDS); }));
    for (auto& x : t) x.get();
    return b;
}
static void touch_small() {
    constexpr int HANDS = 16;
    std::vector<std::string> names{dir + "word_scan.bin", dir + "rmap.bin", dir + "undo_stock.bin"};
    for (const auto& f : std::filesystem::directory_iterator(dir + "k5f")) names.push_back(f.path().string());
    std::atomic<size_t> next{0};
    std::vector<std::future<void>> t;
    for (int i = 0; i < HANDS; ++i)
        t.push_back(std::async(std::launch::async, [&] {
            for (size_t k; (k = next.fetch_add(1)) < names.size();) (void) slurp(names[k], true);
        }));
    for (auto& x : t) x.get();
}
static std::atomic<bool> ahead{false};
struct Early {
    static constexpr int HANDS = 3;
    std::vector<char> head_rows;
    std::shared_future<void> light;
    std::vector<std::future<void>> hands;
    std::atomic<u64> next{0}, warmed{0};
    double began = clock(), light_at = 0;

    Early() {
        ahead = true;
        light = std::async(std::launch::async, [this] {
            auto small = std::async(std::launch::async, touch_small);
            auto rows = std::async(std::launch::async, [this] { head_rows = read_wide(dir + "trunk40-IQ4_XS.gguf", 19155590272ull, (size_t) V_ALL * 8 * 210); });
            pool = read_wide(dir + "pack-gptq/dense.bin", 0, std::filesystem::file_size(dir + "pack-gptq/dense.bin"));
            small.get();
            rows.get();
            light_at = clock();
        }).share();
        for (int i = 0; i < HANDS; ++i)
            hands.push_back(std::async(std::launch::async, [this, light = light] {
                constexpr u64 STEP = 1 << 20;
                light.get();
                const WeightFile in(dir + "experts-gptq.gguf");
                const u64 all = (u64) _filelengthi64(in.file);
                std::vector<char> b(STEP);
                for (u64 at; ahead && (at = next.fetch_add(STEP)) < all;) {
                    const size_t n = (size_t) std::min(STEP, all - at);
                    in.read(at, b.data(), n);
                    warmed += n;
                }
            }));
    }
    Early(const Early&) = delete;
    ~Early() {
        ahead = false;
        for (auto& h : hands) h.wait();
        light.wait();
    }
};
static std::weak_ptr<Early> under_way;
static const char* borrowed_by() {
    const char* v = std::getenv("FORGE_QWEN_BORROW");
    return v && *v ? v : nullptr;
}
static const void* host(const std::string& n) {
    auto it = dense.find(n);
    if (it == dense.end()) { quit("missing tensor", n); }
    return pool.data() + it->second.at;
}
static std::map<std::string, const void*> on_hub;
static Slabs hub_slabs;
static uint8_t* on_slab(size_t bytes) { return hub_slabs.take(bytes, [](size_t n) { return hub.get<uint8_t>(n, false); }); }
template <class T> static T* put(const std::string& n) {
    const void* p = host(n);
    const size_t b = dense[n].bytes;
    uint8_t* d = on_slab(b);
    hub.put(d, p, b);
    on_hub[n] = d;
    return (T*) d;
}
static const uint8_t* k5(const std::string& n, const char* ext = ".k5") {
    const auto b = slurp(dir + "k5f/" + n + ext);
    uint8_t* d = on_slab(b.size());
    hub.put(d, b.data(), b.size());
    on_hub[n] = d;
    return d;
}
static std::string blk(int l, const char* n) { return "blk." + std::to_string(l) + "." + n; }


struct WordScan {
    int words = 0, rows = 0;
    std::vector<_Float16> turn;
    std::vector<uint8_t> plane;
    std::vector<float> length;

    explicit WordScan(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        char magic[8];
        int head[4];
        if (!f.read(magic, 8) || std::memcmp(magic, "QWENSCAN", 8) || !f.read((char*) head, 16) || head[2] != search::DIMS) quit("not a word scan file:", path);
        words = head[0];
        rows = head[1];
        turn.resize((size_t) search::DIMS * H);
        plane.resize((size_t) rows * (search::DIMS / 4));
        length.resize((size_t) rows);
        f.read((char*) turn.data(), (std::streamsize) (turn.size() * 2));
        f.read((char*) plane.data(), (std::streamsize) plane.size());
        if (!f.read((char*) length.data(), (std::streamsize) (length.size() * 4))) quit("the word scan file is short:", path);
    }
    WordScan(const WordScan& from, const std::vector<int>& pick) : words((int) pick.size()), rows((words + search::RC - 1) / search::RC * search::RC), plane((size_t) rows * (search::DIMS / 4)), length((size_t) rows) {
        const u32* in = (const u32*) from.plane.data();
        u32* out = (u32*) plane.data();
        for (int i = 0; i < words; ++i) {
            const int r = pick[(size_t) i];
            for (int l = 0; l < 32; ++l) out[(size_t) (i / 4) * 128 + l * 4 + i % 4] = in[(size_t) (r / 4) * 128 + l * 4 + r % 4];
            length[(size_t) i] = from.length[(size_t) r];
        }
    }
};

static std::unique_ptr<WordScan> word_scan;

struct Searcher {
    uint8_t* plane = nullptr;
    float* length = nullptr;
    _Float16* turn = nullptr;
    search::Work* work = nullptr;
    int words = 0, rows = 0;
    static constexpr int GROUPS = 640, MAIN_BAR = 20, DRAFT_BAR = 80;

    void fill(const WordScan& s, _Float16* turned = nullptr) {
        words = s.words;
        rows = s.rows;
        plane = hub.get<uint8_t>(s.plane.size(), false);
        hub.put(plane, s.plane.data(), s.plane.size());
        length = hub.get<float>(s.length.size());
        hub.put(length, s.length.data(), s.length.size() * 4);
        work = hub.get<search::Work>(1);
        turn = turned;
        if (turn) return;
        turn = hub.get<_Float16>(s.turn.size());
        hub.put(turn, s.turn.data(), s.turn.size() * 2);
    }

    void find(const uint8_t* head, const float* mixed, const Q81* xq, int most, int some, int* ids, float* values, const int* any) {
        search::k_search_turn<<<search::TURN, 256, 0, hub.q>>>(mixed, turn, work, any);
        search::k_search_sample<<<8, 256, 0, hub.q>>>(plane, length, work, words, 8, any);
        search::k_search_thr<<<8, 256, 0, hub.q>>>(work, 8, MAIN_BAR, any);
        search::k_search_scan<<<40, 256, 0, hub.q>>>(plane, length, work, rows / search::RC, any);
        search::k_search_exact<<<GROUPS, 32, 0, hub.q>>>(head, xq, work, 8, GROUPS, (u32) words, any);
        search::k_search_pick<<<8, 256, 0, hub.q>>>(work, most, B, some, ids, values, any);
    }

    void find_here(const uint8_t* head, const float* fn, const float* look, const u32* err, Q81* xq, int most, int* ids, float* values, float* out) {
        constexpr int DRAFTS = B - 1;
        k_guess_turn<<<search::TURN + DRAFTS * 8, 256, 0, hub.q>>>(fn + H, turn, work, DRAFTS, xq);
        search::k_search_sample<<<8, 256, 0, hub.q>>>(plane, length, work, words, DRAFTS, nullptr);
        search::k_search_thr<<<8, 256, 0, hub.q>>>(work, DRAFTS, DRAFT_BAR, nullptr);
        k_guess_scan<DRAFTS><<<48, 256, 0, hub.q>>>(plane, length, work, rows / search::RC, fn, look, err, out);
        search::k_search_exact<<<GROUPS, 32, 0, hub.q>>>(head, xq, work, DRAFTS, GROUPS, (u32) words, nullptr);
        search::k_search_pick<<<DRAFTS, 256, 0, hub.q>>>(work, most, DRAFTS, most, ids, values, nullptr);
    }
};

struct Mail {
    volatile u32 *seq, *flag, *zseq, *zflag, *herr;
    int32_t* ids;
    float *w, *hx, *ymiss;
    Q81 *hxq, *zx;
    _Float16* zh;
};

struct Program {
    std::vector<lp::Args> tab = std::vector<lp::Args>(64);
    std::vector<pp::Args> ptab = std::vector<pp::Args>(LAYERS + 1);
    lp::Run run{};
    pp::Run prun{};
    pp::Run arun{};
    volatile u32* aid_flag = nullptr;
    Mail m{};
    float *emb_host = nullptr, *ple_host = nullptr, *R = nullptr, *logits = nullptr;
    Q81 *px = nullptr, *headq = nullptr;
    int32_t *words = nullptr, *step = nullptr, *places = nullptr, *home = nullptr;
    float **hist_tab = nullptr, **qkv_tab = nullptr, **tail_tab = nullptr, **snap_tab = nullptr, **raw_tab = nullptr;
    lp::Args* hub_tab = nullptr;
    std::vector<std::pair<void*, size_t>> state;
    std::vector<Part> parts;
    const uint8_t* head = nullptr;
    Searcher searcher;
    int* lgp = nullptr;
    int wins = 0, last = 0;
    bool ran = false, early = false, sees = false;
    const uint8_t* expert_base[2] = {};
    std::vector<int32_t> slots[2];
    std::vector<uint32_t> hub_has = std::vector<uint32_t>(LAYERS * 8), twin_has = std::vector<uint32_t>(LAYERS * 8);

    template <class T> T* keep(size_t n) {
        T* p = hub.get<T>(n);
        state.push_back({p, n * sizeof(T)});
        return p;
    }

    template <class T> T* point(size_t n) {
        T* p = keep<T>(n);
        parts.push_back({p, n * sizeof(T)});
        return p;
    }

    void share_out(std::vector<int32_t>& hres, std::vector<int32_t>& tres, int per_hub, double mass_hub) {
        const auto b = slurp(dir + "expert-profile.bin");
        const uint16_t* rank = (const uint16_t*) (b.data() + 24);
        std::vector<std::vector<std::pair<int, double>>> by(LAYERS);
        for (int i = 0; i < 10240; ++i) by[rank[2 * i]].push_back({rank[2 * i + 1], std::exp(-(double) by[rank[2 * i]].size() / 60) + .02});
        int hs = 0, ts = 0;
        for (int l = 0; l < LAYERS; ++l) {
            if (by[l].size() != NE) quit("profile");
            double h = 0, all = 0;
            int nh = 0, nt = 0;
            for (auto [e, c] : by[l]) {
                bool to_hub = h <= mass_hub * all;
                if (nh == per_hub) to_hub = false;
                if (nt == NE - per_hub) to_hub = true;
                all += c;
                if (to_hub) { h += c; hres[l * NE + e] = hs++; hub_has[l * 8 + (e >> 5)] |= 1u << (e & 31); ++nh; }
                else { tres[l * NE + e] = ts++; twin_has[l * 8 + (e >> 5)] |= 1u << (e & 31); ++nt; }
            }
        }
    }

    void fill() {
        const double start = clock();
        {
            std::ifstream f(dir + "pack-gptq/index.txt");
            std::string line;
            while (std::getline(f, line)) {
                if (line.empty() || line[0] == '#') continue;
                char n[128]; int a, k; u64 at, by;
                if (std::sscanf(line.c_str(), "%127s %d %d %llu %llu", n, &a, &k, &at, &by) == 5 && by) dense[n] = {at, by};
            }
        }
        const int per_hub = HUB_EACH, nh = per_hub * LAYERS, nt = (NE - per_hub) * LAYERS;
        std::vector<int32_t> hres(LAYERS * NE, -1), tres(LAYERS * NE, -1);
        share_out(hres, tres, per_hub, .42);
        uint8_t* hbase = hub.get<uint8_t>(nh * BLOB, false);
        uint8_t* tbase = twin.get<uint8_t>(nt * BLOB, false);
        int32_t* dres = hub.get<int32_t>(LAYERS * NE);
        hub.put(dres, hres.data(), hres.size() * 4);
        int32_t* pres = twin.get<int32_t>(LAYERS * NE);
        twin.put(pres, tres.data(), tres.size() * 4);
        u32* loc = hub.get<u32>(LAYERS * 8);
        hub.put(loc, twin_has.data(), twin_has.size() * 4);
        if (aid.dev >= 0) {
            loc2 = hub.get<u32>(LAYERS * 8);
            aid_flag = shared<u32>(256);
            if (borrowed_by()) fetched = shared<char>(FETCHERS * BLOB);
            else make_room();
        }
        const double began = clock();
        expert_base[0] = hbase;
        expert_base[1] = tbase;
        slots[0] = hres;
        slots[1] = tres;
        auto reading = under_way.lock();
        if (!reading) reading = std::make_shared<Early>();
        const std::shared_future<void> light = reading->light;
        std::vector<char>& head_rows = reading->head_rows;
        auto backing = std::async(std::launch::async, [] {
            hub.here();
            void* p = nullptr;
            OK(hipHostMalloc(&p, FAR * (LAYERS / 4), hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
            return (uint8_t*) p;
        });
        experts_in = std::async(std::launch::async, [this, hbase, tbase, light] { load_experts(slots[0], slots[1], hbase, tbase, per_hub, light); });
        light.get();
        const double touched = clock();

        m.seq = shared<u32>(256); m.flag = shared<u32>(256); m.herr = shared<u32>(256);
        m.ids = shared<int32_t>(256); m.w = shared<float>(256); m.hx = shared<float>(8 * H); m.hxq = shared<Q81>(8 * 64);
        m.ymiss = shared<float>((size_t) 64 * H);
        m.zseq = shared<u32>(256); m.zflag = shared<u32>(256); m.zx = shared<Q81>(8 * 64); m.zh = shared<_Float16>(8 * 8192);
        emb_host = shared<float>(B * H); ple_host = shared<float>(B * H); words = shared<int32_t>(WORDS);

        lp::Args c{};
        c.R = R = hub.get<float>(8 * 8192); c.bo = hub.get<float>(8 * H); c.inj[0] = hub.get<float>(32); c.inj[1] = hub.get<float>(32);
        c.mixed = hub.get<float>(8 * H); c.xq[0] = hub.get<Q81>(8 * 128); c.xq[1] = hub.get<Q81>(8 * 128);
        c.z = hub.get<float>(8 * 4096); c.yq = hub.get<Q81>(8 * 128);
        c.xn = hub.get<float>(8 * 8192); c.xnd = hub.get<float>(8 * 512); c.lo = hub.get<float>(8 * 256); c.xnq = hub.get<int8_t>(8 * 8192);
        c.logits = hub.get<float>(8 * 256); c.sg = hub.get<float>(16); c.w = hub.get<float>(64); c.acc = hub.get<float>(8 * H); c.hs = hub.get<float>(8 * H);
        c.rec = hub.get<uint4>(129); c.hq = hub.get<Q81>(64 * 16); c.hqs = hub.get<Q81>(8 * 16); c.hl = hub.get<uint2>(65);
        c.zd = hub.get<_Float16>(8 * 8192);
        c.lgp = lgp = hub.get<int>(64);
        c.base = hbase; c.slot_off = nullptr; c.blob = BLOB; c.up_off = GU; c.down_off = 2 * GU;
        c.hx = m.hx; c.hids = m.ids; c.hw = m.w; c.seq = (u32*) m.seq; c.hxq = m.hxq; c.fpeer = (u32*) m.flag; c.fcpu = (u32*) m.flag; c.herr = (u32*) m.herr; c.ymiss = m.ymiss;
        c.hlog = hub.get<int32_t>(256);
        c.zx = m.zx; c.zseq = (u32*) m.zseq; c.zh = m.zh; c.zflag = (u32*) m.zflag;
        c.eps = 1e-6f; c.topr = 8; c.talpha = 1;
        lp::Qsa q{};
        q.qfull = keep<float>(8 * 8192); q.kcur = keep<float>(8 * 512); q.vcur = keep<float>(8 * 512); q.qidx = keep<float>(8 * 512);
        q.qcur = keep<float>(16384 + 256);
        q.scores = keep<float>((size_t) 8 * (BLOCKS + 64) + 512); q.part = keep<float>((size_t) 128 * 8 * lp::PST * 32); q.pm = keep<float>(128 * lp::PST);
        q.pl = keep<float>(128 * lp::PST); q.sel = keep<u32>(8 * lp::SELS);
        q.n_slots = SEATS; q.max_blocks = BLOCKS + 32; q.max_cells = CELLS;
        u32 inv[32];
        for (int i = 0; i < 32; ++i) inv[i] = (u32) std::llround(4294967296.0 * std::pow(1e7, -i / 32.0) / 6.283185307179586);
        u32* dinv = hub.get<u32>(32); hub.put(dinv, inv, 128); q.inv = dinv;
        std::vector<int32_t> plain((size_t) (CELLS + B) * AXES);
        for (size_t i = 0; i < plain.size(); ++i) plain[i] = (int32_t) (i / AXES);
        places = hub.get<int32_t>(plain.size(), false);
        hub.put(places, plain.data(), plain.size() * 4);
        std::vector<int32_t> self(BLOCKS + 32);
        for (int i = 0; i < (int) self.size(); ++i) self[(size_t) i] = i < SEATS ? i : -1;
        home = hub.get<int32_t>(self.size(), false);
        hub.put(home, self.data(), self.size() * 4);
        uint8_t* far = backing.get();
        pinned.push_back(far);

        const size_t w8n = (size_t) 40 * 257 + 10 * 640;
        int8_t* w8 = hub.get<int8_t>(w8n * H); float* s8 = hub.get<float>(w8n);
        std::vector<float*> hist, qkv;
        std::vector<size_t> zbytes;
        size_t ztot = 0;
        for (int l = 0; l < LAYERS; ++l) {
            lp::Args& a = tab[l];
            a = c;
            for (int h = 0; h < 2; ++h) {
                const std::string p = h ? "hc_ffn_" : "hc_attn_";
                a.hc[h].norm = put<float>(blk(l, (p + "norm.weight").c_str()));
                a.hc[h].inj = put<uint16_t>(blk(l, (p + "inject.weight").c_str()));
                a.hc[h].down = (const int8_t*) k5(blk(l, (p + "down.weight").c_str()));
                a.hc[h].up = (const int8_t*) k5(blk(l, (p + "up.weight").c_str()));
            }
            a.apply0 = l > 1 ? 2 : 0;
            a.ring = l + 1;
            a.res = dres + l * NE;
            a.loc = loc + l * 8;
            const size_t r8 = (size_t) l * 257 + (size_t) (l / 4) * 640;
            a.w8 = w8 + r8 * H; a.s8 = s8 + r8;
            uint16_t* wrt = put<uint16_t>(blk(l, "ffn_gate_inp.weight")); uint16_t* wsg = put<uint16_t>(blk(l, "ffn_gate_inp_shexp.weight"));
            a.wrt = wrt; a.wsg = wsg;
            hub.here();
            lp::to_i8<<<256, 256>>>(wrt, w8 + r8 * H, s8 + r8);
            lp::to_i8<<<1, 256>>>(wsg, w8 + (r8 + 256) * H, s8 + r8 + 256);
            a.shg = k5(blk(l, "ffn_gate_shexp.weight")); a.shu = k5(blk(l, "ffn_up_shexp.weight")); a.shd = k5(blk(l, "ffn_down_shexp.weight"));
            a.qsa = l % 4 == 3;
            if (a.qsa) {
                a.zd = nullptr; a.voff = 0;
                a.wout = k5(blk(l, "attn_output.weight"));
                a.q = q;
                a.q.wq = k5(blk(l, "attn_q.weight")); a.q.wk = k5(blk(l, "attn_k.weight")); a.q.wv = k5(blk(l, "attn_v.weight"));
                a.q.wik = put<uint16_t>(blk(l, "indexer.k_proj.weight")); a.q.wiq = put<uint16_t>(blk(l, "indexer.q_proj.weight"));
                hub.here();
                lp::to_i8<<<128, 256>>>(a.q.wik, w8 + (r8 + 257) * H, s8 + r8 + 257);
                lp::to_i8<<<512, 256>>>(a.q.wiq, w8 + (r8 + 385) * H, s8 + r8 + 385);
                a.q.gq = put<float>(blk(l, "attn_q_norm.weight")); a.q.gk = put<float>(blk(l, "attn_k_norm.weight"));
                a.q.giq = put<float>(blk(l, "indexer.q_norm.weight")); a.q.gik = put<float>(blk(l, "indexer.k_norm.weight"));
                a.q.iraw = keep<float>(8 * 128); a.q.tail = point<float>(3 * 128); a.q.dead = point<float>(128); a.q.snap = keep<float>(3 * 128);
                a.q.pooled = keep<int8_t>((size_t) (BLOCKS + 33) * 128); a.q.pscale = keep<float>((size_t) BLOCKS + 33); a.q.bpos = point<int32_t>(4);
                const size_t blocks = BLOCKS + 32;
                a.q.kq = keep<int8_t>((size_t) SEATS * 2048); a.q.vq = keep<int8_t>((size_t) SEATS * 2048);
                a.q.ks = keep<uint16_t>((size_t) SEATS * 32); a.q.vs = keep<uint16_t>((size_t) SEATS * 32);
                a.q.hkq = (int8_t*) far; a.q.hvq = a.q.hkq + blocks * 2048; a.q.hks = (uint16_t*) (a.q.hvq + blocks * 2048); a.q.hvs = a.q.hks + blocks * 32;
                far += FAR;
                int32_t* t = hub.get<int32_t>(blocks); hub.put(t, self.data(), blocks * 4); a.q.table = t;
                int32_t* sb = hub.get<int32_t>(blocks); hub.put(sb, self.data(), (size_t) SEATS * 4); a.q.sblock = sb;
                a.q.sstamp = keep<int32_t>(blocks); a.q.sref = keep<int32_t>(blocks); a.q.mctl = keep<int32_t>(16);
                a.q.mblock = keep<int32_t>(blocks); a.q.mslot = keep<int32_t>(blocks);
                zbytes.push_back((size_t) 4096 * 8 * 176);
            } else {
                a.wqkv = k5(blk(l, "attn_qkv.weight")); a.wz = k5(blk(l, "attn_gate.weight")); a.wout = k5(blk(l, "ssm_out.weight"));
                a.wconv = put<float>(blk(l, "ssm_conv1d.weight"));
                a.wa = put<uint16_t>(blk(l, "ssm_alpha.weight")); a.wb = put<uint16_t>(blk(l, "ssm_beta.weight"));
                a.dt = put<float>(blk(l, "ssm_dt.bias")); a.ssa = put<float>(blk(l, "ssm_a")); a.gamma = put<float>(blk(l, "ssm_norm.weight"));
                a.qkv = hub.get<float>(8 * 8192); a.gate = hub.get<float>(8 * 32); a.beta = hub.get<float>(8 * 32);
                a.state = point<float>((size_t) 32 * 128 * 128); a.hist = point<float>(8192 * 3); a.sh = keep<_Float16>((size_t) 1 << 19);
                a.lg = keep<float>((size_t) 32 * lp::LC * 256); a.lgc = keep<float>((size_t) 32 * lp::LC);
                a.voff = (u32) TWIN_HEADS * 128;
                hist.push_back(a.hist); qkv.push_back(a.qkv);
                zbytes.push_back((size_t) 4096 * 1408 + (size_t) a.voff * 1408);
            }
            ztot += zbytes.back() + 4096;
        }
        {
            std::vector<float*> x[3];
            for (int l = 3; l < LAYERS; l += 4) { x[0].push_back(tab[l].q.tail); x[1].push_back(tab[l].q.snap); x[2].push_back(tab[l].q.iraw); }
            float*** to[3] = {&tail_tab, &snap_tab, &raw_tab};
            for (int k = 0; k < 3; ++k) { *to[k] = hub.get<float*>(16); hub.put(*to[k], x[k].data(), 80); }
        }
        hist_tab = hub.get<float*>(30); qkv_tab = hub.get<float*>(30);
        hub.put(hist_tab, hist.data(), 240); hub.put(qkv_tab, qkv.data(), 240);

        const uint8_t* pk = k5("blk.1.ple_key.weight", ".k4"); const uint8_t* pv = k5("blk.1.ple_value.weight");
        float* ring = keep<float>(32 * 2048 + 8 * 8192 + 128); float* phist = point<float>(8192 * 9);
        px = hub.get<Q81>(8 * 64);
        const float *pgk = put<float>("blk.1.ple_norm_key.weight"), *pgq = put<float>("blk.1.ple_norm_query.weight"), *pgc = put<float>("blk.1.ple_norm_conv.weight");
        const uint16_t* pcw = put<uint16_t>("blk.1.ple_conv1d.weight");
        for (int l = 0; l < 2; ++l) {
            lp::Args& a = tab[l];
            a.pk = pk; a.pv = pv; a.px = px; a.pring = ring; a.pkey = ring + 32 * 2048; a.pcg = ring + 32 * 2048 + 8 * 8192; a.phist = phist;
            a.pgk = pgk; a.pgq = pgq; a.pgc = pgc; a.pcw = l ? pcw : nullptr;
        }
        {
            lp::Args a = tab[LAYERS - 1];
            a.hc[0].norm = put<float>("output_hc_norm.weight");
            a.hc[0].down = (const int8_t*) k5("output_hc_down.weight"); a.hc[0].up = (const int8_t*) k5("output_hc_up.weight");
            a.apply0 = 2; a.mixed = hub.get<float>(8 * H); a.xq[0] = headq = hub.get<Q81>(8 * 128); a.tap = nullptr;
            tab[LAYERS] = a;
        }
        {
            const auto u = slurp(dir + "undo_stock.bin");
            constexpr int SITES = LAYERS * 2, W = 2 * H + 4;
            const int* hd = (const int*) u.data();
            if (u.size() != 16 + SITES * 4 + (size_t) SITES * W * 4 || hd[0] != 0x3155524C || hd[1] != LAYERS || hd[2] != H || hd[3] != 2) quit("undo table");
            float* d = hub.get<float>((size_t) SITES * W, false);
            hub.put(d, u.data() + 16 + SITES * 4, (size_t) SITES * W * 4);
            int32_t* on = hub.get<int32_t>(64); const int32_t one = 1; hub.put(on, &one, 4);
            auto at = [&](int l, int s) -> const float* { return l >= 0 && l < LAYERS && hd[4 + l * 2 + s] ? d + (size_t) (l * 2 + s) * W : nullptr; };
            for (int l = 0; l <= LAYERS; ++l) {
                tab[l].ud0 = at(l - 1, 1); tab[l].ud1 = at(l, 0); tab[l].udon = on;
            }
        }
        const double trunk = clock();
        double rows_up = 0, scanned = 0;
        {
            uint8_t* d = hub.get<uint8_t>(head_rows.size(), false);
            hub.put(d, head_rows.data(), head_rows.size());
            head = d;
            rows_up = clock();
            word_scan = std::make_unique<WordScan>(dir + "word_scan.bin");
            if (word_scan->words != V_ALL) quit("the word scan file is for another word list");
            scanned = clock();
            searcher.fill(*word_scan);
        }
        const double searched = clock();
        step = hub.get<int32_t>(WORDS); logits = hub.get<float>((size_t) B * V_ALL);

        run.ctl = hub.get<lp::Ctl>(lp::NP * 64); run.err = hub.get<u32>(16); run.step = step; run.s0 = 0; run.s1 = LAYERS * 32 + lp::P_U0;
        run.T = 0; run.any = step + WIDTH; run.pfw = 2; run.pfm = ~0u; run.crew = 1; run.near = 0; run.deep = 0; run.qfast = 8u | 64u | 24u << 8;
        stream_plan(24);
        run.tab = hub_tab = hub.get<lp::Args>(64); hub.put(hub_tab, tab.data(), sizeof(lp::Args) * 64);

        uint8_t* wz = twin.get<uint8_t>(ztot, false);
        const auto map = slurp(dir + "rmap.bin");
        uint8_t* maps = twin.get<uint8_t>(map.size(), false); twin.put(maps, map.data(), map.size());
        size_t o = 0;
        for (int l = 0; l < LAYERS; ++l) {
            pp::Args& a = ptab[l];
            a.res = pres + l * NE; a.base = tbase; a.blob = BLOB; a.up_off = GU; a.down_off = 2 * GU;
            a.hx = m.hx; a.hxq = m.hxq; a.hids = m.ids; a.hw = m.w; a.seq = (u32*) m.seq; a.ymiss = m.ymiss; a.flag = (u32*) m.flag; a.herr = (u32*) m.herr;
            a.ring = l + 1;
            a.wz = wz + o; a.zbytes = (u32) zbytes[l]; a.vn = tab[l].voff;
            a.zseq = (u32*) m.zseq; a.zflag = (u32*) m.zflag; a.hzx = m.zx; a.hz = m.zh;
            if (l) a.map = maps + (size_t) (l - 1) * (256 * 2048 + 2048);
            std::vector<char> b(zbytes[l]);
            if (tab[l].qsa) {
                const auto w = slurp(dir + "k5f/" + blk(l, "attn_q.weight.k5"));
                for (int h = 0; h < 16; ++h) std::memcpy(b.data() + (size_t) h * 256 * 1408, w.data() + ((size_t) h * 512 + 256) * 1408, 256 * 1408);
            } else {
                const auto z = slurp(dir + "k5f/" + blk(l, "attn_gate.weight.k5")), w = slurp(dir + "k5f/" + blk(l, "attn_qkv.weight.k5"));
                std::memcpy(b.data(), z.data(), (size_t) 4096 * 1408);
                std::memcpy(b.data() + (size_t) 4096 * 1408, w.data() + ((size_t) 8192 - a.vn) * 1408, (size_t) a.vn * 1408);
            }
            twin.put(wz + o, b.data(), b.size());
            o += (zbytes[l] + 4095) & ~(size_t) 4095;
        }
        twin_tab = twin.get<pp::Args>(LAYERS + 1); twin.put(twin_tab, ptab.data(), sizeof(pp::Args) * (LAYERS + 1));
        pp::Run& r = prun;
        r.tab = twin_tab; r.ctl = twin.get<lp::Ctl>(LAYERS * 8 + 16); r.err = twin.get<u32>(16); r.xq = twin.get<Q81>(2 * 8 * 64); r.hq = twin.get<Q81>(64 * 16);
        r.rec = twin.get<uint4>(65); r.w = twin.get<float>(64); r.lead = twin.get<int32_t>(16); r.pl = twin.get<float>(8 * 256); r.hotd = twin.get<u32>(32); r.dbg = twin.get<u32>(27 * 8);
        r.hotn = 12; r.timeout = 100000000ull; r.s0 = pp::Q_ZB; r.s1 = LAYERS * 8 + r.s0; r.f16 = 1; r.groups = 40; r.T = 0; r.any = (const u32*) (words + WIDTH);
        const int names[4] = {7, 8, 10, 12};
        for (int t = 0; t < 8; ++t) r.hn[t >> 2] |= (u32) names[std::min(t, 3)] << (8 * (t & 3));
        if (abase) {
            aid_tables();
            join_aid(true);
        }
        const double placed = clock();
        std::fprintf(stderr, "whole-pass program: room on the cards %.2f s, light files %.2f, trunk %.2f, word search %.2f (rows up %.2f, its file %.2f, scan up %.2f), second card %.2f\n", began - start, touched - began, trunk - touched, searched - trunk, rows_up - trunk, scanned - rows_up, searched - scanned, placed - searched);
        std::fprintf(stderr, "whole-pass program: reading began %.2f s before there was room, light files in after %.2f, %.1f GB of experts read ahead\n", began - reading->began, reading->light_at - reading->began, reading->warmed / 1e9);
    }

    std::future<void> experts_in;
    ~Program() {
        if (experts_in.valid()) experts_in.wait();
    }
    void finish() {
        if (!experts_in.valid()) return;
        const double from = clock();
        experts_in.get();
        for (Card* k : {&hub, &twin}) { k->here(); OK(hipDeviceSynchronize()); }
        std::fprintf(stderr, "whole-pass program: everything else waited %.2f s for the experts\n", clock() - from);
    }

    std::vector<int> aid_first = std::vector<int>(LAYERS + 1);
    std::vector<int32_t> ares = std::vector<int32_t>(LAYERS * NE, -1);
    std::vector<u32> has;
    uint8_t* abase = nullptr;
    std::vector<u32> aseat;
    u32* loc2 = nullptr;
    pp::Args* twin_tab = nullptr;
    pp::Run coming{};
    char* fetched = nullptr;
    bool with_aid = false;

    void make_room() {
        ares.assign(LAYERS * NE, -1);
        has = copies();
        const char* v = std::getenv("FORGE_QWEN_BLOCK");
        const size_t n = (size_t) aid_first.back(), per = v && std::atoi(v) <= 0 ? n : std::max<size_t>(((size_t) (v ? std::atoi(v) : 128) << 20) / BLOB, 2) - 1;
        int bus = -1;
        OK(hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, aid.dev));
        const uint64_t before = forge::room::card_room(bus).shared;
        std::vector<forge::room::SlotBlock> blocks;
        for (size_t at = 0; at < n; at += per) {
            const size_t slots = std::min(per, n - at);
            blocks.push_back({(uintptr_t) aid.get<uint8_t>((slots + 1) * BLOB, false), slots});
        }
        forge::room::Seating s = forge::room::seating(blocks, BLOB);
        if (s.seat.size() != n) quit("the RX 6600's memory lies too far apart");
        abase = (uint8_t*) s.base;
        aseat = std::move(s.seat);
        const uint64_t after = forge::room::card_room(bus).shared;
        std::fprintf(stderr, "whole-pass program: %zu copies on the RX 6600 in %zu blocks, %.0f of %.0f MiB in ordinary memory\n", n, blocks.size(), (after - std::min(after, before)) / 1048576.0, (n + blocks.size()) * BLOB / 1048576.0);
    }
    uint8_t* copy_at(int slot) const { return abase + (size_t) aseat[(size_t) slot] * BLOB; }

    void aid_tables() {
        const auto map = slurp(dir + "rmap.bin");
        std::vector<pp::Args> t = ptab;
        int32_t* res = aid.get<int32_t>(LAYERS * NE);
        std::vector<int32_t> seats = ares;
        for (int32_t& s : seats)
            if (s >= 0) s = (int32_t) aseat[(size_t) s];
        aid.put(res, seats.data(), seats.size() * 4);
        uint8_t* maps = aid.get<uint8_t>(map.size(), false);
        aid.put(maps, map.data(), map.size());
        for (int l = 0; l < LAYERS; ++l) {
            pp::Args& a = t[l];
            a.res = res + l * NE; a.base = abase; a.flag = (u32*) aid_flag; a.skip = 0x200u;
            a.wz = nullptr; a.zbytes = a.vn = 0; a.zseq = nullptr; a.zflag = nullptr; a.hzx = nullptr; a.hz = nullptr;
            if (l) a.map = maps + (size_t) (l - 1) * (256 * 2048 + 2048);
        }
        pp::Args* at = aid.get<pp::Args>(LAYERS + 1); aid.put(at, t.data(), sizeof(pp::Args) * (LAYERS + 1));
        pp::Run& s = coming;
        s = prun;
        s.tab = at; s.ctl = aid.get<lp::Ctl>(LAYERS * 8 + 16); s.err = aid.get<u32>(16); s.xq = aid.get<Q81>(2 * 8 * 64); s.hq = aid.get<Q81>(64 * 16);
        s.rec = aid.get<uint4>(65); s.w = aid.get<float>(64); s.lead = aid.get<int32_t>(16); s.pl = aid.get<float>(8 * 256); s.hotd = aid.get<u32>(32); s.dbg = aid.get<u32>(27 * 8);
        s.hotn = 32; s.s0 = pp::Q_BELL; s.s1 = LAYERS * 8 + s.s0; s.groups = 28;
        aid.here(); OK(hipDeviceSynchronize());
    }

    void join_aid(bool on) {
        if (on) {
            arun = coming;
            hub.put(loc2, has.data(), has.size() * 4);
        }
        for (int l = 0; l < LAYERS; ++l) {
            tab[l].loc2 = on ? loc2 + l * 8 : nullptr;
            tab[l].fpeer2 = on ? (const u32*) aid_flag : nullptr;
            for (int i = 0; i < 6; ++i) tab[l].bal[i] = on ? COST[i] : 0;
            ptab[l].skip = on ? 0x100u : 0u;
        }
        hub.put(hub_tab, tab.data(), sizeof(lp::Args) * 64);
        twin.put(twin_tab, ptab.data(), sizeof(pp::Args) * (LAYERS + 1));
        with_aid = on;
    }

    void empty_aid() {
        aid.here();
        OK(hipDeviceSynchronize());
        for (void* p : aid.got) OK(hipFree(p));
        aid.got.clear();
        aid.used = 0;
        abase = nullptr;
    }

    void fetch(const std::atomic<bool>& stop) {
        make_room();
        const auto at = expert_places();
        std::vector<int> held;
        for (int e = 0; e < LAYERS * NE; ++e)
            if (ares[e] >= 0) held.push_back(e);
        std::atomic<size_t> next{0};
        std::vector<std::future<void>> t;
        for (int i = 0; i < FETCHERS; ++i)
            t.push_back(std::async(std::launch::async, [&, i] {
                const WeightFile in(dir + "experts-gptq.gguf");
                char* b = fetched + (size_t) i * BLOB;
                for (size_t n; !stop && (n = next.fetch_add(1)) < held.size();) {
                    const int e = held[n];
                    for (int k = 0; k < 3; ++k) in.read(at[e / NE * 3 + k] + e % NE * PART[k], b + PART_AT[k], PART[k]);
                    aid.put(copy_at(ares[e]), b, BLOB);
                }
            }));
        for (auto& x : t) x.wait();
        for (auto& x : t) x.get();
        if (!stop) aid_tables();
    }

    std::vector<u32> copies() {
        size_t left = 0, all = 0;
        aid.here(); OK(hipMemGetInfo(&left, &all));
        const char* v = std::getenv("FORGE_QWEN_COPIES");
        const size_t spare = (size_t) 700 << 20, most = v ? (size_t) std::atoi(v) : 3200, n = std::min({most, left > spare ? (left - spare) / BLOB : 0, (size_t) LAYERS * NE});
        if (!n) quit("no room for copies on the RX 6600");
        const auto b = slurp(dir + "expert-profile.bin");
        const uint16_t* rank = (const uint16_t*) (b.data() + 24);
        std::vector<u32> has(LAYERS * 8);
        for (size_t i = 0; i < n; ++i) has[rank[2 * i] * 8 + (rank[2 * i + 1] >> 5)] |= 1u << (rank[2 * i + 1] & 31);
        int s = 0;
        for (int l = 0; l < LAYERS; ++l) {
            aid_first[l] = s;
            for (int e = 0; e < NE; ++e)
                if (has[l * 8 + (e >> 5)] >> (e & 31) & 1) ares[l * NE + e] = s++;
        }
        aid_first[LAYERS] = s;
        return has;
    }

    void stream_plan(int mb) {
        std::vector<lp::Seg> v;
        u32 at = 0;
        const u32 S = lp::NG * run.pfw;
        auto add = [&](const void* p, size_t n) { if (p) { v.push_back({(u64) p, at, (u32) n}); at += (u32) ((n + 4095) / 4096); } };
        const size_t HB = (size_t) 8192 * 176, R = 1408;
        add(tab[0].pk, (size_t) 8192 * 8 * lp::BB(LP_FK));
        add(tab[0].pv, (size_t) 2048 * 8 * lp::BB(LP_FV));
        for (int l = 0; l < LAYERS; ++l) {
            lp::Args& a = tab[l];
            a.sg0 = (int) v.size();
            u32* q = a.pfs;
            auto hc = [&](int k, int n, int dn, int up) {
                q[n] = at / S; add(a.hc[k].down, HB); add(a.hc[k].inj, 65536);
                q[dn] = at / S; add(a.hc[k].up, HB);
                q[up] = at / S;
            };
            hc(0, lp::P_N0, lp::P_D0, lp::P_U0);
            if (a.qsa) {
                q[lp::P_QA] = (at + 128) / S;
                add(a.w8 + 257 * 2048, (size_t) 640 * 2048);
                for (int k = 0; k < 16; ++k) add(a.q.wq + (size_t) k * 512 * R, 256 * R);
                add(a.q.wk, 512 * R); add(a.q.wv, 512 * R);
                q[lp::P_QP] = q[lp::P_QS] = q[lp::P_QT] = q[lp::P_QR] = q[lp::P_AT] = q[lp::P_MG] = at / S;
            } else {
                q[lp::P_QZ] = (at + 128) / S;
                add(a.wqkv, (size_t) (8192u - a.voff) * R);
                add(a.sh, (size_t) 1 << 20);
                q[lp::P_REC] = at / S;
            }
            q[lp::P_OUT] = (at + 170) / S; add(a.wout, (size_t) 4096 * R);
            hc(1, lp::P_N1, lp::P_D1, lp::P_U1);
            add(a.w8, (size_t) 512 << 10);
            q[lp::P_RT] = q[lp::P_BELL] = at / S;
            add(a.shg, 512 * R); add(a.shu, 512 * R); add(a.shd, (size_t) 4096 * 176);
            q[lp::P_GU] = q[lp::P_WAIT] = q[lp::P_DN] = q[lp::P_CB] = at / S;
        }
        lp::Args& a = tab[LAYERS];
        a.sg0 = (int) v.size();
        a.pfs[lp::P_N0] = at / S; add(a.hc[0].down, HB); add(a.hc[0].inj, 65536);
        a.pfs[lp::P_D0] = at / S; add(a.hc[0].up, HB);
        a.pfs[lp::P_U0] = at / S;
        add(searcher.plane, (size_t) searcher.rows * (search::DIMS / 4));
        v.push_back({0, at, 0});
        if (v.size() > 1024) quit("too many stream parts");
        for (int l = 0; l <= LAYERS; ++l) tab[l].pfe = at / S;
        lp::Seg* d = hub.get<lp::Seg>(1024);
        hub.put(d, v.data(), v.size() * sizeof(lp::Seg));
        run.seg = d;
        run.look = (u32) ((size_t) mb * 256 / S);
    }

    std::vector<u64> expert_places() const {
        std::ifstream f(dir + "pack-gptq/native_experts.txt");
        std::string line;
        std::vector<u64> at(LAYERS * 3);
        while (std::getline(f, line)) {
            int l, g, d; u64 off, bb, a, b, c;
            if (line[0] == '#' || std::sscanf(line.c_str(), "%d %d %d %llu %llu %llu %llu %llu", &l, &g, &d, &off, &bb, &a, &b, &c) != 8) continue;
            if (g != 23 || d != 12 || bb != BLOB) quit("expert format");
            at[l * 3] = a; at[l * 3 + 1] = b; at[l * 3 + 2] = c;
        }
        return at;
    }

    void load_experts(const std::vector<int32_t>& hres, const std::vector<int32_t>& tres, uint8_t* hbase, uint8_t* tbase, int per_hub, std::shared_future<void> light) {
        const auto at = expert_places();
        constexpr int SLOTS = 3, HANDS = 8, TILE = 16, PIECES = 3 * NE / TILE;
        const int cards = abase ? 3 : 2, per_twin = NE - per_hub;
        int most = 0;
        for (int l = 0; l < LAYERS; ++l) most = std::max(most, aid_first[l + 1] - aid_first[l]);
        const size_t room[3] = {(size_t) per_hub * BLOB, (size_t) per_twin * BLOB, (size_t) std::max(most, 1) * BLOB};
        struct Staging {
            char* at[SLOTS][3] = {};
            ~Staging() { for (auto& s : at) for (char* p : s) if (p) (void) hipHostFree(p); }
        } st;
        hub.here();
        for (auto& s : st.at)
            for (int c = 0; c < cards; ++c) OK(hipHostMalloc((void**) &s[c], room[c], hipHostMallocPortable));

        std::mutex door;
        std::condition_variable moved;
        std::exception_ptr wrong;
        std::vector<int> unread(LAYERS, PIECES), uncopied(LAYERS, cards);
        std::atomic<int> next{0};
        double copying[3] = {}, waiting[3] = {};
        const auto guarded = [&](auto&& work) {
            try {
                work();
            } catch (...) {
                std::lock_guard<std::mutex> hold(door);
                if (!wrong) wrong = std::current_exception();
                moved.notify_all();
            }
        };
        const auto wait_for = [&](auto&& ready) {
            std::unique_lock<std::mutex> hold(door);
            moved.wait(hold, [&] { return wrong || ready(); });
            return !wrong;
        };
        const auto finish = [&](int& count) {
            std::lock_guard<std::mutex> hold(door);
            if (!--count) moved.notify_all();
        };
        const auto read = [&] {
            light.get();
            ahead = false;
            WeightFile in(dir + "experts-gptq.gguf");
            std::vector<char> raw(TILE * PART[2]);
            for (int n; (n = next.fetch_add(1)) < LAYERS * PIECES;) {
                const int l = n / PIECES, k = n % PIECES % 3, first = n % PIECES / 3 * TILE;
                if (!wait_for([&] { return l < SLOTS || !uncopied[l - SLOTS]; })) return;
                in.read(at[l * 3 + k] + first * PART[k], raw.data(), TILE * PART[k]);
                char* const* to = st.at[l % SLOTS];
                for (int i = 0; i < TILE; ++i) {
                    const int e = l * NE + first + i;
                    const char* from = raw.data() + i * PART[k];
                    if (hres[e] >= 0) std::memcpy(to[0] + (size_t) (hres[e] - l * per_hub) * BLOB + PART_AT[k], from, PART[k]);
                    else std::memcpy(to[1] + (size_t) (tres[e] - l * per_twin) * BLOB + PART_AT[k], from, PART[k]);
                    if (ares[e] >= 0) std::memcpy(to[2] + (size_t) (ares[e] - aid_first[l]) * BLOB + PART_AT[k], from, PART[k]);
                }
                finish(unread[l]);
            }
        };
        const auto copy = [&](int c) {
            for (int l = 0; l < LAYERS; ++l) {
                const double from = clock();
                if (!wait_for([&] { return !unread[l]; })) return;
                const double ready = clock();
                const char* s = st.at[l % SLOTS][c];
                if (c == 0) hub.put(hbase + (size_t) l * room[0], s, room[0]);
                if (c == 1) twin.put(tbase + (size_t) l * room[1], s, room[1]);
                for (int i = aid_first[l], to; c == 2 && i < aid_first[l + 1]; i = to) {
                    for (to = i + 1; to < aid_first[l + 1] && aseat[(size_t) to] == aseat[(size_t) i] + (u32) (to - i);) ++to;
                    aid.put(copy_at(i), s + (size_t) (i - aid_first[l]) * BLOB, (size_t) (to - i) * BLOB);
                }
                waiting[c] += ready - from;
                copying[c] += clock() - ready;
                finish(uncopied[l]);
            }
        };
        const double from = clock();
        {
            std::vector<std::thread> t;
            for (int i = 0; i < HANDS; ++i) t.emplace_back([&] { guarded(read); });
            for (int c = 0; c < cards; ++c) t.emplace_back([&, c] { guarded([&] { copy(c); }); });
            for (auto& x : t) x.join();
        }
        if (wrong) std::rethrow_exception(wrong);
        std::fprintf(stderr, "whole-pass program: experts in %.2f s, each card copying and waiting for the disk: hub %.2f %.2f, twin %.2f %.2f, third %.2f %.2f\n", clock() - from, copying[0], waiting[0], copying[1], waiting[1], copying[2], waiting[2]);
    }


    void reset() {
        hub.here();
        for (auto [p, n] : state) OK(hipMemset(p, 0, n));
        for (const lp::Args& a : tab) {
            if (!a.qsa) continue;
            OK(hipMemcpy(a.q.table, home, (size_t) (BLOCKS + 32) * 4, hipMemcpyDeviceToDevice));
            OK(hipMemcpy(a.q.sblock, home, (size_t) SEATS * 4, hipMemcpyDeviceToDevice));
        }
        stand(0);
    }

    void seat(int blocks) {
        hub.here();
        const size_t n = (size_t) std::min(blocks, SEATS);
        for (int l = 3; n && l < LAYERS; l += 4) {
            const lp::Qsa& q = tab[l].q;
            OK(hipMemcpyAsync(q.kq, q.hkq, n * 2048, hipMemcpyHostToDevice, hub.q));
            OK(hipMemcpyAsync(q.vq, q.hvq, n * 2048, hipMemcpyHostToDevice, hub.q));
            OK(hipMemcpyAsync(q.ks, q.hks, n * 64, hipMemcpyHostToDevice, hub.q));
            OK(hipMemcpyAsync(q.vs, q.hvs, n * 64, hipMemcpyHostToDevice, hub.q));
        }
    }

    void stand(int position) {
        const int now[2] = {lp::STALE, position};
        hub.put(lgp, now, 8);
        ran = early = false;
    }

    void keep_words(int kept) {
        words[KEPT] = kept;
        words[KEPT + 1] = ran;
        words[KEPT + 2] = last;
    }

    void see() {
        if (sees) return;
        for (int l = 3; l < LAYERS; l += 4) tab[l].q.mtab = places;
        hub.put(hub_tab, tab.data(), sizeof(lp::Args) * 64);
        sees = true;
    }

    void plain(int from, int upto) {
        if (!sees || upto <= from) return;
        std::vector<int32_t> at((size_t) (upto - from) * AXES);
        for (size_t i = 0; i < at.size(); ++i) at[i] = from + (int32_t) (i / AXES);
        hub.put(places + (size_t) from * AXES, at.data(), at.size() * 4);
    }

    void keep_early(int kept) {
        keep_words(kept);
        early = true;
        _mm_sfence();
    }

    void load(int p0, int kept, int width, const u32* at) {
        if (!early) keep_words(kept);
        early = false;
        words[WIDTH] = width;
        for (int i = 0; i < B * AXES; ++i) words[PLACES + i] = at && i < width * AXES ? (int) at[i] : p0 + i / AXES;
        for (int t = 0; t < B; ++t) {
            const int n = p0 + t + 1;
            words[t * 4] = p0 + t;
            words[t * 4 + 1] = n;
            words[t * 4 + 2] = n / 4;
            words[t * 4 + 3] = std::min(n, 2048 + (n & 3));
        }
        *m.seq = 0;
        *m.flag = 0;
        if (aid_flag) *aid_flag = 0;
        *m.zseq = 0;
        *m.zflag = 0;
        *m.herr = 0;
        last = p0;
        ran = true;
        _mm_sfence();
    }

    void queue_keep() {
        const int* keep = step + KEPT;
        k_words<<<1, 64, 0, hub.q>>>(words, step, KEPT, KEPT + 3);
        k_conv_keep<<<dim3(32, 30), 256, 0, hub.q>>>(hist_tab, qkv_tab, keep);
        k_tail<<<dim3(3, 10), 128, 0, hub.q>>>(tail_tab, snap_tab, raw_tab, keep);
        k_count<<<1, 1, 0, hub.q>>>(lgp, keep);
    }

    void prepare() {
        if (with_aid) {
            aid.here();
            const auto& to = reinterpret_cast<const pa::Run&>(arun);
            pa::reset(to.ctl, to.err, LAYERS, aid.q);
        }
        twin.here();
        pp::reset(prun.ctl, prun.err, LAYERS, twin.q);
        hub.here();
        queue_keep();
        lp::reset(run.ctl, 64, hub.q);
        OK(hipGetLastError());
    }

    void submit(int most, int some, int* ids, float* values) {
        prun.tag = arun.tag = ((u32) ++wins & 0x3ffffu) * 64u;
        if (with_aid) {
            aid.here();
            const auto& to = reinterpret_cast<const pa::Run&>(arun);
            pa::launch(to, arun.groups, aid.q);
            OK(hipGetLastError());
            if (!held_back) (void) hipStreamQuery(aid.q);
        }
        twin.here();
        pp::launch(prun, 40, twin.q);
        OK(hipGetLastError());
        if (!held_back) (void) hipStreamQuery(twin.q);
        hub.here();
        k_words<<<1, 64, 0, hub.q>>>(words, step, 0, KEPT);
        if (sees) {
            k_words<<<1, 64, 0, hub.q>>>(words, step, PLACES, WORDS);
            k_place<<<1, 32, 0, hub.q>>>(step, places);
        }
        k_open<<<1, 32, 0, hub.q>>>(words, step, reinterpret_cast<u32*>(run.ctl + lp::P_STOP));
        k_embed<<<B * H / 256, 256, 0, hub.q>>>(emb_host, R);
        k_q81<<<B * 8, 256, 0, hub.q>>>(ple_host, px);
        lp::launch(run, hub.q);
        if (most > 0) searcher.find(head, tab[LAYERS].mixed, headq, most, some, ids, values, step + WIDTH);
        else if (most < 0) side::side_kernel<14, B, 16, 4><<<(V_ALL + 63) / 64, 256, 0, hub.q>>>(head, headq, logits, H, V_ALL);
        OK(hipGetLastError());
    }

    void note(bool on_hub, volatile u32* to, u32 key) {
        const Card& k = on_hub ? hub : twin;
        k.here();
        k_note<<<1, 32, 0, k.q>>>(to, key);
        OK(hipGetLastError());
        if (!held_back) (void) hipStreamQuery(k.q);
    }

    void settle(int kept) {
        keep_words(kept);
        _mm_sfence();
        ran = false;
        hub.here();
        queue_keep();
        lp::fold_all(hub_tab, LAYERS, lgp, hub.q);
        OK(hipGetLastError());
        (void) hipStreamQuery(hub.q);
    }
};
static std::unique_ptr<Program> program;
static std::unique_ptr<Searcher> guess;
static const uint8_t* guess_head = nullptr;
static Q81* guess_x = nullptr;

struct Loan {
    enum State { PARKED, FILLING, FILLED, ON, FAILED };
    const std::string file;
    std::mutex door;
    std::atomic<int> state{PARKED};
    std::atomic<bool> wanted{false}, stop{false}, leaving{false};
    bool seen = false, asked = false, away = false;
    std::string mark, said, said_mark;
    double since = 0;
    std::future<void> fill;
    std::thread watcher;

    explicit Loan(const char* f) : file(f) {
        listen();
        say("parked");
        watcher = std::thread([this] {
            for (; !leaving; std::this_thread::sleep_for(std::chrono::milliseconds(20))) look();
        });
    }
    ~Loan() {
        leaving = stop = true;
        watcher.join();
        if (fill.valid()) fill.wait();
    }

    void listen() {
        std::string word, name;
        std::ifstream f(file);
        if (f >> word) {
            f >> name;
            asked = word != "park";
            mark = name;
            seen = true;
        } else if (!seen) asked = true;
        wanted = asked && !away;
    }

    void say(const std::string& word) {
        said = word;
        said_mark = mark;
        const std::string to = file + ".state", fresh = to + ".tmp";
        std::ofstream(fresh) << word << (mark.empty() ? "" : " ") << mark << "\n";
        std::error_code bad;
        for (int i = 0; i < 25; ++i) {
            std::filesystem::rename(fresh, to, bad);
            if (!bad) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        said_mark = "-";
    }

    void begin() {
        stop = false;
        state = FILLING;
        since = clock();
        say("filling");
        fill = std::async(std::launch::async, [this] { program->fetch(stop); });
    }

    void leave(State to, const char* word) {
        try {
            program->empty_aid();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            to = FAILED;
            word = "failed";
        }
        since = clock();
        state = to;
        say(word);
    }

    void filled() {
        try {
            fill.get();
            if (stop || !wanted) return leave(PARKED, "parked");
            std::fprintf(stderr, "whole-pass program: the RX 6600 filled again in %.2f s\n", clock() - since);
            state = FILLED;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            leave(FAILED, "failed");
        }
    }

    void look() {
        const std::lock_guard<std::mutex> hold(door);
        listen();
        if (mark != said_mark) say(said);
        if (state == FILLING) {
            if (!wanted) stop = true;
            if (fill.wait_for(std::chrono::seconds(0)) == std::future_status::ready) filled();
        } else if (state == FILLED && !wanted) leave(PARKED, "parked");
        else if (state == PARKED && wanted) begin();
        else if (state == FAILED && !wanted) {
            state = PARKED;
            say("parked");
        } else if (state == FAILED && clock() - since > 15) begin();
    }

    void lend(bool on) {
        {
            const std::lock_guard<std::mutex> hold(door);
            away = on;
            wanted = asked && !away;
            if (on && state == FILLING) {
                stop = true;
                fill.wait();
                filled();
            }
            if (on && state == FILLED) leave(PARKED, "parked");
        }
        if (on) turn();
    }

    bool due() const { return state == ON ? !wanted : state == FILLED && wanted; }

    void turn() {
        const std::lock_guard<std::mutex> hold(door);
        if (!due()) return;
        const double from = clock();
        const bool on = state == FILLED;
        program->join_aid(on);
        if (on) {
            state = ON;
            say("on");
        } else leave(PARKED, "parked");
        std::fprintf(stderr, "whole-pass program: the RX 6600 %s in %.0f ms\n", on ? "joined" : "was given back", 1e3 * (clock() - from));
    }

    void drop() {
        const std::lock_guard<std::mutex> hold(door);
        if (state != ON) return;
        program->join_aid(false);
        leave(FAILED, "failed");
        std::fprintf(stderr, "whole-pass program: a pass was lost with the RX 6600 in it; it is tried again in 15 s\n");
    }
};
static std::unique_ptr<Loan> loan;

struct Rest {
    static constexpr int FIRST = 48, TRY = 16;
    static constexpr double SHORTEST = 1., LONGEST = 8., SLACK = .03;
    const bool on = [] {
        const char* v = std::getenv("FORGE_QWEN_REST");
        return !v || *v != '0';
    }();
    double with = 0, without = 0, until = 0, pause = SHORTEST;
    int seen = 0, turns = 0, rested = 0, passes = 0;
    bool resting = false, change = false;

    void timed(int rows, double spent) {
        if (!on || rows < 1 || spent <= 0 || (loan && loan->state != Loan::ON)) return;
        const double x = std::min(1e3 * spent / (3.9 + .53 * rows), 2.);
        ++passes;
        ++seen;
        rested += resting;
        double& mean = resting ? without : with;
        mean += (x - mean) / std::min(seen, 48);
        if (change) return;
        if (resting) change = seen >= TRY && clock() >= until;
        else if (!without) change = seen >= FIRST;
        else if (seen >= TRY) {
            change = with > without + SLACK;
            if (!change && seen >= 4 * TRY) pause = SHORTEST;
        }
    }
    bool due() const { return change; }
    void turn() {
        change = false;
        resting = !resting;
        program->join_aid(!resting);
        seen = 0;
        ++turns;
        if (!resting) return;
        const bool learning = !without;
        until = learning ? 0. : clock() + pause;
        if (!learning) pause = std::min(2 * pause, LONGEST);
    }
    void fresh() {
        change = resting = false;
        seen = 0;
        with = 0;
    }
};
static Rest rest;

std::shared_ptr<void> start(const std::string& folder) {
    const char* v = std::getenv("FORGE_EARLY_READS");
    if ((v && *v == '0') || !holds(folder)) return nullptr;
    dir = folder + "/";
    const auto reading = std::make_shared<Early>();
    under_way = reading;
    return reading;
}
bool holds(const std::string& folder) { return std::filesystem::exists(folder + "/pack-gptq/native_experts.txt"); }
void open(int hub_device, int twin_device, int aid_device, hipStream_t hub_queue, hipStream_t twin_queue, hipStream_t aid_queue, const std::string& folder) {
    if (program) quit("already open");
    if (dir != folder + "/") dir = folder + "/";
    hub.dev = hub_device;
    twin.dev = twin_device;
    hub.q = hub_queue;
    twin.q = twin_queue;
    aid.dev = aid_device;
    aid.q = aid_queue;
    program = std::make_unique<Program>();
    program->fill();
    program->reset();
    pool = {};
    dense.clear();
    size_t left[2] = {}, all = 0;
    hub.here(); OK(hipMemGetInfo(&left[0], &all));
    twin.here(); OK(hipMemGetInfo(&left[1], &all));
    std::fprintf(stderr, "whole-pass program: hub %.2f GB, %.2f left, twin %.2f GB, %.2f left, %d positions\n", hub.used / 1e9, left[0] / 1e9, twin.used / 1e9, left[1] / 1e9, CELLS);
}
void finish() {
    if (!program || !program->experts_in.valid()) return;
    program->finish();
    if (aid.dev >= 0 && borrowed_by()) {
        loan = std::make_unique<Loan>(borrowed_by());
        std::fprintf(stderr, "whole-pass program: the RX 6600 is borrowed, its word is in %s\n", borrowed_by());
    } else if (aid.dev >= 0) std::fprintf(stderr, "whole-pass program: the RX 6600 holds copies of the %d busiest experts, %.2f GB\n", program->aid_first.back(), aid.used / 1e9);
}
void close() {
    if (rest.passes) std::fprintf(stderr, "whole-pass program: the RX 6600 sat out %d of %d passes, %d changes, last pace %.3f with it and %.3f without\n", rest.rested, rest.passes, rest.turns, rest.with, rest.without);
    loan.reset();
    program.reset();
    guess.reset();
    for (Card* k : {&hub, &twin, &aid}) {
        for (void* p : k->got) (void) hipFree(p);
        *k = {};
    }
    for (void* p : pinned) (void) hipHostFree(p);
    pinned.clear();
    on_hub.clear();
    hub_slabs = {};
}
float* words_in() { return program->emb_host; }
float* tables_in() { return program->ple_host; }
float* scores() { return program->logits; }
const std::vector<Part>& parts() { return program->parts; }
Layer layer(int l) {
    const lp::Args& a = program->tab[l];
    Layer x;
    if (a.qsa) {
        x.tail = a.q.tail;
        x.spare = a.q.dead;
        x.pooled_bytes = a.q.pooled;
        x.pooled_scale = a.q.pscale;
        x.k = a.q.hkq;
        x.v = a.q.hvq;
        x.k_scale = a.q.hks;
        x.v_scale = a.q.hvs;
        x.near_k = a.q.kq;
        x.near_v = a.q.vq;
        x.near_k_scale = a.q.ks;
        x.near_v_scale = a.q.vs;
        x.seat = a.q.table;
    } else {
        x.state = a.state;
        x.past = a.hist;
    }
    return x;
}
float* table_past() { return program->tab[1].phist; }
const void* weight(const std::string& name) {
    const auto it = on_hub.find(name);
    return it == on_hub.end() ? nullptr : it->second;
}
const void* twin_gate(int l) { return program->tab[l].qsa ? nullptr : program->ptab[l].wz; }
Experts experts(int card) { return {program->expert_base[card], program->slots[card].data(), card ? NE - HUB_EACH : HUB_EACH}; }
void tap(float* to, long long stride) {
    for (int l = 20; l <= 36; l += 4) {
        program->tab[l].tap = to + (size_t) (l - 20) / 4 * H;
        program->tab[l].tap_stride = stride;
    }
    hub.put(program->hub_tab, program->tab.data(), sizeof(lp::Args) * 64);
}
void reset() { program->reset(); }
void stand(int position) { program->stand(position); }
void seat(int blocks) { program->seat(blocks); }
int32_t* places() { return program->places; }
void keep_early(int kept) { program->keep_early(kept); }
void hold_back(bool on) { held_back = on; }
void prepare() { program->prepare(); }
void see() { program->see(); }
void plain(int from, int upto) { program->plain(from, upto); }
void load(int position, int kept, int width, const uint32_t* places) { program->load(position, kept, width, places); }
void draft_words(const std::vector<int>& words, const uint8_t* on_card) {
    guess = std::make_unique<Searcher>();
    guess->fill(WordScan(*word_scan, words), program->searcher.turn);
    word_scan.reset();
    guess_head = on_card;
    guess_x = hub.get<Q81>(8 * 64);
}
void draft_find(const float* rows, const float* look, const uint32_t* err, int most, int* ids, float* values, float* out) {
    guess->find_here(guess_head, rows, look, err, guess_x, most, ids, values, out);
    OK(hipGetLastError());
}
void submit(int most, int some, int* ids, float* values) { program->submit(most, some, ids, values); }
void note(bool on_hub, volatile uint32_t* to, uint32_t key) { program->note(on_hub, to, key); }
void settle(int kept) { program->settle(kept); }
bool aided() { return program && program->with_aid; }
bool due() { return (loan && loan->due()) || rest.due(); }
void turn() {
    if (loan && loan->due()) {
        rest.fresh();
        loan->turn();
    } else if (rest.due()) rest.turn();
}
void timed(int rows, double spent) {
    if (program && program->abase) rest.timed(rows, spent);
}
void drop() {
    if (!loan) return;
    rest.fresh();
    loan->drop();
}
void lend(bool on) { if (loan) loan->lend(on); }
bool borrows() { return loan != nullptr; }
bool lost() { return *program->m.herr != 0; }

}
#endif
