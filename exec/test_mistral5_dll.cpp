#include "../forge_paths.hpp"
#include "hip_mistral5_backend.cu"
#include "models/mistral5/cpu_cold_pool.hpp"
#include "../sched/noise.hpp"
#include "../core/cpu/chunk_lane.hpp"

#include <windows.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

using namespace forge;
using namespace forge::mistral;
using namespace forge::mistral::ops;
using namespace forge::mistral_dll;

namespace {

static_assert(std::is_same_v<decltype(&forge_hip_create), ForgeHipCreateFn>);
static_assert(std::is_same_v<decltype(&forge_hip_destroy), ForgeHipDestroyFn>);
static_assert(std::is_same_v<decltype(&forge_hip_forward), ForgeHipForwardFn>);
static_assert(std::is_same_v<decltype(&forge_hip_forward_taps), ForgeHipForwardTapsFn>);
static_assert(std::is_same_v<decltype(&forge_hip_forward_topk), ForgeHipForwardTopKFn>);
static_assert(std::is_same_v<decltype(&forge_hip_queue_ahead), ForgeHipQueueAheadFn>);
static_assert(std::is_same_v<decltype(&forge_hip_fire_topk), ForgeHipFireTopKFn>);
static_assert(std::is_same_v<decltype(&forge_hip_read_taps), ForgeHipReadTapsFn>);
static_assert(std::is_same_v<decltype(&forge_hip_push_taps), ForgeHipPushTapsFn>);
static_assert(std::is_same_v<decltype(&forge_hip_get_streams), ForgeHipGetStreamsFn>);
static_assert(std::is_same_v<decltype(&forge_hip_embed_raw), ForgeHipEmbedRawFn>);
static_assert(std::is_same_v<decltype(&forge_hip_commit_kv), ForgeHipCommitFn>);
static_assert(std::is_same_v<decltype(&forge_hip_info), ForgeHipInfoFn>);
static_assert(sizeof(ForgeHipInfo) == 64);
static_assert(std::is_same_v<decltype(&forge_hip_stats), ForgeHipStatsFn>);
static_assert(std::is_same_v<decltype(&forge_hip_show), ForgeHipShowFn>);
static_assert(std::is_same_v<decltype(&forge_hip_quiet), ForgeHipPlainFn>);
static_assert(std::is_same_v<decltype(&forge_hip_open_reader), ForgeHipPlainFn>);
static_assert(std::is_same_v<decltype(&forge_hip_close_reader), ForgeHipPlainFn>);

static_assert(std::is_same_v<decltype(&forge_drafter_create), ForgeDrafterCreateFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_destroy), ForgeDrafterDestroyFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_reset), ForgeDrafterResetFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_rewind), ForgeDrafterRewindFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_bind_runtime), ForgeDrafterBindRuntimeFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_ctx_put), ForgeDrafterCtxPutFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_ctx_put_peer), ForgeDrafterCtxPutPeerFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_draft), ForgeDrafterDraftFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_submit), ForgeDrafterSubmitFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_collect), ForgeDrafterCollectFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_pair), ForgeDrafterPairFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_head_add), ForgeDrafterHeadAddFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_info), ForgeDrafterInfoFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_stats), ForgeDrafterStatsFn>);

struct Rng {
    uint64_t s = 0x243f6a8885a308d3ull;
    uint32_t u() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 16);
    }
    int below(int n) { return static_cast<int>(u() % static_cast<uint32_t>(n)); }
    float f() { return static_cast<float>(u() & 0xFFFFFFu) / 16777216.f; }
    float n() {
        const double a = f() + 1e-9, b = f();
        return static_cast<float>(std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b));
    }
};

Rng g_rng;
int g_bad = 0;

void check_ok(const char* name, bool ok, const std::string& info = "") {
    if (!ok) ++g_bad;
    std::printf("%s %-56s %s\n", ok ? "ok  " : "FAIL", name, info.c_str());
    std::fflush(stdout);
}

void check_err(const char* name, double got_err, double limit, const std::string& info = "") {
    const bool ok = std::isfinite(got_err) && got_err <= limit;
    if (!ok) ++g_bad;
    std::printf("%s %-56s err=%.3g (limit %.3g) %s\n", ok ? "ok  " : "FAIL", name, got_err, limit, info.c_str());
    std::fflush(stdout);
}

u32 f32_to_bf16(float f) {
    u32 u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

float bf16_to_f32(u32 h) {
    const u32 u = h << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

double rel_err(const std::vector<float>& got, const std::vector<double>& want) {
    double top = 0.0, worst = 0.0;
    for (double w : want) top = std::max(top, std::fabs(w));
    top = std::max(top, 1e-12);
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]) / top);
    }
    return worst;
}

#if FORGE_M5_KV8
std::vector<u32> kv8_ik_pages(const std::vector<float>& x, int pages, const std::vector<u32>* pt = nullptr) {
    std::vector<u32> out(static_cast<size_t>(pages) * static_cast<size_t>(kIKPage), 0u);
    for (int pg = 0; pg < pages; ++pg) {
        const size_t phys = pt ? static_cast<size_t>((*pt)[static_cast<size_t>(pg)]) : static_cast<size_t>(pg);
        u32* base = out.data() + phys * static_cast<size_t>(kIKPage);
        for (int key = 0; key < 64; ++key) {
            const float* v = x.data() + (static_cast<size_t>(pg) * 64u + static_cast<size_t>(key)) * static_cast<size_t>(kIdxDim);
            u32 sw = 0u;
            for (int g = 0; g < kIdxDim / 32; ++g) {
                float m = 0.f;
                for (int d = 0; d < 32; ++d) m = std::max(m, std::fabs(v[g * 32 + d]));
                const float raw = m * (1.f / 448.f);
                u32 e = (std::bit_cast<u32>(raw) + 0x7FFFFFu) >> 23;
                e = e < 1u ? 1u : (e > 254u ? 254u : e);
                const float inv = raw > 0.f ? std::bit_cast<float>((254u - e) << 23) : 0.f;
                for (int d = 0; d < 32; ++d) {
                    const int dim = g * 32 + d;
                    uint8_t* dst = reinterpret_cast<uint8_t*>(base + static_cast<size_t>(dim >> 4) * 256u + static_cast<size_t>(key) * 4u);
                    dst[dim & 15] = static_cast<uint8_t>(m5_e4m3_code(v[dim] * inv));
                }
                sw |= e << (g * 8);
            }
            base[2048u + static_cast<size_t>(key)] = sw;
        }
    }
    return out;
}

float ik_page_at(const u32* pool, size_t phys, int d) {
    const u32* base = pool + (phys >> 6) * static_cast<size_t>(kIKPage);
    const size_t key = phys & 63u;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(base + static_cast<size_t>(d >> 4) * 256u + key * 4u);
    const int e = static_cast<int>((base[2048u + key] >> ((d >> 5) * 8)) & 255u);
    return m5_e4m3_raw(b[d & 15]) * std::ldexp(1.f, e - 119);
}

std::vector<u32> kv8_rows(const std::vector<float>& x, int rows, int dims) {
    const int stride = dims == kHeadDim ? kKRow : kIKRow;
    std::vector<u32> out(static_cast<size_t>(rows) * static_cast<size_t>(stride), 0u);
    for (int r = 0; r < rows; ++r) {
        uint8_t* b = reinterpret_cast<uint8_t*>(out.data() + static_cast<size_t>(r) * static_cast<size_t>(stride));
        const float* v = x.data() + static_cast<size_t>(r) * static_cast<size_t>(dims);
        for (int g = 0; g < dims / 32; ++g) {
            float m = 0.f;
            for (int d = 0; d < 32; ++d) m = std::max(m, std::fabs(v[g * 32 + d]));
            const float raw = m * (1.f / 448.f);
            u32 e = (std::bit_cast<u32>(raw) + 0x7FFFFFu) >> 23;
            e = e < 1u ? 1u : (e > 254u ? 254u : e);
            const float inv = raw > 0.f ? std::bit_cast<float>((254u - e) << 23) : 0.f;
            for (int d = 0; d < 32; ++d) b[g * 32 + d] = static_cast<uint8_t>(m5_e4m3_code(v[g * 32 + d] * inv));
            b[dims + g] = static_cast<uint8_t>(e);
        }
    }
    return out;
}

float fake_kv8(float x, float group_max) {
    const float raw = group_max * (1.f / 448.f);
    u32 e = (std::bit_cast<u32>(raw) + 0x7FFFFFu) >> 23;
    e = e < 1u ? 1u : (e > 254u ? 254u : e);
    const float sc = raw > 0.f ? std::bit_cast<float>(e << 23) : 0.f, inv = raw > 0.f ? std::bit_cast<float>((254u - e) << 23) : 0.f;
    const float c = std::fmin(std::fmax(x * inv, -448.f), 448.f) * (1.f / 256.f);
    uint16_t h = std::bit_cast<uint16_t>(static_cast<_Float16>(c));
    const uint16_t mag = static_cast<uint16_t>(h & 0x7FFFu);
    const uint16_t rnd = mag >= 0x3F00u ? static_cast<uint16_t>(0x3F00u) : static_cast<uint16_t>((mag + 0x3Fu + ((mag >> 7) & 1u)) & 0x7F80u);
    h = static_cast<uint16_t>((h & 0x8000u) | rnd);
    return bf16_to_f32(f32_to_bf16(static_cast<float>(std::bit_cast<_Float16>(h)) * 256.f * sc));
}
#endif

float pool_at(const u32* rows, size_t r, int d, int dims) {
#if FORGE_M5_KV8
    const uint8_t* b = reinterpret_cast<const uint8_t*>(rows + r * static_cast<size_t>(dims == kHeadDim ? kKRow : kIKRow));
    return m5_e4m3_raw(b[d]) * std::ldexp(1.f, static_cast<int>(b[dims + d / 32]) - 119);
#else
    const u32 w = rows[r * static_cast<size_t>(dims / 2) + static_cast<size_t>(d / 2)];
    return bf16_to_f32((d & 1) ? (w >> 16) : (w & 0xFFFFu));
#endif
}

std::vector<u32> pool_of(const std::vector<float>& x, int rows, int dims) {
#if FORGE_M5_KV8
    return kv8_rows(x, rows, dims);
#else
    std::vector<u32> out(static_cast<size_t>(rows) * static_cast<size_t>(dims / 2));
    for (size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(x[2 * i]) | (f32_to_bf16(x[2 * i + 1]) << 16);
    return out;
#endif
}

std::vector<u32> ik_pool_of(const std::vector<float>& x, int pages) {
#if FORGE_M5_KV8
    return kv8_ik_pages(x, pages);
#else
    return pool_of(x, pages * 64, kIdxDim);
#endif
}

std::string resolve_dll_path(int argc, char** argv) {
    if (argc >= 2 && argv[1][0]) return argv[1];
    char exe[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    return (std::filesystem::path(exe).parent_path() / "forge_hip_mistral5.dll").string();
}

void test_dll_abi_exports(const std::string& dll_path) {
    std::vector<DLL_DIRECTORY_COOKIE> cookies;
    for (const auto& dir : forge::hip_dirs()) {
        if (std::filesystem::exists(dir)) {
            if (DLL_DIRECTORY_COOKIE c = AddDllDirectory(dir.c_str())) cookies.push_back(c);
        }
    }
    const std::wstring wpath(dll_path.begin(), dll_path.end());
    HMODULE mod = LoadLibraryExW(wpath.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    check_ok("LoadLibraryExW forge_hip_mistral5.dll", mod != nullptr, mod ? dll_path : ("err=" + std::to_string(GetLastError())));
    if (!mod) {
        for (auto c : cookies) RemoveDllDirectory(c);
        return;
    }

    auto sym = [&](const char* name) { return GetProcAddress(mod, name); };
    const char* target_syms[] = {
        "forge_hip_create", "forge_hip_destroy", "forge_hip_forward", "forge_hip_forward_taps",
        "forge_hip_forward_topk", "forge_hip_queue_ahead", "forge_hip_fire_topk", "forge_hip_read_taps",
        "forge_hip_push_taps", "forge_hip_get_streams", "forge_hip_embed_raw", "forge_hip_commit_kv",
        "forge_hip_info", "forge_hip_stats", "forge_hip_prefill", "forge_hip_show",
        "forge_hip_quiet", "forge_hip_open_reader", "forge_hip_close_reader",
    };
    const char* drafter_syms[] = {
        "forge_drafter_create", "forge_drafter_destroy", "forge_drafter_reset", "forge_drafter_rewind",
        "forge_drafter_bind_runtime", "forge_drafter_ctx_put", "forge_drafter_ctx_put_peer", "forge_drafter_draft",
        "forge_drafter_submit", "forge_drafter_collect", "forge_drafter_pair", "forge_drafter_head_add",
        "forge_drafter_info", "forge_drafter_stats",
    };

    int missing_t = 0, missing_d = 0;
    for (const char* s : target_syms) {
        if (!sym(s)) {
            ++missing_t;
            std::printf("  missing target export: %s\n", s);
        }
    }
    for (const char* s : drafter_syms) {
        if (!sym(s)) {
            ++missing_d;
            std::printf("  missing drafter export: %s\n", s);
        }
    }
    check_ok("all 19 forge_hip_* exports present", missing_t == 0, "missing=" + std::to_string(missing_t));
    check_ok("all 14 forge_drafter_* exports present", missing_d == 0, "missing=" + std::to_string(missing_d));

    auto fn_create = reinterpret_cast<ForgeHipCreateFn>(sym("forge_hip_create"));
    auto fn_destroy = reinterpret_cast<ForgeHipDestroyFn>(sym("forge_hip_destroy"));
    auto fn_forward = reinterpret_cast<ForgeHipForwardFn>(sym("forge_hip_forward"));
    auto fn_fwd_taps = reinterpret_cast<ForgeHipForwardTapsFn>(sym("forge_hip_forward_taps"));
    auto fn_fwd_topk = reinterpret_cast<ForgeHipForwardTopKFn>(sym("forge_hip_forward_topk"));
    auto fn_qa = reinterpret_cast<ForgeHipQueueAheadFn>(sym("forge_hip_queue_ahead"));
    auto fn_fire = reinterpret_cast<ForgeHipFireTopKFn>(sym("forge_hip_fire_topk"));
    auto fn_rtaps = reinterpret_cast<ForgeHipReadTapsFn>(sym("forge_hip_read_taps"));
    auto fn_ptaps = reinterpret_cast<ForgeHipPushTapsFn>(sym("forge_hip_push_taps"));
    auto fn_streams = reinterpret_cast<ForgeHipGetStreamsFn>(sym("forge_hip_get_streams"));
    auto fn_embed = reinterpret_cast<ForgeHipEmbedRawFn>(sym("forge_hip_embed_raw"));
    auto fn_commit = reinterpret_cast<ForgeHipCommitFn>(sym("forge_hip_commit_kv"));
    auto fn_info = reinterpret_cast<ForgeHipInfoFn>(sym("forge_hip_info"));
    auto fn_stats = reinterpret_cast<ForgeHipStatsFn>(sym("forge_hip_stats"));

    auto fd_create = reinterpret_cast<ForgeDrafterCreateFn>(sym("forge_drafter_create"));
    auto fd_destroy = reinterpret_cast<ForgeDrafterDestroyFn>(sym("forge_drafter_destroy"));
    auto fd_info = reinterpret_cast<ForgeDrafterInfoFn>(sym("forge_drafter_info"));
    auto fd_stats = reinterpret_cast<ForgeDrafterStatsFn>(sym("forge_drafter_stats"));

    char err[256] = {};
    void* h = nullptr;
    const int rc_null_create = fn_create(nullptr, &h, err, sizeof(err));
    ForgeHipConfig bad_cfg{};
    bad_cfg.hub_pack = "Z:/nonexistent/dense_hub.pack";
    bad_cfg.twin_pack = "Z:/nonexistent/dense_twin.pack";
    bad_cfg.model_dir = "Z:/nonexistent";
    bad_cfg.layers = 40;
    bad_cfg.ctx = 4096;
    const int rc_miss_create = fn_create(&bad_cfg, &h, err, sizeof(err));
    fn_destroy(nullptr);
    ForgeHipInfo info{};
    ForgeHipStats st{};
    const bool null_ok =
        rc_null_create != 0 &&
        rc_miss_create != 0 && h == nullptr && err[0] != '\0' &&
        fn_forward(nullptr, nullptr, nullptr, err, sizeof(err)) != 0 &&
        fn_fwd_taps(nullptr, nullptr, nullptr, nullptr, err, sizeof(err)) != 0 &&
        fn_fwd_topk(nullptr, nullptr, nullptr, 1, nullptr, err, sizeof(err)) != 0 &&
        fn_qa(nullptr, 0, 1, 1, 1, 0, 0, nullptr, 1, err, sizeof(err)) != 0 &&
        fn_fire(nullptr, nullptr, nullptr, 1, err, sizeof(err)) != 0 &&
        fn_rtaps(nullptr, nullptr, 0, nullptr, err, sizeof(err)) != 0 &&
        fn_ptaps(nullptr, nullptr, 0, nullptr, nullptr, 0, err, sizeof(err)) != 0 &&
        fn_streams(nullptr, nullptr, nullptr, nullptr) != 0 &&
        fn_embed(nullptr, 0, nullptr, err, sizeof(err)) != 0 &&
        fn_commit(nullptr, nullptr, err, sizeof(err)) != 0 &&
        fn_info(nullptr, &info) != 0 &&
        fn_stats(nullptr, &st) != 0 &&
        reinterpret_cast<ForgeHipShowFn>(sym("forge_hip_show"))(nullptr, 0, nullptr, nullptr, err, sizeof(err)) != 0 &&
        reinterpret_cast<ForgeHipPlainFn>(sym("forge_hip_quiet"))(nullptr, err, sizeof(err)) != 0 &&
        reinterpret_cast<ForgeHipPlainFn>(sym("forge_hip_open_reader"))(nullptr, err, sizeof(err)) != 0 &&
        reinterpret_cast<ForgeHipPlainFn>(sym("forge_hip_close_reader"))(nullptr, err, sizeof(err)) != 0;
    check_ok("forge_hip_* null-arg & missing-pack fail closed", null_ok, err);

    ForgeDrafterInfo dinfo{};
    ForgeDrafterStats dst{};
    void* dh = nullptr;
    err[0] = '\0';
    const bool d_ok = fd_create(nullptr, &dh, err, sizeof(err)) != 0 && dh == nullptr && err[0] != '\0' &&
                      fd_info(nullptr, &dinfo) != 0 && fd_stats(nullptr, &dst) != 0;
    fd_destroy(nullptr);
    check_ok("forge_drafter_* stubs fail closed cleanly", d_ok, err);

    FreeLibrary(mod);
    for (auto c : cookies) RemoveDllDirectory(c);
}

bool g_whole = false;
int g_booked = 0;
forge::steps::Board g_board;

template <int B> bool run_booked(forge::steps::Book& book, uint64_t seed) {
    book.close();
    uint32_t late = 0;
    const forge::steps::Step* const steps = book.steps.data();
    const uint32_t mains = book.mains, count = static_cast<uint32_t>(book.steps.size());
    lanes::run(3, 256, [&] { k_pass_m5<B>(reinterpret_cast<const u32*>(steps), reinterpret_cast<u32*>(&g_board), nullptr, &late, mains, 0u, count); }, seed);
    bool clean = late == 0 && g_board.front[0] == 0 && g_board.front[1] == 0 && g_board.left == 0 && g_board.stop == 0;
    for (uint32_t i = 0; i < count; ++i) clean = clean && g_board.done[i * forge::steps::kLine] == 0 && g_board.done[i * forge::steps::kLine + 1] == 0;
    book.clear();
    return clean;
}
template <int B, class Fill> bool book_one(uint64_t seed, int blocks, int threads, const void* kernel, Fill&& fill) {
    for (const Known& k : known_kernels<B>())
        if (k.kernel == kernel) {
            forge::steps::Book book;
            book.add(k.op, blocks, step_jobs(k.op, blocks, threads, B), fill);
            ++g_booked;
            if (!run_booked<B>(book, seed)) check_ok("a whole pass leaves its board clean", false);
            return true;
        }
    return false;
}
template <class... A> void launch(uint64_t seed, int blocks, int threads, void (*kernel)(A...), std::type_identity_t<A>... args) {
    const void* const at = reinterpret_cast<const void*>(kernel);
    const auto fill = [&](unsigned char* to) { forge::steps::Args<void(A...)>::pack(to, args...); };
    if (g_whole && (book_one<forge::mistral_dll::kSubBatch>(seed, blocks, threads, at, fill) || book_one<1>(seed, blocks, threads, at, fill))) return;
    lanes::run(blocks, threads, [&] { kernel(args...); }, seed);
}

struct Span {
    void* at;
    size_t bytes;
};
template <class T> Span span_of(std::vector<T>& v) { return {v.data(), v.size() * sizeof(T)}; }
template <class F> void same_both_ways(const char* name, const std::vector<Span>& outs, F&& run) {
    const auto look = [&] {
        std::vector<std::vector<uint8_t>> all;
        for (const Span& s : outs) all.emplace_back(static_cast<uint8_t*>(s.at), static_cast<uint8_t*>(s.at) + s.bytes);
        return all;
    };
    const auto before = look();
    g_whole = false;
    run();
    const auto plain = look();
    for (size_t i = 0; i < outs.size(); ++i) std::memcpy(outs[i].at, before[i].data(), outs[i].bytes);
    const int booked = g_booked;
    g_whole = true;
    run();
    g_whole = false;
    check_ok(name, g_booked > booked && plain != before && look() == plain);
}

template <int B> void test_booked_steps() {
    using namespace forge::ops;
    const size_t rows = B;
    const auto floats = [](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = g_rng.n() * scale;
        return v;
    };
    std::vector<float> x0 = floats(rows * kDim, 1.f), R(rows * kStreams * kDim, 0.f), g = floats(kDim, 0.2f);
    same_both_ways("booked: the residual starts", {span_of(R)}, [&] { launch(701, B, 256, k_rinit_m5, R.data(), x0.data(), kDim, B); });
    for (float& v : R) v = g_rng.n();

    constexpr int COLS = 1024, ROWS = 192, TAIL = 4;
    std::vector<u32> w((static_cast<size_t>(ROWS) + TAIL) * COLS / 2 + 65536);
    for (u32& v : w) v = (g_rng.u() ^ (g_rng.u() << 16)) & 0x3F7F3F7Fu;
    const LaneRows at = lane_rows(Grid::Fp6, ROWS, COLS, TAIL);
    for (size_t i = at.step / 4; i < at.tail / 4; ++i) w[i] = 0x01000201u;
    std::vector<float> y(rows * ROWS, 0.f), y2(rows * TAIL, 0.f);
    const int groups = lane_groups(ROWS, TAIL);
    same_both_ways("booked: lanes of eight waves", {span_of(y), span_of(y2)}, [&] {
        launch(702, groups, 256, k_lane_rows<Grid::Fp6, B, 8>, w.data(), x0.data(), y.data(), y2.data(), ROWS, COLS, kDim, ROWS, ROWS, TAIL, B, TAIL, 0, kRelu2Clamp);
    });
    std::fill(y.begin(), y.end(), 0.f);
    std::fill(y2.begin(), y2.end(), 0.f);
    for (const int cols : {1536, 768}) {
        const LaneRows thin = lane_rows(Grid::Fp6, ROWS, cols);
        for (size_t i = 0; i < w.size(); ++i) w[i] = i >= thin.step / 4 ? 0x01000201u : w[i];
        std::vector<float> two(rows * ROWS, 0.f), eight(rows * ROWS, 0.f);
        lanes::run(groups - TAIL, 64, [&] { k_lane_rows<Grid::Fp6, B, 2>(w.data(), x0.data(), two.data(), two.data(), ROWS, cols, kDim, ROWS, ROWS, 0, B, 0, 1, kRelu2Clamp); }, 703);
        same_both_ways("booked: thin lanes shared by eight waves", {span_of(eight)}, [&] {
            launch(703, groups - TAIL, 256, k_lane_rows<Grid::Fp6, B, 8>, w.data(), x0.data(), eight.data(), eight.data(), ROWS, cols, kDim, ROWS, ROWS, 0, B, 0, 1, kRelu2Clamp);
        });
        float off = 0.f, most = 0.f;
        for (size_t i = 0; i < two.size(); ++i) {
            off = std::max(off, std::fabs(two[i] - eight[i]));
            most = std::max(most, std::fabs(two[i]));
        }
        check_ok("thin lanes: eight waves agree with two", most > 0.f && off <= most * 1e-4f);
    }
    y[0] = y[1] = 1.f;
    same_both_ways("booked: the link kept awake", {span_of(y)}, [&] {
        launch(725, 1, 32, k_nudge_m5, reinterpret_cast<u32*>(y.data()), reinterpret_cast<u32*>(y.data() + 1), 3u, 700u);
    });

    std::vector<u32> w8((static_cast<size_t>(ROWS) + TAIL) * COLS / 2 + 65536);
    for (u32& v : w8) v = (g_rng.u() ^ (g_rng.u() << 16)) & 0xBFBFBFBFu;
    const LaneRows at8 = lane_rows(Grid::Fp8, ROWS, COLS, TAIL);
    for (size_t i = at8.step / 4; i < at8.tail / 4; ++i) w8[i] = 0x01000201u;
    std::fill(y.begin(), y.end(), 0.f);
    std::fill(y2.begin(), y2.end(), 0.f);
    same_both_ways("booked: eight-bit lanes of eight waves", {span_of(y), span_of(y2)}, [&] {
        launch(720, groups, 256, k_lane_rows<Grid::Fp8, B, 8>, w8.data(), x0.data(), y.data(), y2.data(), ROWS, COLS, kDim, ROWS, ROWS, TAIL, B, TAIL, 0, kRelu2Clamp);
    });

    std::vector<float> n1(rows * 128, 0.f), gate(rows * kExperts, 0.f), low(rows * 4, 0.f), bias = floats(kExperts, 0.1f), one(rows, 1.f), weight(rows * kTopK, 0.f);
    same_both_ways("booked: a plain norm", {span_of(n1)}, [&] { launch(704, B, 256, k_ln_m5, x0.data(), n1.data(), g.data(), g.data(), 128, B, kDim, 128, kIdxEps); });
    std::vector<u32> bf(static_cast<size_t>(132) * kDim / 2);
    for (u32& v : bf) v = (g_rng.u() ^ (g_rng.u() << 16)) & 0xBC7FBC7Fu;
    std::vector<float> two(rows * 132, 0.f);
    same_both_ways("booked: two half-float products", {span_of(two)}, [&] {
        launch(705, 33, 128, k_gemv_bf16_dual_m5, bf.data(), bf.data() + 128 * kDim / 2, x0.data(), two.data(), two.data(), 128, 4, kDim, B, kDim, 132, 0, 132, 128);
    });
    for (float& v : gate) v = g_rng.n();
    std::vector<u32> pick(rows * kTopK, 0u);
    same_both_ways("booked: the router's choice", {span_of(pick), span_of(weight)}, [&] {
        launch(706, B, 32, k_route<kExperts, kTopK, 1, kRouteRows, Score::Sigmoid>, gate.data(), one.data(), bias.data(), pick.data(), weight.data());
    });
    const int n_pick = B * kTopK, n_lat = B * kLatent, n_wire = 2 * n_pick + n_lat;
    std::vector<float> lat = floats(static_cast<size_t>(n_lat), 1.f), lat_h(lat.size(), 0.f), weight_h(weight.size(), 0.f);
    std::vector<u32> wire(static_cast<size_t>(n_wire), 0u), pick_h(pick.size(), 0u), flag(1, 0u);
    const auto words = [](std::vector<float>& v) { return reinterpret_cast<u32*>(v.data()); };
    same_both_ways("booked: the route packed for the others", {span_of(wire), span_of(pick_h), span_of(weight_h), span_of(lat_h), span_of(flag)}, [&] {
        launch(707, 1, 256, k_pack_and_stage_moe_in_m5, pick.data(), words(weight), words(lat), wire.data(), pick_h.data(), words(weight_h), words(lat_h), flag.data(), n_pick, n_lat, 9u);
    });
    std::vector<u32> pick_t(pick.size(), 0u);
    std::vector<float> weight_t(weight.size(), 0.f), lat_t(lat.size(), 0.f);
    same_both_ways("booked: the route unpacked", {span_of(pick_t), span_of(weight_t), span_of(lat_t)}, [&] {
        launch(708, (n_wire + 255) / 256, 256, k_unpack_moe_in_m5, wire.data(), pick_t.data(), words(weight_t), words(lat_t), n_pick, n_lat);
    });
    std::fill(lat_t.begin(), lat_t.end(), 0.f);
    same_both_ways("booked: the route taken from the host", {span_of(lat_t)}, [&] {
        launch(709, (n_lat + 255) / 256, 256, k_take_route_m5, pick.data(), words(weight), words(lat), pick_t.data(), words(weight_t), words(lat_t), n_pick, n_lat);
    });
    std::vector<u32> spliced(rows * 1408, 0u);
    std::vector<float> parts = floats(rows * 704, 1.f);
    same_both_ways("booked: the other card's heads put in place", {span_of(spliced)}, [&] { launch(710, B, 256, k_splice_gdp_m5, words(parts), spliced.data(), 704, 1408, 704, B); });
    std::fill(spliced.begin(), spliced.end(), 7u);
    same_both_ways("booked: words copied", {span_of(spliced)}, [&] { launch(711, 3, 256, k_copy_u32_m5, words(parts), spliced.data(), 700); });
    same_both_ways("booked: words cleared", {span_of(spliced)}, [&] { launch(712, 1, 32, k_zero_f32_m5, reinterpret_cast<float*>(spliced.data()), 40); });
    same_both_ways("booked: a flag set", {span_of(flag)}, [&] { launch(713, 1, 32, k_set_flag_m5, flag.data(), 77u); });

    using Shape = M5ExpertShape;
    constexpr int CALLS = 5;
    PlanHead head{CALLS, 0, 0, 0};
    std::vector<PlaneCall> plan(CALLS);
    for (int i = 0; i < CALLS; ++i) plan[static_cast<size_t>(i)] = {static_cast<u32>(i), static_cast<u32>(i), static_cast<u32>(i), B == 1 ? 1u : 1u + static_cast<u32>(g_rng.below(15))};
    std::vector<u32> pool_a(CALLS * (Shape::A_BYTES / 4)), pool_b(CALLS * (Shape::B_BYTES / 4)), XF(rows * kLatent / 4);
    for (u32& v : pool_a) v = (g_rng.u() ^ (g_rng.u() << 16)) & 0x77777777u;
    for (u32& v : pool_b) v = g_rng.u() ^ (g_rng.u() << 16);
    for (u32& v : XF) v = g_rng.u() ^ (g_rng.u() << 16);
    std::vector<float> sums = floats(rows * kLatent / 32, 10.f), xn(rows, 0.01f), hid(static_cast<size_t>(CALLS) * rows * kExpHidden, 0.f);
    same_both_ways("booked: the up half", {span_of(hid)}, [&] {
        launch(714, plane_up_coal_jobs<Shape, CALLS>(), 256, k_plane_up_coal<Shape, B>, &head, plan.data(), pool_a.data(), pool_b.data(), XF.data(), sums.data(), xn.data(), hid.data());
    });

    std::vector<float> R1(R.size(), 0.f), xa(rows * kDim, 0.f), xb(rows * kDim, 0.f), taps(rows * kNumTaps * kDim, 0.f);
    lanes::run(B, 256, [&] { k_rinit_m5(R1.data(), x0.data(), kDim, B); }, 715);
    lanes::run(B, 256, [&] { k_read_m5(R1.data(), xa.data(), g.data(), xa.data(), g.data(), 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, kDim, B, 0, kNormEps); }, 716);
    lanes::run(B, 256, [&] { k_turn_m5(R1.data(), xa.data(), xa.data(), xb.data(), g.data(), xb.data(), g.data(), 0.3f, 0.7f, 1.1f, 0.99f, 0.95f, 0.91f, 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, B, 0, 0, kNormEps); }, 717);
    lanes::run(B, 256, [&] { k_capture_tap_m5(R1.data(), taps.data(), 1, B, 0.7f, 0.1f, 0.2f); }, 718);
    std::vector<float> R2(R.size(), 0.f), xa2(xa.size(), 0.f), xb2(xb.size(), 0.f), taps2(taps.size(), 0.f);
    forge::steps::Book book;
    const auto known = known_kernels<B>();
    const auto add = [&]<class... A>(int rank, int blocks, void (*kernel)(A...), std::type_identity_t<A>... args) {
        book.slot = rank;
        for (const Known& k : known)
            if (k.kernel == reinterpret_cast<const void*>(kernel)) book.add(k.op, blocks, step_jobs(k.op, blocks, 256, B), [&](unsigned char* to) { forge::steps::Args<void(A...)>::pack(to, args...); });
    };
    add(0, B, k_rinit_m5, R2.data(), x0.data(), kDim, B);
    const auto top = book.after;
    add(5, B, k_read_m5, R2.data(), xa2.data(), g.data(), xa2.data(), g.data(), 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, kDim, B, 0, kNormEps);
    const auto had = book.after;
    book.after = top;
    book.aside = true;
    add(2, 3, k_copy_u32_m5, words(parts), spliced.data(), 700);
    book.aside = false;
    book.after.push_back(had[0]);
    add(7, B, k_turn_m5, R2.data(), xa2.data(), xa2.data(), xb2.data(), g.data(), xb2.data(), g.data(), 0.3f, 0.7f, 1.1f, 0.99f, 0.95f, 0.91f, 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, B, 0, 0, kNormEps);
    add(8, B, k_capture_tap_m5, R2.data(), taps2.data(), 1, B, 0.7f, 0.1f, 0.2f);
    const bool clean = run_booked<B>(book, 719);
    check_ok("booked: five steps in one launch give the bytes of five launches", clean && R1 == R2 && xa == xa2 && xb == xb2 && taps == taps2);

    std::vector<u32> halved(spliced.size(), 7u);
    forge::steps::Book cut_up;
    cut_up.slot = 2;
    for (const Known& k : known)
        if (k.kernel == reinterpret_cast<const void*>(&k_copy_u32_m5)) cut_up.split(k.op, 3, 3, 1, 7, [&](unsigned char* to) { forge::steps::Args<decltype(k_copy_u32_m5)>::pack(to, words(parts), halved.data(), 700); });
    const bool ends = cut_up.after.size() == 2 && cut_up.steps.size() == 2;
    const bool left = run_booked<B>(cut_up, 720);
    check_ok("booked: one step done in two turns", ends && left && halved == spliced);

    std::vector<float> scaled(rows * kDim, 0.f);
    same_both_ways("booked: a plain scale", {span_of(scaled)}, [&] { launch(721, B, 256, k_rms_m5, x0.data(), scaled.data(), g.data(), kDim, B, kDim, kDim, kNormEps); });
    if constexpr (B == 1) {
        std::vector<float> sum = floats(kDim, 1.f);
        const std::vector<float> from = sum;
        same_both_ways("booked: two parts added", {span_of(sum)}, [&] {
            sum = from;
            launch(722, 3, 256, k_add_m5, sum.data(), x0.data(), g.data(), kDim);
        });
        constexpr int HOT = 1500;
        std::vector<float> logits = floats(HOT, 2.f), word(kDim, 0.f);
        std::vector<u32> ids(HOT), table(static_cast<size_t>(HOT) * kDim / 2), res(4, 0u), told(1, 0u);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<u32>(3 * i + 7);
        for (u32& v : table) v = f32_to_bf16(g_rng.n()) | (f32_to_bf16(g_rng.n()) << 16);
        const int best = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        float second = -1.0e9f;
        for (int i = 0; i < HOT; ++i)
            if (i != best) second = std::max(second, logits[static_cast<size_t>(i)]);
        const float lead = logits[static_cast<size_t>(best)] - second;
        for (const float inv_t : {0.f, 1.f})
            same_both_ways("booked: the drafted word", {span_of(word), span_of(res), span_of(told)}, [&] {
                launch(723, 1, 256, k_hot_pick_m5, logits.data(), ids.data(), table.data(), word.data(), res.data(), HOT, 5u, 6u, 9u, inv_t, -30.f, inv_t > 0.f ? 1 : 0, told.data(), 77u, nullptr, 0.f);
            });
        for (const bool go_on : {true, false}) {
            std::vector<float> later(kDim, 0.f), more(kDim, 0.f);
            std::vector<u32> got(8, 0u), rung(1, 0u);
            const float bar = go_on ? lead * 0.5f : lead * 2.f;
            add(0, 1, k_hot_pick_m5, logits.data(), ids.data(), table.data(), word.data(), got.data(), HOT, 5u, 6u, 9u, 0.f, -30.f, 0, rung.data(), 41u, &g_board.stop, bar);
            const auto picked = book.after;
            book.guard = true;
            add(100, 1, k_rms_m5, word.data(), later.data(), g.data(), kDim, 1, kDim, kDim, kNormEps);
            const auto one_side = book.after;
            book.after = picked;
            add(100, 3, k_copy_u32_m5, words(x0), reinterpret_cast<u32*>(more.data()), kDim);
            book.guard = false;
            book.after.push_back(one_side[0]);
            add(101, 3, k_add_m5, later.data(), more.data(), g.data(), kDim);
            add(102, 1, k_hot_pick_m5, logits.data(), ids.data(), table.data(), word.data(), got.data() + 4, HOT, 5u, 6u, 9u, 0.f, -30.f, 0, rung.data(), 41u, nullptr, 0.f);
            const bool neat = run_booked<1>(book, 724);
            const bool ran = std::any_of(later.begin(), later.end(), [](float v) { return v != 0.f; }) && got[4] == ids[static_cast<size_t>(best)];
            check_ok(go_on ? "booked: a sure word lets the next one be drafted" : "booked: an unsure word ends the draft at once",
                     neat && rung[0] == 41u && got[0] == ids[static_cast<size_t>(best)] && ran == go_on && (go_on || got[4] == 0u));
        }
    }
}

void test_paged_dsa_and_tree_masking() {
    constexpr int AR = 4, CL = 2050, CAP = CL + AR, TOPK = 2048, NPAGES = 40;
    std::vector<u32> pt(NPAGES);
    for (int i = 0; i < NPAGES; ++i) pt[static_cast<size_t>(i)] = static_cast<u32>(NPAGES - 1 - i);

    const size_t pool_toks = static_cast<size_t>(NPAGES) * 64u;
    std::vector<float> kf(pool_toks * 256u, 0.f), vf(pool_toks * 256u, 0.f), ikf(pool_toks * 128u, 0.f);
    for (int lp = 0; lp < CL; ++lp) {
        const size_t phys = static_cast<size_t>(pt[static_cast<size_t>(lp >> 6)]) * 64u + static_cast<size_t>(lp & 63);
        for (int d = 0; d < 256; ++d) {
            kf[phys * 256u + static_cast<size_t>(d)] = g_rng.n() * 0.4f;
            vf[phys * 256u + static_cast<size_t>(d)] = g_rng.n() * 0.4f;
        }
        for (int d = 0; d < 128; ++d) ikf[phys * 128u + static_cast<size_t>(d)] = g_rng.n() * 0.4f;
    }
    std::vector<u32> poolK = pool_of(kf, static_cast<int>(pool_toks), kHeadDim), poolV = pool_of(vf, static_cast<int>(pool_toks), kHeadDim), poolIK = ik_pool_of(ikf, NPAGES);
    std::vector<u32> curK(AR * kKRow, 0), curV(AR * kKRow, 0), curIK(AR * kIKRow, 0);

    std::vector<float> q(AR * 4096), kv(AR * 512), iqv(AR * 512), ikwv(AR * 132), scores(AR * CAP, 0.f), out(AR * 4096, 0.f);
    std::vector<int> ws(AR, -1), sel(AR * TOPK, 0), nsel(AR, 0);
    std::vector<u32> anc = {0b0001u, 0b0011u, 0b0101u, 0b1011u};
    for (float& v : q) v = g_rng.n() * 0.3f;
    for (float& v : kv) v = g_rng.n() * 0.3f;
    for (float& v : iqv) v = g_rng.n() * 0.3f;
    for (float& v : ikwv) v = g_rng.n() * 0.3f;

    launch(101, AR, 256, k_kvstore_paged_m5, kv.data(), ikwv.data(), curK.data(), curV.data(), curIK.data(), poolK.data(), poolV.data(), poolIK.data(), ws.data(), AR, 512, 132, kHeadDim, kIdxDim);
    const int gx = (CL + AR + 255) / 256;
    launch(102, AR * gx, 256, k_idx_score_paged_m5, iqv.data(), ikwv.data() + 128, poolIK.data(), curIK.data(), pt.data(), anc.data(), scores.data(), AR, CL, 512, 132, CAP, gx, kIdxWScale);
    launch(103, AR, 256, k_idx_select_paged_m5, scores.data(), anc.data(), sel.data(), nsel.data(), AR, CL, CAP, TOPK);
    launch(104, AR * kAttnHeads, 256, k_attn_paged_m5, q.data(), poolK.data(), poolV.data(), curK.data(), curV.data(), pt.data(), sel.data(), nsel.data(), out.data(), AR, CL, 4096, 4096, TOPK, kAttnHeads, kAttnScale);

    int leaked = 0;
    for (int y = 0; y < AR; ++y) {
        for (int s = 0; s < nsel[static_cast<size_t>(y)]; ++s) {
            const int jp = sel[static_cast<size_t>(y) * TOPK + static_cast<size_t>(s)];
            if (jp >= CL && (((anc[static_cast<size_t>(y)] >> (jp - CL)) & 1u) == 0u)) ++leaked;
        }
    }
    check_ok("paged DSA tree masking (no non-ancestor selected)", leaked == 0 && nsel[0] == TOPK && nsel[3] == TOPK,
             "leaked=" + std::to_string(leaked));

    std::vector<double> wout(AR * 4096, 0.0);
    for (int y = 0; y < AR; ++y) {
        for (int h = 0; h < kAttnHeads; ++h) {
            std::vector<double> lg(TOPK);
            double mx = -1e30;
            for (int s = 0; s < TOPK; ++s) {
                const int jp = sel[static_cast<size_t>(y) * TOPK + static_cast<size_t>(s)];
                const u32* const rows = jp < CL ? poolK.data() : curK.data();
                const size_t r = jp < CL ? static_cast<size_t>(pt[static_cast<size_t>(jp >> 6)]) * 64u + static_cast<size_t>(jp & 63) : static_cast<size_t>(jp - CL);
                double d = 0.0;
                for (int c = 0; c < 256; ++c) d += q[static_cast<size_t>(y) * 4096 + static_cast<size_t>(h) * 256 + static_cast<size_t>(c)] * pool_at(rows, r, c, kHeadDim);
                lg[static_cast<size_t>(s)] = d * kAttnScale;
                mx = std::max(mx, lg[static_cast<size_t>(s)]);
            }
            double den = 0.0;
            for (int s = 0; s < TOPK; ++s) {
                lg[static_cast<size_t>(s)] = std::exp(lg[static_cast<size_t>(s)] - mx);
                den += lg[static_cast<size_t>(s)];
            }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (int s = 0; s < TOPK; ++s) {
                    const int jp = sel[static_cast<size_t>(y) * TOPK + static_cast<size_t>(s)];
                    const u32* const rows = jp < CL ? poolV.data() : curV.data();
                    const size_t r = jp < CL ? static_cast<size_t>(pt[static_cast<size_t>(jp >> 6)]) * 64u + static_cast<size_t>(jp & 63) : static_cast<size_t>(jp - CL);
                    acc += lg[static_cast<size_t>(s)] * pool_at(rows, r, d, kHeadDim);
                }
                wout[static_cast<size_t>(y) * 4096 + static_cast<size_t>(h) * 256 + static_cast<size_t>(d)] = acc / den;
            }
        }
    }
    check_err("paged DSA attention vs fp64 (scrambled page table)", rel_err(out, wout), 3e-6);

    constexpr int CL2 = 10;
    std::vector<u32> anc2 = {0b0001u, 0b0011u, 0b0101u};
    std::vector<int> sel2(3 * TOPK, -1), nsel2(3, 0);
    launch(105, 3, 256, k_idx_select_paged_m5, scores.data(), anc2.data(), sel2.data(), nsel2.data(), 3, CL2, CAP, TOPK);
    check_ok("paged DSA select short-ctx counts match anc popcount", nsel2[0] == 11 && nsel2[1] == 12 && nsel2[2] == 12 && sel2[2 * TOPK + 11] == 12);
}

void test_gdp_tree_staging_and_commit() {
    constexpr int NH = 2, QD = 128, VD = 64, STEPS = 3, AR = 4;
    constexpr int ELEMS = QD + STEPS * QD + STEPS * VD, ROWS = ELEMS + VD + STEPS + 1;
    constexpr int HE = NH * ELEMS * 4, SE = NH * VD * QD;
    std::vector<float> proj(AR * NH * ROWS), cw(NH * ELEMS * 4), alog(NH), dtb(NH), onorm(NH * VD);
    std::vector<float> liveH(HE), liveS(SE), origH(HE), origS(SE);
    std::vector<float> stageH(AR * HE, 0.f), stageS(AR * SE, 0.f), tmpH(HE, 0.f), tmpS(SE, 0.f);
    std::vector<float> out_tree(AR * NH * VD, 0.f), out_seq(2 * NH * VD, 0.f), seqH(HE, 0.f), seqS(SE, 0.f);
    for (float& v : proj) v = g_rng.n() * 0.35f;
    for (float& v : cw) v = g_rng.n() * 0.25f;
    for (float& v : alog) v = -2.0f + g_rng.f();
    for (float& v : dtb) v = g_rng.n() * 0.2f;
    for (float& v : onorm) v = 0.7f + 0.5f * g_rng.f();
    for (float& v : liveH) v = g_rng.n() * 0.1f;
    for (float& v : liveS) v = g_rng.n() * 0.1f;
    origH = liveH;
    origS = liveS;

    std::vector<u32> anc = {0b0001u, 0b0011u, 0b0101u, 0b1101u};
    for (int r = 0; r < AR; ++r) {
        const float* hi = liveH.data();
        const float* si = liveS.data();
        if (r > 0) {
            lanes::run((SE + 255) / 256, 256, [&] { k_gdp_load_parent_m5(liveH.data(), liveS.data(), stageH.data(), stageS.data(), tmpH.data(), tmpS.data(), anc.data(), r, HE, SE); }, 200 + r);
            hi = tmpH.data();
            si = tmpS.data();
        }
        launch(210 + r, NH, 256, k_gdp_m5<QD, VD, STEPS>, proj.data() + static_cast<size_t>(r) * NH * ROWS, cw.data(), hi, si,
                                    stageH.data() + static_cast<size_t>(r) * HE, stageS.data() + static_cast<size_t>(r) * SE,
                                    alog.data(), dtb.data(), onorm.data(), out_tree.data() + static_cast<size_t>(r) * NH * VD,
                                    NH, 1, NH * ROWS, NH * VD, 0, kNormEps);
    }
    const bool live_untouched = (liveH == origH) && (liveS == origS);
    check_ok("GDP-3 speculative tree leaves live state untouched", live_untouched);

    std::vector<float> fused_stageH(AR * HE, 0.f), fused_stageS(AR * SE, 0.f), fused_out(AR * NH * VD, 0.f);
    std::vector<float> fused_liveH = origH, fused_liveS = origS;
    launch(218, NH, 256, k_gdp_tree_m5<QD, VD, STEPS>, proj.data(), cw.data(), fused_liveH.data(), fused_liveS.data(),
                                     fused_stageH.data(), fused_stageS.data(), anc.data(),
                                     alog.data(), dtb.data(), onorm.data(), fused_out.data(),
                                     NH, AR, NH * ROWS, NH * VD, 0, HE, SE, kNormEps);
    const bool fused_tree_exact = (fused_liveH == origH) && (fused_liveS == origS) &&
                                  (std::memcmp(fused_out.data(), out_tree.data(), out_tree.size() * sizeof(float)) == 0) &&
                                  (std::memcmp(fused_stageH.data(), stageH.data(), stageH.size() * sizeof(float)) == 0) &&
                                  (std::memcmp(fused_stageS.data(), stageS.data(), stageS.size() * sizeof(float)) == 0);
    check_ok("k_gdp_tree_m5 branching tree bit-exact vs multi-launch", fused_tree_exact);

    std::vector<u32> lin_anc = {0b0001u, 0b0011u, 0b0111u, 0b1111u};
    std::vector<float> lin_stageH(AR * HE, 0.f), lin_stageS(AR * SE, 0.f), lin_out(AR * NH * VD, 0.f);
    std::vector<float> lin_refH(HE, 0.f), lin_refS(SE, 0.f), lin_ref_out(AR * NH * VD, 0.f);
    launch(219, NH, 256, k_gdp_tree_m5<QD, VD, STEPS>, proj.data(), cw.data(), origH.data(), origS.data(),
                                     lin_stageH.data(), lin_stageS.data(), lin_anc.data(),
                                     alog.data(), dtb.data(), onorm.data(), lin_out.data(),
                                     NH, AR, NH * ROWS, NH * VD, 0, HE, SE, kNormEps);
    launch(222, NH, 256, k_gdp_m5<QD, VD, STEPS>, proj.data(), cw.data(), origH.data(), origS.data(),
                                lin_refH.data(), lin_refS.data(),
                                alog.data(), dtb.data(), onorm.data(), lin_ref_out.data(),
                                NH, AR, NH * ROWS, NH * VD, 0, kNormEps);
    const bool lin_exact = (std::memcmp(lin_out.data(), lin_ref_out.data(), lin_out.size() * sizeof(float)) == 0) &&
                           (std::memcmp(lin_stageH.data() + static_cast<size_t>(AR - 1) * HE, lin_refH.data(), HE * sizeof(float)) == 0) &&
                           (std::memcmp(lin_stageS.data() + static_cast<size_t>(AR - 1) * SE, lin_refS.data(), SE * sizeof(float)) == 0);
    check_ok("k_gdp_tree_m5 linear chain bit-exact vs T=4 k_gdp_m5", lin_exact);

    std::vector<unsigned long long> sh_p = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(stageH.data()))};
    std::vector<unsigned long long> ss_p = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(stageS.data()))};
    std::vector<unsigned long long> lh_p = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(liveH.data()))};
    std::vector<unsigned long long> ls_p = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(liveS.data()))};
    lanes::run(32, 256, [&] { k_commit_gdp_all_m5(sh_p.data(), ss_p.data(), lh_p.data(), ls_p.data(), 1, 2, HE, SE); }, 220);

    std::vector<float> seq_proj(2 * NH * ROWS);
    std::memcpy(seq_proj.data(), proj.data(), static_cast<size_t>(NH * ROWS) * sizeof(float));
    std::memcpy(seq_proj.data() + NH * ROWS, proj.data() + static_cast<size_t>(2 * NH * ROWS), static_cast<size_t>(NH * ROWS) * sizeof(float));
    launch(221, NH, 256, k_gdp_m5<QD, VD, STEPS>, seq_proj.data(), cw.data(), origH.data(), origS.data(), seqH.data(), seqS.data(),
                                alog.data(), dtb.data(), onorm.data(), out_seq.data(), NH, 2, NH * ROWS, NH * VD, 0, kNormEps);
    const bool exact_state = (liveH == seqH) && (liveS == seqS);
    check_ok("GDP-3 commit accepted branch row 2 == sequential T=2", exact_state);

    std::vector<float> eachH(2 * HE, 0.f), eachS(2 * SE, 0.f), out_each(2 * NH * VD, 0.f);
    launch(222, NH, 256, k_gdp_m5<QD, VD, STEPS>, seq_proj.data(), cw.data(), origH.data(), origS.data(), eachH.data(), eachS.data(),
                                alog.data(), dtb.data(), onorm.data(), out_each.data(), NH, 2, NH * ROWS, NH * VD, 1, kNormEps);
    const auto same = [](const std::vector<float>& a, size_t at, const std::vector<float>& b, size_t from, size_t n) { return std::equal(a.begin() + static_cast<long long>(at), a.begin() + static_cast<long long>(at + n), b.begin() + static_cast<long long>(from)); };
    check_ok("GDP-3 one launch keeps the state after every row", same(eachH, 0, stageH, 0, HE) && same(eachS, 0, stageS, 0, SE) && same(eachH, HE, stageH, 2 * HE, HE) && same(eachS, SE, stageS, 2 * SE, SE) && out_each == out_seq);
}

void test_scout() {
    using namespace forge::ops;
    constexpr int ROWS = 1024, T = 4;
    const LaneRows at = lane_rows(Grid::Fp6, ROWS, kDim);
    std::vector<u32> w(at.bytes / 4), codes(scout_words(ROWS, kDim));
    for (u32& v : w) v = g_rng.u() ^ (g_rng.u() << 16);
    for (size_t i = at.step / 4; i < w.size(); ++i) w[i] = (g_rng.u() & 1u) ? 0x01000100u : 0x00010001u;
    std::vector<float> spread(kDim), gain(ROWS), x(T * kDim), exact(T * ROWS), rough(T * ROWS), aux(T * kScoutAux), gm(T * 512), bar(T), vals(T * kScoutMost), spare(T * kScoutMost), back(T * ROWS);
    std::vector<u32> xq(T * kDim / 4);
    std::vector<int> cnt(T), ids(T * kScoutMost), told(T * kScoutMost);
    for (float& v : x) v = g_rng.n();
    lanes::run(lane_groups(ROWS, 0), 256, [&] { k_lane_rows<Grid::Fp6, 4, 8>(w.data(), x.data(), exact.data(), exact.data(), ROWS, kDim, kDim, ROWS, ROWS, 0, T, 0, 0, 30.f); }, 320);
    lanes::run(kDim / 16, 32, [&] { k_scout_spread(w.data(), spread.data(), ROWS, kDim); }, 321);
    lanes::run(ROWS / 32, 256, [&] { k_scout_codes(w.data(), spread.data(), codes.data(), gain.data(), ROWS, kDim); }, 322);
    same_both_ways("booked: the word search, its input", {span_of(xq), span_of(aux)}, [&] { launch(323, T, 256, k_scout_x, x.data(), spread.data(), xq.data(), aux.data(), kDim, kDim, T); });
    same_both_ways("booked: the word search, its scan", {span_of(rough), span_of(gm)}, [&] { launch(324, scout_teams(ROWS), 256, k_scout_scan<4>, codes.data(), gain.data(), xq.data(), aux.data(), rough.data(), gm.data(), ROWS, kDim, T); });
    std::vector<float> one(ROWS), gm1(512);
    launch(325, scout_teams(ROWS), 256, k_scout_scan<1>, codes.data(), gain.data(), xq.data(), aux.data(), one.data(), gm1.data(), ROWS, kDim, 1);
    double ab = 0, aa = 0, bb = 0;
    bool best = std::equal(one.begin(), one.end(), rough.begin());
    for (size_t i = 0; i < exact.size(); ++i) ab += static_cast<double>(exact[i]) * rough[i], aa += static_cast<double>(exact[i]) * exact[i], bb += static_cast<double>(rough[i]) * rough[i];
    for (int b = 0; b < T; ++b)
        for (int j = 0; j < 2; ++j) best = best && gm[static_cast<size_t>(b * 512 + j)] == *std::max_element(rough.begin() + b * ROWS + j * 512, rough.begin() + b * ROWS + j * 512 + 512);
    check_ok("the word search ranks the words much as the full scan does", best && ab / std::sqrt(aa * bb) > 0.9, "alike " + std::to_string(ab / std::sqrt(aa * bb)));
    same_both_ways("booked: the word search, its bar", {span_of(bar)}, [&] { launch(326, T, 256, k_scout_bar, gm.data(), aux.data(), bar.data(), cnt.data(), nullptr, scout_teams(ROWS), 64, 0.f, 1.f); });
    bool bars = true;
    for (int b = 0; b < T; ++b) {
        const float a = gm[static_cast<size_t>(b * 512)], c = gm[static_cast<size_t>(b * 512 + 1)];
        bars = bars && bar[static_cast<size_t>(b)] == std::max(std::min(a, c), std::max(a, c) - aux[static_cast<size_t>(b * kScoutAux + kScoutNorm)]);
        for (int i = 0; i < 40; ++i) ids[static_cast<size_t>(b * kScoutMost + i)] = (i * 37 + b) % ROWS;
        cnt[static_cast<size_t>(b)] = 40 - b;
    }
    check_ok("the word search bar", bars);
    same_both_ways("booked: the word search, its exact scores", {span_of(told), span_of(vals), span_of(back)}, [&] { launch(327, 3, 256, k_scout_exact<kDim>, w.data(), x.data(), cnt.data(), ids.data(), told.data(), vals.data(), back.data(), ROWS, kDim, 9, T, 3); });
    double off = 0;
    for (int b = 0; b < T; ++b)
        for (int i = 0; i < 40 - b; ++i) {
            const int id = ids[static_cast<size_t>(b * kScoutMost + i)];
            off = std::max(off, std::abs(static_cast<double>(vals[static_cast<size_t>(b * kScoutMost + i)]) - exact[static_cast<size_t>(b * ROWS + id)]));
            if (told[static_cast<size_t>(b * kScoutMost + i)] != id + 9) off = 1e9;
        }
    check_ok("the word search scores its words exactly", off < 1e-4 * std::sqrt(aa / static_cast<double>(exact.size())), "off " + std::to_string(off));
    std::vector<u32> tally(T * kTallyWords);
    launch(328, T, 256, k_scout_bar, gm.data(), aux.data(), bar.data(), cnt.data(), tally.data(), scout_teams(ROWS), 64, 30.f, 1.f);
    bars = true;
    for (int b = 0; b < T; ++b) {
        const float a = gm[static_cast<size_t>(b * 512)], c = gm[static_cast<size_t>(b * 512 + 1)], soft = aux[static_cast<size_t>(b * kScoutAux + kScoutNorm)];
        bars = bars && std::abs(bar[static_cast<size_t>(b)] - std::max(std::min(a, c) - soft, std::max(a, c) - 30.f - soft)) < 1e-4f * (1.f + std::abs(c));
    }
    check_ok("the bar for many words leaves room for the search's own error", bars);
}

void test_active_columns() {
    using namespace forge::ops;
    constexpr int ROWS = 128, COLS = 1024, T = 3;
    const LaneRows at = lane_rows(Grid::Fp8, ROWS, COLS);
    std::vector<u32> w(at.bytes / 4), columns(column_bytes(ROWS, COLS) / 4);
    for (u32& v : w) v = (g_rng.u() ^ (g_rng.u() << 16)) & 0xBFBFBFBFu;
    for (size_t i = at.step / 4; i < w.size(); ++i) w[i] = (g_rng.u() & 1u) ? 0xFF0001FFu : 0x00FF0200u;
    std::vector<float> x(4 * COLS, 0.f), all(4 * ROWS), some(4 * ROWS), alone(ROWS);
    for (size_t i = 0; i < x.size(); ++i)
        if (i >= T * COLS || (g_rng.u() & 3u) == 0u || i / 32 % 9 == 4) x[i] = std::abs(g_rng.n());
    for (int c = 256; c < 384; ++c)
        for (int b = 0; b < T; ++b) x[static_cast<size_t>(b * COLS + c)] = 0.f;
    lanes::run(lane_groups(ROWS, 0), 256, [&] { k_lane_rows<Grid::Fp8, 4, 8>(w.data(), x.data(), all.data(), all.data(), ROWS, COLS, COLS, ROWS, ROWS, 0, T, 0, 0, 30.f); }, 330);
    lanes::run(ROWS / 32, 32, [&] { k_columns_from_rows(w.data(), columns.data(), ROWS, COLS); }, 331);
    same_both_ways("booked: the active columns", {span_of(some)}, [&] { launch(332, column_teams(ROWS), 256, k_active_columns<4>, columns.data(), x.data(), some.data(), ROWS, COLS, COLS, ROWS, T); });
    same_both_ways("booked: the active columns of one row", {span_of(alone)}, [&] { launch(333, column_teams(ROWS), 256, k_active_columns<1>, columns.data(), x.data(), alone.data(), ROWS, COLS, COLS, ROWS, 1); });
    double off = 0, size = 0;
    for (int i = 0; i < T * ROWS; ++i) off = std::max(off, std::abs(static_cast<double>(all[static_cast<size_t>(i)]) - some[static_cast<size_t>(i)])), size += std::abs(static_cast<double>(all[static_cast<size_t>(i)])) / (T * ROWS);
    for (int i = 0; i < ROWS; ++i) off = std::max(off, std::abs(static_cast<double>(all[static_cast<size_t>(i)]) - alone[static_cast<size_t>(i)]));
    check_ok("only the active columns give the same sums as all of them", size > 0 && off < 2e-5 * size, "off " + std::to_string(off / size));
}

void test_head_argmax_and_topk() {
    constexpr int ROWS = 4096, AR = 2;
    std::vector<float> oh_hub(AR * ROWS), oh_twin(AR * ROWS);
    for (float& v : oh_hub) v = g_rng.n() * 5.0f;
    for (float& v : oh_twin) v = g_rng.n() * 5.0f;
    oh_hub[123] = 42.5f;
    oh_twin[456] = 42.5f;
    oh_twin[ROWS + 77] = 99.0f;

    std::vector<int> h_ids(AR * 4), t_ids(AR * 4);
    std::vector<float> h_vals(AR * 4), t_vals(AR * 4);
    lanes::run(AR * 4, 256, [&] { k_m5_head_argmax4(oh_hub.data(), ROWS, AR, 0, h_ids.data(), h_vals.data()); }, 301);
    lanes::run(AR * 4, 256, [&] { k_m5_head_argmax4(oh_twin.data(), ROWS, AR, ROWS, t_ids.data(), t_vals.data()); }, 302);
    int best_id[AR] = {0x7fffffff, 0x7fffffff};
    float best_v[AR] = {-1e30f, -1e30f};
    for (int r = 0; r < AR; ++r) {
        for (int ch = 0; ch < 4; ++ch) {
            if (h_vals[r * 4 + ch] > best_v[r] || (h_vals[r * 4 + ch] == best_v[r] && h_ids[r * 4 + ch] < best_id[r])) {
                best_v[r] = h_vals[r * 4 + ch];
                best_id[r] = h_ids[r * 4 + ch];
            }
            if (t_vals[r * 4 + ch] > best_v[r] || (t_vals[r * 4 + ch] == best_v[r] && t_ids[r * 4 + ch] < best_id[r])) {
                best_v[r] = t_vals[r * 4 + ch];
                best_id[r] = t_ids[r * 4 + ch];
            }
        }
    }
    check_ok("GPU argmax4 tie-break (hub 123 vs twin 4552) + row 1", best_id[0] == 123 && best_v[0] == 42.5f && best_id[1] == ROWS + 77 && best_v[1] == 99.0f);

    const int hwg = (ROWS + 511) / 512;
    std::vector<float> gm(AR * 512), thr(AR), tk_vals(AR * 1024);
    std::vector<int> tk_cnt(AR), tk_ids(AR * 1024);
    std::vector<u32> tally(AR * forge::ops::kTallyWords);
    lanes::run(AR * hwg, 32, [&] { k_m5_head_gmax(oh_hub.data(), gm.data(), ROWS, hwg); }, 303);
    lanes::run(AR, 256, [&] { forge::ops::k_scout_bar(gm.data(), nullptr, thr.data(), tk_cnt.data(), tally.data(), hwg, 8, 30.f, 0.f); }, 304);
    lanes::run(AR * hwg, 32, [&] { k_m5_head_cand(oh_hub.data(), thr.data(), tk_cnt.data(), tk_ids.data(), tk_vals.data(), ROWS, hwg, 0); }, 305);
    bool top_ok = tk_cnt[0] >= 8 && tk_cnt[0] <= 1024;
    if (top_ok) {
        std::vector<std::pair<float, int>> got, ref;
        for (int i = 0; i < tk_cnt[0]; ++i) got.emplace_back(tk_vals[static_cast<size_t>(i)], tk_ids[static_cast<size_t>(i)]);
        std::sort(got.begin(), got.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        for (int i = 0; i < ROWS; ++i) ref.emplace_back(oh_hub[static_cast<size_t>(i)], i);
        std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        for (int i = 0; i < 8; ++i) top_ok &= (got[static_cast<size_t>(i)] == ref[static_cast<size_t>(i)]);
    }
    check_ok("GPU top-K head (gmax/thr/cand) exact top-8 match", top_ok, "cand_cnt=" + std::to_string(tk_cnt[0]));

    same_both_ways("booked: the best word of each part", {span_of(h_ids), span_of(h_vals)}, [&] { h_ids.assign(h_ids.size(), 0); launch(309, AR * 4, 256, k_m5_head_argmax4, oh_twin.data(), ROWS, AR, 5, h_ids.data(), h_vals.data()); });
    std::fill(gm.begin(), gm.end(), 0.f);
    same_both_ways("booked: the best score of each piece", {span_of(gm)}, [&] { launch(310, AR * hwg, 32, k_m5_head_gmax, oh_hub.data(), gm.data(), ROWS, hwg); });
    std::fill(thr.begin(), thr.end(), 0.f);
    same_both_ways("booked: the score a word must reach", {span_of(thr), span_of(tk_cnt)}, [&] { launch(311, AR, 256, forge::ops::k_scout_bar, gm.data(), nullptr, thr.data(), tk_cnt.data(), tally.data(), hwg, 8, 30.f, 0.f); });
    const auto found = [&](bool whole) {
        std::fill(tk_cnt.begin(), tk_cnt.end(), 0);
        g_whole = whole;
        launch(312, AR * hwg, 32, k_m5_head_cand, oh_hub.data(), thr.data(), tk_cnt.data(), tk_ids.data(), tk_vals.data(), ROWS, hwg, 9);
        g_whole = false;
        std::vector<std::pair<int, float>> all;
        for (int r = 0; r < AR; ++r)
            for (int i = 0; i < std::min(tk_cnt[static_cast<size_t>(r)], 1024); ++i) all.emplace_back(tk_ids[static_cast<size_t>(r * 1024 + i)] + r * ROWS, tk_vals[static_cast<size_t>(r * 1024 + i)]);
        std::sort(all.begin(), all.end());
        return all;
    };
    const auto apart = found(false);
    check_ok("booked: the words that reach it", apart.size() >= 16 && found(true) == apart);

    std::vector<float> even(AR * ROWS);
    for (int r = 0; r < AR; ++r)
        for (int i = 0; i < ROWS; ++i) even[static_cast<size_t>(r * ROWS + i)] = 4.f * static_cast<float>((i * 1021 + r) % ROWS) / static_cast<float>(ROWS);
    lanes::run(AR * hwg, 32, [&] { k_m5_head_gmax(even.data(), gm.data(), ROWS, hwg); }, 313);
    lanes::run(AR, 256, [&] { forge::ops::k_scout_bar(gm.data(), nullptr, thr.data(), tk_cnt.data(), tally.data(), hwg, 256, 30.f, 0.f); }, 314);
    std::fill(thr.begin(), thr.end(), 0.5f);
    for (int r = 0; r < AR; ++r) tally[static_cast<size_t>(r * forge::ops::kTallyWords + forge::ops::kTallyBins)] = std::bit_cast<u32>(255.f / 3.5f);
    const std::vector<u32> clean = tally;
    same_both_ways("booked: how many words reach the bar", {span_of(tally)}, [&] { tally = clean; launch(315, AR * hwg, 32, forge::ops::k_scout_tally, even.data(), thr.data(), tally.data(), ROWS, hwg); });
    const std::vector<float> low = thr;
    same_both_ways("booked: the bar goes up until the list fits", {span_of(thr)}, [&] { thr = low; launch(316, AR, 32, forge::ops::k_scout_trim, tally.data(), thr.data()); });
    lanes::run(AR * hwg, 32, [&] { k_m5_head_cand(even.data(), thr.data(), tk_cnt.data(), tk_ids.data(), tk_vals.data(), ROWS, hwg, 0); }, 317);
    bool fits = true;
    for (int r = 0; r < AR; ++r) fits = fits && tk_cnt[static_cast<size_t>(r)] <= 1000 && tk_cnt[static_cast<size_t>(r)] >= 900 && thr[static_cast<size_t>(r)] > 0.5f;
    check_ok("a list too long is cut to its best words", fits, "cnt=" + std::to_string(tk_cnt[0]) + " bar=" + std::to_string(thr[0]));

    std::vector<float> flat_oh(AR * ROWS, 7.0f);
    lanes::run(AR * hwg, 32, [&] { k_m5_head_gmax(flat_oh.data(), gm.data(), ROWS, hwg); }, 306);
    lanes::run(AR, 256, [&] { forge::ops::k_scout_bar(gm.data(), nullptr, thr.data(), tk_cnt.data(), tally.data(), hwg, 8, 30.f, 0.f); }, 307);
    lanes::run(AR * hwg, 32, [&] { k_m5_head_cand(flat_oh.data(), thr.data(), tk_cnt.data(), tk_ids.data(), tk_vals.data(), ROWS, hwg, 0); }, 308);
    check_ok("GPU top-K head tie overflow triggers fallback (cnt>1024)", tk_cnt[0] == ROWS, "cnt=" + std::to_string(tk_cnt[0]));
}

void test_stage_and_commit_dsa() {
    constexpr int T = 3;
    const auto fill = [](size_t n, float s) { std::vector<float> v(n); for (float& x : v) x = g_rng.n() * s; return v; };
    const auto off_by = [](const std::vector<float>& a, const std::vector<float>& b) { double e = 0, n = 0; for (size_t i = 0; i < a.size(); ++i) { const double d = static_cast<double>(a[i]) - b[i]; e += d * d; n += static_cast<double>(b[i]) * b[i]; } return std::sqrt(e / n); };
    const size_t wide = static_cast<size_t>(T) * kDim, lat = static_cast<size_t>(T) * kLatent;
    std::vector<float> R = fill(wide * kStreams, 1.f), R2 = R, u = fill(wide, 0.5f), v = fill(wide, 0.3f), g0 = fill(kDim, 1.f), g1 = fill(kDim, 1.f);
    std::vector<float> a0(wide), a1(wide), b0(wide), b1(wide);
    launch(401, T, 256, k_write_m5, R.data(), u.data(), v.data(), 0.3f, 0.7f, 1.1f, 0.99f, 0.95f, 0.91f, kDim, T, 1);
    launch(402, T, 256, k_read_m5, R.data(), a0.data(), g0.data(), a1.data(), g1.data(), 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, kDim, T, 1, kNormEps);
    launch(403, T, 256, k_turn_m5, R2.data(), u.data(), v.data(), b0.data(), g0.data(), b1.data(), g1.data(), 0.3f, 0.7f, 1.1f, 0.99f, 0.95f, 0.91f, 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, T, 1, 1, kNormEps);
    check_ok("one launch writes the streams and reads them again", off_by(R2, R) < 1e-6 && off_by(b0, a0) < 1e-6 && off_by(b1, a1) < 1e-6);

    std::vector<float> p0 = fill(lat, 1.f), p1 = fill(lat, 1.f), p2 = fill(lat, 1.f), p3 = fill(lat, 1.f), g = fill(kLatent, 1.f), sum(lat), one(lat), two(lat);
    lanes::run(static_cast<int>((lat + 255) / 256), 256, [&] { k_sum_parts_m5(p0.data(), p1.data(), p2.data(), p3.data(), sum.data(), static_cast<int>(lat), kRoutedScale); }, 404);
    lanes::run(T, 256, [&] { k_rms_m5(sum.data(), two.data(), g.data(), kLatent, T, kLatent, kLatent, kNormEps); }, 405);
    launch(406, T, 256, k_meet_parts_m5, p0.data(), p1.data(), p2.data(), p3.data(), g.data(), one.data(), T, 1, kRoutedScale, kNormEps);
    check_ok("one launch adds the four parts and scales them", off_by(one, two) < 1e-6);

    {
        constexpr int NB = 4;
        std::vector<u32> pick(NB * kTopK), where(kExperts * 2), cold_a(kExperts * 2, 0u), cold_b = cold_a, xf_a(NB * kLatent / 4, 0u), xf_b = xf_a;
        for (int b = 0; b < NB; ++b) {
            for (int k = 0; k < kTopK; ++k) pick[static_cast<size_t>(b * kTopK + k)] = static_cast<u32>((b * 3 + k * 37) % kExperts);
        }
        for (int e = 0; e < kExperts; ++e) where[static_cast<size_t>(e) * 2] = where[static_cast<size_t>(e) * 2 + 1] = e % 3 ? static_cast<u32>(e) : forge::ops::kNotHeld;
        std::vector<float> weight(NB * kTopK), lat_in(NB * kLatent), gain_a(kExperts * NB, 0.f), gain_b = gain_a, sums_a(NB * kLatent / 32, 0.f), sums_b = sums_a, xn_a(NB, 0.f), xn_b = xn_a;
        for (float& v : weight) v = std::abs(g_rng.n()) + 0.1f;
        for (float& v : lat_in) v = g_rng.n();
        PlanHead head_a{}, head_b{};
        std::vector<PlaneCall> calls_a(NB * kTopK), calls_b(NB * kTopK);
        lanes::run(1, 32, [&] { forge::ops::k_plan<kExperts, kTopK, NB>(pick.data(), where.data(), weight.data(), &head_a, calls_a.data(), cold_a.data(), gain_a.data(), 0.f); }, 621);
        lanes::run(NB, 256, [&] { k_quant_flat_m5(lat_in.data(), xf_a.data(), sums_a.data(), xn_a.data(), kLatent, NB); }, 622);
        launch(623, 1 + NB, 256, k_plan_and_quant_m5<kExperts, kTopK, NB>, pick.data(), where.data(), weight.data(), &head_b, calls_b.data(), cold_b.data(), gain_b.data(), 0.f, lat_in.data(), xf_b.data(), sums_b.data(), xn_b.data(), kLatent);
        check_ok("one launch plans the experts and quantizes their input", std::memcmp(&head_a, &head_b, sizeof head_a) == 0 && std::memcmp(calls_a.data(), calls_b.data(), calls_a.size() * sizeof(PlaneCall)) == 0 &&
                 gain_a == gain_b && cold_a == cold_b && xf_a == xf_b && sums_a == sums_b && xn_a == xn_b && head_a.calls > 0);
    }

    bool same_noise = true;
    for (u32 i = 0; i < 4096; ++i) {
        const u64 seed = (static_cast<u64>(g_rng.u()) << 32) | g_rng.u();
        same_noise = same_noise && std::abs(m5_gumbel(seed, i, i * 61u) - forge::sched::gumbel(seed, i, i * 61u)) < 1e-5f;
    }
    check_ok("the drafter and the sampler hear the same noise", same_noise);

    std::vector<u32> curK(16 * kKRow, 0x1111u), curV(16 * kKRow, 0x2222u), curIK(16 * kIKRow, 0x3333u);
    std::vector<u32> poolK(64 * kKRow, 0), poolV(64 * kKRow, 0), poolIK(kIKPage, 0);
    std::vector<int> meta(384, -1);
    meta[64] = 3;
    meta[96] = 17;
    std::vector<unsigned long long> ck = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(curK.data()))};
    std::vector<unsigned long long> cv = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(curV.data()))};
    std::vector<unsigned long long> cik = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(curIK.data()))};
    std::vector<unsigned long long> pk = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(poolK.data()))};
    std::vector<unsigned long long> pv = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(poolV.data()))};
    std::vector<unsigned long long> pik = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(poolIK.data()))};
    lanes::run(1, 256, [&] {
        k_commit_dsa_all_m5(ck.data(), cv.data(), cik.data(), pk.data(), pv.data(), pik.data(), meta.data(), 1, 1);
    }, 403);
    {
        constexpr int KEPT = 3;
        for (u32& v : curK) v = g_rng.u();
        for (u32& v : curIK) v = g_rng.u();
        std::vector<int> many(384, -1);
        for (int i = 0; i < KEPT; ++i) many[static_cast<size_t>(64 + i)] = i * 2, many[static_cast<size_t>(96 + i)] = 20 + i * 5;
        std::vector<u32> poolK2(poolK.size(), 0u), poolV2(poolV.size(), 0u), poolIK2(poolIK.size(), 0u);
        std::vector<unsigned long long> pk2 = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(poolK2.data()))}, pv2 = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(poolV2.data()))}, pik2 = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(poolIK2.data()))};
        same_both_ways("booked: the keys of the kept words", {span_of(poolK2), span_of(poolV2), span_of(poolIK2)}, [&] { launch(407, KEPT, 256, k_commit_dsa_all_m5, ck.data(), cv.data(), cik.data(), pk2.data(), pv2.data(), pik2.data(), many.data(), 1, KEPT); });
        std::vector<u32> moved(120), table(kExperts * 2, 0u);
        for (u32 i = 0; i < 40; ++i) moved[i * 3] = i * 7u, moved[i * 3 + 1] = i + 100u, moved[i * 3 + 2] = i + 300u;
        same_both_ways("booked: the experts that moved", {span_of(table)}, [&] { launch(408, 2, 32, k_patch_table_m5, moved.data(), table.data(), 40); });
        check_ok("a moved expert's two halves each get their own seat", table[14] == 101u && table[15] == 301u && table[16] == 0u);
    }
#if FORGE_M5_KV8
    check_ok("DSA commit_all copies cur K/V/IK to paged pool slot", poolK[17 * kKRow] == 0x1111u && poolV[17 * kKRow] == 0x2222u && poolIK[17 * 4] == 0x3333u && poolIK[2048 + 17] == 0x3333u && poolK[0] == 0u);
#else
    check_ok("DSA commit_all copies cur K/V/IK to paged pool slot", poolK[17 * kKRow] == 0x1111u && poolV[17 * kKRow] == 0x2222u && poolIK[17 * kIKRow] == 0x3333u && poolK[0] == 0u);
#endif
}

void test_epb_folding_policy() {
    int folded = 0;
    const int64_t g_smoke = CpuColdExpertPool<M5ExpertShape>::global_expert_id(0, 37, 32, &folded);
    bool full_threw = false;
    try {
        (void)CpuColdExpertPool<M5ExpertShape>::global_expert_id(0, 512, 512, &folded);
    } catch (const std::runtime_error&) {
        full_threw = true;
    }
    check_ok("epb<512 folds smoke packs; epb==512 throws on OOB", g_smoke == 5 && folded == 1 && full_threw);
}

void test_block_readout_taps() {
    constexpr int AR = 4;
    std::vector<float> R(static_cast<size_t>(AR) * kStreams * kDim);
    for (float& v : R) v = g_rng.n() * 0.5f;
    std::vector<float> taps(static_cast<size_t>(AR) * kNumTaps * kDim, -99.0f);
    const float a0 = 0.7813f, a1 = 0.0550f, a2 = 0.5196f;
    for (int ti = 0; ti < kNumTaps; ++ti) {
        launch(500 + ti, AR, 256, k_capture_tap_m5, R.data(), taps.data(), ti, AR, a0, a1, a2);
    }
    double worst = 0.0;
    for (int b = 0; b < AR; ++b) {
        for (int ti = 0; ti < kNumTaps; ++ti) {
            for (int d = 0; d < kDim; ++d) {
                const size_t base = static_cast<size_t>(b * kStreams) * kDim + d;
                const double ref = static_cast<double>(a0) * R[base] +
                                   static_cast<double>(a1) * R[base + kDim] +
                                   static_cast<double>(a2) * R[base + 2 * kDim];
                const double got = taps[(static_cast<size_t>(b) * kNumTaps + ti) * kDim + d];
                worst = std::max(worst, std::fabs(got - ref));
            }
        }
    }
    check_err("block_readout tap capture vs fp64", worst, 1e-6);

    std::vector<int> meta(384, -1);
    meta[320] = 3;
    meta[321] = 1;
    std::vector<float> dst(static_cast<size_t>(2) * kNumTaps * kDim, 0.0f);
    constexpr int kFeat4 = kNumTaps * kDim / 4;
    lanes::run((2 * kFeat4 + 255) / 256, 256, [&] { k_tap_gather_peer_m5(taps.data(), meta.data(), 2, dst.data()); }, 510);
    unsigned int flag = 0u;
    lanes::run(1, 32, [&] { k_signal_flag_m5(&flag, 77u); }, 511);
    bool gather_ok = (flag == 77u);
    const size_t feat = static_cast<size_t>(kNumTaps) * kDim;
    for (size_t i = 0; i < feat; ++i) {
        gather_ok &= (dst[i] == taps[3u * feat + i]);
        gather_ok &= (dst[feat + i] == taps[1u * feat + i]);
    }
    check_ok("tap peer gather & signal flag exact", gather_ok && kTapLayers[0] == 0 && kTapLayers[1] == 10 && kTapLayers[2] == 19 && kTapLayers[3] == 29 && kTapLayers[4] == 39);
}

template <int B> void test_late_parts() {
    using forge::steps::Args;
    constexpr u32 want = 5u;
    std::vector<u32> from(64, 7u);
    for (const bool arrived : {true, false}) {
        std::vector<u32> to(64, 0u), flag(1, arrived ? want : want - 1u);
        u32 late = 0u;
        std::memset(static_cast<void*>(&g_board), 0, sizeof g_board);
        forge::steps::Book book;
        book.add(kWait, 1, 1, [&](unsigned char* at) { Args<decltype(k_wait_part_m5)>::pack(at, flag.data(), want, 1000u, &late); });
        book.add(kCopy, 1, 1, [&](unsigned char* at) { Args<decltype(k_copy_u32_m5)>::pack(at, from.data(), to.data(), 64); });
        book.close();
        lanes::run(2, 256, [&] { k_pass_m5<B>(reinterpret_cast<const u32*>(book.steps.data()), reinterpret_cast<u32*>(&g_board), nullptr, &late, book.mains, 0u, 2u); }, 811);
        const std::string told = "stop " + std::to_string(g_board.stop) + " why " + std::to_string(g_board.why) + " late " + std::to_string(late);
        if (arrived) check_ok("a pass goes on once the host's part is there", to == from && !g_board.stop && !late, told);
        else check_ok("a pass stops where the host's part is missing", to[0] == 0u && g_board.stop == forge::steps::kLate && g_board.why == 1u && late != 0u, told);
    }
    std::memset(static_cast<void*>(&g_board), 0, sizeof g_board);
}

void test_pick_after_failure() {
    constexpr int n = 32;
    std::vector<float> logits(n), xe(kDim, 0.f);
    std::vector<u32> ids(n), rows(static_cast<size_t>(n) * kDim / 2, 0u);
    for (int i = 0; i < n; ++i) {
        logits[static_cast<size_t>(i)] = g_rng.n();
        ids[static_cast<size_t>(i)] = static_cast<u32>(i);
    }
    for (const u32 before : {0u, forge::steps::kLate}) {
        u32 res[2] = {}, told = 0u, stop = before;
        lanes::run(1, 256, [&] { k_hot_pick_m5(logits.data(), ids.data(), rows.data(), xe.data(), res, n, 1u, 2u, 3u, 1.f, 0.f, 0, &told, 77u, &stop, INFINITY); }, 831);
        check_ok(before ? "an unsure pick leaves a failure its name" : "an unsure pick ends the pass early", stop == (before ? before : kPickOver) && told == 77u, "stop " + std::to_string(stop));
    }
}

void test_hot_pick_scout_and_survival() {
    constexpr int HOT = 128, NC = 48;
    std::vector<u32> hot_ids(HOT), emb(static_cast<size_t>(HOT) * kDim / 2, 0u);
    for (int i = 0; i < HOT; ++i) hot_ids[static_cast<size_t>(i)] = static_cast<u32>(100 + i * 7);
    for (u32& v : emb) v = f32_to_bf16(g_rng.n() * 0.2f) | (f32_to_bf16(g_rng.n() * 0.2f) << 16);
    std::vector<int> cand_ids(NC), cand_cnt = {NC};
    std::vector<float> cand_vals(NC), xe(kDim, 0.f);
    for (int i = 0; i < NC; ++i) {
        cand_ids[static_cast<size_t>(i)] = (i * 5 + 3) % HOT;
        cand_vals[static_cast<size_t>(i)] = g_rng.n() * 1.5f;
    }
    cand_vals[7] = 11.5f;
    cand_vals[19] = 9.0f;

    std::vector<u32> res0(12, 0u), told(1, 0u);
    launch(840, 1, 256, k_hot_pick_scout_m5, cand_vals.data(), cand_ids.data(), cand_cnt.data(), hot_ids.data(), emb.data(), xe.data(), res0.data(),
           11u, 22u, 33u, 0.f, -5.298f, 1.f, 0, 1, 0, told.data(), 55u, nullptr, 0.f);
    float gap0 = 0.f;
    std::memcpy(&gap0, &res0[1], 4);
    check_ok("k_hot_pick_scout_m5 T=0 exact top-1 and gap", res0[0] == hot_ids[static_cast<size_t>(cand_ids[7])] && std::fabs(gap0 - 2.5f) < 1e-5f,
             "tok=" + std::to_string(res0[0]) + " gap=" + std::to_string(gap0));

    const float inv_t = 1.f, cut = std::log(0.005f), lean = 1.15f;
    const u64 seed = (22ull << 32) | 11ull;
    const u32 pos = 33u;
    float max_l = -1e30f;
    for (float v : cand_vals) max_l = std::max(max_l, v);
    const float floor_v = max_l * inv_t + cut;
    double sw = 0.0, swv = 0.0;
    float b1 = -3.0e38f, b2 = -3.0e38f;
    int wi = 0;
    for (int i = 0; i < NC; ++i) {
        if (cand_vals[static_cast<size_t>(i)] * inv_t >= floor_v) {
            const float v = lean * (cand_vals[static_cast<size_t>(i)] - max_l) * inv_t;
            const double w = std::exp(double(v));
            sw += w;
            swv += w * double(v);
            const float g = v + forge::sched::gumbel(seed, pos, hot_ids[static_cast<size_t>(cand_ids[static_cast<size_t>(i)])]);
            if (g > b1) { b2 = b1; b1 = g; wi = i; }
            else if (g > b2) b2 = g;
        }
    }
    const float ref_gap = b2 > -1e30f ? (b1 - b2) : 20.f;
    const float ref_logz = static_cast<float>(std::log(sw));
    const float ref_most = static_cast<float>(1.0 / sw);
    const float ref_share = lean * (cand_vals[static_cast<size_t>(wi)] - max_l) * inv_t - ref_logz;
    const float ref_spread = std::max(0.f, ref_logz - static_cast<float>(swv / sw));
    const float ref_p = m5_holds_t1(ref_gap, ref_share, ref_most, ref_spread);

    std::vector<u32> res1(12, 0u);
    launch(841, 1, 256, k_hot_pick_scout_m5, cand_vals.data(), cand_ids.data(), cand_cnt.data(), hot_ids.data(), emb.data(), xe.data(), res1.data(),
           11u, 22u, pos, inv_t, cut, lean, 1, 1, 0, told.data(), 56u, nullptr, 0.f);
    float got_cum0 = 0.f, got_p0 = 0.f;
    std::memcpy(&got_cum0, &res1[1], 4);
    std::memcpy(&got_p0, &res1[3], 4);
    check_ok("k_hot_pick_scout_m5 T=1 coupled Gumbel + holds_t1 exact",
             res1[0] == hot_ids[static_cast<size_t>(cand_ids[static_cast<size_t>(wi)])] && std::fabs(got_p0 - ref_p) < 2e-3f && std::fabs(got_cum0 - ref_p) < 2e-3f,
             "got_p=" + std::to_string(got_p0) + " ref_p=" + std::to_string(ref_p));

    u32 stop = 0u;
    launch(842, 1, 256, k_hot_pick_scout_m5, cand_vals.data(), cand_ids.data(), cand_cnt.data(), hot_ids.data(), emb.data(), xe.data(), res1.data() + 4,
           11u, 22u, pos + 1u, inv_t, cut, lean, 1, 1, 1, told.data(), 57u, &stop, 0.99f);
    float got_cum1 = 0.f, got_p1 = 0.f;
    std::memcpy(&got_cum1, &res1[5], 4);
    std::memcpy(&got_p1, &res1[7], 4);
    check_ok("k_hot_pick_scout_m5 cumulative survival multiplies and stops early",
             std::fabs(got_cum1 - got_cum0 * got_p1) < 1e-5f && stop == kPickOver,
             "cum1=" + std::to_string(got_cum1) + " stop=" + std::to_string(stop));
}

void test_parallel_dsa_indexer() {
    constexpr int TOPK = 2048;
    auto run_case = [&](const char* label, int AR, int CL, bool all_ties) {
        const int N = CL + AR, CAP = N, NPAGES = (CL + 63) / 64 + 2;
        std::vector<u32> pt(static_cast<size_t>(NPAGES));
        for (int i = 0; i < NPAGES; ++i) pt[static_cast<size_t>(i)] = static_cast<u32>(NPAGES - 1 - i);
        const size_t pool_toks = static_cast<size_t>(NPAGES) * 64u;
        std::vector<float> ikf(pool_toks * 128u, 0.f), curf(static_cast<size_t>(AR) * 128u, 0.f);
        if (!all_ties) {
            for (int lp = 0; lp < CL; ++lp) {
                const size_t phys = static_cast<size_t>(pt[static_cast<size_t>(lp >> 6)]) * 64u + static_cast<size_t>(lp & 63);
                for (int d = 0; d < 128; ++d) ikf[phys * 128u + static_cast<size_t>(d)] = g_rng.n() * 0.4f;
            }
            for (float& v : curf) v = g_rng.n() * 0.4f;
        }
        std::vector<u32> poolIK = ik_pool_of(ikf, NPAGES), curIK = pool_of(curf, AR, kIdxDim);
        std::vector<float> iqv(static_cast<size_t>(AR) * 512u, 0.f), wp(static_cast<size_t>(AR) * 132u, 0.f);
        if (!all_ties) {
            for (float& v : iqv) v = g_rng.n() * 0.35f;
            for (float& v : wp) v = g_rng.n() * 0.5f;
        }
        std::vector<u32> anc(static_cast<size_t>(AR), 1u);
        if (AR == 4) anc = {0b0001u, 0b0011u, 0b0101u, 0b1011u};

        std::vector<float> sc_ref(static_cast<size_t>(AR) * CAP, 0.f), sc_par(static_cast<size_t>(AR) * CAP, 0.f);
        std::vector<int> sel_ref(static_cast<size_t>(AR) * TOPK, -1), nsel_ref(static_cast<size_t>(AR), 0);
        std::vector<int> sel_par(static_cast<size_t>(AR) * TOPK, -1), nsel_par(static_cast<size_t>(AR), 0);
        const int gx = (N + 255) / 256;
        lanes::run(AR * gx, 256, [&] {
            k_idx_score_paged_m5(iqv.data(), wp.data() + 128, poolIK.data(), curIK.data(), pt.data(), anc.data(), sc_ref.data(), AR, CL, 512, 132, CAP, gx, kIdxWScale);
        }, 850);
        lanes::run(AR, 256, [&] {
            k_idx_select_paged_m5(sc_ref.data(), anc.data(), sel_ref.data(), nsel_ref.data(), AR, CL, CAP, TOPK);
        }, 851);

        std::vector<u32> hist(static_cast<size_t>(AR) * 256u, 7u), state(static_cast<size_t>(AR) * 8u, 7u);
        std::vector<int> bidx(static_cast<size_t>(AR) * kIdxBandCap, 0);
        std::vector<u32> bkey(static_cast<size_t>(AR) * kIdxBandCap, 0u);
        const int teams = AR == 1 ? std::min(gx, 16) : std::min(gx, 8);
        launch(852, 1, 256, k_idx_zero_m5, hist.data(), state.data(), AR, TOPK);
        launch(853, gx, 256, k_idx_score_multi_m5, iqv.data(), wp.data() + 128, poolIK.data(), curIK.data(), pt.data(), anc.data(), sc_par.data(), hist.data(), AR, CL, 512, 132, CAP, kIdxWScale);
        launch(854, AR, 256, k_idx_pick_byte_m5, hist.data(), state.data(), AR, 3);
        launch(855, AR * teams, 256, k_idx_hist_byte_m5, sc_par.data(), state.data(), hist.data(), AR, N, CAP, teams, 2);
        launch(856, AR, 256, k_idx_pick_byte_m5, hist.data(), state.data(), AR, 2);
        launch(857, AR * teams, 256, k_idx_band_filter_m5, sc_par.data(), state.data(), sel_par.data(), bidx.data(), bkey.data(), AR, N, CAP, TOPK, teams);
        launch(858, AR, 256, k_idx_finish_m5, sc_par.data(), state.data(), bidx.data(), bkey.data(), sel_par.data(), nsel_par.data(), AR, N, CAP, TOPK);

        float max_sc_diff = 0.f;
        for (size_t i = 0; i < sc_ref.size(); ++i) {
            if (std::isinf(sc_ref[i]) && std::isinf(sc_par[i]) && ((sc_ref[i] < 0) == (sc_par[i] < 0))) continue;
            max_sc_diff = std::max(max_sc_diff, std::fabs(sc_ref[i] - sc_par[i]));
        }
        int mismatch = 0, bad_cnt = 0;
        for (int y = 0; y < AR; ++y) {
            if (nsel_par[static_cast<size_t>(y)] != TOPK) ++bad_cnt;
            std::vector<int> a(sel_ref.begin() + y * TOPK, sel_ref.begin() + (y + 1) * TOPK);
            std::vector<int> b(sel_par.begin() + y * TOPK, sel_par.begin() + (y + 1) * TOPK);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            for (int i = 0; i < TOPK; ++i) mismatch += (a[static_cast<size_t>(i)] != b[static_cast<size_t>(i)]);
        }
        check_ok(label, max_sc_diff == 0.f && bad_cnt == 0 && mismatch == 0,
                 "sc_diff=" + std::to_string(max_sc_diff) + " mismatch=" + std::to_string(mismatch));
    };
    run_case("parallel DSA score+select bit-exact (AR=4, CL=5120)", 4, 5120, false);
    run_case("parallel DSA score+select bit-exact (AR=1, CL=6144)", 1, 6144, false);
    run_case("parallel DSA band-overflow fallback (AR=1, CL=17000 all-tie)", 1, 17000, true);

    {
        constexpr int NT = 35, FIRST = 5, POS0 = 4200, NMAX = POS0 + FIRST + NT, CAP = (NMAX + 255) & ~255, NP = (NMAX + 63) / 64 + 1;
        std::vector<u32> pt(NP);
        for (int i = 0; i < NP; ++i) pt[static_cast<size_t>(i)] = static_cast<u32>(NP - 1 - i);
        const size_t ptoks = static_cast<size_t>(NP) * 64u;
        std::vector<float> ikf(ptoks * 128u, 0.f), kf(ptoks * 256u, 0.f), vf(ptoks * 256u, 0.f);
        for (int lp = 0; lp < NMAX; ++lp) {
            const size_t phys = static_cast<size_t>(pt[static_cast<size_t>(lp >> 6)]) * 64u + static_cast<size_t>(lp & 63);
            for (int d = 0; d < 128; ++d) ikf[phys * 128u + static_cast<size_t>(d)] = g_rng.n() * 0.4f;
            for (int d = 0; d < 256; ++d) {
                kf[phys * 256u + static_cast<size_t>(d)] = g_rng.n() * 0.3f;
                vf[phys * 256u + static_cast<size_t>(d)] = g_rng.n() * 0.3f;
            }
        }
        std::vector<u32> poolIK = ik_pool_of(ikf, NP), poolK = pool_of(kf, static_cast<int>(ptoks), kHeadDim), poolV = pool_of(vf, static_cast<int>(ptoks), kHeadDim);
        std::vector<float> iqv(static_cast<size_t>(FIRST + NT) * 512u), wp(static_cast<size_t>(FIRST + NT) * 132u), q(static_cast<size_t>(FIRST + NT) * 4096u);
        for (float& v : iqv) v = g_rng.n() * 0.35f;
        for (float& v : wp) v = g_rng.n() * 0.5f;
        for (float& v : q) v = g_rng.n() * 0.3f;
        std::vector<float> sc_old(static_cast<size_t>(NT) * CAP, -999.f), sc_new(static_cast<size_t>(NT) * CAP, -999.f);
        std::vector<int> sel_old(static_cast<size_t>(NT) * TOPK, -1), nsel_old(NT, 0);
        std::vector<int> sel_new(static_cast<size_t>(NT) * TOPK, -1), nsel_new(NT, 0);
        const int gx = (NMAX + 255) / 256, ty = (NT + kScoreChunkRows - 1) / kScoreChunkRows, teams = 6;
#if FORGE_M5_KV8
        lanes::run((NT + kScoreRows - 1) / kScoreRows * gx, 256, [&] { k_score_chunk(iqv.data(), wp.data() + 128, poolIK.data(), pt.data(), sc_old.data(), NT, FIRST, POS0, 132, CAP, gx); }, 860);
#else
        lanes::run(NT * gx, 256, [&] { k_score_chunk(iqv.data(), wp.data() + 128, poolIK.data(), pt.data(), sc_old.data(), NT, FIRST, POS0, 132, CAP, gx); }, 860);
#endif
        lanes::run(NT, 256, [&] { k_idx_select_m5(sc_old.data(), sel_old.data(), nsel_old.data(), NT, FIRST, POS0, CAP, TOPK); }, 861);

        std::vector<u32> hist(static_cast<size_t>(NT) * 256u, 9u), state(static_cast<size_t>(NT) * 8u, 9u), bkey(static_cast<size_t>(NT) * kIdxBandCap, 0u);
        std::vector<int> bidx(static_cast<size_t>(NT) * kIdxBandCap, 0);
        for (int g = 0; g < NT; g += 32) lanes::run(1, 256, [&] { k_idx_zero_m5(hist.data() + static_cast<size_t>(g) * 256u, state.data() + static_cast<size_t>(g) * 8u, std::min(32, NT - g), TOPK); }, 862);
        lanes::run(ty * gx, 256, [&] { k_score_chunk_multi(iqv.data(), wp.data() + 128, poolIK.data(), pt.data(), sc_new.data(), hist.data(), NT, FIRST, POS0, 132, CAP, gx); }, 863);
        lanes::run(NT, 256, [&] { k_idx_pick_byte_m5(hist.data(), state.data(), NT, 3); }, 864);
        lanes::run(NT * teams, 256, [&] { k_idx_hist_byte_m5(sc_new.data(), state.data(), hist.data(), NT, NMAX, CAP, teams, 2); }, 865);
        lanes::run(NT, 256, [&] { k_idx_pick_byte_m5(hist.data(), state.data(), NT, 2); }, 866);
        lanes::run(NT * teams, 256, [&] { k_idx_band_filter_m5(sc_new.data(), state.data(), sel_new.data(), bidx.data(), bkey.data(), NT, NMAX, CAP, TOPK, teams); }, 867);
        lanes::run(NT, 256, [&] { k_idx_finish_m5(sc_new.data(), state.data(), bidx.data(), bkey.data(), sel_new.data(), nsel_new.data(), NT, NMAX, CAP, TOPK); }, 868);

        float max_diff = 0.f;
        int leaked_inf = 0, bad_n = 0;
        double overlap = 0.0;
        for (int y = 0; y < NT; ++y) {
            const int ny = POS0 + FIRST + y + 1;
            for (int jp = 0; jp < ny; ++jp) max_diff = std::max(max_diff, std::fabs(sc_old[static_cast<size_t>(y) * CAP + jp] - sc_new[static_cast<size_t>(y) * CAP + jp]));
            for (int jp = ny; jp < NMAX; ++jp)
                if (!(std::isinf(sc_new[static_cast<size_t>(y) * CAP + jp]) && sc_new[static_cast<size_t>(y) * CAP + jp] < 0.f)) ++leaked_inf;
            if (nsel_new[static_cast<size_t>(y)] != TOPK) ++bad_n;
            std::vector<int> a(sel_old.begin() + y * TOPK, sel_old.begin() + (y + 1) * TOPK);
            std::vector<int> b(sel_new.begin() + y * TOPK, sel_new.begin() + (y + 1) * TOPK);
            for (int idx : b) if (idx < 0 || idx >= ny) ++leaked_inf;
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            size_t ia = 0, ib = 0, hit = 0;
            while (ia < a.size() && ib < b.size()) {
                if (a[ia] == b[ib]) { ++hit; ++ia; ++ib; }
                else if (a[ia] < b[ib]) ++ia;
                else ++ib;
            }
            overlap += static_cast<double>(hit) / TOPK;
        }
        overlap /= NT;
        check_ok("k_score_chunk_multi + 35-row parallel prefill select exact",
                 max_diff < 1e-4f && leaked_inf == 0 && bad_n == 0 && overlap > 0.999,
                 "diff=" + std::to_string(max_diff) + " overlap=" + std::to_string(overlap));

        std::vector<u32> queries(static_cast<size_t>(FIRST + NT) * 256u);
        std::vector<float> sc_page(static_cast<size_t>(NT) * CAP, -999.f);
#if FORGE_M5_KV8
        lanes::run(FIRST + NT, 256, [&] { k_idx_pack_q(iqv.data(), queries.data()); }, 887);
        constexpr int tiles = (NT + kIndexTile - 1) / kIndexTile;
        lanes::run(((NMAX + 63) / 64) * tiles, 32, [&] { k_idx_page_score(queries.data(), wp.data() + 128, poolIK.data(), pt.data(), sc_page.data(), NT, FIRST, POS0, CAP, tiles); }, 888);
#else
        std::vector<u32> keys(static_cast<size_t>(CAP) * 64u);
        lanes::run((NMAX + 63) / 64, 256, [&] { k_idx_page_pack(poolIK.data(), pt.data(), keys.data(), NMAX); }, 886);
        lanes::run(FIRST + NT, 256, [&] { k_idx_pack_q(iqv.data(), queries.data()); }, 887);
        constexpr int tiles = (NT + kIndexTile - 1) / kIndexTile;
        lanes::run(((NMAX + 63) / 64) * tiles, 32, [&] { k_idx_page_score(queries.data(), wp.data() + 128, keys.data(), sc_page.data(), NT, FIRST, POS0, CAP, tiles); }, 888);
#endif
        int wrong = 0;
        for (int y = 0; y < NT; ++y) {
            for (int i = 0; i < NMAX; ++i) {
                const size_t j = static_cast<size_t>(y) * CAP + i;
                wrong += i <= POS0 + FIRST + y ? !(std::fabs(sc_old[j] - sc_page[j]) < 1e-5f) :
                                                 !(std::isinf(sc_page[j]) && sc_page[j] < 0.f);
            }
        }
        check_ok("page scores: reverse pages, partial tail, future masked", !wrong, std::to_string(wrong));
        for (int g = 0; g < NT; g += 32) lanes::run(1, 256, [&] { k_idx_zero_m5(hist.data() + static_cast<size_t>(g) * 256u, state.data() + static_cast<size_t>(g) * 8u, std::min(32, NT - g), TOPK); }, 889);
        lanes::run(NT * 16, 256, [&] { k_idx_hist_byte_m5(sc_page.data(), state.data(), hist.data(), NT, NMAX, CAP, 16, 3); }, 890);
        std::vector<u32> ref_hist(hist.size());
        for (int y = 0; y < NT; ++y)
            for (int i = 0; i < NMAX; ++i) ++ref_hist[y * 256 + (m5_ordk(sc_page[(size_t) y * CAP + i]) >> 24)];
        check_ok("page scores: high byte counts match serial", ref_hist == hist);

        std::vector<float> ao(static_cast<size_t>(FIRST + NT) * 4096u, 0.f);
        lanes::run(NT, 256, [&] { k_attn_chunk(q.data(), poolK.data(), poolV.data(), pt.data(), sel_new.data(), nsel_new.data(), ao.data(), NT, FIRST); }, 869);
        std::vector<float> ao_got(ao.begin() + static_cast<size_t>(FIRST) * 4096u, ao.end());
        std::vector<double> ao_ref(static_cast<size_t>(NT) * 4096u, 0.0);
        for (int y = 0; y < NT; ++y) {
            for (int h = 0; h < kAttnHeads; ++h) {
                std::vector<double> lg(TOPK);
                double mx = -1e30;
                for (int s = 0; s < TOPK; ++s) {
                    const int jp = sel_new[static_cast<size_t>(y) * TOPK + s];
                    const size_t r = static_cast<size_t>(pt[static_cast<size_t>(jp >> 6)]) * 64u + static_cast<size_t>(jp & 63);
                    double d = 0.0;
                    for (int c = 0; c < 256; ++c)
                        d += static_cast<double>(q[static_cast<size_t>(FIRST + y) * 4096u + h * 256u + static_cast<size_t>(c)]) * pool_at(poolK.data(), r, c, kHeadDim);
                    lg[static_cast<size_t>(s)] = d * kAttnScale;
                    mx = std::max(mx, lg[static_cast<size_t>(s)]);
                }
                double den = 0.0;
                for (int s = 0; s < TOPK; ++s) {
                    lg[static_cast<size_t>(s)] = std::exp(lg[static_cast<size_t>(s)] - mx);
                    den += lg[static_cast<size_t>(s)];
                }
                for (int d = 0; d < 256; ++d) {
                    double acc = 0.0;
                    for (int s = 0; s < TOPK; ++s) {
                        const int jp = sel_new[static_cast<size_t>(y) * TOPK + s];
                        const size_t r = static_cast<size_t>(pt[static_cast<size_t>(jp >> 6)]) * 64u + static_cast<size_t>(jp & 63);
                        acc += lg[static_cast<size_t>(s)] * pool_at(poolV.data(), r, d, kHeadDim);
                    }
                    ao_ref[static_cast<size_t>(y) * 4096u + h * 256u + static_cast<size_t>(d)] = acc / den;
                }
            }
        }
        check_err("swizzled 32KiB k_attn_chunk vs fp64 (NT=35, POS0=4200)", rel_err(ao_got, ao_ref), 1.5e-3);
    }
}

#if FORGE_M5_KV8
void test_kv8() {
    {
        constexpr int T = 6;
        const float mags[T] = {1e-3f, 0.05f, 0.4f, 3.f, 40.f, 300.f};
        std::vector<float> kv(T * 512), ik(T * 132);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < 512; ++i) kv[static_cast<size_t>(t * 512 + i)] = g_rng.n() * mags[t] * (i % 37 == 0 ? 8.f : 1.f);
            for (int i = 0; i < 132; ++i) ik[static_cast<size_t>(t * 132 + i)] = g_rng.n() * mags[t];
        }
        for (int i = 64; i < 96; ++i) kv[static_cast<size_t>(3 * 512 + i)] = 0.f;
        std::vector<int> ws = {5, -1, 7, 64, 3, 9};
        std::vector<u32> curK(T * kKRow, 0u), curV(T * kKRow, 0u), curIK(T * kIKRow, 0u), poolK(80 * kKRow, 0u), poolV(80 * kKRow, 0u), poolIK(2 * kIKPage, 0u);
        lanes::run(T, 256, [&] { k_kvstore_paged_m5(kv.data(), ik.data(), curK.data(), curV.data(), curIK.data(), poolK.data(), poolV.data(), poolIK.data(), ws.data(), T, 512, 132, kHeadDim, kIdxDim); }, 901);
        int bad = 0, moved = 0;
        const auto same_as_fake = [&](const float* x, const u32* rows, int t, int dims) {
            for (int g = 0; g < dims / 32; ++g) {
                float m = 0.f;
                for (int d = 0; d < 32; ++d) m = std::max(m, std::fabs(x[g * 32 + d]));
                for (int d = 0; d < 32; ++d) {
                    const float want = fake_kv8(x[g * 32 + d], m), got = pool_at(rows, static_cast<size_t>(t), g * 32 + d, dims);
                    if (std::bit_cast<u32>(want) != std::bit_cast<u32>(got)) ++bad;
                }
            }
        };
        for (int t = 0; t < T; ++t) {
            same_as_fake(kv.data() + t * 512, curK.data(), t, kHeadDim);
            same_as_fake(kv.data() + t * 512 + 256, curV.data(), t, kHeadDim);
            same_as_fake(ik.data() + t * 132, curIK.data(), t, kIdxDim);
            const int s = ws[static_cast<size_t>(t)];
            if (s < 0) continue;
            moved += std::memcmp(poolK.data() + s * kKRow, curK.data() + t * kKRow, kKRow * 4) != 0;
            moved += std::memcmp(poolV.data() + s * kKRow, curV.data() + t * kKRow, kKRow * 4) != 0;
            for (int d = 0; d < kIdxDim; ++d) moved += std::bit_cast<u32>(ik_page_at(poolIK.data(), static_cast<size_t>(s), d)) != std::bit_cast<u32>(pool_at(curIK.data(), static_cast<size_t>(t), d, kIdxDim));
        }
        check_ok("KV8 store rounds exactly as the fake-8-bit kill-test build", bad == 0 && moved == 0, "bad=" + std::to_string(bad) + " moved=" + std::to_string(moved));
    }
    {
        constexpr int NT = 40, FIRST = 3, POS0 = 2400, NMAX = POS0 + FIRST + NT, CAP = (NMAX + 255) & ~255, NP = (NMAX + 63) / 64 + 1, TOPK = 2048;
        std::vector<u32> pt(NP);
        for (int i = 0; i < NP; ++i) pt[static_cast<size_t>(i)] = static_cast<u32>(NP - 1 - i);
        const auto phys = [&](int jp) { return static_cast<size_t>(pt[static_cast<size_t>(jp >> 6)]) * 64u + static_cast<size_t>(jp & 63); };
        const size_t ptoks = static_cast<size_t>(NP) * 64u;
        std::vector<u32> K(ptoks * kKRow, 0u), V(ptoks * kKRow, 0u), IK(static_cast<size_t>(NP) * kIKPage, 0u);
        std::vector<float> kv(static_cast<size_t>(NMAX) * 512u), ik(static_cast<size_t>(NMAX) * 128u);
        for (float& v : kv) v = g_rng.n() * 0.5f;
        for (float& v : ik) v = g_rng.n() * 0.4f;
        lanes::run(NMAX, 256, [&] { k_kv_chunk(kv.data(), ik.data(), K.data(), V.data(), IK.data(), pt.data(), NMAX, 0); }, 902);
        int rows_bad = 0;
        for (int jp = 0; jp < NMAX; ++jp) {
            const std::vector<float> kf(kv.begin() + jp * 512, kv.begin() + jp * 512 + 256), vf(kv.begin() + jp * 512 + 256, kv.begin() + jp * 512 + 512), qf(ik.begin() + jp * 128, ik.begin() + jp * 128 + 128);
            rows_bad += kv8_rows(kf, 1, kHeadDim) != std::vector<u32>(K.begin() + static_cast<std::ptrdiff_t>(phys(jp) * kKRow), K.begin() + static_cast<std::ptrdiff_t>((phys(jp) + 1) * kKRow));
            rows_bad += kv8_rows(vf, 1, kHeadDim) != std::vector<u32>(V.begin() + static_cast<std::ptrdiff_t>(phys(jp) * kKRow), V.begin() + static_cast<std::ptrdiff_t>((phys(jp) + 1) * kKRow));
            const std::vector<u32> want_ik = kv8_rows(qf, 1, kIdxDim);
            for (int d = 0; d < kIdxDim; ++d) rows_bad += std::bit_cast<u32>(ik_page_at(IK.data(), phys(jp), d)) != std::bit_cast<u32>(pool_at(want_ik.data(), 0, d, kIdxDim));
        }
        check_ok("KV8 prompt store writes the same rows as the host coder", rows_bad == 0, "bad=" + std::to_string(rows_bad));

        std::vector<float> iqv(static_cast<size_t>(FIRST + NT) * 512u), wp(static_cast<size_t>(FIRST + NT) * 132u), sc(static_cast<size_t>(NT) * CAP, -7.f);
        for (float& v : iqv) v = g_rng.n() * 0.35f;
        for (float& v : wp) v = g_rng.n() * 0.5f;
        const int gx = (NMAX + 255) / 256;
        lanes::run((NT + kScoreRows - 1) / kScoreRows * gx, 256, [&] { k_score_chunk(iqv.data(), wp.data() + 128, IK.data(), pt.data(), sc.data(), NT, FIRST, POS0, 132, CAP, gx); }, 903);
        std::vector<u32> kk(static_cast<size_t>(NMAX) * 64u);
        for (int jp = 0; jp < NMAX; ++jp)
            for (int i = 0; i < 64; ++i)
                kk[static_cast<size_t>(jp) * 64u + static_cast<size_t>(i)] = forge::ops::bf16_pair(f32_to_bf16(ik_page_at(IK.data(), phys(jp), 2 * i)) | (f32_to_bf16(ik_page_at(IK.data(), phys(jp), 2 * i + 1)) << 16));
        long same = 0, total = 0;
        double worst = 0.0, top = 0.0;
        for (int y = 0; y < NT; ++y) {
            const int t = FIRST + y, n = POS0 + t + 1;
            u32 qh[256];
            for (int i = 0; i < 256; ++i) qh[i] = forge::ops::pack_half(iqv[static_cast<size_t>(t * 512 + 2 * i)], iqv[static_cast<size_t>(t * 512 + 2 * i + 1)]);
            for (int jp = 0; jp < n; ++jp) {
                float s = 0.f;
                for (int h = 0; h < 4; ++h) {
                    float dot = 0.f;
                    for (int i = 0; i < 64; ++i) dot = forge::ops::fdot2(qh[h * 64 + i], kk[static_cast<size_t>(jp) * 64u + static_cast<size_t>(i)], dot);
                    s = dot > 0.f ? std::fmaf(wp[static_cast<size_t>(t * 132 + 128 + h)] * kIdxWScale, dot * (1.f / 256.f), s) : s;
                }
                const float got = sc[static_cast<size_t>(y) * CAP + static_cast<size_t>(jp)];
                same += got == s;
                ++total;
                worst = std::max(worst, std::fabs(static_cast<double>(got) - s));
                top = std::max(top, std::fabs(static_cast<double>(s)));
            }
        }
        check_ok("KV8 32-row prompt score matches the live 16-bit score", worst <= 1e-6 * top && same * 100 >= total * 99,
                 "same=" + std::to_string(same) + "/" + std::to_string(total) + " worst=" + std::to_string(worst) + " top=" + std::to_string(top));

        std::vector<u32> queries(static_cast<size_t>(FIRST + NT) * 256u);
        std::vector<float> sc_page(static_cast<size_t>(NT) * CAP, -7.f);
        lanes::run(FIRST + NT, 256, [&] { k_idx_pack_q(iqv.data(), queries.data()); }, 907);
        constexpr int tiles = (NT + kIndexTile - 1) / kIndexTile;
        lanes::run(((NMAX + 63) / 64) * tiles, 32, [&] { k_idx_page_score(queries.data(), wp.data() + 128, IK.data(), pt.data(), sc_page.data(), NT, FIRST, POS0, CAP, tiles); }, 908);
        int pg_bad = 0;
        double pg_worst = 0.0;
        for (int y = 0; y < NT; ++y) {
            const int end = POS0 + FIRST + y;
            for (int jp = 0; jp < NMAX; ++jp) {
                const float v = sc_page[static_cast<size_t>(y) * CAP + static_cast<size_t>(jp)];
                if (jp <= end) {
                    const double d = std::fabs(static_cast<double>(v) - sc[static_cast<size_t>(y) * CAP + static_cast<size_t>(jp)]);
                    pg_worst = std::max(pg_worst, d);
                    pg_bad += !(d <= 1e-6 * top);
                } else {
                    pg_bad += !(std::isinf(v) && v < 0.f);
                }
            }
        }
        check_ok("KV8 page pack + score matches 32-row score", pg_bad == 0, "bad=" + std::to_string(pg_bad) + " worst=" + std::to_string(pg_worst));

        std::vector<int> sel(static_cast<size_t>(NT) * TOPK, -1), nsel(NT, 0);
        lanes::run(NT, 256, [&] { k_idx_select_m5(sc.data(), sel.data(), nsel.data(), NT, FIRST, POS0, CAP, TOPK); }, 904);
        std::vector<float> q(static_cast<size_t>(FIRST + NT) * 4096u), ao(static_cast<size_t>(FIRST + NT) * 4096u, 0.f), ao19(static_cast<size_t>(FIRST + NT) * 4096u, 0.f);
        for (float& v : q) v = g_rng.n() * 0.3f;
        lanes::run(NT, 256, [&] { k_attn_chunk(q.data(), K.data(), V.data(), pt.data(), sel.data(), nsel.data(), ao.data(), NT, FIRST); }, 905);
        lanes::run(NT, 256, [&] { k_attn_chunk_v19(q.data(), K.data(), V.data(), pt.data(), sel.data(), nsel.data(), ao19.data(), NT, FIRST); }, 909);
        std::vector<float> got(ao.begin() + FIRST * 4096, ao.end()), got19(ao19.begin() + FIRST * 4096, ao19.end());
        std::vector<double> want(static_cast<size_t>(NT) * 4096u, 0.0);
        for (int y = 0; y < NT; ++y) {
            const int t = FIRST + y, nr = nsel[static_cast<size_t>(y)], ns = nr < 0 ? -nr : nr;
            for (int h = 0; h < kAttnHeads; ++h) {
                std::vector<double> lg(static_cast<size_t>(ns));
                double mx = -1e30, den = 0.0;
                for (int s = 0; s < ns; ++s) {
                    const int jp = nr < 0 ? s : sel[static_cast<size_t>(y) * TOPK + static_cast<size_t>(s)];
                    double d = 0.0;
                    for (int c = 0; c < 256; ++c) d += static_cast<double>(q[static_cast<size_t>(t) * 4096u + static_cast<size_t>(h * 256 + c)]) * kAttnScale * pool_at(K.data(), phys(jp), c, kHeadDim);
                    lg[static_cast<size_t>(s)] = d;
                    mx = std::max(mx, d);
                }
                for (double& v : lg) den += (v = std::exp(v - mx));
                for (int c = 0; c < 256; ++c) {
                    double acc = 0.0;
                    for (int s = 0; s < ns; ++s) {
                        const int jp = nr < 0 ? s : sel[static_cast<size_t>(y) * TOPK + static_cast<size_t>(s)];
                        acc += lg[static_cast<size_t>(s)] * pool_at(V.data(), phys(jp), c, kHeadDim);
                    }
                    want[static_cast<size_t>(y) * 4096u + static_cast<size_t>(h * 256 + c)] = acc / den;
                }
            }
        }
        check_err("KV8 swizzled prompt attention vs fp64 (scrambled pages)", rel_err(got, want), 2e-3, "nsel0=" + std::to_string(nsel[0]));
        check_err("KV8 v19 prompt attention vs fp64 (scrambled pages)", rel_err(got19, want), 2e-3, "nsel0=" + std::to_string(nsel[0]));
    }
}
#endif

void test_late_ring() {
    using namespace forge::ops;
    constexpr int T = 8, pairs = T * kTopK, cap = 64;
    std::vector<u32> table(static_cast<size_t>(kExperts) * 2u), pick(static_cast<size_t>(pairs));
    for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<u32>(i / 2);
    for (size_t i = 0; i < pick.size(); ++i) pick[i] = static_cast<u32>(i * 5u % static_cast<size_t>(kExperts));
    for (const u32 late : {0u, 9u}) {
        std::vector<u32> held(table.size(), 1u), ent(pick.size()), at(pick.size());
        std::vector<ChunkHead> head(1);
        std::vector<ChunkRun> runs(static_cast<size_t>(chunk_runs(kExperts, pairs) + kChunkWindows));
        lanes::run((kExperts * 2 + 255) / 256, 256, [&] { k_ring_table_m5(table.data(), &late, held.data(), kExperts * 2); }, 821);
        lanes::run(1, kExperts, [&] { k_chunk_group<kExperts, kTopK>(pick.data(), held.data(), head.data(), runs.data(), ent.data(), at.data(), pairs, cap); }, 822);
        const std::string told = std::to_string(head[0].runs) + " runs, " + std::to_string(head[0].held) + " held";
        if (!late) check_ok("a ring in time: every streamed expert runs", held == table && static_cast<int>(head[0].held) == pairs, told);
        else check_ok("a late ring: no expert runs on what is half there", head[0].runs == 0 && head[0].held == 0, told);
    }
}

void test_cpu_mixed_planes_and_activation() {
    using F = forge::bitplane::Mxfp4;
    using S = M5ExpertShape;
    auto fill_expert = [&](std::vector<uint8_t>& pa, std::vector<uint8_t>& pb) {
        pa.assign(S::A_BYTES, 0);
        pb.assign(S::B_BYTES, 0);
        auto fill_mat = [&](size_t weights, uint8_t* a_dst, uint8_t* b_dst, uint8_t* aux_dst, int8_t* lev_dst) {
            std::vector<uint8_t> codes(weights / 2), side(weights / 32);
            for (uint8_t& c : codes) c = static_cast<uint8_t>(g_rng.u());
            for (uint8_t& sc : side) sc = static_cast<uint8_t>(119 + g_rng.below(4));
            const bitplane::Source src = bitplane::separate<F>(codes.data(), side.data());
            bitplane::split<F>(src, weights, a_dst, b_dst, aux_dst);
            bitplane::find_levels<F>(a_dst, b_dst, aux_dst, weights, lev_dst);
        };
        fill_mat(static_cast<size_t>(S::UP) * S::DIM, pa.data(), pb.data(), pa.data() + S::AUX_AT, reinterpret_cast<int8_t*>(pa.data() + S::LEVELS_AT));
        fill_mat(static_cast<size_t>(S::DIM) * S::HID, pa.data() + S::UP_CODES, pb.data() + S::UP_CODES, pa.data() + S::AUX_AT + S::pad(S::UP_AUX), reinterpret_cast<int8_t*>(pa.data() + S::LEVELS_AT + 4));
    };

    std::vector<uint8_t> pa0, pb0, pa1, pb1, pa1_col;
    fill_expert(pa0, pb0);
    fill_expert(pa1, pb1);
    pa1_col = pa1;
    CpuColdExpertPool<S>::transpose_down_a_inplace(pa1_col.data());

    const auto tmp = std::filesystem::temp_directory_path() / ("m5_mixed_" + std::to_string(GetCurrentProcessId()));
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    const std::string p_a_row = (tmp / "a_row.bin").string();
    const std::string p_b_row = (tmp / "b_row.bin").string();
    const std::string p_a_mix = (tmp / "a_mix.bin").string();
    auto write2 = [](const std::string& p, const std::vector<uint8_t>& x0, const std::vector<uint8_t>& x1) {
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(x0.data()), static_cast<std::streamsize>(x0.size()));
        f.write(reinterpret_cast<const char*>(x1.data()), static_cast<std::streamsize>(x1.size()));
    };
    write2(p_a_row, pa0, pa1);
    write2(p_b_row, pb0, pb1);
    write2(p_a_mix, pa0, pa1_col);

    constexpr int B = 5, K = 2;
    std::vector<u32> pick(B * K);
    std::vector<float> weight(B * K), lat(B * kLatent);
    std::vector<uint8_t> held(kExperts, 0);
    for (int b = 0; b < B; ++b) {
        pick[b * K + 0] = 0u;
        pick[b * K + 1] = 1u;
        weight[b * K + 0] = 0.6f;
        weight[b * K + 1] = 0.4f;
    }
    for (float& v : lat) v = g_rng.n() * 0.5f;

    std::vector<float> out_ref(B * kLatent, 0.f), out_a_ram(B * kLatent, 0.f), out_b_ram(B * kLatent, 0.f), out_disk_mix(B * kLatent, 0.f);
    std::vector<float> out_ref3(3 * kLatent, 0.f), out_a_ram3(3 * kLatent, 0.f), out_b_ram3(3 * kLatent, 0.f);
    const std::vector<int> order = {0, 1};
    const std::vector<Card> no_cards;
    const std::vector<int> ram_a = {1, 0};
    const std::vector<int> ram_b = {0, 1};
    CpuPoolStats st_a{}, st_b{}, st_m{};

    {
        CpuColdExpertPool<S> ref_cpu(2, 4, 0, 0, p_a_row, p_b_row);
        ref_cpu.run_layer(B, K, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.f, out_ref.data(), nullptr, 0);
        ref_cpu.run_layer(3, K, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.f, out_ref3.data(), nullptr, 0);
    }
    {
        CpuColdExpertPool<S> cpu_a(2, 4, 1, 0, p_a_row, p_b_row);
        ExpertPool ep_a(order, no_cards, ram_a, 0);
        cpu_a.bind_expert_pool(&ep_a, 0);
        cpu_a.load_into_arena(0, -1, 0);
        cpu_a.run_layer(B, K, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.f, out_a_ram.data(), &st_a, 0);
        cpu_a.run_layer(3, K, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.f, out_a_ram3.data(), nullptr, 0);
    }
    {
        CpuColdExpertPool<S> cpu_b(2, 4, 0, 1, p_a_row, p_b_row);
        ExpertPool ep_b(order, no_cards, ram_b, 0);
        cpu_b.bind_expert_pool(&ep_b, 0);
        cpu_b.load_into_arena(-1, 0, 0);
        cpu_b.run_layer(B, K, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.f, out_b_ram.data(), &st_b, 0);
        cpu_b.run_layer(3, K, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.f, out_b_ram3.data(), nullptr, 0);
    }
    {
        CpuColdExpertPool<S> cpu_m(2, 4, 1, 0, p_a_mix, p_b_row);
        ExpertPool ep_m(order, no_cards, ram_a, 0);
        cpu_m.bind_expert_pool(&ep_m, 0);
        cpu_m.load_into_arena(0, -1, 0);
        cpu_m.run_layer(B, K, pick.data(), weight.data(), held.data(), lat.data(), kRelu2Clamp, 0.f, out_disk_mix.data(), &st_m, 0);
    }
    std::filesystem::remove_all(tmp);

    const std::vector<double> ref_d(out_ref.begin(), out_ref.end());
    const std::vector<double> ref3_d(out_ref3.begin(), out_ref3.end());
    check_err("mixed col_a=1 RAM + col_b=0 file vs row ref (T=5)", rel_err(out_a_ram, ref_d), 1e-5,
              "ram=" + std::to_string(st_a.ram_hits) + " ssd=" + std::to_string(st_a.ssd_reads));
    check_err("mixed col_a=1 RAM + col_b=0 file vs row ref (T=3)", rel_err(out_a_ram3, ref3_d), 1e-5);
    check_err("mixed col_a=0 file + col_b=1 RAM vs row ref (T=5)", rel_err(out_b_ram, ref_d), 1e-5,
              "ram=" + std::to_string(st_b.ram_hits) + " ssd=" + std::to_string(st_b.ssd_reads));
    check_err("mixed col_a=0 file + col_b=1 RAM vs row ref (T=3)", rel_err(out_b_ram3, ref3_d), 1e-5);
    check_err("mixed col_a=1 disk + col_b=0 file vs row ref (T=5)", rel_err(out_disk_mix, ref_d), 1e-5,
              "ram=" + std::to_string(st_m.ram_hits) + " ssd=" + std::to_string(st_m.ssd_reads));

    long long tanh_bad = 0;
    for (unsigned u = 0x39000000u; u <= 0x3f800000u; u += 64u) {
        alignas(32) float x[8], y[8];
        for (unsigned j = 0; j < 8u; ++j) x[j] = std::bit_cast<float>(u + j);
        _mm256_store_ps(y, CpuColdExpertPool<S>::tanh_positive(_mm256_load_ps(x)));
        for (unsigned j = 0; j < 8u; ++j) {
            if (std::bit_cast<uint32_t>(std::tanh(x[j])) != std::bit_cast<uint32_t>(y[j])) ++tanh_bad;
        }
    }
    const float edge_x[8] = {0.f, 0.89999998f, 0.9f, 1.f, 1.0000012f, 9.999999f, 10.f, 10.000002f};
    alignas(32) float edge_y[8];
    _mm256_store_ps(edge_y, CpuColdExpertPool<S>::tanh_positive(_mm256_loadu_ps(edge_x)));
    for (int j = 0; j < 8; ++j) {
        if (std::bit_cast<uint32_t>(std::tanh(edge_x[j])) != std::bit_cast<uint32_t>(edge_y[j])) ++tanh_bad;
    }
    check_ok("tanh_positive bit-exact vs std::tanh", tanh_bad == 0, "bad=" + std::to_string(tanh_bad));

    long long act_bad = 0, q_bad = 0, mask_bad = 0;
    const float clamps[] = {16.f, 0.f, -1.f, 1.f, 0.03f, 7.73f, 1e-30f, 1e31f, INFINITY, NAN};
    const size_t lens[] = {1, 7, 8, 9, 31, 32, 33, 63, 64, 95, 257, 4096};
    for (float cap : clamps) {
        for (size_t n : lens) {
            std::vector<float> x(n), a(n), b(n);
            for (size_t i = 0; i < n; ++i) x[i] = (i % 9 == 0) ? 0.f : g_rng.n() * 6.f;
            if (n >= 6) {
                x[0] = INFINITY;
                x[1] = NAN;
                x[2] = -INFINITY;
                x[3] = -0.f;
                x[4] = 0x1p-149f;
            }
            a = b = x;
            for (size_t i = 0; i < n; ++i) a[i] = cpu_sqrelu(x[i], cap);
            CpuColdExpertPool<S>::activate(b.data(), n, cap);
            if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) ++act_bad;

            std::vector<int8_t> qr(n), qv(n);
            std::vector<uint32_t> mask((n + 31u) / 32u, 0u);
            float top = 0.f;
            for (size_t i = 0; i < n; ++i) top = std::fmax(top, std::fabs(a[i]));
            const float sr = cpu_act_scale(top);
            const float inv = 1.f / sr;
            for (size_t i = 0; i < n; ++i) qr[i] = static_cast<int8_t>(std::lrint(a[i] * inv));
            float sv = 0.f;
            CpuColdExpertPool<S>::quantize_input(a.data(), n, qv.data(), &sv, mask.data());
            if (std::memcmp(&sr, &sv, 4) != 0 || qr != qv) ++q_bad;
            for (size_t i = 0; i < n; ++i) {
                if (((mask[i / 32u] >> (i % 32u)) & 1u) != (qr[i] != 0 ? 1u : 0u)) ++mask_bad;
            }
        }
    }
    check_ok("activate bit-exact vs cpu_sqrelu", act_bad == 0, "bad=" + std::to_string(act_bad));
    check_ok("quantize_input & masks bit-exact vs scalar", q_bad == 0 && mask_bad == 0,
             "q_bad=" + std::to_string(q_bad) + " mask_bad=" + std::to_string(mask_bad));

    std::vector<uint8_t> pb0_col = pb0, pa0_col = pa0;
    CpuColdExpertPool<S>::transpose_down_inplace(pa0_col.data(), pb0_col.data());
    constexpr int TN = 5;
    std::vector<int8_t> hq(static_cast<size_t>(TN) * kExpHidden);
    std::vector<float> hg(TN, 0.1f), o_mask(static_cast<size_t>(TN) * kLatent, 0.f), o_nomask(static_cast<size_t>(TN) * kLatent, 0.f);
    std::vector<uint32_t> masks(((TN + 3) / 4) * (kExpHidden / 32), 0u);
    for (int t = 0; t < TN; ++t) {
        std::vector<float> row(kExpHidden, 0.f);
        for (int c = 0; c < kExpHidden; ++c) {
            if ((c + t * 3) % 5 == 0) row[c] = g_rng.n() * 4.f;
        }
        CpuColdExpertPool<S>::quantize_input(row.data(), kExpHidden, hq.data() + static_cast<size_t>(t) * kExpHidden, &hg[t],
                                             masks.data() + static_cast<size_t>(t / 4) * (kExpHidden / 32));
    }
    {
        forge::cpu::Crew crew(8, std::chrono::microseconds(50));
        std::vector<std::atomic<int>> done(64);
        bool once = crew.size() >= 1, sees = true;
        for (int round = 0; round < 20000; ++round) {
            const int n = 1 + round % 64;
            for (int i = 0; i < n; ++i) done[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
            crew.run(n, [&](int who, int i) {
                sees = sees && who >= 0 && who < crew.size();
                done[static_cast<size_t>(i)].fetch_add(1, std::memory_order_relaxed);
            });
            for (int i = 0; i < n; ++i) once = once && done[static_cast<size_t>(i)].load(std::memory_order_relaxed) == 1;
            if (round % 2000 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check_ok("the crew does every task once, also after a rest", once && sees);
    }
    ThreadPool tp(4);
    CpuColdExpertPool<S>::down_col_gemv<true>(pa0_col.data(), pb0_col.data(), hq.data(), TN, hg.data(), o_mask.data(), tp, nullptr, masks.data());
    CpuColdExpertPool<S>::down_col_gemv<true>(pa0_col.data(), pb0_col.data(), hq.data(), TN, hg.data(), o_nomask.data(), tp, nullptr, nullptr);
    const bool mask_gemv_exact = (std::memcmp(o_mask.data(), o_nomask.data(), o_mask.size() * sizeof(float)) == 0);
    check_ok("down_col_gemv precomputed masks == scan (T=5)", mask_gemv_exact);

    constexpr int NB = 4, NCALLS = 6;
    PlanHead ph{NCALLS, 0, 0, 0};
    std::vector<PlaneCall> pc(NCALLS);
    for (int i = 0; i < NCALLS; ++i) pc[static_cast<size_t>(i)] = {static_cast<u32>(i), static_cast<u32>(i), static_cast<u32>(i), static_cast<u32>((i % 2 == 0) ? 0b1101u : 0b0110u)};
    for (int hd_test : {4096, 256}) {
        std::vector<float> hid_in(static_cast<size_t>(NCALLS * NB * hd_test));
        for (float& v : hid_in) v = g_rng.n() * 3.5f;
        std::vector<u32> hf_ref(static_cast<size_t>(NCALLS * NB * (hd_test / 4)), 0u), hf_256 = hf_ref;
        std::vector<float> sum_ref(static_cast<size_t>(NCALLS * NB * (hd_test / 32)), 0.f), sum_256 = sum_ref;
        std::vector<float> hn_ref(static_cast<size_t>(NCALLS * NB), 0.f), hn_256 = hn_ref;
        lanes::run(NCALLS * NB, 32, [&] {
            k_plane_mid_m5(&ph, pc.data(), hid_in.data(), hf_ref.data(), sum_ref.data(), hn_ref.data(), hd_test, hd_test, NB, kRelu2Clamp);
        }, 601 + hd_test);
        launch(602 + hd_test, NCALLS * NB, 256, k_plane_mid_256_m5, &ph, pc.data(), hid_in.data(), hf_256.data(), sum_256.data(), hn_256.data(), hd_test, hd_test, NB, kRelu2Clamp, 1);
        std::vector<u32> straight(hf_ref.size(), 0u);
        launch(603 + hd_test, NCALLS * NB, 256, k_plane_mid_256_m5, &ph, pc.data(), hid_in.data(), straight.data(), sum_256.data(), hn_256.data(), hd_test, hd_test, NB, kRelu2Clamp, 0);
        const bool plain_exact = straight == hf_ref;
        if (hd_test == 4096) {
            std::vector<u32> turned(hf_ref.size());
            const size_t words = static_cast<size_t>(hd_test / 4);
            for (size_t n = 0; n < NCALLS; ++n) {
                for (size_t i = 0; i < words * NB; ++i) turned[n * words * NB + ((i / NB % 32u) * 32u + i / NB / 32u) * NB + i % NB] = hf_ref[n * words * NB + i];
            }
            using Shape = M5ExpertShape;
            std::vector<u32> pool_a(NCALLS * (Shape::A_BYTES / 4)), pool_b(NCALLS * (Shape::B_BYTES / 4));
            for (u32& v : pool_a) v = g_rng.u() ^ (g_rng.u() << 16);
            for (u32& v : pool_b) v = g_rng.u() ^ (g_rng.u() << 16);
            for (size_t n = 0; n < NCALLS; ++n)
                for (size_t i = Shape::AUX_AT / 4; i < Shape::LEVELS_AT / 4; ++i) pool_a[n * (Shape::A_BYTES / 4) + i] = 0x76767676u + (pool_a[n * (Shape::A_BYTES / 4) + i] & 0x07070707u);
            std::vector<float> gain(NCALLS * NB, 0.25f), plain(NB * kLatent, 0.f), across(NB * kLatent, 0.f);
            launch(611, forge::ops::plane_down_coop_coal_jobs<Shape, 8>(), 256, forge::ops::k_plane_down_coop_coal<Shape, NB, 8>, &ph, pc.data(), pool_a.data(), pool_b.data(), hf_ref.data(), sum_ref.data(), hn_ref.data(), gain.data(), plain.data());
            launch(612, forge::ops::plane_down_coop_coal_jobs<Shape, 8>(), 256, forge::ops::k_plane_down_coop_coal<Shape, NB, 8, false, true>, &ph, pc.data(), pool_a.data(), pool_b.data(), hf_256.data(), sum_256.data(), hn_256.data(), gain.data(), across.data());
            check_err("the down half reads turned activations to the same sums", rel_err(across, std::vector<double>(plain.begin(), plain.end())), 3e-6);
            check_ok("the down half gives something", plain[0] != 0.f);
            hf_ref = std::move(turned);
        }
        const bool mid_exact = plain_exact && (hf_ref == hf_256) &&
                               (std::memcmp(sum_ref.data(), sum_256.data(), sum_ref.size() * sizeof(float)) == 0) &&
                               (std::memcmp(hn_ref.data(), hn_256.data(), hn_ref.size() * sizeof(float)) == 0);
        check_ok(hd_test == 4096 ? "k_plane_mid_256_m5 bit-exact vs 32t (hd=4096)" : "k_plane_mid_256_m5 bit-exact vs 32t (hd=256)", mid_exact);
    }

    {
        constexpr int NL = 2, HE_CK = 128, SE_CK = 256;
        std::vector<float> lH0(HE_CK), lH1(HE_CK), lS0(SE_CK), lS1(SE_CK);
        for (float& v : lH0) v = g_rng.n();
        for (float& v : lH1) v = g_rng.n();
        for (float& v : lS0) v = g_rng.n();
        for (float& v : lS1) v = g_rng.n();
        const auto refH0 = lH0, refH1 = lH1, refS0 = lS0, refS1 = lS1;
        std::vector<float> ckH(4 * NL * HE_CK, 0.f), ckS(4 * NL * SE_CK, 0.f);
        std::vector<unsigned long long> hp = {
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(lH0.data())),
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(lH1.data()))};
        std::vector<unsigned long long> sp = {
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(lS0.data())),
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(lS1.data()))};
        lanes::run(NL * 32, 256, [&] {
            k_save_gdp_ckpt_all_m5(hp.data(), sp.data(), ckH.data() + 2 * NL * HE_CK, ckS.data() + 2 * NL * SE_CK, NL, HE_CK, SE_CK);
        }, 620);
        std::fill(lH0.begin(), lH0.end(), 0.f);
        std::fill(lH1.begin(), lH1.end(), 0.f);
        std::fill(lS0.begin(), lS0.end(), 0.f);
        std::fill(lS1.begin(), lS1.end(), 0.f);
        lanes::run(NL * 32, 256, [&] {
            k_load_gdp_ckpt_all_m5(ckH.data() + 2 * NL * HE_CK, ckS.data() + 2 * NL * SE_CK, hp.data(), sp.data(), NL, HE_CK, SE_CK);
        }, 621);
        check_ok("GPU VRAM checkpoint save/load ring bit-exact", lH0 == refH0 && lH1 == refH1 && lS0 == refS0 && lS1 == refS1);
    }

    {
        constexpr int NE_BENCH = 24, B_BENCH = 4, K_BENCH = 6;
        std::vector<uint8_t> bulk_a(static_cast<size_t>(NE_BENCH) * S::A_BYTES);
        std::vector<uint8_t> bulk_b(static_cast<size_t>(NE_BENCH) * S::B_BYTES);
        for (int e = 0; e < NE_BENCH; ++e) {
            const auto& src_a = (e & 1) ? pa1 : pa0;
            const auto& src_b = (e & 1) ? pb1 : pb0;
            std::memcpy(bulk_a.data() + static_cast<size_t>(e) * S::A_BYTES, src_a.data(), S::A_BYTES);
            std::memcpy(bulk_b.data() + static_cast<size_t>(e) * S::B_BYTES, src_b.data(), S::B_BYTES);
        }
        CpuColdExpertPool<S> cpu1(NE_BENCH, 1);
        CpuColdExpertPool<S> cpu8(NE_BENCH, 8);
        for (int e = 0; e < NE_BENCH; ++e) {
            cpu1.register_direct(e, (e & 1) ? pa1.data() : pa0.data(), (e & 1) ? pb1.data() : pb0.data(), true);
        }
        cpu8.transpose_direct_range(bulk_a.data(), bulk_b.data(), NE_BENCH, true);
        for (int e = 0; e < NE_BENCH; ++e) {
            cpu8.register_direct(e, bulk_a.data() + static_cast<size_t>(e) * S::A_BYTES,
                                 bulk_b.data() + static_cast<size_t>(e) * S::B_BYTES, true);
        }
        std::vector<u32> pk(B_BENCH * K_BENCH);
        std::vector<float> wt(B_BENCH * K_BENCH, 1.0f / K_BENCH), lt(B_BENCH * kLatent);
        std::vector<uint8_t> nh(NE_BENCH, 0);
        for (int i = 0; i < B_BENCH * K_BENCH; ++i) pk[static_cast<size_t>(i)] = static_cast<u32>(i % NE_BENCH);
        for (float& v : lt) v = g_rng.n() * 0.4f;
        std::vector<float> o1(B_BENCH * kLatent, 0.f), o8(B_BENCH * kLatent, 0.f);
        cpu1.run_layer(B_BENCH, K_BENCH, pk.data(), wt.data(), nh.data(), lt.data(), kRelu2Clamp, 0.f, o1.data());
        cpu8.run_layer(B_BENCH, K_BENCH, pk.data(), wt.data(), nh.data(), lt.data(), kRelu2Clamp, 0.f, o8.data());
        const std::vector<double> o1_d(o1.begin(), o1.end());
        check_err("1-barrier 8t col-major multi-expert vs 1t row ref (24 exp, B=4)", rel_err(o8, o1_d), 1e-5);
        const auto tb0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 30; ++it) {
            cpu8.run_layer(B_BENCH, K_BENCH, pk.data(), wt.data(), nh.data(), lt.data(), kRelu2Clamp, 0.f, o8.data());
        }
        const double layer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count() / 30.0;
        std::printf("BENCH 1-barrier 8t col-major 24 experts (B=4): %.3f ms/layer (%.3f ms/expert)\n", layer_ms, layer_ms / NE_BENCH);

        forge::cpu::ChunkLane<S> cl_row(4), cl_col(4);
        constexpr int T_CL = 32, K_CL = 4;
        std::vector<u32> cl_pick(T_CL * K_CL);
        std::vector<float> cl_w(T_CL * K_CL, 0.25f), cl_lat(T_CL * kLatent);
        std::vector<uint8_t> cl_held(NE_BENCH, 0);
        for (int i = 0; i < T_CL * K_CL; ++i) cl_pick[static_cast<size_t>(i)] = static_cast<u32>((i * 7 + 3) % NE_BENCH);
        for (float& v : cl_lat) v = g_rng.n() * 0.45f;
        std::vector<float> cl_out_row(T_CL * kLatent, 0.f), cl_out_col(T_CL * kLatent, 0.f);
        cl_row.run(T_CL, K_CL, NE_BENCH, cl_pick.data(), cl_w.data(), cl_held.data(), cl_lat.data(), cl_out_row.data(),
                   [&](int e) {
                       return forge::cpu::PlanePair{(e & 1) ? pa1.data() : pa0.data(), (e & 1) ? pb1.data() : pb0.data()};
                   },
                   [](float* x, int n) { CpuColdExpertPool<S>::activate(x, static_cast<size_t>(n), kRelu2Clamp); });
        cl_col.run(T_CL, K_CL, NE_BENCH, cl_pick.data(), cl_w.data(), cl_held.data(), cl_lat.data(), cl_out_col.data(),
                   [&](int e) {
                       return forge::cpu::PlanePair{bulk_a.data() + static_cast<size_t>(e) * S::A_BYTES,
                                                    bulk_b.data() + static_cast<size_t>(e) * S::B_BYTES};
                   },
                   [](float* x, int n) { CpuColdExpertPool<S>::activate(x, static_cast<size_t>(n), kRelu2Clamp); });
        const bool cl_exact = (std::memcmp(cl_out_row.data(), cl_out_col.data(), cl_out_row.size() * sizeof(float)) == 0);
        check_ok("ChunkLane zero-skip col-major == row-major bit-exact (T=32)", cl_exact);

        std::vector<uint8_t> half = pa0;
        const uint32_t marks[2] = {forge::cpu::chunk::kColumnsA, 0u};
        std::memcpy(half.data() + S::LEVELS_AT + 8, marks, sizeof marks);
        const auto act = [](float* x, int n) { CpuColdExpertPool<S>::activate(x, static_cast<size_t>(n), kRelu2Clamp); };
        std::string refused;
        std::vector<float> cl_out(cl_out_row.size(), 0.f);
        try {
            cl_row.run(T_CL, K_CL, NE_BENCH, cl_pick.data(), cl_w.data(), cl_held.data(), cl_lat.data(), cl_out.data(),
                       [&](int e) { return forge::cpu::PlanePair{e == 3 ? half.data() : (e & 1) ? pa1.data() : pa0.data(), (e & 1) ? pb1.data() : pb0.data()}; }, act);
        } catch (const std::runtime_error& e) {
            refused = e.what();
        }
        check_ok("ChunkLane refuses an expert half kept by columns", !refused.empty(), refused);
        cl_row.run(T_CL, K_CL, NE_BENCH, cl_pick.data(), cl_w.data(), cl_held.data(), cl_lat.data(), cl_out.data(),
                   [&](int e) { return forge::cpu::PlanePair{(e & 1) ? pa1.data() : pa0.data(), (e & 1) ? pb1.data() : pb0.data()}; }, act);
        check_ok("ChunkLane reads on after a refusal", std::memcmp(cl_out.data(), cl_out_row.data(), cl_out.size() * sizeof(float)) == 0);

        std::vector<PlaneView> pv_src(NE_BENCH);
        for (int e = 0; e < NE_BENCH; ++e) {
            pv_src[static_cast<size_t>(e)] = {bulk_a.data() + static_cast<size_t>(e) * S::A_BYTES,
                                              bulk_b.data() + static_cast<size_t>(e) * S::B_BYTES, true};
        }
        CpuColdExpertPool<S> cpu_src(NE_BENCH, 8);
        cpu_src.bind_source([&](int64_t key) { return pv_src[static_cast<size_t>(key)]; });
        std::vector<float> o_src(B_BENCH * kLatent, 0.f);
        cpu_src.run_layer(B_BENCH, K_BENCH, pk.data(), wt.data(), nh.data(), lt.data(), kRelu2Clamp, 0.f, o_src.data(), nullptr, 0);
        check_err("1-barrier 8t run_columns(source_) vs 1t row ref", rel_err(o_src, o1_d), 1e-5);
    }
}

}

template <forge::ops::Grid G, forge::ops::Act A>
void test_wide_tiles() {
    using namespace forge::ops;
    constexpr int rows = 128, cols = 512, nt = 256, first = 128, span = 768, ld = rows + 9;
    const auto layout = lane_rows(G, rows + 64, span);
    std::vector<u32> w(layout.bytes / 4u), x((size_t) nt * cols / 2u);
    for (auto& v : w) v = g_rng.u() & (G == Grid::Fp6 ? ~0u : 0xBFBFBFBFu);
    for (size_t i = layout.step / 4; i < layout.tail / 4; ++i) w[i] = g_rng.u() & 0x03030303u;
    for (auto& v : x) v = pack_half(g_rng.n(), g_rng.n());
    std::vector<float> scale(nt), ref(nt * ld, 0.125f), got = ref;
    for (auto& v : scale) v = g_rng.n();
    const auto S = w.data() + layout.step / 4;
    constexpr int n = rows / 64 * nt / 32;
    const int origin = lane_origin(64, first);
    lanes::run(n, 128, [&] { k_chunk_gemm<LaneReader<G>, A>(w.data(), S, x.data(), scale.data(), ref.data(), rows, cols, rows + 64, origin, nt, ld, 4, 1, kRelu2Clamp); }, 893);
    lanes::run(n / 4, 128, [&] { k_chunk_wide<G, A>(w.data(), S, x.data(), scale.data(), got.data(), cols, rows + 64, origin, nt, ld, 4, 1, kRelu2Clamp); }, 894);
    check_err(G == Grid::Fp6 ? "128-token fp6 and offset plus add" : "128-token fp8 and offset plus add",
              rel_err(got, std::vector<double>(ref.begin(), ref.end())), 1e-5);
}

template <bool Two>
void test_turn_chunk() {
    constexpr int T = 4;
    constexpr size_t N = (size_t) T * kDim, W = N / 2;
    std::vector<float> R(N * kStreams), u(N), more(N), g0(kDim), g1(kDim), a(N), b(N), inv(4 * T);
    for (auto* v : {&R, &u, &more, &g0, &g1}) for (float& x : *v) x = g_rng.n();
    std::vector<float> S = R;
    std::vector<u32> x(4 * W);
    for (int add = 0; add < 2; ++add) {
        lanes::run(T, 256, [&] { k_write_m5(R.data(), u.data(), more.data(), 0.3f, 0.7f, 1.1f, 0.99f, 0.95f, 0.91f, kDim, T, add); }, 901);
        lanes::run(T, 256, [&] { k_read_m5(R.data(), a.data(), g0.data(), b.data(), g1.data(), 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, kDim, T, 1, kNormEps); }, 902);
        for (int o = 0; o < 2; ++o) {
            const std::vector<float>& from = o ? b : a;
            for (int t = 0; t < T; ++t) {
                const float* const row = from.data() + (size_t) t * kDim;
                float most = 0.f;
                for (int d = 0; d < kDim; ++d) most = std::max(most, std::fabs(row[d]));
                const int e = std::clamp(140 - (int) (__builtin_bit_cast(u32, most) >> 23), -100, 100);
                inv[(size_t) (o * T + t)] = std::ldexp(1.f, -e);
                for (int d = 0; d < kDim; d += 2) {
                    x[(size_t) o * W + (size_t) (d / 128 * T + t) * 64 + (size_t) (d % 128 / 2)] = pack_half(row[d] * std::ldexp(1.f, e), row[d + 1] * std::ldexp(1.f, e));
                }
            }
        }
        lanes::run(T, 256, [&] { k_turn_chunk<Two>(S.data(), u.data(), more.data(), g0.data(), x.data() + 2 * W, inv.data() + 2 * T, g1.data(), x.data() + 3 * W, inv.data() + 3 * T,
                                                  0.3f, 0.7f, 1.1f, 0.99f, 0.95f, 0.91f, 0.2f, 0.5f, 0.9f, 0.6f, 0.4f, 0.1f, T, add, kNormEps); }, 905);
        const size_t outs = Two ? 2 : 1;
        check_ok("one visit writes, reads, norms and packs the same bits",
                 !std::memcmp(R.data(), S.data(), R.size() * 4) && !std::memcmp(x.data(), x.data() + 2 * W, outs * W * 4) && !std::memcmp(inv.data(), inv.data() + 2 * T, outs * T * 4),
                 Two ? "two images" : "one image");
    }
}

int main(int argc, char** argv) {
    const std::string dll_path = resolve_dll_path(argc, argv);
    test_dll_abi_exports(dll_path);
    test_paged_dsa_and_tree_masking();
    test_gdp_tree_staging_and_commit();
    test_scout();
    test_active_columns();
    test_head_argmax_and_topk();
    test_stage_and_commit_dsa();
    test_epb_folding_policy();
    test_block_readout_taps();
    test_booked_steps<1>();
    test_booked_steps<forge::mistral_dll::kSubBatch>();
    test_late_parts<1>();
    test_late_parts<forge::mistral_dll::kSubBatch>();
    test_pick_after_failure();
    test_hot_pick_scout_and_survival();
    test_parallel_dsa_indexer();
    test_late_ring();
#if FORGE_M5_KV8
    test_kv8();
#endif
    g_whole = true;
    test_paged_dsa_and_tree_masking();
    test_hot_pick_scout_and_survival();
    test_parallel_dsa_indexer();
    test_gdp_tree_staging_and_commit();
    test_stage_and_commit_dsa();
    test_block_readout_taps();
    test_cpu_mixed_planes_and_activation();
    g_whole = false;
    check_ok("the earlier checks also ran as booked steps", g_booked > 20);
    test_cpu_mixed_planes_and_activation();
    test_turn_chunk<false>();
    test_turn_chunk<true>();
    test_wide_tiles<forge::ops::Grid::Fp6, forge::ops::Act::None>();
    test_wide_tiles<forge::ops::Grid::Fp6, forge::ops::Act::Relu2>();
    test_wide_tiles<forge::ops::Grid::Fp8, forge::ops::Act::None>();
    test_wide_tiles<forge::ops::Grid::Fp8, forge::ops::Act::Relu2>();
    std::printf("TEST_MISTRAL5_DLL %s (%d failures)\n", g_bad ? "FAILED" : "OK", g_bad);
    return g_bad ? 1 : 0;
}
