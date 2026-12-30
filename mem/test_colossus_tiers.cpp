#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef FORGE_HOST_ONLY
#define FORGE_HOST_ONLY 1
#endif

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../core/cpu/cpu_pool.hpp"
#include "hip_mover.hpp"
#include "mmap_table.hpp"
#include "store.hpp"
#include "tier_stream.hpp"

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

uint32_t mix_word(uint32_t tag, uint32_t idx) {
    uint32_t x = tag * 0x9E3779B9u ^ (idx + 0x7F4A7C15u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

void fill_pattern(uint8_t* dst, size_t bytes, uint32_t tag) {
    uint32_t* w = reinterpret_cast<uint32_t*>(dst);
    const size_t n = bytes / 4;
    for (size_t i = 0; i < n; ++i) {
        w[i] = mix_word(tag, static_cast<uint32_t>(i));
    }
    for (size_t i = n * 4; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>((tag + i * 31u) & 0xFFu);
    }
}

bool verify_pattern(const uint8_t* src, size_t bytes, uint32_t tag, size_t* bad_off = nullptr) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(src);
    const size_t n = bytes / 4;
    for (size_t i = 0; i < n; ++i) {
        if (w[i] != mix_word(tag, static_cast<uint32_t>(i))) {
            if (bad_off) *bad_off = i * 4;
            return false;
        }
    }
    for (size_t i = n * 4; i < bytes; ++i) {
        if (src[i] != static_cast<uint8_t>((tag + i * 31u) & 0xFFu)) {
            if (bad_off) *bad_off = i;
            return false;
        }
    }
    return true;
}

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double pos = q * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double t = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - t) + vals[hi] * t;
}

struct TempDir {
    fs::path path;
    explicit TempDir(const fs::path& p) : path(p) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    explicit AlignedBuf(size_t n) : bytes(n) {
        if (n > 0) {
            ptr = static_cast<uint8_t*>(VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            require(ptr != nullptr, "VirtualAlloc failed for AlignedBuf");
        }
    }
    ~AlignedBuf() {
        if (ptr) VirtualFree(ptr, 0, MEM_RELEASE);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

void write_file_chunked(const fs::path& p, uint64_t total_bytes, uint32_t chunk_bytes, auto&& fill_fn) {
    HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    require(h != INVALID_HANDLE_VALUE, "CreateFileW write failed: " + p.string());
    AlignedBuf buf(chunk_bytes);
    uint64_t off = 0;
    while (off < total_bytes) {
        const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(chunk_bytes, total_bytes - off));
        fill_fn(buf.ptr, off, n);
        DWORD wrote = 0;
        const BOOL ok = WriteFile(h, buf.ptr, n, &wrote, nullptr);
        if (!ok || wrote != n) {
            CloseHandle(h);
            throw std::runtime_error("WriteFile failed: " + p.string());
        }
        off += n;
    }
    FlushFileBuffers(h);
    CloseHandle(h);
}

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    require(in.good(), "failed to open text file: " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void run_cmd_checked(const std::string& cmd) {
    const int rc = std::system(cmd.c_str());
    require(rc == 0, "command failed (" + std::to_string(rc) + "): " + cmd);
}

std::string json_field_raw(const std::string& json, const std::string& key, size_t start = 0) {
    const std::string pat = "\"" + key + "\":";
    const size_t pos = json.find(pat, start);
    require(pos != std::string::npos, "missing JSON key: " + key);
    size_t i = pos + pat.size();
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
    if (i < json.size() && json[i] == '"') {
        const size_t end = json.find('"', i + 1);
        require(end != std::string::npos, "unterminated JSON string for key: " + key);
        return json.substr(i + 1, end - i - 1);
    }
    if (i < json.size() && json[i] == '[') {
        size_t depth = 0;
        size_t end = i;
        while (end < json.size()) {
            if (json[end] == '[') ++depth;
            else if (json[end] == ']') {
                if (--depth == 0) return json.substr(i, end - i + 1);
            }
            ++end;
        }
        throw std::runtime_error("unterminated JSON array for key: " + key);
    }
    size_t end = i;
    while (end < json.size() && json[end] != ',' && json[end] != '}' && json[end] != ']' && json[end] != '\n' && json[end] != '\r' && json[end] != ' ') ++end;
    return json.substr(i, end - i);
}

void test_tier1_planner(const fs::path& forge_dir, const fs::path& tmp_dir) {
    const fs::path py_script = forge_dir / "planner.py";
    require(fs::exists(py_script), "planner.py missing: " + py_script.string());

    const std::vector<std::tuple<std::string, int, std::string, std::string>> cases = {
        {"glimmer-1.5-30b", 1, "vram_only", "vram_resident"},
        {"qwen4-35b-a3b", 1, "vram_only", "vram_resident"},
        {"dense-70b-q4", 2, "vram_plus_ram", "dense_layer_ahead_h2d"},
        {"dense-120b-q4", 3, "vram_ram_nvme", "dense_nvme_layer_stream"},
        {"mistral5-flash-422b-t2", 3, "vram_ram_nvme", "moe_bitplane_nvme_mmap"},
    };

    for (const auto& [model, tier_num, label, strategy] : cases) {
        const fs::path out_json = tmp_dir / (model + ".plan.json");
        const std::string cmd = "python -B \"" + py_script.string() + "\" " + model + " --cards 3,6,12 --json \"" + out_json.string() + "\" >nul";
        run_cmd_checked(cmd);
        const std::string j = read_text_file(out_json);
        const size_t tier_pos = j.find("\"tier\":");
        require(tier_pos != std::string::npos, "missing tier section for " + model);
        require(json_field_raw(j, "number", tier_pos) == std::to_string(tier_num), model + " tier number mismatch");
        require(json_field_raw(j, "label", tier_pos) == label, model + " tier label mismatch");
        require(json_field_raw(j, "strategy", tier_pos) == strategy, model + " tier strategy mismatch");
        require(json_field_raw(j, "large_pages_enabled", tier_pos) == "true", model + " large_pages_enabled expected true");
        require(json_field_raw(j, "barrier_us_per_bar", tier_pos) == "0.373", model + " barrier_us_per_bar expected 0.373");
        const size_t stor_pos = j.find("\"storage\":", tier_pos);
        require(stor_pos != std::string::npos, model + " missing storage policy");
        require(json_field_raw(j, "urgent_drive", stor_pos) == "C", model + " urgent_drive expected C");
        require(json_field_raw(j, "overflow_drive", stor_pos) == "A", model + " overflow_drive expected A");
        require(json_field_raw(j, "equal_stripe_slower_than_c", stor_pos) == "true", model + " equal_stripe_slower_than_c expected true");
        if (tier_num == 1) {
            require(json_field_raw(j, "ram_layers", tier_pos) == "0", model + " ram_layers must be 0");
            require(json_field_raw(j, "nvme_layers", tier_pos) == "0", model + " nvme_layers must be 0");
            require(json_field_raw(j, "kv_offloaded", tier_pos) == "false", model + " kv_offloaded must be false");
            if (model == "qwen4-35b-a3b") {
                const size_t pool_pos = j.find("\"pool\":");
                require(pool_pos != std::string::npos, "qwen4 missing pool section");
                const std::string ram_slots = json_field_raw(j, "ram_slots", pool_pos);
                require(ram_slots.find("0") != std::string::npos && ram_slots.find(",") == std::string::npos, "qwen4 ram_slots must be [0]");
                require(json_field_raw(j, "ssd", pool_pos) == "0", "qwen4 ssd must be 0");
            }
        }
        std::printf("TIER1_PLAN model=%s tier=%d label=%s strategy=%s vram_layers=%s ram_layers=%s nvme_layers=%s ok=1\n",
                    model.c_str(),
                    tier_num,
                    label.c_str(),
                    strategy.c_str(),
                    json_field_raw(j, "vram_layers", tier_pos).c_str(),
                    json_field_raw(j, "ram_layers", tier_pos).c_str(),
                    json_field_raw(j, "nvme_layers", tier_pos).c_str());
    }

    const fs::path check_py = tmp_dir / "check_tier1_cards.py";
    {
        std::ofstream pf(check_py);
        pf << "import json, pathlib, sys\n";
        pf << "d = pathlib.Path(sys.argv[1])\n";
        pf << "for name in ('glimmer-1.5-30b', 'qwen4-35b-a3b', 'dense-70b-q4', 'dense-120b-q4', 'mistral5-flash-422b-t2'):\n";
        pf << "    p = json.loads((d / f'{name}.plan.json').read_text(encoding='utf-8'))\n";
        pf << "    for c in p['cards']:\n";
        pf << "        assert c['vram_used'] <= c['vram_budget'], (name, c)\n";
        pf << "    r = p['ram']\n";
        pf << "    assert r['tables'] + r['experts'] + r['dense_stream'] + r['kv_offload'] + r['scratch'] <= r['budget'], (name, r)\n";
        pf << "    if name in ('glimmer-1.5-30b', 'qwen4-35b-a3b'):\n";
        pf << "        assert p['tier']['number'] == 1 and p['tier']['ram_layers'] == 0 and p['tier']['nvme_layers'] == 0\n";
        pf << "        assert p['tier']['keep_l0']['enabled'] is False\n";
        pf << "    if name == 'mistral5-flash-422b-t2':\n";
        pf << "        pb = p['pool']['plane_bytes']\n";
        pf << "        assert len(pb) == 2 and pb[0] > 0 and pb[1] > 0\n";
        pf << "print('TIER1_JSON_ASSERTIONS_OK')\n";
    }
    run_cmd_checked("python -B \"" + check_py.string() + "\" \"" + tmp_dir.string() + "\"");
    std::printf("TIER1_PASS\n");
}

void test_tier2_pool_mmap_and_layer_ring(const fs::path& tmp_dir) {
    forge::cpu::HeteroSpinPool pool;
    require(!pool.initialized(), "pool must start uninitialized");
    require(pool.init(forge::cpu::PoolProfile::HybridPhys, 200, 100, false, false), "pool.init failed");
    require(pool.initialized(), "pool must be initialized after init");
    require(pool.worker_count() >= 2, "expected >= 2 workers in HybridPhys");

    forge::cpu::AlignedArena lp_arena;
    require(!lp_arena.allocate((std::numeric_limits<size_t>::max)() - 16u, true, true), "AlignedArena overflow guard failed");
    require(lp_arena.allocate(4ull << 20, true, true), "AlignedArena 4 MiB allocation failed");
    fill_pattern(lp_arena.ptr, 4ull << 20, 0x11223344u);
    require(verify_pattern(lp_arena.ptr, 4ull << 20, 0x11223344u), "AlignedArena pattern verify failed");
    std::printf("TIER2_LARGE_PAGES used_large_pages=%d page_bytes=%zu locked=%d err=%lu\n",
                lp_arena.used_large_pages ? 1 : 0, lp_arena.page_bytes, lp_arena.locked ? 1 : 0, lp_arena.last_error);
    lp_arena.release();

    const int barrier_iters = 5000;
    struct alignas(64) WorkerCount {
        uint64_t n = 0;
    };
    {
        forge::cpu::HeteroSpinPool ppool;
        require(ppool.init(forge::cpu::PoolProfile::POnlyPhys, 200, 100, true, false), "ppool.init failed");
        std::vector<WorkerCount> pcounts(ppool.worker_count());
        const auto pbt0 = std::chrono::steady_clock::now();
        for (int i = 0; i < barrier_iters; ++i) {
            ppool.parallel_for(ppool.worker_count(), [&](uint32_t wid, uint32_t b, uint32_t e) {
                pcounts[wid].n += (e - b);
            }, forge::cpu::SplitMode::Equal, 1);
        }
        const auto pbt1 = std::chrono::steady_clock::now();
        const double p_us = std::chrono::duration<double, std::micro>(pbt1 - pbt0).count() / double(barrier_iters);
        uint64_t psum = 0;
        for (const auto& c : pcounts) psum += c.n;
        require(psum == uint64_t(barrier_iters) * ppool.worker_count(), "P-only barrier item count mismatch");
        std::printf("TIER2_SPIN_BARRIER profile=POnlyPhys workers=%u iters=%d us_per_bar=%.3f\n", ppool.worker_count(), barrier_iters, p_us);
    }
    std::vector<WorkerCount> counts(pool.worker_count());
    const auto bt0 = std::chrono::steady_clock::now();
    for (int i = 0; i < barrier_iters; ++i) {
        pool.parallel_for(pool.worker_count(), [&](uint32_t wid, uint32_t b, uint32_t e) {
            counts[wid].n += (e - b);
        }, forge::cpu::SplitMode::Equal, 1);
    }
    const auto bt1 = std::chrono::steady_clock::now();
    const double us_per_bar = std::chrono::duration<double, std::micro>(bt1 - bt0).count() / double(barrier_iters);
    uint64_t bar_sum = 0;
    for (const auto& c : counts) bar_sum += c.n;
    require(bar_sum == uint64_t(barrier_iters) * pool.worker_count(), "barrier item count mismatch");
    std::printf("TIER2_SPIN_BARRIER profile=HybridPhys workers=%u iters=%d us_per_bar=%.3f\n", pool.worker_count(), barrier_iters, us_per_bar);

    for (auto mode : {forge::cpu::SplitMode::Weighted, forge::cpu::SplitMode::Equal, forge::cpu::SplitMode::Dynamic}) {
        constexpr uint32_t kItems = 1024;
        std::vector<std::atomic<uint32_t>> hits(kItems);
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);
        auto fn = [&](uint32_t wid, uint32_t b, uint32_t e) {
            require(wid >= 1 && wid < pool.worker_count(), "async worker_id out of range");
            for (uint32_t idx = b; idx < e; ++idx) {
                hits[idx].fetch_add(1u, std::memory_order_relaxed);
            }
        };
        const uint64_t ticket = pool.submit_async(kItems, fn, mode, 16);
        require(ticket != 0, "submit_async returned 0 ticket with >1 workers");
        pool.wait_done(ticket);
        require(pool.is_done(ticket), "is_done must be true after wait_done");
        for (uint32_t idx = 0; idx < kItems; ++idx) {
            require(hits[idx].load() == 1u, "async item coverage mismatch");
        }
    }

    pool.set_spin_iters(0);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    {
        std::atomic<uint32_t> parked_sum{0};
        auto fn = [&](uint32_t, uint32_t b, uint32_t e) {
            parked_sum.fetch_add(e - b, std::memory_order_relaxed);
        };
        const uint64_t t = pool.submit_async(256, fn, forge::cpu::SplitMode::Dynamic, 8);
        pool.wait_done(t);
        require(parked_sum.load() == 256u, "condvar idle wakeup failed");
    }
    pool.set_spin_iters(forge::cpu::HeteroSpinPool::kDefaultSpinIters);

    constexpr uint64_t kRows = 1024;
    constexpr size_t kRowBytes = 16384;
    constexpr uint64_t kBaseOff = 123;
    const fs::path mmap_path = tmp_dir / "cold_experts_mmap.bin";
    write_file_chunked(mmap_path, kBaseOff + kRows * kRowBytes, 1u << 20, [&](uint8_t* buf, uint64_t off, uint32_t n) {
        std::memset(buf, 0x5A, n);
        for (uint64_t r = 0; r < kRows; ++r) {
            const uint64_t rs = kBaseOff + r * kRowBytes;
            const uint64_t re = rs + kRowBytes;
            const uint64_t os = std::max(off, rs);
            const uint64_t oe = std::min(off + n, re);
            if (os < oe) {
                if (os == rs && oe == re) {
                    fill_pattern(buf + (os - off), kRowBytes, 0x400000u + uint32_t(r));
                } else {
                    std::vector<uint8_t> row(kRowBytes);
                    fill_pattern(row.data(), kRowBytes, 0x400000u + uint32_t(r));
                    std::memcpy(buf + (os - off), row.data() + (os - rs), size_t(oe - os));
                }
            }
        }
    });

    forge::MmapTable table;
    table.open({mmap_path, kBaseOff, kRows, kRowBytes, true, true});
    require(table.is_open() && table.row_count() == kRows, "MmapTable open failed");

    constexpr uint32_t kTasks = 96;
    std::vector<std::vector<float>> task_sums(kTasks);
    std::vector<std::vector<uint64_t>> task_picks(kTasks);
    for (uint32_t t = 0; t < kTasks; ++t) {
        const size_t cnt = (t % 2 == 0) ? 16 : 80;
        task_picks[t].resize(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            task_picks[t][i] = (uint64_t(t) * 37u + uint64_t(i) * 19u) % kRows;
        }
        task_sums[t].assign(cnt, 0.0f);
    }

    auto async_cold = [&](uint32_t, uint32_t b, uint32_t e) {
        std::vector<uint8_t> gathered;
        for (uint32_t t = b; t < e; ++t) {
            const auto& picks = task_picks[t];
            gathered.resize(picks.size() * kRowBytes);
            table.gather(picks, gathered.data(), true);
            for (size_t i = 0; i < picks.size(); ++i) {
                const uint8_t* row = gathered.data() + i * kRowBytes;
                require(verify_pattern(row, kRowBytes, 0x400000u + uint32_t(picks[i])), "MmapTable concurrent gather mismatch");
                const uint32_t* w = reinterpret_cast<const uint32_t*>(row);
                float acc = 0.0f;
                for (size_t k = 0; k < 64; ++k) acc += static_cast<float>(w[k] & 0xFFFFu);
                task_sums[t][i] = acc;
            }
        }
    };

    const auto ov0 = std::chrono::steady_clock::now();
    const uint64_t cold_ticket = pool.submit_async(kTasks, async_cold, forge::cpu::SplitMode::Dynamic, 4);
    const auto ov_ret = std::chrono::steady_clock::now();

    forge::HipMoverConfig ecfg;
    ecfg.cards = {
        {0, 0, 8, 2ull << 20, 26.5},
        {1, 0, 8, 2ull << 20, 6.8},
        {2, 0, 8, 2ull << 20, 3.4},
    };
    ecfg.pin_mode = forge::HostPinMode::PinnedAuto;
    ecfg.high_priority_streams = true;
    ecfg.max_pinned_bytes = 64ull << 20;
    forge::HipCopyEngine engine(ecfg);
    require(engine.h2d_priority(0) == -1 && engine.d2h_priority(0) == -1, "expected high-priority streams");

    constexpr int kLayers = 16;
    const std::array<size_t, 3> slice_bytes = {1048576, 524288, 262144};
    std::vector<std::vector<uint8_t>> ram_layers(kLayers);
    std::vector<forge::LayerDesc> descs(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const size_t total = slice_bytes[0] + slice_bytes[1] + slice_bytes[2] + slice_bytes[0];
        ram_layers[l].resize(total);
        size_t off = 0;
        for (int s = 0; s < 4; ++s) {
            const int card = (s < 3) ? (s + 1) : 1;
            const size_t len = (s < 3) ? slice_bytes[size_t(s)] : slice_bytes[0];
            fill_pattern(ram_layers[l].data() + off, len, 0x700000u + uint32_t(l * 16 + s));
            descs[size_t(l)].slices.push_back({card, 0, len, ram_layers[l].data() + off});
            off += len;
        }
    }

    forge::LayerRing ring(engine, descs, 2, nullptr, 2);
    ring.release(-1);
    ring.release(999);
    std::vector<uint8_t> readback(1048576);
    for (int pass = 0; pass < 2; ++pass) {
        ring.prefetch_ahead(0, 2);
        for (int l = 0; l < kLayers; ++l) {
            if (l + 1 < kLayers) ring.prefetch(l + 1);
            forge::LayerView v = ring.acquire(l);
            require(v.layer == l && v.slices.size() == 4, "LayerRing acquire view mismatch");
            for (size_t s = 0; s < v.slices.size(); ++s) {
                const auto& sv = v.slices[s];
                engine.download_sync(sv.card_1based - 1, readback.data(), sv.dev_ptr, size_t(sv.bytes));
                require(verify_pattern(readback.data(), size_t(sv.bytes), 0x700000u + uint32_t(l * 16 + int(s))),
                        "Tier 2 LayerRing parity mismatch layer=" + std::to_string(l) + " slice=" + std::to_string(s));
            }
            ring.release(l);
            if (l + 2 < kLayers) ring.prefetch(l + 2);
        }
    }

    pool.wait_done(cold_ticket);
    const auto ov1 = std::chrono::steady_clock::now();
    for (uint32_t t = 0; t < kTasks; ++t) {
        for (size_t i = 0; i < task_picks[t].size(); ++i) {
            const uint32_t tag = 0x400000u + uint32_t(task_picks[t][i]);
            float expect = 0.0f;
            for (size_t k = 0; k < 64; ++k) expect += static_cast<float>(mix_word(tag, uint32_t(k)) & 0xFFFFu);
            require(task_sums[t][i] == expect, "async cold expert float parity mismatch");
        }
    }

    {
        forge::HipMoverConfig mcfg;
        mcfg.cards = {{0, 2, 8, 65536, 26.5}};
        mcfg.plane_bytes = {65536, 0};
        mcfg.planes = 1;
        mcfg.alloc_device_slots = false;
        forge::HipCopyEngine ext_eng(mcfg);
        void* ext_ptr = ext_eng.alloc_device(0, 2 * 65536);
        {
            forge::HipMover mov(ext_eng, mcfg);
            mov.bind_external_device_memory(1, 0, ext_ptr);
        }
        ext_eng.free_device(0, ext_ptr);
    }

    {
        const uint32_t n_exp = 16;
        const size_t a_sz = 16384;
        const size_t b_sz = 12288;
        const uint64_t levels_at = 4096;
        const uint64_t a_at = 8192;
        const uint64_t b_at = a_at + uint64_t(n_exp) * a_sz;
        const fs::path bp_path = tmp_dir / "tier2_store.planes";
        std::vector<uint8_t> raw(b_at + uint64_t(n_exp) * b_sz, 0);
        forge::bitplane::Head h{};
        std::memcpy(h.magic, forge::bitplane::MAGIC, 8);
        h.experts = n_exp;
        h.parts = 1;
        h.a_stride = a_sz;
        h.b_stride = b_sz;
        h.levels_at = levels_at;
        h.a_at = a_at;
        h.b_at = b_at;
        std::memcpy(raw.data(), &h, sizeof(h));
        for (uint32_t e = 0; e < n_exp; ++e) {
            fill_pattern(raw.data() + a_at + uint64_t(e) * a_sz, a_sz, 0x910000u + e * 2u);
            fill_pattern(raw.data() + b_at + uint64_t(e) * b_sz, b_sz, 0x910000u + e * 2u + 1u);
        }
        write_file_chunked(bp_path, raw.size(), 1u << 20, [&](uint8_t* dst, uint64_t off, uint32_t n) {
            std::memcpy(dst, raw.data() + off, n);
        });
        forge::HipMoverConfig mcfg;
        mcfg.cards = {{0, 4, 16, 16384, 26.5}, {1, 4, 16, 16384, 6.8}};
        mcfg.plane_bytes = {a_sz, b_sz};
        mcfg.planes = 2;
        forge::HipMover mover(mcfg);
        forge::Setup ss;
        ss.file = bp_path;
        for (uint32_t e = 0; e < n_exp; ++e) ss.hottest_first.push_back(int(e));
        ss.cards = {{4, 2}, {4, 2}};
        ss.picks = 4;
        ss.spare = 2;
        ss.reserve = 0;
        ss.watch_ms = 50;
        ss.free = [] { return int64_t(64) << 20; };
        forge::Store store(ss, mover);
        for (int step = 0; step < 6; ++step) {
            (void)store.begin_step();
            int req[4] = {(step * 3) % int(n_exp), (step * 3 + 5) % int(n_exp), (step * 3 + 9) % int(n_exp), (step * 3 + 11) % int(n_exp)};
            uint8_t both[4] = {1, 1, 1, 1};
            forge::Spot spots[4]{};
            store.serve(req, both, spots, 0);
            std::vector<uint8_t> tmp(a_sz);
            for (int i = 0; i < 4; ++i) {
                if (spots[i].card > forge::RAM) {
                    mover.engine().download_sync(spots[i].card - 1, tmp.data(), mover.device_slot_ptr(spots[i].card, spots[i].slot, 0), a_sz);
                    require(verify_pattern(tmp.data(), a_sz, 0x910000u + uint32_t(req[i]) * 2u), "Store+HipMover VRAM plane A mismatch");
                    mover.engine().download_sync(spots[i].card - 1, tmp.data(), mover.device_slot_ptr(spots[i].card, spots[i].slot, 1), b_sz);
                    require(verify_pattern(tmp.data(), b_sz, 0x910000u + uint32_t(req[i]) * 2u + 1u), "Store+HipMover VRAM plane B mismatch");
                } else {
                    store.wait(spots[i]);
                    require(verify_pattern(spots[i].plane[0], a_sz, 0x910000u + uint32_t(req[i]) * 2u), "Store+HipMover RAM plane A mismatch");
                    require(verify_pattern(spots[i].plane[1], b_sz, 0x910000u + uint32_t(req[i]) * 2u + 1u), "Store+HipMover RAM plane B mismatch");
                }
            }
            store.done(0);
        }
    }

    const double submit_ret_ms = std::chrono::duration<double, std::milli>(ov_ret - ov0).count();
    const double overlap_total_ms = std::chrono::duration<double, std::milli>(ov1 - ov0).count();
    std::printf("TIER2_OVERLAP submit_return_ms=%.3f total_ms=%.3f layers_streamed=%d h2d_bytes=%llu\n",
                submit_ret_ms, overlap_total_ms, int(ring.stats().layers_acquired),
                static_cast<unsigned long long>(ring.stats().h2d_bytes));
    std::atomic<uint32_t> shutdown_done{0};
    auto slow_fn = [&](uint32_t, uint32_t b, uint32_t e) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        shutdown_done.fetch_add(e - b, std::memory_order_relaxed);
    };
    (void)pool.submit_async(64, slow_fn, forge::cpu::SplitMode::Equal, 1);
    pool.shutdown();
    require(!pool.initialized(), "pool must be uninitialized after shutdown");
    require(shutdown_done.load() == 64u, "shutdown did not drain in-flight submit_async");
    std::printf("TIER2_PASS\n");
}

void test_storage_asymmetry_and_urgent_shard(const fs::path& tmp_dir, forge::DiskBackend backend) {
    const fs::path shard_c = tmp_dir / "shard_c.bin";
    const fs::path shard_a = tmp_dir / "shard_a.bin";
    constexpr uint64_t kStripe = 1ull << 20;
    constexpr uint64_t kChunksC = 82;
    constexpr uint64_t kChunksA = 18;
    const std::vector<int> weights = {82, 18};

    auto chunk_tag = [](int shard, uint64_t local_chunk) {
        return 0xA0000000u ^ (uint32_t(shard) << 20) ^ uint32_t(local_chunk);
    };

    write_file_chunked(shard_c, kChunksC * kStripe, uint32_t(kStripe), [&](uint8_t* dst, uint64_t off, uint32_t n) {
        fill_pattern(dst, n, chunk_tag(0, off / kStripe));
    });
    write_file_chunked(shard_a, kChunksA * kStripe, uint32_t(kStripe), [&](uint8_t* dst, uint64_t off, uint32_t n) {
        fill_pattern(dst, n, chunk_tag(1, off / kStripe));
    });

    bool threw_bad_urgent = false;
    try {
        forge::DiskConfig bad;
        bad.files = {shard_c, shard_a};
        bad.urgent_shard = 2;
        forge::Disk d(bad);
    } catch (const std::invalid_argument&) {
        threw_bad_urgent = true;
    }
    require(threw_bad_urgent, "Disk must reject out-of-range urgent_shard");

    forge::DiskConfig dcfg;
    dcfg.files = {shard_c, shard_a};
    dcfg.stripe_bytes = kStripe;
    dcfg.stripe_weights = weights;
    dcfg.urgent_shard = 0;
    dcfg.queue_depth = 32;
    dcfg.backend = backend;
    forge::Disk disk(dcfg);
    const char* bname = (disk.active_backend() == forge::DiskBackend::IoRing) ? "IoRing" : "IOCP";

    AlignedBuf urg_buf(kStripe);
    for (int i = 0; i < 8; ++i) {
        std::atomic<int> st{forge::FROM_DISK};
        disk.read_urgent({uint64_t(i) * kStripe, urg_buf.ptr, uint32_t(kStripe), &st});
        st.wait(forge::FROM_DISK, std::memory_order_acquire);
        require(st.load() == forge::FULL, "read_urgent failed");
        require(verify_pattern(urg_buf.ptr, kStripe, chunk_tag(0, uint64_t(i))), "read_urgent data mismatch");
    }
    require(disk.shard_bytes_read(0) == 8ull * kStripe, "urgent decode must hit shard 0");
    require(disk.shard_bytes_read(1) == 0ull, "urgent decode must not touch shard 1 (A:)");
    require(disk.urgent_bytes_read() == 8ull * kStripe, "urgent_bytes_read mismatch");

    constexpr uint64_t kBulkBytes = 100ull * kStripe;
    AlignedBuf bulk_buf(kStripe * 4);
    std::atomic<int> bulk_st{forge::FROM_DISK};
    const uint64_t s0_before = disk.shard_bytes_read(0);
    const uint64_t s1_before = disk.shard_bytes_read(1);
    for (uint64_t off = 0; off < kBulkBytes; off += kStripe) {
        bulk_st.store(forge::FROM_DISK, std::memory_order_relaxed);
        disk.read({off, bulk_buf.ptr, uint32_t(kStripe), &bulk_st}, false);
        if (off == 0) disk.hurry(&bulk_st);
        bulk_st.wait(forge::FROM_DISK, std::memory_order_acquire);
        require(bulk_st.load() == forge::FULL, "striped bulk read failed");
        const uint64_t cidx = off / kStripe;
        const int exp_shard = (cidx < 82) ? 0 : 1;
        const uint64_t exp_local = (cidx < 82) ? cidx : (cidx - 82);
        require(verify_pattern(bulk_buf.ptr, kStripe, chunk_tag(exp_shard, exp_local)), "striped bulk data mismatch");
    }
    const uint64_t cross_off = 81ull * kStripe + 524288ull;
    bulk_st.store(forge::FROM_DISK, std::memory_order_relaxed);
    disk.read({cross_off, bulk_buf.ptr, uint32_t(kStripe), &bulk_st}, false);
    bulk_st.wait(forge::FROM_DISK, std::memory_order_acquire);
    require(bulk_st.load() == forge::FULL, "cross-stripe MultiTrack read failed");
    std::vector<uint8_t> ref_first(kStripe), ref_second(kStripe);
    fill_pattern(ref_first.data(), kStripe, chunk_tag(0, 81));
    fill_pattern(ref_second.data(), kStripe, chunk_tag(1, 0));
    require(std::memcmp(bulk_buf.ptr, ref_first.data() + 524288, 524288) == 0, "cross-stripe shard 0 half mismatch");
    require(std::memcmp(bulk_buf.ptr + 524288, ref_second.data(), 524288) == 0, "cross-stripe shard 1 half mismatch");

    const uint64_t d0 = disk.shard_bytes_read(0) - s0_before;
    const uint64_t d1 = disk.shard_bytes_read(1) - s1_before;
    std::printf("TIER3_SHARD_POLICY backend=%s urgent_c_mb=%.2f urgent_a_mb=%.2f bulk_c_mb=%.2f bulk_a_mb=%.2f ratio=%.3f\n",
                bname,
                double(s0_before) / double(1ull << 20),
                0.0,
                double(d0) / double(1ull << 20),
                double(d1) / double(1ull << 20),
                double(d0) / double(d0 + d1));
    require(d0 == 82ull * kStripe + 524288ull && d1 == 18ull * kStripe + 524288ull, "weighted 82/18 byte split mismatch");
}

void test_tier3_dense_nvme(const fs::path& tmp_dir, forge::DiskBackend backend, int ram_depth) {
    const fs::path pack = tmp_dir / ("dense_nvme_r" + std::to_string(ram_depth) + ".bin");
    constexpr int kLayers = 24;
    const std::array<size_t, 3> slice_sz = {4ull << 20, 2ull << 20, 2ull << 20};
    const uint64_t layer_bytes = slice_sz[0] + slice_sz[1] + slice_sz[2];
    write_file_chunked(pack, uint64_t(kLayers) * layer_bytes, uint32_t(layer_bytes), [&](uint8_t* dst, uint64_t off, uint32_t) {
        const uint32_t l = static_cast<uint32_t>(off / layer_bytes);
        size_t cur = 0;
        for (int s = 0; s < 3; ++s) {
            fill_pattern(dst + cur, slice_sz[size_t(s)], 0xC10000u + l * 8u + uint32_t(s));
            cur += slice_sz[size_t(s)];
        }
    });

    forge::DiskConfig dcfg;
    dcfg.files = {pack};
    dcfg.queue_depth = 32;
    dcfg.backend = backend;
    forge::Disk disk(dcfg);
    const char* bname = (disk.active_backend() == forge::DiskBackend::IoRing) ? "IoRing" : "IOCP";

    forge::HipMoverConfig ecfg;
    ecfg.cards = {
        {0, 0, 8, 4ull << 20, 26.5},
        {1, 0, 8, 2ull << 20, 6.8},
        {2, 0, 8, 2ull << 20, 3.4},
    };
    ecfg.pin_mode = forge::HostPinMode::PinnedAuto;
    ecfg.max_pinned_bytes = 128ull << 20;
    forge::HipCopyEngine engine(ecfg);

    std::vector<forge::LayerDesc> layers(kLayers);
    std::vector<uint8_t> unaligned_ram(1000);
    fill_pattern(unaligned_ram.data(), unaligned_ram.size(), 0xFACE1234u);
    for (int l = 0; l < kLayers; ++l) {
        uint64_t off = uint64_t(l) * layer_bytes;
        if (l == 0) {
            layers[size_t(l)].slices.push_back({1, 0, unaligned_ram.size(), unaligned_ram.data()});
        }
        for (int s = 0; s < 3; ++s) {
            layers[size_t(l)].slices.push_back({s + 1, off, slice_sz[size_t(s)], nullptr});
            off += slice_sz[size_t(s)];
        }
    }

    forge::LayerRing ring(engine, layers, 2, &disk, ram_depth);
    ring.prefetch(0);
    ring.release(0);

    std::vector<uint8_t> readback(4ull << 20);
    std::vector<double> stalls_us;
    stalls_us.reserve(kLayers);
    const auto t_start = std::chrono::steady_clock::now();
    ring.prefetch_ahead(0, ram_depth);
    for (int l = 0; l < kLayers; ++l) {
        const auto s0 = std::chrono::steady_clock::now();
        forge::LayerView v = ring.acquire(l);
        const auto s1 = std::chrono::steady_clock::now();
        stalls_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
        const size_t nvme_first = (l == 0) ? 1 : 0;
        if (l == 0) {
            engine.download_sync(0, readback.data(), v.slices[0].dev_ptr, size_t(v.slices[0].bytes));
            require(verify_pattern(readback.data(), size_t(v.slices[0].bytes), 0xFACE1234u), "mixed unaligned ram_ptr slice mismatch");
        }
        for (size_t s = 0; s < 3; ++s) {
            const auto& sv = v.slices[nvme_first + s];
            engine.download_sync(sv.card_1based - 1, readback.data(), sv.dev_ptr, size_t(sv.bytes));
            require(verify_pattern(readback.data(), size_t(sv.bytes), 0xC10000u + uint32_t(l * 8 + int(s))),
                    "Tier 3 Dense LayerRing mismatch layer=" + std::to_string(l) + " slice=" + std::to_string(s));
        }
        ring.release(l);
        if (l + 1 < kLayers) ring.prefetch_ahead(l + 1, ram_depth);
        ring.pump();
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t_end - t_start).count();
    const double mb = double(disk.bytes_read()) / double(1ull << 20);
    const double mb_s = mb / std::max(secs, 1e-9);
    const uint64_t raw_bytes_before = disk.bytes_read();
    const auto r_start = std::chrono::steady_clock::now();
    std::vector<double> raw_stalls_us;
    raw_stalls_us.reserve(kLayers);
    ring.prefetch_ahead(0, ram_depth);
    for (int l = 0; l < kLayers; ++l) {
        const auto s0 = std::chrono::steady_clock::now();
        (void)ring.acquire(l);
        const auto s1 = std::chrono::steady_clock::now();
        raw_stalls_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
        ring.release(l);
        if (l + 1 < kLayers) ring.prefetch_ahead(l + 1, ram_depth);
        ring.pump();
    }
    const auto r_end = std::chrono::steady_clock::now();
    const double raw_secs = std::chrono::duration<double>(r_end - r_start).count();
    const double raw_mb = double(disk.bytes_read() - raw_bytes_before) / double(1ull << 20);
    const double raw_mb_s = raw_mb / std::max(raw_secs, 1e-9);
    std::printf("TIER3_DENSE backend=%s ram_depth=%d bytes_mb=%.2f verified_mb_s=%.1f raw_mb_s=%.1f p50_us=%.1f p95_us=%.1f p99_us=%.1f raw_p50_us=%.1f raw_p95_us=%.1f raw_p99_us=%.1f\n",
                bname,
                ram_depth,
                mb,
                mb_s,
                raw_mb_s,
                percentile(stalls_us, 0.50),
                percentile(stalls_us, 0.95),
                percentile(stalls_us, 0.99),
                percentile(raw_stalls_us, 0.50),
                percentile(raw_stalls_us, 0.95),
                percentile(raw_stalls_us, 0.99));
    require(ring.stats().layers_acquired == uint64_t(kLayers) * 2ull, "LayerRing acquired count mismatch");
}

void test_tier3_moe_expert_stream(const fs::path& tmp_dir, forge::DiskBackend backend) {
    const fs::path pack = tmp_dir / "mistral5_like_experts.bin";
    constexpr int kExperts = 96;
    constexpr size_t kPlaneA = 1048576;
    constexpr size_t kPlaneB = 917504;
    constexpr uint64_t kAAt = 0;
    constexpr uint64_t kBAt = uint64_t(kExperts) * kPlaneA;
    const uint64_t total_bytes = kBAt + uint64_t(kExperts) * kPlaneB;

    write_file_chunked(pack, total_bytes, uint32_t(1ull << 20), [&](uint8_t* dst, uint64_t off, uint32_t n) {
        uint64_t cur = 0;
        while (cur < n) {
            const uint64_t abs = off + cur;
            const bool is_b = abs >= kBAt;
            const uint64_t rel = is_b ? (abs - kBAt) : abs;
            const size_t stride = is_b ? kPlaneB : kPlaneA;
            const uint64_t exp = rel / stride;
            const uint64_t in_e = rel % stride;
            const size_t take = static_cast<size_t>(std::min<uint64_t>(n - cur, stride - in_e));
            const uint32_t tag = (is_b ? 0xE2000000u : 0xE1000000u) + uint32_t(exp);
            if (in_e == 0 && take == stride) {
                fill_pattern(dst + cur, take, tag);
            } else {
                std::vector<uint8_t> tmp(stride);
                fill_pattern(tmp.data(), stride, tag);
                std::memcpy(dst + cur, tmp.data() + in_e, take);
            }
            cur += take;
        }
    });

    forge::DiskConfig dcfg;
    dcfg.files = {pack};
    dcfg.queue_depth = 32;
    dcfg.backend = backend;
    forge::Disk disk(dcfg);
    const char* bname = (disk.active_backend() == forge::DiskBackend::IoRing) ? "IoRing" : "IOCP";

    forge::HipMoverConfig ecfg;
    ecfg.cards = {
        {0, 0, 8, kPlaneA, 26.5},
        {1, 0, 8, kPlaneA, 6.8},
        {2, 0, 8, kPlaneA, 3.4},
    };
    ecfg.pin_mode = forge::HostPinMode::PinnedAuto;
    ecfg.max_pinned_bytes = 128ull << 20;
    forge::HipCopyEngine engine(ecfg);

    forge::ExpertStreamConfig scfg;
    scfg.experts = kExperts;
    scfg.planes = 2;
    scfg.plane_bytes = {kPlaneA, kPlaneB};
    scfg.a_at = kAAt;
    scfg.b_at = kBAt;
    scfg.a_stride = kPlaneA;
    scfg.b_stride = kPlaneB;
    scfg.card_ring_slots = {6, 4, 2};
    scfg.ram_cache_slots = 24;
    scfg.ring_banks = 2;
    forge::ExpertStream stream(engine, disk, scfg);

    bool threw_overflow = false;
    try {
        std::vector<int> too_many(13);
        std::iota(too_many.begin(), too_many.end(), 0);
        (void)stream.submit_wave(too_many);
    } catch (const std::runtime_error&) {
        threw_overflow = true;
    }
    require(threw_overflow, "ExpertStream must reject wave exceeding bank capacity");

    std::vector<int> resident_place(kExperts, forge::SSD);
    std::vector<int> resident_slot(kExperts, -1);
    for (int e = 0; e < 8; ++e) {
        resident_place[size_t(e)] = 1;
        resident_slot[size_t(e)] = e;
    }

    constexpr int kWaves = 28;
    std::mt19937 rng(20261226u);
    std::vector<double> stalls_us;
    stalls_us.reserve(kWaves);
    std::vector<uint8_t> readback(kPlaneA);

    struct WavePlan {
        std::vector<int> experts;
        std::vector<uint8_t> both;
        uint64_t wid = 0;
    };
    auto make_plan = [&](int w) {
        WavePlan wp;
        wp.experts.reserve(10);
        wp.both.reserve(10);
        wp.experts.push_back(w % 8);
        wp.both.push_back(1);
        for (int i = 0; i < 8; ++i) {
            const int e = 8 + ((w * 7 + int(rng() % 80)) % (kExperts - 8));
            wp.experts.push_back(e);
            wp.both.push_back(static_cast<uint8_t>(i % 3 != 0 ? 1 : 0));
        }
        wp.experts.push_back(wp.experts[1]);
        wp.both.push_back(1);
        return wp;
    };

    const auto t0 = std::chrono::steady_clock::now();
    WavePlan cur = make_plan(0);
    cur.wid = stream.submit_wave(cur.experts, cur.both.data(), resident_place.data(), resident_slot.data());
    for (int w = 0; w < kWaves; ++w) {
        WavePlan nxt;
        if (w + 1 < kWaves) {
            nxt = make_plan(w + 1);
            nxt.wid = stream.submit_wave(nxt.experts, nxt.both.data(), resident_place.data(), resident_slot.data());
        }
        const auto s0 = std::chrono::steady_clock::now();
        const auto staged = stream.acquire_wave(cur.wid);
        const auto s1 = std::chrono::steady_clock::now();
        stalls_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
        for (const auto& se : staged) {
            if (se.resident) continue;
            engine.download_sync(se.card_1based - 1, readback.data(), se.dev_a, kPlaneA);
            require(verify_pattern(readback.data(), kPlaneA, 0xE1000000u + uint32_t(se.expert)),
                    "ExpertStream plane A mismatch expert=" + std::to_string(se.expert));
            if (se.has_b) {
                engine.download_sync(se.card_1based - 1, readback.data(), se.dev_b, kPlaneB);
                require(verify_pattern(readback.data(), kPlaneB, 0xE2000000u + uint32_t(se.expert)),
                        "ExpertStream plane B mismatch expert=" + std::to_string(se.expert));
            }
        }
        stream.release_wave(cur.wid);
        cur = std::move(nxt);
    }
    const auto t1 = std::chrono::steady_clock::now();

    std::atomic<int> thread_err{0};
    auto worker_fn = [&](int tid) {
        try {
            for (int i = 0; i < 6; ++i) {
                std::vector<int> exps = {8 + (tid * 17 + i * 3) % 40, 8 + (tid * 17 + i * 3 + 1) % 40};
                uint8_t wb[2] = {1, 0};
                const uint64_t wid = stream.submit_wave(exps, wb, resident_place.data(), resident_slot.data(), tid);
                stream.pump();
                const auto staged = stream.acquire_wave(wid);
                std::vector<uint8_t> local(kPlaneA);
                for (const auto& se : staged) {
                    engine.download_sync(se.card_1based - 1, local.data(), se.dev_a, kPlaneA);
                    require(verify_pattern(local.data(), kPlaneA, 0xE1000000u + uint32_t(se.expert)),
                            "concurrent ExpertStream plane A mismatch");
                    if (se.has_b) {
                        engine.download_sync(se.card_1based - 1, local.data(), se.dev_b, kPlaneB);
                        require(verify_pattern(local.data(), kPlaneB, 0xE2000000u + uint32_t(se.expert)),
                                "concurrent ExpertStream plane B mismatch");
                    }
                }
                stream.release_wave(wid);
            }
        } catch (...) {
            thread_err.store(1, std::memory_order_release);
        }
    };
    std::thread th0(worker_fn, 0);
    std::thread th1(worker_fn, 1);
    th0.join();
    th1.join();
    require(thread_err.load() == 0, "concurrent multi-thread ExpertStream prefetch failed");

    const auto st = stream.stats();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double nvme_mb = double(st.nvme_bytes) / double(1ull << 20);
    std::printf("TIER3_MOE backend=%s waves=%llu res_hits=%llu ram_hits=%llu nvme_misses=%llu plane_b_skip=%llu nvme_mb=%.2f mb_s=%.1f p50_us=%.1f p95_us=%.1f p99_us=%.1f\n",
                bname,
                static_cast<unsigned long long>(st.waves_submitted),
                static_cast<unsigned long long>(st.resident_hits),
                static_cast<unsigned long long>(st.ram_hits),
                static_cast<unsigned long long>(st.nvme_misses),
                static_cast<unsigned long long>(st.plane_b_skipped),
                nvme_mb,
                nvme_mb / std::max(secs, 1e-9),
                percentile(stalls_us, 0.50),
                percentile(stalls_us, 0.95),
                percentile(stalls_us, 0.99));
    require(st.plane_b_skipped > 0 && st.resident_hits > 0 && st.nvme_misses > 0, "ExpertStream stats sanity check failed");
}

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        fs::path forge_dir = fs::current_path();
        if (argc > 1 && std::string(argv[1]).size() > 0) {
            forge_dir = fs::path(argv[1]);
        }
        const DWORD pid = GetCurrentProcessId();
        const fs::path temp_root = fs::temp_directory_path() / ("forge_colossus_tiers_" + std::to_string(pid));
        std::printf("COLOSSUS_TIERS_START temp_dir=%s hip_visible=%s\n",
                    temp_root.string().c_str(),
                    std::getenv("HIP_VISIBLE_DEVICES") ? std::getenv("HIP_VISIBLE_DEVICES") : "unset");
        {
            TempDir td(temp_root);
            test_tier1_planner(forge_dir, td.path);
            test_tier2_pool_mmap_and_layer_ring(td.path);
            test_storage_asymmetry_and_urgent_shard(td.path, forge::DiskBackend::IOCP);
            test_storage_asymmetry_and_urgent_shard(td.path, forge::DiskBackend::IoRing);
            test_tier3_dense_nvme(td.path, forge::DiskBackend::IOCP, 2);
            test_tier3_dense_nvme(td.path, forge::DiskBackend::IOCP, 4);
            test_tier3_dense_nvme(td.path, forge::DiskBackend::IoRing, 2);
            test_tier3_dense_nvme(td.path, forge::DiskBackend::IoRing, 4);
            test_tier3_moe_expert_stream(td.path, forge::DiskBackend::IOCP);
            test_tier3_moe_expert_stream(td.path, forge::DiskBackend::IoRing);
            std::printf("TIER3_PASS\n");
        }
        require(!fs::exists(temp_root), "temp pack dir on C: was not deleted");
        std::printf("COLOSSUS_TIERS_ALL_PASS temp_deleted=1\n");
        std::fflush(stdout);
        std::fflush(stderr);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        std::fflush(stdout);
        std::fflush(stderr);
        return 1;
    }
}
