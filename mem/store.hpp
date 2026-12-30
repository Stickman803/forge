#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NTDDI_VERSION
#define NTDDI_VERSION 0x0A00000C
#endif
#include <windows.h>
#include <ioringapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bitplane.hpp"
#include "expert_pool.hpp"

namespace forge {

enum Fill : int { FAILED = -1, FROM_DISK = 0, FULL = 1, FROM_CARD = 2 };

enum class DiskBackend : int { Auto = 0, IOCP = 1, IoRing = 2 };

struct DiskConfig {
    std::vector<std::filesystem::path> files;
    int queue_depth = 32;
    uint64_t stripe_bytes = 0;
    std::vector<int> stripe_weights;
    int urgent_shard = 0;
    DiskBackend backend = DiskBackend::Auto;
    bool strict_alignment = true;
};

class Disk {
  public:
    static constexpr uint64_t kSectorBytes = 4096ull;

    struct Job {
        uint64_t at;
        uint8_t* into;
        uint32_t bytes;
        std::atomic<int>* state;
    };

    Disk(const std::filesystem::path& file, int threads)
        : Disk(single_config(file, threads)) {}

    explicit Disk(DiskConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.files.empty()) throw std::invalid_argument("Disk requires at least one file");
        if (cfg_.urgent_shard < 0 || cfg_.urgent_shard >= int(cfg_.files.size())) {
            throw std::invalid_argument("Disk urgent_shard out of range");
        }
        cfg_.queue_depth = std::max(1, cfg_.queue_depth);
        shard_bytes_read_ = std::make_unique<std::atomic<uint64_t>[]>(cfg_.files.size());
        for (size_t i = 0; i < cfg_.files.size(); ++i) {
            shard_bytes_read_[i].store(0, std::memory_order_relaxed);
        }
        if (cfg_.files.size() > 1) {
            if (cfg_.stripe_bytes == 0) cfg_.stripe_bytes = 1ull << 20;
            if ((cfg_.stripe_bytes % kSectorBytes) != 0) {
                throw std::invalid_argument("Disk stripe_bytes must be a multiple of 4096");
            }
            if (cfg_.stripe_weights.empty()) {
                cfg_.stripe_weights.assign(cfg_.files.size(), 1);
            } else if (cfg_.stripe_weights.size() != cfg_.files.size()) {
                throw std::invalid_argument("Disk stripe_weights size must match files size");
            }
            for (int w : cfg_.stripe_weights) {
                if (w <= 0) throw std::invalid_argument("Disk stripe_weights must be positive");
            }
            weight_sum_ = uint64_t(std::accumulate(cfg_.stripe_weights.begin(), cfg_.stripe_weights.end(), 0));
            prefix_weights_.reserve(cfg_.stripe_weights.size());
            uint64_t acc = 0;
            for (int w : cfg_.stripe_weights) {
                acc += uint64_t(w);
                prefix_weights_.push_back(acc);
            }
        } else {
            cfg_.stripe_bytes = 0;
            cfg_.stripe_weights = {1};
            weight_sum_ = 1;
            prefix_weights_ = {1};
        }

        if (cfg_.backend == DiskBackend::IoRing) {
            if (init_ioring()) {
                active_backend_ = DiskBackend::IoRing;
                worker_ = std::jthread([this](std::stop_token stop) { run_ioring(stop); });
                return;
            }
        }
        init_iocp();
        active_backend_ = DiskBackend::IOCP;
        worker_ = std::jthread([this](std::stop_token stop) { run_iocp(stop); });
    }

    Disk(const Disk&) = delete;
    Disk& operator=(const Disk&) = delete;

    ~Disk() {
        worker_.request_stop();
        {
            std::lock_guard hold(gate_);
            stopping_ = true;
        }
        wake_worker();
        if (worker_.joinable()) worker_.join();
        cleanup_resources();
    }

    DiskBackend active_backend() const { return active_backend_; }
    int queue_depth() const { return cfg_.queue_depth; }
    int shard_count() const { return int(cfg_.files.size()); }
    int urgent_shard() const { return cfg_.urgent_shard; }
    uint64_t stripe_bytes() const { return cfg_.stripe_bytes; }
    uint64_t bytes_read() const { return bytes_read_.load(std::memory_order_relaxed); }
    uint64_t urgent_bytes_read() const { return urgent_bytes_read_.load(std::memory_order_relaxed); }
    uint64_t bulk_bytes_read() const { return bulk_bytes_read_.load(std::memory_order_relaxed); }
    uint64_t shard_bytes_read(int shard) const {
        if (shard < 0 || shard >= int(cfg_.files.size())) throw std::out_of_range("Disk::shard_bytes_read shard out of range");
        return shard_bytes_read_[size_t(shard)].load(std::memory_order_relaxed);
    }

    void read_urgent(const Job& job) {
        read_from_shard(cfg_.urgent_shard, job, true);
    }

    void read_from_shard(int shard, const Job& job, bool urgent = true) {
        if (!job.state) throw std::invalid_argument("Disk::read_from_shard requires non-null state pointer");
        if (shard < 0 || shard >= int(cfg_.files.size())) throw std::out_of_range("Disk::read_from_shard shard out of range");
        if (cfg_.strict_alignment) {
            if ((job.at % kSectorBytes) != 0) throw std::invalid_argument("Disk::read_from_shard offset is not 4096-byte aligned");
            if ((job.bytes % kSectorBytes) != 0) throw std::invalid_argument("Disk::read_from_shard length is not 4096-byte aligned");
            if (job.bytes > 0 && (reinterpret_cast<uintptr_t>(job.into) % kSectorBytes) != 0) {
                throw std::invalid_argument("Disk::read_from_shard buffer is not 4096-byte aligned");
            }
        }
        if (job.bytes == 0) {
            job.state->store(FULL, std::memory_order_release);
            job.state->notify_all();
            return;
        }
        if (!job.into) throw std::invalid_argument("Disk::read_from_shard requires non-null destination buffer");
        Op op{shard, job.at, job.into, job.bytes, job.state, {}, urgent};
        {
            std::lock_guard hold(gate_);
            if (urgent) urgent_q_.push_front(std::move(op));
            else normal_q_.push_back(std::move(op));
        }
        wake_worker();
    }

    void read(const Job& job, bool urgent = false) {
        if (!job.state) throw std::invalid_argument("Disk::read requires non-null state pointer");
        if (cfg_.strict_alignment) {
            if ((job.at % kSectorBytes) != 0) {
                throw std::invalid_argument("Disk::read offset is not 4096-byte aligned");
            }
            if ((job.bytes % kSectorBytes) != 0) {
                throw std::invalid_argument("Disk::read length is not 4096-byte aligned");
            }
            if (job.bytes > 0 && (reinterpret_cast<uintptr_t>(job.into) % kSectorBytes) != 0) {
                throw std::invalid_argument("Disk::read buffer is not 4096-byte aligned");
            }
        }
        if (job.bytes == 0) {
            job.state->store(FULL, std::memory_order_release);
            job.state->notify_all();
            return;
        }
        if (!job.into) throw std::invalid_argument("Disk::read requires non-null destination buffer");

        std::vector<Op> ops;
        if (cfg_.files.size() == 1) {
            ops.push_back({0, job.at, job.into, job.bytes, job.state, {}, urgent});
        } else {
            struct Piece {
                int shard;
                uint64_t shard_off;
                uint8_t* dst;
                uint32_t bytes;
            };
            std::vector<Piece> pieces;
            uint64_t cur = job.at;
            uint32_t left = job.bytes;
            uint8_t* dst = job.into;
            while (left > 0) {
                const uint64_t chunk_idx = cur / cfg_.stripe_bytes;
                const uint64_t in_chunk = cur % cfg_.stripe_bytes;
                const uint32_t take = uint32_t(std::min<uint64_t>(left, cfg_.stripe_bytes - in_chunk));
                int shard = 0;
                uint64_t shard_off = 0;
                map_stripe(chunk_idx, in_chunk, shard, shard_off);
                pieces.push_back({shard, shard_off, dst, take});
                cur += take;
                dst += take;
                left -= take;
            }
            if (pieces.size() == 1) {
                const auto& pc = pieces[0];
                ops.push_back({pc.shard, pc.shard_off, pc.dst, pc.bytes, job.state, {}, urgent});
            } else {
                auto multi = std::make_shared<MultiTrack>();
                multi->remaining.store(int(pieces.size()), std::memory_order_relaxed);
                multi->state = job.state;
                ops.reserve(pieces.size());
                for (const auto& pc : pieces) {
                    ops.push_back({pc.shard, pc.shard_off, pc.dst, pc.bytes, job.state, multi, urgent});
                }
            }
        }

        {
            std::lock_guard hold(gate_);
            if (urgent) {
                for (auto it = ops.rbegin(); it != ops.rend(); ++it) urgent_q_.push_front(*it);
            } else {
                for (const auto& op : ops) normal_q_.push_back(op);
            }
        }
        wake_worker();
    }

    void hurry(const std::atomic<int>* state) {
        if (!state) return;
        bool moved = false;
        {
            std::lock_guard hold(gate_);
            std::vector<Op> promoted;
            std::deque<Op> kept;
            while (!normal_q_.empty()) {
                Op op = std::move(normal_q_.front());
                normal_q_.pop_front();
                if (op.state == state) {
                    op.urgent = true;
                    promoted.push_back(std::move(op));
                } else {
                    kept.push_back(std::move(op));
                }
            }
            normal_q_ = std::move(kept);
            for (auto it = promoted.rbegin(); it != promoted.rend(); ++it) {
                urgent_q_.push_front(std::move(*it));
                moved = true;
            }
        }
        if (moved) wake_worker();
    }

  private:
    struct MultiTrack {
        std::atomic<int> remaining{0};
        std::atomic<bool> failed{false};
        std::atomic<int>* state = nullptr;
    };

    static constexpr ULONG_PTR kWakeKey = ~ULONG_PTR{0};

    struct Op {
        int shard = 0;
        uint64_t offset = 0;
        uint8_t* into = nullptr;
        uint32_t bytes = 0;
        std::atomic<int>* state = nullptr;
        std::shared_ptr<MultiTrack> multi;
        bool urgent = false;
    };

    struct IocpSlot {
        Op op{};
        bool active = false;
    };

    struct RingSlot {
        Op op{};
        bool active = false;
    };

    struct IoRingApi {
        decltype(&QueryIoRingCapabilities) query = nullptr;
        decltype(&CreateIoRing) create = nullptr;
        decltype(&CloseIoRing) close = nullptr;
        decltype(&IsIoRingOpSupported) supported = nullptr;
        decltype(&BuildIoRingRegisterFileHandles) reg_files = nullptr;
        decltype(&BuildIoRingReadFile) read_file = nullptr;
        decltype(&SubmitIoRing) submit = nullptr;
        decltype(&PopIoRingCompletion) pop = nullptr;
        decltype(&SetIoRingCompletionEvent) set_event = nullptr;
        IORING_CAPABILITIES caps{};

        bool load() {
            HMODULE mod = GetModuleHandleW(L"kernelbase.dll");
            if (!mod) mod = LoadLibraryW(L"kernelbase.dll");
            if (!mod) return false;
            query = reinterpret_cast<decltype(query)>(GetProcAddress(mod, "QueryIoRingCapabilities"));
            create = reinterpret_cast<decltype(create)>(GetProcAddress(mod, "CreateIoRing"));
            close = reinterpret_cast<decltype(close)>(GetProcAddress(mod, "CloseIoRing"));
            supported = reinterpret_cast<decltype(supported)>(GetProcAddress(mod, "IsIoRingOpSupported"));
            reg_files = reinterpret_cast<decltype(reg_files)>(GetProcAddress(mod, "BuildIoRingRegisterFileHandles"));
            read_file = reinterpret_cast<decltype(read_file)>(GetProcAddress(mod, "BuildIoRingReadFile"));
            submit = reinterpret_cast<decltype(submit)>(GetProcAddress(mod, "SubmitIoRing"));
            pop = reinterpret_cast<decltype(pop)>(GetProcAddress(mod, "PopIoRingCompletion"));
            set_event = reinterpret_cast<decltype(set_event)>(GetProcAddress(mod, "SetIoRingCompletionEvent"));
            if (!query || !create || !close || !supported || !reg_files || !read_file || !submit || !pop || !set_event) {
                return false;
            }
            if (FAILED(query(&caps))) return false;
            if (caps.MaxVersion < IORING_VERSION_1) return false;
            if (caps.FeatureFlags & IORING_FEATURE_UM_EMULATION) return false;
            return true;
        }
    };

    static DiskConfig single_config(const std::filesystem::path& file, int threads) {
        DiskConfig c;
        c.files = {file};
        c.queue_depth = std::max(16, threads * 4);
        return c;
    }

    void map_stripe(uint64_t chunk_idx, uint64_t in_chunk, int& out_shard, uint64_t& out_off) const {
        const uint64_t cycle = chunk_idx / weight_sum_;
        const uint64_t pos = chunk_idx % weight_sum_;
        int shard = 0;
        uint64_t prev = 0;
        for (size_t i = 0; i < prefix_weights_.size(); ++i) {
            if (pos < prefix_weights_[i]) {
                shard = int(i);
                break;
            }
            prev = prefix_weights_[i];
        }
        const uint64_t local_chunk = cycle * uint64_t(cfg_.stripe_weights[size_t(shard)]) + (pos - prev);
        out_shard = shard;
        out_off = local_chunk * cfg_.stripe_bytes + in_chunk;
    }

    void finish_op(const Op& op, bool ok, uint32_t got) {
        if (ok && got == op.bytes) {
            bytes_read_.fetch_add(got, std::memory_order_relaxed);
            shard_bytes_read_[size_t(op.shard)].fetch_add(got, std::memory_order_relaxed);
            if (op.urgent) urgent_bytes_read_.fetch_add(got, std::memory_order_relaxed);
            else bulk_bytes_read_.fetch_add(got, std::memory_order_relaxed);
        } else {
            ok = false;
        }
        if (op.multi) {
            if (!ok) op.multi->failed.store(true, std::memory_order_release);
            if (op.multi->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                const bool bad = op.multi->failed.load(std::memory_order_acquire);
                op.multi->state->store(bad ? FAILED : FULL, std::memory_order_release);
                op.multi->state->notify_all();
            }
        } else {
            op.state->store(ok ? FULL : FAILED, std::memory_order_release);
            op.state->notify_all();
        }
    }

    bool pop_next_op(Op& out) {
        std::lock_guard hold(gate_);
        if (!urgent_q_.empty()) {
            out = std::move(urgent_q_.front());
            urgent_q_.pop_front();
            return true;
        }
        if (!normal_q_.empty()) {
            out = std::move(normal_q_.front());
            normal_q_.pop_front();
            return true;
        }
        return false;
    }

    bool has_pending_locked() const {
        return !urgent_q_.empty() || !normal_q_.empty();
    }

    void wake_worker() {
        if (active_backend_ == DiskBackend::IOCP && iocp_) {
            PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
        } else if (wake_event_) {
            SetEvent(wake_event_);
        }
    }

    void init_iocp() {
        iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (!iocp_) throw std::runtime_error("CreateIoCompletionPort failed");
        handles_.reserve(cfg_.files.size());
        for (size_t i = 0; i < cfg_.files.size(); ++i) {
            const DWORD flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
            HANDLE h = CreateFileW(cfg_.files[i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                cleanup_resources();
                throw std::runtime_error("cannot open " + cfg_.files[i].string());
            }
            if (!CreateIoCompletionPort(h, iocp_, ULONG_PTR(i), 0)) {
                CloseHandle(h);
                cleanup_resources();
                throw std::runtime_error("failed to bind IOCP for " + cfg_.files[i].string());
            }
            SetFileCompletionNotificationModes(h, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE);
            handles_.push_back(h);
        }
    }

    bool init_ioring() {
        if (!ioring_api_.load()) return false;
        std::vector<HANDLE> hs;
        hs.reserve(cfg_.files.size());
        for (const auto& f : cfg_.files) {
            const DWORD flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS;
            HANDLE h = CreateFileW(f.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                for (HANDLE x : hs) CloseHandle(x);
                throw std::runtime_error("cannot open " + f.string());
            }
            hs.push_back(h);
        }

        IORING_CREATE_FLAGS cf{};
        const UINT32 cap_q = std::min(ioring_api_.caps.MaxSubmissionQueueSize, ioring_api_.caps.MaxCompletionQueueSize);
        if (cap_q == 0) {
            for (HANDLE x : hs) CloseHandle(x);
            return false;
        }
        const UINT32 want_q = std::max<UINT32>(64, UINT32(cfg_.queue_depth * 2));
        const UINT32 qsz = std::min(want_q, cap_q);
        const IORING_VERSION ver = std::min(ioring_api_.caps.MaxVersion, IORING_VERSION_3);
        HIORING ring = nullptr;
        if (FAILED(ioring_api_.create(ver, cf, qsz, qsz, &ring)) || !ring) {
            for (HANDLE x : hs) CloseHandle(x);
            return false;
        }
        if (!ioring_api_.supported(ring, IORING_OP_READ)) {
            ioring_api_.close(ring);
            for (HANDLE x : hs) CloseHandle(x);
            return false;
        }
        HANDLE ev_wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        HANDLE ev_cqe = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!ev_wake || !ev_cqe) {
            if (ev_wake) CloseHandle(ev_wake);
            if (ev_cqe) CloseHandle(ev_cqe);
            ioring_api_.close(ring);
            for (HANDLE x : hs) CloseHandle(x);
            return false;
        }
        if ((ioring_api_.caps.FeatureFlags & IORING_FEATURE_SET_COMPLETION_EVENT) != 0) {
            if (FAILED(ioring_api_.set_event(ring, ev_cqe))) {
                CloseHandle(ev_wake);
                CloseHandle(ev_cqe);
                ioring_api_.close(ring);
                for (HANDLE x : hs) CloseHandle(x);
                return false;
            }
        }
        bool reg_ok = false;
        if (ioring_api_.supported(ring, IORING_OP_REGISTER_FILES)) {
            if (SUCCEEDED(ioring_api_.reg_files(ring, UINT32(hs.size()), hs.data(), UINT_PTR(0xFFFFFFFFull)))) {
                UINT32 sub = 0;
                IORING_CQE cqe{};
                const HRESULT shr = ioring_api_.submit(ring, 1, INFINITE, &sub);
                const HRESULT phr = SUCCEEDED(shr) ? ioring_api_.pop(ring, &cqe) : E_FAIL;
                if (phr == S_OK && cqe.UserData == UINT_PTR(0xFFFFFFFFull) && SUCCEEDED(cqe.ResultCode)) {
                    reg_ok = true;
                } else {
                    CloseHandle(ev_wake);
                    CloseHandle(ev_cqe);
                    ioring_api_.close(ring);
                    for (HANDLE x : hs) CloseHandle(x);
                    return false;
                }
            }
        }
        ring_ = ring;
        ring_ver_ = ver;
        ring_qd_ = std::max(1, std::min(cfg_.queue_depth, int(qsz)));
        ring_reg_files_ = reg_ok;
        wake_event_ = ev_wake;
        cqe_event_ = ev_cqe;
        handles_ = std::move(hs);
        return true;
    }

    void cleanup_resources() {
        if (ring_) {
            ioring_api_.close(ring_);
            ring_ = nullptr;
        }
        if (wake_event_) {
            CloseHandle(wake_event_);
            wake_event_ = nullptr;
        }
        if (cqe_event_) {
            CloseHandle(cqe_event_);
            cqe_event_ = nullptr;
        }
        for (HANDLE h : handles_) {
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        handles_.clear();
        if (iocp_) {
            CloseHandle(iocp_);
            iocp_ = nullptr;
        }
    }

    void run_iocp(std::stop_token stop) {
        const int qd = cfg_.queue_depth;
        std::vector<OVERLAPPED> ovs(static_cast<size_t>(qd));
        std::vector<IocpSlot> slots(static_cast<size_t>(qd));
        std::vector<int> free_slots;
        free_slots.reserve(static_cast<size_t>(qd));
        for (int i = qd - 1; i >= 0; --i) free_slots.push_back(i);
        int inflight = 0;

        for (;;) {
            while (!free_slots.empty()) {
                Op op;
                if (!pop_next_op(op)) break;
                const int si = free_slots.back();
                free_slots.pop_back();
                OVERLAPPED& ov = ovs[size_t(si)];
                IocpSlot& s = slots[size_t(si)];
                ov = {};
                ov.Offset = DWORD(op.offset);
                ov.OffsetHigh = DWORD(op.offset >> 32);
                s.op = std::move(op);
                s.active = true;
                DWORD got = 0;
                const BOOL ok = ReadFile(handles_[size_t(s.op.shard)], s.op.into, s.op.bytes, &got, &ov);
                if (ok) {
                    s.active = false;
                    finish_op(s.op, true, got);
                    free_slots.push_back(si);
                } else {
                    const DWORD err = GetLastError();
                    if (err == ERROR_IO_PENDING) {
                        ++inflight;
                    } else {
                        s.active = false;
                        finish_op(s.op, false, 0);
                        free_slots.push_back(si);
                    }
                }
            }

            bool done = false;
            {
                std::lock_guard hold(gate_);
                if ((stop.stop_requested() || stopping_) && !has_pending_locked() && inflight == 0) done = true;
            }
            if (done) break;

            OVERLAPPED_ENTRY entries[32];
            ULONG got_n = 0;
            const BOOL wok = GetQueuedCompletionStatusEx(iocp_, entries, 32, &got_n, INFINITE, FALSE);
            if (!wok) continue;
            for (ULONG i = 0; i < got_n; ++i) {
                if (entries[i].lpCompletionKey == kWakeKey || !entries[i].lpOverlapped) continue;
                const int si = int(entries[i].lpOverlapped - ovs.data());
                if (si < 0 || si >= qd || !slots[size_t(si)].active) continue;
                IocpSlot& s = slots[size_t(si)];
                const bool ok = (entries[i].Internal == 0);
                const uint32_t got = uint32_t(entries[i].dwNumberOfBytesTransferred);
                s.active = false;
                --inflight;
                finish_op(s.op, ok, got);
                free_slots.push_back(si);
            }
        }
    }

    void run_ioring(std::stop_token stop) {
        const int qd = ring_qd_ > 0 ? ring_qd_ : cfg_.queue_depth;
        std::vector<RingSlot> slots(static_cast<size_t>(qd));
        std::vector<int> free_slots;
        free_slots.reserve(static_cast<size_t>(qd));
        for (int i = qd - 1; i >= 0; --i) free_slots.push_back(i);
        std::vector<int> queued_batch;
        queued_batch.reserve(static_cast<size_t>(qd));
        int inflight = 0;
        const bool has_cqe_ev = (ioring_api_.caps.FeatureFlags & IORING_FEATURE_SET_COMPLETION_EVENT) != 0;
        const DWORD wait_ms = (has_cqe_ev && ring_ver_ >= IORING_VERSION_2) ? INFINITE : 1u;

        for (;;) {
            queued_batch.clear();
            while (!free_slots.empty()) {
                Op op;
                if (!pop_next_op(op)) break;
                const int si = free_slots.back();
                free_slots.pop_back();
                RingSlot& s = slots[size_t(si)];
                s.op = std::move(op);
                s.active = true;
                const IORING_HANDLE_REF fref = ring_reg_files_
                    ? IoRingHandleRefFromIndex(UINT32(s.op.shard))
                    : IoRingHandleRefFromHandle(handles_[size_t(s.op.shard)]);
                const IORING_BUFFER_REF bref = IoRingBufferRefFromPointer(s.op.into);
                const HRESULT hr = ioring_api_.read_file(ring_, fref, bref, s.op.bytes, s.op.offset, UINT_PTR(si), IOSQE_FLAGS_NONE);
                if (FAILED(hr)) {
                    s.active = false;
                    finish_op(s.op, false, 0);
                    free_slots.push_back(si);
                } else {
                    queued_batch.push_back(si);
                    ++inflight;
                }
            }

            if (!queued_batch.empty()) {
                UINT32 sub = 0;
                const HRESULT shr = ioring_api_.submit(ring_, 0, 0, &sub);
                if (FAILED(shr)) {
                    for (int si : queued_batch) {
                        if (slots[size_t(si)].active) {
                            slots[size_t(si)].active = false;
                            finish_op(slots[size_t(si)].op, false, 0);
                            free_slots.push_back(si);
                            --inflight;
                        }
                    }
                }
            }

            bool popped_any = false;
            IORING_CQE cqe{};
            while (ioring_api_.pop(ring_, &cqe) == S_OK) {
                popped_any = true;
                const int si = int(cqe.UserData);
                if (si < 0 || si >= qd || !slots[size_t(si)].active) continue;
                RingSlot& s = slots[size_t(si)];
                s.active = false;
                --inflight;
                finish_op(s.op, SUCCEEDED(cqe.ResultCode), uint32_t(cqe.Information));
                free_slots.push_back(si);
            }

            bool can_submit = false;
            bool done = false;
            {
                std::lock_guard hold(gate_);
                can_submit = !free_slots.empty() && has_pending_locked();
                if ((stop.stop_requested() || stopping_) && !has_pending_locked() && inflight == 0) done = true;
            }
            if (done) break;
            if (popped_any || can_submit) continue;

            HANDLE waits[2] = {wake_event_, cqe_event_};
            WaitForMultipleObjects(has_cqe_ev ? 2u : 1u, waits, FALSE, inflight > 0 ? wait_ms : INFINITE);
        }
    }

    DiskConfig cfg_;
    uint64_t weight_sum_ = 1;
    std::vector<uint64_t> prefix_weights_;
    DiskBackend active_backend_ = DiskBackend::IOCP;
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<uint64_t> urgent_bytes_read_{0};
    std::atomic<uint64_t> bulk_bytes_read_{0};
    std::unique_ptr<std::atomic<uint64_t>[]> shard_bytes_read_;
    std::mutex gate_;
    std::deque<Op> urgent_q_;
    std::deque<Op> normal_q_;
    bool stopping_ = false;
    HANDLE iocp_ = nullptr;
    HANDLE wake_event_ = nullptr;
    HANDLE cqe_event_ = nullptr;
    std::vector<HANDLE> handles_;
    IoRingApi ioring_api_{};
    HIORING ring_ = nullptr;
    IORING_VERSION ring_ver_ = IORING_VERSION_INVALID;
    int ring_qd_ = 0;
    bool ring_reg_files_ = false;
    std::jthread worker_;
};

struct Mover {
    enum : int { OLD_IN_RAM = 1, NEW_ON_CARD = 2 };
    virtual ~Mover() = default;
    virtual void seed(int card, int slot, const uint8_t* const plane[2]) = 0;
    virtual void start(const Swap& swap, uint8_t* const to[2], const uint8_t* const from[2]) = 0;
    virtual int landed(int id) = 0;
};

struct Home {
    int expert, card, slot;
};

struct Spot {
    int card = SSD, slot = -1;
    const uint8_t* plane[2] = {};
    std::atomic<int>* state[2] = {};
};

struct Setup {
    std::filesystem::path file;
    std::vector<int> hottest_first;
    std::vector<Card> cards;
    std::array<double, 2> mix{1, 1};
    int picks = 64, stages = 1, spare = 6, admit = 2, halve = 64, pace = 8, readers = 6, watch_ms = 50;
    int64_t reserve = 12 * GIB, slack = GIB;
    std::function<int64_t()> free = free_ram;
    std::vector<std::filesystem::path> files;
    uint64_t stripe_bytes = 0;
    std::vector<int> stripe_weights;
    int urgent_shard = 0;
    int queue_depth = 0;
    DiskBackend disk_backend = DiskBackend::Auto;
};

class Store {
  public:
    Store(Setup setup, Mover& mover) : set_(std::move(setup)), mover_(mover), disk_(make_disk_config(set_)) {
        read_head();
        const int n = int(head_.experts), planes = head_.b_stride ? 2 : 1;
        if (int(set_.hottest_first.size()) != n) throw std::invalid_argument("the heat order and the file disagree on the number of experts");
        lock_ = {planes, {int64_t(head_.a_stride), int64_t(head_.b_stride)}, {}, {}, set_.mix, set_.reserve, set_.slack};
        int off = n;
        for (const Card& c : set_.cards) off -= std::min(off, c.slots);
        for (int p = 0; p < planes; ++p) {
            lock_.most[p] = off + set_.spare;
            lock_.least[p] = std::min(lock_.most[p], set_.picks * set_.stages + 2 * set_.spare);
        }
        const Slots first = lock_.start(set_.free());
        std::vector<int> held;
        for (int p = 0; p < planes; ++p) {
            state_[p] = std::make_unique<std::atomic<int>[]>(size_t(lock_.most[p]));
            for (int s = 0; s < lock_.most[p]; ++s) state_[p][s].store(FULL, std::memory_order_relaxed);
            arena_[p].emplace(size_t(lock_.plane_bytes[p]), lock_.most[p]);
            std::vector<int> slots;
            for (int s = 0; s < first[p]; ++s) slots.push_back(s);
            held.push_back(int(arena_[p]->open(slots)));
            if (held[p] < lock_.least[p]) throw std::runtime_error("the smallest set of RAM slots could not be locked");
        }
        pool_.emplace(set_.hottest_first, set_.cards, held, set_.spare, set_.admit, set_.halve);
        count_locked();
        load();
        watch_ = std::jthread([this](std::stop_token stop) {
            while (!stop.stop_requested()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(set_.watch_ms));
                follow_ram();
            }
        });
    }

    ~Store() {
        watch_.request_stop();
        watch_.join();
        while (!flying_.empty()) land();
    }

    const bitplane::Head& head() const { return head_; }
    const RamLock& lock() const { return lock_; }
    const Disk& disk() const { return disk_; }
    const int8_t* level(int expert, int part) const { return levels_.data() + (size_t(expert) * head_.parts + size_t(part)) * 4; }

    int64_t locked() const { return locked_.load(std::memory_order_relaxed); }

    std::vector<Home> homes() {
        std::lock_guard hold(gate_);
        std::vector<Home> all;
        for (int e = 0; e < pool_->experts(); ++e) all.push_back(home(e));
        return all;
    }

    std::span<const Home> begin_step() {
        std::lock_guard hold(gate_);
        land();
        for (const Swap& s : pool_->begin_step()) {
            uint8_t* to[2] = {};
            const uint8_t* from[2] = {};
            for (int p = 0; p < pool_->planes(); ++p) {
                ready(state_[p][s.from[p]]);
                from[p] = arena_[p]->at(s.from[p]);
                if (s.out < 0) continue;
                state_[p][s.to[p]].store(FROM_CARD, std::memory_order_relaxed);
                to[p] = arena_[p]->at(s.to[p]);
            }
            mover_.start(s, to, from);
            flying_.push_back({s});
        }
        homes_.clear();
        for (int e : pool_->changed()) homes_.push_back(home(e));
        return homes_;
    }

    void serve(std::span<const int> experts, const uint8_t* both, Spot* spots, int stage = 0) {
        std::lock_guard hold(gate_);
        for (const Read& r : pool_->serve(experts, both, stage) | std::views::reverse) {
            if (r.slot < 0) throw std::runtime_error("one call asked for more experts than there are RAM slots");
            fetch(r, true);
        }
        for (size_t i = 0; i < experts.size(); ++i) {
            const int e = experts[i];
            Spot& s = spots[i] = {};
            s.card = pool_->place(e);
            if (s.card > RAM) {
                s.slot = pool_->card_slot(e);
                continue;
            }
            for (int p = 0; p < pool_->planes(); ++p) {
                if (p && both && !both[i]) continue;
                const int at = pool_->ram_slot(e, p);
                s.plane[p] = arena_[p]->at(at);
                s.state[p] = &state_[p][at];
                if (s.state[p]->load(std::memory_order_relaxed) == FROM_DISK) disk_.hurry(s.state[p]);
            }
        }
    }

    void wait(const Spot& spot) {
        for (std::atomic<int>* s : spot.state) {
            if (!s) continue;
            while (s->load(std::memory_order_acquire) == FROM_CARD) {
                {
                    std::lock_guard hold(gate_);
                    land();
                }
                if (s->load(std::memory_order_acquire) == FROM_CARD) {
                    std::this_thread::yield();
                }
            }
            ready(*s);
        }
    }

    void done(int stage = 0) {
        std::lock_guard hold(gate_);
        pool_->done(stage);
    }

  private:
    struct Flight {
        Swap swap;
        bool down = false;
    };

    static DiskConfig make_disk_config(const Setup& s) {
        DiskConfig cfg;
        cfg.files = s.files.empty() ? std::vector<std::filesystem::path>{s.file} : s.files;
        cfg.stripe_bytes = s.stripe_bytes;
        cfg.stripe_weights = s.stripe_weights;
        cfg.urgent_shard = s.urgent_shard;
        cfg.queue_depth = s.queue_depth > 0 ? s.queue_depth : std::max(16, s.readers * 4);
        cfg.backend = s.disk_backend;
        cfg.strict_alignment = true;
        return cfg;
    }

    Home home(int e) const { return {e, std::max(RAM, pool_->place(e)), pool_->card_slot(e)}; }

    void read_head() {
        const std::filesystem::path& head_path = set_.files.empty() ? set_.file : set_.files[0];
        FILE* f = _wfopen(head_path.c_str(), L"rb");
        bool ok = f && fread(&head_, sizeof head_, 1, f) == 1 && !std::memcmp(head_.magic, bitplane::MAGIC, 8);
        if (ok) {
            levels_.resize(size_t(head_.experts * head_.parts * 4));
            if (set_.files.size() <= 1) {
                ok = !_fseeki64(f, int64_t(head_.levels_at), SEEK_SET) && fread(levels_.data(), 1, levels_.size(), f) == levels_.size();
            } else {
                const uint64_t aligned_start = head_.levels_at & ~4095ull;
                if (levels_.size() > (std::numeric_limits<uint64_t>::max)() - head_.levels_at ||
                    head_.levels_at + levels_.size() > (std::numeric_limits<uint64_t>::max)() - 4095ull) {
                    ok = false;
                } else {
                    const uint64_t aligned_end = ((head_.levels_at + levels_.size()) + 4095ull) & ~4095ull;
                    const uint64_t read_len64 = aligned_end - aligned_start;
                    if (read_len64 > (std::numeric_limits<uint32_t>::max)()) {
                        ok = false;
                    } else {
                        const size_t read_len = size_t(read_len64);
                        uint8_t* tmp = static_cast<uint8_t*>(VirtualAlloc(nullptr, std::max<size_t>(4096, read_len), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
                        if (!tmp) {
                            ok = false;
                        } else {
                            std::atomic<int> st(FROM_DISK);
                            disk_.read({aligned_start, tmp, uint32_t(read_len), &st}, true);
                            st.wait(FROM_DISK, std::memory_order_acquire);
                            ok = (st.load(std::memory_order_acquire) == FULL);
                            if (ok) std::memcpy(levels_.data(), tmp + (head_.levels_at - aligned_start), levels_.size());
                            VirtualFree(tmp, 0, MEM_RELEASE);
                        }
                    }
                }
            }
        }
        if (f) fclose(f);
        if (!ok) throw std::runtime_error(head_path.string() + " is not a bit-plane file");
    }

    static void ready(std::atomic<int>& s) {
        s.wait(FROM_DISK, std::memory_order_acquire);
        if (s.load(std::memory_order_acquire) == FAILED) throw std::runtime_error("an expert could not be read from the disk");
    }

    void fetch(const Read& r, bool urgent) {
        std::atomic<int>& s = state_[r.plane][r.slot];
        s.wait(FROM_DISK, std::memory_order_acquire);
        s.store(FROM_DISK, std::memory_order_relaxed);
        const uint64_t stride = r.plane ? head_.b_stride : head_.a_stride;
        disk_.read({(r.plane ? head_.b_at : head_.a_at) + uint64_t(r.expert) * stride, arena_[r.plane]->at(r.slot), uint32_t(stride), &s}, urgent);
    }

    void land() {
        size_t kept = 0;
        for (Flight& f : flying_) {
            const Swap& s = f.swap;
            const int got = mover_.landed(s.id);
            if (got & Mover::OLD_IN_RAM && !f.down) {
                f.down = true;
                for (int p = 0; p < pool_->planes() && s.out >= 0; ++p) state_[p][s.to[p]].store(FULL, std::memory_order_release);
            }
            pool_->landed(s.id, got & Mover::OLD_IN_RAM, got & Mover::NEW_ON_CARD);
            if (got != (Mover::OLD_IN_RAM | Mover::NEW_ON_CARD)) flying_[kept++] = f;
        }
        flying_.resize(kept);
    }

    void count_locked() {
        int64_t n = 0;
        for (int p = 0; p < pool_->planes(); ++p) n += int64_t(arena_[p]->held()) * int64_t(arena_[p]->slot_bytes());
        locked_.store(n, std::memory_order_relaxed);
    }

    void follow_ram() {
        const int planes = pool_->planes();
        std::vector<int> shut[2], more[2];
        {
            std::lock_guard hold(gate_);
            land();
            Slots have{};
            for (int p = 0; p < planes; ++p) have[p] = pool_->ram_open(p);
            const Slots want = lock_.follow(set_.free(), have);
            for (int p = 0; p < planes; ++p) {
                if (want[p] < have[p]) shut[p] = pool_->resize_ram(want[p], p);
                else more[p] = pool_->shut_slots(std::min(set_.pace, want[p] - have[p]), p);
            }
        }
        for (int p = 0; p < planes; ++p) {
            for (int s : shut[p]) state_[p][s].wait(FROM_DISK, std::memory_order_acquire);
            arena_[p]->close(shut[p]);
            more[p].resize(arena_[p]->open(more[p]));
        }
        count_locked();
        std::lock_guard hold(gate_);
        for (int p = 0; p < planes; ++p) {
            pool_->resize_ram(pool_->ram_open(p) + int(more[p].size()), p);
            for (const Read& r : pool_->fill(set_.pace, p)) fetch(r, false);
        }
    }

    void load() {
        const int planes = pool_->planes(), n = pool_->experts();
        const int stage = std::min({32, lock_.least[0], lock_.least[planes - 1]});
        std::vector<int> batch;
        for (int e = 0; e <= n; ++e) {
            if (e < n && pool_->place(e) > RAM) batch.push_back(e);
            if (batch.empty() || (e < n && int(batch.size()) < stage)) continue;
            for (int i = 0; i < int(batch.size()); ++i)
                for (int p = 0; p < planes; ++p) fetch({batch[i], p, i}, false);
            for (int i = 0; i < int(batch.size()); ++i) {
                const uint8_t* plane[2] = {};
                for (int p = 0; p < planes; ++p) {
                    ready(state_[p][i]);
                    plane[p] = arena_[p]->at(i);
                }
                mover_.seed(pool_->place(batch[i]), pool_->card_slot(batch[i]), plane);
            }
            batch.clear();
            if (set_.free() < set_.reserve) follow_ram();
        }
        for (int p = 0; p < planes; ++p)
            for (int e : pool_->hottest_first())
                if (pool_->ram_slot(e, p) >= 0) fetch({e, p, pool_->ram_slot(e, p)}, false);
    }

    Setup set_;
    Mover& mover_;
    bitplane::Head head_{};
    std::vector<int8_t> levels_;
    RamLock lock_;
    std::unique_ptr<std::atomic<int>[]> state_[2];
    std::optional<Arena> arena_[2];
    std::optional<ExpertPool> pool_;
    std::vector<Flight> flying_;
    std::vector<Home> homes_;
    std::atomic<int64_t> locked_{0};
    std::mutex gate_;
    Disk disk_;
    std::jthread watch_;
};

}
