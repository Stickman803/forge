#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge {

struct MmapTableConfig {
    std::filesystem::path path;
    uint64_t base_offset = 0;
    uint64_t row_count = 0;
    size_t row_bytes = 0;
    bool random_access = true;
    bool coalesce_prefetch = true;
};

class MmapTable {
  public:
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);

    MmapTable() = default;

    explicit MmapTable(const MmapTableConfig& cfg) { open(cfg); }

    MmapTable(const MmapTable&) = delete;
    MmapTable& operator=(const MmapTable&) = delete;

    MmapTable(MmapTable&& o) noexcept
        : file_(o.file_),
          mapping_(o.mapping_),
          view_(o.view_),
          file_bytes_(o.file_bytes_),
          base_offset_(o.base_offset_),
          row_count_(o.row_count_),
          row_bytes_(o.row_bytes_),
          coalesce_prefetch_(o.coalesce_prefetch_),
          warm_(o.warm_.exchange(false, std::memory_order_relaxed)),
          prefetch_fn_(o.prefetch_fn_) {
        o.file_ = INVALID_HANDLE_VALUE;
        o.mapping_ = nullptr;
        o.view_ = nullptr;
        o.file_bytes_ = 0;
        o.base_offset_ = 0;
        o.row_count_ = 0;
        o.row_bytes_ = 0;
    }

    MmapTable& operator=(MmapTable&& o) noexcept {
        if (this != &o) {
            close();
            file_ = o.file_;
            mapping_ = o.mapping_;
            view_ = o.view_;
            file_bytes_ = o.file_bytes_;
            base_offset_ = o.base_offset_;
            row_count_ = o.row_count_;
            row_bytes_ = o.row_bytes_;
            coalesce_prefetch_ = o.coalesce_prefetch_;
            warm_.store(o.warm_.exchange(false, std::memory_order_relaxed), std::memory_order_relaxed);
            prefetch_fn_ = o.prefetch_fn_;
            o.file_ = INVALID_HANDLE_VALUE;
            o.mapping_ = nullptr;
            o.view_ = nullptr;
            o.file_bytes_ = 0;
            o.base_offset_ = 0;
            o.row_count_ = 0;
            o.row_bytes_ = 0;
        }
        return *this;
    }

    ~MmapTable() { close(); }

    void open(const MmapTableConfig& cfg) {
        close();
        if (cfg.row_bytes == 0) throw std::invalid_argument("MmapTable row_bytes must be > 0");
        const DWORD access_hint = cfg.random_access ? FILE_FLAG_RANDOM_ACCESS : FILE_FLAG_SEQUENTIAL_SCAN;
        HANDLE hf = CreateFileW(cfg.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, access_hint, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("MmapTable cannot open " + cfg.path.string() + " err=" + std::to_string(GetLastError()));
        }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 0) {
            const DWORD err = GetLastError();
            CloseHandle(hf);
            throw std::runtime_error("MmapTable GetFileSizeEx failed err=" + std::to_string(err));
        }
        const uint64_t total_file = uint64_t(fsz.QuadPart);
        if (cfg.base_offset > total_file) {
            CloseHandle(hf);
            throw std::invalid_argument("MmapTable base_offset past EOF");
        }
        const uint64_t avail = total_file - cfg.base_offset;
        const uint64_t rows = cfg.row_count > 0 ? cfg.row_count : (avail / uint64_t(cfg.row_bytes));
        if (rows == 0 || rows > (UINT64_MAX / uint64_t(cfg.row_bytes)) || rows * uint64_t(cfg.row_bytes) > avail) {
            CloseHandle(hf);
            throw std::invalid_argument("MmapTable truncated or empty table");
        }

        HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) {
            const DWORD err = GetLastError();
            CloseHandle(hf);
            throw std::runtime_error("MmapTable CreateFileMappingW failed err=" + std::to_string(err));
        }
        void* v = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!v) {
            const DWORD err = GetLastError();
            CloseHandle(hm);
            CloseHandle(hf);
            throw std::runtime_error("MmapTable MapViewOfFile failed err=" + std::to_string(err));
        }

        file_ = hf;
        mapping_ = hm;
        view_ = static_cast<const uint8_t*>(v);
        file_bytes_ = total_file;
        base_offset_ = cfg.base_offset;
        row_count_ = rows;
        row_bytes_ = cfg.row_bytes;
        coalesce_prefetch_ = cfg.coalesce_prefetch;
        warm_ = false;
        if (!prefetch_fn_) {
            if (HMODULE k32 = GetModuleHandleW(L"kernel32.dll")) {
                prefetch_fn_ = reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory"));
            }
        }
    }

    void close() {
        if (view_) {
            UnmapViewOfFile(view_);
            view_ = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
        file_bytes_ = 0;
        base_offset_ = 0;
        row_count_ = 0;
        row_bytes_ = 0;
        warm_ = false;
    }

    bool is_open() const { return view_ != nullptr; }
    bool is_warm() const { return warm_.load(std::memory_order_acquire); }
    void set_warm(bool w = true) { warm_.store(w && view_ != nullptr, std::memory_order_release); }
    bool has_prefetch_api() const { return prefetch_fn_ != nullptr; }
    uint64_t file_bytes() const { return file_bytes_; }
    uint64_t base_offset() const { return base_offset_; }
    uint64_t row_count() const { return row_count_; }
    size_t row_bytes() const { return row_bytes_; }
    const uint8_t* raw_base() const { return view_ ? (view_ + base_offset_) : nullptr; }

    const uint8_t* row_ptr(uint64_t row) const {
        if (!view_ || row >= row_count_) throw std::out_of_range("MmapTable row out of range");
        return view_ + base_offset_ + row * uint64_t(row_bytes_);
    }

    std::span<const uint8_t> row_span(uint64_t row) const {
        return {row_ptr(row), row_bytes_};
    }

    bool prefetch(std::span<const uint64_t> rows) const {
        if (!view_ || rows.empty()) return false;
        if (warm_.load(std::memory_order_acquire)) {
            for (size_t idx = 0; idx < rows.size(); ++idx) {
                const uint64_t r = rows[idx];
                if (r >= row_count_) throw std::out_of_range("MmapTable prefetch row out of range");
#if defined(__x86_64__) || defined(_M_X64)
                const char* p = reinterpret_cast<const char*>(view_ + base_offset_ + r * uint64_t(row_bytes_));
                for (size_t off = 0; off < row_bytes_; off += 64) {
                    _mm_prefetch(p + off, _MM_HINT_T0);
                }
#endif
            }
            return true;
        }
        if (!prefetch_fn_) return false;
        WIN32_MEMORY_RANGE_ENTRY stack_entries[64];
        std::vector<WIN32_MEMORY_RANGE_ENTRY> heap_entries;
        WIN32_MEMORY_RANGE_ENTRY* entries = stack_entries;
        if (rows.size() > 64) {
            heap_entries.resize(rows.size());
            entries = heap_entries.data();
        }
        size_t count = rows.size();
        constexpr size_t kPage = 4096;
        for (size_t idx = 0; idx < count; ++idx) {
            const uint64_t r = rows[idx];
            if (r >= row_count_) throw std::out_of_range("MmapTable prefetch row out of range");
            const uintptr_t addr = reinterpret_cast<uintptr_t>(view_ + base_offset_ + r * uint64_t(row_bytes_));
            const uintptr_t aligned = addr & ~(kPage - 1);
            const uintptr_t end = ((addr + row_bytes_) + kPage - 1) & ~(kPage - 1);
            WIN32_MEMORY_RANGE_ENTRY e{};
            e.VirtualAddress = reinterpret_cast<PVOID>(aligned);
            e.NumberOfBytes = SIZE_T(end - aligned);
            entries[idx] = e;
        }
        if (coalesce_prefetch_ && count > 1) {
            std::sort(entries, entries + count, [](const auto& a, const auto& b) {
                return reinterpret_cast<uintptr_t>(a.VirtualAddress) < reinterpret_cast<uintptr_t>(b.VirtualAddress);
            });
            size_t out = 0;
            for (size_t i = 1; i < count; ++i) {
                const uintptr_t cur_s = reinterpret_cast<uintptr_t>(entries[out].VirtualAddress);
                const uintptr_t cur_e = cur_s + entries[out].NumberOfBytes;
                const uintptr_t nxt_s = reinterpret_cast<uintptr_t>(entries[i].VirtualAddress);
                const uintptr_t nxt_e = nxt_s + entries[i].NumberOfBytes;
                if (nxt_s <= cur_e) {
                    entries[out].NumberOfBytes = SIZE_T(std::max(cur_e, nxt_e) - cur_s);
                } else {
                    entries[++out] = entries[i];
                }
            }
            count = out + 1;
        }
        return prefetch_fn_(GetCurrentProcess(), ULONG_PTR(count), entries, 0) != FALSE;
    }

    bool prefetch_bytes(uint64_t from, uint64_t bytes) const {
        const uint64_t size = row_count_ * uint64_t(row_bytes_);
        if (!view_ || !prefetch_fn_ || from > size || bytes > size - from) return false;
        WIN32_MEMORY_RANGE_ENTRY e{};
        e.VirtualAddress = const_cast<uint8_t*>(view_ + base_offset_ + from);
        e.NumberOfBytes = SIZE_T(bytes);
        return prefetch_fn_(GetCurrentProcess(), 1, &e, 0) != FALSE;
    }

    void gather(std::span<const uint64_t> rows, uint8_t* dst, bool do_prefetch = true) const {
        if (!rows.empty() && !dst) throw std::invalid_argument("MmapTable gather requires non-null dst");
        if (do_prefetch) prefetch(rows);
        for (size_t i = 0; i < rows.size(); ++i) {
            std::memcpy(dst + i * row_bytes_, row_ptr(rows[i]), row_bytes_);
        }
    }

    void gather_strided(std::span<const uint64_t> rows, uint8_t* dst, size_t dst_stride, bool do_prefetch = true) const {
        if (!rows.empty() && !dst) throw std::invalid_argument("MmapTable gather_strided requires non-null dst");
        if (dst_stride < row_bytes_) throw std::invalid_argument("dst_stride < row_bytes");
        if (do_prefetch) prefetch(rows);
        for (size_t i = 0; i < rows.size(); ++i) {
            std::memcpy(dst + i * dst_stride, row_ptr(rows[i]), row_bytes_);
        }
    }

  private:
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
    const uint8_t* view_ = nullptr;
    uint64_t file_bytes_ = 0;
    uint64_t base_offset_ = 0;
    uint64_t row_count_ = 0;
    size_t row_bytes_ = 0;
    bool coalesce_prefetch_ = true;
    std::atomic<bool> warm_{false};
    PrefetchFn prefetch_fn_ = nullptr;
};

}
