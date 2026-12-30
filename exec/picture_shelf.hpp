#pragma once
#include "picture_rows.hpp"

#include <algorithm>
#include <charconv>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace forge::exec {

inline const char* next_int(const char* at, const char* end, int32_t& to) {
    while (at != end && (*at == ' ' || (*at >= '\t' && *at <= '\r'))) ++at;
    if (at != end && *at == '+' && ++at != end && *at == '-') return nullptr;
    const auto got = std::from_chars(at, end, to);
    return got.ec == std::errc() ? got.ptr : nullptr;
}
inline void read_ints(std::string_view text, std::vector<int32_t>& to) {
    const char* at = text.data();
    const char* const end = at + text.size();
    for (int32_t n = 0; (at = next_int(at, end, n));) to.push_back(n);
}

inline uint64_t picture_mark(const Picture& picture) {
    const std::vector<float>& p = picture.rows;
    uint64_t mark = 1469598103934665603ull + uint64_t(picture.nx);
    for (size_t i = 0; i + 1 < p.size(); i += 2) {
        uint64_t two = 0;
        std::memcpy(&two, p.data() + i, 8);
        mark = (mark ^ two) * 1099511628211ull;
        mark ^= mark >> 32;
    }
    return mark;
}

struct FileStamp {
    uint64_t size = 0, written = 0;
    bool operator==(const FileStamp&) const = default;
};
inline std::optional<FileStamp> stamp_of(const std::string& path) {
    WIN32_FILE_ATTRIBUTE_DATA about{};
    if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &about)) return std::nullopt;
    return FileStamp{uint64_t(about.nFileSizeHigh) << 32 | about.nFileSizeLow, uint64_t(about.ftLastWriteTime.dwHighDateTime) << 32 | about.ftLastWriteTime.dwLowDateTime};
}

struct PictureRef {
    std::string path;
    int count = 0, end = 0;
    uint64_t mark = 0;
    int32_t nx = 0, ny = 0;
    FileStamp stamp;
    mutable std::shared_ptr<const Picture> held;
};

class PictureShelf {
  public:
    static constexpr size_t kKnown = 512, kWarm = 3, kWarmBytes = size_t(256) << 20;

    PictureRef meet(const std::string& path, int count, int width) {
        PictureRef ref;
        ref.path = path;
        const auto stamp = count > 0 ? stamp_of(path) : std::nullopt;
        if (!stamp) return ref;
        ref.stamp = *stamp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (const auto at = known_.find(path); at != known_.end() && at->second.count == count && at->second.stamp == *stamp) {
                at->second.used = ++uses_;
                ref.count = count;
                ref.mark = at->second.mark;
                ref.nx = at->second.nx;
                ref.ny = at->second.ny;
                return ref;
            }
        }
        auto rows = load(path, count, width);
        if (rows->rows.empty()) return ref;
        ref.count = count;
        ref.mark = picture_mark(*rows);
        ref.nx = rows->nx;
        ref.ny = rows->ny;
        ref.held = std::move(rows);
        std::lock_guard<std::mutex> lk(mu_);
        known_[path] = {count, ref.nx, ref.ny, ref.mark, ref.stamp, ++uses_};
        if (known_.size() > kKnown) known_.erase(std::min_element(known_.begin(), known_.end(), [](const auto& a, const auto& b) { return a.second.used < b.second.used; }));
        warm(ref.mark, ref.held);
        return ref;
    }

    std::shared_ptr<const Picture> rows(const PictureRef& ref, int width) {
        if (ref.held) return ref.held;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (const auto at = std::find_if(warm_.begin(), warm_.end(), [&](const Warm& w) { return w.first == ref.mark; }); at != warm_.end()) {
                std::rotate(at, at + 1, warm_.end());
                return warm_.back().second;
            }
        }
        const auto stamp = stamp_of(ref.path);
        if (!stamp) return nullptr;
        auto rows = load(ref.path, ref.count, width);
        if (rows->rows.empty() || (*stamp != ref.stamp && picture_mark(*rows) != ref.mark)) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        warm(ref.mark, rows);
        return rows;
    }

  private:
    struct Known {
        int count = 0;
        int32_t nx = 0, ny = 0;
        uint64_t mark = 0;
        FileStamp stamp;
        uint64_t used = 0;
    };
    using Warm = std::pair<uint64_t, std::shared_ptr<const Picture>>;

    static std::shared_ptr<const Picture> load(const std::string& path, int count, int width) { return std::make_shared<const Picture>(read_picture(path, count, width)); }
    void warm(uint64_t mark, const std::shared_ptr<const Picture>& rows) {
        std::erase_if(warm_, [&](const Warm& w) { return w.first == mark; });
        warm_.emplace_back(mark, rows);
        size_t bytes = 0;
        for (const Warm& w : warm_) bytes += w.second->rows.size() * sizeof(float);
        while (warm_.size() > kWarm || (bytes > kWarmBytes && !warm_.empty())) {
            bytes -= warm_.front().second->rows.size() * sizeof(float);
            warm_.erase(warm_.begin());
        }
    }

    std::mutex mu_;
    std::unordered_map<std::string, Known> known_;
    std::vector<Warm> warm_;
    uint64_t uses_ = 0;
};

}
