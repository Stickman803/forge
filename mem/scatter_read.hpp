#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace forge {

class ScatterRead {
  public:
    static constexpr size_t PAGE = 4096, ASK = 512;

    explicit ScatterRead(const std::string& path, int hands) {
        for (int i = 0; i < hands; ++i) {
            auto l = std::make_unique<Lane>();
            l->file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (l->file == INVALID_HANDLE_VALUE) break;
            l->port = CreateIoCompletionPort(l->file, nullptr, 0, 1);
            if (!l->port) break;
            lanes_.push_back(std::move(l));
        }
    }

    void bring(std::vector<uint64_t>& pages) {
        if (lanes_.empty() || pages.empty()) return;
        const std::lock_guard<std::mutex> alone(door_);
        std::atomic<size_t> next{0};
        const auto walk = [&](Lane& l) {
            for (size_t at; (at = next.fetch_add(ASK)) < pages.size();) l.bring(pages.data() + at, std::min(ASK, pages.size() - at));
        };
        std::vector<std::thread> hands;
        for (size_t i = 1; i < std::min(lanes_.size(), (pages.size() + ASK - 1) / ASK); ++i) {
            try {
                hands.emplace_back(walk, std::ref(*lanes_[i]));
            } catch (const std::exception&) {
                break;
            }
        }
        walk(*lanes_[0]);
        for (auto& t : hands) t.join();
    }

  private:
    struct Lane {
        HANDLE file = INVALID_HANDLE_VALUE, port = nullptr;
        std::vector<OVERLAPPED> asked = std::vector<OVERLAPPED>(ASK);
        std::vector<uint8_t> into = std::vector<uint8_t>(ASK * PAGE);

        Lane() = default;
        Lane(const Lane&) = delete;
        ~Lane() {
            if (port) CloseHandle(port);
            if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        }
        void bring(uint64_t* pages, size_t count) {
            std::sort(pages, pages + count);
            count = size_t(std::unique(pages, pages + count) - pages);
            size_t out = 0;
            for (size_t i = 0; i < count; ++i) {
                asked[i] = {};
                asked[i].Offset = DWORD(pages[i] * PAGE);
                asked[i].OffsetHigh = DWORD(pages[i] * PAGE >> 32);
                if (ReadFile(file, into.data() + i * PAGE, DWORD(PAGE), nullptr, &asked[i]) || GetLastError() == ERROR_IO_PENDING) ++out;
            }
            while (out) {
                OVERLAPPED_ENTRY done[64];
                ULONG got = 0;
                if (GetQueuedCompletionStatusEx(port, done, 64, &got, INFINITE, FALSE)) out -= got;
            }
        }
    };
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::mutex door_;
};

}
