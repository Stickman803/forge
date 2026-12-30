#include "scatter_read.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

int main() {
    const std::filesystem::path at = std::filesystem::temp_directory_path() / "forge_test_scatter.bin";
    constexpr uint64_t PAGES = 700;
    std::ofstream(at, std::ios::binary) << std::string(PAGES * forge::ScatterRead::PAGE - 100, 'x');
    {
        forge::ScatterRead reads(at.string(), 3);
        std::vector<uint64_t> none, one{0}, all, past;
        for (uint64_t i = 0; i < 5000; ++i) all.push_back(i * 37 % PAGES);
        for (uint64_t i = 0; i < 600; ++i) past.push_back(PAGES - 1 + i % 9);
        for (auto* pages : {&none, &one, &all, &past, &one}) reads.bring(*pages);
        std::vector<uint64_t> a = all, b = past;
        std::thread other([&] { reads.bring(a); });
        reads.bring(b);
        other.join();
    }
    std::filesystem::remove(at);
    forge::ScatterRead missing(at.string(), 3);
    std::vector<uint64_t> two{1, 2};
    missing.bring(two);
    std::printf("TEST scattered reads end: past the end of the file, twice the same page, two callers, no file OK\n");
}
