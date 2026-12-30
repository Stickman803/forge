#include "picture_shelf.hpp"

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>

using namespace forge::exec;

namespace {

int g_bad = 0;
void check(const char* name, bool ok) {
    g_bad += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
}

struct Was {
    std::vector<float> rows;
    int32_t nx = 0;
    uint64_t mark = 0;
};
Was was_read(const std::string& path, int count, int width) {
    Was out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    std::fseek(f, 0, SEEK_END);
    std::vector<char> raw(size_t(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) raw.clear();
    std::fclose(f);
    const size_t cells = size_t(count) * size_t(width);
    if (raw.size() == 20 + cells * 4) std::memcpy(&out.nx, raw.data() + 8, 4);
    if (raw.size() >= cells * 4) {
        out.rows.resize(cells);
        std::memcpy(out.rows.data(), raw.data() + raw.size() - cells * 4, cells * 4);
    } else if (raw.size() == cells * 2) {
        for (size_t i = 0; i < cells; ++i) {
            uint16_t half = 0;
            std::memcpy(&half, raw.data() + i * 2, 2);
            out.rows.push_back(__builtin_bit_cast(float, uint32_t(half) << 16));
        }
    }
    Picture pic;
    pic.rows = out.rows;
    pic.nx = out.nx;
    out.mark = picture_mark(pic);
    return out;
}

template <class T> std::string save(const std::string& path, const std::vector<T>& data, const std::vector<int32_t>& head = {}) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(head.data(), 4, head.size(), f) != head.size() || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(2);
    return path;
}

std::vector<float> noise(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> out(n);
    for (float& x : out) x = float(int32_t(rng())) * 1e-9f;
    return out;
}

std::vector<int32_t> streamed(const std::string& text) {
    std::vector<int32_t> out;
    std::istringstream in(text);
    for (int32_t n; in >> n;) out.push_back(n);
    return out;
}

void ints() {
    std::string big = "  ", odd = " \t\n\v\f\r+-0129xe,.";
    std::mt19937 rng(7);
    for (int i = 0; i < 200000; ++i) big += std::to_string(i % 5 ? int32_t(rng() % 202048) : -int32_t(rng() & 0x3FFFFFFF) - 1) + (i % 97 ? " " : " \t ");
    bool same = true;
    const auto tell = [&](const std::string& text) {
        std::vector<int32_t> got;
        read_ints(text, got);
        const bool ok = got == streamed(text);
        if (!ok && same) std::printf("differs on '%s'\n", text.substr(0, 60).c_str());
        same = same && ok;
        return got.size();
    };
    for (const char* text : {"", " ", "5", " 5 ", "-5", "+5", "+-5", "-+5", "--5", "-", "+", "- 5", "1 -", "007", "-0", "1 2x 3", "x", "1,2", "1.5", "0x10", "1e3", "2147483647", "2147483648 1", "-2147483648", "-2147483649 1", "99999999999999999999 1", "1\t2\n3\r\n4\v5\f6"}) tell(text);
    check("edge cases as istringstream", same);
    for (int i = 0; i < 20000; ++i) {
        std::string text;
        for (int k = int(rng() % 14); k > 0; --k) text += odd[rng() % odd.size()];
        tell(text);
    }
    check("20,000 random texts as istringstream", same);
    check("200,000 numbers as istringstream", tell(big) == 200000 && same);
}

void shelf(const std::string& path) {
    constexpr int W = 64, N = 6;
    const std::vector<float> data = noise(W * N, 1), other = noise(W * N, 2);
    std::vector<uint16_t> half;
    for (const float x : data) half.push_back(uint16_t(__builtin_bit_cast(uint32_t, x) >> 16));
    const std::string plain = save(path + ".plain", data), grid = save(path + ".grid", data, {0x31455653, N, 3, 2, W}), bf16 = save(path + ".bf16", half);
    for (const std::string& file : {plain, grid, bf16}) {
        PictureShelf s;
        const Was want = was_read(file, N, W);
        const PictureRef first = s.meet(file, N, W);
        check("the mark and the rows of before", first.count == N && first.mark == want.mark && first.nx == want.nx && s.rows(first, W)->rows == want.rows);
        const HANDLE shut = CreateFileA(file.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        const PictureRef again = s.meet(file, N, W);
        check("a known picture is not opened", shut != INVALID_HANDLE_VALUE && !std::fopen(file.c_str(), "rb") && again.count == N && again.mark == want.mark && again.nx == want.nx && !again.held);
        check("a warm picture is not opened", s.rows(again, W) == first.held);
        CloseHandle(shut);
        check("another row count is refused", s.meet(file, N - 1, W).count == 0);
    }
    PictureShelf s;
    const PictureRef ref = s.meet(plain, N, W);
    std::vector<PictureRef> more;
    for (int i = 0; i < 4; ++i) more.push_back(s.meet(save(path + std::to_string(i), noise(W * N, uint32_t(i) + 10)), N, W));
    PictureRef bare = ref;
    bare.held.reset();
    const auto back = s.rows(bare, W);
    check("a cooled picture is read again", back && back != ref.held && back->rows == data);
    Sleep(20);
    save(plain, other);
    for (PictureRef& m : more) m.held.reset(), s.rows(m, W);
    check("a file that became another picture is not taken for it", !s.rows(bare, W));
    const PictureRef now = s.meet(plain, N, W);
    check("a changed file is a new picture", now.count == N && now.mark != ref.mark && s.rows(now, W)->rows == other);
    std::remove(plain.c_str());
    check("a missing file is refused", s.meet(plain, N, W).count == 0);
    Picture p0{data, 3, 2};
    const uint64_t base_mark = picture_mark(p0);
    bool lane_ok = true;
    for (size_t idx = 0; idx < 16 && idx < data.size(); ++idx) {
        Picture p1 = p0;
        p1.rows[idx] += 1.0f;
        if (picture_mark(p1) == base_mark) lane_ok = false;
    }
    Picture pnx = p0;
    pnx.nx = 4;
    check("8-lane picture_mark reacts to every lane and nx", lane_ok && picture_mark(pnx) != base_mark);
    for (const std::string& end : {std::string(".grid"), std::string(".bf16"), std::string("0"), std::string("1"), std::string("2"), std::string("3")}) std::remove((path + end).c_str());
}

void whole_chats(const std::string& path) {
    constexpr int W = 64, N = 6;
    const int most = int(PictureShelf::kWarmWhole);
    PictureShelf s(true), few;
    std::vector<PictureRef> all;
    std::vector<std::string> files;
    for (int i = 0; i < most + 6; ++i) {
        files.push_back(save(path + ".w" + std::to_string(i), noise(W * N, uint32_t(i) + 50)));
        all.push_back(s.meet(files.back(), N, W));
        (void)few.meet(files.back(), N, W);
        all.back().held.reset();
    }
    const auto turn = [&](PictureShelf& shelf) {
        std::vector<std::shared_ptr<const Picture>> got;
        int had = 0;
        for (const PictureRef& r : all) had += (got.emplace_back(shelf.kept(r))) != nullptr;
        for (size_t i = 0; i < all.size(); ++i)
            if (!got[i]) got[i] = shelf.rows(all[i], W);
        for (size_t i = 0; i < all.size(); ++i)
            if (!got[i] || got[i]->rows != noise(W * N, uint32_t(i) + 50)) return -1;
        return had;
    };
    (void)turn(s);
    check("a chat longer than the shelf still finds a full shelf each turn", turn(s) == most && turn(s) == most);
    (void)turn(few);
    check("Glimmer's shelf keeps its three", turn(few) == int(PictureShelf::kWarm));
    for (const std::string& f : files) std::remove(f.c_str());
}

double ms(auto&& act) {
    const auto from = std::chrono::steady_clock::now();
    act();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
}

int bench(const std::string& path, int pictures) {
    constexpr int W = 6656, N = 2925;
    std::vector<std::string> files;
    for (int i = 0; i < pictures; ++i) files.push_back(save(path + std::to_string(i), noise(size_t(W) * N, uint32_t(i))));
    std::string ids;
    std::mt19937 rng(3);
    for (int i = 0; i < 140000; ++i) ids += std::to_string(rng() % 202048) + " ";
    std::vector<uint64_t> was(files.size()), now;
    const double before = ms([&] {
        std::vector<Was> all;
        for (const std::string& f : files) all.push_back(was_read(f, N, W));
        for (size_t i = 0; i < all.size(); ++i) was[i] = all[i].mark;
    });
    PictureShelf s;
    for (size_t i = 0; i + 1 < files.size(); ++i) (void)s.meet(files[i], N, W);
    const auto turn = [&] {
        now.clear();
        std::vector<PictureRef> refs;
        for (const std::string& f : files) refs.push_back(s.meet(f, N, W));
        (void)s.rows(refs.back(), W);
        for (const PictureRef& r : refs) now.push_back(r.mark);
    };
    const double fresh = ms(turn), known = ms(turn);
    size_t n = 0;
    std::vector<int32_t> got;
    const double stream = ms([&] { n = streamed(ids).size(); }), fast = ms([&] { read_ints(ids, got); });
    std::printf("BENCH pictures=%d same=%d before_ms=%.1f new_picture_ms=%.1f known_ms=%.3f ints_same=%d ints_before_ms=%.1f ints_ms=%.2f\n", pictures, was == now, before, fresh, known, n == got.size(), stream, fast);
    for (const std::string& f : files) std::remove(f.c_str());
    return was != now;
}

}

int main(int argc, char** argv) {
    const std::string path = std::string(argv[0]) + ".rows";
    if (argc > 1) return bench(path, std::atoi(argv[1]));
    ints();
    shelf(path);
    whole_chats(path);
    std::printf("%s\n", g_bad ? "FAILED" : "ALL OK");
    return g_bad != 0;
}
