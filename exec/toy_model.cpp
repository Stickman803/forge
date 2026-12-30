#include "plain_engine.hpp"

#include <fstream>
#include <map>

namespace {

uint64_t mix(uint64_t h, int32_t w) { return (h ^ (uint64_t) (uint32_t) w) * 0x100000001B3ull + 0x9E37ull; }
bool there(const char* name) {
    const char* const path = std::getenv(name);
    return path && std::ifstream(path).good();
}

struct Toy {
    static constexpr int CELL = 4;
    struct HostHands {
        std::vector<uint8_t> room;
        uint8_t* desk(size_t bytes) { return room.resize(bytes), room.data(); }
        void copy(const forge::shelf::Piece& p, uint8_t* here, size_t bytes, bool in) { std::memcpy(in ? p.card : here, in ? here : p.card, bytes); }
        void wait() {}
    } hand;
    const char* const kind = std::getenv("MOCK_GLOBAL_LAYERS");
    int context;
    std::vector<int32_t> keys;
    std::vector<uint64_t> sums;
    uint64_t sum = 7;

    explicit Toy(const ForgeHipConfig& c) : context((c.ctx + CELL - 1) / CELL * CELL), keys((size_t) context), sums((size_t) context) {}

    HostHands& hands() { return hand; }
    int vocab() const { return kind ? 262144 : 248320; }
    int most_rows() const { return 8; }
    void tell(ForgeHipInfo& to) const {
        to.layers = 40;
        to.global_layers = kind ? std::atoi(kind) : 0;
        to.kv_heads = 8;
        to.head_dim = 256;
    }
    void clear() { sum = 7; }
    std::vector<forge::shelf::Column> columns() {
        return {{(uint8_t*) keys.data(), CELL * sizeof(int32_t), true}, {(uint8_t*) sums.data(), CELL * sizeof(uint64_t), true}};
    }
    std::vector<forge::shelf::Piece> state(uint8_t* host) { return {{&sum, host, sizeof sum}}; }
    void run(const int32_t* words, int count, int at, float* logits, int from) {
        if (at + count > context) throw std::out_of_range("the toy is out of positions");
        if (at && sums[(size_t) at - 1] != sum) throw std::runtime_error("the toy's state does not fit its keys");
        for (int r = 0; r < count; ++r) {
            keys[(size_t) (at + r)] = words[r];
            sums[(size_t) (at + r)] = sum = mix(sum, words[r]);
            if (!logits || r < from) continue;
            float* const x = logits + (size_t) (r - from) * (size_t) vocab();
            std::fill(x, x + vocab(), 0.f);
            const int32_t v = (int32_t) (sum >> 20) % 500 + 5;
            x[v < 0 ? v + 500 : v] = 9.f;
        }
    }
};

struct Door : forge::plain::Engine<Toy> {
    using Engine::Engine;
    std::map<std::string, int> filed;
    void quiet() {
        if (!there("MOCK_NOT_QUIET")) return;
        std::fprintf(stderr, "mock: the mock is not quiet\n");
        throw std::runtime_error("the mock is not quiet");
    }
    void drop(int which) {
        Engine::drop(which);
        std::fprintf(stderr, "mock: dropped %d\n", which);
    }
    void shelve(bool out, int place, const char* path, int n, const uint32_t* const* t, int count) {
        if (out && there("MOCK_SLOW")) std::this_thread::sleep_for(std::chrono::milliseconds(400));
        if (!out && there("MOCK_SHORT")) throw std::runtime_error("no spare memory for another chat");
        Engine::shelve(out, place, path, n, t, count);
        if (const char* const disk = std::getenv("MOCK_DISK"); out && disk) {
            int& had = filed[path];
            if (count > had) std::this_thread::sleep_for(std::chrono::milliseconds((count - had) * 1000LL / std::stoll(disk)));
            had = std::max(had, count);
        }
        const char* const pad = std::getenv("MOCK_PAD");
        if (out && pad) std::filesystem::resize_file(std::string(path) + ".hub", std::stoull(pad));
    }
};

}

FORGE_PLAIN_ENGINE(Door)
