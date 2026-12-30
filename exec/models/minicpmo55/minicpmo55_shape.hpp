#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::minicpmo55 {

constexpr int LAYERS = 40, H = 2048, A = 4096, F = 512, UP = 2 * F, NE = 256, K = 8;
constexpr int QH = 16, KVH = 2, HD = 256, RD = 64, AXES = 3;
constexpr int VH = 32, KH = 16, DS = 128, RAW = 8192, AB = 2 * VH;
constexpr int QROWS = 2 * QH * HD, KROWS = KVH * HD, ATTN_ROWS = QROWS + 2 * KROWS;
constexpr int WIDE = 8, PAGE_SLOTS = 64;
constexpr double THETA = 1.0e7;
constexpr float EPS = 1.0e-6f;

enum Codec5 : int { kF32, kQ4K, kQ6F };
enum Kind : int { NORM_MIX, NORM_FFN, MIX_A, MIX_B, MIX_C, MIX_OUT, TAPS, DT, RATE, GAMMA, Q_NORM, K_NORM, GATES, SHARED_UP, SHARED_DOWN, EXPERT_UP, EXPERT_DOWN, OUT_NORM, HEAD, EMBED, KINDS };
constexpr int MODEL = 0xFFFF;
constexpr bool attends(int layer) { return layer % 4 == 3; }

constexpr size_t row_bytes(int codec, int cols) { return codec == kF32 ? (size_t) cols * 4 : (size_t) cols / 256 * (codec == kQ4K ? 144 : 210); }

struct PackHead {
    char magic[8];
    uint32_t version, entries, layers, width, experts, picked, heads, kv_heads, head_dim, hidden, vocab, taps, state, spare;
    uint64_t table_at, bytes, none;
};
static_assert(sizeof(PackHead) == 88);
struct Entry {
    uint32_t key, codec, rows, cols;
    uint64_t at, bytes;
};
static_assert(sizeof(Entry) == 32);

struct PackMap {
    PackHead head{};
    std::vector<Entry> table;

    void take(const std::vector<char>& front) {
        if (front.size() < sizeof(PackHead)) throw std::runtime_error("the pack is empty");
        std::memcpy(&head, front.data(), sizeof head);
        if (std::memcmp(head.magic, "FORGEMO5", 8) || head.version != 1) throw std::runtime_error("this is not a MiniCPM-o 5.5 pack of version 1");
        if (head.layers != LAYERS || head.width != H || head.experts != NE || head.picked != K || head.heads != QH || head.kv_heads != KVH || head.head_dim != HD || head.hidden != F || head.state != DS)
            throw std::runtime_error("the pack holds a model of another shape");
        if (head.table_at + head.entries * sizeof(Entry) > front.size()) throw std::runtime_error("the pack table is longer than expected");
        table.resize(head.entries);
        std::memcpy(table.data(), front.data() + head.table_at, table.size() * sizeof(Entry));
    }
    const Entry& find(int layer, int kind, int rows, int cols) const {
        for (const Entry& e : table)
            if (e.key == ((uint32_t) layer << 16 | (uint32_t) kind)) {
                if ((int) e.rows != rows || (int) e.cols != cols || e.bytes != rows * row_bytes((int) e.codec, cols)) throw std::runtime_error("layer " + std::to_string(layer) + " piece " + std::to_string(kind) + " has another shape");
                return e;
            }
        throw std::runtime_error("layer " + std::to_string(layer) + " piece " + std::to_string(kind) + " is missing from the pack");
    }
};

}
