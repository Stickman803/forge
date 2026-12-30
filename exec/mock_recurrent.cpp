#include "forge_engine_hip_abi.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Words = std::vector<int32_t>;

uint64_t mix(uint64_t h, int32_t w) { return (h ^ (uint64_t) (uint32_t) w) * 0x100000001B3ull + 0x9E37ull; }
uint64_t of(const Words& all) {
    uint64_t h = 7;
    for (const int32_t w : all) h = mix(h, w);
    return h;
}

struct State {
    Words cells;
    int at = 0;
    uint64_t sum = 7;
};

struct Chat {
    State now, kept;
};

bool there(const char* name) {
    const char* const path = std::getenv(name);
    return path && std::ifstream(path).good();
}

struct Mock {
    const bool steps = std::getenv("MOCK_GLOBAL_LAYERS") != nullptr;
    const char* const pad = std::getenv("MOCK_PAD");
    const char* const disk = std::getenv("MOCK_DISK");
    std::map<std::string, int> filed;
    int live = 0, since = 0;
    float heat = 0;
    std::vector<Chat> chats = std::vector<Chat>(1);
    std::map<int, State> places;
    int seat = 0;
    Words open;
    ForgeHipStats stats{};
    int reads = 0;

    Chat& chat() { return chats[(size_t) seat]; }
    void come(int position) {
        since = live == seat ? std::min(since, position) : position;
        live = seat;
    }
    void stand(int position) {
        Chat& c = chat();
        open.clear();
        if (steps && live == seat && position && position >= since && position < c.now.at) {
            c.now.cells.resize((size_t) position);
            c.now = {c.now.cells, position, of(c.now.cells)};
        }
        come(position);
        if (position == c.now.at) return;
        if (position == 0) {
            c = {};
            return;
        }
        if (position != c.kept.at) throw std::runtime_error("the mock cannot step back to " + std::to_string(position) + " from " + std::to_string(c.now.at));
        c.now = c.kept;
    }
    void add(int32_t w) {
        State& s = chat().now;
        s.cells.resize((size_t) s.at);
        s.cells.push_back(w);
        s.sum = mix(s.sum, w);
        ++s.at;
        if (s.sum != of(s.cells)) throw std::runtime_error("the mock's state does not fit its text");
    }
    static int32_t next(uint64_t h) { return (int32_t) (h >> 20) % 500 + 5 + ((int32_t) (h >> 20) % 500 + 5 < 0 ? 500 : 0); }
};

template <class F> int answer(void* h, char* err, size_t cap, F&& work) {
    try {
        return work(*static_cast<Mock*>(h));
    } catch (const std::exception& e) {
        std::snprintf(err, cap, "%s", e.what());
        std::fprintf(stderr, "mock: %s\n", e.what());
        return 2;
    }
}

}

extern "C" {
FORGE_HIP_API int forge_hip_create(const ForgeHipConfig*, void** out, char*, size_t) {
    *out = new Mock;
    return 0;
}
FORGE_HIP_API void forge_hip_destroy(void* h) { delete static_cast<Mock*>(h); }
FORGE_HIP_API int forge_hip_info(void*, ForgeHipInfo* i) {
    *i = {};
    i->layers = 40;
    const char* const kind = std::getenv("MOCK_GLOBAL_LAYERS");
    i->vocab = kind ? 262144 : 248320;
    i->global_layers = kind ? std::atoi(kind) : 0;
    i->kv_heads = 8;
    i->head_dim = 256;
    i->rows = 8;
    return 0;
}
FORGE_HIP_API int forge_hip_stats(void* h, ForgeHipStats* s) {
    *s = static_cast<Mock*>(h)->stats;
    return 0;
}
FORGE_HIP_API int forge_hip_forward(void*, const ForgeHipBatch*, float*, char*, size_t) { return 1; }
FORGE_HIP_API int forge_hip_forward_topk(void* h, const ForgeHipBatch* b, ForgeHipTopKRow* top, int32_t, float*, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        m.stand(b->committed_len);
        uint64_t s = m.chat().now.sum;
        for (int r = 0; r < b->active_rows; ++r) {
            s = mix(s, b->row_tokens[r]);
            if (!b->need_logits) continue;
            top[r].count = 1;
            top[r].overflow = 0;
            top[r].ids[0] = Mock::next(m.heat > 0 ? mix(s, (int32_t) (m.heat * 1000)) : s);
            top[r].logits[0] = 9.f;
        }
        if (b->commit_direct)
            for (int r = 0; r < b->active_rows; ++r) m.add(b->row_tokens[r]);
        else m.open.assign(b->row_tokens, b->row_tokens + b->active_rows);
        return 0;
    });
}
FORGE_HIP_API int forge_hip_commit_kv(void* h, const ForgeHipCommit* c, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        const Words rows = m.open;
        m.open.clear();
        for (int i = 0; i < c->count; ++i) m.add(rows.at((size_t) i));
        return 0;
    });
}
FORGE_HIP_API int forge_hip_prefill(void* h, const ForgeHipPrefillReq* q, float* logits, ForgeHipPrefillStats* st, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        *st = {};
        m.stand(q->start_pos);
        for (int i = 0; i < q->count; ++i) {
            m.add(q->tokens[i]);
            ++st->tokens_done;
        }
        st->chunks_done = 1;
        if (q->want_logits && logits) {
            std::fill(logits, logits + 248320, 0.f);
            logits[Mock::next(m.chat().now.sum)] = 9.f;
        }
        return 0;
    });
}
FORGE_HIP_API int forge_hip_keep_point(void* h, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        m.chat().kept = m.chat().now;
        return 0;
    });
}
FORGE_HIP_API int forge_hip_chats(void* h, int32_t n, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        m.chats.resize((size_t) n);
        return 0;
    });
}
FORGE_HIP_API int forge_hip_sit(void* h, int32_t n, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        m.seat = n;
        return 0;
    });
}
FORGE_HIP_API int forge_hip_drop(void* h, int32_t n, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        m.chats.at((size_t) n) = {};
        std::fprintf(stderr, "mock: dropped %d\n", n);
        return 0;
    });
}
FORGE_HIP_API int forge_hip_mark(void* h, int32_t place, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        m.places[place] = m.chat().now;
        return 0;
    });
}
FORGE_HIP_API int forge_hip_back(void* h, int32_t place, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        const State s = m.places.at(place);
        const State& now = m.chat().now;
        if (s.at > now.at || !std::equal(s.cells.begin(), s.cells.end(), now.cells.begin())) throw std::runtime_error("that mark is of another chat");
        m.chat().now = s;
        m.come(s.at);
        return 0;
    });
}
FORGE_HIP_API int forge_hip_noise(void* h, uint64_t, float heat, float, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        m.heat = heat;
        return 0;
    });
}
FORGE_HIP_API int forge_hip_quiet(void* h, char* err, size_t cap) {
    return answer(h, err, cap, [](Mock&) {
        if (there("MOCK_NOT_QUIET")) throw std::runtime_error("the mock is not quiet");
        return 0;
    });
}
FORGE_HIP_API int forge_hip_shelve(void* h, int32_t out, int32_t place, const char* path, int32_t, const uint32_t* const*, int32_t count, char* err, size_t cap) {
    return answer(h, err, cap, [&](Mock& m) {
        const std::string p = path;
        State& now = m.chat().now;
        if (out) {
            if (there("MOCK_SLOW")) std::this_thread::sleep_for(std::chrono::milliseconds(400));
            int& had = m.filed[p];
            if (m.disk && count > had) std::this_thread::sleep_for(std::chrono::milliseconds((count - had) * 1000LL / std::stoll(m.disk)));
            had = std::max(had, count);
            std::ofstream(p + ".hub", std::ios::binary).write((const char*) now.cells.data(), (std::streamsize) count * 4);
            if (m.pad) std::filesystem::resize_file(p + ".hub", std::stoull(m.pad));
            if (place < 0) return 0;
            const State& s = m.places.at(place);
            if (s.at != count) throw std::runtime_error("no mark stands there");
            std::ofstream(p + "." + std::to_string(count), std::ios::binary).write((const char*) &s.sum, 8);
            return 0;
        }
        m.live = -1;
        if (there("MOCK_SHORT")) throw std::runtime_error("no spare memory for another chat");
        State s;
        s.at = count;
        s.cells.resize((size_t) count);
        if (!std::ifstream(p + ".hub", std::ios::binary).read((char*) s.cells.data(), (std::streamsize) count * 4) ||
            !std::ifstream(p + "." + std::to_string(count), std::ios::binary).read((char*) &s.sum, 8)) throw std::runtime_error("that chat is not on the disk");
        if (s.sum != of(s.cells)) throw std::runtime_error("the disk holds another text");
        m.chat() = {s, {}};
        m.places[place] = s;
        m.come(count);
        return 0;
    });
}
}
