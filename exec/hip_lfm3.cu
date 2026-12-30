#include "models/lfm3/lfm3_engine.cuh"
#include "plain_engine.hpp"

namespace {

using kf::lfm3::Lfm3GpuEngine;

struct Lfm3 {
    static constexpr int CELL = 4, CONV = 2048 * 6, KEYS = 4 * 64;
    forge::CardMemory<> mem;
    lfm3_loader::Lfm3Pack pack;
    Lfm3GpuEngine engine;
    forge::plain::Hands hand{mem};
    int32_t* words = nullptr;
    float* out = nullptr;

    explicit Lfm3(const ForgeHipConfig& c) {
        mem.card = forge::bus::pick(c.bus_hub > 0 ? c.bus_hub : 3);
        mem.here();
        std::string why;
        if (!pack.load(c.model_dir, why)) throw std::runtime_error(why);
        engine.init(pack);
        hand.stream = engine.st;
        words = mem.shared<int32_t>(Lfm3GpuEngine::kMaxBatch);
        out = mem.shared<float>((size_t) vocab());
    }
    forge::plain::Hands& hands() { return hand; }
    int vocab() const { return 128000; }
    int most_rows() const { return Lfm3GpuEngine::kMaxBatch; }
    void tell(ForgeHipInfo& to) const {
        to.layers = 24;
        to.kv_heads = 4;
        to.head_dim = 128;
    }
    void clear() {
        mem.here();
        engine.reset_state();
    }
    std::vector<forge::shelf::Column> columns() {
        std::vector<forge::shelf::Column> all;
        for (uint32_t* const cache : {engine.d_k_cache, engine.d_v_cache})
            for (int l = 0; l < engine.n_attn; ++l) all.push_back({(uint8_t*) (cache + (size_t) l * Lfm3GpuEngine::kCtxMax * KEYS), (size_t) CELL * KEYS * sizeof(uint32_t), true});
        return all;
    }
    std::vector<forge::shelf::Piece> state(uint8_t* host) { return {{engine.d_conv_state, host, (size_t) engine.n_recr * CONV * sizeof(float)}}; }
    void run(const int32_t* in, int count, int at, float* logits, int from) {
        if (at + count > Lfm3GpuEngine::kCtxMax) throw std::out_of_range("LFM3 holds 4096 words here");
        mem.here();
        for (int done = 0, n; done < count; done += n) {
            n = logits && done >= from ? 1 : logits ? from + 1 - done : count - done;
            const bool ask = logits && done + n > from;
            std::copy_n(in + done, n, words);
            engine.forward_chunk(words, at + done, n, ask, engine.d_gen_ids, false);
            if (ask) forge::check_hip(hipMemcpyAsync(out, engine.d_logits, (size_t) vocab() * sizeof(float), hipMemcpyDeviceToHost, engine.st), "logits");
            hand.wait();
            if (ask) std::copy_n(out, vocab(), logits + (size_t) (done + n - 1 - from) * (size_t) vocab());
        }
    }
};
using Door = forge::plain::Engine<Lfm3>;

}

FORGE_PLAIN_ENGINE(Door)
