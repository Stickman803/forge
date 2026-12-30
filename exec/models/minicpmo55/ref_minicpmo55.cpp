#include "llama.h"
#include "ggml.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static FILE* out = nullptr;
static llama_context* ctx = nullptr;
static int vocab = 0, width = 0;
static bool twice = false;
static void put(const void* p, size_t n) {
    if (fwrite(p, 1, n, out) != n) exit(4);
}
static void put(int32_t v) { put(&v, 4); }

enum Step : int32_t { END, DECODE_TOKENS, DECODE_EMBEDDINGS, REMOVE, SHIFT, WHOLE };

static void decode(const std::vector<int32_t>* tokens, const std::vector<float>* embeddings, const std::vector<int32_t>& pos) {
    const int n = (int) pos.size() / 3;
    llama_batch b = {};
    std::vector<llama_pos> p(pos);
    p.resize((size_t) n * 4, 0);
    std::vector<int32_t> count(n, 1);
    llama_seq_id zero = 0;
    std::vector<llama_seq_id*> seq(n, &zero);
    std::vector<int8_t> want(n, 1);
    b.n_tokens = n;
    b.token = tokens ? const_cast<int32_t*>(tokens->data()) : nullptr;
    b.embd = embeddings ? const_cast<float*>(embeddings->data()) : nullptr;
    b.pos = p.data();
    b.n_seq_id = count.data();
    b.seq_id = seq.data();
    b.logits = want.data();
    const auto run = [&] {
        if (!llama_decode(ctx, b)) return;
        fprintf(stderr, "llama_decode failed\n");
        exit(5);
    };
    if (twice && n == 1) {
        std::vector<uint8_t> kept(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        const bool saved = !kept.empty() && llama_state_seq_get_data_ext(ctx, kept.data(), kept.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == kept.size();
        run();
        const std::vector<float> before(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + vocab);
        llama_memory_t mem = llama_get_memory(ctx);
        const bool back = saved && llama_state_seq_set_data_ext(ctx, kept.data(), kept.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == kept.size() && llama_memory_seq_rm(mem, 0, p[0], -1) && llama_memory_seq_pos_max(mem, 0) == p[0] - 1;
        run();
        const bool same = back && !std::memcmp(before.data(), llama_get_logits_ith(ctx, -1), before.size() * 4);
        printf("position %d taken back through the llama API and run again: %s\n", p[0], same ? "bit for bit the same" : "DIFFERENT");
        if (!same) exit(9);
    } else run();
    put(tokens ? DECODE_TOKENS : DECODE_EMBEDDINGS);
    put(n);
    if (tokens) put(tokens->data(), (size_t) n * 4);
    else put(embeddings->data(), (size_t) n * width * 4);
    put(pos.data(), pos.size() * 4);
    for (int i = 0; i < n; ++i) put(llama_get_logits_ith(ctx, i), (size_t) vocab * 4);
    for (int i = 0; i < n; ++i) put(llama_get_embeddings_ith(ctx, i), (size_t) width * 4);
}
static std::vector<int32_t> line(int from, int n) {
    std::vector<int32_t> p;
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < n; ++i) p.push_back(from + i);
    return p;
}

static bool trace(ggml_tensor* t, bool ask, void*) {
    static const char* const names[] = {"l_out-", "attn_residual-", "linear_attn_out-", "attn_output-", "ffn_moe_out-", "ffn_shexp_gated-", "result_norm"};
    bool ours = false;
    for (const char* n : names) ours |= !std::strncmp(t->name, n, std::strlen(n));
    if (ask || !ours) return ours;
    char name[32] = {};
    std::strncpy(name, t->name, 31);
    put(name, 32);
    put((int32_t) (ggml_nelements(t) / width));
    put(t->data, (size_t) ggml_nelements(t) * 4);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) return fprintf(stderr, "ref_minicpmo55 model.gguf words.bin out.bin [long tokens | trace | twice]\n"), 2;
    const bool traced = argc > 4 && !std::strcmp(argv[4], "trace");
    twice = argc > 4 && !std::strcmp(argv[4], "twice");
    const int length = argc > 4 ? atoi(argv[4]) : 0;
    llama_log_set([](ggml_log_level l, const char* t, void*) { if (l >= GGML_LOG_LEVEL_WARN) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    const llama_vocab* v = llama_model_get_vocab(model);
    vocab = llama_vocab_n_tokens(v);
    width = llama_model_n_embd(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 11;
    cp.embeddings = true;
    if (traced) cp.cb_eval = trace;
    ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    const std::string text =
        "The lighthouse keeper wrote one careful line every evening before the lamp was lit. In the first winter he recorded the wind, the height of the water and the names of the ships that passed. "
        "Later he began to add small things: a gull that refused to leave the railing, the smell of rope, a letter that arrived three weeks late. When his daughter found the books many years afterwards, "
        "she noticed that the weather slowly disappeared from the pages and that people took its place. She asked the harbour master why. He laughed and said that anyone who watches the sea for long enough "
        "learns that it repeats itself, while visitors never do. So she copied the entries by hand, in order, and sent them to every family whose name she could still find in the village register. "
        "def mean(values):\n    total = 0.0\n    for value in values:\n        total += value\n    return total / max(1, len(values))\n\n"
        "The capital of France is Paris, the capital of Japan is Tokyo, and the capital of Canada is Ottawa. Water boils at 100 degrees Celsius at sea level, and 7 times 8 equals 56.";
    std::vector<int32_t> t(text.size() + 8);
    const int count = llama_tokenize(v, text.c_str(), (int) text.size(), t.data(), (int) t.size(), true, true);
    if (count < 60) return 6;
    t.resize(count);
    out = fopen(argv[3], "wb");
    FILE* words = fopen(argv[2], "rb");
    if (!out || !words) return 7;
    std::vector<float> seen(16 * (size_t) width);
    if (fread(seen.data(), 4, seen.size(), words) != seen.size()) return 7;
    fclose(words);
    put(vocab);
    put(width);
    llama_memory_t mem = llama_get_memory(ctx);
    if (traced) {
        put(t.data(), 13 * 4);
        llama_batch b = llama_batch_init(13, 0, 1);
        b.n_tokens = 13;
        for (int i = 0; i < 13; ++i) b.token[i] = t[i], b.pos[i] = i, b.n_seq_id[i] = 1, b.seq_id[i][0] = 0, b.logits[i] = 1;
        if (llama_decode(ctx, b)) return 5;
    } else if (length) {
        const int n = length < count ? length : count;
        put(WHOLE);
        put(n);
        put(t.data(), (size_t) n * 4);
        std::vector<int32_t> best(n);
        std::vector<float> cost(n, 0.f);
        for (int at = 0; at < n; at += 256) {
            const int m = n - at < 256 ? n - at : 256;
            std::vector<int32_t> part(t.begin() + at, t.begin() + at + m);
            llama_batch b = llama_batch_init(m, 0, 1);
            b.n_tokens = m;
            for (int i = 0; i < m; ++i) b.token[i] = part[i], b.pos[i] = at + i, b.n_seq_id[i] = 1, b.seq_id[i][0] = 0, b.logits[i] = 1;
            if (llama_decode(ctx, b)) return 5;
            for (int i = 0; i < m; ++i) {
                const float* l = llama_get_logits_ith(ctx, i);
                int top = 0;
                for (int c = 1; c < vocab; ++c) top = l[c] > l[top] ? c : top;
                double sum = 0;
                for (int c = 0; c < vocab; ++c) sum += std::exp((double) l[c] - l[top]);
                best[at + i] = top;
                if (at + i + 1 < n) cost[at + i] = (float) (std::log(sum) + l[top] - l[t[at + i + 1]]);
            }
        }
        put(best.data(), (size_t) n * 4);
        put(cost.data(), (size_t) n * 4);
    } else {
        const auto cut = [&](int a, int n) { return std::vector<int32_t>(t.begin() + a, t.begin() + a + n); };
        std::vector<int32_t> a = cut(0, 13), b = cut(13, 3), c;
        decode(&a, nullptr, line(0, 13));
        std::vector<int32_t> grid;
        for (int ax = 0; ax < 3; ++ax)
            for (int i = 0; i < 16; ++i) grid.push_back(13 + (ax == 1 ? i / 4 : ax == 2 ? i % 4 : 0));
        decode(nullptr, &seen, grid);
        decode(&b, nullptr, line(17, 3));
        c = cut(16, 1);
        decode(&c, nullptr, line(20, 1));
        put(REMOVE), put(5), put(9);
        if (!llama_memory_seq_rm(mem, 0, 5, 9)) return 8;
        c = cut(17, 1);
        decode(&c, nullptr, line(21, 1));
        put(SHIFT), put(9), put(22), put(-4);
        llama_memory_seq_add(mem, 0, 9, 22, -4);
        c = cut(18, 1);
        decode(&c, nullptr, line(18, 1));
        std::vector<int32_t> d = cut(19, 5);
        decode(&d, nullptr, line(19, 5));
    }
    put(END);
    fclose(out);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
