#include "../forge_paths.hpp"
#include "hip_mistral5_drafter.cu"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <io.h>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using namespace forge;
using namespace forge::mistral5_drafter;

namespace {

static_assert(std::is_same_v<decltype(&forge_drafter_create), ForgeDrafterCreateFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_destroy), ForgeDrafterDestroyFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_reset), ForgeDrafterResetFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_rewind), ForgeDrafterRewindFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_bind_runtime), ForgeDrafterBindRuntimeFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_ctx_put), ForgeDrafterCtxPutFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_ctx_put_peer), ForgeDrafterCtxPutPeerFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_draft), ForgeDrafterDraftFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_submit), ForgeDrafterSubmitFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_collect), ForgeDrafterCollectFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_pair), ForgeDrafterPairFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_head_add), ForgeDrafterHeadAddFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_info), ForgeDrafterInfoFn>);
static_assert(std::is_same_v<decltype(&forge_drafter_stats), ForgeDrafterStatsFn>);

int g_bad = 0;

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t u() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 16);
    }
    float f() { return static_cast<float>(u() & 0xFFFFFFu) / 16777216.f; }
    float n() {
        const double a = f() + 1e-9, b = f();
        return static_cast<float>(std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b));
    }
};

Rng g_rng;

void check_ok(const char* name, bool ok, const std::string& info = "") {
    if (!ok) ++g_bad;
    std::printf("%s %-56s %s\n", ok ? "ok  " : "FAIL", name, info.c_str());
    std::fflush(stdout);
}

void check_err(const char* name, double got_err, double limit, const std::string& info = "") {
    const bool ok = std::isfinite(got_err) && got_err <= limit;
    if (!ok) ++g_bad;
    std::printf("%s %-56s err=%.4g (limit %.4g) %s\n", ok ? "ok  " : "FAIL", name, got_err, limit, info.c_str());
    std::fflush(stdout);
}

float bf16_to_f32_host(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float fp16_to_f32_host(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint16_t f32_to_fp16_host(float v) {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -2.0;
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double rel_rmse(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size() || got.empty()) return 1e30;
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 1e30;
        const double d = double(got[i]) - double(ref[i]);
        se += d * d;
        sr += double(ref[i]) * double(ref[i]);
    }
    return sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
}

double max_rel(const std::vector<float>& got, const std::vector<double>& ref) {
    double top = 0.0, worst = 0.0;
    for (double w : ref) top = std::max(top, std::fabs(w));
    top = std::max(top, 1e-12);
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        worst = std::max(worst, std::fabs(double(got[i]) - ref[i]) / top);
    }
    return worst;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

void read_file_range(int fd, uint64_t off, void* dst, size_t nbytes) {
    if (_lseeki64(fd, static_cast<int64_t>(off), SEEK_SET) < 0) throw std::runtime_error("seek failed");
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const unsigned want = static_cast<unsigned>(std::min<size_t>(32u << 20, nbytes - done));
        const int got = _read(fd, out + done, want);
        if (got <= 0) throw std::runtime_error("short read");
        done += static_cast<size_t>(got);
    }
}

struct StEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0;
    uint64_t end = 0;
};

struct StFile {
    int fd = -1;
    uint64_t data_base = 0;
    std::map<std::string, StEntry> entries;

    void open(const std::string& path) {
        if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0)) {
            throw std::runtime_error("cannot open safetensors: " + path);
        }
        uint64_t hl = 0;
        read_file_range(fd, 0, &hl, 8);
        data_base = 8 + hl;
        std::string hdr(static_cast<size_t>(hl), '\0');
        read_file_range(fd, 8, hdr.data(), static_cast<size_t>(hl));
        size_t pos = 0;
        while ((pos = hdr.find('"', pos)) != std::string::npos) {
            const size_t ke = hdr.find('"', pos + 1);
            if (ke == std::string::npos) break;
            const std::string key = hdr.substr(pos + 1, ke - pos - 1);
            const size_t ob = hdr.find('{', ke + 1);
            if (ob == std::string::npos) break;
            int depth = 0;
            size_t oe = std::string::npos;
            for (size_t i = ob; i < hdr.size(); ++i) {
                if (hdr[i] == '{') ++depth;
                else if (hdr[i] == '}' && --depth == 0) {
                    oe = i;
                    break;
                }
            }
            if (oe == std::string::npos) break;
            if (key != "__metadata__") {
                const std::string sub = hdr.substr(ob, oe - ob + 1);
                StEntry e;
                size_t dp = sub.find("\"dtype\"");
                if (dp != std::string::npos) {
                    const size_t q1 = sub.find('"', sub.find(':', dp) + 1);
                    const size_t q2 = sub.find('"', q1 + 1);
                    e.dtype = sub.substr(q1 + 1, q2 - q1 - 1);
                }
                auto parse_arr = [&](const char* k) {
                    std::vector<int64_t> out;
                    const size_t kp = sub.find(std::string("\"") + k + "\"");
                    if (kp == std::string::npos) return out;
                    const size_t lb = sub.find('[', kp);
                    const size_t rb = sub.find(']', lb + 1);
                    std::string body = sub.substr(lb + 1, rb - lb - 1);
                    for (char& c : body) if (c == ',') c = ' ';
                    std::istringstream is(body);
                    int64_t v = 0;
                    while (is >> v) out.push_back(v);
                    return out;
                };
                e.shape = parse_arr("shape");
                const auto offs = parse_arr("data_offsets");
                if (offs.size() == 2) {
                    e.off = static_cast<uint64_t>(offs[0]);
                    e.end = static_cast<uint64_t>(offs[1]);
                }
                entries[key] = e;
            }
            pos = oe + 1;
        }
    }

    ~StFile() {
        if (fd >= 0) _close(fd);
    }

    std::vector<uint8_t> read_raw(const std::string& name) const {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("missing st tensor: " + name);
        std::vector<uint8_t> buf(static_cast<size_t>(it->second.end - it->second.off));
        read_file_range(fd, data_base + it->second.off, buf.data(), buf.size());
        return buf;
    }

    std::vector<float> read_bf16_as_f32(const std::string& name) const {
        const auto raw = read_raw(name);
        const size_t n = raw.size() / 2;
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw.data() + i * 2, 2);
            out[i] = bf16_to_f32_host(h);
        }
        return out;
    }
};

struct DfEntry {
    std::string dtype;
    int64_t rows = 0;
    int64_t cols = 0;
    uint64_t off = 0;
    uint64_t bytes = 0;
};

struct DfReader {
    int fd = -1;
    uint64_t data_base = 0;
    std::map<std::string, std::string> cfg;
    std::map<std::string, DfEntry> entries;

    void open(const std::string& path) {
        if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0)) {
            throw std::runtime_error("cannot open df2n: " + path);
        }
        uint8_t hdr[12] = {};
        read_file_range(fd, 0, hdr, 12);
        if (std::memcmp(hdr, "DF2N", 4) != 0) throw std::runtime_error("bad DF2N magic");
        uint32_t ver = 0, idx_len = 0;
        std::memcpy(&ver, hdr + 4, 4);
        std::memcpy(&idx_len, hdr + 8, 4);
        if (ver != 1u) throw std::runtime_error("bad DF2N version");
        data_base = 12ull + idx_len;
        std::string idx(idx_len, '\0');
        read_file_range(fd, 12, idx.data(), idx_len);
        std::istringstream iss(idx);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "end") break;
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "cfg") {
                std::string k, v;
                ls >> k >> v;
                cfg[k] = v;
            } else if (tag == "t") {
                std::string nm;
                DfEntry e;
                ls >> nm >> e.dtype >> e.rows >> e.cols >> e.off >> e.bytes;
                entries[nm] = e;
            }
        }
    }

    ~DfReader() {
        if (fd >= 0) _close(fd);
    }

    std::vector<uint8_t> read_raw(const std::string& name) const {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("missing df2n tensor: " + name);
        std::vector<uint8_t> buf(static_cast<size_t>(it->second.bytes));
        read_file_range(fd, data_base + it->second.off, buf.data(), buf.size());
        return buf;
    }

    std::vector<float> read_dequant(const std::string& name) const {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("missing df2n tensor: " + name);
        const DfEntry& e = it->second;
        const auto raw = read_raw(name);
        const size_t n = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
        std::vector<float> out(n);
        if (e.dtype == "f32") {
            std::memcpy(out.data(), raw.data(), n * 4);
        } else if (e.dtype == "bf16") {
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, raw.data() + i * 2, 2);
                out[i] = bf16_to_f32_host(h);
            }
        } else if (e.dtype == "q4_0") {
            const size_t nblk = n / 32;
            for (size_t b = 0; b < nblk; ++b) {
                const uint8_t* p = raw.data() + b * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, p, 2);
                const float d = fp16_to_f32_host(dh);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t by = p[2 + j];
                    out[b * 32 + j] = static_cast<float>(int(by & 0x0Fu) - 8) * d;
                    out[b * 32 + j + 16] = static_cast<float>(int((by >> 4) & 0x0Fu) - 8) * d;
                }
            }
        } else {
            throw std::runtime_error("unsupported dtype: " + e.dtype);
        }
        return out;
    }
};

void ref_rmsnorm(const float* x, const float* w, float* out, int rows, int cols, float eps) {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        const float* xr = x + size_t(r) * cols;
        for (int c = 0; c < cols; ++c) ss += double(xr[c]) * double(xr[c]);
        const double inv = 1.0 / std::sqrt(ss / double(cols) + double(eps));
        float* or_ = out + size_t(r) * cols;
        for (int c = 0; c < cols; ++c) or_[c] = static_cast<float>(double(xr[c]) * inv * double(w[c]));
    }
}

void ref_linear(const float* x, const float* w, float* y, int nt, int rows, int cols, int ystride = 0, int yoff = 0) {
    const int ys = ystride > 0 ? ystride : rows;
    for (int t = 0; t < nt; ++t) {
        const float* xt = x + size_t(t) * cols;
        float* yt = y + size_t(t) * ys + yoff;
        for (int r = 0; r < rows; ++r) {
            const float* wr = w + size_t(r) * cols;
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc = std::fmaf(wr[c], xt[c], acc);
            yt[r] = acc;
        }
    }
}

void ref_conv4(const float* x, const float* dyn, const float* base, const float* resid, float* out, int phase, int nt) {
    for (int b = 0; b < nt; ++b) {
        for (int c = 0; c < H; ++c) {
            const int g = c / CONV_G;
            float acc = resid ? resid[size_t(b) * H + c] : 0.0f;
            for (int t = 0; t < CONV_K; ++t) {
                if (b >= t) {
                    const float kw = base[(size_t(phase) * CONV_K + t) * H + c] +
                                     dyn[size_t(b) * KPR + (size_t(phase) * CONV_K + t) * NG + g];
                    acc = std::fmaf(kw, x[size_t(b - t) * H + c], acc);
                }
            }
            out[size_t(b) * H + c] = acc;
        }
    }
}

void ref_fill_rope(int pos, float* cs) {
    for (int i = 0; i < 64; ++i) {
        const double inv = std::pow(double(ROPE_THETA_DEF), -double(2 * i) / double(HD));
        const double a = double(pos) * inv;
        cs[i] = static_cast<float>(std::cos(a));
        cs[64 + i] = static_cast<float>(std::sin(a));
    }
}

void ref_qknorm_rope(const float* in, const float* w, const float* rope, float* out, int nt, int nheads, int apply_rope) {
    for (int b = 0; b < nt; ++b) {
        const float* cs = rope + size_t(b) * HD;
        for (int h = 0; h < nheads; ++h) {
            const float* src = in + (size_t(b) * nheads + h) * HD;
            float tmp[HD];
            double ss = 0.0;
            for (int d = 0; d < HD; ++d) ss += double(src[d]) * double(src[d]);
            const double inv = 1.0 / std::sqrt(ss / double(HD) + double(EPS));
            for (int d = 0; d < HD; ++d) tmp[d] = static_cast<float>(double(src[d]) * inv * double(w[d]));
            float* dst = out + (size_t(b) * nheads + h) * HD;
            if (apply_rope) {
                for (int d = 0; d < HD; ++d) {
                    const float pr = d < 64 ? -tmp[d + 64] : tmp[d - 64];
                    dst[d] = std::fmaf(tmp[d], cs[d & 63], pr * cs[64 + (d & 63)]);
                }
            } else {
                std::memcpy(dst, tmp, sizeof(tmp));
            }
        }
    }
}

void ref_attn(const float* Q, const float* Kctx, const float* Vctx, const float* Kblk, const float* Vblk,
              float* out, int ctx_len, int nt, int window, int is_full) {
    const int gqa = NH / NKV;
    for (int b = 0; b < nt; ++b) {
        const int j0 = is_full ? 0 : std::max(0, ctx_len + b - window + 1);
        for (int qh = 0; qh < NH; ++qh) {
            const int kvh = qh / gqa;
            const float* q = Q + (size_t(b) * NH + qh) * HD;
            const int n_ctx = ctx_len - j0;
            std::vector<double> scores(static_cast<size_t>(n_ctx + nt));
            double mx = -1e300;
            for (int j = j0; j < ctx_len; ++j) {
                const float* k = Kctx + (size_t(kvh) * ctx_len + j) * HD;
                double d = 0.0;
                for (int c = 0; c < HD; ++c) d += double(q[c]) * double(k[c]);
                scores[static_cast<size_t>(j - j0)] = d * double(kAttnScale);
                mx = std::max(mx, scores[static_cast<size_t>(j - j0)]);
            }
            for (int bk = 0; bk < nt; ++bk) {
                const float* k = Kblk + (size_t(bk) * NKV + kvh) * HD;
                double d = 0.0;
                for (int c = 0; c < HD; ++c) d += double(q[c]) * double(k[c]);
                scores[static_cast<size_t>(n_ctx + bk)] = d * double(kAttnScale);
                mx = std::max(mx, scores[static_cast<size_t>(n_ctx + bk)]);
            }
            double den = 0.0;
            for (double& s : scores) {
                s = std::exp(s - mx);
                den += s;
            }
            float* o = out + (size_t(b) * NH + qh) * HD;
            for (int c = 0; c < HD; ++c) {
                double acc = 0.0;
                for (int j = j0; j < ctx_len; ++j) {
                    acc += scores[static_cast<size_t>(j - j0)] * double(Vctx[(size_t(kvh) * ctx_len + j) * HD + c]);
                }
                for (int bk = 0; bk < nt; ++bk) {
                    acc += scores[static_cast<size_t>(n_ctx + bk)] * double(Vblk[(size_t(bk) * NKV + kvh) * HD + c]);
                }
                o[c] = static_cast<float>(acc / den);
            }
        }
    }
}

void read_embed_row(const std::string& path, int tok, float* out) {
    int fd = -1;
    if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_RANDOM, _SH_DENYNO, 0)) {
        throw std::runtime_error("cannot open embed.bin: " + path);
    }
    uint16_t raw[H];
    read_file_range(fd, uint64_t(tok) * H * 2ull, raw, H * 2u);
    _close(fd);
    for (int i = 0; i < H; ++i) out[i] = bf16_to_f32_host(raw[i]);
}

void run_full_5layer_ref(const std::vector<float>& taps, const std::vector<float>& h0,
                         const std::vector<int>& ctx_pos, int anchor_pos, int ctx_len,
                         const std::function<std::vector<float>(const std::string&)>& get_w,
                         std::vector<float>& out_ctx_hn,
                         std::vector<float>& out_layer_h,
                         std::vector<float>& out_hn,
                         std::vector<float>& out_hp) {
    const auto fc_w = get_w("fc.weight");
    const auto hidden_norm = get_w("hidden_norm.weight");
    std::vector<float> ctx_h(size_t(ctx_len) * H), ctx_hn(size_t(ctx_len) * H);
    ref_linear(taps.data(), fc_w.data(), ctx_h.data(), ctx_len, H, FEAT);
    ref_rmsnorm(ctx_h.data(), hidden_norm.data(), ctx_hn.data(), ctx_len, H, EPS);
    out_ctx_hn = ctx_hn;

    std::vector<float> rope_ctx(size_t(ctx_len) * HD);
    for (int b = 0; b < ctx_len; ++b) ref_fill_rope(ctx_pos[static_cast<size_t>(b)], rope_ctx.data() + size_t(b) * HD);
    std::vector<float> rope_blk(size_t(BLK) * HD);
    for (int b = 0; b < BLK; ++b) ref_fill_rope(anchor_pos + b, rope_blk.data() + size_t(b) * HD);

    std::vector<float> h = h0;
    std::vector<float> xn(size_t(BLK) * H), xc(size_t(BLK) * H), dyn(size_t(BLK) * KPR);
    std::vector<float> q_raw(size_t(BLK) * NQ), k_raw(size_t(BLK) * NKV_DIM), v_blk(size_t(BLK) * NKV_DIM);
    std::vector<float> q_n(size_t(BLK) * NQ), k_blk(size_t(BLK) * NKV_DIM), ao(size_t(BLK) * NQ), po(size_t(BLK) * H);
    std::vector<float> gate(size_t(BLK) * FF), up(size_t(BLK) * FF), act(size_t(BLK) * FF);
    std::vector<float> ck_raw(size_t(ctx_len) * NKV_DIM), cv_raw(size_t(ctx_len) * NKV_DIM), ck_n(size_t(ctx_len) * NKV_DIM);
    std::vector<float> ck_hm(size_t(NKV) * ctx_len * HD), cv_hm(size_t(NKV) * ctx_len * HD);
    out_layer_h.resize(size_t(NL) * BLK * H);

    for (int l = 0; l < NL; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const int is_full = (l == FULL_LAYER_IDX) ? 1 : 0;
        const int apply_rope = (l == FULL_LAYER_IDX) ? 0 : 1;
        const auto in_norm = get_w(p + "input_layernorm.weight");
        const auto post_norm = get_w(p + "post_attention_layernorm.weight");
        const auto q_norm = get_w(p + "self_attn.q_norm.weight");
        const auto k_norm = get_w(p + "self_attn.k_norm.weight");
        const auto q_w = get_w(p + "self_attn.q_proj.weight");
        const auto k_w = get_w(p + "self_attn.k_proj.weight");
        const auto v_w = get_w(p + "self_attn.v_proj.weight");
        const auto o_w = get_w(p + "self_attn.o_proj.weight");
        const auto a_kp = get_w(p + "attention_conv.kernel_projection.weight");
        const auto a_bk = get_w(p + "attention_conv.base_kernel");
        const auto m_kp = get_w(p + "mlp_conv.kernel_projection.weight");
        const auto m_bk = get_w(p + "mlp_conv.base_kernel");
        const auto g_w = get_w(p + "mlp.gate_proj.weight");
        const auto u_w = get_w(p + "mlp.up_proj.weight");
        const auto d_w = get_w(p + "mlp.down_proj.weight");

        ref_linear(ctx_hn.data(), k_w.data(), ck_raw.data(), ctx_len, NKV_DIM, H);
        ref_linear(ctx_hn.data(), v_w.data(), cv_raw.data(), ctx_len, NKV_DIM, H);
        ref_qknorm_rope(ck_raw.data(), k_norm.data(), rope_ctx.data(), ck_n.data(), ctx_len, NKV, apply_rope);
        for (int b = 0; b < ctx_len; ++b) {
            for (int kv = 0; kv < NKV; ++kv) {
                std::memcpy(ck_hm.data() + (size_t(kv) * ctx_len + b) * HD, ck_n.data() + (size_t(b) * NKV + kv) * HD, HD * 4);
                std::memcpy(cv_hm.data() + (size_t(kv) * ctx_len + b) * HD, cv_raw.data() + (size_t(b) * NKV + kv) * HD, HD * 4);
            }
        }

        ref_rmsnorm(h.data(), in_norm.data(), xn.data(), BLK, H, EPS);
        ref_linear(xn.data(), a_kp.data(), dyn.data(), BLK, KPR, H);
        ref_conv4(xn.data(), dyn.data(), a_bk.data(), nullptr, xc.data(), 0, BLK);
        ref_linear(xc.data(), q_w.data(), q_raw.data(), BLK, NQ, H);
        ref_linear(xc.data(), k_w.data(), k_raw.data(), BLK, NKV_DIM, H);
        ref_linear(xc.data(), v_w.data(), v_blk.data(), BLK, NKV_DIM, H);
        ref_qknorm_rope(q_raw.data(), q_norm.data(), rope_blk.data(), q_n.data(), BLK, NH, apply_rope);
        ref_qknorm_rope(k_raw.data(), k_norm.data(), rope_blk.data(), k_blk.data(), BLK, NKV, apply_rope);
        ref_attn(q_n.data(), ck_hm.data(), cv_hm.data(), k_blk.data(), v_blk.data(), ao.data(), ctx_len, BLK, WIN, is_full);
        ref_linear(ao.data(), o_w.data(), po.data(), BLK, H, NQ);
        ref_conv4(po.data(), dyn.data(), a_bk.data(), h.data(), h.data(), 1, BLK);

        ref_rmsnorm(h.data(), post_norm.data(), xn.data(), BLK, H, EPS);
        ref_linear(xn.data(), m_kp.data(), dyn.data(), BLK, KPR, H);
        ref_conv4(xn.data(), dyn.data(), m_bk.data(), nullptr, xc.data(), 0, BLK);
        ref_linear(xc.data(), g_w.data(), gate.data(), BLK, FF, H);
        ref_linear(xc.data(), u_w.data(), up.data(), BLK, FF, H);
        for (size_t i = 0; i < act.size(); ++i) {
            const float g = gate[i];
            const float s = g / (1.0f + std::exp(-g));
            act[i] = s * up[i];
        }
        ref_linear(act.data(), d_w.data(), po.data(), BLK, H, FF);
        ref_conv4(po.data(), dyn.data(), m_bk.data(), h.data(), h.data(), 1, BLK);
        std::memcpy(out_layer_h.data() + size_t(l) * BLK * H, h.data(), size_t(BLK) * H * 4);
    }

    const auto fnorm = get_w("norm.weight");
    const auto hproj_w = get_w("candidate_selector.hidden_projection.weight");
    out_hn.resize(size_t(BLK) * H);
    out_hp.resize(size_t(BLK) * SEL);
    ref_rmsnorm(h.data(), fnorm.data(), out_hn.data(), BLK, H, EPS);
    ref_linear(out_hn.data(), hproj_w.data(), out_hp.data(), BLK, SEL, H);
}

void test_dll_exports(const std::string& dll_path) {
    std::vector<DLL_DIRECTORY_COOKIE> cookies;
    for (const auto& dir : forge::hip_dirs()) {
        if (std::filesystem::exists(dir)) {
            if (DLL_DIRECTORY_COOKIE c = AddDllDirectory(dir.c_str())) cookies.push_back(c);
        }
    }
    const std::wstring wpath(dll_path.begin(), dll_path.end());
    HMODULE mod = LoadLibraryExW(wpath.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    check_ok("LoadLibraryExW forge_hip_mistral5_drafter.dll", mod != nullptr, mod ? dll_path : ("err=" + std::to_string(GetLastError())));
    if (!mod) {
        for (auto c : cookies) RemoveDllDirectory(c);
        return;
    }
    const char* syms[] = {
        "forge_drafter_create", "forge_drafter_destroy", "forge_drafter_reset", "forge_drafter_rewind",
        "forge_drafter_bind_runtime", "forge_drafter_ctx_put", "forge_drafter_ctx_put_peer", "forge_drafter_draft",
        "forge_drafter_submit", "forge_drafter_collect", "forge_drafter_pair", "forge_drafter_head_add",
        "forge_drafter_info", "forge_drafter_stats",
    };
    int missing = 0;
    for (const char* s : syms) {
        if (!GetProcAddress(mod, s)) {
            ++missing;
            std::printf("  missing export: %s\n", s);
        }
    }
    check_ok("all 14 forge_drafter_* exports present", missing == 0, "missing=" + std::to_string(missing));

    auto fn_create = reinterpret_cast<ForgeDrafterCreateFn>(GetProcAddress(mod, "forge_drafter_create"));
    auto fn_destroy = reinterpret_cast<ForgeDrafterDestroyFn>(GetProcAddress(mod, "forge_drafter_destroy"));
    auto fn_info = reinterpret_cast<ForgeDrafterInfoFn>(GetProcAddress(mod, "forge_drafter_info"));
    auto fn_stats = reinterpret_cast<ForgeDrafterStatsFn>(GetProcAddress(mod, "forge_drafter_stats"));
    auto fn_reset = reinterpret_cast<ForgeDrafterResetFn>(GetProcAddress(mod, "forge_drafter_reset"));
    char err[256] = {};
    void* h = nullptr;
    ForgeHipDrafterConfig bad{};
    bad.drafter_dir = "Z:/nonexistent/x.df2n";
    bad.model_dir = "Z:/nonexistent";
    ForgeDrafterInfo info{};
    ForgeDrafterStats st{};
    const bool ok = fn_create(nullptr, &h, err, sizeof(err)) != 0 &&
                    fn_create(&bad, &h, err, sizeof(err)) != 0 && h == nullptr && err[0] != '\0' &&
                    fn_reset(nullptr, err, sizeof(err)) != 0 &&
                    fn_info(nullptr, &info) != 0 && fn_stats(nullptr, &st) != 0;
    fn_destroy(nullptr);
    check_ok("forge_drafter_* null-arg & missing-pack fail closed", ok, err);
    FreeLibrary(mod);
    for (auto c : cookies) RemoveDllDirectory(c);
}

void test_lanes_kernels(const DfReader& df) {
    {
        const auto raw = df.read_raw("layers.0.self_attn.k_proj.weight");
        constexpr int R = 64, C = H, NT = 4;
        const size_t nblk = size_t(R) * (C / 32);
        std::vector<uint4> qbuf(nblk);
        std::vector<unsigned short> dbuf(nblk);
        for (size_t i = 0; i < nblk; ++i) {
            std::memcpy(&dbuf[i], raw.data() + i * 18, 2);
            std::memcpy(&qbuf[i], raw.data() + i * 18 + 2, 16);
        }
        std::vector<float> X(size_t(NT) * C), Y(size_t(NT) * R, 0.0f);
        std::vector<double> ref(size_t(NT) * R, 0.0);
        for (float& v : X) v = g_rng.n() * 0.2f;
        lanes::run(R / 4, 128, [&] { k_q4_gemm_df2n<4>(qbuf.data(), dbuf.data(), X.data(), Y.data(), R, C, NT, C, R, 0); }, 601);
        for (int t = 0; t < NT; ++t) {
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int blk = 0; blk < C / 32; ++blk) {
                    const float d = fp16_to_f32_host(dbuf[size_t(r) * (C / 32) + blk]);
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(&qbuf[size_t(r) * (C / 32) + blk]);
                    double bacc = 0.0;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t by = p[j];
                        bacc += double(int(by & 0x0Fu) - 8) * X[size_t(t) * C + blk * 32 + j];
                        bacc += double(int((by >> 4) & 0x0Fu) - 8) * X[size_t(t) * C + blk * 32 + j + 16];
                    }
                    acc += bacc * double(d);
                }
                ref[size_t(t) * R + r] = acc;
            }
        }
        check_err("k_q4_gemm_df2n<4> real layers.0.k_proj vs fp64", max_rel(Y, ref), 2e-6);

        constexpr int NT16 = BLK;
        std::vector<float> X16(size_t(NT16) * C), Y16(size_t(NT16) * R, 0.0f);
        std::vector<double> ref16(size_t(NT16) * R, 0.0);
        for (float& v : X16) v = g_rng.n() * 0.2f;
        lanes::run(R / 4, 128, [&] { k_q4_gemm_df2n<BLK>(qbuf.data(), dbuf.data(), X16.data(), Y16.data(), R, C, NT16, C, R, 0); }, 614);
        for (int t = 0; t < NT16; ++t) {
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int blk = 0; blk < C / 32; ++blk) {
                    const float d = fp16_to_f32_host(dbuf[size_t(r) * (C / 32) + blk]);
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(&qbuf[size_t(r) * (C / 32) + blk]);
                    double bacc = 0.0;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t by = p[j];
                        bacc += double(int(by & 0x0Fu) - 8) * X16[size_t(t) * C + blk * 32 + j];
                        bacc += double(int((by >> 4) & 0x0Fu) - 8) * X16[size_t(t) * C + blk * 32 + j + 16];
                    }
                    acc += bacc * double(d);
                }
                ref16[size_t(t) * R + r] = acc;
            }
        }
        check_err("k_q4_gemm_df2n<16> real layers.0.k_proj vs fp64", max_rel(Y16, ref16), 2e-6);
    }

    {
        const auto raw = df.read_raw("layers.0.attention_conv.kernel_projection.weight");
        constexpr int R = 64, C = H, NT = 4;
        std::vector<u32> W(size_t(R) * (C / 2));
        std::memcpy(W.data(), raw.data(), W.size() * 4);
        std::vector<float> X(size_t(NT) * C), Y(size_t(NT) * R, 0.0f);
        std::vector<double> ref(size_t(NT) * R, 0.0);
        for (float& v : X) v = g_rng.n() * 0.3f;
        lanes::run(R / 4, 128, [&] { k_bf16_gemm_df2n<4>(W.data(), X.data(), Y.data(), R, C, NT, C, R, 0); }, 602);
        for (int t = 0; t < NT; ++t) {
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int c = 0; c < C; ++c) {
                    uint16_t h = 0;
                    std::memcpy(&h, raw.data() + (size_t(r) * C + c) * 2, 2);
                    acc += double(bf16_to_f32_host(h)) * X[size_t(t) * C + c];
                }
                ref[size_t(t) * R + r] = acc;
            }
        }
        check_err("k_bf16_gemm_df2n<4> real attn kernel_proj vs fp64", max_rel(Y, ref), 2e-6);

        std::vector<float> X16(size_t(BLK) * C), Y16(size_t(BLK) * R, 0.0f);
        std::vector<double> ref16(size_t(BLK) * R, 0.0);
        for (float& v : X16) v = g_rng.n() * 0.3f;
        lanes::run(R / 4, 128, [&] { k_bf16_gemm_df2n<BLK>(W.data(), X16.data(), Y16.data(), R, C, BLK, C, R, 0); }, 615);
        for (int t = 0; t < BLK; ++t) {
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int c = 0; c < C; ++c) {
                    uint16_t h = 0;
                    std::memcpy(&h, raw.data() + (size_t(r) * C + c) * 2, 2);
                    acc += double(bf16_to_f32_host(h)) * X16[size_t(t) * C + c];
                }
                ref16[size_t(t) * R + r] = acc;
            }
        }
        check_err("k_bf16_gemm_df2n<16> real attn kernel_proj vs fp64", max_rel(Y16, ref16), 2e-6);
    }

    {
        const auto base = df.read_dequant("layers.0.attention_conv.base_kernel");
        std::vector<float> x(size_t(BLK) * H), dyn(size_t(BLK) * KPR), resid(size_t(BLK) * H), out(size_t(BLK) * H), ref_f(size_t(BLK) * H);
        for (float& v : x) v = g_rng.n() * 0.3f;
        for (float& v : dyn) v = g_rng.n() * 0.05f;
        for (float& v : resid) v = g_rng.n() * 0.5f;
        lanes::run(BLK, 256, [&] { k_conv4_df2n(x.data(), dyn.data(), base.data(), nullptr, out.data(), 0, 0, BLK); }, 603);
        ref_conv4(x.data(), dyn.data(), base.data(), nullptr, ref_f.data(), 0, BLK);
        std::vector<double> ref0(ref_f.begin(), ref_f.end());
        check_err("k_conv4_df2n phase=0 (kernel=4,group=16) vs fp64", max_rel(out, ref0), 1e-6);

        out = resid;
        lanes::run(BLK, 256, [&] { k_conv4_df2n(x.data(), dyn.data(), base.data(), out.data(), out.data(), 1, 1, BLK); }, 604);
        ref_conv4(x.data(), dyn.data(), base.data(), resid.data(), ref_f.data(), 1, BLK);
        std::vector<double> ref1(ref_f.begin(), ref_f.end());
        check_err("k_conv4_df2n phase=1 inplace resid vs fp64", max_rel(out, ref1), 1e-6);
    }

    {
        const auto nw = df.read_dequant("layers.0.self_attn.q_norm.weight");
        const auto nwk = df.read_dequant("layers.0.self_attn.k_norm.weight");
        std::vector<float> qkv(size_t(4) * QKV), rope(size_t(4) * HD);
        for (float& v : qkv) v = g_rng.n() * 0.4f;
        for (int b = 0; b < 4; ++b) ref_fill_rope(10 + b, rope.data() + size_t(b) * HD);
        std::vector<float> Q(size_t(4) * NQ), K(size_t(4) * NKV_DIM), V(size_t(4) * NKV_DIM);
        std::vector<float> Qr(size_t(4) * NQ), Kr(size_t(4) * NKV_DIM);
        lanes::run(4 * (NH + NKV), 128, [&] { k_qknorm_rope_df2n(qkv.data(), nw.data(), nwk.data(), rope.data(), Q.data(), K.data(), V.data(), 1, 4, EPS); }, 605);
        std::vector<float> qin(size_t(4) * NQ), kin(size_t(4) * NKV_DIM);
        for (int b = 0; b < 4; ++b) {
            std::memcpy(qin.data() + size_t(b) * NQ, qkv.data() + size_t(b) * QKV, NQ * 4);
            std::memcpy(kin.data() + size_t(b) * NKV_DIM, qkv.data() + size_t(b) * QKV + NQ, NKV_DIM * 4);
        }
        ref_qknorm_rope(qin.data(), nw.data(), rope.data(), Qr.data(), 4, NH, 1);
        ref_qknorm_rope(kin.data(), nwk.data(), rope.data(), Kr.data(), 4, NKV, 1);
        std::vector<double> qd(Qr.begin(), Qr.end()), kd(Kr.begin(), Kr.end());
        check_err("k_qknorm_rope_df2n apply_rope=1 (Q) vs fp64", max_rel(Q, qd), 2e-6);
        check_err("k_qknorm_rope_df2n apply_rope=1 (K) vs fp64", max_rel(K, kd), 2e-6);

        lanes::run(4 * (NH + NKV), 128, [&] { k_qknorm_rope_df2n(qkv.data(), nw.data(), nwk.data(), rope.data(), Q.data(), K.data(), V.data(), 0, 4, EPS); }, 606);
        ref_qknorm_rope(qin.data(), nw.data(), rope.data(), Qr.data(), 4, NH, 0);
        qd.assign(Qr.begin(), Qr.end());
        check_err("k_qknorm_rope_df2n apply_rope=0 (layer 4) vs fp64", max_rel(Q, qd), 2e-6);

        std::vector<float> vin(size_t(4) * NKV_DIM);
        for (int b = 0; b < 4; ++b) std::memcpy(vin.data() + size_t(b) * NKV_DIM, qkv.data() + size_t(b) * QKV + NQ + NKV_DIM, NKV_DIM * 4);
        std::vector<u32> Kc(size_t(NKV) * 8 * HD, 0), Vc(size_t(NKV) * 8 * HD, 0);
        lanes::run(4 * NKV, 128, [&] { k_ctxkv_df2n(kin.data(), vin.data(), nwk.data(), rope.data(), Kc.data(), Vc.data(), 8, 6, 4, 1, 0, EPS); }, 616);
        ref_qknorm_rope(kin.data(), nwk.data(), rope.data(), Kr.data(), 4, NKV, 1);
        std::vector<float> got_k(size_t(4) * NKV_DIM);
        for (int b = 0; b < 4; ++b) {
            const int slot = (6 + b) % 8;
            for (int kv = 0; kv < NKV; ++kv) {
                std::memcpy(got_k.data() + (size_t(b) * NKV + kv) * HD, reinterpret_cast<const float*>(Kc.data()) + (size_t(kv) * 8 + slot) * HD, HD * 4);
            }
        }
        kd.assign(Kr.begin(), Kr.end());
        check_err("k_ctxkv_df2n ring wrap rope=1 vs fp64", max_rel(got_k, kd), 2e-6);
    }

    {
        constexpr int CL = 16, RS = 12, NT = 4;
        std::vector<float> Q(size_t(NT) * NH * HD), Kb(size_t(NT) * NKV * HD), Vb(size_t(NT) * NKV * HD);
        std::vector<float> Kc_full(size_t(NKV) * CL * HD), Vc_full(size_t(NKV) * CL * HD);
        for (float& v : Q) v = g_rng.n() * 0.3f;
        for (float& v : Kb) v = g_rng.n() * 0.3f;
        for (float& v : Vb) v = g_rng.n() * 0.3f;
        for (float& v : Kc_full) v = g_rng.n() * 0.3f;
        for (float& v : Vc_full) v = g_rng.n() * 0.3f;

        std::vector<float> out_full(size_t(NT) * NH * HD), ref_full(size_t(NT) * NH * HD);
        lanes::run(NT * NH, 128, [&] {
            k_attn_df2n(Q.data(), reinterpret_cast<const u32*>(Kc_full.data()), reinterpret_cast<const u32*>(Vc_full.data()),
                        Kb.data(), Vb.data(), out_full.data(), CL, CL, 1, CL, 0, NT, 0);
        }, 607);
        ref_attn(Q.data(), Kc_full.data(), Vc_full.data(), Kb.data(), Vb.data(), ref_full.data(), CL, NT, CL, 1);
        std::vector<double> ref_d(ref_full.begin(), ref_full.end());
        check_err("k_attn_df2n full_attention (fp32) vs fp64", max_rel(out_full, ref_d), 3e-6);

        std::vector<u32> Kc16((Kc_full.size() + 1) / 2, 0), Vc16((Vc_full.size() + 1) / 2, 0);
        for (size_t i = 0; i < Kc_full.size(); ++i) {
            reinterpret_cast<uint16_t*>(Kc16.data())[i] = f32_to_fp16_host(Kc_full[i]);
            reinterpret_cast<uint16_t*>(Vc16.data())[i] = f32_to_fp16_host(Vc_full[i]);
        }
        lanes::run(NT * NH, 128, [&] {
            k_attn_df2n(Q.data(), Kc16.data(), Vc16.data(), Kb.data(), Vb.data(), out_full.data(), CL, CL, 1, CL, 0, NT, 1);
        }, 608);
        check_err("k_attn_df2n full_attention (fp16) vs fp64", max_rel(out_full, ref_d), 2e-3);

        std::vector<float> Kc_ring(size_t(NKV) * RS * HD, 0.0f), Vc_ring(size_t(NKV) * RS * HD, 0.0f);
        for (int kv = 0; kv < NKV; ++kv) {
            for (int j = CL - RS; j < CL; ++j) {
                const int slot = j % RS;
                std::memcpy(Kc_ring.data() + (size_t(kv) * RS + slot) * HD, Kc_full.data() + (size_t(kv) * CL + j) * HD, HD * 4);
                std::memcpy(Vc_ring.data() + (size_t(kv) * RS + slot) * HD, Vc_full.data() + (size_t(kv) * CL + j) * HD, HD * 4);
            }
        }
        std::vector<float> out_sl(size_t(NT) * NH * HD), ref_sl(size_t(NT) * NH * HD);
        lanes::run(NT * NH, 128, [&] {
            k_attn_df2n(Q.data(), reinterpret_cast<const u32*>(Kc_ring.data()), reinterpret_cast<const u32*>(Vc_ring.data()),
                        Kb.data(), Vb.data(), out_sl.data(), RS, RS, 0, CL, CL - RS, NT, 0);
        }, 609);
        ref_attn(Q.data(), Kc_full.data(), Vc_full.data(), Kb.data(), Vb.data(), ref_sl.data(), CL, NT, RS, 0);
        ref_d.assign(ref_sl.begin(), ref_sl.end());
        check_err("k_attn_df2n sliding_attention wrap (fp32) vs fp64", max_rel(out_sl, ref_d), 3e-6);
    }

    {
        constexpr int N = 1024;
        std::vector<float> g(N), u(N), o(N);
        std::vector<double> ref(N);
        for (int i = 0; i < N; ++i) {
            g[i] = g_rng.n() * 4.0f;
            u[i] = g_rng.n();
            ref[i] = (double(g[i]) / (1.0 + std::exp(-double(g[i])))) * double(u[i]);
        }
        lanes::run(N / 256, 256, [&] { k_swiglu_df2n(g.data(), u.data(), o.data(), N); }, 610);
        check_err("k_swiglu_df2n vs fp64", max_rel(o, ref), 2e-6);
    }

    {
        constexpr int N = 16384;
        constexpr int HWG = N / 512;
        std::vector<float> lg(N), gm(512, -3e38f), thr(1, 0.0f), cvals(CM, 0.0f);
        std::vector<int> cnt(1, 0), cids(CM, -1);
        for (float& v : lg) v = g_rng.n() * 3.0f;
        lg[1234] = 55.0f;
        lg[7777] = 44.0f;
        lg[15000] = 33.0f;
        lanes::run(HWG, 32, [&] { k_gmax_df2n(lg.data(), gm.data(), N, HWG); }, 611);
        lanes::run(1, 256, [&] { k_thr_df2n(gm.data(), thr.data(), cnt.data(), HWG); }, 612);
        lanes::run(HWG, 32, [&] { k_cand_df2n(lg.data(), thr.data(), cnt.data(), cids.data(), cvals.data(), N, HWG); }, 613);
        const int n = std::min(cnt[0], CM);
        std::vector<std::pair<float, int>> got, ref;
        for (int i = 0; i < n; ++i) got.emplace_back(cvals[i], cids[i]);
        for (int i = 0; i < N; ++i) ref.emplace_back(lg[i], i);
        auto cmp = [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
        std::sort(got.begin(), got.end(), cmp);
        std::sort(ref.begin(), ref.end(), cmp);
        bool ok = (n >= TOPK && n <= CM);
        for (int i = 0; i < TOPK && ok; ++i) ok &= (got[i] == ref[i]);
        check_ok("k_gmax/k_thr/k_cand exact top-32 match", ok, "cand_cnt=" + std::to_string(cnt[0]));
    }
}

void test_df2n_vs_safetensors_parity(const DfReader& df, const StFile& st, const std::string& model_dir) {
    int bf16_exact = 0, bf16_total = 0;
    double max_q4_rel = 0.0;
    double sum_q4_rel = 0.0;
    int q4_count = 0;
    for (const auto& [name, entry] : df.entries) {
        const auto sraw = st.read_raw(name);
        const auto draw = df.read_raw(name);
        if (entry.dtype == "bf16") {
            ++bf16_total;
            if (sraw == draw) ++bf16_exact;
        } else if (entry.dtype == "q4_0") {
            const auto sref = st.read_bf16_as_f32(name);
            const auto ddq = df.read_dequant(name);
            const double rr = rel_rmse(ddq, sref);
            sum_q4_rel += rr;
            max_q4_rel = std::max(max_q4_rel, rr);
            ++q4_count;
        }
    }
    check_ok("DF2N 14 BF16 tensors bit-exact vs model.safetensors", bf16_total == 14 && bf16_exact == 14,
             std::to_string(bf16_exact) + "/" + std::to_string(bf16_total));
    check_ok("DF2N 35 Q4_0 dense tensors finite & low RMSE", q4_count == 35 && max_q4_rel < 0.10,
             "mean_rel_rmse=" + std::to_string(sum_q4_rel / q4_count) + " max_rel_rmse=" + std::to_string(max_q4_rel));

    const std::string embed_path = model_dir + "/embed.bin";
    const std::string head_path = model_dir + "/head.bin";
    const auto esz = std::filesystem::file_size(embed_path);
    const auto hsz = std::filesystem::file_size(head_path);
    constexpr uint64_t kWant = uint64_t(NV) * uint64_t(H) * 2ull;
    check_ok("target embed.bin and head.bin exact size", esz == kWant && hsz == kWant,
             "bytes=" + std::to_string(esz));

    constexpr int CTX = 4;
    std::vector<float> taps(size_t(CTX) * FEAT);
    for (float& v : taps) v = g_rng.n() * 0.5f;
    std::vector<float> h0(size_t(BLK) * H), emb_tok(H), emb_mask(H);
    read_embed_row(embed_path, 1, emb_tok.data());
    read_embed_row(embed_path, MASK_ID_DEF, emb_mask.data());
    check_ok("embed.bin anchor & mask_token=999 rows finite", all_finite(emb_tok) && all_finite(emb_mask));
    std::memcpy(h0.data(), emb_tok.data(), H * 4);
    for (int b = 1; b < BLK; ++b) std::memcpy(h0.data() + size_t(b) * H, emb_mask.data(), H * 4);

    std::vector<int> ctx_pos = {0, 1, 2, 3};
    std::vector<float> ctx_df, ly_df, hn_df, hp_df;
    std::vector<float> ctx_st, ly_st, hn_st, hp_st;
    run_full_5layer_ref(taps, h0, ctx_pos, 4, CTX, [&](const std::string& nm) { return df.read_dequant(nm); }, ctx_df, ly_df, hn_df, hp_df);
    run_full_5layer_ref(taps, h0, ctx_pos, 4, CTX, [&](const std::string& nm) { return st.read_bf16_as_f32(nm); }, ctx_st, ly_st, hn_st, hp_st);

    const double cos_ctx = cosine_sim(ctx_df, ctx_st);
    const double rmse_ctx = rel_rmse(ctx_df, ctx_st);
    check_ok("5-layer parity fc+hidden_norm (exact BF16)", all_finite(ctx_df) && cos_ctx > 0.999999 && rmse_ctx < 1e-6,
             "cos=" + std::to_string(cos_ctx) + " rel_rmse=" + std::to_string(rmse_ctx));

    for (int l = 0; l < NL; ++l) {
        std::vector<float> a(ly_df.begin() + size_t(l) * BLK * H, ly_df.begin() + size_t(l + 1) * BLK * H);
        std::vector<float> b(ly_st.begin() + size_t(l) * BLK * H, ly_st.begin() + size_t(l + 1) * BLK * H);
        const double c = cosine_sim(a, b);
        const double r = rel_rmse(a, b);
        std::printf("     layer %d (%s,%s): finite=%d cos=%.6f rel_rmse=%.6f\n",
                    l, l == FULL_LAYER_IDX ? "full" : "slide", l == FULL_LAYER_IDX ? "norope" : "rope",
                    all_finite(a) ? 1 : 0, c, r);
    }
    const double cos_hn = cosine_sim(hn_df, hn_st);
    const double rmse_hn = rel_rmse(hn_df, hn_st);
    const double cos_hp = cosine_sim(hp_df, hp_st);
    const double rmse_hp = rel_rmse(hp_df, hp_st);
    check_ok("5-layer parity final norm.weight output", all_finite(hn_df) && cos_hn > 0.90,
             "cos=" + std::to_string(cos_hn) + " rel_rmse=" + std::to_string(rmse_hn));
    check_ok("5-layer parity selector hidden_projection", all_finite(hp_df) && cos_hp > 0.90,
             "cos=" + std::to_string(cos_hp) + " rel_rmse=" + std::to_string(rmse_hp));

    const auto bookp = df.read_raw("candidate_selector.predecessor_codebook");
    const auto books = df.read_raw("candidate_selector.successor_codebook");
    double max_pair_diff = 0.0;
    for (int i = 0; i < 8; ++i) {
        const int tok = 1 + i * 17;
        float d1 = 0.0f, d2 = 0.0f;
        for (int k = 0; k < SEL; ++k) {
            uint16_t hp16 = 0, hs16 = 0;
            std::memcpy(&hp16, bookp.data() + (size_t(1) * SEL + k) * 2, 2);
            std::memcpy(&hs16, books.data() + (size_t(tok) * SEL + k) * 2, 2);
            d1 = std::fmaf(bf16_to_f32_host(hp16) * hp_df[SEL + k], bf16_to_f32_host(hs16), d1);
            d2 = std::fmaf(bf16_to_f32_host(hp16) * hp_st[SEL + k], bf16_to_f32_host(hs16), d2);
        }
        max_pair_diff = std::max(max_pair_diff, std::fabs(double(d1) - double(d2)));
    }
    check_ok("selector codebook pair scores finite", std::isfinite(max_pair_diff),
             "max_pair_diff=" + std::to_string(max_pair_diff));
}

}

int main(int argc, char** argv) {
    char exe[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    const std::string dll_path = argc >= 2 ? argv[1] : (std::filesystem::path(exe).parent_path() / "forge_hip_mistral5_drafter.dll").string();
    const std::string df2n_path = argc >= 3 ? argv[2] : forge::model_path("mistral5-nano-drafter/drafter.df2n");
    const std::string st_path = argc >= 4 ? argv[3] : forge::model_path("mistral5-nano-drafter/model.safetensors");
    const std::string model_dir = argc >= 5 ? argv[4] : forge::model_path("mistral5-nano-pack-t-combo3-s2");

    test_dll_exports(dll_path);

    DfReader df;
    df.open(df2n_path);
    StFile st;
    st.open(st_path);
    test_lanes_kernels(df);
    test_df2n_vs_safetensors_parity(df, st, model_dir);

    std::printf("TEST_MISTRAL5_DRAFTER %s (%d failures)\n", g_bad ? "FAILED" : "OK", g_bad);
    return g_bad ? 1 : 0;
}
