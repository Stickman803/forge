#pragma once
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "../mem/tensor_file.hpp"
#include "paced_read.hpp"
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "../mem/mmap_table.hpp"
#include "../mem/scatter_read.hpp"
#endif

namespace forge::qwen4_bridge {

inline float qwen_f16_to_f32(uint16_t h) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__F16C__)
    if ((h & 0x7C00u) != 0x7C00u || (h & 0x03FFu) == 0u) {
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
    }
#endif
    return fp16_to_f32(h);
}

struct GgufTensor {
    std::vector<uint64_t> shape;
    uint32_t ggml_type = 0;
    uint64_t abs_offset = 0;
};

struct GgufPleMeta {
    uint64_t mult[3] = {};
    uint64_t vocab[16] = {};
    uint64_t offset[16] = {};
    int32_t eos_id = 248044;
    bool ok = false;
};

class GgufReader {
  public:
    explicit GgufReader(const std::string& path) : path_(path) {
        if (_sopen_s(&fd_, path_.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) {
            throw std::runtime_error("cannot open gguf: " + path_);
        }
        uint64_t magic_sz = 0;
        buf_.resize(1u << 20);
        file_len_ = _lseeki64(fd_, 0, SEEK_END);
        if (file_len_ < 24) {
            close();
            throw std::runtime_error("gguf too small: " + path_);
        }
        refill(0);
        uint32_t magic = read_u32();
        if (magic != 0x46554747u) {
            close();
            throw std::runtime_error("not a gguf file: " + path_);
        }
        (void)magic_sz;
        (void)read_u32();
        const uint64_t n_tensors = read_u64();
        const uint64_t n_kv = read_u64();
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str();
            const uint32_t vtype = read_u32();
            if (key == "general.alignment" && vtype == 4u) {
                alignment = read_u32();
            } else if (key == "qwen4exp.ple.eos_token_id") {
                ple_.eos_id = int32_t(read_scalar_u64(vtype));
            } else if (key == "qwen4exp.ple.layer_multipliers" && vtype == 9u) {
                read_u64_array(ple_.mult, 3);
            } else if (key == "qwen4exp.ple.head_vocab_sizes" && vtype == 9u) {
                read_u64_array(ple_.vocab, 16);
            } else if (key == "qwen4exp.ple.head_offsets" && vtype == 9u) {
                read_u64_array(ple_.offset, 16);
                ple_.ok = true;
            } else {
                skip_value(vtype);
            }
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            const std::string name = read_str();
            const uint32_t ndim = read_u32();
            GgufTensor t;
            t.shape.resize(ndim);
            for (uint32_t d = 0; d < ndim; ++d) t.shape[d] = read_u64();
            t.ggml_type = read_u32();
            t.abs_offset = read_u64();
            tensors_[name] = std::move(t);
        }
        const uint64_t data_start = ((pos_ + alignment - 1) / alignment) * alignment;
        for (auto& kv : tensors_) kv.second.abs_offset += data_start;
    }

    ~GgufReader() { close(); }
    GgufReader(const GgufReader&) = delete;

    void close() {
        if (fd_ >= 0) {
            _close(fd_);
            fd_ = -1;
        }
    }

    const GgufPleMeta& ple_meta() const { return ple_; }
    const GgufTensor& require(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing gguf tensor " + name + " in " + path_);
        return it->second;
    }

    void read_at(uint64_t offset, void* dst, uint64_t bytes, const char* what) const {
        read_span(fd_, offset, dst, bytes, what, Priority::Bulk);
    }

  private:
    std::string path_;
    int fd_ = -1;
    int64_t file_len_ = 0;
    std::vector<uint8_t> buf_;
    uint64_t buf_base_ = 0;
    size_t buf_len_ = 0;
    uint64_t pos_ = 0;
    GgufPleMeta ple_{};
    std::unordered_map<std::string, GgufTensor> tensors_;

    void refill(uint64_t at) {
        if (at >= uint64_t(file_len_)) throw std::runtime_error("unexpected eof in gguf: " + path_);
        const size_t want = size_t(std::min<uint64_t>(buf_.size(), uint64_t(file_len_) - at));
        read_span(fd_, at, buf_.data(), want, path_.c_str(), Priority::Bulk);
        buf_base_ = at;
        buf_len_ = want;
        pos_ = at;
    }

    void read_bytes(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos_ < buf_base_ || pos_ >= buf_base_ + buf_len_) refill(pos_);
            const size_t off = size_t(pos_ - buf_base_);
            const size_t take = std::min(n, buf_len_ - off);
            std::memcpy(out, buf_.data() + off, take);
            out += take;
            pos_ += take;
            n -= take;
        }
    }

    void skip_bytes(uint64_t n) { pos_ += n; }

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: throw std::runtime_error("unsupported gguf value type " + std::to_string(t));
        }
    }

    uint32_t read_u32() {
        uint32_t v = 0;
        read_bytes(&v, 4);
        return v;
    }

    uint64_t read_u64() {
        uint64_t v = 0;
        read_bytes(&v, 8);
        return v;
    }

    uint64_t read_scalar_u64(uint32_t t) {
        uint64_t v = 0;
        if (t == 4 || t == 5) {
            uint32_t x = read_u32();
            v = x;
        } else if (t == 10 || t == 11) {
            v = read_u64();
        } else {
            uint8_t b = 0;
            read_bytes(&b, 1);
            v = b;
            skip_bytes(scalar_size(t) - 1);
        }
        return v;
    }

    std::string read_str() {
        const uint64_t n = read_u64();
        if (n > (64ull << 20)) throw std::runtime_error("gguf string too large");
        std::string s(size_t(n), '\0');
        if (n > 0) read_bytes(s.data(), size_t(n));
        return s;
    }

    void read_u64_array(uint64_t* dst, size_t want) {
        const uint32_t et = read_u32();
        const uint64_t n = read_u64();
        if (n != want) {
            skip_bytes(n * scalar_size(et));
            throw std::runtime_error("gguf ple array length mismatch");
        }
        for (size_t i = 0; i < want; ++i) dst[i] = read_scalar_u64(et);
    }

    void skip_value(uint32_t t) {
        if (t == 8) {
            const uint64_t n = read_u64();
            skip_bytes(n);
            return;
        }
        if (t == 9) {
            const uint32_t et = read_u32();
            const uint64_t n = read_u64();
            if (et == 8) {
                for (uint64_t i = 0; i < n; ++i) {
                    const uint64_t l = read_u64();
                    skip_bytes(l);
                }
            } else {
                skip_bytes(n * scalar_size(et));
            }
            return;
        }
        skip_bytes(scalar_size(t));
    }
};

class Qwen4EmbedTable {
  public:
    static constexpr int kVocab = 248320;
    static constexpr int kHidden = 2048;
    static constexpr int kQ5kBlock = 176;
    static constexpr int kQ5kRowBytes = (kHidden / 256) * kQ5kBlock;
    static constexpr int kPleHeads = 16;
    static constexpr int kPleHeadDim = 128;
    static constexpr int kPleRowBytes = 72;
    static constexpr int kAskers = 16;
    static constexpr int64_t kQuietMs = 30, kGiveMs = 2000;
    static constexpr size_t kSpan = size_t(4) << 20;

    ~Qwen4EmbedTable() { close(); }

    void close() {
#if !defined(__HIP_DEVICE_COMPILE__)
        stop_ = true;
        if (warmer_.joinable()) warmer_.join();
        ple_table_.close();
        scattered_.reset();
#endif
        loaded_ = false;
    }

    void load(const std::string& model_dir, bool rows = true) {
        close();
        const std::string trunk_path = find_existing({
            model_dir + "/trunk40-IQ4_XS.gguf",
        });
        if (trunk_path.empty()) {
            throw std::runtime_error("missing qwen4 trunk gguf under " + model_dir);
        }
        const std::string ple_path = find_existing({
            model_dir + "/Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf",
        });
        if (ple_path.empty()) {
            throw std::runtime_error("missing qwen4 ple gguf under " + model_dir);
        }

        GgufReader trunk(trunk_path);
        const auto& t_emb = trunk.require("token_embd.weight");
        if (t_emb.ggml_type != 13u || t_emb.shape.size() != 2 || t_emb.shape[0] != kHidden || t_emb.shape[1] != kVocab) {
            throw std::runtime_error("unexpected qwen4 token_embd.weight format");
        }
        ple_meta_ = trunk.ple_meta();
        if (!ple_meta_.ok) {
            throw std::runtime_error("missing qwen4 ple metadata in " + trunk_path);
        }
        const uint64_t emb_bytes = uint64_t(kVocab) * uint64_t(kQ5kRowBytes);
        token_emb_.resize(size_t(emb_bytes));
        trunk.read_at(t_emb.abs_offset, token_emb_.data(), emb_bytes, "token_embd.weight");
        trunk.close();

        GgufReader ple(ple_path);
        const auto& t_ple = ple.require("per_layer_token_embd.weight");
        if (t_ple.ggml_type != 20u || t_ple.shape.size() != 2 || t_ple.shape[0] != kPleHeadDim) {
            throw std::runtime_error("unexpected qwen4 per_layer_token_embd.weight format");
        }
        const uint64_t ple_abs_offset = t_ple.abs_offset;
        const uint64_t ple_rows = t_ple.shape[1];
        ple.close();
#if !defined(__HIP_DEVICE_COMPILE__)
        forge::MmapTableConfig mcfg{};
        mcfg.path = ple_path;
        mcfg.base_offset = ple_abs_offset;
        mcfg.row_count = ple_rows;
        mcfg.row_bytes = kPleRowBytes;
        mcfg.random_access = true;
        mcfg.coalesce_prefetch = true;
        ple_table_.open(mcfg);
        if (rows) scattered_ = std::make_unique<forge::ScatterRead>(ple_path, kAskers);
        in_ = std::vector<std::atomic<bool>>(size_t(ple_rows) * kPleRowBytes / kSpan + 1);
#else
        (void)ple_abs_offset;
        (void)ple_rows;
        (void)rows;
#endif
        loaded_ = true;
    }

    void warm(bool wait) {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (!loaded_) throw std::logic_error("qwen4 embed table not loaded");
        if (!warmer_.joinable() && !ple_table_.is_warm()) {
            stop_ = false;
            warmer_ = std::thread([this] {
                constexpr int kHands = 4;
                const uint8_t* base = ple_table_.raw_base();
                const size_t bytes = size_t(ple_table_.row_count()) * kPleRowBytes;
                std::atomic<size_t> next{0};
                const auto walk = [&] {
                    uint32_t seen = 0;
                    int64_t given = 0;
                    for (size_t at; !stop_ && (at = next.fetch_add(kSpan)) < bytes;) {
                        while (!stop_ && given < kGiveMs && (asked_ || clock_ms() < quiet_)) {
                            const int64_t from = clock_ms();
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            given += clock_ms() - from;
                        }
                        const size_t span = std::min(kSpan, bytes - at);
                        ple_table_.prefetch_bytes(at, span);
                        for (size_t b = 0; b < span; b += 4096) seen += *static_cast<const volatile uint8_t*>(base + at + b);
                        in_[at / kSpan] = true;
                    }
                    seen_ += seen;
                };
                std::vector<std::thread> hands;
                for (int i = 1; i < kHands; ++i) {
                    try {
                        hands.emplace_back(walk);
                    } catch (const std::exception&) {
                        break;
                    }
                }
                walk();
                for (auto& t : hands) t.join();
                if (!stop_) ple_table_.set_warm(true);
            });
        }
        if (wait && warmer_.joinable()) warmer_.join();
#else
        (void)wait;
#endif
    }

    bool is_warm() const {
#if !defined(__HIP_DEVICE_COMPILE__)
        return ple_table_.is_warm();
#else
        return true;
#endif
    }
    bool loaded() const { return loaded_; }
    int32_t eos_id() const { return ple_meta_.eos_id; }

    void embed_row_raw(int32_t token_id, float* out) const {
        if (!loaded_) throw std::logic_error("qwen4 embed table not loaded");
        if (token_id < 0 || token_id >= kVocab) throw std::out_of_range("qwen4 token id out of range");
        const uint8_t* row = token_emb_.data() + size_t(token_id) * size_t(kQ5kRowBytes);
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__AVX2__)
        const __m256i m0f = _mm256_set1_epi8(15);
        const __m256i b16 = _mm256_set1_epi8(16);
        for (int blk = 0; blk < kHidden / 256; ++blk) {
            const uint8_t* p = row + blk * kQ5kBlock;
            uint16_t dh = 0, mh = 0;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = qwen_f16_to_f32(dh);
            const float dmin = qwen_f16_to_f32(mh);
            const uint8_t* s = p + 4;
            const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
            const uint8_t* qs = p + 48;
            float* dst = out + blk * 256;
            for (int j = 0; j < 4; ++j) {
                const int is = 2 * j;
                const uint8_t u1 = uint8_t(1u << is);
                const uint8_t u2 = uint8_t(2u << is);
                const int mul0 = is < 4 ? (s[is] & 63) : ((s[is + 4] & 15) | ((s[is - 4] >> 6) << 4));
                const int off0 = is < 4 ? (s[is + 4] & 63) : ((s[is + 4] >> 4) | ((s[is] >> 6) << 4));
                const int is1 = is + 1;
                const int mul1 = is1 < 4 ? (s[is1] & 63) : ((s[is1 + 4] & 15) | ((s[is1 - 4] >> 6) << 4));
                const int off1 = is1 < 4 ? (s[is1 + 4] & 63) : ((s[is1 + 4] >> 4) | ((s[is1] >> 6) << 4));
                const __m256 vsc0 = _mm256_set1_ps(d * float(mul0));
                const __m256 vm0 = _mm256_set1_ps(dmin * float(off0));
                const __m256 vsc1 = _mm256_set1_ps(d * float(mul1));
                const __m256 vm1 = _mm256_set1_ps(dmin * float(off1));
                const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * j));
                const __m256i mu1 = _mm256_set1_epi8(static_cast<char>(u1));
                const __m256i mu2 = _mm256_set1_epi8(static_cast<char>(u2));
                const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hv, mu1), mu1), b16);
                const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hv, mu2), mu2), b16);
                const __m256i q0 = _mm256_or_si256(_mm256_and_si256(bv, m0f), h0);
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bv, 4), m0f), h1);
                const __m128i q0_lo = _mm256_castsi256_si128(q0);
                const __m128i q0_hi = _mm256_extracti128_si256(q0, 1);
                const __m128i q1_lo = _mm256_castsi256_si128(q1);
                const __m128i q1_hi = _mm256_extracti128_si256(q1, 1);
                auto emit8 = [](float* out8, __m128i bytes8, __m256 sc, __m256 mn) {
                    const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes8));
#if defined(__FMA__)
                    _mm256_storeu_ps(out8, _mm256_fmsub_ps(qf, sc, mn));
#else
                    _mm256_storeu_ps(out8, _mm256_sub_ps(_mm256_mul_ps(qf, sc), mn));
#endif
                };
                emit8(dst + 64 * j + 0, q0_lo, vsc0, vm0);
                emit8(dst + 64 * j + 8, _mm_srli_si128(q0_lo, 8), vsc0, vm0);
                emit8(dst + 64 * j + 16, q0_hi, vsc0, vm0);
                emit8(dst + 64 * j + 24, _mm_srli_si128(q0_hi, 8), vsc0, vm0);
                emit8(dst + 64 * j + 32, q1_lo, vsc1, vm1);
                emit8(dst + 64 * j + 40, _mm_srli_si128(q1_lo, 8), vsc1, vm1);
                emit8(dst + 64 * j + 48, q1_hi, vsc1, vm1);
                emit8(dst + 64 * j + 56, _mm_srli_si128(q1_hi, 8), vsc1, vm1);
            }
        }
#else
        for (int blk = 0; blk < kHidden / 256; ++blk) {
            const uint8_t* p = row + blk * kQ5kBlock;
            uint16_t dh = 0, mh = 0;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = qwen_f16_to_f32(dh);
            const float dmin = qwen_f16_to_f32(mh);
            const uint8_t* s = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48;
            float* dst = out + blk * 256;
            for (int j = 0; j < 4; ++j) {
                const int is = 2 * j;
                const uint8_t u1 = uint8_t(1u << is);
                const uint8_t u2 = uint8_t(2u << is);
                const int mul0 = is < 4 ? (s[is] & 63) : ((s[is + 4] & 15) | ((s[is - 4] >> 6) << 4));
                const int off0 = is < 4 ? (s[is + 4] & 63) : ((s[is + 4] >> 4) | ((s[is] >> 6) << 4));
                const int is1 = is + 1;
                const int mul1 = is1 < 4 ? (s[is1] & 63) : ((s[is1 + 4] & 15) | ((s[is1 - 4] >> 6) << 4));
                const int off1 = is1 < 4 ? (s[is1 + 4] & 63) : ((s[is1 + 4] >> 4) | ((s[is1] >> 6) << 4));
                const float sc0 = d * float(mul0);
                const float m0 = dmin * float(off0);
                const float sc1 = d * float(mul1);
                const float m1 = dmin * float(off1);
                for (int l = 0; l < 32; ++l) {
                    const uint8_t b = qs[32 * j + l];
                    const uint8_t h = qh[l];
                    dst[64 * j + l] = sc0 * float((b & 15u) | ((h & u1) ? 16u : 0u)) - m0;
                    dst[64 * j + 32 + l] = sc1 * float((b >> 4) | ((h & u2) ? 16u : 0u)) - m1;
                }
            }
        }
#endif
    }

    static constexpr int kPleMost = 4;

    void ple_ids(const int32_t* words, int count, uint64_t* rows) const {
        for (int r = 0; r < count; ++r) {
            int64_t ctx[3] = {int64_t(words[r * 3]), 0, 0};
            bool cut = false;
            for (int s = 0; s < 2; ++s) {
                const int32_t tok = words[r * 3 + 1 + s];
                cut = cut || tok < 0 || tok == ple_meta_.eos_id;
                ctx[s + 1] = cut ? int64_t(ple_meta_.eos_id) : int64_t(tok);
            }
            for (int ng = 2; ng <= 3; ++ng) {
                uint64_t mixed = uint64_t(ctx[0]) * ple_meta_.mult[0];
                for (int j = 1; j < ng; ++j) mixed ^= uint64_t(ctx[j]) * ple_meta_.mult[j];
                const int base = (ng - 2) * 8;
                for (int g = 0; g < 8; ++g) {
                    const int h = base + g;
                    rows[r * kPleHeads + h] = (mixed % ple_meta_.vocab[h]) + ple_meta_.offset[h];
                }
            }
        }
    }

    void fetch(const int32_t* words, int count) {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (!loaded_ || !scattered_ || ple_table_.is_warm() || count < 1) return;
        std::vector<uint64_t> rows(size_t(count) * kPleHeads);
        ple_ids(words, count, rows.data());
        std::vector<uint64_t> pages;
        pages.reserve(rows.size());
        for (const uint64_t r : rows) {
            if (in_[r * kPleRowBytes / kSpan] && in_[(r * kPleRowBytes + kPleRowBytes - 1) / kSpan]) continue;
            const uint64_t from = ple_table_.base_offset() + r * kPleRowBytes, first = from / forge::ScatterRead::PAGE, last = (from + kPleRowBytes - 1) / forge::ScatterRead::PAGE;
            pages.push_back(first);
            if (last != first) pages.push_back(last);
        }
        if (pages.empty()) return;
        ++asked_;
        const struct Asking {
            std::atomic<int>& count;
            ~Asking() { --count; }
        } asking{asked_};
        scattered_->bring(pages);
        quiet_ = clock_ms() + kQuietMs;
#else
        (void)words;
        (void)count;
#endif
    }

    void ple_row(int32_t t0, int32_t t1, int32_t t2, float* out) const {
        const int32_t words[3] = {t0, t1, t2};
        ple_rows(words, 1, out);
    }

    void ple_rows(const int32_t* words, int count, float* out) const {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (!loaded_ || !ple_table_.is_open()) throw std::logic_error("qwen4 ple table not loaded");
        if (count < 1 || count > kPleMost) throw std::invalid_argument("qwen4 ple rows");
        static constexpr float kIq4Nl[16] = {
            -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
            1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
        };
        uint64_t rows[kPleMost * kPleHeads];
        ple_ids(words, count, rows);
        ple_table_.prefetch({rows, size_t(count) * kPleHeads});
#if defined(__AVX2__)
        alignas(16) static constexpr int8_t kLut8[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        (void)kIq4Nl;
        const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kLut8));
        const __m128i m0f = _mm_set1_epi8(15);
        for (int h = 0; h < count * kPleHeads; ++h) {
            const uint8_t* raw = ple_table_.row_ptr(rows[h]);
            float* dst = out + h * kPleHeadDim;
            for (int b = 0; b < kPleHeadDim / 32; ++b) {
                const uint8_t* bp = raw + b * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, bp, 2);
                const __m256 vd = _mm256_set1_ps(qwen_f16_to_f32(dh));
                const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q16, m0f));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q16, 4), m0f));
                _mm256_storeu_ps(dst + b * 32 + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd));
                _mm256_storeu_ps(dst + b * 32 + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd));
                _mm256_storeu_ps(dst + b * 32 + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd));
                _mm256_storeu_ps(dst + b * 32 + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd));
            }
        }
#else
        for (int h = 0; h < count * kPleHeads; ++h) {
            const uint8_t* raw = ple_table_.row_ptr(rows[h]);
            float* dst = out + h * kPleHeadDim;
            for (int b = 0; b < kPleHeadDim / 32; ++b) {
                const uint8_t* bp = raw + b * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, bp, 2);
                const float d = qwen_f16_to_f32(dh);
                for (int i = 0; i < 16; ++i) {
                    const uint8_t q = bp[2 + i];
                    dst[b * 32 + i] = kIq4Nl[q & 15u] * d;
                    dst[b * 32 + 16 + i] = kIq4Nl[q >> 4] * d;
                }
            }
        }
#endif
#else
        (void)words;
        (void)count;
        (void)out;
#endif
    }

  private:
    bool loaded_ = false;
#if !defined(__HIP_DEVICE_COMPILE__)
    forge::MmapTable ple_table_;
    std::unique_ptr<forge::ScatterRead> scattered_;
    std::vector<std::atomic<bool>> in_;
    std::thread warmer_;
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> seen_{0};
    std::atomic<int> asked_{0};
    std::atomic<int64_t> quiet_{0};
    static int64_t clock_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#endif
    GgufPleMeta ple_meta_{};
    std::vector<uint8_t> token_emb_;

    static std::string find_existing(std::initializer_list<std::string> cands) {
        for (const auto& c : cands) {
            if (_access(c.c_str(), 0) == 0) return c;
        }
        return {};
    }
};

}
