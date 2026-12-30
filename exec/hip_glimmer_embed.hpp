#pragma once
#include "../mem/tensor_file.hpp"
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

namespace forge::hip_bridge {

inline float f16_to_f32(uint16_t h) {
    return (float)__builtin_bit_cast(_Float16, h);
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
__attribute__((target("avx2,f16c")))
inline void convert_f32_to_f16_fast(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = __builtin_bit_cast(uint16_t, (_Float16)src[i]);
}
#else
inline void convert_f32_to_f16_fast(const float* src, uint16_t* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = __builtin_bit_cast(uint16_t, (_Float16)src[i]);
}
#endif

inline std::string find_json_string(const std::string& json, const std::string& key, size_t from = 0) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle, from);
    if (pos == std::string::npos) return {};
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return {};
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return {};
    const size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return {};
    return json.substr(pos + 1, end - pos - 1);
}

inline std::string read_small_file(const std::string& path) {
    int fd = -1;
    if (_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0)) return {};
    const int64_t len = _lseeki64(fd, 0, SEEK_END);
    if (len <= 0 || len > (64ll << 20)) {
        _close(fd);
        return {};
    }
    std::string buf(static_cast<size_t>(len), '\0');
    try {
        read_span(fd, 0, buf.data(), uint64_t(len), path.c_str());
    } catch (...) {
        _close(fd);
        return {};
    }
    _close(fd);
    return buf;
}

class EmbedTable {
  public:
    std::unordered_map<int32_t, const float*> pictures;
    static constexpr int kVocab = 202048;
    static constexpr int kHidden = 6656;
    static constexpr int kGroups = kHidden / 256;
    static constexpr int kPackedCols = kHidden / 2;
    static constexpr float kEps = 1e-5f;

    void load(const std::string& model_dir, int vocab = kVocab, int hidden = kHidden) {
        vocab_ = vocab;
        hidden_ = hidden;
        groups_ = hidden / 256;
        packed_cols_ = hidden / 2;
        std::string shard = "model-00001-of-00004.safetensors";
        const std::string index_text = read_small_file(model_dir + "/model.safetensors.index.json");
        if (!index_text.empty()) {
            const std::string mapped = find_json_string(index_text, "model.language_model.embed_tokens.weight_packed");
            if (!mapped.empty()) shard = mapped;
        }
        TensorFile file;
        file.open(model_dir + "/" + shard);
        const auto bring = [&](const char* part, const char* dtype, int cols, auto& to) {
            const std::string name = std::string("model.language_model.embed_tokens.") + part;
            const auto& m = file.get(name);
            to.resize(size_t(vocab_) * size_t(cols));
            if (m.dtype != dtype || m.shape != std::vector<int64_t>{vocab_, cols} || m.byte_size != to.size() * sizeof(to[0])) throw std::runtime_error("unexpected shape or dtype of " + name);
            file.read_all(name, to.data());
        };
        bring("weight_packed", "U8", packed_cols_, packed_);
        bring("weight_scale", "F16", groups_, scale_);
        bring("weight_offset", "F16", groups_, offset_);
        known_.assign(size_t(vocab_), 0.0f);
    }

    bool loaded() const { return !packed_.empty(); }
    int vocab() const { return vocab_; }
    int hidden() const { return hidden_; }

    void embed_row_raw(int32_t token_id, float* out) const {
        if (!loaded()) throw std::logic_error("embed table not loaded");
        if (token_id < 0) {
            const auto row = pictures.find(token_id);
            if (row == pictures.end()) throw std::out_of_range("no such picture row");
            std::copy_n(row->second, hidden_, out);
            return;
        }
        if (token_id >= vocab_) throw std::out_of_range("token id out of vocab range");
        const uint8_t* p = packed_.data() + size_t(token_id) * size_t(packed_cols_);
        const uint16_t* s = scale_.data() + size_t(token_id) * size_t(groups_);
        const uint16_t* o = offset_.data() + size_t(token_id) * size_t(groups_);
        for (int g = 0; g < groups_; ++g) {
            const float sc = f16_to_f32(s[g]);
            const float off = f16_to_f32(o[g]);
            const uint8_t* gp = p + size_t(g) * 128u;
            float* dst = out + size_t(g) * 256u;
            for (int i = 0; i < 128; ++i) {
                const uint8_t byte = gp[i];
                dst[2 * i] = (float(byte & 15u) + off) * sc;
                dst[2 * i + 1] = (float(byte >> 4) + off) * sc;
            }
        }
    }

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
    __attribute__((target("avx2"))) void embed_known(int32_t token_id, float inv, float* out) const {
        const uint8_t* p = packed_.data() + size_t(token_id) * size_t(packed_cols_);
        const uint16_t* s = scale_.data() + size_t(token_id) * size_t(groups_);
        const uint16_t* o = offset_.data() + size_t(token_id) * size_t(groups_);
        const __m128i low = _mm_set1_epi8(15);
        const __m256 by = _mm256_set1_ps(inv);
        for (int g = 0; g < groups_; ++g) {
            const __m256 sc = _mm256_set1_ps(f16_to_f32(s[g])), off = _mm256_set1_ps(f16_to_f32(o[g]));
            for (int i = 0; i < 128; i += 8) {
                const __m128i bytes = _mm_loadl_epi64((const __m128i*) (p + size_t(g) * 128u + i));
                const __m128i codes = _mm_unpacklo_epi8(_mm_and_si128(bytes, low), _mm_and_si128(_mm_srli_epi16(bytes, 4), low));
                for (int k = 0; k < 2; ++k) {
                    const __m256 x = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(k ? _mm_srli_si128(codes, 8) : codes));
                    _mm256_storeu_ps(out + size_t(g) * 256u + 2 * i + 8 * k, _mm256_mul_ps(_mm256_mul_ps(_mm256_add_ps(x, off), sc), by));
                }
            }
        }
    }
#else
    void embed_known(int32_t token_id, float inv, float* out) const {
        embed_row_raw(token_id, out);
        for (int i = 0; i < hidden_; ++i) out[i] *= inv;
    }
#endif

    void embed_row(int32_t token_id, float* out) const {
        if (token_id >= 0 && token_id < int(known_.size()) && known_[token_id] != 0.0f) return embed_known(token_id, known_[token_id], out);
        embed_row_raw(token_id, out);
        float ss = 0.0f;
        for (int i = 0; i < hidden_; ++i) ss += out[i] * out[i];
        const float inv = 1.0f / std::sqrt(ss / float(hidden_) + kEps);
        for (int i = 0; i < hidden_; ++i) out[i] *= inv;
        if (token_id >= 0 && token_id < int(known_.size())) known_[token_id] = inv;
    }

    void embed_row_f16(int32_t token_id, uint16_t* out_f16) const {
        if (hidden_ == kHidden) {
            alignas(32) float row[kHidden];
            embed_row(token_id, row);
            convert_f32_to_f16_fast(row, out_f16, kHidden);
            return;
        }
        std::vector<float> row((size_t)hidden_);
        embed_row(token_id, row.data());
        convert_f32_to_f16_fast(row.data(), out_f16, hidden_);
    }

  private:
    int vocab_ = kVocab;
    int hidden_ = kHidden;
    int groups_ = kGroups;
    int packed_cols_ = kPackedCols;
    std::vector<uint8_t> packed_;
    std::vector<uint16_t> scale_;
    std::vector<uint16_t> offset_;
    mutable std::vector<float> known_;
};

}