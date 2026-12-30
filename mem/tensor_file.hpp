#pragma once
#include "paced_loader.hpp"
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace forge {

inline void read_span(int fd, uint64_t offset, void* dst, uint64_t bytes, const char* what, Priority lane = Priority::Small) {
    if (_lseeki64(fd, static_cast<int64_t>(offset), SEEK_SET) < 0) throw std::runtime_error(std::string("seek failed for ") + what);
    for (uint64_t done = 0; done < bytes;) {
        const int got = paced_fd_read(fd, static_cast<char*>(dst) + done, static_cast<size_t>(std::min<uint64_t>(PacedPool::UNPACED_BYTES, bytes - done)), lane);
        if (got <= 0) throw std::runtime_error(std::string("short read for ") + what);
        done += static_cast<uint64_t>(got);
    }
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_f32(uint16_t h) {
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
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

class TensorFile {
  public:
    struct TensorMeta {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t file_offset = 0;
        uint64_t byte_size = 0;
        int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
        int64_t cols() const {
            int64_t c = 1;
            for (size_t i = 1; i < shape.size(); ++i) c *= shape[i];
            return c;
        }
    };

    TensorFile() = default;
    TensorFile(const TensorFile&) = delete;
    TensorFile& operator=(const TensorFile&) = delete;
    TensorFile(TensorFile&& o) noexcept : fd_(o.fd_), path_(std::move(o.path_)), file_size_(o.file_size_), tensors_(std::move(o.tensors_)) {
        o.fd_ = -1;
        o.file_size_ = 0;
    }
    TensorFile& operator=(TensorFile&& o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_;
            path_ = std::move(o.path_);
            file_size_ = o.file_size_;
            tensors_ = std::move(o.tensors_);
            o.fd_ = -1;
            o.file_size_ = 0;
        }
        return *this;
    }
    ~TensorFile() { close(); }

    void close() {
        if (fd_ >= 0) {
            _close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        tensors_.clear();
    }

    void open(const std::string& path) {
        close();
        if (_sopen_s(&fd_, path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL, _SH_DENYNO, 0)) {
            throw std::runtime_error("cannot open safetensors: " + path);
        }
        path_ = path;
        const int64_t sz = _lseeki64(fd_, 0, SEEK_END);
        if (sz < 8) {
            close();
            throw std::runtime_error("safetensors file too short: " + path);
        }
        file_size_ = uint64_t(sz);
        uint64_t header_len = 0;
        read_at(0, &header_len, 8, "header_len");
        if (header_len == 0 || header_len > (64ull << 20) || 8ull + header_len > file_size_) {
            close();
            throw std::runtime_error("invalid safetensors header length: " + path);
        }
        std::string header(static_cast<size_t>(header_len), '\0');
        read_at(8, header.data(), header_len, "header");
        parse_header(header, 8ull + header_len);
    }

    bool is_open() const { return fd_ >= 0; }
    size_t tensor_count() const { return tensors_.size(); }
    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const std::string& path() const { return path_; }

    const TensorMeta& get(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name + " in " + path_);
        return it->second;
    }

    void read_at(uint64_t file_offset, void* dst, uint64_t bytes, const char* what) const {
        if (fd_ < 0) throw std::logic_error("safetensors not open");
        if (file_offset > file_size_ || bytes > file_size_ - file_offset) {
            throw std::runtime_error(std::string("out-of-bounds safetensors read for ") + what);
        }
        if (bytes == 0) return;
        read_span(fd_, file_offset, dst, bytes, what);
    }

    void read_range(const std::string& name, uint64_t offset, void* dst, uint64_t bytes) const {
        const TensorMeta& t = get(name);
        if (offset > t.byte_size || bytes > t.byte_size - offset) {
            throw std::runtime_error("tensor range out of bounds for " + name);
        }
        read_at(t.file_offset + offset, dst, bytes, name.c_str());
    }

    void read_all(const std::string& name, void* dst) const {
        const TensorMeta& t = get(name);
        read_at(t.file_offset, dst, t.byte_size, name.c_str());
    }

    std::vector<uint8_t> read_bytes(const std::string& name) const {
        const TensorMeta& t = get(name);
        std::vector<uint8_t> buf(static_cast<size_t>(t.byte_size));
        read_at(t.file_offset, buf.data(), t.byte_size, name.c_str());
        return buf;
    }

    std::vector<float> read_floats(const std::string& name) const {
        const TensorMeta& t = get(name);
        const std::vector<uint8_t> raw = read_bytes(name);
        size_t n = 1;
        for (int64_t d : t.shape) n *= size_t(d);
        if (t.dtype == "BF16") {
            if (raw.size() != n * 2u) throw std::runtime_error("BF16 size mismatch for " + name);
            std::vector<float> out(n);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
            return out;
        }
        if (t.dtype == "F16") {
            if (raw.size() != n * 2u) throw std::runtime_error("F16 size mismatch for " + name);
            std::vector<float> out(n);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(src[i]);
            return out;
        }
        if (t.dtype == "F32") {
            if (raw.size() != n * 4u) throw std::runtime_error("F32 size mismatch for " + name);
            std::vector<float> out(n);
            std::memcpy(out.data(), raw.data(), raw.size());
            return out;
        }
        throw std::runtime_error("unsupported float dtype " + t.dtype + " for " + name);
    }

  private:
    int fd_ = -1;
    std::string path_;
    uint64_t file_size_ = 0;
    std::map<std::string, TensorMeta> tensors_;

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static std::string parse_string(const std::string& s, size_t& i) {
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("expected json string in safetensors header");
        ++i;
        std::string out;
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return out;
            if (c == '\\' && i < s.size()) {
                out.push_back(s[i++]);
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated json string in safetensors header");
    }

    static std::vector<int64_t> parse_i64_array(const std::string& s, size_t from, size_t limit) {
        const size_t lb = s.find('[', from);
        if (lb == std::string::npos || lb >= limit) return {};
        const size_t rb = s.find(']', lb + 1);
        if (rb == std::string::npos || rb > limit) return {};
        std::vector<int64_t> vals;
        const char* p = s.c_str() + lb + 1;
        const char* end = s.c_str() + rb;
        while (p < end) {
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) ++p;
            if (p >= end) break;
            char* nxt = nullptr;
            vals.push_back(std::strtoll(p, &nxt, 10));
            if (nxt == p) break;
            p = nxt;
        }
        return vals;
    }

    void parse_header(const std::string& h, uint64_t data_base) {
        size_t i = 0;
        skip_ws(h, i);
        if (i >= h.size() || h[i] != '{') throw std::runtime_error("invalid safetensors header object");
        ++i;
        for (;;) {
            skip_ws(h, i);
            if (i >= h.size()) throw std::runtime_error("unterminated safetensors header");
            if (h[i] == '}') break;
            if (h[i] == ',') {
                ++i;
                continue;
            }
            const std::string key = parse_string(h, i);
            skip_ws(h, i);
            if (i >= h.size() || h[i] != ':') throw std::runtime_error("expected colon in safetensors header");
            ++i;
            skip_ws(h, i);
            if (i >= h.size() || h[i] != '{') throw std::runtime_error("expected object in safetensors header");
            const size_t obj_l = i;
            int depth = 0;
            bool in_str = false;
            for (; i < h.size(); ++i) {
                const char c = h[i];
                if (in_str) {
                    if (c == '\\') ++i;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') ++depth;
                    else if (c == '}' && --depth == 0) {
                        ++i;
                        break;
                    }
                }
            }
            if (depth != 0) throw std::runtime_error("unterminated tensor entry in safetensors header");
            if (key == "__metadata__") continue;
            const std::string sub = h.substr(obj_l, i - obj_l);
            TensorMeta m;
            size_t dp = sub.find("\"dtype\"");
            if (dp == std::string::npos) throw std::runtime_error("missing dtype for " + key);
            dp = sub.find(':', dp + 7);
            if (dp == std::string::npos) throw std::runtime_error("malformed dtype for " + key);
            ++dp;
            skip_ws(sub, dp);
            m.dtype = parse_string(sub, dp);
            const size_t sp = sub.find("\"shape\"");
            if (sp == std::string::npos) throw std::runtime_error("missing shape for " + key);
            m.shape = parse_i64_array(sub, sp + 7, sub.size());
            const size_t op = sub.find("\"data_offsets\"");
            if (op == std::string::npos) throw std::runtime_error("missing data_offsets for " + key);
            const auto offs = parse_i64_array(sub, op + 14, sub.size());
            if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0]) {
                throw std::runtime_error("invalid data_offsets for " + key);
            }
            const uint64_t a = uint64_t(offs[0]);
            const uint64_t b = uint64_t(offs[1]);
            if (data_base + b > file_size_) throw std::runtime_error("tensor exceeds file bounds for " + key);
            m.file_offset = data_base + a;
            m.byte_size = b - a;
            tensors_[key] = std::move(m);
        }
    }
};

}
