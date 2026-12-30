#pragma once
#include "fpack_format.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfm3_loader {

struct TensorSlice {
    size_t rel_offset = 0;
    size_t nbytes = 0;
};

struct LayerOffsets {
    bool is_recr = false;
    bool is_swa = false;
    size_t attn_norm = 0;
    size_t post_attn_norm = 0;
    size_t ffn_norm = 0;
    size_t post_ffw_norm = 0;
    size_t ffn_gate = 0;
    size_t ffn_up = 0;
    size_t ffn_down = 0;
    size_t sconv_in = 0;
    size_t sconv_conv = 0;
    size_t sconv_out = 0;
    size_t attn_q = 0;
    size_t attn_k = 0;
    size_t attn_v = 0;
    size_t attn_gate = 0;
    size_t attn_q_norm = 0;
    size_t attn_k_norm = 0;
    size_t attn_out = 0;
};

struct Lfm3Pack {
    static constexpr int kLayers = 24;
    static constexpr int kDim = 2048;
    static constexpr int kFfn = 7680;
    static constexpr int kVocab = 128000;
    static constexpr int kWindow = 256;
    static constexpr float kEps = 1.0e-5f;

    std::vector<uint8_t> payload;
    size_t token_embd = 0;
    size_t output_norm = 0;
    size_t rope_freqs = 0;
    LayerOffsets layers[kLayers]{};
    float rope_global_turns_hl[128]{};
    float rope_swa_turns_hl[128]{};
    size_t tensor_count = 0;

    static bool read_all(const std::string& path, std::vector<uint8_t>& out) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        const long long sz = _ftelli64(f);
        if (sz <= 0) {
            std::fclose(f);
            return false;
        }
        std::fseek(f, 0, SEEK_SET);
        out.resize((size_t)sz);
        const size_t got = std::fread(out.data(), 1, (size_t)sz, f);
        std::fclose(f);
        return got == (size_t)sz;
    }

    static bool extract_u64_after(const std::string& s, size_t pos, const char* key, uint64_t& val) {
        const size_t k = s.find(key, pos);
        if (k == std::string::npos) return false;
        const char* p = s.c_str() + k + std::strlen(key);
        char* endp = nullptr;
        val = std::strtoull(p, &endp, 10);
        return endp != p;
    }

    static void build_rope_turns(double theta, const float* rf, float (&out_hl)[128]) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        for (int i = 0; i < 64; ++i) {
            double turns = 0.0;
            if (!(rf && rf[i] > 1.0e20f)) {
                const double scale = rf ? (double)rf[i] : 1.0;
                turns = std::pow(theta, -2.0 * (double)i / 128.0) / (scale * kTwoPi);
            }
            const float hi = (float)turns;
            const float lo = (float)(turns - (double)hi);
            out_hl[i * 2 + 0] = hi;
            out_hl[i * 2 + 1] = lo;
        }
    }

    bool load(const std::string& pack_dir, std::string& err) {
        const std::string fpack_path = pack_dir + "/bus3.fpack";
        FILE* f = std::fopen(fpack_path.c_str(), "rb");
        if (!f) {
            err = "cannot open " + fpack_path;
            return false;
        }
        _fseeki64(f, 0, SEEK_END);
        const uint64_t file_bytes = (uint64_t)_ftelli64(f);
        _fseeki64(f, 0, SEEK_SET);
        if (file_bytes < sizeof(forge::fpack::Header)) {
            std::fclose(f);
            err = "truncated header";
            return false;
        }
        forge::fpack::Header hdr{};
        if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
            std::fclose(f);
            err = "header read failed";
            return false;
        }
        std::string json_meta((size_t)hdr.json_meta_bytes, '\0');
        if (std::fread(json_meta.data(), 1, json_meta.size(), f) != json_meta.size()) {
            std::fclose(f);
            err = "json directory read failed";
            return false;
        }
        const auto st = forge::fpack::validate_header(hdr, json_meta.data(), file_bytes);
        if (st != forge::fpack::VerifyStatus::Ok) {
            std::fclose(f);
            err = std::string("fpack validate_header failed: ") + std::string(forge::fpack::status_name(st));
            return false;
        }
        payload.resize((size_t)hdr.payload_bytes);
        _fseeki64(f, (long long)hdr.data_offset, SEEK_SET);
        if (std::fread(payload.data(), 1, payload.size(), f) != payload.size()) {
            std::fclose(f);
            err = "payload read failed";
            return false;
        }
        std::fclose(f);

        std::unordered_map<std::string, TensorSlice> dir;
        size_t pos = json_meta.find("\"tensors\":[");
        if (pos == std::string::npos) {
            err = "missing tensors array in fpack directory";
            return false;
        }
        while (true) {
            const size_t nk = json_meta.find("\"name\":\"", pos);
            if (nk == std::string::npos) break;
            const size_t ns = nk + 8;
            const size_t ne = json_meta.find('"', ns);
            if (ne == std::string::npos) break;
            const std::string tname = json_meta.substr(ns, ne - ns);
            uint64_t foff = 0, nb = 0;
            if (!extract_u64_after(json_meta, ne, "\"file_offset\":", foff) ||
                !extract_u64_after(json_meta, ne, "\"nbytes\":", nb)) {
                err = "malformed tensor entry for " + tname;
                return false;
            }
            if (foff < hdr.data_offset || (foff - hdr.data_offset) + nb > hdr.payload_bytes) {
                err = "out-of-bounds offset for " + tname;
                return false;
            }
            dir[tname] = TensorSlice{(size_t)(foff - hdr.data_offset), (size_t)nb};
            pos = ne + 1;
        }
        tensor_count = dir.size();

        auto req = [&](const std::string& nm, size_t expect_b, size_t& dst) -> bool {
            auto it = dir.find(nm);
            if (it == dir.end()) {
                err = "missing tensor " + nm;
                return false;
            }
            if (it->second.nbytes != expect_b) {
                err = "size mismatch on " + nm;
                return false;
            }
            dst = it->second.rel_offset;
            return true;
        };

        if (!req("token_embd.weight", 215040000u, token_embd)) return false;
        if (!req("output_norm.weight", 8192u, output_norm)) return false;
        if (!req("rope_freqs.weight", 256u, rope_freqs)) return false;

        std::vector<uint8_t> ir_raw;
        if (!read_all(pack_dir + "/model_ir.json", ir_raw)) {
            err = "cannot read model_ir.json";
            return false;
        }
        const std::string ir_str((const char*)ir_raw.data(), ir_raw.size());
        size_t ord_pos = ir_str.find("\"order\"");
        std::vector<std::string> order_tags;
        if (ord_pos != std::string::npos) {
            const size_t lb = ir_str.find('[', ord_pos);
            const size_t rb = ir_str.find(']', lb);
            size_t cur = lb;
            while (cur < rb) {
                const size_t q0 = ir_str.find('"', cur + 1);
                if (q0 == std::string::npos || q0 >= rb) break;
                const size_t q1 = ir_str.find('"', q0 + 1);
                order_tags.push_back(ir_str.substr(q0 + 1, q1 - q0 - 1));
                cur = q1;
            }
        }
        if ((int)order_tags.size() != kLayers) {
            err = "model_ir.json order length != 24";
            return false;
        }

        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerOffsets& lo = layers[l];
            if (!req(p + "attn_norm.weight", 8192u, lo.attn_norm)) return false;
            if (!req(p + "post_attention_norm.weight", 8192u, lo.post_attn_norm)) return false;
            if (!req(p + "ffn_norm.weight", 8192u, lo.ffn_norm)) return false;
            if (!req(p + "post_ffw_norm.weight", 8192u, lo.post_ffw_norm)) return false;
            if (!req(p + "ffn_gate.weight", 8847360u, lo.ffn_gate)) return false;
            if (!req(p + "ffn_up.weight", 8847360u, lo.ffn_up)) return false;
            if (!req(p + "ffn_down.weight", 8847360u, lo.ffn_down)) return false;

            const bool has_sconv = dir.find(p + "shortconv.in_proj.weight") != dir.end();
            lo.is_recr = has_sconv;
            lo.is_swa = (order_tags[(size_t)l].rfind("sliding", 0) == 0);
            if (has_sconv) {
                if (!req(p + "shortconv.in_proj.weight", 7077888u, lo.sconv_in)) return false;
                if (!req(p + "shortconv.conv.weight", 57344u, lo.sconv_conv)) return false;
                if (!req(p + "shortconv.out_proj.weight", 2359296u, lo.sconv_out)) return false;
            } else {
                if (!req(p + "attn_q.weight", 2359296u, lo.attn_q)) return false;
                if (!req(p + "attn_k.weight", 589824u, lo.attn_k)) return false;
                if (!req(p + "attn_v.weight", 589824u, lo.attn_v)) return false;
                if (!req(p + "attn_gate.weight", 18432u, lo.attn_gate)) return false;
                if (!req(p + "attn_q_norm.weight", 512u, lo.attn_q_norm)) return false;
                if (!req(p + "attn_k_norm.weight", 512u, lo.attn_k_norm)) return false;
                if (!req(p + "attn_output.weight", 2359296u, lo.attn_out)) return false;
            }
        }

        const float* rf_ptr = (const float*)(payload.data() + rope_freqs);
        build_rope_turns(1000000.0, rf_ptr, rope_global_turns_hl);
        build_rope_turns(10000.0, nullptr, rope_swa_turns_hl);
        return true;
    }
};

}
