#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "../sched/scheduler.hpp"

namespace forge::exec {

using Token = forge::sched::Token;

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float softcap = 0.0f;
    uint64_t seed = 0;
    uint64_t stream = 0;
    bool shared_noise = false;
};

inline float apply_softcap(float x, float cap) {
    if (cap <= 0.0f) return x;
    return cap * std::tanh(x / cap);
}

inline void apply_repetition_penalty(std::vector<float>& logits, std::span<const Token> history, float penalty) {
    if (penalty == 1.0f || history.empty()) return;
    const int vocab = int(logits.size());
    for (Token t : history) {
        if (t < 0 || t >= vocab) continue;
        float& v = logits[size_t(t)];
        v = v > 0.0f ? v / penalty : v * penalty;
    }
}

class Sampler {
  public:
    static Token argmax(std::span<const float> logits) {
        if (logits.empty()) throw std::invalid_argument("empty logits");
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < int(logits.size()); ++i) {
            if (logits[size_t(i)] > best_v) {
                best_v = logits[size_t(i)];
                best = i;
            }
        }
        return best;
    }

    static std::vector<float> distribution(std::span<const float> raw_logits, const SamplingParams& p, std::span<const Token> history = {}) {
        const int vocab = int(raw_logits.size());
        if (vocab <= 0) throw std::invalid_argument("empty logits");
        std::vector<float> logits(raw_logits.begin(), raw_logits.end());
        if (p.softcap > 0.0f) {
            for (float& v : logits) v = apply_softcap(v, p.softcap);
        }
        if (p.repetition_penalty != 1.0f) {
            apply_repetition_penalty(logits, history, p.repetition_penalty);
        }
        std::vector<float> probs(size_t(vocab), 0.0f);
        if (p.temperature <= 0.0f || p.top_k == 1) {
            probs[size_t(argmax(logits))] = 1.0f;
            return probs;
        }
        const float inv_t = 1.0f / p.temperature;
        struct Cand {
            float val;
            int id;
        };
        std::vector<Cand> cands;
        cands.reserve(size_t(vocab));
        for (int i = 0; i < vocab; ++i) {
            const float v = logits[size_t(i)] * inv_t;
            if (std::isfinite(v)) cands.push_back({v, i});
        }
        if (cands.empty()) {
            probs[0] = 1.0f;
            return probs;
        }
        const auto by_val = [](const Cand& a, const Cand& b) {
            return a.val != b.val ? a.val > b.val : a.id < b.id;
        };
        if (p.top_k > 0 && p.top_k < int(cands.size())) {
            std::partial_sort(cands.begin(), cands.begin() + p.top_k, cands.end(), by_val);
            cands.resize(size_t(p.top_k));
        } else {
            std::sort(cands.begin(), cands.end(), by_val);
        }
        const float max_v = cands[0].val;
        std::vector<double> w(cands.size(), 0.0);
        double sum = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            w[i] = std::exp(double(cands[i].val - max_v));
            sum += w[i];
        }
        if (sum <= 0.0 || !std::isfinite(sum)) {
            probs[size_t(cands[0].id)] = 1.0f;
            return probs;
        }
        for (double& x : w) x /= sum;

        size_t keep = cands.size();
        if (p.min_p > 0.0f) {
            const double thresh = double(p.min_p) * w[0];
            size_t k = 1;
            while (k < keep && w[k] >= thresh) ++k;
            keep = k;
        }
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            double cum = 0.0;
            size_t k = 0;
            while (k < keep) {
                cum += w[k++];
                if (cum >= double(p.top_p)) break;
            }
            keep = std::max<size_t>(1, k);
        }
        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += w[i];
        const double inv_sum = 1.0 / kept_sum;
        for (size_t i = 0; i < keep; ++i) probs[size_t(cands[i].id)] = float(w[i] * inv_sum);
        return probs;
    }

    static Token sample_from_probs(std::span<const float> probs, double u) {
        if (probs.empty()) throw std::invalid_argument("empty probs");
        const double target = std::clamp(u, 0.0, std::nextafter(1.0, 0.0));
        double cum = 0.0;
        int last_nz = 0;
        for (int i = 0; i < int(probs.size()); ++i) {
            const float p = probs[size_t(i)];
            if (p > 0.0f) {
                last_nz = i;
                cum += double(p);
                if (cum > target) return i;
            }
        }
        return last_nz;
    }

    static Token noisiest(std::span<const float> probs, uint64_t seed, uint64_t position) {
        int best = 0;
        double top = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < int(probs.size()); ++i) {
            if (probs[size_t(i)] <= 0.0f) continue;
            const double v = std::log(double(probs[size_t(i)])) + double(forge::sched::gumbel(seed, uint32_t(position), uint32_t(i)));
            if (v > top) {
                top = v;
                best = i;
            }
        }
        return best;
    }

    static Token sample(std::span<const float> raw_logits, const SamplingParams& p, uint64_t position, std::span<const Token> history = {}) {
        if (p.temperature <= 0.0f || p.top_k == 1) {
            if (p.softcap <= 0.0f && p.repetition_penalty == 1.0f) return argmax(raw_logits);
            std::vector<float> logits(raw_logits.begin(), raw_logits.end());
            if (p.softcap > 0.0f) {
                for (float& v : logits) v = apply_softcap(v, p.softcap);
            }
            if (p.repetition_penalty != 1.0f) apply_repetition_penalty(logits, history, p.repetition_penalty);
            return argmax(logits);
        }
        const std::vector<float> probs = distribution(raw_logits, p, history);
        if (p.shared_noise) return noisiest(probs, p.seed, position);
        const double u = forge::sched::uniform(p.seed, position, p.stream);
        return sample_from_probs(probs, u);
    }

    static Token sample_topk(const int32_t* ids, const float* vals, int count, const SamplingParams& p, uint64_t position) {
        if (count <= 0) throw std::invalid_argument("empty topk candidates");
        if (p.temperature <= 0.0f || p.top_k == 1) {
            int best = 0;
            for (int i = 1; i < count; ++i) {
                if (vals[i] > vals[best] || (vals[i] == vals[best] && ids[i] < ids[best])) best = i;
            }
            return ids[best];
        }
        struct Cand {
            float val;
            int id;
        };
        const float inv_t = 1.0f / p.temperature;
        Cand cands[256];
        int n = 0;
        for (int i = 0; i < count && i < 256; ++i) {
            const float lv = p.softcap > 0.0f ? apply_softcap(vals[i], p.softcap) : vals[i];
            const float v = lv * inv_t;
            if (std::isfinite(v)) cands[n++] = {v, ids[i]};
        }
        if (n == 0) return ids[0];
        std::sort(cands, cands + n, [](const Cand& a, const Cand& b) {
            return a.val != b.val ? a.val > b.val : a.id < b.id;
        });
        if (p.top_k > 0 && p.top_k < n) n = p.top_k;
        const float max_v = cands[0].val;
        double w[256];
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            w[i] = std::exp(double(cands[i].val - max_v));
            sum += w[i];
        }
        if (sum <= 0.0 || !std::isfinite(sum)) return cands[0].id;
        for (int i = 0; i < n; ++i) w[i] /= sum;
        int keep = n;
        if (p.min_p > 0.0f) {
            const double thresh = double(p.min_p) * w[0];
            int k = 1;
            while (k < keep && w[k] >= thresh) ++k;
            keep = k;
        }
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            double cum = 0.0;
            int k = 0;
            while (k < keep) {
                cum += w[k++];
                if (cum >= double(p.top_p)) break;
            }
            keep = std::max(1, k);
        }
        if (p.shared_noise) {
            int best = 0;
            float top = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < keep; ++i) {
                const float v = cands[i].val + forge::sched::gumbel(p.seed, uint32_t(position), uint32_t(cands[i].id));
                if (v > top) {
                    top = v;
                    best = i;
                }
            }
            return cands[best].id;
        }
        double kept_sum = 0.0;
        for (int i = 0; i < keep; ++i) kept_sum += w[i];
        const double inv_sum = 1.0 / kept_sum;
        struct ProbItem {
            int id;
            float p;
        };
        ProbItem kept_items[256];
        for (int i = 0; i < keep; ++i) kept_items[i] = {cands[i].id, float(w[i] * inv_sum)};
        std::sort(kept_items, kept_items + keep, [](const ProbItem& a, const ProbItem& b) { return a.id < b.id; });
        const double target = std::clamp(forge::sched::uniform(p.seed, position, p.stream), 0.0, std::nextafter(1.0, 0.0));
        double cum = 0.0;
        int last_id = kept_items[0].id;
        for (int i = 0; i < keep; ++i) {
            if (kept_items[i].p > 0.0f) {
                last_id = kept_items[i].id;
                cum += double(kept_items[i].p);
                if (cum > target) return last_id;
            }
        }
        return last_id;
    }

    static std::vector<std::pair<Token, double>> top_candidates(std::span<const float> raw_logits, const SamplingParams& p, int k) {
        const std::vector<float> probs = distribution(raw_logits, p);
        std::vector<std::pair<Token, double>> out;
        for (int i = 0; i < int(probs.size()); ++i) {
            if (probs[size_t(i)] > 0.0f) out.emplace_back(i, double(probs[size_t(i)]));
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
        if (k > 0 && int(out.size()) > k) out.resize(size_t(k));
        return out;
    }
};

}
