#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../sched/kv_cache.hpp"
#include "sampler.hpp"

namespace forge::exec {

using forge::sched::DraftProposal;
using forge::sched::ModelKVCache;
using forge::sched::Token;
using forge::sched::Tokens;
using forge::sched::VerifyResult;

struct SpecConfig {
    int max_rows = 16;
    int copy_match = 8;
    int copy_least = 4;
    bool use_copy_draft = true;
};

struct SpecStats {
    int64_t passes = 0;
    int64_t rows_evaluated = 0;
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t rollbacks = 0;
    int64_t wrapped_rollbacks = 0;

    double acceptance_rate() const {
        return drafted > 0 ? double(accepted) / double(drafted) : 0.0;
    }
};

class SpecDecoder {
  public:
    explicit SpecDecoder(SpecConfig cfg = {}) : cfg_(cfg) {}

    const SpecConfig& config() const { return cfg_; }
    const SpecStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }
    void record_external(int rows, int drafted_n, int accepted_n, bool had_rejection, int64_t wrapped_delta) {
        ++stats_.passes;
        stats_.rows_evaluated += rows;
        stats_.drafted += drafted_n;
        stats_.accepted += accepted_n;
        if (had_rejection) ++stats_.rollbacks;
        stats_.wrapped_rollbacks += wrapped_delta;
    }

    template <class EvalRowsFn>
    VerifyResult step(
        ModelKVCache& kv,
        const Tokens& context,
        Token anchor,
        const DraftProposal& draft,
        const SamplingParams& sampling,
        int room,
        const Tokens& stops,
        EvalRowsFn&& eval_rows) {
        draft.check();
        const int rows = draft.rows();
        if (rows < 1 || rows > cfg_.max_rows) throw std::invalid_argument("draft rows outside [1, max_rows]");
        const int base_pos = int(context.size());

        std::vector<Token> row_tokens(static_cast<size_t>(rows));
        std::vector<int> row_pos(static_cast<size_t>(rows));
        std::vector<int> depths = draft.depths();
        row_tokens[0] = anchor;
        row_pos[0] = base_pos;
        for (int i = 0; i < int(draft.tokens.size()); ++i) {
            row_tokens[size_t(i + 1)] = draft.tokens[size_t(i)];
            row_pos[size_t(i + 1)] = base_pos + depths[size_t(i + 1)];
        }

        const int64_t wrapped_before = kv.wrapped_rollbacks();
        kv.begin_draft(base_pos);
        std::vector<std::vector<float>> logits;
        try {
            logits = eval_rows(kv, row_tokens, row_pos, draft.parents);
        } catch (...) {
            kv.rollback_draft();
            throw;
        }
        if (int(logits.size()) != rows) {
            kv.rollback_draft();
            throw std::logic_error("eval_rows returned wrong row count");
        }

        VerifyResult res = forge::sched::verify(
            draft,
            [&](int row, int next_pos) -> Token {
                return Sampler::sample(logits[size_t(row)], sampling, uint64_t(next_pos));
            },
            base_pos,
            room,
            stops);

        const int drafted_n = int(draft.tokens.size());
        const int accepted_n = std::max(0, int(res.path.size()) - 1);
        const bool had_rejection = accepted_n < drafted_n;

        kv.commit_draft(res.path);

        ++stats_.passes;
        stats_.rows_evaluated += rows;
        stats_.drafted += drafted_n;
        stats_.accepted += accepted_n;
        if (had_rejection) ++stats_.rollbacks;
        stats_.wrapped_rollbacks += (kv.wrapped_rollbacks() - wrapped_before);
        return res;
    }

    DraftProposal propose_copy(
        const forge::sched::CopyIndex& ctx_index,
        const forge::sched::CopyIndex* source_index,
        int max_draft,
        std::optional<Token> anchor = std::nullopt) const {
        if (!cfg_.use_copy_draft || max_draft < 1) return {};
        const int cap = std::min(max_draft, cfg_.max_rows - 1);
        Tokens tail_buf;
        const Tokens* tail = &ctx_index.text;
        if (anchor.has_value()) {
            const size_t keep = std::min<size_t>(ctx_index.text.size(), 63u);
            tail_buf.reserve(keep + 1u);
            tail_buf.insert(tail_buf.end(), ctx_index.text.end() - std::ptrdiff_t(keep), ctx_index.text.end());
            tail_buf.push_back(*anchor);
            tail = &tail_buf;
        }
        forge::sched::Copied found = ctx_index.follow(*tail, cap);
        if (source_index) {
            forge::sched::Copied read = source_index->follow(*tail, cap);
            if (std::pair(read.matched, read.tokens.size()) > std::pair(found.matched, found.tokens.size())) {
                found = std::move(read);
            }
        }
        found.tokens.erase(std::find_if(found.tokens.begin(), found.tokens.end(), [](Token t) { return t < 0; }), found.tokens.end());
        if (found.matched < cfg_.copy_match || int(found.tokens.size()) < std::min(cfg_.copy_least, cap)) {
            return {};
        }
        return DraftProposal::copied(found);
    }

  private:
    SpecConfig cfg_;
    SpecStats stats_;
};

}
