// src/model/conversation_session.cpp - see conversation_session.hpp.
#include "model/conversation_session.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "model/host_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <utility>

namespace basalt::model {

namespace {

class Session final : public ModelSession {
public:
    Session(Conversation& c, std::string kv) : c_(c), kv_(std::move(kv)) {}

    Result prefill_chunk(const PrefillRequest& r) override {
        if (r.n_images > 0) return {Status::NotImplemented, "this runtime takes no images"};
        if (Result s = seek(r.pos, r.n_tokens); !s.ok()) return s;
        for (int at = 0; at < r.n_tokens;) {
            if (r.stop && r.stop()) break;
            const int n = std::min(c_.feed_rows(), r.n_tokens - at);
            if (!c_.feed(r.tokens + at, n, true)) return {Status::Error, c_.error()};
            if (r.row_logits && at + n > r.logits_from && !c_.settle()) return {Status::Error, c_.error()};
            for (int row = std::max(0, r.logits_from - at); r.row_logits && row < n; ++row) {
                std::vector<float> l;
                if (!c_.logits(row, l)) return {Status::Error, c_.error()};
                if (!r.row_logits(at + row, std::move(l))) return {Status::Error, "a prompt row's logits were not taken"};
            }
            at += n;
            if (r.progress) r.progress(at);
        }
        return c_.settle() ? Result{} : Result{Status::Error, c_.error()};
    }

    bool prefill_row_logits() const override { return true; }

    Result decode_window(const DecodeRequest& r) override {
        if (r.n_tokens != 1 || r.drawn_drafts || r.tree_accepted != nullptr)
            return {Status::NotImplemented, "this runtime decodes one token at a time"};
        if (Result s = seek(r.pos, 1); !s.ok()) return s;
        if (!c_.feed(r.tokens, 1, false) || !c_.logits(0, logits_)) return {Status::Error, c_.error()};
        params_ = r.sampling != nullptr ? *r.sampling : greedy();
        history_.clear();
        if (r.history != nullptr) history_.assign(r.history, r.history + r.history_len);
        int32_t token = -1;
        if (Result s = draw(nullptr, bias_.empty() ? nullptr : bias_.data(), token); !s.ok()) return s;
        if (r.next_token != nullptr) *r.next_token = token;
        if (r.row_tokens != nullptr) *r.row_tokens = token;
        if (r.logits != nullptr) std::copy(logits_.begin(), logits_.end(), r.logits);
        return {};
    }

    Result set_logit_bias(const float* bias) override {
        if (bias == nullptr) bias_.clear();
        else bias_.assign(bias, bias + c_.vocab());
        return {};
    }

    Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (row != 0 || logits_.empty()) return no_row();
        return draw(allow_mask, bias != nullptr ? bias : bias_.empty() ? nullptr : bias_.data(), token);
    }

    Result copy_logits(int row, float* out) override {
        if (row != 0 || logits_.empty()) return no_row();
        std::copy(logits_.begin(), logits_.end(), out);
        return {};
    }

    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 != 0 || n != 1 || logits_.empty()) return no_row();
        const float peak = *std::max_element(logits_.begin(), logits_.end());
        double sum = 0.0;
        for (const float l : logits_) sum += std::exp(static_cast<double>(l) - peak);
        const float norm = static_cast<float>(peak + std::log(sum));
        out[0] = logits_[static_cast<size_t>(picks[0])] - norm;
        out[1] = norm;
        top = std::min(top, kernels::kLogprobMaxTop);
        std::vector<int32_t> ids(logits_.size());
        std::iota(ids.begin(), ids.end(), 0);
        const int listed = std::min<int>(top, static_cast<int>(ids.size()));
        std::partial_sort(ids.begin(), ids.begin() + listed, ids.end(), [&](int32_t a, int32_t b) {
            const float la = logits_[static_cast<size_t>(a)], lb = logits_[static_cast<size_t>(b)];
            return la != lb ? la > lb : a < b;
        });
        for (int j = 0; j < top; ++j) {
            const int32_t id = j < listed ? ids[static_cast<size_t>(j)] : -1;
            std::memcpy(out + 2 + 2 * j, &id, sizeof id);
            out[3 + 2 * j] = id >= 0 ? logits_[static_cast<size_t>(id)] - norm : -INFINITY;
        }
        return {};
    }

    size_t running_bytes() const override {
        core::RunningState s;
        c_.running_state(s);
        return s.bytes();
    }
    Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        if (save && pos != c_.position())
            return {Status::Refused, "the state is at position " + std::to_string(c_.position()) + ", not " + std::to_string(pos)};
        c_.running_state(s);
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t*) override {
        c_.restored(pos);
        return {};
    }
    Result set_history(const int32_t* tokens, int64_t n) override {
        c_.set_history(tokens, n);
        return {};
    }

    ExpertCounts expert_counts() const override { return c_.expert_counts(); }
    std::vector<CardExperts> experts_by_card() const override { return c_.card_experts(); }
    std::vector<CardKv> kv_by_card() const override { return c_.card_kv(); }
    std::string info_words() const override { return "kv=" + kv_; }

private:
    static kernels::SamplerParams greedy() {
        kernels::SamplerParams p;
        p.greedy = true;
        return p;
    }
    static Result no_row() { return {Status::NotImplemented, "only the last decoded row's logits are kept"}; }

    Result seek(int64_t pos, int64_t n) {
        if (pos < 0 || pos + n > c_.max_context())
            return {Status::Refused, "the request runs past the context of " + std::to_string(c_.max_context()) + " tokens"};
        logits_.clear();
        if (pos == c_.position()) return {};
        if (pos == 0) return c_.reset() ? Result{} : Result{Status::Error, c_.error()};
        return {Status::Error, "the request starts at position " + std::to_string(pos) + " but the state is at " +
                                   std::to_string(c_.position())};
    }

    Result draw(const uint32_t* allow_mask, const float* bias, int32_t& token) {
        HostDraw d;
        d.bias = bias;
        d.allow_mask = allow_mask;
        d.history = history_.empty() ? nullptr : history_.data();
        d.history_len = static_cast<int>(history_.size());
        std::string err;
        if (!sample_host(logits_.data(), static_cast<int>(c_.vocab()), params_, d, token, err)) return {Status::Error, err};
        return {};
    }

    Conversation& c_;
    std::string kv_;
    std::vector<float> logits_, bias_;
    std::vector<int32_t> history_;
    kernels::SamplerParams params_;
};

}  // namespace

std::unique_ptr<ModelSession> make_conversation_session(Conversation& c, std::string kv) {
    return std::make_unique<Session>(c, std::move(kv));
}

}  // namespace basalt::model
