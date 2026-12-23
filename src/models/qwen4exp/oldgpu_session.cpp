// src/models/qwen4exp/oldgpu_session.cpp - see oldgpu_session.hpp.
#include "models/qwen4exp/oldgpu_session.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "models/qwen4exp/host_sampler.hpp"
#include "program/serve/session_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>

namespace basalt::models::qwen4exp::oldgpu {

namespace {

using model::Result;
using model::Status;

class Session final : public model::ModelSession {
public:
    Session(Conversation& c, std::string kv) : c_(c), kv_(std::move(kv)) {}

    Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_images > 0) return {Status::NotImplemented, "the old-GPU Qwen4 runtime takes no images"};
        const core::OnDevice on(c_.device());
        if (Result s = seek(r.pos, r.n_tokens); !s.ok()) return s;
        for (int at = 0; at < r.n_tokens;) {
            if (r.stop && r.stop()) break;
            const int n = std::min(c_.feed_rows(), r.n_tokens - at);
            if (!c_.feed(r.tokens + at, n, true)) return {Status::Error, c_.error()};
            at += n;
            if (r.progress) r.progress(at);
        }
        if (!c_.settle()) return {Status::Error, c_.error()};
        return {};
    }

    Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens < 1 || r.n_tokens > c_.window_rows())
            return {Status::NotImplemented, "the old-GPU Qwen4 runtime decodes up to " + std::to_string(c_.window_rows()) + " tokens at a time"};
        const core::OnDevice on(c_.device());
        if (Result s = seek(r.pos, r.n_tokens); !s.ok()) return s;
        if (!c_.feed(r.tokens, r.n_tokens, false) || !c_.logits(r.n_tokens, best_)) return {Status::Error, c_.error()};
        window_rows_ = rows_ = r.n_tokens;
        params_ = r.sampling != nullptr ? *r.sampling : greedy();
        history_.clear();
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (r.history != nullptr) history_.assign(r.history, r.history + r.n_tokens * r.history_len);
        for (int row = 0; row < r.n_tokens; ++row) {
            int32_t token = -1;
            if (Result s = draw(row, nullptr, bias_.empty() ? nullptr : bias_.data(), token); !s.ok()) return s;
            if (r.next_token != nullptr) *r.next_token = token;
            if (r.row_tokens != nullptr) r.row_tokens[row] = token;
        }
        if (r.logits != nullptr) return copy_logits(r.n_tokens - 1, r.logits);
        return {};
    }

    Result set_logit_bias(const float* bias) override {
        if (bias == nullptr) bias_.clear();
        else bias_.assign(bias, bias + c_.vocab());
        return {};
    }

    Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (!has_row(row)) return no_row();
        return draw(row, allow_mask, bias != nullptr ? bias : bias_.empty() ? nullptr : bias_.data(), token);
    }

    Result copy_logits(int row, float* out) override {
        if (!has_row(row)) return no_row();
        const float* all = c_.host_logits();
        if (all == nullptr) return {Status::Error, c_.error()};
        std::copy_n(all + row * c_.vocab(), c_.vocab(), out);
        return {};
    }

    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (n < 1 || !has_row(row0) || !has_row(row0 + n - 1)) return no_row();
        const float* all = c_.host_logits();
        if (all == nullptr) return {Status::Error, c_.error()};
        for (int t = 0; t < n; ++t) logprobs(all + (row0 + t) * c_.vocab(), picks[t], top, out + t * kernels::kLogprobStride);
        return {};
    }

    int max_window() const override { return c_.window_rows(); }
    bool copy_drafts() const override { return c_.window_rows() > 1; }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (!c_.drafts()) return {Status::NotImplemented, "no draft layer is loaded"};
        const core::OnDevice on(c_.device());
        if (!c_.keep(pos)) return {Status::Error, c_.error()};
        anchor_ = anchor;
        n_drafts_ = std::min(n, c_.window_rows() - 1);
        return {};
    }

    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        const core::OnDevice on(c_.device());
        const int most = std::min(n_drafts_, max_n);
        const auto more = [&](int made, int of) { return !need || need(conf, made - 1, of); };
        return c_.draft(anchor_, most, more, ids, conf, n) ? Result{} : Result{Status::Error, c_.error()};
    }

    Result decode_kept(ModelSession* const*, const int* kept, int) override {
        const core::OnDevice on(c_.device());
        return c_.keep(c_.position() - static_cast<int64_t>(window_rows_) + kept[0]) ? Result{} : Result{Status::Error, c_.error()};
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
    static Result no_row() { return {Status::NotImplemented, "only the last window's logits are kept"}; }
    bool has_row(int row) const { return row >= 0 && row < rows_; }

    /// The pick's log probability and the row's likeliest tokens (basalt/kernels/logprobs.hpp).
    void logprobs(const float* logits, int32_t pick, int top, float* out) const {
        const float peak = *std::max_element(logits, logits + c_.vocab());
        double sum = 0.0;
        for (int64_t i = 0; i < c_.vocab(); ++i) sum += std::exp(static_cast<double>(logits[i]) - peak);
        const float norm = static_cast<float>(peak + std::log(sum));
        out[0] = logits[pick] - norm;
        out[1] = norm;
        top = std::min(top, kernels::kLogprobMaxTop);
        std::vector<int32_t> ids(static_cast<size_t>(c_.vocab()));
        std::iota(ids.begin(), ids.end(), 0);
        const int listed = std::min<int>(top, static_cast<int>(ids.size()));
        std::partial_sort(ids.begin(), ids.begin() + listed, ids.end(), [&](int32_t a, int32_t b) {
            const float la = logits[a], lb = logits[b];
            return la != lb ? la > lb : a < b;
        });
        for (int j = 0; j < top; ++j) {
            const int32_t id = j < listed ? ids[static_cast<size_t>(j)] : -1;
            std::memcpy(out + 2 + 2 * j, &id, sizeof id);
            out[3 + 2 * j] = id >= 0 ? logits[id] - norm : -INFINITY;
        }
    }

    Result seek(int64_t pos, int64_t n) {
        if (pos < 0 || pos + n > c_.max_context())
            return {Status::Refused, "the request runs past the context of " + std::to_string(c_.max_context()) + " tokens"};
        rows_ = 0;
        if (pos == c_.position()) return {};
        if (pos > 0 && pos < c_.position() && pos > c_.position() - window_rows_)   // the last window's rows past it were dropped
            return c_.keep(pos) ? Result{} : Result{Status::Error, c_.error()};
        if (pos == 0) return c_.reset() ? Result{} : Result{Status::Error, c_.error()};
        return {Status::Error, "the request starts at position " + std::to_string(pos) + " but the state is at " +
                                   std::to_string(c_.position())};
    }

    Result draw(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
        HostDraw d;
        d.bias = bias;
        d.allow_mask = allow_mask;
        d.history = history_.empty() ? nullptr : history_.data() + row * history_len_;
        d.history_len = history_len_;
        kernels::SamplerParams p = params_;
        p.counter += static_cast<uint64_t>(row);
        if (p.greedy && bias == nullptr && allow_mask == nullptr && (d.history == nullptr || p.penalty_last_n <= 0)) {
            token = best_[row];
            return {};
        }
        const float* all = c_.host_logits();
        if (all == nullptr) return {Status::Error, c_.error()};
        std::string err;
        if (!sample_host(all + row * c_.vocab(), static_cast<int>(c_.vocab()), p, d, token, err)) return {Status::Error, err};
        return {};
    }

    Conversation& c_;
    std::string kv_;
    std::vector<float> bias_;
    int32_t best_[backend_ext::kRowTokens] = {};
    int rows_ = 0;                   // rows whose logits the runtime holds
    std::vector<int32_t> history_;   // of every row of the window
    int history_len_ = 0, window_rows_ = 0;
    int32_t anchor_ = -1;            // what draft_end() drafts from
    int n_drafts_ = 0;
    kernels::SamplerParams params_;
};

/// The runtime loaded the model already, so there is nothing to plan or attach.
class ServedModel final : public model::LoadedModel {
public:
    ServedModel(const core::ModelGeometry& gm, int64_t n_vocab) {
        desc_.arch = "qwen4exp";
        desc_.n_layers = gm.n_layers;
        desc_.n_embd = gm.n_embd;
        desc_.n_vocab = n_vocab;
        desc_.n_expert = gm.n_expert;
        desc_.n_expert_used = gm.n_expert_used;
        desc_.n_ff_exp = gm.n_ff;
    }
    const model::ModelDesc& desc() const override { return desc_; }
    Result plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        return {Status::Error, "qwen4exp starts through its own load"};
    }
    Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        return {Status::Error, "qwen4exp starts through its own load"};
    }

private:
    model::ModelDesc desc_;
};

}  // namespace

int serve(Options& o, core::ModelFile& file, const core::ModelGeometry& gm, Conversation& c) {
    const model::ModelAdapter* adapter = model::find_adapter("qwen4exp");
    if (adapter == nullptr) {
        basalt::log::error("basalt serve", "the qwen4exp adapter is not registered");
        return 1;
    }
    model::Started started;
    started.model = std::make_unique<ServedModel>(gm, c.vocab());
    started.sessions.push_back(std::make_unique<Session>(c, o.kv.empty() ? "fp16" : o.kv));
    return program::serve::run_session(o, file, *adapter, started);
}

}  // namespace basalt::models::qwen4exp::oldgpu
