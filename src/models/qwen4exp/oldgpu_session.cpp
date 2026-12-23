// src/models/qwen4exp/oldgpu_session.cpp - see oldgpu_session.hpp.
#include "models/qwen4exp/oldgpu_session.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"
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
        if (r.n_tokens != 1 || r.drawn_drafts || r.tree_accepted != nullptr)
            return {Status::NotImplemented, "the old-GPU Qwen4 runtime decodes one token at a time"};
        const core::OnDevice on(c_.device());
        if (Result s = seek(r.pos, 1); !s.ok()) return s;
        if (!c_.feed(r.tokens, 1, false) || !c_.logits(logits_, 1)) return {Status::Error, c_.error()};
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
