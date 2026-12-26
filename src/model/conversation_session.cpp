// src/model/conversation_session.cpp - see conversation_session.hpp.
#include "model/conversation_session.hpp"

#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <utility>

namespace basalt::model {

namespace {

/// A parked layer's buffers in the order of ConversationCells::parts.
template <class Kv>
auto parts_of(Kv& k) { return std::array{&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled}; }

class Session final : public ModelSession {
public:
    Session(Conversation& c, std::string kv) : c_(c), kv_(std::move(kv)) {}

    Result prefill_chunk(const PrefillRequest& r) override {
        const Result read = read_chunk(r);
        c_.coming({});
        aside_at_[0] = aside_at_[1] = -1;   // whichever way the read ended, its copies are not checkpoints of the next one
        return read;
    }

    Result read_chunk(const PrefillRequest& r) {
        if (r.n_images > 0) return {Status::NotImplemented, "this runtime takes no images"};
        if (Result s = seek(r.pos, r.n_tokens); !s.ok()) return s;
        const auto hand_aside = [&] {   // the states set aside go to their checkpoints, the earlier first
            bool taken = true;
            for (const int i : aside_at_[0] <= aside_at_[1] ? std::array<int, 2>{0, 1} : std::array<int, 2>{1, 0}) {
                if (aside_at_[i] >= 0) taken = r.kept(aside_at_[i]) && taken;
                aside_at_[i] = -1;
            }
            return taken;
        };
        const int copies = std::clamp(c_.aside_copies(), 1, 2);
        static constexpr const char* kNotTaken = "a checkpoint inside the prompt was not taken";
        auto keep = r.keep.begin();
        c_.reading(r.n_tokens);
        c_.coming({r.tokens, static_cast<size_t>(r.n_tokens)});
        for (int at = 0; at < r.n_tokens;) {
            if (r.stop && r.stop()) break;
            const int n = c_.next_rows(r.n_tokens - at);
            const int64_t end = r.pos + at + n;
            // a copy for each: with one, a position reached while the last one leaves waits for the next chunk
            const int copy = aside_at_[0] < 0 ? 0 : aside_at_[1] < 0 && copies > 1 ? 1 : -1;
            const bool here = keep != r.keep.end() && *keep <= end && at + n < r.n_tokens && copy >= 0 && (at + n) % c_.checkpoint_rows() == 0 &&
                              !(c_.sets_aside() && copies < 2 && better_next(r, keep, at + n));
            while (here && keep != r.keep.end() && *keep <= end) ++keep;
            if (here && c_.sets_aside()) c_.aside(copy);
            if (!c_.feed(r.tokens + at, n, true)) return {Status::Error, c_.error()};
            if (!hand_aside()) return {Status::Error, kNotTaken};
            if (here && c_.sets_aside()) {
                aside_at_[copy] = end;
            } else if (here) {
                if (!c_.settle()) return {Status::Error, c_.error()};
                if (!r.kept(end)) return {Status::Error, kNotTaken};
            }
            if (r.row_logits && at + n > r.logits_from && !c_.settle()) return {Status::Error, c_.error()};
            for (int row = std::max(0, r.logits_from - at); r.row_logits && row < n; ++row) {
                std::vector<float> l;
                if (!c_.logits(row, l)) return {Status::Error, c_.error()};
                if (!r.row_logits(at + row, std::move(l))) return {Status::Error, "a prompt row's logits were not taken"};
            }
            at += n;
            if (r.progress) r.progress(at);
        }
        c_.coming({});
        if (!c_.settle()) return {Status::Error, c_.error()};
        return hand_aside() ? Result{} : Result{Status::Error, kNotTaken};
    }

    /// Whether the chunk after the one that ends at `at` should have the copy, which only every second end can: when a position is
    /// wanted there too and the ends left are odd in number. So the last end inside the read has one, and a chat edited near its
    /// end reads less again.
    bool better_next(const PrefillRequest& r, std::vector<int64_t>::const_iterator keep, int at) const {
        const int64_t end = r.pos + at, next = end + c_.next_rows(r.n_tokens - at);
        keep = std::upper_bound(keep, r.keep.end(), end);
        if (keep == r.keep.end() || *keep > next) return false;
        int ends = 0;
        for (int left = r.n_tokens - at; (left -= c_.next_rows(left)) > 0;) ++ends;
        return ends % 2 == 1;
    }

    bool checkpoints_in_read() const override { return true; }
    uint64_t weights_in_file() const override { return c_.weights_in_file(); }
    bool prefill_row_logits() const override { return true; }

    Result decode_window(const DecodeRequest& r) override {
        if (r.n_tokens < 1 || r.n_tokens > c_.lookup_rows())
            return {Status::NotImplemented, "this runtime decodes up to " + std::to_string(c_.lookup_rows()) + " tokens at a time"};
        if (Result s = seek(r.pos, r.n_tokens); !s.ok()) return s;
        if (!c_.feed(r.tokens, r.n_tokens, false)) return {Status::Error, c_.error()};
        window_from_ = r.pos;
        rows_.resize(static_cast<size_t>(r.n_tokens));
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
        return r.logits != nullptr ? copy_logits(r.n_tokens - 1, r.logits) : Result{};
    }

    std::string sampling_refusal(const kernels::SamplerParams& p) const override {
        return host_sampler_refusal(p);
    }

    bool slot_logit_bias() const override { return true; }   // bias_ is this session's own
    Result set_logit_bias(const float* bias) override {
        if (bias == nullptr) bias_.clear();
        else bias_.assign(bias, bias + c_.vocab());
        only_lowers_ = lowered_by(bias_.data(), static_cast<int>(bias_.size()), lowered_);
        return {};
    }

    Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (!has_row(row)) return no_row();
        return draw(row, allow_mask, bias != nullptr ? bias : bias_.empty() ? nullptr : bias_.data(), token);
    }

    Result copy_logits(int row, float* out) override {
        if (!has_row(row)) return no_row();
        const std::vector<float>* l = row_logits(row);
        if (l == nullptr) return {Status::Error, c_.error()};
        std::copy(l->begin(), l->end(), out);
        return {};
    }

    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (n < 1 || !has_row(row0) || !has_row(row0 + n - 1)) return no_row();
        for (int i = 0; i < n; ++i) {
            const std::vector<float>* l = row_logits(row0 + i);
            if (l == nullptr) return {Status::Error, c_.error()};
            logprobs_host(l->data(), static_cast<int>(l->size()), picks[i], top, out + i * kernels::kLogprobStride);
        }
        return {};
    }

    int max_window() const override { return c_.window_rows(); }
    int max_lookup_window() const override { return c_.lookup_rows(); }
    bool copy_drafts() const override { return c_.window_rows() > 1; }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (!c_.drafts()) return {Status::NotImplemented, "no drafter is loaded"};
        if (!c_.keep(pos)) return {Status::Error, c_.error()};
        anchor_ = anchor;
        n_drafts_ = std::min(n, c_.window_rows() - 1);
        return {};
    }

    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        const auto more = [&](int made, int of) { return !need || need(conf, made - 1, of); };
        return c_.draft(anchor_, std::min(n_drafts_, max_n), more, ids, conf, n) ? Result{} : Result{Status::Error, c_.error()};
    }

    Result decode_kept(ModelSession* const*, const int* kept, int) override {
        return c_.keep(window_from_ + kept[0]) ? Result{} : Result{Status::Error, c_.error()};
    }

    size_t running_bytes() const override {
        core::RunningState s;
        c_.running_state(s);
        return s.bytes();
    }
    Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        for (int i = 0; save && i < 2; ++i)
            if (pos == aside_at_[i]) {
                c_.aside_state(i, s);
                return {};
            }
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

    size_t cells_bytes(int64_t positions) const override {
        size_t n = 0;
        for (const ConversationCells& l : c_.cells(positions))
            for (const ConversationCells::Part& p : l.parts) n += p.bytes;
        return n;
    }
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        std::vector<ConversationCells> layers;
        if (Result r = settled_cells(positions, layers); !r.ok()) return r;
        kv.clear();
        for (ConversationCells& l : layers) {
            core::ConversationKv& to = kv.emplace_back(std::move(l.shape));
            const auto buffers = parts_of(to);
            for (size_t i = 0; i < buffers.size(); ++i) {
                buffers[i]->resize_for_overwrite(l.parts[i].bytes);
                if (!buffers[i]->visit(0, l.parts[i].bytes, [&](uint8_t* p, size_t n, size_t at) {
                        return c_.copy_cells(l.device, p, l.parts[i].at + at, n, true);
                    }))
                    return no_copy();
            }
        }
        return {};
    }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        std::vector<ConversationCells> layers;
        if (Result r = settled_cells(positions, layers); !r.ok()) return r;
        if (!same_shapes(layers, kv)) return other_cells();
        if (Result r = kv_back(positions); !r.ok()) return r;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
                if (parts_of(kv[i])[j]->size() < layers[i].parts[j].bytes) return other_cells();
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
                if (!parts_of(kv[i])[j]->visit(0, layers[i].parts[j].bytes, [&](const uint8_t* p, size_t n, size_t at) {
                        return c_.copy_cells(layers[i].device, layers[i].parts[j].at + at, p, n, false);
                    }))
                    return no_copy();
        return {};
    }
    /// The cells of a request's positions, asked before its read and before each of its windows: a runtime that lacks the
    /// room refuses the request and keeps what it held.
    Result kv_back(int64_t positions) override {
        if (c_.hold(positions)) return {};
        return {c_.refused() ? Status::Refused : Status::Error, c_.error()};
    }
    bool streams_cells() const override { return !c_.cells(1).empty(); }
    int64_t disk_row_cells() const override { return c_.pooled_cells(); }
    Result cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions) override {
        std::vector<ConversationCells> layers;
        if (Result r = settled_cells(positions, layers); !r.ok()) return r;
        kv.clear();
        for (const ConversationCells& l : layers) {
            core::ConversationKvSource& to = kv.emplace_back();
            to.format = l.shape.format;
            to.cells = l.shape.cells;
            to.heads = l.shape.heads;
            to.head_dim = l.shape.head_dim;
            to.page_size = l.shape.page_size;
            to.pooled_rows = l.shape.pooled_rows;
            to.idx_dim = l.shape.idx_dim;
            for (size_t j = 0; j < l.parts.size(); ++j) {
                to.parts[j].size = l.parts[j].bytes;
                to.parts[j].read = [this, device = l.device, from = l.parts[j].at](uint64_t at, uint8_t* p, uint64_t n) {
                    return c_.copy_cells(device, p, from + at, n, true);
                };
            }
        }
        return {};
    }
    Result restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv, int64_t positions) override {
        std::vector<ConversationCells> layers;
        if (Result r = settled_cells(positions, layers); !r.ok()) return r;
        if (!same_shapes(layers, shapes) || kv.layers() != layers.size()) return other_cells();
        if (Result r = kv_back(positions); !r.ok()) return r;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
                if (kv.bytes(i, static_cast<int>(j)) != layers[i].parts[j].bytes) return other_cells();
        std::string err;
        const auto sink = [&](size_t layer, int part, uint64_t at, const uint8_t* p, uint64_t n) {
            return c_.copy_cells(layers[layer].device, layers[layer].parts[static_cast<size_t>(part)].at + at, p, n, false);
        };
        return kv.read(sink, err) ? Result{} : Result{Status::Error, err.empty() ? no_copy().message : err};
    }

    ExpertCounts expert_counts() const override { return c_.expert_counts(); }
    std::vector<CardExperts> experts_by_card() const override { return c_.card_experts(); }
    double off_card_expert_share() const override { return c_.off_card_expert_share(); }
    std::vector<CardKv> kv_by_card() const override { return c_.card_kv(); }
    std::string info_words() const override {
        const WeightPlaces w = c_.weight_places();
        return "kv=" + kv_ + " chunk=" + std::to_string(c_.feed_rows()) + " experts_vram_bytes=" + std::to_string(w.experts_vram) +
               " experts_ram_bytes=" + std::to_string(w.experts_ram) + " experts_file_bytes=" + std::to_string(w.experts_file) +
               " trunk_host_bytes=" + std::to_string(w.trunk_host) + kHostSamplerLacks;
    }

private:
    static kernels::SamplerParams greedy() {
        kernels::SamplerParams p;
        p.greedy = true;
        return p;
    }
    static Result no_row() { return {Status::NotImplemented, "only the last window's logits are kept"}; }
    static Result no_copy() { return {Status::Error, "copying a parked conversation's cells failed"}; }
    static Result other_cells() { return {Status::Error, "a parked conversation has other cells"}; }
    static bool same_shapes(const std::vector<ConversationCells>& layers, const std::vector<core::ConversationKv>& kv) {
        return std::equal(layers.begin(), layers.end(), kv.begin(), kv.end(), [](const ConversationCells& l, const core::ConversationKv& k) {
            const core::ConversationKv& s = l.shape;
            return s.format == k.format && s.heads == k.heads && s.head_dim == k.head_dim && s.page_size == k.page_size && s.idx_dim == k.idx_dim;
        });
    }
    /// The cells below `positions` with no work of a prompt read left on its way to them.
    Result settled_cells(int64_t positions, std::vector<ConversationCells>& layers) {
        if (positions < 0 || positions > c_.max_context()) return {Status::Error, "positions past the context"};
        layers = c_.cells(positions);
        if (layers.empty()) return {Status::NotImplemented, "this runtime's conversations cannot be parked"};
        return c_.settle() ? Result{} : Result{Status::Error, c_.error()};
    }
    bool has_row(int row) const { return row >= 0 && row < static_cast<int>(rows_.size()); }

    /// A row's logits, fetched when first asked for; null on an error.
    const std::vector<float>* row_logits(int row) {
        std::vector<float>& l = rows_[static_cast<size_t>(row)];
        return !l.empty() || c_.logits(row, l) ? &l : nullptr;
    }

    Result seek(int64_t pos, int64_t n) {
        if (pos < 0 || pos + n > c_.max_context())
            return {Status::Refused, "the request runs past the context of " + std::to_string(c_.max_context()) + " tokens"};
        rows_.clear();
        const int64_t at = c_.position();
        if (pos == at) return {};
        if (pos > window_from_ && pos < at)   // the last window's tokens past it were dropped
            return c_.keep(pos) ? Result{} : Result{Status::Error, c_.error()};
        if (pos == 0) return c_.reset() ? Result{} : Result{Status::Error, c_.error()};
        return {Status::Error, "the request starts at position " + std::to_string(pos) + " but the state is at " + std::to_string(at)};
    }

    Result draw(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
        HostDraw d;
        d.bias = bias;
        if (bias == bias_.data() && only_lowers_) d.lowered = &lowered_;
        d.allow_mask = allow_mask;
        d.history = history_.empty() ? nullptr : history_.data() + row * history_len_;
        d.history_len = history_len_;
        kernels::SamplerParams p = params_;
        p.counter += static_cast<uint64_t>(row);
        std::string err;
        if (!draw_short(c_, row, p, d, token, err)) return {Status::Error, err};
        if (token >= 0) return {};
        const std::vector<float>* l = row_logits(row);
        if (l == nullptr) return {Status::Error, c_.error()};
        if (!sample_host(l->data(), static_cast<int>(c_.vocab()), p, d, token, err)) return {Status::Error, err};
        return {};
    }

    Conversation& c_;
    std::string kv_;
    int64_t aside_at_[2] = {-1, -1};         // the positions of the states the conversation set aside, by copy, not yet taken
    std::vector<float> bias_;
    std::vector<int32_t> lowered_;           // the ids bias_ lowers,
    bool only_lowers_ = false;               // if it raises none
    std::vector<std::vector<float>> rows_;   // the last window's logits, each empty until asked for
    int64_t window_from_ = 0;                // where the last window starts
    std::vector<int32_t> history_;           // of every row of the window
    int history_len_ = 0;
    int32_t anchor_ = -1;                    // what draft_end() drafts from
    int n_drafts_ = 0;
    kernels::SamplerParams params_;
};

}  // namespace

bool draw_short(Conversation& c, int row, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token, std::string& err) {
    token = -1;
    const int n = short_list_len(p, d, static_cast<int>(c.vocab()));
    if (n == 0) return true;
    ShortList list;
    const bool best = p.greedy && d.bias == nullptr && (d.history == nullptr || p.penalty_last_n <= 0);
    if ((best && !c.likeliest(row, token)) || (token < 0 && !c.shortlist(row, n, needs_sums(p) ? p.temperature : 0.0f, list))) {
        err = c.error();
        return false;
    }
    return list.ids.empty() || sample_short(list, p, d, token, err);
}

std::unique_ptr<ModelSession> make_conversation_session(Conversation& c, std::string kv) {
    return std::make_unique<Session>(c, std::move(kv));
}

}  // namespace basalt::model
