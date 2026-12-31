// src/model/conversation_session.cpp - see conversation_session.hpp.
#include "model/conversation_session.hpp"

#include "model/conversation_slots.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/core/prompt_weights.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
    Session(Conversation& c, std::string kv, ConversationSlots* slots = nullptr, int slot = 0) : c_(c), slots_(slots), slot_(slot), kv_(std::move(kv)) {}

    Result prefill_chunk(const PrefillRequest& r) override {
        // the first yes stands for this read: a layer that heard it has stopped, whatever the caller answers next
        std::atomic<bool> told{false};
        const std::function<bool()> stop = [&] { return told || (r.stop && r.stop() && (told = true)); };
        if (r.stop) c_.stop_when(stop);
        Result read = read_chunk(r, stop);
        const bool ended = read.status == Status::Error && told;   // (a refused read has moved nothing)
        if (ended) lost_ = true;   // whatever else was found: it may be inside a chunk
        if (ended && c_.error() == kReadStopped) {   // as at a chunk's end: the caller sees its own stop
            read = c_.settle() || c_.error() == kReadStopped ? Result{} : Result{Status::Error, c_.error()};   // a card's own fault stays one
        }
        if (!read.ok()) (void) c_.settle();   // another card may still be asking
        if (r.stop) c_.stop_when(nullptr);
        c_.coming({});
        aside_at_[0] = aside_at_[1] = -1;   // whichever way the read ended, its copies are not checkpoints of the next one
        return read;
    }

    Result read_chunk(const PrefillRequest& r, const std::function<bool()>& stop) {
        if (r.n_images > 0 && !c_.takes_pictures()) return {Status::NotImplemented, "this runtime takes no images"};
        if (Result s = seek(r.pos, r.n_tokens); !s.ok()) return s;
        // the read's pictures, until it returns whichever way
        struct Named {
            Conversation& c;
            ~Named() { c.pictures({}); }
        } named{c_};
        if (r.n_images > 0) c_.pictures({r.images, static_cast<size_t>(r.n_images)});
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
        c_.reading(r.n_tokens, std::max<int64_t>(r.n_tokens, r.piece_tokens) > Conversation::kExactRows);
        c_.coming({r.tokens, static_cast<size_t>(r.n_tokens)});
        for (int at = 0; at < r.n_tokens;) {
            if (stop()) break;
            const int n = c_.next_rows(r.n_tokens - at);
            const int64_t end = r.pos + at + n;
            // a copy for each: with one, a position reached while the last one leaves waits for the next chunk
            const int copy = aside_at_[0] < 0 ? 0 : aside_at_[1] < 0 && copies > 1 ? 1 : -1;
            const bool here = keep != r.keep.end() && *keep <= end && at + n < r.n_tokens && copy >= 0 && (at + n) % c_.checkpoint_rows() == 0 &&
                              !(c_.sets_aside() && copies < 2 && better_next(r, keep, at + n));
            while (here && keep != r.keep.end() && *keep <= end) ++keep;
            if (here && c_.sets_aside()) c_.aside(copy);
            as_kept_ = std::min(as_kept_, r.pos + at);
            if (!(r.row_logits && at + n > r.logits_from)) c_.no_logits();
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

    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) override {
        if (!c_.takes_pictures()) return {Status::NotImplemented, "this runtime takes no images"};
        return c_.encode_picture(data, bytes, rows, n_rows, grid) ? Result{} : Result{Status::Error, c_.error()};
    }
    bool reads_patches() const override { return c_.takes_pictures() && c_.reads_patches(); }
    Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override {
        if (!reads_patches()) return {Status::NotImplemented, "this model reads no video"};
        return c_.encode_patches(patches, w, h, rows) ? Result{} : Result{Status::Error, c_.error()};
    }
    bool reads_video() const override { return c_.takes_pictures() && c_.reads_video(); }
    Result encode_video(const std::string& path, double fps, int max_frames, const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                        ImageGrid& grid, std::vector<double>& times) override {
        if (!reads_video()) return {Status::NotImplemented, "this model reads no video"};
        return c_.encode_video(path, fps, max_frames, group, groups, grid, times) ? Result{} : Result{Status::Error, c_.error()};
    }
    void images_done() override { c_.pictures_done(); }
    /// A picture's rows alone: a read of its positions, which hold the picture's token.
    Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid, const PrefillCallbacks& calls) override {
        if (!c_.takes_pictures()) return {Status::NotImplemented, "this runtime takes no images"};
        const std::vector<int32_t> pads(static_cast<size_t>(std::max(n_rows, 0)), c_.picture_token());
        const PrefillImageSpan span{pos, rows, n_rows, grid};
        PrefillRequest r;
        static_cast<PrefillCallbacks&>(r) = calls;
        r.tokens = pads.data();
        r.n_tokens = n_rows;
        r.pos = pos;
        r.total_tokens = n_rows;
        r.more = true;
        r.images = &span;
        r.n_images = 1;
        return prefill_chunk(r);
    }

    bool checkpoints_in_read() const override { return true; }
    uint64_t weights_in_file() const override { return c_.weights_in_file(); }
    bool prefill_row_logits() const override { return true; }

    Result decode_window(const DecodeRequest& r) override {
        if (Result s = window_begin(r); !s.ok()) return s;
        if (!c_.feed(r.tokens, r.n_tokens, false)) return {Status::Error, c_.error()};
        return window_end(r);
    }

    /// The windows of several conversations of one runtime in one pass, where it has one; else each in its turn.
    Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        if (slots_ == nullptr || slots_->slots_rows() <= 0 || n < 2) return ModelSession::decode_batch(sessions, reqs, n);
        for (int i = 0; i < n; ++i)   // a window longer than a pass takes of one conversation (forced rows): each in its turn
            if (reqs[i].n_tokens > slots_->chat_rows()) return ModelSession::decode_batch(sessions, reqs, n);
        std::vector<SlotRows> rows;
        for (int i = 0; i < n; ++i) {
            Session& s = static_cast<Session&>(*sessions[i]);   // sessions of one model: all are of this class and runtime
            if (Result began = s.window_begin(reqs[i]); !began.ok()) return began;
            rows.push_back({s.slot_, reqs[i].tokens, reqs[i].n_tokens});
        }
        if (!slots_->feed_slots(rows)) return {Status::Error, c_.error()};
        for (int i = 0; i < n; ++i)
            if (Result ended = static_cast<Session&>(*sessions[i]).window_end(reqs[i]); !ended.ok()) return ended;
        return {};
    }
    int batch_rows() const override { return slots_ != nullptr ? slots_->slots_rows() : 0; }
    int batch_session_rows() const override { return slots_ != nullptr && slots_->windows_in_turn() ? slots_->chat_rows() : 0; }
    /// Several conversations write as many rows each as a pass takes of one; one that writes alone has its whole window.
    int round_rows(int slots) const override {
        if (slots_ == nullptr) return 0;
        return slots >= 2 ? std::min(slots_->slots_rows(), slots * slots_->chat_rows()) : std::max(slots_->slots_rows(), c_.lookup_rows());
    }

    /// A window's place: the conversation stands where it starts.
    Result window_begin(const DecodeRequest& r) {
        if (r.n_tokens < 1 || r.n_tokens > c_.lookup_rows())
            return {Status::NotImplemented, "this runtime decodes up to " + std::to_string(c_.lookup_rows()) + " tokens at a time"};
        if (Result s = seek(r.pos, r.n_tokens); !s.ok()) return s;
        as_kept_ = std::min(as_kept_, r.pos);
        return {};
    }

    /// The window's tokens were fed: its rows' picks.
    Result window_end(const DecodeRequest& r) {
        window_from_ = r.pos;
        again_ = -1;
        rows_.assign(static_cast<size_t>(r.n_tokens), {});
        params_ = r.sampling != nullptr ? *r.sampling : greedy();
        history_.clear();
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (r.history != nullptr) history_.assign(r.history, r.history + r.n_tokens * r.history_len);
        for (int row = 0; row < r.n_tokens; ++row) {
            int32_t token = -1;
            if (Result s = draw(row, nullptr, bias_.empty() ? nullptr : bias_.data(), token); !s.ok()) return s;
            if (r.next_token != nullptr) *r.next_token = token;
            if (r.row_tokens != nullptr) r.row_tokens[row] = token;
            if (!logit_hash_) continue;
            const std::vector<float>* l = row_logits(row);
            if (l == nullptr) return {Status::Error, c_.error()};
            log::raw("LH %d %lld %016llx\n", slot_, static_cast<long long>(r.pos + row),
                     static_cast<unsigned long long>(core::fnv1a64(reinterpret_cast<const uint8_t*>(l->data()), l->size() * sizeof(float))));
        }
        if (c_.lookup_held() && r.n_tokens > c_.window_rows() && r.row_tokens != nullptr)
            if (Result s = end_of_copy(r); !s.ok()) return s;
        return r.logits != nullptr ? copy_logits(static_cast<int>(rows_.size()) - 1, r.logits) : Result{};
    }

    /// A window read as a prompt verifies copies; the token behind the last copy that holds is none. Its row is computed
    /// again as a single row and the pick drawn again from it, with the draw it had.
    Result end_of_copy(const DecodeRequest& r) {
        int held = 0;
        while (held < r.n_tokens - 1 && r.tokens[held + 1] == r.row_tokens[held]) ++held;
        if (held == r.n_tokens - 1 && r.copy_next >= 0 && r.row_tokens[held] == r.copy_next) return {};
        for (int row = 0; r.rows_wanted && row < held; ++row)
            if (row_logits(row) == nullptr) return {Status::Error, c_.error()};
        if (!c_.keep_exact(r.pos + held + 1)) return {Status::Error, c_.error()};
        rows_.resize(static_cast<size_t>(held) + 1);
        rows_.back().clear();
        again_ = held;
        if (r.rows_kept != nullptr) *r.rows_kept = held + 1;
        Result drawn = draw(held, nullptr, bias_.empty() ? nullptr : bias_.data(), r.row_tokens[held]);
        if (r.next_token != nullptr) *r.next_token = r.row_tokens[held];
        return drawn;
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
        return draw(row, allow_mask, bias != nullptr ? bias : bias_.empty() ? nullptr : bias_.data(), token,
                    core::redraw_counter(0, allow_mask != nullptr, bias != nullptr));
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
    int every_window_to() const override { return c_.every_window_to(); }
    int window_shape(double* check, double* rest, int n) const override { return c_.window_shape(check, rest, n); }
    int max_lookup_window() const override { return c_.lookup_rows(); }
    bool lookup_held() const override { return c_.lookup_held(); }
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

    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        for (int i = 0; i < n; ++i) {
            Session& s = static_cast<Session&>(*sessions[i]);
            if (!s.c_.keep(s.window_from_ + kept[i])) return {Status::Error, s.c_.error()};
        }
        return {};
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
        if (save && lost_) return {Status::Error, kLost};
        if (save && pos != c_.position())
            return {Status::Refused, "the state is at position " + std::to_string(c_.position()) + ", not " + std::to_string(pos)};
        if (save && !c_.saving()) return {Status::Error, c_.error()};
        c_.running_state(s);
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        c_.restored(pos);
        lost_ = false;
        if (head != nullptr) c_.restored_head(head);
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
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override { return save(kv, positions, nullptr, nullptr, nullptr, nullptr, nullptr); }
    size_t park_cells_bytes(int64_t positions, size_t& full_segments) const override {
        full_segments = 0;
        size_t n = 0;
        for (const size_t bytes : buffer_bytes(positions)) n += bytes, full_segments += bytes / core::ConversationBuffer::segment_bytes;
        return n;
    }
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override {
        std::vector<size_t> sizes;
        for (size_t left : buffer_bytes(positions))
            for (; left > 0; left -= sizes.back()) sizes.push_back(std::min(left, core::ConversationBuffer::segment_bytes));
        return sizes;
    }
    Result save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationSegmentPool* pool) override {
        return save(kv, positions, pool, nullptr, nullptr, nullptr, nullptr);
    }
    bool reuses_restored_cells() const override { return true; }
    size_t cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const override {
        if (reuse == nullptr) return cells_bytes(positions);
        const std::vector<ConversationCells> layers = c_.cells(positions);
        if (!reusable(*reuse, layers, positions)) return SIZE_MAX;
        size_t n = 0;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
            {
                const core::ConversationBuffer& held = *parts_of(reuse->kv[i])[j];
                const size_t whole = layers[i].parts[j].bytes, shared = held.shared_size();
                n += std::max(whole - std::min(whole, shared), held.allocation_peak(whole, true));
                if (unchanged_bytes(layers[i], j, reuse->unchanged_tokens) < shared) n += shared;   // save() makes them its own
            }
        return n;
    }
    Result save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationKvReuse& reuse,
                              size_t* reused_bytes) override {
        return save(kv, positions, nullptr, &reuse, reused_bytes, nullptr, nullptr);
    }
    bool shares_starts() const override { return true; }
    Result save_sharing_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationKvReuse& reuse, size_t* reused_bytes,
                              const core::ConversationCheckpoint* root, std::shared_ptr<const core::ConversationStart>& start) override {
        return save(kv, positions, nullptr, &reuse, reused_bytes, root, &start);
    }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        std::vector<ConversationCells> layers;
        if (Result r = settled_cells(positions, layers); !r.ok()) return r;
        if (!same_shapes(layers, kv)) return other_cells();
        if (Result r = kv_back(positions); !r.ok()) return r;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
                if (parts_of(kv[i])[j]->size() < layers[i].parts[j].bytes) return other_cells();
        std::vector<CellPiece> pieces;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
                add_pieces(pieces, layers[i], j, *parts_of(kv[i])[j], 0);
        as_kept_ = 0;
        if (!c_.move_cells(pieces, false)) return no_copy();
        as_kept_ = positions;
        return {};
    }
    /// The cells of a request's positions, asked before its read and before each of its windows: a runtime that lacks the
    /// room refuses the request and keeps what it held.
    Result kv_back(int64_t positions) override {
        if (c_.hold(positions)) return {};
        return {c_.refused() ? Status::Refused : Status::Error, c_.error()};
    }
    void kv_trim(int64_t positions) override { c_.trim(positions); }
    bool streams_cells() const override { return !c_.cells(1).empty(); }
    int64_t disk_row_cells() const override { return c_.pooled_cells(); }
    int64_t prompt_block_rows() const override { return c_.block_rows(); }
    int64_t prompt_exact_tokens() const override { return Conversation::kExactRows; }
    std::string stored_form() const override {
        std::string words;
        for (const ConversationCells& l : c_.cells(std::max<int64_t>(1, c_.pooled_cells()))) {
            for (const int64_t v : {(int64_t) l.shape.format, l.shape.heads, l.shape.head_dim, l.shape.page_size, l.shape.idx_dim}) words += std::to_string(v) + ' ';
            for (const ConversationCells::Part& p : l.parts) words += std::to_string(p.bytes) + ' ';
        }
        words += "state " + std::to_string(running_bytes());
        if (const std::string of = c_.state_form(); !of.empty()) words += " " + of;
        return words;
    }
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
        as_kept_ = 0;
        if (!kv.read(sink, err)) return {Status::Error, err.empty() ? no_copy().message : err};
        as_kept_ = positions;
        return {};
    }

    bool gains_ahead() const override { return c_.gains_ahead(); }
    bool sets_cells_aside() const override { return streams_cells(); }
    Result put_cells_aside(int64_t from, int64_t positions) override {
        drop_aside();
        std::vector<ConversationCells> layers;
        if (Result r = settled_cells(positions, layers); !r.ok()) return r;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j) {
                const ConversationCells::Part& part = layers[i].parts[j];
                const size_t at = unchanged_bytes(layers[i], j, from);
                if (part.bytes <= at) continue;
                cells_.emplace_back(part.bytes - at);
                put_aside_.push_back({layers[i].device, part.at + at, cells_.back().data(), part.bytes - at});
            }
        if (c_.move_cells(put_aside_, true)) return {};
        drop_aside();
        return no_copy();
    }
    Result cells_from_aside() override {
        const bool back = c_.settle() && c_.move_cells(put_aside_, false);
        drop_aside();
        return back ? Result{} : no_copy();
    }
    void drop_aside() override { put_aside_.clear(), cells_.clear(); }

    ExpertCounts expert_counts() const override { return c_.expert_counts(); }
    std::vector<CardExperts> experts_by_card() const override { return c_.card_experts(); }
    double off_card_expert_share() const override { return c_.off_card_expert_share(); }
    double draft_gain() const override { return c_.draft_gain(); }
    std::vector<CardKv> kv_by_card() const override { return c_.card_kv(); }
    /// The model's lossy options in force and --prompt-weights bytes where a matrix took it.
    std::string rounding_word() const {
        std::string r = c_.rounding();
        if (core::prompt_weights::taken().load()) r += r.empty() ? "prompt-weights" : ",prompt-weights";
        return r.empty() ? r : " rounding=" + r;
    }
    std::string info_words() const override {
        const WeightPlaces w = c_.weight_places();
        return "kv=" + kv_ + " chunk=" + std::to_string(c_.feed_rows()) + " experts_vram_bytes=" + std::to_string(w.experts_vram) +
               " experts_ram_bytes=" + std::to_string(w.experts_ram) + " experts_file_bytes=" + std::to_string(w.experts_file) +
               " trunk_host_bytes=" + std::to_string(w.trunk_host) +
               (c_.two_cards().empty() ? "" : " two_cards=" + c_.two_cards()) + rounding_word() +
               kHostSamplerLacks;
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
    std::vector<size_t> buffer_bytes(int64_t positions) const {
        std::vector<size_t> n;
        for (const ConversationCells& l : c_.cells(positions))
            for (const ConversationCells::Part& p : l.parts)
                if (p.bytes > 0) n.push_back(p.bytes);
        return n;
    }
    /// What a part's cells below `unchanged` take, those of whole pages and of closed pooled rows only.
    size_t unchanged_bytes(const ConversationCells& l, size_t part, int64_t unchanged) const {
        const bool pooled = part + 1 == l.parts.size();
        const int64_t row_cells = pooled ? c_.pooled_cells() : l.shape.page_size;
        const int64_t rows = pooled ? l.shape.pooled_rows : l.shape.cells / std::max<int64_t>(1, row_cells);
        return rows > 0 ? l.parts[part].bytes / static_cast<size_t>(rows) * static_cast<size_t>(unchanged / row_cells) : 0;
    }
    /// Whether buffers retained from a restore still hold the cells below their unchanged_tokens.
    bool reusable(const core::ConversationKvReuse& r, const std::vector<ConversationCells>& layers, int64_t positions) const {
        if (r.unchanged_tokens <= 0 || r.unchanged_tokens > r.captured_tokens || r.unchanged_tokens > positions || !same_shapes(layers, r.kv)) return false;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
                if (const size_t n = unchanged_bytes(layers[i], j, r.unchanged_tokens); n > parts_of(r.kv[i])[j]->size() || n > layers[i].parts[j].bytes) return false;
        return true;
    }
    /// The pieces of a part from byte `from` on, as far as `buffer` reaches, one a segment of it.
    static void add_pieces(std::vector<CellPiece>& pieces, const ConversationCells& l, size_t part, const core::ConversationBuffer& buffer, size_t from) {
        (void) buffer.visit(from, std::min(l.parts[part].bytes, buffer.size()) - from, [&](const uint8_t* p, size_t n, size_t at) {
            pieces.push_back({l.device, l.parts[part].at + at, const_cast<uint8_t*>(p), n});
            return true;
        });
    }
    /// The cells below `positions` into `kv`: its buffers from `pool` where that has them, or those of `reuse`, of which only
    /// what was written since the restore is copied. `start`: see save_sharing_cells.
    Result save(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationSegmentPool* pool, core::ConversationKvReuse* reuse,
                size_t* reused_bytes, const core::ConversationCheckpoint* root, std::shared_ptr<const core::ConversationStart>* start) {
        if (reused_bytes != nullptr) *reused_bytes = 0;
        std::vector<ConversationCells> layers;
        if (Result r = settled_cells(positions, layers); !r.ok()) return r;
        const bool again = reuse != nullptr && reusable(*reuse, layers, positions);
        std::vector<core::ConversationKv> held = again ? std::move(reuse->kv) : std::vector<core::ConversationKv>{};
        std::vector<CellPiece> pieces;
        kv.clear();
        const bool given = start != nullptr && *start;
        if (given && (again || !continues(**start, layers, positions) || (*start)->tokens() > as_kept_)) {   // written below it since: another chat's cells
            if (!again || !begins_with(held, **start)) start->reset();
        } else if (start != nullptr && !*start && !again && root != nullptr && static_cast<int64_t>(root->ids.size()) <= positions) {
            *start = new_start(*root, layers, pieces);
            as_kept_ = std::max(as_kept_, (*start)->tokens());
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            core::ConversationKv& to = kv.emplace_back(std::move(layers[i].shape));
            const auto buffers = parts_of(to);
            for (size_t j = 0; j < buffers.size(); ++j) {
                size_t from = 0;
                if (again) {
                    *buffers[j] = std::move(*parts_of(held[i])[j]);
                    from = unchanged_bytes(layers[i], j, reuse->unchanged_tokens);
                    if (from < buffers[j]->shared_size()) buffers[j]->resize(from);   // written since: no longer the shared cells
                    if (reused_bytes != nullptr) *reused_bytes += from;
                } else if (start != nullptr && *start) {
                    *buffers[j] = core::ConversationBuffer(std::shared_ptr<const core::ConversationBuffer>(*start, parts_of((*start)->kv[i])[j]));
                    from = buffers[j]->shared_size();
                    if (reused_bytes != nullptr && given) *reused_bytes += from;
                }
                buffers[j]->resize_for_overwrite(layers[i].parts[j].bytes, pool, again);
                add_pieces(pieces, layers[i], j, *buffers[j], from);
            }
        }
        return c_.move_cells(pieces, true) ? Result{} : no_copy();
    }

    /// The start that ends at `root`, with the pieces that fill its buffers.
    std::shared_ptr<const core::ConversationStart> new_start(const core::ConversationCheckpoint& root, const std::vector<ConversationCells>& layers,
                                                             std::vector<CellPiece>& pieces) const {
        const auto s = std::make_shared<core::ConversationStart>();
        s->root = root;
        s->kv.reserve(layers.size());
        for (const ConversationCells& l : layers) {
            const auto buffers = parts_of(s->kv.emplace_back(l.shape));
            for (size_t j = 0; j < buffers.size(); ++j) {
                buffers[j]->resize_for_overwrite(unchanged_bytes(l, j, s->tokens()));
                add_pieces(pieces, l, j, *buffers[j], 0);
            }
        }
        const std::vector<ConversationCells> ends = c_.cells(s->tokens());
        s->tail.reserve(ends.size());
        for (size_t i = 0; i < ends.size(); ++i) {
            const auto buffers = parts_of(s->tail.emplace_back(ends[i].shape));
            for (size_t j = 0; j < buffers.size(); ++j) {
                const size_t from = parts_of(s->kv[i])[j]->size();
                buffers[j]->resize_for_overwrite(ends[i].parts[j].bytes - from);
                (void) buffers[j]->visit(0, buffers[j]->size(), [&](uint8_t* p, size_t n, size_t at) {
                    pieces.push_back({ends[i].device, ends[i].parts[j].at + from + at, p, n});
                    return true;
                });
            }
        }
        return s;
    }
    /// Whether the session's cells below `positions` can begin with those of `s`.
    static bool continues(const core::ConversationStart& s, const std::vector<ConversationCells>& layers, int64_t positions) {
        if (s.tokens() > positions || !same_shapes(layers, s.kv)) return false;
        for (size_t i = 0; i < layers.size(); ++i)
            for (size_t j = 0; j < layers[i].parts.size(); ++j)
                if (parts_of(s.kv[i])[j]->size() > layers[i].parts[j].bytes) return false;
        return true;
    }
    /// Whether the buffers of `kv` have those of `s` as their heads.
    static bool begins_with(const std::vector<core::ConversationKv>& kv, const core::ConversationStart& s) {
        for (size_t i = 0; i < kv.size(); ++i)
            for (size_t j = 0; j < parts_of(kv[i]).size(); ++j)
                if (parts_of(s.kv[i])[j]->size() != parts_of(kv[i])[j]->shared_size()) return false;
        return kv.size() == s.kv.size();
    }

    /// The cells below `positions` with no work of a prompt read left on its way to them.
    Result settled_cells(int64_t positions, std::vector<ConversationCells>& layers) {
        if (positions < 0 || positions > c_.max_context()) return {Status::Error, "positions past the context"};
        layers = c_.cells(positions);
        if (layers.empty()) return {Status::NotImplemented, "this runtime's conversations cannot be parked"};
        return c_.settle() ? Result{} : Result{Status::Error, c_.error()};
    }
    /// The rows before a copy's end have only the logits fetched before it was computed again.
    bool has_row(int row) const {
        return row >= 0 && row < static_cast<int>(rows_.size()) && (again_ < 0 || row == again_ || !rows_[static_cast<size_t>(row)].empty());
    }

    /// A row's logits, fetched when first asked for; null on an error.
    const std::vector<float>* row_logits(int row) {
        std::vector<float>& l = rows_[static_cast<size_t>(row)];
        if (!l.empty()) return &l;
        return c_.logits(again_ >= 0 ? 0 : row, l) ? &l : nullptr;
    }

    Result seek(int64_t pos, int64_t n) {
        if (pos < 0 || pos + n > c_.max_context())
            return {Status::Refused, "the request runs past the context of " + std::to_string(c_.max_context()) + " tokens"};
        rows_.clear();
        const int64_t at = c_.position();
        if (lost_ && pos != 0) return {Status::Error, kLost};
        if (pos == at && !lost_) return {};
        if (pos > window_from_ && pos < at)   // the last window's tokens past it were dropped
            return c_.keep(pos) ? Result{} : Result{Status::Error, c_.error()};
        if (pos == 0) return lost_ = false, c_.reset() ? Result{} : Result{Status::Error, c_.error()};
        return {Status::Error, "the request starts at position " + std::to_string(pos) + " but the state is at " + std::to_string(at)};
    }

    /// `apart`: high counter bits of a row drawn again, whose number must not be the refused draw's.
    Result draw(int row, const uint32_t* allow_mask, const float* bias, int32_t& token, uint64_t apart = 0) {
        HostDraw d;
        d.bias = bias;
        if (bias == bias_.data() && only_lowers_) d.lowered = &lowered_;
        d.allow_mask = allow_mask;
        d.history = history_.empty() ? nullptr : history_.data() + row * history_len_;
        d.history_len = history_len_;
        kernels::SamplerParams p = params_;
        p.counter = (p.counter + static_cast<uint64_t>(row)) ^ apart;
        std::string err;
        token = -1;
        if (again_ < 0 || row == again_) {   // the rows before a copy's end have their logits here, if any
            if (!draw_short(c_, again_ >= 0 ? 0 : row, p, d, token, err)) return {Status::Error, err};
            if (token >= 0) return {};
        }
        const std::vector<float>* l = row_logits(row);
        if (l == nullptr) return {Status::Error, c_.error()};
        if (!sample_host(l->data(), static_cast<int>(c_.vocab()), p, d, token, err)) return {Status::Error, err};
        return {};
    }

    Conversation& c_;
    ConversationSlots* slots_ = nullptr;     // the runtime's conversations, where this one is one of several
    int slot_ = 0;
    const bool logit_hash_ = core::exp_flag("concur9_logit_hash") != 0;   // a hash of every decoded row's logits, on stderr
    std::string kv_;
    int64_t aside_at_[2] = {-1, -1};         // the positions of the states the conversation set aside, by copy, not yet taken
    std::vector<float> bias_;
    std::vector<int32_t> lowered_;           // the ids bias_ lowers,
    bool only_lowers_ = false;               // if it raises none
    std::vector<std::vector<float>> rows_;   // the last window's logits, each empty until asked for
    int again_ = -1;                         // the row of a copy window that was computed again alone, the conversation's row 0
    int64_t window_from_ = 0;                // where the last window starts
    static constexpr const char* kLost = "the state was lost when a read was stopped, and no checkpoint has been restored";
    bool lost_ = false;                      // a read was stopped inside a chunk: its position says nothing about the state
    int64_t as_kept_ = 0;                    // the cells below it are those of the last restore, or of the start made since
    std::vector<std::vector<uint8_t>> cells_;   // put aside
    std::vector<CellPiece> put_aside_;          // and where they belong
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

std::unique_ptr<ModelSession> make_slot_session(Conversation& view, ConversationSlots& slots, int slot, std::string kv) {
    return std::make_unique<Session>(view, std::move(kv), &slots, slot);
}

}  // namespace basalt::model
