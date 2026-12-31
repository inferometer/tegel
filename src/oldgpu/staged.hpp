// src/oldgpu/staged.hpp - the one conversation of a model whose layers are stages on one card or two, handled once for
// every runtime that is built from a `Stage`: the feeds of a prompt and of decoded windows, the second card behind the
// first, room for the K/V before a feed, kept rows of a window, logits, the running state and the counts a server asks for.
// A model fills in a Stage (its layers on one card) and a Model that opens its pack and lays the stages (lay.hpp); it
// writes none of this again. A Model with a conversation of its own takes the same lines as the free functions below.
// The pattern is that of the first runtimes with stages, whose Model classes each carry these lines; they stay as they are.
//
// No CUDA here: the cards are behind `Stage` and `Second`, so tests/oldgpu/staged_test.cpp runs the whole of it on the host.
// staged_model.hpp names the cards' Second and the copies.
#pragma once

#include "basalt/log.hpp"
#include "model/conversation_session.hpp"
#include "model/conversation_slots.hpp"
#include "oldgpu/side_ways.hpp"
#include "oldgpu/window.hpp"

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::oldgpu {

class HeadPart;

/// What a forward's rows are. `long_prompt`: rows of a prompt piece of more than Conversation::kExactRows tokens, however
/// few a call has: they take the rounded products, all of them. The others have the bits of single rows.
enum class Feed : uint8_t { decoded, prompt, long_prompt };

/// Where a stage's routed experts are, for the server's lines. A stage without experts gives an empty one.
struct ExpertTally {
    int64_t places = 0, total = 0;       ///< experts with a place on a card now; all of the stage's layers
    int64_t hits = 0, lookups = 0;
    uint64_t vram = 0, ram = 0, file = 0;   ///< bytes on the cards, held in RAM, read from the file
    std::vector<model::ModelSession::CardExperts> cards;
};

/// The layers [first, last) of a model on one card: what StagedOn asks of it. `Setup` is the model's own; `Rows` is Feed.
/// Every call makes its card current itself and leaves a failure's reason in `err`.
template <class S>
concept StageOfLayers = requires(S s, const S c, const typename S::Setup& setup, std::string& err, const int32_t* tokens, float* host, const float* in,
                                 HeadPart* rest, model::ShortList& list, std::vector<core::DeviceRegion>& regions, bool& refused,
                                 const std::function<bool()>& stop, void* to, const void* from) {
    requires std::same_as<typename S::Rows, Feed>;
    { S::kFewRows } -> std::convertible_to<int>;                   // model::Conversation::kExactRows: where exact and rounded part
    { s.open(setup, err) } -> std::same_as<bool>;
    { s.reset(err) } -> std::same_as<bool>;                        // position 0, empty state
    { s.stop_when(stop) };                                         // Conversation::stop_when
    { s.embed(tokens, 1, int64_t{0}, err) } -> std::same_as<bool>;  // the first stage: `rows` tokens from position pos0 begin a feed
    { s.take_rows(in, 1, err) } -> std::same_as<bool>;             // a later stage: the residual rows the stage before gave, in host memory
    { s.give_rows(host, 1, err) } -> std::same_as<bool>;           // after a forward: its residual rows into host memory, there when it returns
    { s.forward(1, int64_t{0}, Feed::prompt, err) } -> std::same_as<bool>;   // its layers over the rows, the state moved past them
    { s.drain(err) } -> std::same_as<bool>;                        // waits for the queued work
    { s.keep(1, err) } -> std::same_as<bool>;                      // the state after the first `kept` rows of the last decoded forward
    { s.logits(0, rest, host, err) } -> std::same_as<bool>;        // the last stage: row `row` of the last forward; `rest`: the other card's part of the output matrix, or null
    { s.shortlist(0, rest, 1, 0.0f, list, err) } -> std::same_as<bool>;
    { c.running_state(regions) };                                  // the recurrent state, layer by layer: its bytes do not depend on the cut
    { c.stream() } -> std::convertible_to<void*>;
    { c.device() } -> std::convertible_to<int>;
    { c.kv_bytes() } -> std::convertible_to<uint64_t>;
    { c.tally() } -> std::convertible_to<ExpertTally>;
    { c.moves_kv(int64_t{0}, false) } -> std::same_as<bool>;       // RoutedExperts::moves_kv, false for a stage whose K/V does not grow
    { s.hold_kv(int64_t{0}, false, refused, err) } -> std::same_as<bool>;
    { c.copy_cells(to, from, size_t{0}, false) } -> std::same_as<bool>;   // oldgpu::copy_cells on its stream
};

/// Tokens written after which a short chat gets back the experts' room a long one took (hold_kv's give_back).
inline constexpr int64_t kLongAnswer = 64;

// What a model asks of all its stages, for StagedOn and for a Model class that keeps its own conversation (qwen35's, with its
// drafter). `stages`: a range of pointers to stages, plain or owning.

/// The share of the routed experts without a place on any card.
template <class Stages>
double off_card_expert_share(const Stages& stages) {
    int64_t places = 0, all = 0;
    for (const auto& s : stages) {
        const ExpertTally t = s->tally();
        places += t.places, all += t.total;
    }
    return all > 0 ? 1.0 - static_cast<double>(std::min(places, all)) / static_cast<double>(all) : 0.0;
}

template <class Stages>
model::ModelSession::ExpertCounts expert_counts(const Stages& stages) {
    model::ModelSession::ExpertCounts c;
    for (const auto& s : stages) {
        const ExpertTally t = s->tally();
        c.hits += t.hits, c.lookups += t.lookups;
    }
    return c;
}

template <class Stages>
std::vector<model::ModelSession::CardExperts> card_experts(const Stages& stages) {
    std::vector<model::ModelSession::CardExperts> v;
    for (const auto& s : stages)
        for (const model::ModelSession::CardExperts& c : s->tally().cards) v.push_back(c);
    return v;
}

/// Room in every stage's caches for the first `positions` positions, before anything of a feed is computed. `settle()`: waits
/// for the card behind the first; `refused`: the last stage asked lacked only room.
template <class Stages, class Settle>
bool hold_kv(const Stages& stages, int64_t positions, bool give_back, Settle&& settle, bool& refused, std::string& err) {
    refused = false;
    for (const auto& s : stages) {
        if (!s->moves_kv(positions, give_back)) continue;
        if (!settle() || !s->hold_kv(positions, give_back, refused, err)) return false;   // a card before it may keep the cells it has grown
    }
    return true;
}

/// The room a feed asks for and whether a long answer gives the experts' room back: the whole read's before its first chunk
/// (nothing of a feed may run beside cells on their way), a decoded window's as it comes. Moves `read_to` and `written`.
struct FeedRoom {
    int64_t positions = 0;
    bool give_back = false;
};
inline FeedRoom feed_room(int64_t pos, int n, bool prompt, int64_t context, int64_t& read_to, int64_t& written) {
    if (!prompt) read_to = 0;
    written = prompt ? 0 : written + n;
    return {std::min(std::max(pos + n, read_to), context), written >= kLongAnswer};
}

/// `Second`: the stage behind the first one, as SecondStage<Stage> (second_stage.hpp): open(setup, floats, err), buffer(err),
/// queue(rows, pos, how), settle(err) and the member `stage`.
template <class Stage, class Second>
class StagedOn : public model::Conversation, public model::ConversationSlots {
    struct Chat {
        int64_t pos = 0;
        int last_rows = 0, decoded = 0;
        int64_t read_to = 0, written = 0;
        bool rounded = false, refused = false;
    };
public:
    static_assert(Stage::kFewRows == model::Conversation::kExactRows, "exact and rounded part where the kernels do");
    static constexpr int64_t kLongAnswer = oldgpu::kLongAnswer;

    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    int slots_rows() const override { return slots_rows_; }
    int chat_rows() const override { return 1; }
    // Several conversations in this runtime: `select` makes one current, after every card's queued work. Slot 0's
    // allocation and metadata are the single conversation's, unchanged; slots 1.. have their own in the stage.
    bool select(int slot) override {
        if (chats_.empty()) {
            if (slot == 0) return true;
            err_ = "no such conversation";
            return false;
        }
        if (slot < 0 || slot >= static_cast<int>(chats_.size())) {
            err_ = "no such conversation";
            return false;
        }
        if (slot == chat_) return true;
        if (!settle()) return false;   // a second card runs a chunk behind
        for (Stage* s : stages_)
            if (!s->drain(err_)) return false;   // nothing of the one before may still be on its queue
        chats_[static_cast<size_t>(chat_)] = {pos_, last_rows_, decoded_, read_to_, written_, rounded_, refused_};
        for (Stage* s : stages_) select_stage(*s, slot);
        const Chat& c = chats_[static_cast<size_t>(slot)];
        pos_ = c.pos, last_rows_ = c.last_rows, decoded_ = c.decoded, read_to_ = c.read_to, written_ = c.written;
        rounded_ = c.rounded, refused_ = c.refused;
        chat_ = slot;
        side_.drop();   // a step of the one before is not this one's
        return true;
    }

    /// One written token of each of several conversations in one pass through the weights: a row a conversation, each
    /// at its own position over its own caches. Only stages with a stage-wide fused path take part; a host stage in tests
    /// has none. Each conversation ends as after its own single-row feed, and its logits stay for that slot until any
    /// conversation is fed again.
    bool feed_slots(std::span<const model::SlotRows> rows) override {
        if (chats_.empty()) {
            err_ = "this start feeds one conversation at a time";
            return false;
        }
        const int n = static_cast<int>(rows.size());
        if (n < 1 || n > slots_rows_ || n > static_cast<int>(chats_.size())) {
            err_ = "a feed of several conversations outside its rows";
            return false;
        }
        if constexpr (!requires(Stage& s, std::string& e) { s.forward_slots(1, nullptr, nullptr, e); }) {
            (void) rows;
            err_ = "this runtime has no fused feed";
            return false;
        } else {
            std::vector<int> slots(static_cast<size_t>(n));
            std::vector<int64_t> positions(static_cast<size_t>(n));
            std::vector<int32_t> tokens(static_cast<size_t>(n));
            std::vector<bool> seen(chats_.size(), false);
            for (int i = 0; i < n; ++i) {
                const model::SlotRows& r = rows[static_cast<size_t>(i)];
                if (r.n != 1 || r.tokens == nullptr || r.slot < 0 || r.slot >= static_cast<int>(chats_.size()) || seen[static_cast<size_t>(r.slot)]) {
                    err_ = "a feed of several conversations takes one written token of each";
                    return false;
                }
                seen[static_cast<size_t>(r.slot)] = true;
                slots[static_cast<size_t>(i)] = r.slot;
                tokens[static_cast<size_t>(i)] = r.tokens[0];
            }
            side_.drop();
            for (int i = 0; i < n; ++i) {
                if (!select(slots[static_cast<size_t>(i)])) return false;
                if (pos_ + 1 > context_) {
                    err_ = "a feed outside the context";
                    return false;
                }
                read_to_ = 0, ++written_;
                if (!hold_kv(pos_ + 1, written_ >= kLongAnswer)) return false;
                positions[static_cast<size_t>(i)] = pos_;
            }
            Stage& first = *stages_.front();
            if (!first.embed(tokens.data(), n, 0, err_) || !first.forward_slots(n, slots.data(), positions.data(), err_)) return false;
            if (second_) {
                float* across = second_->buffer(err_);
                if (across == nullptr || !first.give_rows(across, n, err_)) return false;
                if (!second_->settle(err_) || !second_->stage.take_rows(across, n, err_) || !second_->stage.forward_slots(n, slots.data(), positions.data(), err_)) return false;
            }
            if (!stages_.back()->fused_head(n, err_)) return false;
            for (int i = 0; i < n; ++i) {
                const int slot = slots[static_cast<size_t>(i)];
                if (!select(slot)) return false;
                ++pos_;
                last_rows_ = 1, decoded_ = 1, read_to_ = 0;
                for (Stage* s : stages_) s->record_fused(slot, i, s == stages_.back());
            }
            static bool told = false;
            if (!told) {
                told = true;
                basalt::log::info("basalt oldgpu", "fused decode: %d conversations in one pass through the layers", n);
            }
            return true;
        }
    }

    int feed_rows() const override { return chunk_; }
    int window_rows() const override { return window_; }
    const std::string& error() const override { return err_; }
    bool refused() const override { return refused_; }
    bool settle() override { return !second_ || second_->settle(err_); }
    void reading(int64_t tokens, bool rounded) override { rounded_ = rounded, read_to_ = pos_ + tokens; }
    void restored(int64_t position) override { pos_ = position, decoded_ = last_rows_ = 0, read_to_ = 0, side_.drop(); }
    bool hold(int64_t positions) override { return hold_kv(positions, false); }
    double off_card_expert_share() const override { return oldgpu::off_card_expert_share(stages_); }
    void stop_when(std::function<bool()> stop) override {
        for (Stage* s : stages_) s->stop_when(stop);
    }

    bool reset() override {
        std::string dropped;   // a failed prompt's state goes with it
        if (second_) (void) second_->settle(dropped);
        pos_ = read_to_ = written_ = 0;
        last_rows_ = decoded_ = 0;
        side_.drop();
        for (Stage* s : stages_)
            if (!s->reset(err_)) return false;
        return true;
    }

    bool feed(const int32_t* tokens, int n, bool prompt) override {
        if (stages_.empty()) return err_ = "the model is not open", false;
        if (n < 1 || n > chunk_ || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
        if (!prompt && n > window_) return err_ = "this runtime decodes up to " + std::to_string(window_) + " tokens at a time", false;
        const FeedRoom room = feed_room(pos_, n, prompt, context_, read_to_, written_);
        side_.drop();
        bool grows = false;   // a K/V block backed in this step is not a token's work
        if (!prompt && side_.on())
            for (const Stage* s : stages_) grows = grows || s->moves_kv(room.positions, room.give_back);
        if (!hold_kv(room.positions, room.give_back)) return false;
        last_rows_ = decoded_ = 0;
        if (!prompt) begin_step(n, grows);
        const Feed how = !prompt ? Feed::decoded : rounded_ || n > Stage::kFewRows ? Feed::long_prompt : Feed::prompt;
        if (!advance(tokens, n, how)) {
            // the second card may still be at an earlier chunk, and a checkpoint that comes back next must not meet its writes
            std::string dropped;
            if (second_ && !second_->settle(dropped) && err_ == model::kReadStopped) err_ = dropped;   // a fault there outweighs the stop here
            side_.drop();
            return false;
        }
        pos_ += n;
        last_rows_ = n;
        decoded_ = prompt ? 0 : n;
        return true;
    }

    bool keep(int64_t position) override {
        if (position == pos_) return true;
        const int kept = kept_rows(pos_, decoded_, position);
        if (kept < 1) return err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(pos_), false;
        for (Stage* s : stages_)
            if (!s->keep(kept, err_)) return false;
        pos_ = position;
        last_rows_ = decoded_ = kept;
        return true;
    }

    bool logits(int row, std::vector<float>& out) override {
        if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
        out.resize(static_cast<size_t>(vocab()));
        if (!stages_.back()->logits(row, head_rest_, out.data(), err_)) return false;
        end_step();
        return true;
    }
    bool shortlist(int row, int n, float temperature, model::ShortList& out) override {
        if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
        if (!stages_.back()->shortlist(row, head_rest_, n, temperature, out, err_)) return false;
        end_step();
        return true;
    }

    void running_state(core::RunningState& s) const override {
        first_->running_state(s.regions);
        s.stream = first_->stream();
        if (!second_) return;
        second_->stage.running_state(s.peer_regions);
        s.peer_stream = second_->stage.stream();
        s.peer_device = second_->stage.device();
    }

    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override {
        for (const Stage* s : stages_)
            if (s->device() == device) return s->copy_cells(to, from, bytes, to_host);
        return false;
    }

    uint64_t weights_in_file() const override { return weight_places().experts_file; }
    model::ModelSession::ExpertCounts expert_counts() const override { return oldgpu::expert_counts(stages_); }
    std::vector<model::ModelSession::CardExperts> card_experts() const override { return oldgpu::card_experts(stages_); }
    std::vector<model::ModelSession::CardKv> card_kv() const override {
        std::vector<model::ModelSession::CardKv> v;
        for (const Stage* s : stages_) v.push_back({s->device(), static_cast<uint64_t>(s->kv_bytes())});
        return v;
    }
    model::WeightPlaces weight_places() const override {
        model::WeightPlaces w;
        for (const Stage* s : stages_) {
            const ExpertTally t = s->tally();
            w.experts_vram += t.vram, w.experts_ram += t.ram, w.experts_file += t.file;
        }
        w.trunk_host = trunk_host_;
        return w;
    }

protected:
    /// Several conversations: slots 0..n-1. Called once before any slot session is made; n <= 1 leaves the single
    /// conversation's fields where they were and allocates nothing.
    void set_chats(int n, int most = 0) {
        chats_.clear();
        chat_ = 0;
        slots_rows_ = 0;
        if (n > 1) {
            chats_.assign(static_cast<size_t>(n), Chat{});
            slots_rows_ = most > 0 ? most : n;
        }
    }
    /// Opens the first stage, and `later` behind it on the second card. `across`: the floats of a chunk's rows as give_rows()
    /// writes them: chunk * width, times the residual streams of a model that has several.
    bool open_stages(const typename Stage::Setup& first, const typename Stage::Setup* later, size_t across, std::string& err) {
        first_ = std::make_unique<Stage>();
        if (!first_->open(first, err)) return false;
        stages_ = {first_.get()};
        if (later == nullptr) return true;
        second_ = std::make_unique<Second>();
        if (!second_->open(*later, across, err)) return false;
        stages_.push_back(&second_->stage);
        return true;
    }

    /// For a model whose stages run decoded rows in two ways that give the same bits (a side queue): the faster one is found
    /// on the replies' own tokens (SideTrial, side_ways.hpp), for single rows and for windows apart. From plan(), once the
    /// stages are open. A step is a decoded feed up to the first logits or shortlist asked of it; a window counts at the full
    /// width (window_rows()), a narrower one runs the windows' prior way until they are decided and their way after. A step in
    /// which a K/V block was backed or an expert took a place on a card counts for neither way.
    /// `prior_single`, `prior_windows`: the way each keeps when its trial stays inside the margin (SideTrial::Rule::prior).
    void try_side_ways(bool single, bool windows, int prior_single = 0, int prior_windows = 0) {
        side_.set(single, windows && window_ > 1, prior_single, prior_windows);
    }
    /// The way of the feed that follows: 0 the plain one. `window`: of several rows.
    virtual void side_way(bool window, int way) { (void) window, (void) way; }
    /// A trial has ended; its way is the one side_way() gets from now on.
    virtual void side_decided(bool window, const SideTrial& trial) { (void) window, (void) trial; }

    /// Room in every stage's caches for the first `positions` positions, before anything of a feed is computed.
    bool hold_kv(int64_t positions, bool give_back) {
        return oldgpu::hold_kv(stages_, positions, give_back, [this] { return settle(); }, refused_, err_);
    }

    // set by the model's plan()
    int64_t context_ = 0;
    int chunk_ = 0;                      ///< a prompt's rows at a time
    int window_ = 1;                     ///< rows a decoded feed may hold (--spec)
    HeadPart* head_rest_ = nullptr;      ///< the output matrix's part on the card that does not run the last layers; the model owns it
    uint64_t trunk_host_ = 0;            ///< bytes of the other weights that no card holds (the token table)
    std::unique_ptr<Stage> first_;
    std::unique_ptr<Second> second_;
    std::vector<Stage*> stages_;
    // the conversation
    int chat_ = 0;                      ///< the current slot; `chats_` empty: this runtime has one conversation
    int slots_rows_ = 0;                ///< rows a fused feed takes in all; 0: one conversation at a time
    std::vector<Chat> chats_;           ///< by slot, with several
    int64_t pos_ = 0;
    int last_rows_ = 0;
    int decoded_ = 0;                    ///< rows of the last feed, if it decoded them
    int64_t read_to_ = 0;                ///< where the prompt read under way ends: its room is asked for once
    int64_t written_ = 0;                ///< tokens decoded since the last prompt
    bool rounded_ = false;               ///< the read under way has the long prompt's arithmetic, for all its rows
    bool refused_ = false;               ///< the last hold_kv() lacked only room
    std::string err_;

private:
    /// Gives the stage chat `slot`, where its Stage has several (gemma4's); a host stage in tests has one.
    static void select_stage(Stage& s, int slot) {
        if constexpr (requires { s.select(slot); }) s.select(slot);
    }
    /// Experts that took places on the cards so far, where the stages' tiers count them.
    int64_t arrivals() const {
        int64_t n = 0;
        for (const Stage* s : stages_)
            if constexpr (requires { s->experts().arrivals(); }) n += s->experts().arrivals();
        return n;
    }
    void begin_step(int n, bool grows) {
        const int way = side_.begin(n, window_);
        if (way >= 0) side_way(n > 1, way);
        if (side_.timed()) step_clean_ = !grows, step_arrivals_ = arrivals();
    }
    void end_step() {
        bool window = false;
        if (const SideTrial* decided = side_.end(step_clean_ && arrivals() == step_arrivals_, window)) side_decided(window, *decided);
    }

    SideSteps side_;   ///< the trial of two ways (try_side_ways)
    bool step_clean_ = true;        ///< the step under way backed no K/V block
    int64_t step_arrivals_ = 0;     ///< arrivals() at its begin

    bool advance(const int32_t* tokens, int n, Feed how) {
        Stage& s = *first_;
        if (!s.embed(tokens, n, pos_, err_) || !s.forward(n, pos_, how, err_)) return false;
        if (!second_) return true;
        float* across = second_->buffer(err_);
        if (across == nullptr || !s.give_rows(across, n, err_)) return false;
        if (how != Feed::decoded) return (void) second_->queue(n, pos_, how), true;   // the first card goes on with the next chunk
        return second_->settle(err_) && second_->stage.take_rows(across, n, err_) && second_->stage.forward(n, pos_, how, err_);
    }
};

}  // namespace basalt::oldgpu
