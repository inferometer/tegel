// src/models/mistral5/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of blocks per card, and the one conversation they hold.
//
// With --vision the release's image tower (the public projector file as the pack's vision/mmproj section) waits in RAM: a
// picture is encoded on the first card in the experts' last places, or on the CPU when they are too few, and its block of
// rows ([IMG] rows the encoder's, [IMG_BREAK] after a line and [IMG_END] after the last from the token rows) stands in for
// the token rows of its cells. The cells are placed as a text's, so a state names no picture.
//
// With --mtp a block drafter (drafter.hpp) proposes the tokens of a window. Its context is a part of a conversation's state.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "model/conversation_slots.hpp"
#include "model/window_prices.hpp"
#include "models/mistral5/oldgpu/drafter.hpp"
#include "models/mistral5/oldgpu/pictures.hpp"
#include "models/mistral5/oldgpu/stage.hpp"
#include "models/mistral5/oldgpu/windows.hpp"
#include "oldgpu/cell_copies.hpp"

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

/// The blocks after the first card's, on a second card. A prompt's chunks run on it behind the first card, so both work
/// at once; each chunk's streams cross in one of two host buffers.
class SecondStage {
public:
    ~SecondStage();
    bool open(const Stage::Setup& s, std::string& err);
    /// A buffer no queued chunk reads, or null with `err` when an earlier chunk failed.
    float* buffer(std::string& err);
    /// Runs the rows in the last buffer() behind the caller, and with `aside` from 0 on sets the state after them aside
    /// in that copy (Stage::set_aside). `follow`: the drafter takes them too. Returns the chunk's number.
    int64_t queue(int rows, int64_t pos, bool cores, int aside, bool follow);
    bool settle(std::string& err);
    /// Waits for chunk `job` alone: the ones queued behind it run on.
    void settle_through(int64_t job);
    int slot(const float* buffer) const { return buffer == streams_[1] ? 1 : 0; }
    Stage stage;
    Drafter* drafter = nullptr;          ///< set before the first queue() with `follow`

private:
    void work();
    struct Job {
        int rows = 0;
        int64_t pos = 0;
        bool cores = false;
        int aside = -1;
        bool follow = false;
    };
    float* streams_[2] = {nullptr, nullptr};
    int64_t queued_ = 0, done_ = 0;      ///< chunk i crosses in streams_[i % 2]
    Job jobs_[2];
    bool stop_ = false;
    std::string failed_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

class Model final : public model::LoadedModel, private model::Conversation, private model::ConversationSlots {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    bool reset() override;
    int feed_rows() const override { return chunk_; }
    static_assert(Stage::kFewRows == model::Conversation::kExactRows, "exact and rounded part where the kernels do");
    void reading(int64_t tokens, bool rounded) override { reading_ = tokens, rounded_ = rounded, read_to_ = pos_ + tokens; }
    bool gains_ahead() const override { return true; }   // two cards, a chat of 16K: a reply of 473 tokens costs 1.2 s, the turn without it 0.2
    void stop_when(std::function<bool()> stop) override {
        for (Stage* s : stages_) s->stop_when(stop);
    }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    /// Room in every card's K/V for the first `positions` positions; `give_back`: a short chat gives the experts what a long one took.
    /// `left`: the conversation left the cards, and gives all it has past them.
    bool hold_kv(int64_t positions, bool give_back, bool left = false);
    /// With --max-running the cards hold several conversations, and the calls above reach the one select() named last.
    bool select(int slot) override;
    /// A written token of each of several conversations in one forward (Stage::forward's `chats`).
    int slots_rows() const override { return kMostChats; }
    bool feed_slots(std::span<const model::SlotRows> rows) override;
    void trim(int64_t positions) override;
    /// feed()'s work; the position stays.
    bool advance(const int32_t* tokens, int n, bool prompt);
    bool settle() override { return !second_ || second_->settle(err_); }
    bool logits(int row, std::vector<float>& out) override;
    /// Row `row` of this conversation's last feed among the rows the stages hold, or -1 with the error.
    int fed_row(int row);
    bool shortlist(int row, int n, float temperature, model::ShortList& out) override;
    int window_rows() const override { return windows_.drafted; }
    int lookup_rows() const override { return windows_.copies; }
    int window_shape(double* check, double* rest, int n) const override { return prices_.shape(check, rest, n); }
    bool drafts() const override { return drafter_ != nullptr; }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override;
    void set_history(const int32_t* tokens, int64_t n) override { if (drafter_) drafter_->note(tokens, n); }
    bool saving() override { return !drafter_ || (settle() && drafter_->settle(err_)); }
    void restored_head(const uint8_t* head) override { if (drafter_) drafter_->restored(pos_, head); }
    std::string state_form() const override { return drafter_ ? drafter_->form() : std::string(); }
    bool keep(int64_t position) override;
    double off_card_expert_share() const override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override {
        pos_ = position, last_rows_ = decoded_ = 0, read_to_ = 0;
        if (drafter_) drafter_->forget();
    }
    bool hold(int64_t positions) override { return hold_kv(positions, false); }
    bool refused() const override { return refused_; }
    /// On two cards a checkpoint inside a prompt would wait for the second one, which runs a chunk behind: each card copies
    /// its state at that chunk's end instead, and the first goes on.
    bool sets_aside() const override { return aside_copies() > 0; }
    int aside_copies() const override { return second_ ? std::min(first_->aside_copies(), second_->stage.aside_copies()) : 0; }
    void aside() override { aside(0); }
    void aside(int copy) override { aside_next_ = copy; }
    void aside_state(core::RunningState& s) const override { aside_state(0, s); }
    void aside_state(int copy, core::RunningState& s) const override;
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override { return cell_copies_.run(pieces, to_host); }
    uint64_t weights_in_file() const override;
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }
    bool takes_pictures() const override { return pictures_.opened(); }
    int32_t picture_token() const override { return pack_.geo.img_token; }
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    void pictures_done() override { (void) end_pictures(); }
    void pictures(std::span<const model::PrefillImageSpan> spans) override { first_->pictures(spans); }
    /// The encoder's places are the experts' again.
    bool end_pictures();

    static constexpr int kChunk = 4096, kLongChunk = 8192;   ///< a prompt's rows at a time; the longer where the context holds more
    static constexpr int kDrafted = 3;           ///< the most drafts asked of the drafter: over recorded replies further ones cost chat, prose and tool calls more than they gave
    static constexpr int64_t kLongAnswer = 64;   ///< tokens after which a short chat gives back what a long one took

public:
    static constexpr int kMostChats = 4;   ///< conversations side by side (--max-running)

private:

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int chunk_ = kChunk;
    basalt::oldgpu::DecodeWindows windows_;   ///< rows a drafted window may hold (--spec), and one of copies
    int64_t reading_ = 0;              ///< tokens the feeds read together
    bool rounded_ = false;             ///< in a long prompt's arithmetic
    std::unique_ptr<Drafter> drafter_;   ///< with --mtp, on the helper card or the one with the last block; it outlives the second card's thread
    std::unique_ptr<Stage> first_;
    std::unique_ptr<SecondStage> second_;
    std::unique_ptr<HeadPart> head_rest_;   ///< on the card that does not run the last block; it reads and writes the last stage's host memory
    std::vector<Stage*> stages_;         ///< first_ and the second card's
    model::WindowPrices prices_;         ///< timed at the load with a drafter; else empty
    int64_t pos_ = 0;
    int64_t read_to_ = 0;              ///< where the read under way ends: its room is asked for once, before its first chunk
    int64_t written_ = 0;              ///< tokens decoded since the last prompt
    bool refused_ = false;             ///< the last hold_kv() lacked only room
    int last_rows_ = 0;
    int decoded_ = 0;                  ///< rows of the last feed, if it decoded them
    /// A conversation that waits while another one runs.
    struct Chat {
        int64_t pos = 0, read_to = 0, written = 0, reading = 0;
        bool rounded = false;
    };
    std::vector<Chat> chats_;          ///< by slot, with several
    std::vector<int> together_;        ///< by slot, its row in the last feed_slots() or -1; empty: the last feed was one conversation's
    std::vector<Stage::ChatRows> pieces_;   ///< of the feed_slots() under way
    std::vector<int32_t> pieces_tokens_;
    int chat_ = 0;                     ///< the one the members above are of
    std::vector<std::unique_ptr<model::Conversation>> slots_;   ///< each slot's view of the model, which its session serves
    int aside_next_ = -1;              ///< the copy the next prompt feed leaves of the state at its end
    int64_t aside_job_[2] = {-1, -1};  ///< by copy, the second card's chunk that leaves it
    basalt::oldgpu::CellCopies cell_copies_;   // conversations on their way to RAM and back
    Pictures pictures_;                        ///< the encoder, with --vision
    bool picture_loan_ = false;                ///< it may have the experts' last places
    std::string err_;
};

}  // namespace basalt::models::mistral5::oldgpu
