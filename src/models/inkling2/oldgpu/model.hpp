// src/models/inkling2/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, the
// layers on the main card or divided between two (gpu-mode split), routed experts on their layers' card, on a helper card
// if there is one (gpu-mode peer), and in RAM; one conversation.
//
// A split's second card works behind the first. A prompt feed over 512 tokens goes in two parts, so that each card has one
// of them while the other card has the other: with the cut inside the core a part changes cards five times.
//
// With --vision the release's image tower (the pack's vision/mmproj section) waits in RAM: a picture is encoded on the
// first card in the experts' last places, or on the CPU when they are too few or the card has no encoder, and its rows
// stand in for the embeddings of its cells. The text model places no cell by a picture, so a state names none.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "model/conversation_slots.hpp"
#include "models/inkling2/oldgpu/stage.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/pictures.hpp"
#include "oldgpu/second_stage.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2::oldgpu {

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
    /// With --kv zha the rows of a tile choose together, so a read is cut only where tiles end.
    int block_rows() const override { return zha_ ? zha::kTile : 1; }
    int next_rows(int64_t left) const override { return static_cast<int>(std::min<int64_t>(left, chunk_ - pos_ % block_rows())); }
    static_assert(Stage::kFewRows == model::Conversation::kExactRows, "exact and rounded part where the kernels do");
    void reading(int64_t tokens, bool rounded) override { long_read_ = rounded, read_to_ = pos_ + tokens; }
    void stop_when(std::function<bool()> stop) override {
        for (Stage* s : stages_) s->stop_when(stop);
    }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override { return !second_ || second_->settle(err_); }
    bool logits(int row, std::vector<float>& out) override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position, read_to_ = 0; }
    bool hold(int64_t positions) override { return hold_kv(positions, false); }
    bool refused() const override { return refused_; }
    void trim(int64_t positions) override;
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override;
    uint64_t weights_in_file() const override { return weight_places().experts_file; }
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }
    bool takes_pictures() const override { return pictures_.opened(); }
    int32_t picture_token() const override { return pack_.geo.image_token; }
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    void pictures_done() override { (void) end_pictures(); }
    void pictures(std::span<const model::PrefillImageSpan> spans) override { first_->pictures(spans); }
    /// The encoder's places are the experts' again.
    bool end_pictures();

    /// With several slots: the conversation the calls above work on. The one before keeps its position, state and cells;
    /// the rows of its last feed are gone.
    bool select(int slot) override;
    /// Written rows of several conversations in one forward, on one card: the attention a conversation at a time, the experts
    /// of all rows together.
    int slots_rows() const override { return second_ ? 0 : kSlotsRows; }
    bool feed_slots(std::span<const model::SlotRows> rows) override;

    /// Room in every stage's caches for the first `positions` positions, before anything of a feed is computed.
    bool hold_kv(int64_t positions, bool give_back, bool left = false);

    static constexpr int kChunk = 4096, kLongChunk = 8192;   ///< a prompt's rows at a time: beside a helper card, and elsewhere
    static constexpr int64_t kLongAnswer = 64;   ///< tokens after which a short chat gets back the experts' room a long one took
    static constexpr int kParts = 2;      ///< of a feed, side by side in the chunk's buffers
public:
    static constexpr int kMostChats = 4;  ///< conversations side by side (--max-running)
    static constexpr int kSlotsRows = kMostChats;   ///< rows of a pass that holds several of them: a written token of each

private:
    static constexpr int kCpuCells = 1024;     ///< where no card encodes, a larger picture is scaled to so many cells (the CPU takes seconds a hundred cells)
    int picture_cells_ = 0;                    ///< the most cells of a picture the first card encodes in the places its experts lend, the release's limit at most; 0: the CPU encodes
    /// Sets picture_cells_ from what the first stage's experts lend, and says it.
    void note_picture_limit();
    /// One part's streams and rows.
    struct Part {
        Stage::Streams* streams = nullptr;
        int at = 0, rows = 0;
    };
    /// The rows of a feed's first part: a prompt feed over a piece is halved at a piece's end when two cards take turns.
    int first_rows(int n, bool prompt) const;

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int chunk_ = kChunk;
    std::unique_ptr<Stage> first_;
    std::unique_ptr<basalt::oldgpu::SecondStage<Stage>> second_;
    std::vector<Stage*> stages_;
    Stage::Streams streams_[2 * kParts];   ///< of the feed under way and of the one whose last runs the second card still has
    uint64_t parts_ = 0;                   ///< fed so far
    Part last_[kParts];                    ///< the last feed's
    int64_t pos_ = 0;
    int last_rows_ = 0;
    bool long_read_ = false;   ///< the prompt read under way has the prompt arithmetic, for all its rows
    basalt::oldgpu::PatchPictures pictures_;   ///< the encoder, with --vision
    bool picture_loan_ = false;                ///< it may have the experts' last places
    bool picture_full_ = false;                ///< --image-full-size: a picture of more cells than the card encodes is not scaled down
    const char* kv_name() const { return zha_ ? "zha" : kv_ == Kv::Int8 ? "int8" : "fp16"; }
    Kv kv_ = Kv::Fp16;         ///< how the caches hold keys and values (--kv)
    bool zha_ = false;         ///< --kv zha: the full layers have an index instead
    int64_t read_to_ = 0;      ///< where that read ends: its room is asked for once, before its first chunk
    int64_t written_ = 0;      ///< tokens decoded since the last prompt
    bool refused_ = false;     ///< the last hold_kv() lacked only room
    /// A conversation that waits while another one runs.
    struct Chat {
        int64_t pos = 0, read_to = 0, written = 0;
        bool long_read = false;
    };
    std::vector<Chat> chats_;  ///< by slot, with several
    /// A conversation's rows of the last feed_slots(), in last_[0]'s streams; none after a feed of its own or of another's.
    struct SlotsRow {
        int at = 0, rows = 0;
    };
    std::vector<SlotsRow> together_;             ///< by slot; empty: the last feed was one conversation's
    std::vector<Stage::Piece> pieces_;           ///< of the feed_slots() under way
    std::vector<int32_t> pieces_tokens_;
    int chat_ = 0;             ///< the one the members above are of
    std::vector<std::unique_ptr<model::Conversation>> slots_;   ///< each slot's view of the model, which its session serves
    basalt::oldgpu::CellCopies cell_copies_;   // conversations on their way to RAM and back
    std::string err_;
};

}  // namespace basalt::models::inkling2::oldgpu
